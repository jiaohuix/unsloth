"""SM70-oriented mixed-precision PyTorch chunked Gated DeltaNet.

Triton 3.6 lowers tl.dot to scalar FMA on SM70 (verified: generated PTX has
mma.sync=0 on sm_70, mma.sync>=1 on sm_86), so the bundled FLA kernels are
~30-100x slower on V100 than on Ampere. This implementation instead expresses
the same chunked WY recurrence with torch.matmul, which dispatches to cuBLAS
HMMA (FP16 tensor cores) on Volta, while keeping gates/decays and the UT
triangular solve in FP32 for stability.

Drop-in for transformers' torch_chunk_gated_delta_rule (same keyword args).
"""
import math
import sys

import torch
import torch.nn.functional as F


def _l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x.float() * x.float()).sum(-1, keepdim=True) + eps).to(x.dtype)


_MASK_CACHE = {}


def _upper_mask(C, device):
    key = (int(C), str(device))
    hit = _MASK_CACHE.get(key)
    if hit is None:
        hit = torch.ones(C, C, device=device, dtype=torch.bool).triu(1)
        _MASK_CACHE[key] = hit
    return hit


def _chunk_gated_delta_rule_single(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    return _chunk_gated_delta_rule_single_impl(
        query, key, value, g, beta,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def _chunk_gated_delta_rule_single_impl(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    dtype = query.dtype
    B, T, Hk, Dk = key.shape
    Hv, Dv = value.shape[-2:]
    q = query.transpose(1, 2).contiguous()
    k = key.transpose(1, 2).contiguous()
    v = value.transpose(1, 2).contiguous()
    b = beta.transpose(1, 2).contiguous()
    g_t = g.transpose(1, 2).contiguous()
    if use_qk_l2norm_in_kernel:
        q = _l2norm(q)
        k = _l2norm(k)
    q = q * (Dk ** -0.5)
    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        b = F.pad(b, (0, pad))
        g_t = F.pad(g_t, (0, pad))
    TP = T + pad
    NC = TP // chunk_size
    C = chunk_size
    q = q.reshape(B, Hv, NC, C, Dk)
    k = k.reshape(B, Hv, NC, C, Dk)
    v = v.reshape(B, Hv, NC, C, Dv)
    b = b.reshape(B, Hv, NC, C).to(dtype)
    g_t = g_t.reshape(B, Hv, NC, C).float()

    beta_ = b.to(dtype)
    k_beta = (k * beta_.unsqueeze(-1)).to(dtype)
    v_beta = (v * beta_.unsqueeze(-1)).to(dtype)
    cum_decay = g_t.cumsum(dim=3)  # FP32
    upper = _upper_mask(C, q.device)
    pairwise = (
        (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2))
        .masked_fill(upper, float("-inf"))
        .exp()
    )
    pairwise_d = pairwise.to(dtype)
    ut = (k_beta @ k.transpose(-1, -2)) * pairwise_d
    intra = (q @ k.transpose(-1, -2)) * pairwise_d
    g_exp = cum_decay.exp()
    g_exp_d = g_exp.to(dtype)
    decayed_k_beta = k_beta * g_exp_d.unsqueeze(-1)
    # One triangular solve for both [v_beta, decayed_k_beta] right-hand sides.
    L = ut.float()
    B_, H_, NC_, C_, _ = L.shape
    rhs = torch.cat([v_beta, decayed_k_beta], dim=-1)
    sol = torch.linalg.solve_triangular(
        L.reshape(B_ * H_ * NC_, C_, C_),
        rhs.float().reshape(B_ * H_ * NC_, C_, -1),
        upper=False,
        unitriangular=True,
    )
    sol = sol.reshape(B_, H_, NC_, C_, Dv + Dk)
    new_values = sol[..., :Dv].to(dtype)
    k_cumdecay = sol[..., Dv:].to(dtype)

    q = q * g_exp_d.unsqueeze(-1)
    k = k * (cum_decay[..., -1:] - cum_decay).exp().to(dtype).unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp().to(dtype)
    if initial_state is None:
        state = torch.zeros(B, Hv, Dk, Dv, device=q.device, dtype=dtype)
    else:
        state = initial_state.to(dtype)
    outs = []
    for i in range(NC):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        outs.append(q[:, :, i] @ state + intra[:, :, i] @ v_new)
        state = state * chunk_decay[:, :, i, None, None] + k[:, :, i].transpose(-1, -2) @ v_new
    out = torch.stack(outs, dim=2).reshape(B, Hv, TP, Dv)[:, :, :T]
    out = out.transpose(1, 2).contiguous().to(dtype)
    return out, (state if output_final_state else None)


def patch_gdn_backend():
    """Replace torch_chunk_gated_delta_rule in all loaded qwen3_5 modules."""
    patched = []
    impl = chunk_gated_delta_rule_fp16
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if hasattr(mod, "torch_chunk_gated_delta_rule"):
            try:
                setattr(mod, "torch_chunk_gated_delta_rule", impl)
                patched.append(name)
            except Exception:
                pass
    return patched




_MAP_CACHE = {}


def _layout_for(lengths, chunk_size, device):
    key = (tuple(int(x) for x in lengths), int(chunk_size), str(device))
    hit = _MAP_CACHE.get(key)
    if hit is not None:
        return hit
    seq_ids = []
    chunk_pos = []
    chunk_ranges = []
    total_chunks = 0
    for si, length in enumerate(lengths):
        nc = (int(length) + chunk_size - 1) // chunk_size
        chunk_ranges.append((total_chunks, nc))
        for c in range(nc):
            seq_ids.append(si)
            chunk_pos.append(c)
        total_chunks += nc
    max_nc = max([x[1] for x in chunk_ranges]) if chunk_ranges else 0
    pos_indices = []
    pos_seqs = []
    for c in range(max_nc):
        idx = [i for i, p in enumerate(chunk_pos) if p == c]
        pos_indices.append(torch.tensor(idx, device=device, dtype=torch.long))
        pos_seqs.append(torch.tensor([seq_ids[i] for i in idx], device=device, dtype=torch.long))
    hit = {
        "chunk_ranges": chunk_ranges,
        "total_chunks": total_chunks,
        "pos_indices": pos_indices,
        "pos_seqs": pos_seqs,
        "max_nc": max_nc,
    }
    if len(_MAP_CACHE) > 16:
        _MAP_CACHE.clear()
    _MAP_CACHE[key] = hit
    return hit


def _chunk_gdn_packed(query, key, value, g, beta, cu_seqlens, chunk_size=64,
                      use_qk_l2norm_in_kernel=True):
    """Packed varlen forward with chunk-level batching (no per-sequence GEMM calls)."""
    dtype = query.dtype
    _, T, Hk, Dk = key.shape
    Hv, Dv = value.shape[-2:]
    starts = cu_seqlens[:-1].tolist()
    ends = cu_seqlens[1:].tolist()
    lengths = [int(e) - int(s) for s, e in zip(starts, ends)]
    layout = _layout_for(lengths, chunk_size, query.device)
    C = chunk_size
    q_chunks, k_chunks, v_chunks, b_chunks, g_chunks = [], [], [], [], []
    for s, e, length in zip(starts, ends, lengths):
        si, ei = int(s), int(e)
        if length <= 0:
            continue
        nc = (length + C - 1) // C
        pad = nc * C - length
        qs = query[0, si:ei].transpose(0, 1)  # [H, L, D]
        ks = key[0, si:ei].transpose(0, 1)
        vs = value[0, si:ei].transpose(0, 1)
        bs = beta[0, si:ei].transpose(0, 1)   # [H, L]
        gs = g[0, si:ei].transpose(0, 1)      # [H, L]
        if pad:
            qs = F.pad(qs, (0, 0, 0, pad))
            ks = F.pad(ks, (0, 0, 0, pad))
            vs = F.pad(vs, (0, 0, 0, pad))
            bs = F.pad(bs, (0, pad))
            gs = F.pad(gs, (0, pad))
        # [H, nc, C, D] -> [nc, H, C, D]
        q_chunks.append(qs.reshape(Hv, nc, C, Dk).permute(1, 0, 2, 3))
        k_chunks.append(ks.reshape(Hv, nc, C, Dk).permute(1, 0, 2, 3))
        v_chunks.append(vs.reshape(Hv, nc, C, Dv).permute(1, 0, 2, 3))
        b_chunks.append(bs.reshape(Hv, nc, C).permute(1, 0, 2))
        g_chunks.append(gs.reshape(Hv, nc, C).permute(1, 0, 2))
    q = torch.cat(q_chunks, dim=0)
    k = torch.cat(k_chunks, dim=0)
    v = torch.cat(v_chunks, dim=0)
    b = torch.cat(b_chunks, dim=0).to(dtype)
    gt = torch.cat(g_chunks, dim=0).float()
    if use_qk_l2norm_in_kernel:
        q = _l2norm(q)
        k = _l2norm(k)
    q = q * (Dk ** -0.5)
    k_beta = (k * b.unsqueeze(-1)).to(dtype)
    v_beta = (v * b.unsqueeze(-1)).to(dtype)
    cum_decay = gt.cumsum(dim=2)
    upper = torch.ones(C, C, device=q.device, dtype=torch.bool).triu(1)
    pairwise = (
        (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2))
        .masked_fill(upper, float("-inf"))
        .exp()
    )
    pairwise_d = pairwise.to(dtype)
    ut = (k_beta @ k.transpose(-1, -2)) * pairwise_d
    intra = (q @ k.transpose(-1, -2)) * pairwise_d
    g_exp = cum_decay.exp()
    decayed_k_beta = k_beta * g_exp.to(dtype).unsqueeze(-1)
    L = ut.float()
    N, H, _, _ = L.shape
    new_values = torch.linalg.solve_triangular(
        L.reshape(N * H, C, C), v_beta.reshape(N * H, C, Dv).float(),
        upper=False, unitriangular=True,
    ).to(dtype).reshape(N, H, C, Dv)
    k_cumdecay = torch.linalg.solve_triangular(
        L.reshape(N * H, C, C), decayed_k_beta.reshape(N * H, C, Dk).float(),
        upper=False, unitriangular=True,
    ).to(dtype).reshape(N, H, C, Dk)
    q = q * g_exp.to(dtype).unsqueeze(-1)
    k = k * (cum_decay[:, :, -1:] - cum_decay).exp().to(dtype).unsqueeze(-1)
    chunk_decay = cum_decay[:, :, -1].exp().to(dtype)  # [N, H]
    nseq = len(lengths)
    state = torch.zeros(nseq, Hv, Dk, Dv, device=q.device, dtype=dtype)
    out_chunks = new_values  # placeholder
    out_flat = torch.zeros_like(new_values)
    for c in range(layout["max_nc"]):
        idx = layout["pos_indices"][c]
        seqs = layout["pos_seqs"][c]
        if idx.numel() == 0:
            continue
        state_sel = state.index_select(0, seqs)
        v_new = new_values.index_select(0, idx) - k_cumdecay.index_select(0, idx) @ state_sel
        o_c = q.index_select(0, idx) @ state_sel + intra.index_select(0, idx) @ v_new
        out_flat = out_flat.index_copy(0, idx, o_c)
        state = state.index_copy(
            0, seqs,
            state_sel * chunk_decay.index_select(0, idx)[:, :, None, None]
            + k.index_select(0, idx).transpose(-1, -2) @ v_new,
        )
    outs = []
    for (start_c, nc), length in zip(layout["chunk_ranges"], lengths):
        if length <= 0:
            continue
        piece = out_flat[start_c:start_c + nc].permute(0, 2, 1, 3).reshape(nc * C, Hv, Dv)[:length]
        outs.append(piece)
    out = torch.cat(outs, dim=0).unsqueeze(0).to(dtype)
    return out, None


_DEBUG = {"count": 0}


def chunk_gated_delta_rule_fp16(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
    **kwargs,
):
    """Packed (varlen) aware entry point.

    With padding-free packing, query has shape [1, total_tokens, H, D] and
    cu_seqlens gives per-example boundaries. Split into segments, run the
    chunked WY recurrence per segment, and concatenate. (Per-segment batching
    keeps each sequence's recurrent state isolated.)
    """
    import os

    if cu_seqlens is not None and query.shape[0] == 1:
        if os.environ.get("SM70_GDN_DEBUG") == "1" and _DEBUG["count"] < 3:
            _DEBUG["count"] += 1
            print("SM70_GDN varlen", tuple(query.shape), cu_seqlens.tolist()[:5], "nseq", len(cu_seqlens) - 1, flush=True)
        out, final = _chunk_gdn_packed(
            query, key, value, g, beta, cu_seqlens,
            chunk_size=chunk_size,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        return out, final
    fn = _chunk_gated_delta_rule_single
    if os.environ.get("SM70_GDN_COMPILE") == "1":
        fn = _compiled_single()
    return fn(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


_COMPILED_SINGLE = [None]


def _compiled_single():
    if _COMPILED_SINGLE[0] is None:
        _COMPILED_SINGLE[0] = torch.compile(
            _chunk_gated_delta_rule_single_impl, dynamic=False
        )
    return _COMPILED_SINGLE[0]
