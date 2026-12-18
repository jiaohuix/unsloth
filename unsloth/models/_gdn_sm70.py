"""SM70-oriented mixed-precision PyTorch chunked Gated DeltaNet.

Triton 3.6 lowers tl.dot to scalar FMA on SM70 (verified: generated PTX has
mma.sync=0 on sm_70, mma.sync>=1 on sm_86), so the bundled FLA kernels are
~30-100x slower on V100 than on Ampere. This implementation instead expresses
the same chunked WY recurrence with torch.matmul, which dispatches to cuBLAS
HMMA (FP16 tensor cores) on Volta, while keeping gates/decays and the UT
triangular solve in FP32 for stability.

Drop-in for transformers' torch_chunk_gated_delta_rule (same keyword args).

Integration: FastLanguageModel.get_peft_model / for_training call
maybe_enable_sm70_gdn(), which opts in on SM70 and sets Unsloth's padding mode
to padded (the validated path). UNSLOTH_GDN_SM70_TORCH=0 keeps stock behavior.
"""
import os
import math
import sys

import torch
import torch.nn.functional as F


def _l2norm(x, eps=1e-6, scale=1.0):
    if (
        x.is_cuda
        and x.dtype == torch.float16
        and os.environ.get("UNSLOTH_SM70_FUSED_L2NORM", "1") != "0"
    ):
        return _fused_ops().fused_l2norm(x, eps, scale)
    y = x * torch.rsqrt((x.float() * x.float()).sum(-1, keepdim=True) + eps).to(x.dtype)
    return y if scale == 1.0 else y * scale


_FUSED_OPS = None
_GATES = None
_INPREP = None


def _fused_ops():
    """Import the fused Triton ops in both package and path-loaded test contexts."""
    global _FUSED_OPS
    if _FUSED_OPS is not None:
        return _FUSED_OPS
    try:
        from . import _fused_ops_sm70 as mod
    except ImportError:
        import importlib.util

        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_fused_ops_sm70.py")
        spec = importlib.util.spec_from_file_location("_unsloth_fused_ops_sm70", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    _FUSED_OPS = mod
    return mod


def _gates_module():
    global _GATES
    if _GATES is not None:
        return _GATES
    try:
        from . import _gdn_sm70_gates as mod
    except ImportError:
        import importlib.util

        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "_gdn_sm70_gates.py"
        )
        spec = importlib.util.spec_from_file_location("_unsloth_gdn_sm70_gates", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    _GATES = mod
    return mod


def _inprep_module():
    global _INPREP
    if _INPREP is not None:
        return _INPREP
    try:
        from . import _gdn_sm70_inprep as mod
    except ImportError:
        import importlib.util

        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "_gdn_sm70_inprep.py"
        )
        spec = importlib.util.spec_from_file_location("_unsloth_gdn_sm70_inprep", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    _INPREP = mod
    return mod


_MASK_CACHE = {}
_DEFAULT_CHUNK_SIZE = 64


def _upper_mask(C, device):
    key = (int(C), str(device))
    hit = _MASK_CACHE.get(key)
    if hit is None:
        hit = torch.ones(C, C, device=device, dtype=torch.bool).triu(1)
        _MASK_CACHE[key] = hit
    return hit


def _pairwise_d(cum_decay, dtype, device, C):
    if os.environ.get("UNSLOTH_SM70_FUSED_PAIRWISE", "1") != "0":
        return _fused_ops().fused_pairwise_decay(cum_decay, dtype)
    upper = _upper_mask(C, device)
    pairwise = (
        (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2))
        .masked_fill(upper, float("-inf"))
        .exp()
    )
    return pairwise.to(dtype)


def _solve_unit_lower(L, rhs):
    if os.environ.get("UNSLOTH_SM70_FUSED_SOLVE", "1") != "0":
        return _fused_ops().fused_inv_tri_solve(L, rhs)
    return torch.linalg.solve_triangular(
        L, rhs, upper=False, unitriangular=True
    )


_GDN_INNER_ACTIVE = False


def _inner_ckpt_requested():
    raw = os.environ.get("UNSLOTH_GDN_INNER_CKPT", "0").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return False
    if raw in ("1", "on", "true", "yes"):
        return True
    return _GDN_INNER_ACTIVE


def _wrap_inner_ckpt_layers(model):
    """Set the inner-checkpoint flag only for layers whose outer GC is off."""
    raw = os.environ.get("UNSLOTH_GDN_INNER_CKPT", "0").strip().lower()
    if model is None or raw in ("0", "off", "false", "no"):
        return 0
    import types

    wrapped = 0
    for mod in model.modules():
        if (
            type(mod).__name__.endswith("DecoderLayer")
            and hasattr(mod, "linear_attn")
            and not getattr(mod, "_unsloth_gdn_inner_ckpt_wrapped", False)
        ):
            original = mod.forward

            def _forward(self, *args, _orig=original, **kwargs):
                global _GDN_INNER_ACTIVE
                old = _GDN_INNER_ACTIVE
                _GDN_INNER_ACTIVE = not bool(getattr(self, "gradient_checkpointing", False))
                try:
                    return _orig(*args, **kwargs)
                finally:
                    _GDN_INNER_ACTIVE = old

            mod.forward = types.MethodType(_forward, mod)
            mod._unsloth_gdn_inner_ckpt_wrapped = True
            wrapped += 1
    return wrapped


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
    if (
        _inner_ckpt_requested()
        and torch.is_grad_enabled()
        and initial_state is None
        and any(t.requires_grad for t in (query, key, value, g, beta))
    ):
        import torch.utils.checkpoint as _torch_checkpoint

        return _torch_checkpoint.checkpoint(
            lambda q, k, v, gg, b: _chunk_gated_delta_rule_single_impl(
                q, k, v, gg, b,
                chunk_size=chunk_size,
                initial_state=None,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            ),
            query, key, value, g, beta,
            use_reentrant=False,
        )
    return _chunk_gated_delta_rule_single_impl(
        query, key, value, g, beta,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def _scan_fusion_enabled():
    return os.environ.get("UNSLOTH_SM70_FUSED_SCAN", "1") != "0"


def _gates_enabled():
    return os.environ.get("UNSLOTH_SM70_FUSED_GATES", "1") != "0"


def _inprep_enabled():
    return os.environ.get("UNSLOTH_SM70_FUSED_INPREP", "1") != "0"


class _ChunkScanFunction(torch.autograd.Function):
    """Fused chunk recurrence + batched state/intra output, manual backward.

    Keeps all chunk GEMMs on cuBLAS HMMA in the same FP16/FP32 boundary as
    the reference path, but removes the Python autograd graph around every
    chunk.  Inputs are post-prep chunks:
      q_s [B,H,N,C,K], intra [B,H,N,C,C], u [B,H,N,C,V],
      w [B,H,N,C,K], kd [B,H,N,C,K], d [B,H,N].
    No initial/final state path; callers fall back to the reference loop.
    """

    @staticmethod
    def forward(ctx, q_s, intra, u, w, kd, d):
        B, H, N, C, K = q_s.shape
        V = u.shape[-1]
        dtype = q_s.dtype
        BH = B * H
        if q_s.is_cuda and dtype == torch.float16:
            try:
                from unsloth.models._scan_cpp import enabled, load_ext
                if enabled():
                    ext = load_ext()
                    if ext is not None:
                        out, states, vn = ext.scan_forward(q_s, intra, u, w, kd, d)
                        ctx.save_for_backward(q_s, intra, u, w, kd, d, states, vn)
                        return out
            except Exception:
                pass
        state = torch.zeros(BH, K, V, device=q_s.device, dtype=dtype)
        u_f = u.reshape(BH, N, C, V)
        w_f = w.reshape(BH, N, C, K)
        kd_f = kd.reshape(BH, N, C, K)
        d_f = d.reshape(BH, N)
        # Preallocate the per-chunk states/values and write directly into the
        # batch views.  This removes two large stack copies per forward and
        # skips the final state update (it is not returned by this function).
        states = torch.empty((BH, N, K, V), device=q_s.device, dtype=dtype)
        vn = torch.empty((BH, N, C, V), device=q_s.device, dtype=dtype)
        state_prod = torch.empty((BH, K, V), device=q_s.device, dtype=dtype)
        states[:, 0].zero_()
        for i in range(N):
            torch.baddbmm(
                u_f[:, i], w_f[:, i], states[:, i], beta=1.0, alpha=-1.0,
                out=vn[:, i],
            )
            if i + 1 < N:
                torch.bmm(
                    kd_f[:, i].transpose(-1, -2), vn[:, i], out=state_prod
                )
                torch.addcmul(
                    state_prod, states[:, i], d_f[:, i][:, None, None],
                    out=states[:, i + 1],
                )
        flat = lambda x: x.reshape(BH * N, *x.shape[-2:])
        out = torch.baddbmm(
            torch.bmm(flat(q_s), flat(states)), flat(intra), flat(vn)
        ).reshape(B, H, N, C, V)
        ctx.save_for_backward(q_s, intra, u, w, kd, d, states, vn)
        return out

    @staticmethod
    def backward(ctx, do):
        q_s, intra, u, w, kd, d, states, vn = ctx.saved_tensors
        B, H, N, C, K = q_s.shape
        V = u.shape[-1]
        BH = B * H
        M = BH * N
        if q_s.is_cuda and q_s.dtype == torch.float16:
            try:
                from unsloth.models._scan_cpp import enabled, load_ext
                if enabled():
                    ext = load_ext()
                    if ext is not None:
                        return tuple(ext.scan_backward(do, q_s, intra, u, w, kd, d, states, vn))
            except Exception:
                pass
        do_f = do.reshape(M, C, V)
        q_s_f = q_s.reshape(M, C, K)
        intra_f = intra.reshape(M, C, C)
        states_f = states.reshape(M, K, V)
        vn_f = vn.reshape(M, C, V)

        dq_s = torch.bmm(do_f, states_f.transpose(1, 2)).reshape_as(q_s)
        d_intra = torch.bmm(do_f, vn_f.transpose(1, 2)).reshape_as(intra)
        dvn_o = torch.bmm(intra_f.transpose(1, 2), do_f).reshape(BH, N, C, V)
        dstate_o = torch.bmm(q_s_f.transpose(1, 2), do_f).reshape(BH, N, K, V)

        # Same recurrence as before, but write the four per-chunk gradient
        # tensors into preallocated buffers (no stack copies, and no negative
        # copy for dw - accumulate with positive values and negate at the end).
        du = torch.empty((BH, N, C, V), device=u.device, dtype=u.dtype)
        dw = torch.empty((BH, N, C, K), device=u.device, dtype=u.dtype)
        dkd = torch.empty((BH, N, C, K), device=u.device, dtype=u.dtype)
        dd = torch.empty((BH, N), device=u.device, dtype=u.dtype)
        kd_f = kd.reshape(BH, N, C, K)
        w_f = w.reshape(BH, N, C, K)
        d_f = d.reshape(BH, N)
        G = torch.zeros(BH, K, V, device=u.device, dtype=u.dtype)
        G_out = torch.empty_like(G)
        g_scratch = torch.empty_like(G)
        dw_input = torch.empty((BH, C, K), device=u.device, dtype=u.dtype)
        for i in range(N - 1, -1, -1):
            dvn = du[:, i]
            torch.baddbmm(
                dvn_o[:, i], kd_f[:, i], G, beta=1.0, alpha=1.0, out=dvn
            )
            torch.addcmul(
                dstate_o[:, i], G, d_f[:, i][:, None, None], out=g_scratch
            )
            torch.baddbmm(
                g_scratch, w_f[:, i].transpose(-1, -2), dvn, beta=1.0,
                alpha=-1.0, out=G_out,
            )
            torch.baddbmm(
                dw_input, dvn, states[:, i].transpose(-1, -2), beta=0.0,
                alpha=-1.0, out=dw[:, i],
            )
            torch.bmm(vn[:, i], G.transpose(-1, -2), out=dkd[:, i])
            dd[:, i].copy_((G * states[:, i]).sum(dim=(-2, -1)))
            G, G_out = G_out, G
        du = du.reshape(B, H, N, C, V)
        dw = dw.reshape(B, H, N, C, K)
        dkd = dkd.reshape(B, H, N, C, K)
        dd = dd.reshape(B, H, N)
        return dq_s, d_intra, du, dw, dkd, dd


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
    inprep_ok = (
        _inprep_enabled()
        and chunk_size == 64
        and Hk == Hv
        and Dk == Dv
        and Dk <= 128
        and _inprep_module().eligible(
            query, key, value, beta, g, use_qk_l2norm_in_kernel
        )
    )
    if inprep_ok:
        C = chunk_size
        pad = (C - T % C) % C
        TP = T + pad
        NC = TP // C
        q, k, v, b, g_t = _inprep_module().prepare(
            query, key, value, beta, g, use_qk_l2norm_in_kernel
        )
    else:
        q = query.transpose(1, 2).contiguous()
        k = key.transpose(1, 2).contiguous()
        v = value.transpose(1, 2).contiguous()
        b = beta.transpose(1, 2).contiguous()
        g_t = g.transpose(1, 2).contiguous()
        if use_qk_l2norm_in_kernel:
            q = _l2norm(q, scale=Dk ** -0.5)
            k = _l2norm(k)
        else:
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

    cum_decay = g_t.cumsum(dim=3)  # FP32
    gates_ok = (
        _gates_enabled()
        and _gates_module().eligible(q, k, v, b, cum_decay)
    )
    if gates_ok:
        (
            k_beta,
            v_beta,
            decayed_k_beta,
            q_s,
            k_s,
            chunk_decay,
        ) = _gates_module().gate_prep(q, k, v, b, cum_decay)
    else:
        beta_ = b.to(dtype)
        k_beta = (k * beta_.unsqueeze(-1)).to(dtype)
        v_beta = (v * beta_.unsqueeze(-1)).to(dtype)
    pairwise_d = _pairwise_d(cum_decay, dtype, q.device, C)
    ut = (k_beta @ k.transpose(-1, -2)) * pairwise_d
    intra = (q @ k.transpose(-1, -2)) * pairwise_d
    if not gates_ok:
        g_exp = cum_decay.exp()
        g_exp_d = g_exp.to(dtype)
        decayed_k_beta = k_beta * g_exp_d.unsqueeze(-1)
    # One triangular solve for both [v_beta, decayed_k_beta] right-hand sides.
    L = ut.float()
    B_, H_, NC_, C_, _ = L.shape
    solve_pair = (
        os.environ.get("UNSLOTH_SM70_FUSED_SOLVE", "1") != "0"
        and os.environ.get("UNSLOTH_SM70_FUSED_SOLVE_PAIR", "1") != "0"
        and hasattr(_fused_ops(), "fused_inv_tri_solve_pair")
    )
    if solve_pair:
        M_ = B_ * H_ * NC_
        new_values, k_cumdecay = _fused_ops().fused_inv_tri_solve_pair(
            L.reshape(M_, C_, C_),
            v_beta.float().reshape(M_, C_, Dv),
            decayed_k_beta.float().reshape(M_, C_, Dk),
        )
        new_values = new_values.reshape(B_, H_, NC_, C_, Dv)
        k_cumdecay = k_cumdecay.reshape(B_, H_, NC_, C_, Dk)
    else:
        rhs = torch.cat([v_beta, decayed_k_beta], dim=-1)
        sol = _solve_unit_lower(
            L.reshape(B_ * H_ * NC_, C_, C_),
            rhs.float().reshape(B_ * H_ * NC_, C_, -1),
        )
        sol = sol.reshape(B_, H_, NC_, C_, Dv + Dk)
        new_values, k_cumdecay = torch.split(sol, [Dv, Dk], dim=-1)
    new_values = new_values.to(dtype)
    k_cumdecay = k_cumdecay.to(dtype)

    if not gates_ok:
        q_s = q * g_exp_d.unsqueeze(-1)
        k_s = k * (cum_decay[..., -1:] - cum_decay).exp().to(dtype).unsqueeze(-1)
        chunk_decay = cum_decay[..., -1].exp().to(dtype)
    if (
        _scan_fusion_enabled()
        and initial_state is None
        and not output_final_state
        and q_s.is_cuda
        and q_s.dtype == torch.float16
    ):
        o = _ChunkScanFunction.apply(
            q_s, intra, new_values, k_cumdecay, k_s, chunk_decay
        )
        out = o.reshape(B, Hv, TP, Dv)[:, :, :T]
        out = out.transpose(1, 2).contiguous().to(dtype)
        return out, None
    if initial_state is None:
        state = torch.zeros(B, Hv, Dk, Dv, device=q_s.device, dtype=dtype)
    else:
        state = initial_state.to(dtype)
    q_u = q_s.unbind(dim=2)
    k_u = k_s.unbind(dim=2)
    k_cum_u = k_cumdecay.unbind(dim=2)
    intra_u = intra.unbind(dim=2)
    new_u = new_values.unbind(dim=2)
    decay_u = chunk_decay.unbind(dim=2)
    outs = []
    for i in range(NC):
        v_new = new_u[i] - k_cum_u[i] @ state
        outs.append(q_u[i] @ state + intra_u[i] @ v_new)
        state = state * decay_u[i][:, :, None, None] + k_u[i].transpose(-1, -2) @ v_new
    rem = T - (NC - 1) * C
    if rem < C:
        outs[-1] = outs[-1][:, :, :rem]
    out = torch.cat(outs, dim=2)
    out = out.transpose(1, 2).contiguous().to(dtype)
    return out, (state if output_final_state else None)


def _chunk_gated_delta_rule_single_impl_v2(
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
    """Experimental fusion variant: share the K^T operand and the state read.

    Two pairs of GEMMs are merged into one GEMM with twice the M dimension:
      * [k_beta; q] @ k^T          (instead of k_beta@k^T and q@k^T)
      * [q; k_cumdecay] @ state    (instead of q@state and k_cumdecay@state)
    The extra tensor concatenations are real memory traffic, so this must be
    benchmarked end-to-end rather than judged by GEMM launch count alone.
    """
    dtype = query.dtype
    B, T, Hk, Dk = key.shape
    Hv, Dv = value.shape[-2:]
    q = query.transpose(1, 2).contiguous()
    k = key.transpose(1, 2).contiguous()
    v = value.transpose(1, 2).contiguous()
    b = beta.transpose(1, 2).contiguous()
    g_t = g.transpose(1, 2).contiguous()
    if use_qk_l2norm_in_kernel:
        q = _l2norm(q, scale=Dk ** -0.5)
        k = _l2norm(k)
    else:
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
    k_beta = k * beta_.unsqueeze(-1)
    v_beta = v * beta_.unsqueeze(-1)
    cum_decay = g_t.cumsum(dim=3)  # FP32
    pairwise_d = _pairwise_d(cum_decay, dtype, q.device, C)
    # One GEMM for both [k_beta; q] @ k^T products. Broadcast the chunk mask
    # over the two stacked C-row halves instead of duplicating it in memory.
    k_beta_q = torch.cat([k_beta, q], dim=3)
    both = k_beta_q @ k.transpose(-1, -2)
    both = both.view(B, Hv, NC, 2, C, C) * pairwise_d.unsqueeze(-3)
    ut = both[:, :, :, 0]
    intra = both[:, :, :, 1]

    g_exp = cum_decay.exp()
    g_exp_d = g_exp.to(dtype)
    decayed_k_beta = k_beta * g_exp_d.unsqueeze(-1)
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
    # One GEMM per chunk for both state reads; the second half is subtracted
    # from new_values exactly as in the unfused path.
    qk_proj = torch.cat([q, k_cumdecay], dim=-2).contiguous()
    outs = []
    for i in range(NC):
        proj = qk_proj[:, :, i] @ state
        q_state = proj[:, :, :C]
        k_state = proj[:, :, C:]
        v_new = new_values[:, :, i] - k_state
        outs.append(q_state + intra[:, :, i] @ v_new)
        state = (
            state * chunk_decay[:, :, i, None, None]
            + k[:, :, i].transpose(-1, -2) @ v_new
        )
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


_SM70_ENABLED = False
_SM70_LOGGED = False
_QWEN35_MODEL_TYPES = {"qwen3_5", "qwen3_5_text", "qwen3_5_moe"}


def _model_type(model):
    """Best-effort model_type for a model / PeftModel wrapper."""
    for obj in (model, getattr(model, "model", None), getattr(model, "base_model", None)):
        if obj is None:
            continue
        cfg = getattr(obj, "config", None)
        if cfg is None:
            continue
        model_type = getattr(cfg, "model_type", None)
        if model_type:
            return model_type
        text_cfg = getattr(cfg, "text_config", None)
        model_type = getattr(text_cfg, "model_type", None)
        if model_type:
            return model_type
    return None


def _sm70_flag():
    raw = os.environ.get("UNSLOTH_GDN_SM70_TORCH", "auto").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    return None


def maybe_enable_sm70_gdn(model=None):
    """Route the Qwen3.5 GDN op to this implementation on SM70.

    Auto rule: only SM70 (compute capability 7.0), only Qwen3.5-family models.
    UNSLOTH_GDN_SM70_TORCH=0 disables; =1 forces an explicit opt-in. Returns
    True when the torch backend is active. Idempotent.
    """
    global _SM70_ENABLED, _SM70_LOGGED
    flag = _sm70_flag()
    if flag is False or not torch.cuda.is_available():
        return False
    try:
        device = None
        if model is not None:
            try:
                device = next(model.parameters()).device
            except (StopIteration, AttributeError):
                device = None
        if device is None or device.type != "cuda":
            device = torch.device("cuda", torch.cuda.current_device())
        capability = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    if capability != (7, 0) and flag is None:
        return False
    if model is not None:
        model_type = _model_type(model)
        # Auto mode stays conservative; an explicit UNSLOTH_GDN_SM70_TORCH=1
        # opts in future GDN models that expose the same chunked op contract.
        if (
            flag is None
            and model_type is not None
            and model_type not in _QWEN35_MODEL_TYPES
        ):
            return False
    if model is not None:
        _wrap_inner_ckpt_layers(model)
    if _SM70_ENABLED:
        return True
    patched = patch_gdn_backend()
    if not patched:
        return False
    _SM70_ENABLED = True
    if os.environ.get("UNSLOTH_SM70_FUSED_NORM", "1") != "0":
        _fused_ops().patch_fused_gdn_ops()
    if model is not None and os.environ.get("UNSLOTH_SM70_FUSED_PROJ", "1") != "0":
        try:
            from ._sm70_proj_fusion import patch_projection_lora

            n_proj = patch_projection_lora(model)
            print(
                "Unsloth: SM70 projection LoRA fusion enabled; "
                f"patched {n_proj} projection layers.",
                flush=True,
            )
        except Exception as exc:
            print(f"Unsloth: SM70 projection LoRA fusion skipped: {exc}", flush=True)
    # The validated path is dense/padded. An unset choice would otherwise be
    # resolved to padding-free on unmeasured SM70 and hit the varlen experiment.
    if not os.environ.get("UNSLOTH_PADDING_CHOICE", "").strip():
        os.environ["UNSLOTH_PADDING_CHOICE"] = "padded"
    if not _SM70_LOGGED:
        _SM70_LOGGED = True
        print(
            "Unsloth: SM70 GDN torch backend enabled (cuBLAS HMMA; "
            "UNSLOTH_GDN_SM70_TORCH=0 keeps stock FLA).",
            flush=True,
        )
    return True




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
        q = _l2norm(q, scale=Dk ** -0.5)
        k = _l2norm(k)
    else:
        q = q * (Dk ** -0.5)
    N_, H_ = q.shape[:2]
    # Reuse the fused gate kernel and paired triangular solve on the packed
    # chunk batch.  The gate kernel only needs contiguous rows; keep the
    # packed layout [N, H, C, D] by viewing it as [B=1, N, H, C, D] (no H/N
    # permutation copies), with beta/cum[:, :, :, :] matching row order.
    q5 = q.unsqueeze(0)
    k5 = k.unsqueeze(0)
    v5 = v.unsqueeze(0)
    b5 = b.unsqueeze(0)
    cum5 = gt.unsqueeze(0).cumsum(dim=-1)
    gates_ok = (
        _gates_enabled()
        and _gates_module().eligible(q5, k5, v5, b5, cum5)
    )
    if gates_ok:
        kb5, vb5, dkb5, qs5, ks5, cd5 = _gates_module().gate_prep(
            q5, k5, v5, b5, cum5
        )
        k_beta = kb5.squeeze(0)
        v_beta = vb5.squeeze(0)
        decayed_k_beta = dkb5.squeeze(0)
        q_s = qs5.squeeze(0)
        k_s = ks5.squeeze(0)
        chunk_decay = cd5.squeeze(0)
        cum_decay = cum5.squeeze(0)
    else:
        k_beta = (k * b.unsqueeze(-1)).to(dtype)
        v_beta = (v * b.unsqueeze(-1)).to(dtype)
        cum_decay = gt.cumsum(dim=2)
        g_exp = cum_decay.exp()
        decayed_k_beta = k_beta * g_exp.to(dtype).unsqueeze(-1)
        q_s = q * g_exp.to(dtype).unsqueeze(-1)
        k_s = k * (cum_decay[:, :, -1:] - cum_decay).exp().to(dtype).unsqueeze(-1)
        chunk_decay = cum_decay[:, :, -1].exp().to(dtype)
    pairwise_d = _pairwise_d(cum_decay, dtype, q.device, C)
    ut = (k_beta @ k.transpose(-1, -2)) * pairwise_d
    intra = (q @ k.transpose(-1, -2)) * pairwise_d
    L = ut.float()
    N, H, _, _ = L.shape
    M_ = N * H
    if (
        os.environ.get("UNSLOTH_SM70_FUSED_SOLVE", "1") != "0"
        and hasattr(_fused_ops(), "fused_inv_tri_solve_pair")
    ):
        new_values, k_cumdecay = _fused_ops().fused_inv_tri_solve_pair(
            L.reshape(M_, C, C),
            v_beta.reshape(M_, C, Dv).float(),
            decayed_k_beta.reshape(M_, C, Dk).float(),
        )
        new_values = new_values.to(dtype).reshape(N, H, C, Dv)
        k_cumdecay = k_cumdecay.to(dtype).reshape(N, H, C, Dk)
    else:
        new_values = torch.linalg.solve_triangular(
            L.reshape(M_, C, C), v_beta.reshape(M_, C, Dv).float(),
            upper=False, unitriangular=True,
        ).to(dtype).reshape(N, H, C, Dv)
        k_cumdecay = torch.linalg.solve_triangular(
            L.reshape(M_, C, C), decayed_k_beta.reshape(M_, C, Dk).float(),
            upper=False, unitriangular=True,
        ).to(dtype).reshape(N, H, C, Dk)
    q = q_s
    k = k_s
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
    chunk_size=None,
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

    if chunk_size is None:
        chunk_size = int(os.environ.get("SM70_GDN_CHUNK_SIZE", _DEFAULT_CHUNK_SIZE))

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

# Let Unsloth's hybrid-packing probe recognize this as a boundary-aware
# accelerated GDN kernel (it implements the cu_seqlens contract directly).
chunk_gated_delta_rule_fp16._unsloth_varlen_accel = True


def _compiled_single():
    if _COMPILED_SINGLE[0] is None:
        _COMPILED_SINGLE[0] = torch.compile(
            _chunk_gated_delta_rule_single_impl, dynamic=False
        )
    return _COMPILED_SINGLE[0]
