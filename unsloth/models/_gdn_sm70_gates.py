"""Fused SM70 GDN chunk gate/beta preparation with manual backward.

Fuses the per-chunk FP16 beta/gate products (k_beta, v_beta, decayed_k_beta,
q_s, k_s, chunk_decay) into one forward Triton pass and two backward passes.
All gates/decays stay FP32 and are rounded to FP16 at the same points as the
reference implementation.
"""
import torch
import triton
import triton.language as tl


def _launch(kernel, grid, args, n_tensors, constexprs, device, **options):
    try:
        from unsloth.kernels.triton_launch import launch
    except Exception:
        kernel[grid](*args, **constexprs, **options)
        return
    idx = device.index
    if idx is None:
        idx = torch.cuda.current_device()
    launch(kernel, grid, args, n_tensors, constexprs, idx, **options)


@triton.jit
def _gdn_gates_fwd(
    Q, K, V, BETA, CUM,
    KB, VB, DKB, QS, KS, CD,
    M,
    C: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    valid = rows < M
    mask = valid[:, None] & (cols[None, :] < D)
    row_off = rows[:, None] * D + cols[None, :]
    cum = tl.load(CUM + rows, mask=valid, other=0.0).to(tl.float32)
    last_idx = (rows // C) * C + (C - 1)
    c_last = tl.load(CUM + last_idx, mask=valid, other=0.0).to(tl.float32)
    beta = tl.load(BETA + rows, mask=valid, other=0.0).to(tl.float32)
    q = tl.load(Q + row_off, mask=mask, other=0.0).to(tl.float32)
    k = tl.load(K + row_off, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(V + row_off, mask=mask, other=0.0).to(tl.float32)

    e = tl.exp(cum)
    e_h = e.to(tl.float16)
    e_hf = e_h.to(tl.float32)
    kg = tl.exp(c_last - cum)
    kg_h = kg.to(tl.float16)
    kg_f = kg_h.to(tl.float32)
    kb = (k * beta[:, None]).to(tl.float16)
    kb_f = kb.to(tl.float32)
    vb = (v * beta[:, None]).to(tl.float16)
    dkb = (kb_f * e_hf[:, None]).to(tl.float16)
    qs = (q * e_hf[:, None]).to(tl.float16)
    ks = (k * kg_f[:, None]).to(tl.float16)

    tl.store(KB + row_off, kb, mask=mask)
    tl.store(VB + row_off, vb, mask=mask)
    tl.store(DKB + row_off, dkb, mask=mask)
    tl.store(QS + row_off, qs, mask=mask)
    tl.store(KS + row_off, ks, mask=mask)
    cd = tl.exp(c_last).to(tl.float16)
    is_last = (rows % C) == (C - 1)
    tl.store(CD + (rows // C), cd, mask=valid & is_last)


@triton.jit
def _gdn_gates_bwd(
    Q, K, V, BETA, CUM,
    DKB, DVB, DDKB, DQS, DKS,
    DQ, DK, DV, DBETA, DCUM, G,
    M,
    s_dkb, s_dvb, s_ddkb, s_dqs, s_dks,
    C: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    valid = rows < M
    mask = valid[:, None] & (cols[None, :] < D)
    row_off = rows[:, None] * D + cols[None, :]
    cum = tl.load(CUM + rows, mask=valid, other=0.0).to(tl.float32)
    last_idx = (rows // C) * C + (C - 1)
    c_last = tl.load(CUM + last_idx, mask=valid, other=0.0).to(tl.float32)
    beta = tl.load(BETA + rows, mask=valid, other=0.0).to(tl.float32)
    q = tl.load(Q + row_off, mask=mask, other=0.0).to(tl.float32)
    k = tl.load(K + row_off, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(V + row_off, mask=mask, other=0.0).to(tl.float32)
    dkb_in = tl.load(
        DKB + rows[:, None] * s_dkb + cols[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    dvb = tl.load(
        DVB + rows[:, None] * s_dvb + cols[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    ddkb = tl.load(
        DDKB + rows[:, None] * s_ddkb + cols[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    dqs = tl.load(
        DQS + rows[:, None] * s_dqs + cols[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    dks = tl.load(
        DKS + rows[:, None] * s_dks + cols[None, :], mask=mask, other=0.0
    ).to(tl.float32)

    e = tl.exp(cum)
    e_h = e.to(tl.float16).to(tl.float32)
    kg = tl.exp(c_last - cum)
    kg_f = kg.to(tl.float16).to(tl.float32)
    kb_f = (k * beta[:, None]).to(tl.float16).to(tl.float32)

    dkb = dkb_in + ddkb * e_h[:, None]
    dq = dqs * e_h[:, None]
    dk = dks * kg_f[:, None] + dkb * beta[:, None]
    dv = dvb * beta[:, None]
    dbeta = tl.sum(dkb * k + dvb * v, axis=1)
    d_e = tl.sum(dqs * q + ddkb * kb_f, axis=1)
    d_kg = tl.sum(dks * k, axis=1)
    d_cum = d_e * e - d_kg * kg
    g = d_kg * kg

    tl.store(DQ + row_off, dq.to(tl.float16), mask=mask)
    tl.store(DK + row_off, dk.to(tl.float16), mask=mask)
    tl.store(DV + row_off, dv.to(tl.float16), mask=mask)
    tl.store(DBETA + rows, dbeta.to(tl.float16), mask=valid)
    tl.store(DCUM + rows, d_cum, mask=valid)
    tl.store(G + rows, g, mask=valid)


@triton.jit
def _gdn_gates_bwd_reduce(
    DCUM, G, DCD, CUM,
    C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, C)
    base = pid * C
    g = tl.load(G + base + offs).to(tl.float32)
    last = base + (C - 1)
    old = tl.load(DCUM + last).to(tl.float32)
    c_last = tl.load(CUM + last).to(tl.float32)
    dcd = tl.load(DCD + pid).to(tl.float32)
    s = tl.sum(g, axis=0)
    tl.store(DCUM + last, old + s + dcd * tl.exp(c_last))


def eligible(q, k, v, beta, cum):
    return (
        q.is_cuda
        and q.dtype == torch.float16
        and k.dtype == torch.float16
        and v.dtype == torch.float16
        and beta.dtype == torch.float16
        and cum.dtype == torch.float32
        and q.dim() == 5
        and q.shape[1] == v.shape[1]
        and q.shape[-1] == v.shape[-1]
        and q.shape[-1] <= 128
        and q.shape[-2] == 64
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and beta.is_contiguous()
        and cum.is_contiguous()
    )


class _GDNGatePrep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, beta, cum):
        B, H, N, C, D = q.shape
        M = B * H * N * C
        kb = torch.empty_like(q)
        vb = torch.empty_like(v)
        dkb = torch.empty_like(q)
        qs = torch.empty_like(q)
        ks = torch.empty_like(q)
        cd = torch.empty((B, H, N), dtype=q.dtype, device=q.device)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 4 if BLOCK_D >= 128 else 8
        _launch(
            _gdn_gates_fwd,
            (triton.cdiv(M, BLOCK_M),),
            [q, k, v, beta, cum, kb, vb, dkb, qs, ks, cd, M],
            11,
            dict(C=C, D=D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D),
            q.device,
            num_warps=4,
        )
        ctx.save_for_backward(q, k, v, beta, cum)
        ctx.shape = (B, H, N)
        return kb, vb, dkb, qs, ks, cd

    @staticmethod
    def backward(ctx, dkb, dvb, ddkb, dqs, dks, dcd):
        q, k, v, beta, cum = ctx.saved_tensors
        B, H, N = ctx.shape
        C, D = q.shape[-2:]
        M = B * H * N * C
        if dkb is None:
            dkb = torch.zeros_like(q)
        if dvb is None:
            dvb = torch.zeros_like(v)
        if ddkb is None:
            ddkb = torch.zeros_like(q)
        if dqs is None:
            dqs = torch.zeros_like(q)
        if dks is None:
            dks = torch.zeros_like(q)
        if dcd is None:
            dcd = torch.zeros((B, H, N), dtype=q.dtype, device=q.device)
        dkb, s_dkb = _prepare_grad(dkb, q)
        dvb, s_dvb = _prepare_grad(dvb, v)
        ddkb, s_ddkb = _prepare_grad(ddkb, q)
        dqs, s_dqs = _prepare_grad(dqs, q)
        dks, s_dks = _prepare_grad(dks, q)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dbeta = torch.empty_like(beta)
        dcum = torch.empty_like(cum)
        g = torch.empty(M, dtype=torch.float32, device=q.device)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 4 if BLOCK_D >= 128 else 8
        _launch(
            _gdn_gates_bwd,
            (triton.cdiv(M, BLOCK_M),),
            [
                q, k, v, beta, cum, dkb, dvb, ddkb, dqs, dks,
                dq, dk, dv, dbeta, dcum, g, M,
                s_dkb, s_dvb, s_ddkb, s_dqs, s_dks,
            ],
            16,
            dict(C=C, D=D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D),
            q.device,
            num_warps=4,
        )
        _launch(
            _gdn_gates_bwd_reduce,
            (B * H * N,),
            [dcum, g, dcd.contiguous(), cum],
            4,
            dict(C=C),
            q.device,
            num_warps=1,
        )
        return dq, dk, dv, dbeta, dcum


def _prepare_grad(grad, like):
    """Allow row-strided views from split/cat; normalize anything else."""
    if grad.stride(-1) != 1:
        grad = grad.contiguous()
    B, H, N, C, D = like.shape
    sr = grad.stride(-2)
    if (
        grad.stride(2) != C * sr
        or grad.stride(1) != N * C * sr
        or grad.stride(0) != H * N * C * sr
        or grad.stride(3) != sr
    ):
        grad = grad.contiguous()
        sr = grad.stride(-2)
    return grad, sr


def gate_prep(q, k, v, beta, cum):
    return _GDNGatePrep.apply(q, k, v, beta, cum)
