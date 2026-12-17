"""Fused SM70 GDN input transpose + pad + Q/K L2-norm with manual backward.

Reads contiguous-last-dim [B,T,H,D] projections and writes padded chunk
layout [B,H,N,C,D] (beta/g as [B,H,N,C]) with the same FP16 L2-norm
rounding and zero padding as the reference path.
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


def eligible(query, key, value, beta, g, use_qk_l2norm):
    if not (
        query.is_cuda
        and query.dtype == torch.float16
        and key.dtype == torch.float16
        and value.dtype == torch.float16
        and beta.dtype == torch.float16
        and g.dtype == torch.float32
        and query.dim() == 4
        and key.shape == query.shape
        and value.shape[:3] == query.shape[:3]
        and value.shape[-1] == query.shape[-1]
        and query.shape[-1] <= 128
        and beta.is_contiguous()
        and g.is_contiguous()
        and beta.shape == query.shape[:3]
        and g.shape == query.shape[:3]
        and query.stride(-1) == 1
        and key.stride(-1) == 1
        and value.stride(-1) == 1
    ):
        return False
    return True


@triton.jit
def _inprep_qk_fwd(
    Q, K, QP, KP,
    B, T, H,
    sQB, sQT, sQH,
    sKB, sKT, sKH,
    TP,
    C: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NORM: tl.constexpr,
    SCALE_Q: tl.constexpr,
    eps: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    bh = rows // TP
    t = rows % TP
    b = bh // H
    h = bh % H
    valid = (rows < B * H * TP) & (t < T)
    mask = valid[:, None] & (cols[None, :] < D)
    out_off = rows[:, None] * D + cols[None, :]
    q_off = b[:, None] * sQB + t[:, None] * sQT + h[:, None] * sQH + cols[None, :]
    k_off = b[:, None] * sKB + t[:, None] * sKT + h[:, None] * sKH + cols[None, :]
    q = tl.load(Q + q_off, mask=mask, other=0.0).to(tl.float32)
    k = tl.load(K + k_off, mask=mask, other=0.0).to(tl.float32)
    if NORM:
        qss = tl.sum(q * q, axis=1)
        qinv = tl.math.rsqrt(qss + eps)
        qo = q * (qinv * SCALE_Q)[:, None]
        kss = tl.sum(k * k, axis=1)
        kinv = tl.math.rsqrt(kss + eps)
        ko = k * kinv[:, None]
    else:
        qo = q * SCALE_Q
        ko = k
    tl.store(QP + out_off, qo.to(tl.float16), mask=(rows[:, None] < B * H * TP) & (cols[None, :] < D))
    tl.store(KP + out_off, ko.to(tl.float16), mask=(rows[:, None] < B * H * TP) & (cols[None, :] < D))


@triton.jit
def _inprep_vbg_fwd(
    V, BETA, G, VP, BP, GP,
    B, T, H,
    sVB, sVT, sVH,
    TP,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    bh = rows // TP
    t = rows % TP
    b = bh // H
    h = bh % H
    valid = (rows < B * H * TP) & (t < T)
    vmask = valid[:, None] & (cols[None, :] < D)
    v_off = b[:, None] * sVB + t[:, None] * sVT + h[:, None] * sVH + cols[None, :]
    v = tl.load(V + v_off, mask=vmask, other=0.0)
    in_idx = (b * T + t) * H + h
    beta = tl.load(BETA + in_idx, mask=valid, other=0.0).to(tl.float16)
    g = tl.load(G + in_idx, mask=valid, other=0.0).to(tl.float32)
    out_off = rows[:, None] * D + cols[None, :]
    tl.store(VP + out_off, v, mask=(rows[:, None] < B * H * TP) & (cols[None, :] < D))
    tl.store(BP + rows, beta, mask=rows < B * H * TP)
    tl.store(GP + rows, g, mask=rows < B * H * TP)


@triton.jit
def _inprep_qk_bwd(
    Q, K, DQP, DKP, DQ, DK,
    B, T, H,
    sQB, sQT, sQH,
    sKB, sKT, sKH,
    TP,
    C: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NORM: tl.constexpr,
    SCALE_Q: tl.constexpr,
    eps: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    M0 = B * T * H
    valid = rows < M0
    h = rows % H
    tmp = rows // H
    t = tmp % T
    b = tmp // T
    q_off = b[:, None] * sQB + t[:, None] * sQT + h[:, None] * sQH + cols[None, :]
    k_off = b[:, None] * sKB + t[:, None] * sKT + h[:, None] * sKH + cols[None, :]
    mask = valid[:, None] & (cols[None, :] < D)
    q = tl.load(Q + q_off, mask=mask, other=0.0).to(tl.float32)
    k = tl.load(K + k_off, mask=mask, other=0.0).to(tl.float32)
    pad_row = (b * H + h) * TP + t
    pad_off = pad_row[:, None] * D + cols[None, :]
    dq_in = tl.load(DQP + pad_off, mask=mask, other=0.0).to(tl.float32)
    dk_in = tl.load(DKP + pad_off, mask=mask, other=0.0).to(tl.float32)
    if NORM:
        qss = tl.sum(q * q, axis=1)
        qinv = tl.math.rsqrt(qss + eps)
        q_d_inv = tl.sum(dq_in * q, axis=1)
        q_coef = q_d_inv * (-0.5) * qinv * qinv * qinv
        dq = dq_in * (qinv * SCALE_Q)[:, None] + q * (2.0 * q_coef * SCALE_Q)[:, None]
        kss = tl.sum(k * k, axis=1)
        kinv = tl.math.rsqrt(kss + eps)
        k_d_inv = tl.sum(dk_in * k, axis=1)
        k_coef = k_d_inv * (-0.5) * kinv * kinv * kinv
        dk = dk_in * kinv[:, None] + k * (2.0 * k_coef)[:, None]
    else:
        dq = dq_in * SCALE_Q
        dk = dk_in
    out_off = rows[:, None] * D + cols[None, :]
    tl.store(DQ + out_off, dq.to(tl.float16), mask=mask)
    tl.store(DK + out_off, dk.to(tl.float16), mask=mask)


@triton.jit
def _inprep_vbg_bwd(
    DVP, DBP, DGP, DV, DBETA, DG,
    B, T, H,
    TP,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    M0 = B * T * H
    valid = rows < M0
    mask = valid[:, None] & (cols[None, :] < D)
    h = rows % H
    tmp = rows // H
    t = tmp % T
    b = tmp // T
    pad_row = (b * H + h) * TP + t
    pad_off = pad_row[:, None] * D + cols[None, :]
    dv = tl.load(DVP + pad_off, mask=mask, other=0.0)
    db = tl.load(DBP + pad_row, mask=valid, other=0.0)
    dg = tl.load(DGP + pad_row, mask=valid, other=0.0)
    out_off = rows[:, None] * D + cols[None, :]
    tl.store(DV + out_off, dv, mask=mask)
    tl.store(DBETA + rows, db, mask=valid)
    tl.store(DG + rows, dg, mask=valid)


def _contig(x):
    return x if x.is_contiguous() else x.contiguous()


class _GDNInputPrep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, beta, g, l2norm):
        B, T, H, D = query.shape
        C = 64
        pad = (C - T % C) % C
        TP = T + pad
        NC = TP // C
        qp = torch.empty((B, H, TP, D), dtype=query.dtype, device=query.device)
        kp = torch.empty_like(qp)
        vp = torch.empty_like(qp)
        bp = torch.empty((B, H, TP), dtype=torch.float16, device=query.device)
        gp = torch.empty((B, H, TP), dtype=torch.float32, device=query.device)
        scale_q = float(D ** -0.5)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 4 if BLOCK_D >= 128 else 8
        nrows = B * H * TP
        _launch(
            _inprep_qk_fwd,
            (triton.cdiv(nrows, BLOCK_M),),
            [
                query, key, qp, kp, B, T, H,
                query.stride(0), query.stride(1), query.stride(2),
                key.stride(0), key.stride(1), key.stride(2),
                TP,
            ],
            4,
            dict(
                C=C, D=D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
                NORM=bool(l2norm), SCALE_Q=scale_q, eps=1e-6,
            ),
            query.device,
            num_warps=4,
        )
        _launch(
            _inprep_vbg_fwd,
            (triton.cdiv(nrows, BLOCK_M),),
            [
                value, beta, g, vp, bp, gp, B, T, H,
                value.stride(0), value.stride(1), value.stride(2),
                TP,
            ],
            6,
            dict(D=D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D),
            query.device,
            num_warps=4,
        )
        ctx.save_for_backward(query, key)
        ctx.meta = (
            B, T, H, D, TP, NC, bool(l2norm), scale_q,
            query.stride(0), query.stride(1), query.stride(2),
            key.stride(0), key.stride(1), key.stride(2),
        )
        return (
            qp.view(B, H, NC, C, D),
            kp.view(B, H, NC, C, D),
            vp.view(B, H, NC, C, D),
            bp.view(B, H, NC, C),
            gp.view(B, H, NC, C),
        )

    @staticmethod
    def backward(ctx, dqp, dkp, dvp, dbp, dgp):
        query, key = ctx.saved_tensors
        (
            B, T, H, D, TP, NC, l2norm, scale_q,
            sQB, sQT, sQH, sKB, sKT, sKH,
        ) = ctx.meta
        dqp = _contig(dqp)
        dkp = _contig(dkp)
        dvp = _contig(dvp)
        dbp = _contig(dbp)
        dgp = _contig(dgp)
        dq = torch.empty((B, T, H, D), dtype=query.dtype, device=query.device)
        dk = torch.empty_like(dq)
        dv = torch.empty_like(dq)
        dbeta = torch.empty((B, T, H), dtype=torch.float16, device=query.device)
        dg = torch.empty((B, T, H), dtype=torch.float32, device=query.device)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 4 if BLOCK_D >= 128 else 8
        nrows = B * T * H
        _launch(
            _inprep_qk_bwd,
            (triton.cdiv(nrows, BLOCK_M),),
            [
                query, key, dqp, dkp, dq, dk,
                B, T, H, sQB, sQT, sQH, sKB, sKT, sKH, TP,
            ],
            6,
            dict(
                C=64, D=D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
                NORM=l2norm, SCALE_Q=scale_q, eps=1e-6,
            ),
            query.device,
            num_warps=4,
        )
        _launch(
            _inprep_vbg_bwd,
            (triton.cdiv(nrows, BLOCK_M),),
            [
                dvp, dbp, dgp, dv, dbeta, dg, B, T, H, TP,
            ],
            6,
            dict(D=D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D),
            query.device,
            num_warps=4,
        )
        return dq, dk, dv, dbeta, dg, None


def prepare(query, key, value, beta, g, l2norm):
    return _GDNInputPrep.apply(query, key, value, beta, g, bool(l2norm))
