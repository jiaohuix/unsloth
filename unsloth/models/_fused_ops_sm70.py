"""SM70-safe fused Triton ops for Qwen3.5 training.

These kernels fuse small elementwise/reduction chains that otherwise launch
many PyTorch kernels per layer.  They are numerically matched to the
Qwen3.5 RMSNormGated reference (float32 mean/rsqrt, fp16 cast before the
weight multiply, SiLU gate in float32).
"""
import os

import torch
import triton
import triton.language as tl


def _launch(kernel, grid, args, n_tensors, constexprs, device, **options):
    """Use Unsloth's cached direct Triton launch when available."""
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
def _rmsnorm_gated_fwd(
    X, G, W, Y, INV,
    N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    eps: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    mask = (rows[:, None] < N) & (cols[None, :] < D)
    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=cols < D, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / D
    inv = tl.math.rsqrt(var + eps)
    n = x * inv[:, None]
    # Match the reference's cast of the normalized activation to input dtype
    # before multiplying by the (float32) weight.
    n_r = n.to(tl.float16).to(tl.float32)
    h = w[None, :] * n_r
    sig = 1.0 / (1.0 + tl.exp(-g))
    s = g * sig
    y = h * s
    tl.store(Y + rows[:, None] * D + cols[None, :], y.to(tl.float16), mask=mask)
    tl.store(INV + rows, inv, mask=rows < N)


@triton.jit
def _rmsnorm_gated_bwd(
    DY, X, G, W, INV, DX, DG, PARTIALS,
    N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    w = tl.load(W + cols, mask=col_mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    num_blocks = tl.cdiv(N, BLOCK_M)
    n_iters = tl.cdiv(num_blocks, nprog)
    for it in range(0, n_iters):
        rows = (pid + it * nprog) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = (rows[:, None] < N) & (cols[None, :] < D)
        x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        inv = tl.load(INV + rows, mask=rows < N, other=1.0)
        n = x * inv[:, None]
        # The forward's n_r is the value multiplied by W; use it for dW and h.
        n_r = n.to(tl.float16).to(tl.float32)
        h = w[None, :] * n_r
        sig = 1.0 / (1.0 + tl.exp(-g))
        s = g * sig
        ds = sig * (1.0 + g * (1.0 - sig))
        dh = dy * s
        dw_acc += tl.sum(dh * n_r, axis=0)
        ds_grad = dy * h
        dg = ds_grad * ds
        dn = dh * w[None, :]
        mean_dn_n = tl.sum(dn * n, axis=1) / D
        dx = inv[:, None] * (dn - n * mean_dn_n[:, None])
        tl.store(DX + rows[:, None] * D + cols[None, :], dx.to(tl.float16), mask=mask)
        tl.store(DG + rows[:, None] * D + cols[None, :], dg.to(tl.float16), mask=mask)
    tl.store(PARTIALS + pid * D + cols, dw_acc, mask=col_mask)


@triton.jit
def _sum_partials(P, DW, n_rows, D: tl.constexpr):
    col = tl.program_id(0)
    if col < D:
        acc = 0.0
        for i in range(0, n_rows):
            acc += tl.load(P + i * D + col)
        tl.store(DW + col, acc)


class _RMSNormGatedFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps):
        N, D = x.shape
        BLOCK_D = triton.next_power_of_2(D)
        # 8 rows x 4096 cols per program spills badly on V100; the measured
        # optimum is 1 row for D>=2048, 4 rows for D~1024, 8 below.
        BLOCK_M = 1 if BLOCK_D >= 2048 else (4 if BLOCK_D >= 1024 else 8)
        y = torch.empty_like(x)
        inv = torch.empty(N, dtype=torch.float32, device=x.device)
        grid = (triton.cdiv(N, BLOCK_M),)
        _launch(
            _rmsnorm_gated_fwd, grid,
            [x, gate, weight, y, inv, N], 5,
            dict(D=D, BLOCK_D=BLOCK_D, BLOCK_M=BLOCK_M, eps=float(eps)),
            x.device, num_warps=4,
        )
        ctx.save_for_backward(x, gate, weight, inv)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, gate, weight, inv = ctx.saved_tensors
        N, D = x.shape
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 1 if BLOCK_D >= 2048 else (4 if BLOCK_D >= 1024 else 8)
        dx = torch.empty_like(x)
        dg = torch.empty_like(gate)
        grid = (min(triton.cdiv(N, BLOCK_M), 1024),)
        partials = torch.empty((grid[0], D), dtype=torch.float32, device=x.device)
        _launch(
            _rmsnorm_gated_bwd, grid,
            [dy, x, gate, weight, inv, dx, dg, partials, N], 8,
            dict(D=D, BLOCK_D=BLOCK_D, BLOCK_M=BLOCK_M),
            x.device, num_warps=4,
        )
        if os.environ.get("UNSLOTH_SM70_PARTIAL_SUM_TORCH", "0") == "1":
            # torch.sum is 2-4x faster than the one-program-per-column Triton
            # reduction for these tall [<=1024, D] FP32 partial buffers.
            dw = partials.sum(dim=0)
        else:
            dw = torch.empty(D, dtype=torch.float32, device=x.device)
            _launch(
                _sum_partials, (D,), [partials, dw, grid[0]], 2, dict(D=D),
                x.device, num_warps=1,
            )
        if weight.dtype != torch.float32:
            dw = dw.to(weight.dtype)
        return dx, dg, dw, None


@triton.jit
def _l2norm_fwd(
    X, Y, INV,
    N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    eps: tl.constexpr,
    scale: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    mask = (rows[:, None] < N) & (cols[None, :] < D)
    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    ss = tl.sum(x * x, axis=1)
    inv = tl.math.rsqrt(ss + eps)
    y = x * (inv * scale)[:, None]
    tl.store(Y + rows[:, None] * D + cols[None, :], y.to(tl.float16), mask=mask)
    tl.store(INV + rows, inv, mask=rows < N)


@triton.jit
def _l2norm_bwd(
    DY, X, INV, DX,
    N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    scale: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    mask = (rows[:, None] < N) & (cols[None, :] < D)
    dy = tl.load(DY + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    inv = tl.load(INV + rows, mask=rows < N, other=0.0)
    d_inv = tl.sum(dy * x, axis=1)
    coef = d_inv * (-0.5) * inv * inv * inv
    dx = (dy * scale) * inv[:, None] + 2.0 * x * (coef * scale)[:, None]
    tl.store(DX + rows[:, None] * D + cols[None, :], dx.to(tl.float16), mask=mask)


class _L2NormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps, scale):
        shape = x.shape
        D = shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        N = x2.shape[0]
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 8
        y = torch.empty_like(x2)
        inv = torch.empty(N, dtype=torch.float32, device=x.device)
        _launch(
            _l2norm_fwd, (triton.cdiv(N, BLOCK_M),),
            [x2, y, inv, N], 3,
            dict(D=D, BLOCK_D=BLOCK_D, BLOCK_M=BLOCK_M,
                 eps=float(eps), scale=float(scale)),
            x.device, num_warps=4,
        )
        ctx.save_for_backward(x2, inv)
        ctx.shape = shape
        ctx.scale = float(scale)
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, inv = ctx.saved_tensors
        N, D = x2.shape
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 8
        dx = torch.empty_like(x2)
        _launch(
            _l2norm_bwd, (triton.cdiv(N, BLOCK_M),),
            [dy.reshape(-1, D), x2, inv, dx, N], 4,
            dict(D=D, BLOCK_D=BLOCK_D, BLOCK_M=BLOCK_M, scale=ctx.scale),
            x2.device, num_warps=4,
        )
        return dx.view(ctx.shape), None, None


def fused_l2norm(x, eps=1e-6, scale=1.0):
    return _L2NormFunction.apply(x, eps, scale)


@triton.jit
def _rmsnorm_fwd(
    X, W, Y, INV,
    N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    eps: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    mask = (rows[:, None] < N) & (cols[None, :] < D)
    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=cols < D, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / D
    inv = tl.math.rsqrt(var + eps)
    n = x * inv[:, None]
    y = n * (1.0 + w)[None, :]
    tl.store(Y + rows[:, None] * D + cols[None, :], y.to(tl.float16), mask=mask)
    tl.store(INV + rows, inv, mask=rows < N)


@triton.jit
def _rmsnorm_bwd(
    DY, X, W, INV, DX, PARTIALS,
    N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    w = tl.load(W + cols, mask=col_mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    num_blocks = tl.cdiv(N, BLOCK_M)
    n_iters = tl.cdiv(num_blocks, nprog)
    for it in range(0, n_iters):
        rows = (pid + it * nprog) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = (rows[:, None] < N) & (cols[None, :] < D)
        x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        inv = tl.load(INV + rows, mask=rows < N, other=0.0)
        n = x * inv[:, None]
        dw_acc += tl.sum(dy * n, axis=0)
        dn = dy * (1.0 + w)[None, :]
        mean_dn_n = tl.sum(dn * n, axis=1) / D
        dx = inv[:, None] * (dn - n * mean_dn_n[:, None])
        tl.store(DX + rows[:, None] * D + cols[None, :], dx.to(tl.float16), mask=mask)
    tl.store(PARTIALS + pid * D + cols, dw_acc, mask=col_mask)


class _RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        shape = x.shape
        D = shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        N = x2.shape[0]
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 8 if BLOCK_D <= 256 else 1
        y = torch.empty_like(x2)
        inv = torch.empty(N, dtype=torch.float32, device=x.device)
        _launch(
            _rmsnorm_fwd, (triton.cdiv(N, BLOCK_M),),
            [x2, weight, y, inv, N], 4,
            dict(D=D, BLOCK_D=BLOCK_D, BLOCK_M=BLOCK_M, eps=float(eps)),
            x.device, num_warps=4 if BLOCK_D <= 512 else 8,
        )
        ctx.save_for_backward(x2, weight, inv)
        ctx.shape = shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, weight, inv = ctx.saved_tensors
        N, D = x2.shape
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 8 if BLOCK_D <= 256 else 1
        dx = torch.empty_like(x2)
        grid = (min(triton.cdiv(N, BLOCK_M), 1024),)
        partials = torch.empty((grid[0], D), dtype=torch.float32, device=x2.device)
        _launch(
            _rmsnorm_bwd, grid,
            [dy.reshape(-1, D), x2, weight, inv, dx, partials, N], 6,
            dict(D=D, BLOCK_D=BLOCK_D, BLOCK_M=BLOCK_M),
            x2.device, num_warps=4 if BLOCK_D <= 512 else 8,
        )
        if os.environ.get("UNSLOTH_SM70_PARTIAL_SUM_TORCH", "0") == "1":
            dw = partials.sum(dim=0)
        else:
            dw = torch.empty(D, dtype=torch.float32, device=x2.device)
            _launch(
                _sum_partials, (D,), [partials, dw, grid[0]], 2, dict(D=D),
                x2.device, num_warps=1,
            )
        if weight.dtype != torch.float32:
            dw = dw.to(weight.dtype)
        return dx.view(ctx.shape), dw, None


def fused_rmsnorm(x, weight, eps=1e-6):
    return _RMSNormFunction.apply(x, weight, eps)


@triton.jit
def _transpose_bthd_fwd(
    X, Y,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    sB, sT, sH, sD,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bt = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    t = bt * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.arange(0, BLOCK_D)
    mask = (t[:, None] < T) & (d[None, :] < D)
    x = tl.load(
        X + b * sB + t[:, None] * sT + h * sH + d[None, :] * sD,
        mask=mask, other=0.0,
    )
    tl.store(
        Y + ((b * H + h) * T + t[:, None]) * D + d[None, :],
        x, mask=mask,
    )


@triton.jit
def _transpose_bthd_bwd(
    DY, DX,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    sB, sT, sH, sD,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # DY is [B, H, T, D] (possibly strided); DX is contiguous [B, T, H, D].
    bt = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    t = bt * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.arange(0, BLOCK_D)
    mask = (t[:, None] < T) & (d[None, :] < D)
    dy = tl.load(
        DY + b * sB + h * sH + t[:, None] * sT + d[None, :] * sD,
        mask=mask, other=0.0,
    )
    tl.store(
        DX + ((b * T + t[:, None]) * H + h) * D + d[None, :],
        dy, mask=mask,
    )


class _TransposeBTHD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        B, T, H, D = x.shape
        y = torch.empty((B, H, T, D), dtype=x.dtype, device=x.device)
        BLOCK_T = 16
        BLOCK_D = triton.next_power_of_2(D)
        sB, sT, sH, sD = x.stride()
        _transpose_bthd_fwd[(triton.cdiv(T, BLOCK_T), H, B)](
            x, y, T, H=H, D=D, sB=sB, sT=sT, sH=sH, sD=sD,
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D, num_warps=4,
        )
        return y

    @staticmethod
    def backward(ctx, dy):
        B, H, T, D = dy.shape
        dx = torch.empty((B, T, H, D), dtype=dy.dtype, device=dy.device)
        BLOCK_T = 16
        BLOCK_D = triton.next_power_of_2(D)
        sB, sH, sT, sD = dy.stride()
        _transpose_bthd_bwd[(triton.cdiv(T, BLOCK_T), H, B)](
            dy, dx, T, H=H, D=D, sB=sB, sT=sT, sH=sH, sD=sD,
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D, num_warps=4,
        )
        return dx


def fused_transpose_bthd(x):
    """[B,T,H,D] -> contiguous [B,H,T,D] with a tiled Triton copy."""
    if (
        x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.stride(-1) == 1
        and x.shape[-1] <= 1024
    ):
        return _TransposeBTHD.apply(x)
    return x.transpose(1, 2).contiguous()


@triton.jit
def _transpose_bth_fwd(
    X, Y,
    T,
    H: tl.constexpr,
    sB, sT, sH,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    bt = tl.program_id(0)
    bh = tl.program_id(1)
    b = tl.program_id(2)
    t = bt * BLOCK_T + tl.arange(0, BLOCK_T)
    h = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = (t[:, None] < T) & (h[None, :] < H)
    x = tl.load(X + b * sB + t[:, None] * sT + h[None, :] * sH, mask=mask, other=0.0)
    tl.store(Y + ((b * H + h[None, :]) * T + t[:, None]), x, mask=mask)


@triton.jit
def _transpose_bth_bwd(
    DY, DX,
    T,
    H: tl.constexpr,
    sB, sH, sT,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    bt = tl.program_id(0)
    bh = tl.program_id(1)
    b = tl.program_id(2)
    t = bt * BLOCK_T + tl.arange(0, BLOCK_T)
    h = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = (t[:, None] < T) & (h[None, :] < H)
    dy = tl.load(
        DY + b * sB + h[None, :] * sH + t[:, None] * sT,
        mask=mask, other=0.0,
    )
    tl.store(DX + ((b * T + t[:, None]) * H + h[None, :]), dy, mask=mask)


class _TransposeBTH(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        B, T, H = x.shape
        y = torch.empty((B, H, T), dtype=x.dtype, device=x.device)
        BLOCK_T, BLOCK_H = 16, 16
        sB, sT, sH = x.stride()
        _transpose_bth_fwd[(triton.cdiv(T, BLOCK_T), triton.cdiv(H, BLOCK_H), B)](
            x, y, T, H=H, sB=sB, sT=sT, sH=sH,
            BLOCK_T=BLOCK_T, BLOCK_H=BLOCK_H, num_warps=4,
        )
        return y

    @staticmethod
    def backward(ctx, dy):
        B, H, T = dy.shape
        dx = torch.empty((B, T, H), dtype=dy.dtype, device=dy.device)
        BLOCK_T, BLOCK_H = 16, 16
        sB, sH, sT = dy.stride()
        _transpose_bth_bwd[(triton.cdiv(T, BLOCK_T), triton.cdiv(H, BLOCK_H), B)](
            dy, dx, T, H=H, sB=sB, sH=sH, sT=sT,
            BLOCK_T=BLOCK_T, BLOCK_H=BLOCK_H, num_warps=4,
        )
        return dx


def fused_transpose_bth(x):
    """[B,T,H] -> contiguous [B,H,T] with a tiled Triton copy."""
    if (
        x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.stride(-1) == 1
    ):
        return _TransposeBTH.apply(x)
    return x.transpose(1, 2).contiguous()


@triton.jit
def _pairwise_decay_fwd(CUM, OUT, C: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.arange(0, BLOCK_C)
    j = tl.arange(0, BLOCK_C)
    ci = tl.load(CUM + pid * C + i, mask=i < C, other=0.0).to(tl.float32)
    cj = tl.load(CUM + pid * C + j, mask=j < C, other=0.0).to(tl.float32)
    mask = (i[:, None] >= j[None, :]) & (i[:, None] < C) & (j[None, :] < C)
    diff = tl.where(mask, ci[:, None] - cj[None, :], -float("inf"))
    p = tl.exp(diff)
    tl.store(
        OUT + pid * C * C + i[:, None] * C + j[None, :],
        p.to(tl.float16), mask=(i[:, None] < C) & (j[None, :] < C),
    )


@triton.jit
def _pairwise_decay_bwd(DP, CUM, DC, C: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.arange(0, BLOCK_C)
    j = tl.arange(0, BLOCK_C)
    ci = tl.load(CUM + pid * C + i, mask=i < C, other=0.0).to(tl.float32)
    cj = tl.load(CUM + pid * C + j, mask=j < C, other=0.0).to(tl.float32)
    mask = (i[:, None] >= j[None, :]) & (i[:, None] < C) & (j[None, :] < C)
    diff = tl.where(mask, ci[:, None] - cj[None, :], -float("inf"))
    p = tl.exp(diff)
    dp = tl.load(
        DP + pid * C * C + i[:, None] * C + j[None, :],
        mask=(i[:, None] < C) & (j[None, :] < C), other=0.0,
    ).to(tl.float32)
    prod = tl.where(mask, dp * p, 0.0)
    row = tl.sum(prod, axis=1)
    col = tl.sum(prod, axis=0)
    dc = row - col
    tl.store(DC + pid * C + i, dc, mask=i < C)


class _PairwiseDecayFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cum_decay):
        C = cum_decay.shape[-1]
        if C > 64 or cum_decay.dtype != torch.float32 or not cum_decay.is_contiguous():
            raise RuntimeError("fused pairwise decay requires contiguous fp32 and C <= 64")
        mats = cum_decay.numel() // C
        out = torch.empty(mats, C, C, dtype=torch.float16, device=cum_decay.device)
        BLOCK_C = triton.next_power_of_2(C)
        _launch(
            _pairwise_decay_fwd, (mats,), [cum_decay, out], 2,
            dict(C=C, BLOCK_C=BLOCK_C), cum_decay.device, num_warps=8,
        )
        ctx.save_for_backward(cum_decay)
        ctx.mats = mats
        ctx.C = C
        return out.view(*cum_decay.shape[:-1], C, C)

    @staticmethod
    def backward(ctx, dp):
        (cum_decay,) = ctx.saved_tensors
        C, mats = ctx.C, ctx.mats
        dc = torch.empty_like(cum_decay)
        BLOCK_C = triton.next_power_of_2(C)
        _launch(
            _pairwise_decay_bwd, (mats,),
            [dp.contiguous(), cum_decay, dc], 3,
            dict(C=C, BLOCK_C=BLOCK_C), cum_decay.device, num_warps=8,
        )
        return dc


def fused_pairwise_decay(cum_decay, out_dtype=torch.float16):
    """exp(cum_i - cum_j) for i>=j, 0 above, fp16 output; fp32 cum input."""
    if (
        cum_decay.is_cuda
        and cum_decay.dtype == torch.float32
        and cum_decay.is_contiguous()
        and cum_decay.shape[-1] <= 64
        and out_dtype == torch.float16
    ):
        return _PairwiseDecayFunction.apply(cum_decay)
    C = cum_decay.shape[-1]
    upper = torch.ones(C, C, device=cum_decay.device, dtype=torch.bool).triu(1)
    p = (
        (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2))
        .masked_fill(upper, float("-inf"))
        .exp()
    )
    return p.to(out_dtype)


@triton.jit
def _swiglu_fwd(
    G, U, Y, N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    cols = blk * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < D
    g = tl.load(G + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    y = g * sig * u
    tl.store(Y + row * D + cols, y.to(tl.float16), mask=mask)


@triton.jit
def _swiglu_bwd(
    DY, G, U, DG, DU, N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    cols = blk * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < D
    g = tl.load(G + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    silu = g * sig
    dsilu = sig * (1.0 + g * (1.0 - sig))
    dg = dy * u * dsilu
    du = dy * silu
    tl.store(DG + row * D + cols, dg.to(tl.float16), mask=mask)
    tl.store(DU + row * D + cols, du.to(tl.float16), mask=mask)


class _SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, u):
        shape = g.shape
        D = shape[-1]
        g2 = g.reshape(-1, D)
        u2 = u.reshape(-1, D)
        N = g2.shape[0]
        y = torch.empty_like(g2)
        BLOCK_D = min(triton.next_power_of_2(D), 1024)
        _launch(
            _swiglu_fwd, (N, triton.cdiv(D, BLOCK_D)), [g2, u2, y, N], 3,
            dict(D=D, BLOCK_D=BLOCK_D), g.device, num_warps=4,
        )
        ctx.save_for_backward(g2, u2)
        ctx.shape = shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        g2, u2 = ctx.saved_tensors
        N, D = g2.shape
        dy2 = dy.reshape(-1, D)
        dg = torch.empty_like(g2)
        du = torch.empty_like(u2)
        BLOCK_D = min(triton.next_power_of_2(D), 1024)
        _launch(
            _swiglu_bwd, (N, triton.cdiv(D, BLOCK_D)), [dy2, g2, u2, dg, du, N], 5,
            dict(D=D, BLOCK_D=BLOCK_D), g2.device, num_warps=4,
        )
        return dg.view(ctx.shape), du.view(ctx.shape)


def fused_swiglu(g, u):
    if (
        g.is_cuda and u.is_cuda
        and g.dtype == torch.float16 and u.dtype == torch.float16
        and g.shape == u.shape
        and g.numel() > 0
        and g.stride(-1) == 1 and u.stride(-1) == 1
        and g.shape[-1] <= 8192
    ):
        return _SwiGLUFunction.apply(g, u)
    return torch.nn.functional.silu(g) * u


def _mlp_forward(self, x):
    gate = self.gate_proj(x)
    up = self.up_proj(x)
    if (
        gate.is_cuda
        and gate.dtype == torch.float16
        and up.dtype == torch.float16
    ):
        hidden = fused_swiglu(gate, up)
    else:
        hidden = self.act_fn(gate) * up
    return self.down_proj(hidden)


def _mlp_fused_lora_forward(self, x):
    projs = (self.gate_proj, self.up_proj, self.down_proj)
    if all(
        hasattr(p, "lora_A") and hasattr(p, "lora_B") and hasattr(p, "base_layer")
        for p in projs
    ):
        # Unsloth's fused MLP kernel handles dense 16-bit (and bnb 4-bit)
        # frozen bases; bitsandbytes int8 exposes a raw int8 weight without a
        # quant_state and must use the PEFT/base forward instead.
        if any(
            getattr(getattr(p.base_layer, "weight", None), "dtype", None)
            == torch.int8
            for p in projs
        ):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        from unsloth.kernels.fast_lora import apply_lora_mlp_swiglu
        return apply_lora_mlp_swiglu(self, x)
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _InvTriangularSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, L, RHS):
        # L: [N, C, C] unit lower triangular float32; RHS: [N, C, R] float32.
        N, C, _ = L.shape
        eye = torch.eye(C, dtype=torch.float32, device=L.device).expand(N, C, C)
        Linv = torch.linalg.solve_triangular(
            L, eye, upper=False, unitriangular=True
        )
        X = torch.bmm(Linv, RHS)
        ctx.save_for_backward(Linv, X)
        return X

    @staticmethod
    def backward(ctx, dX):
        Linv, X = ctx.saved_tensors
        dRHS = torch.bmm(Linv.transpose(1, 2), dX)
        dL = -torch.bmm(dRHS, X.transpose(1, 2))
        dL.tril_(diagonal=-1)
        return dL, dRHS


class _InvTriangularSolvePair(torch.autograd.Function):
    """Two RHS solves sharing one inverse, without concatenating the RHS."""

    @staticmethod
    def forward(ctx, L, R1, R2):
        N, C, _ = L.shape
        eye = torch.eye(C, dtype=torch.float32, device=L.device).expand(N, C, C)
        Linv = torch.linalg.solve_triangular(
            L, eye, upper=False, unitriangular=True
        )
        X1 = torch.bmm(Linv, R1)
        X2 = torch.bmm(Linv, R2)
        ctx.save_for_backward(Linv, X1, X2)
        return X1, X2

    @staticmethod
    def backward(ctx, dX1, dX2):
        Linv, X1, X2 = ctx.saved_tensors
        dR1 = torch.bmm(Linv.transpose(1, 2), dX1)
        dR2 = torch.bmm(Linv.transpose(1, 2), dX2)
        # beta=-1/alpha=-1 folds the final addition and negation into one
        # baddbmm instead of a separate add + neg pass over [N,C,C].
        dL = torch.baddbmm(
            torch.bmm(dR1, X1.transpose(1, 2)),
            dR2, X2.transpose(1, 2),
            beta=-1.0, alpha=-1.0,
        )
        dL.tril_(diagonal=-1)
        return dL, dR1, dR2


def fused_inv_tri_solve_pair(L, R1, R2):
    """Two unit-lower solves sharing inverse computation and backward."""
    if (
        L.is_cuda and R1.is_cuda and R2.is_cuda
        and L.dtype == torch.float32
        and R1.dtype == torch.float32 and R2.dtype == torch.float32
        and L.ndim == 3 and R1.ndim == 3 and R2.ndim == 3
        and L.shape[-1] <= 128
        and L.shape[0] == R1.shape[0] == R2.shape[0]
        and L.shape[1] == R1.shape[1] == R2.shape[1]
        and R1.shape[-1] == R2.shape[-1]
        and L.is_contiguous() and R1.is_contiguous() and R2.is_contiguous()
    ):
        return _InvTriangularSolvePair.apply(L, R1, R2)
    return (
        torch.linalg.solve_triangular(L, R1, upper=False, unitriangular=True),
        torch.linalg.solve_triangular(L, R2, upper=False, unitriangular=True),
    )


def fused_inv_tri_solve(L, RHS):
    """Solve unit-lower L X = RHS via a cached inverse and GEMM."""
    if (
        L.is_cuda and RHS.is_cuda
        and L.dtype == torch.float32 and RHS.dtype == torch.float32
        and L.ndim == 3 and RHS.ndim == 3
        and L.shape[-1] <= 128 and L.shape[0] == RHS.shape[0]
        and L.shape[1] == RHS.shape[1]
        and L.is_contiguous() and RHS.is_contiguous()
    ):
        return _InvTriangularSolve.apply(L, RHS)
    return torch.linalg.solve_triangular(
        L, RHS, upper=False, unitriangular=True
    )


def _rmsnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    weight = self.weight
    if (
        x.is_cuda
        and x.dtype == torch.float16
        and weight.dtype == torch.float32
        and weight.shape[-1] == x.shape[-1]
    ):
        return _RMSNormFunction.apply(x, weight, self.eps)
    return _rmsnorm_reference(self, x)


def _rmsnorm_reference(self, x):
    dtype = x.dtype
    xf = x.float()
    n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
    out = n * (1.0 + self.weight.float())
    return out.to(dtype)


def _rmsnorm_gated_forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Drop-in forward for transformers' Qwen3_5RMSNormGated."""
    weight = self.weight
    if (
        hidden_states.is_cuda
        and gate.is_cuda
        and hidden_states.dtype == torch.float16
        and gate.dtype == torch.float16
        and weight.dtype == torch.float32
    ):
        shape = hidden_states.shape
        x2 = hidden_states.reshape(-1, shape[-1])
        g2 = gate.reshape(-1, gate.shape[-1])
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        if not g2.is_contiguous():
            g2 = g2.contiguous()
        y = _RMSNormGatedFunction.apply(x2, g2, weight, self.variance_epsilon)
        return y.view(shape)
    return _rmsnorm_gated_reference(self, hidden_states, gate)


def _rmsnorm_gated_reference(self, hidden_states, gate):
    input_dtype = hidden_states.dtype
    x = hidden_states.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + self.variance_epsilon)
    x = self.weight * x.to(input_dtype)
    x = x * torch.nn.functional.silu(gate.to(torch.float32))
    return x.to(input_dtype)


_PATCHED = False


def patch_fused_gdn_ops():
    """Replace Qwen3.5 norm-gated forward with the fused Triton implementation."""
    global _PATCHED
    if _PATCHED:
        return True
    import importlib

    mod = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    cls = getattr(mod, "Qwen3_5RMSNormGated", None)
    if cls is None:
        return False
    cls.forward = _rmsnorm_gated_forward
    if os.environ.get("UNSLOTH_SM70_FUSED_RMSNORM", "1") != "0":
        cls2 = getattr(mod, "Qwen3_5RMSNorm", None)
        if cls2 is not None:
            cls2.forward = _rmsnorm_forward
    if os.environ.get("UNSLOTH_SM70_FUSED_SWIGLU", "0") == "1":
        cls3 = getattr(mod, "Qwen3_5MLP", None)
        if cls3 is not None:
            cls3.forward = _mlp_forward
    elif os.environ.get("UNSLOTH_SM70_FUSED_MLP_LORA", "1") != "0":
        cls3 = getattr(mod, "Qwen3_5MLP", None)
        if cls3 is not None:
            cls3.forward = _mlp_fused_lora_forward
    _PATCHED = True
    return True
