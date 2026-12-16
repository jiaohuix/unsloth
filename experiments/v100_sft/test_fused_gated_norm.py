#!/usr/bin/env python3
"""Correctness + speed test for the fused SM70 RMSNormGated kernel."""
import json
import time

import torch
import torch.nn.functional as F

from unsloth.models._fused_ops_sm70 import _RMSNormGatedFunction


class Ref:
    def __init__(self, dim, eps=1e-6):
        self.weight = torch.nn.Parameter(torch.ones(dim, device="cuda", dtype=torch.float32))
        self.variance_epsilon = eps

    def forward(self, x, gate):
        dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(var + self.variance_epsilon)
        xf = self.weight * xf.to(dtype)
        xf = xf * F.silu(gate.float())
        return xf.to(dtype)


def bench(fn, iters=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    torch.manual_seed(0)
    out = []
    for rows, dim in ((16 * 512 * 16, 128), (16 * 512 * 16, 128)):
        x = torch.randn(rows, dim, device="cuda", dtype=torch.float16)
        g = torch.randn(rows, dim, device="cuda", dtype=torch.float16)
        w = torch.randn(dim, device="cuda", dtype=torch.float32) * 0.1 + 1.0
        dy = torch.randn_like(x)
        ref = Ref(dim)
        ref.weight.data.copy_(w)
        xr = x.clone().requires_grad_(True)
        gr = g.clone().requires_grad_(True)
        yr = ref.forward(xr, gr)
        yr.backward(dy.clone())
        xf = x.clone().requires_grad_(True)
        gf = g.clone().requires_grad_(True)
        wf = w.clone().requires_grad_(True)
        yf = _RMSNormGatedFunction.apply(xf, gf, wf, 1e-6)
        yf.backward(dy.clone())
        rel = lambda a, b: float((a - b).float().abs().max() / max(1e-12, b.float().abs().max()))
        reldx = rel(xf.grad, xr.grad)
        reldg = rel(gf.grad, gr.grad)
        reldw = rel(wf.grad, ref.weight.grad)
        max_abs = lambda a, b: float((a - b).float().abs().max())
        # Timing fwd and fwd+bwd (persistent overhead excluded)
        t_ref_f = bench(lambda: ref.forward(x, g), 10)
        t_fus_f = bench(lambda: _RMSNormGatedFunction.apply(x, g, w, 1e-6), 10)
        a = x.clone().requires_grad_(True)
        b = g.clone().requires_grad_(True)
        ww = w.clone().requires_grad_(True)
        def ref_step():
            a.grad = None
            b.grad = None
            ref.weight.grad = None
            yy = ref.forward(a, b)
            yy.backward(dy)
        def fus_step():
            a.grad = None
            b.grad = None
            ww.grad = None
            yy = _RMSNormGatedFunction.apply(a, b, ww, 1e-6)
            yy.backward(dy)
        t_ref_b = bench(ref_step, 5)
        t_fus_b = bench(fus_step, 5)
        out.append({
            "rows": rows, "dim": dim,
            "y_rel": rel(yf, yr),
            "dx_rel": reldx, "dg_rel": reldg, "dw_rel": reldw,
            "dx_max_abs": max_abs(xf.grad, xr.grad),
            "dg_max_abs": max_abs(gf.grad, gr.grad),
            "dw_max_abs": max_abs(wf.grad, ref.weight.grad),
            "fwd_ms_ref": t_ref_f * 1000, "fwd_ms_fused": t_fus_f * 1000,
            "fwd_speedup": t_ref_f / t_fus_f,
            "fb_ms_ref": t_ref_b * 1000, "fb_ms_fused": t_fus_b * 1000,
            "fb_speedup": t_ref_b / t_fus_b,
        })
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
