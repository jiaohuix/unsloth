#!/usr/bin/env python3
"""Correctness + speed test for the fused SM70 zero-centred RMSNorm kernel."""
import json
import time

import torch

from unsloth.models._fused_ops_sm70 import fused_rmsnorm


def ref_norm(x, w, eps=1e-6):
    xf = x.float()
    n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (n * (1.0 + w.float())).to(x.dtype)


def bench(fn, iters=15):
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
    for rows, dim in ((16 * 512, 1024), (16 * 512 * 8, 256), (16 * 512 *2, 256)):
        x = torch.randn(rows, dim, device="cuda", dtype=torch.float16)
        w = torch.randn(dim, device="cuda", dtype=torch.float32) * 0.02
        dy = torch.randn_like(x)
        a = x.clone().requires_grad_(True)
        b = x.clone().requires_grad_(True)
        wa = w.clone().requires_grad_(True)
        wb = w.clone().requires_grad_(True)
        ya = ref_norm(a, wa)
        yb = fused_rmsnorm(b, wb)
        ya.backward(dy.clone())
        yb.backward(dy.clone())
        rel = lambda p, q: float((p - q).float().abs().max() / max(1e-12, q.float().abs().max()))
        t_ref_f = bench(lambda: ref_norm(x, w))
        t_fus_f = bench(lambda: fused_rmsnorm(x, w))
        aa = x.clone().requires_grad_(True)
        bb = x.clone().requires_grad_(True)
        waa = w.clone().requires_grad_(True)
        wbb = w.clone().requires_grad_(True)
        def ref_step():
            aa.grad = None
            waa.grad = None
            y = ref_norm(aa, waa)
            y.backward(dy)
        def fus_step():
            bb.grad = None
            wbb.grad = None
            y = fused_rmsnorm(bb, wbb)
            y.backward(dy)
        t_ref_b = bench(ref_step, 10)
        t_fus_b = bench(fus_step, 10)
        out.append({
            "rows": rows, "dim": dim,
            "fwd_rel": rel(yb, ya), "dx_rel": rel(bb.grad, aa.grad),
            "dw_rel": rel(wbb.grad, waa.grad),
            "fwd_ms_ref": t_ref_f * 1000, "fwd_ms_fused": t_fus_f * 1000,
            "fwd_speedup": t_ref_f / t_fus_f,
            "fb_ms_ref": t_ref_b * 1000, "fb_ms_fused": t_fus_b * 1000,
            "fb_speedup": t_ref_b / t_fus_b,
        })
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
