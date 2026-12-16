#!/usr/bin/env python3
"""Correctness + speed test for the fused SM70 SwiGLU kernel."""
import json
import time

import torch
import torch.nn.functional as F

from unsloth.models._fused_ops_sm70 import fused_swiglu


def bench(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def rel(a, b):
    return float((a.float() - b.float()).abs().max() / max(1e-12, b.float().abs().max()))


def main():
    torch.manual_seed(0)
    out = []
    for rows, dim in ((16 * 256, 3584), (16 * 512, 3584)):
        g = torch.randn(rows, dim, device="cuda", dtype=torch.float16)
        u = torch.randn(rows, dim, device="cuda", dtype=torch.float16)
        dy = torch.randn_like(g)
        a = g.clone().requires_grad_(True)
        b = g.clone().requires_grad_(True)
        au = u.clone().requires_grad_(True)
        bu = u.clone().requires_grad_(True)
        ya = F.silu(a) * au
        yb = fused_swiglu(b, bu)
        ya.backward(dy.clone())
        yb.backward(dy.clone())
        t_ref_f = bench(lambda: F.silu(g) * u)
        t_fus_f = bench(lambda: fused_swiglu(g, u))
        aa = g.clone().requires_grad_(True)
        aau = u.clone().requires_grad_(True)
        bb = g.clone().requires_grad_(True)
        bbu = u.clone().requires_grad_(True)
        def ref_step():
            aa.grad = None
            aau.grad = None
            y = F.silu(aa) * aau
            y.backward(dy)
        def fus_step():
            bb.grad = None
            bbu.grad = None
            y = fused_swiglu(bb, bbu)
            y.backward(dy)
        t_ref_b = bench(ref_step, 10)
        t_fus_b = bench(fus_step, 10)
        out.append({
            "shape": [rows, dim],
            "fwd_rel": rel(yb, ya),
            "dg_rel": rel(b.grad, a.grad),
            "du_rel": rel(bu.grad, au.grad),
            "fwd_ms_ref": t_ref_f * 1000, "fwd_ms_fused": t_fus_f * 1000,
            "fwd_speedup": t_ref_f / t_fus_f,
            "fb_ms_ref": t_ref_b * 1000, "fb_ms_fused": t_fus_b * 1000,
            "fb_speedup": t_ref_b / t_fus_b,
        })
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
