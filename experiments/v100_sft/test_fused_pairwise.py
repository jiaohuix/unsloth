#!/usr/bin/env python3
"""Correctness + speed test for the fused SM70 pairwise-decay kernel."""
import json
import time

import torch

from unsloth.models._fused_ops_sm70 import fused_pairwise_decay


def ref_pairwise(c):
    C = c.shape[-1]
    upper = torch.ones(C, C, device=c.device, dtype=torch.bool).triu(1)
    p = (
        (c.unsqueeze(-1) - c.unsqueeze(-2))
        .masked_fill(upper, float("-inf"))
        .exp()
    )
    return p.to(torch.float16)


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
    for B, H, NC, C in ((16, 16, 8, 64), (16, 16, 16, 64), (1, 16, 4, 64)):
        g = -torch.rand(B, H, NC, C, device="cuda").float() * 0.5
        c = g.cumsum(-1).contiguous()
        dp = torch.randn(B, H, NC, C, C, device="cuda", dtype=torch.float16)
        a = c.clone().requires_grad_(True)
        b = c.clone().requires_grad_(True)
        pa = ref_pairwise(a)
        pb = fused_pairwise_decay(b, torch.float16)
        pa.backward(dp.clone())
        pb.backward(dp.clone())
        t_ref_f = bench(lambda: ref_pairwise(c))
        t_fus_f = bench(lambda: fused_pairwise_decay(c, torch.float16))
        aa = c.clone().requires_grad_(True)
        bb = c.clone().requires_grad_(True)
        def ref_step():
            aa.grad = None
            y = ref_pairwise(aa)
            y.backward(dp)
        def fus_step():
            bb.grad = None
            y = fused_pairwise_decay(bb, torch.float16)
            y.backward(dp)
        t_ref_b = bench(ref_step, 10)
        t_fus_b = bench(fus_step, 10)
        out.append({
            "shape": [B, H, NC, C],
            "fwd_rel": rel(pb, pa), "bwd_rel": rel(bb.grad, aa.grad),
            "fwd_ms_ref": t_ref_f * 1000, "fwd_ms_fused": t_fus_f * 1000,
            "fwd_speedup": t_ref_f / t_fus_f,
            "fb_ms_ref": t_ref_b * 1000, "fb_ms_fused": t_fus_b * 1000,
            "fb_speedup": t_ref_b / t_fus_b,
        })
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
