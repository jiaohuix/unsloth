#!/usr/bin/env python3
"""Correctness + speed test for the fused SM70 l2norm kernel."""
import json
import time

import torch

from unsloth.models._fused_ops_sm70 import fused_l2norm


def ref_l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x.float() * x.float()).sum(-1, keepdim=True) + eps).to(x.dtype)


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
    for shape in ((16, 16, 512, 128), (16, 16, 256, 128)):
        x = torch.randn(*shape, device="cuda", dtype=torch.float16)
        dy = torch.randn_like(x)
        a = x.clone().requires_grad_(True)
        b = x.clone().requires_grad_(True)
        ya = ref_l2norm(a)
        yb = fused_l2norm(b)
        ya.backward(dy.clone())
        yb.backward(dy.clone())
        rel = lambda p, q: float((p - q).float().abs().max() / max(1e-12, q.float().abs().max()))
        t_ref_f = bench(lambda: ref_l2norm(x), 10)
        t_fus_f = bench(lambda: fused_l2norm(x), 10)
        aa = x.clone().requires_grad_(True)
        bb = x.clone().requires_grad_(True)
        def ref_step():
            aa.grad = None
            y = ref_l2norm(aa)
            y.backward(dy)
        def fus_step():
            bb.grad = None
            y = fused_l2norm(bb)
            y.backward(dy)
        t_ref_b = bench(ref_step, 10)
        t_fus_b = bench(fus_step, 10)
        out.append({
            "shape": list(shape),
            "fwd_rel": rel(yb, ya), "grad_rel": rel(bb.grad, aa.grad),
            "fwd_max_abs": float((yb - ya).float().abs().max()),
            "grad_max_abs": float((bb.grad - aa.grad).float().abs().max()),
            "fwd_ms_ref": t_ref_f * 1000, "fwd_ms_fused": t_fus_f * 1000,
            "fwd_speedup": t_ref_f / t_fus_f,
            "fb_ms_ref": t_ref_b * 1000, "fb_ms_fused": t_fus_b * 1000,
            "fb_speedup": t_ref_b / t_fus_b,
        })
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
