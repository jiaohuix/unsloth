#!/usr/bin/env python3
"""Correctness + speed test for the tiled SM70 transpose kernels."""
import json
import time

import torch

from unsloth.models._fused_ops_sm70 import fused_transpose_bth, fused_transpose_bthd


def bench(fn, iters=30):
    for _ in range(5):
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
    for B, T, H, D in ((16, 512, 16, 128), (16, 256, 16, 128), (2, 1024, 4, 64)):
        x = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
        dy = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16)
        a = x.clone().requires_grad_(True)
        b = x.clone().requires_grad_(True)
        ya = a.transpose(1, 2).contiguous()
        yb = fused_transpose_bthd(b)
        ya.backward(dy.clone())
        yb.backward(dy.clone())
        t_ref_f = bench(lambda: x.transpose(1, 2).contiguous())
        t_fus_f = bench(lambda: fused_transpose_bthd(x))
        # backward-only timing via autograd on a fixed grad
        aa = x.clone().requires_grad_(True)
        bb = x.clone().requires_grad_(True)
        def ref_step():
            aa.grad = None
            y = aa.transpose(1, 2).contiguous()
            y.backward(dy)
        def fus_step():
            bb.grad = None
            y = fused_transpose_bthd(bb)
            y.backward(dy)
        t_ref_b = bench(ref_step, 20)
        t_fus_b = bench(fus_step, 20)
        out.append({
            "shape": [B, T, H, D],
            "fwd_rel": rel(yb, ya), "bwd_rel": rel(bb.grad, aa.grad),
            "fwd_ms_ref": t_ref_f * 1000, "fwd_ms_fused": t_fus_f * 1000,
            "fwd_speedup": t_ref_f / t_fus_f,
            "fwbw_ms_ref": t_ref_b * 1000, "fwbw_ms_fused": t_fus_b * 1000,
            "fwbw_speedup": t_ref_b / t_fus_b,
        })
    for B, T, H in ((16, 512, 16), (16, 256, 16)):
        x = torch.randn(B, T, H, device="cuda", dtype=torch.float16)
        dy = torch.randn(B, H, T, device="cuda", dtype=torch.float16)
        a = x.clone().requires_grad_(True)
        b = x.clone().requires_grad_(True)
        ya = a.transpose(1, 2).contiguous()
        yb = fused_transpose_bth(b)
        ya.backward(dy.clone())
        yb.backward(dy.clone())
        out.append({
            "shape": [B, T, H], "fwd_rel": rel(yb, ya), "bwd_rel": rel(bb.grad if False else b.grad, a.grad),
            "fwd_ms_ref": bench(lambda: x.transpose(1, 2).contiguous()) * 1000,
            "fwd_ms_fused": bench(lambda: fused_transpose_bth(x)) * 1000,
        })
    # Strided source matching the GDN split views: [B,T,3*H*D] sliced to [B,T,H,D].
    for B, T, H, D in ((16, 512, 16, 128), (16, 256, 16, 128)):
        base = torch.randn(B, T, 3 * H * D, device="cuda", dtype=torch.float16)
        x = base[..., : H * D].view(B, T, H, D)
        dy = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16)
        ba = base.clone().requires_grad_(True)
        bb = base.clone().requires_grad_(True)
        a = ba[..., : H * D].view(B, T, H, D)
        b = bb[..., : H * D].view(B, T, H, D)
        ya = a.transpose(1, 2).contiguous()
        yb = fused_transpose_bthd(b)
        ya.backward(dy.clone())
        yb.backward(dy.clone())
        out.append({
            "shape": [B, T, H, D], "strided": True,
            "fwd_rel": rel(yb, ya), "bwd_rel": rel(bb.grad, ba.grad),
            "fwd_ms_ref": bench(lambda: x.transpose(1, 2).contiguous()) * 1000,
            "fwd_ms_fused": bench(lambda: fused_transpose_bthd(x)) * 1000,
            "fwd_speedup": bench(lambda: x.transpose(1, 2).contiguous()) / bench(lambda: fused_transpose_bthd(x)),
        })
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
