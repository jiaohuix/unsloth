#!/usr/bin/env python3
"""Check whether torch.compile on GDN is shape-stable and how fast it is."""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sm70_gdn as G  # noqa: E402


def make(B, T, H=16, D=128):
    torch.manual_seed(0)
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    g = -torch.rand(B, T, H, device="cuda").float() * 0.5
    beta = torch.rand(B, T, H, device="cuda", dtype=torch.float16).sigmoid()
    return q, k, v, g, beta


def run(fn, q, k, v, g, beta, do):
    ins = [x.detach().clone().requires_grad_(True) for x in (q, k, v)]
    out, _ = fn(ins[0], ins[1], ins[2], g, beta, use_qk_l2norm_in_kernel=True)
    grads = torch.autograd.grad((out * do).sum(), ins)
    return out, grads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--lengths", default="512,256,512,768,1024,512")
    ap.add_argument("--dynamic", type=int, default=1)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    raw = G._chunk_gated_delta_rule_single_impl
    fn = torch.compile(raw, dynamic=bool(args.dynamic))
    results = []
    for T in [int(x) for x in args.lengths.split(",")]:
        q, k, v, g, beta = make(args.B, T)
        do = torch.randn_like(v)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run(fn, q, k, v, g, beta, do)
        torch.cuda.synchronize()
        first = time.perf_counter() - t0
        t1 = time.perf_counter()
        for _ in range(args.iters):
            run(fn, q, k, v, g, beta, do)
        torch.cuda.synchronize()
        steady = (time.perf_counter() - t1) / args.iters
        row = {"T": T, "first_call_s": first, "steady_fwd_bwd_s": steady}
        results.append(row)
        print(json.dumps(row), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"dynamic": bool(args.dynamic), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
