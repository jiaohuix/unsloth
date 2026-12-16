#!/usr/bin/env python3
"""Standalone forward+backward microbenchmark for SM70 GDN candidates.

Compares the current SM70 torch implementation, the fused-GEMM v2 variant and
the production unsloth_zoo torch chunk path on Qwen3.5-0.8B's real GDN shape
(H=16, K=V=128), with a transformers FP32 reference for correctness.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sm70_gdn as G  # noqa: E402


def make_inputs(B, T, H, D, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16, generator=gen)
    k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16, generator=gen)
    v = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16, generator=gen)
    g = (-torch.rand(B, T, H, device="cuda", generator=gen) * 0.5).float()
    beta = torch.rand(B, T, H, device="cuda", dtype=torch.float16, generator=gen).sigmoid()
    return q, k, v, g, beta


def reference(q, k, v, g, beta):
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_chunk_gated_delta_rule,
    )

    qq = q.detach().clone().requires_grad_(True)
    kk = k.detach().clone().requires_grad_(True)
    vv = v.detach().clone().requires_grad_(True)
    out, _ = torch_chunk_gated_delta_rule(
        qq, kk, vv, g, beta, use_qk_l2norm_in_kernel=True
    )
    return out, (qq, kk, vv)


def run_candidate(fn, q, k, v, g, beta, do):
    ins = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    out, _ = fn(ins[0], ins[1], ins[2], g, beta, use_qk_l2norm_in_kernel=True)
    grads = torch.autograd.grad((out * do).sum(), ins)
    return out.detach(), [x.detach() for x in grads]


def rel(a, b):
    denom = b.float().norm().item()
    if denom == 0:
        return (a.float() - b.float()).norm().item()
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def bench(fn, inputs, do, iters, warmup):
    for _ in range(warmup):
        run_candidate(fn, *inputs, do)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_candidate(fn, *inputs, do)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    return {
        "median_ms": times[len(times) // 2] * 1e3,
        "min_ms": times[0] * 1e3,
        "max_ms": times[-1] * 1e3,
        "iters": iters,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.manual_seed(0)
    q, k, v, g, beta = make_inputs(args.B, args.T, args.H, args.D)
    do = torch.randn_like(v)
    cands = {
        "sm70_current": lambda q, k, v, g, beta, **kw: G._chunk_gated_delta_rule_single_impl(
            q, k, v, g, beta, chunk_size=64, **kw
        ),
        "sm70_fused_v2": lambda q, k, v, g, beta, **kw: G._chunk_gated_delta_rule_single_impl_v2(
            q, k, v, g, beta, chunk_size=64, **kw
        ),
        "sm70_current_c128": lambda q, k, v, g, beta, **kw: G._chunk_gated_delta_rule_single_impl(
            q, k, v, g, beta, chunk_size=128, **kw
        ),
    }
    try:
        from unsloth_zoo.gdn_torch_chunk import torch_chunk_gated_delta_rule

        cands["unsloth_zoo_torch"] = torch_chunk_gated_delta_rule
    except Exception as exc:  # noqa: BLE001
        # unsloth_zoo's package __init__ refuses to import unless Unsloth set
        # its marker. Load the standalone module directly for this microbench.
        try:
            import importlib.util

            root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            )
            path = os.path.join(root, ".pydeps", "unsloth_zoo", "gdn_torch_chunk.py")
            spec = importlib.util.spec_from_file_location("_zoo_gdn_torch_chunk", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cands["unsloth_zoo_torch"] = mod.torch_chunk_gated_delta_rule
            print(json.dumps({"warn": f"unsloth_zoo package import failed ({exc}); loaded {path}"}))
        except Exception as exc2:  # noqa: BLE001
            print(json.dumps({"warn": f"unsloth_zoo unavailable: {exc2}"}))
    result = {"shape": {"B": args.B, "T": args.T, "H": args.H, "D": args.D},
              "candidates": {}}
    ref = None
    if args.check:
        qq, kk, vv = q, k, v
        ref_out, ref_tensors = reference(qq, kk, vv, g, beta)
        ref_grads = torch.autograd.grad(
            (ref_out * do).sum(), ref_tensors, retain_graph=True
        )
        result["reference"] = "transformers torch_chunk_gated_delta_rule (FP32)"
    for name, fn in cands.items():
        out, grads = run_candidate(fn, q, k, v, g, beta, do)
        entry = {"time": bench(fn, (q, k, v, g, beta), do, args.iters, args.warmup)}
        if ref is not None or args.check:
            entry["fwd_rel_err"] = rel(out, ref_out)
            entry["grad_rel_err"] = max(rel(a, b) for a, b in zip(grads, ref_grads))
            entry["finite"] = bool(
                torch.isfinite(out).all() and all(torch.isfinite(x).all() for x in grads)
            )
        result["candidates"][name] = entry
        print(json.dumps({"candidate": name, **entry}), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
