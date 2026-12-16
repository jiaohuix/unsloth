#!/usr/bin/env python3
"""Sequence-length / state-carry correctness checks for the SM70 GDN backend."""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sm70_gdn as G  # noqa: E402


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--lengths", default="128,256,512,1024")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_chunk_gated_delta_rule,
    )

    results = []
    for T in [int(x) for x in args.lengths.split(",")]:
        torch.manual_seed(T)
        B, H, D = args.B, args.H, args.D
        q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        g = -torch.rand(B, T, H, device="cuda").float() * 0.5
        beta = torch.rand(B, T, H, device="cuda", dtype=torch.float16).sigmoid()
        do = torch.randn_like(v)
        qq = q.detach().clone().requires_grad_(True)
        kk = k.detach().clone().requires_grad_(True)
        vv = v.detach().clone().requires_grad_(True)
        ref_out, _ = torch_chunk_gated_delta_rule(
            qq, kk, vv, g, beta, use_qk_l2norm_in_kernel=True
        )
        ref_grads = torch.autograd.grad((ref_out * do).sum(), (qq, kk, vv))
        row = {"T": T, "variants": {}}
        for name, fn in (
            ("sm70_current", G._chunk_gated_delta_rule_single_impl),
            ("sm70_fused_v2", G._chunk_gated_delta_rule_single_impl_v2),
        ):
            ins = [x.detach().clone().requires_grad_(True) for x in (q, k, v)]
            out, _ = fn(ins[0], ins[1], ins[2], g, beta, use_qk_l2norm_in_kernel=True)
            grads = torch.autograd.grad((out * do).sum(), ins)
            row["variants"][name] = {
                "fwd_rel": rel(out, ref_out),
                "grad_rel": max(rel(a, b) for a, b in zip(grads, ref_grads)),
                "finite": bool(
                    torch.isfinite(out).all()
                    and all(torch.isfinite(x).all() for x in grads)
                ),
            }
        # Initial-state + output-final-state path at the largest length.
        if T == max(int(x) for x in args.lengths.split(",")):
            state = torch.randn(B, H, D, D, device="cuda", dtype=torch.float16) * 0.05
            q2 = q.detach().clone().requires_grad_(True)
            k2 = k.detach().clone().requires_grad_(True)
            v2 = v.detach().clone().requires_grad_(True)
            ref2, ref_state = torch_chunk_gated_delta_rule(
                q2, k2, v2, g, beta, initial_state=state,
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            ref2_grads = torch.autograd.grad((ref2 * do).sum(), (q2, k2, v2))
            ins = [x.detach().clone().requires_grad_(True) for x in (q, k, v)]
            out2, st2 = G._chunk_gated_delta_rule_single_impl_v2(
                ins[0], ins[1], ins[2], g, beta,
                initial_state=state, output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            grads2 = torch.autograd.grad((out2 * do).sum(), ins)
            row["state_carry"] = {
                "fwd_rel": rel(out2, ref2),
                "state_rel": rel(st2, ref_state),
                "grad_rel": max(rel(a, b) for a, b in zip(grads2, ref2_grads)),
            }
        results.append(row)
        print(json.dumps(row), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
