#!/usr/bin/env python3
"""Correctness checks for the experimental SM70 GDN backend.

Requires CUDA and the project container (transformers 5.18 reference fallback).
Checks:
  1. FP16 cuBLAS-HMMA forward and dq/dk/dv against the transformers FP32 reference.
  2. Packed varlen path against per-segment execution (state/boundary isolation).
Run:  scripts/docker_python.sh "device=1" unsloth/experiments/v100_sft/test_sm70_gdn.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sm70_gdn as G


def check():
    dev = "cuda"
    torch.manual_seed(0)
    B, T, H, D = 3, 256, 4, 64
    q = torch.randn(B, T, H, D, device=dev, dtype=torch.float16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    g = (-torch.rand(B, T, H, device=dev) * 0.5).float()
    beta = torch.rand(B, T, H, device=dev, dtype=torch.float16).sigmoid()

    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    o1, _ = G._chunk_gated_delta_rule_single_impl(
        q, k, v, g, beta, use_qk_l2norm_in_kernel=True
    )
    o2, _ = torch_chunk_gated_delta_rule(
        q2, k2, v2, g, beta, use_qk_l2norm_in_kernel=True
    )
    fwd_rel = ((o1.float() - o2.float()).norm() / o2.float().norm()).item()
    do = torch.randn_like(o1)
    gr1 = torch.autograd.grad((o1 * do).sum(), [q, k, v])
    gr2 = torch.autograd.grad((o2 * do.float()).sum(), [q2, k2, v2])
    grad_rel = max(
        ((a.float() - b.float()).norm() / b.float().norm()).item()
        for a, b in zip(gr1, gr2)
    )
    assert fwd_rel < 5e-3, f"forward rel err {fwd_rel}"
    assert grad_rel < 5e-3, f"grad rel err {grad_rel}"

    # Packed vs per-segment equality (batch isolation).
    lengths = [64, 64, 64]
    qs = q.detach().clone().requires_grad_(True)
    ks = k.detach().clone().requires_grad_(True)
    vs = v.detach().clone().requires_grad_(True)
    cu = torch.tensor(
        [0, lengths[0], lengths[0] + lengths[1], sum(lengths)],
        device=dev, dtype=torch.long,
    )
    op, _ = G.chunk_gated_delta_rule_fp16(
        qs[:1], ks[:1], vs[:1], g[:1], beta[:1],
        cu_seqlens=cu, use_qk_l2norm_in_kernel=True,
    )
    refs = []
    start = 0
    for L in lengths:
        oi, _ = G._chunk_gated_delta_rule_single_impl(
            qs[:1, start:start + L], ks[:1, start:start + L],
            vs[:1, start:start + L], g[:1, start:start + L],
            beta[:1, start:start + L], use_qk_l2norm_in_kernel=True,
        )
        refs.append(oi)
        start += L
    ref = torch.cat(refs, dim=1)
    packed_rel = ((op.float() - ref.float()).norm() / ref.float().norm()).item()
    assert packed_rel < 1e-4, f"packed rel err {packed_rel}"
    print(
        f"PASS sm70_gdn parity: fwd_rel={fwd_rel:.2e} grad_rel={grad_rel:.2e} "
        f"packed_rel={packed_rel:.2e}"
    )


if __name__ == "__main__":
    check()
