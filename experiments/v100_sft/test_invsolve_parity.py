#!/usr/bin/env python3
"""Compare the inverse+bmm triangular solve against direct TRSM inside GDN."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sm70_gdn as G


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main():
    torch.manual_seed(0)
    out = []
    for B, T, H, D in ((2, 128, 4, 64), (2, 256, 16, 128), (1, 1024, 16, 128)):
        q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        g = -torch.rand(B, T, H, device="cuda").float() * 0.5
        beta = torch.rand(B, T, H, device="cuda", dtype=torch.float16).sigmoid()
        do = torch.randn_like(v)
        res = {"shape": [B, T, H, D], "finite": True}
        for mode, flag in (("direct", "0"), ("inverse", "1")):
            os.environ["UNSLOTH_SM70_FUSED_SOLVE"] = flag
            ins = [x.detach().clone().requires_grad_(True) for x in (q, k, v)]
            o, _ = G._chunk_gated_delta_rule_single_impl(
                ins[0], ins[1], ins[2], g, beta, use_qk_l2norm_in_kernel=True
            )
            gr = torch.autograd.grad((o * do).sum(), ins)
            res[mode] = (o.detach(), [x.detach() for x in gr])
        res["fwd_rel"] = rel(res["inverse"][0], res["direct"][0])
        res["grad_rel"] = max(rel(a, b) for a, b in zip(res["inverse"][1], res["direct"][1]))
        res["finite"] = bool(torch.isfinite(res["inverse"][0]).all() and all(torch.isfinite(x).all() for x in res["inverse"][1]))
        del res["direct"], res["inverse"]
        out.append(res)
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
