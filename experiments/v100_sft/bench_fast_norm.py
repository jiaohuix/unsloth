#!/usr/bin/env python3
"""Microbenchmark: Unsloth fast_rms_layernorm (GEMMA) vs Qwen3.5 RMSNorm."""
import json
import time

import torch
import torch.nn.functional as F

from unsloth.kernels.rms_layernorm import fast_rms_layernorm


class RefNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        # Same state schema as Qwen3_5RMSNorm: zero-centred weight stored in fp32.
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.zeros(dim, device="cuda", dtype=torch.float32))

    def forward(self, x):
        xf = x.float()
        n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (n * (1.0 + self.weight)).to(x.dtype)


def _step(fn, mod, x, want_bwd):
    mod.zero_grad(set_to_none=True)
    if x.grad is not None:
        x.grad = None
    y = fn(mod, x)
    if want_bwd:
        loss = y.float().square().mean()
        loss.backward()


def bench(fn, mod, x, want_bwd, iters=15):
    for _ in range(3):
        _step(fn, mod, x, want_bwd)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _step(fn, mod, x, want_bwd)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    torch.manual_seed(0)
    dtype = torch.float16
    results = []
    for rows, dim in ((16 * 512, 1024), (16 * 512 * 8, 256), (16 * 512 * 2, 256)):
        x0 = torch.randn(rows, dim, device="cuda", dtype=dtype)
        w0 = torch.randn(dim, device="cuda", dtype=torch.float32) * 0.02
        ref = RefNorm(dim).cuda()
        fast = RefNorm(dim).cuda()
        with torch.no_grad():
            ref.weight.copy_(w0)
            fast.weight.copy_(w0)
        x1 = x0.detach().clone().requires_grad_(True)
        x2 = x0.detach().clone().requires_grad_(True)
        dy = torch.randn_like(x0)
        y_ref = ref(x1)
        y_fast = fast_rms_layernorm(fast, x2, gemma=True)
        y_ref.backward(dy)
        y_fast.backward(dy)
        rel = float((y_fast - y_ref).float().abs().max() / y_ref.float().abs().max())
        dxrel = float((x2.grad - x1.grad).float().abs().max() / x1.grad.float().abs().max())
        dwrel = float(
            (fast.weight.grad - ref.weight.grad).float().abs().max()
            / max(1e-12, float(ref.weight.grad.abs().max()))
        )
        t_ref_f = bench(lambda m, x: m(x), ref, x0, False)
        t_fast_f = bench(lambda m, x: fast_rms_layernorm(m, x, gemma=True), fast, x0, False)
        t_ref_b = bench(lambda m, x: m(x), ref, x0, True)
        t_fast_b = bench(lambda m, x: fast_rms_layernorm(m, x, gemma=True), fast, x0, True)
        results.append({
            "rows": rows, "dim": dim,
            "fwd_max_rel": rel, "dx_max_rel": dxrel, "dw_check": dwrel,
            "fwd_ms_ref": t_ref_f * 1000, "fwd_ms_fast": t_fast_f * 1000,
            "fwd_speedup": t_ref_f / t_fast_f,
            "fb_ms_ref": t_ref_b * 1000, "fb_ms_fast": t_fast_b * 1000,
            "fb_speedup": t_ref_b / t_fast_b,
        })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
