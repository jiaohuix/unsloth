#!/usr/bin/env python3
"""Compare batched unit-lower triangular solve strategies on V100."""
import json
import time

import torch


def blocked_solve(L, B, bs):
    N, C, _ = L.shape
    X = B.clone()
    for i in range(0, C, bs):
        j = i + bs
        Xi = torch.linalg.solve_triangular(
            L[:, i:j, i:j], X[:, i:j, :], upper=False, unitriangular=True
        )
        X[:, i:j, :] = Xi
        if j < C:
            X[:, j:, :] -= torch.bmm(L[:, j:, i:j], Xi)
    return X


def bench(fn, iters=20):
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
    for N, C, R in ((2048, 64, 256), (1024, 64, 256), (2048, 64, 128)):
        L = torch.randn(N, C, C, device="cuda", dtype=torch.float32) * 0.1
        L = torch.tril(L, -1) + torch.eye(C, device="cuda")
        B = torch.randn(N, C, R, device="cuda", dtype=torch.float32)
        ref = torch.linalg.solve_triangular(L, B, upper=False, unitriangular=True)
        t_ref = bench(lambda: torch.linalg.solve_triangular(L, B, upper=False, unitriangular=True))
        row = {"N": N, "C": C, "R": R, "ref_ms": t_ref * 1000, "blocked": {}}
        for bs in (8, 16, 32):
            X = blocked_solve(L, B, bs)
            rel = float((X - ref).abs().max() / ref.abs().max())
            t = bench(lambda: blocked_solve(L, B, bs))
            row["blocked"][str(bs)] = {"ms": t * 1000, "rel": rel}
        eye = torch.eye(C, device="cuda").expand(N, C, C)
        def inv_solve():
            linv = torch.linalg.solve_triangular(L, eye, upper=False, unitriangular=True)
            return torch.bmm(linv, B)
        Xinv = inv_solve()
        row["inverse_solve"] = {
            "ms": bench(inv_solve) * 1000,
            "rel": float((Xinv - ref).abs().max() / ref.abs().max()),
        }
        out.append(row)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
