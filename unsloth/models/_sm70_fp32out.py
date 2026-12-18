"""Patch Unsloth fused-loss FP32-output GEMMs with a CUTLASS SM70 kernel.

On sm_70 PyTorch does not provide ``mm(out_dtype=torch.float32)`` for FP16
inputs, so Unsloth's fused linear cross-entropy falls back to upcasting both
operands to FP32 and doing an FP32 SGEMM.  The LM-head logits are a large
fraction of a 4B step.  A Volta HMMA kernel can consume the existing FP16
operands and write the same FP32 result (the MMA accumulator is FP32), which
removes the upcast and keeps the FP32 logits boundary.  Opt-in through
``UNSLOTH_SM70_FP32OUT_MM=1``; non-sm70, unusual layouts and missing
extensions silently keep the original implementation.
"""
from __future__ import annotations

import os
import sys

import torch

_PATCHED = False
_EXT = None
_ORIG = None
_DEBUG = os.environ.get("UNSLOTH_SM70_FP32OUT_DEBUG", "0").strip().lower() not in ("", "0", "false", "off", "no")
_DEBUG_CALLS = [0]


def _dbg(msg):
    if _DEBUG and _DEBUG_CALLS[0] < 20:
        _DEBUG_CALLS[0] += 1
        print("sm70_fp32out: " + msg, flush=True)


def _load_ext():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    build = os.path.join(root, "results", "sixth_round", "build", "cutlass_bridge")
    src = os.path.join(root, "csrc", "sm70_ext", "cutlass_bridge.cu")
    include = os.path.join(root, "third_party", "cutlass-v3.5.1", "include")
    if build not in sys.path:
        sys.path.insert(0, build)
    try:
        import cutlass_sm70_bridge as ext
        if hasattr(ext, "cutlass_fp32_colb"):
            return ext
    except Exception:
        pass
    if not (os.path.exists(src) and os.path.isdir(include)):
        return None
    try:
        from torch.utils.cpp_extension import load
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
        return load(
            name="cutlass_sm70_bridge",
            sources=[src],
            extra_include_paths=[include],
            build_directory=build,
            extra_cuda_cflags=[
                "-O3", "--use_fast_math",
                "-gencode=arch=compute_70,code=sm_70", "-std=c++17",
            ],
            extra_cflags=["-O3", "-std=c++17"],
            extra_ldflags=["-lcublas", "-lcublasLt"],
            verbose=False,
        )
    except Exception:
        return None


def patch_fp32out_mm():
    """Install the CUTLASS FP32-out GEMM wrapper; returns 1 if patched."""
    global _PATCHED, _EXT, _ORIG
    if _PATCHED:
        return 1
    if os.environ.get("UNSLOTH_SM70_FP32OUT_MM", "0").strip().lower() in ("", "0", "false", "off", "no"):
        return 0
    if not torch.cuda.is_available():
        return 0
    try:
        if torch.cuda.get_device_capability(torch.cuda.current_device()) != (7, 0):
            return 0
    except Exception:
        return 0
    try:
        import unsloth_zoo.fused_losses.fused_linear as fl
    except Exception:
        return 0
    ext = _load_ext()
    if ext is None:
        return 0
    orig = getattr(fl, "_mm_fp32", None)
    if orig is None:
        return 0

    def fast_mm_fp32(a, b, out=None):
        try:
            eligible = (
                a.is_cuda and b.is_cuda
                and a.dtype == torch.float16 and b.dtype == torch.float16
                and a.dim() == 2 and b.dim() == 2
                and a.stride(1) == 1 and a.stride(0) >= a.size(1)
                and a.size(1) == b.size(0)
                and a.size(0) >= 32 and a.size(1) >= 32 and b.size(1) >= 64
            )
            if eligible:
                n = b.size(1)
                _dbg(
                    f"call a={tuple(a.shape)} b={tuple(b.shape)} bstride={b.stride()} "
                    f"bcontig={b.is_contiguous()} out={None if out is None else (tuple(out.shape), out.stride())}"
                )
                if b.is_contiguous():
                    if out is not None:
                        if (
                            out.is_cuda and out.dtype == torch.float32 and out.dim() == 2
                            and out.size(0) == a.size(0) and out.size(1) == n
                            and out.stride(1) == 1 and out.stride(0) >= n
                        ):
                            return ext.cutlass_fp32_rowb_out(a, b, out)
                    else:
                        return ext.cutlass_fp32_rowb(a, b)
                elif b.stride(0) == 1 and b.stride(1) >= b.size(0):
                    if out is not None:
                        if (
                            out.is_cuda and out.dtype == torch.float32 and out.dim() == 2
                            and out.size(0) == a.size(0) and out.size(1) == n
                            and out.stride(1) == 1 and out.stride(0) >= n
                        ):
                            return ext.cutlass_fp32_colb_out(a, b, out)
                    else:
                        return ext.cutlass_fp32_colb(a, b)
            else:
                _dbg(
                    f"not eligible a={tuple(a.shape)} b={tuple(b.shape)} "
                    f"adtype={a.dtype} bdtype={b.dtype} acontig={a.is_contiguous()}"
                )
        except Exception as exc:
            _dbg(f"fallback {type(exc).__name__}: {str(exc)[:160]}")
        return orig(a, b, out)

    fl._mm_fp32 = fast_mm_fp32
    _ORIG = orig
    _EXT = ext
    _PATCHED = True
    return 1
