"""Optional C++ loop backend for the SM70 GDN chunk scan.

The Python autograd Function issues the same batched cuBLAS GEMMs, but pays
Python dispatcher and loop overhead for every chunk.  ``UNSLOTH_SM70_SCAN_CPP=1``
uses a C++ loop with identical cuBLAS calls (max diff 0.0 on forward and every
gradient in the unit test).  Opt-in; missing extension or non-FP16 falls back.
"""
from __future__ import annotations

import os
import sys

_EXT = None
_TRIED = False


def enabled() -> bool:
    return os.environ.get("UNSLOTH_SM70_SCAN_CPP", "0").strip().lower() not in (
        "", "0", "false", "off", "no"
    )


def load_ext():
    """Return the extension module or None; cached after the first attempt."""
    global _EXT, _TRIED
    if os.environ.get("UNSLOTH_SM70_SCAN_CPP_DEBUG", "0").strip().lower() not in ("", "0", "false", "off", "no"):
        print("sm70_scan_cpp: load_ext called env=" + str(os.environ.get("UNSLOTH_SM70_SCAN_CPP")), flush=True)
    if _EXT is not None:
        return _EXT
    if _TRIED:
        return None
    _TRIED = True
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    build = os.path.join(root, "results", "sixth_round", "build", "scan_bridge")
    src = os.path.join(root, "csrc", "sm70_ext", "scan_bridge.cu")
    if build not in sys.path:
        sys.path.insert(0, build)
    try:
        import scan_sm70_bridge as ext
        _EXT = ext
        return _EXT
    except Exception:
        pass
    if not os.path.exists(src):
        return None
    try:
        from torch.utils.cpp_extension import load
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
        _EXT = load(
            name="scan_sm70_bridge",
            sources=[src],
            build_directory=build,
            extra_cuda_cflags=[
                "-O3", "--use_fast_math",
                "-gencode=arch=compute_70,code=sm_70", "-std=c++17",
            ],
            extra_cflags=["-O3", "-std=c++17"],
            extra_ldflags=["-lcublas", "-lcublasLt"],
            verbose=False,
        )
        return _EXT
    except Exception:
        return None
