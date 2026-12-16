"""Compatibility shim for the SM70 GDN experiment scripts.

The implementation lives in unsloth.models._gdn_sm70 so the training backend
and these standalone tests exercise the same code. The core file is loaded by
path to avoid importing the full Unsloth package (which patches torch and its
kernels) in these small correctness/microbenchmark scripts.
"""
import importlib.util
import os

_CORE_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), "..", "..", "unsloth", "models", "_gdn_sm70.py"
    )
)
_SPEC = importlib.util.spec_from_file_location("_unsloth_gdn_sm70_core", _CORE_PATH)
_CORE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CORE)

for _name, _value in vars(_CORE).items():
    if not _name.startswith("__"):
        globals()[_name] = _value
