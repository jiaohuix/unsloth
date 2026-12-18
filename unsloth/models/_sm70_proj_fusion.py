"""Opt-in SM70 Qwen3.5 projection LoRA fusion using Unsloth's LoRA_W op.

Only plain single-adapter PEFT Linear projections with FP16 dense base
weights, zero dropout, no bias and no DoRA/variant are routed; every other
case returns None so the compiled PEFT forward remains authoritative.
"""
import torch
import threading
from contextlib import contextmanager

_SKIP_PROJ_TLS = threading.local()


@contextmanager
def skip_proj_recompute(proj):
    """Arm one projection whose output is unread during a checkpoint replay."""
    if proj is None:
        yield
        return
    old = getattr(_SKIP_PROJ_TLS, "armed", None)
    _SKIP_PROJ_TLS.armed = proj
    try:
        yield
    finally:
        _SKIP_PROJ_TLS.armed = old


class _LoRA_WSkip(torch.autograd.Function):
    """LoRA_W forward without the output GEMM, for an unread checkpoint output.

    Backward is the ordinary LoRA_W backward: the output projection backward
    never reads its output, only dY and the saved input/LoRA weights.
    """

    @staticmethod
    def forward(ctx, X, W, W_quant, A, B, S, out_features):
        ctx.custom_saved_tensors = (W, W_quant, S)
        ctx.save_for_backward(A, B, X, None)
        ctx.dropout_p = None
        ctx.has_bias = False
        ctx.fused = False
        return X.new_empty((*X.shape[:-1], int(out_features)))

    @staticmethod
    def backward(ctx, dY):
        from unsloth.kernels import fast_lora

        grads = fast_lora.LoRA_W.backward(ctx, dY)
        return grads[0], grads[1], grads[2], grads[3], grads[4], grads[5], None



def _active_single_adapter(proj):
    adapters = getattr(proj, "active_adapters", None)
    if adapters is None:
        adapters = getattr(proj, "active_adapter", ())
    if isinstance(adapters, str):
        adapters = (adapters,)
    try:
        adapters = tuple(adapters)
    except TypeError:
        return None
    if len(adapters) != 1:
        return None
    return adapters[0]


def _projection_fused_forward(proj, x, args, kwargs):
    if args or kwargs:
        return None
    if not hasattr(proj, "base_layer") or not hasattr(proj, "lora_A"):
        return None
    if getattr(proj, "disable_adapters", True) or getattr(proj, "merged", False):
        return None
    if getattr(proj, "lora_variant", None):
        return None
    magnitude = getattr(proj, "lora_magnitude_vector", None)
    if magnitude:
        return None
    adapter = _active_single_adapter(proj)
    if adapter is None:
        return None
    lora_A = proj.lora_A
    lora_B = proj.lora_B
    if adapter not in lora_A or adapter not in lora_B:
        return None
    if getattr(proj.base_layer, "bias", None) is not None:
        return None
    lora_b_module = lora_B[adapter]
    if getattr(lora_b_module, "bias", None) is not None:
        return None
    dropout = getattr(proj, "lora_dropout", None)
    if dropout is not None and adapter in dropout:
        module = dropout[adapter]
        p = getattr(module, "p", 0.0)
        if not isinstance(module, torch.nn.Identity) and p:
            return None
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    from unsloth.kernels import fast_lora
    from unsloth.kernels.utils import get_lora_parameters

    W, W_quant, A, B, S = get_lora_parameters(proj)
    if W_quant is not None or A is None or B is None:
        return None
    if W is None or W.dtype not in (torch.float16, torch.bfloat16):
        return None
    if getattr(proj.base_layer, "weight_fake_quantizer", None) is not None:
        return None
    if getattr(lora_A[adapter], "weight_fake_quantizer", None) is not None:
        return None
    if getattr(lora_b_module, "weight_fake_quantizer", None) is not None:
        return None
    if getattr(_SKIP_PROJ_TLS, "armed", None) is proj:
        _SKIP_PROJ_TLS.armed = None
        out_features = getattr(proj, "out_features", None)
        if out_features is None:
            out_features = getattr(getattr(proj, "base_layer", None), "out_features", None)
        if out_features is not None:
            return fast_lora._apply(
                _LoRA_WSkip, x, W, W_quant, A, B, S, out_features
            )
    return fast_lora._apply(fast_lora.LoRA_W, x, W, W_quant, A, B, S)


_TARGET_SUFFIXES = (
    ".q_proj", ".k_proj", ".v_proj", ".o_proj",
    ".in_proj_qkv", ".in_proj_z", ".out_proj",
)


def patch_projection_lora(model):
    patched = 0
    for name, mod in model.named_modules():
        if not name.endswith(_TARGET_SUFFIXES):
            continue
        if not hasattr(mod, "base_layer") or not hasattr(mod, "lora_A"):
            continue
        base = mod.base_layer
        if getattr(base, "_unsloth_fused_lora_forward", None) is not None:
            continue
        base._unsloth_fused_lora_forward = _projection_fused_forward
        patched += 1
    return patched
