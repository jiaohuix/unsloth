"""SM70 fast path for bitsandbytes' frozen int8 (LLM.int8) base weights.

On Volta, bitsandbytes' LLM.int8 MatMul8bitLt mixed-precision path is slow for
LoRA training.  The frozen base has a row-wise int8 code and SCB scale; we can
dequantize one layer to FP16 and use cuBLAS HMMA instead, recomputing the
temporary FP16 weight in backward so no persistent FP16 copy is kept.
"""
import os
import torch


class _FrozenInt8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scb, bias):
        dtype = x.dtype
        scale = (scb.to(dtype) / 127.0).unsqueeze(1)
        w = weight.to(dtype) * scale
        y = torch.nn.functional.linear(x, w, None if bias is None else bias.to(dtype))
        ctx.save_for_backward(weight, scb)
        ctx.dtype = dtype
        return y

    @staticmethod
    def backward(ctx, dy):
        weight, scb = ctx.saved_tensors
        dtype = dy.dtype
        scale = (scb.to(dtype) / 127.0).unsqueeze(1)
        w = weight.to(dtype) * scale
        dx = dy.matmul(w)
        return dx, None, None, None


def _int8_forward(self, x):
    w = getattr(self, "weight", None)
    if (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (7, 0)
        and x.is_cuda
        and w is not None
        and w.dtype == torch.int8
        and not getattr(w, "requires_grad", False)
        and not getattr(self, "has_fp16_weights", False)
        and not getattr(getattr(self, "state", None), "has_fp16_weights", False)
        and x.dtype in (torch.float16, torch.float32)
    ):
        state = getattr(self, "state", None)
        if state is None:
            return _ORIGINAL_FORWARD(self, x)
        if getattr(state, "CB", None) is None and hasattr(self, "init_8bit_state"):
            self.init_8bit_state()
        scb = getattr(state, "SCB", None)
        if scb is None:
            scb = getattr(w, "SCB", None)
        bias = getattr(self, "bias", None)
        if (
            scb is not None
            and scb.numel() == w.shape[0]
            and (bias is None or not bias.requires_grad)
        ):
            return _FrozenInt8Linear.apply(x, w, scb, bias)
    return _ORIGINAL_FORWARD(self, x)


_ORIGINAL_FORWARD = None
_PATCHED = False


def maybe_enable_sm70_fast_int8(model=None):
    """Replace bnb Linear8bitLt.forward on SM70 with the frozen-int8 fast path."""
    global _ORIGINAL_FORWARD, _PATCHED
    if _PATCHED:
        return True
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        return False
    if os.environ.get("UNSLOTH_SM70_FAST_INT8_BASE", "1") == "0":
        return False
    try:
        from bitsandbytes.nn import Linear8bitLt
    except Exception:
        return False
    if model is not None and not any(
        type(m).__name__ == "Linear8bitLt" for m in model.modules()
    ):
        return False
    _ORIGINAL_FORWARD = Linear8bitLt.forward
    Linear8bitLt.forward = _int8_forward
    _PATCHED = True
    return True
