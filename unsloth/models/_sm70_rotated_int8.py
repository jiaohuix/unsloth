"""W8A16 frozen-base LoRA with rotated int8 weights for SM70.

The weight representation follows the rotated-int8 idea used by Unsloth's
int8 LoRA base (block-128 Walsh-Hadamard along the input dimension, one
row scale), but V100 has no int8 tensor cores.  Weights are therefore stored
as int8 codes and dequantized to FP16 for cuBLAS HMMA; activations are rotated
in FP16 (W8A16), not quantized to int8.  This is a separate precision track
whose weight quantization matches the 3090 int8-base design more closely than
plain per-row int8, while keeping LoRA adapters in 16-bit.
"""
import types

import torch
import torch.nn.functional as F

_BLOCK = 128
_H_CACHE = {}


def _hadamard_int(device, dtype):
    key = (str(device), dtype)
    hit = _H_CACHE.get(key)
    if hit is None:
        h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
        for _ in range(6):
            h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        hit = h.to(device=device, dtype=dtype).contiguous()
        _H_CACHE[key] = hit
    return hit


def _fwht128(x):
    """Block-128 normalized Walsh-Hadamard transform via the exact +-1
    Hadamard matrix and tensor-core matmul (10-18x faster than a 7-stage
    elementwise butterfly on V100)."""
    shape = x.shape
    if shape[-1] % _BLOCK:
        raise ValueError("last dim must be divisible by 128")
    y = x.reshape(-1, shape[-1] // _BLOCK, _BLOCK)
    y = torch.matmul(y, _hadamard_int(x.device, x.dtype))
    return (y * (_BLOCK ** -0.5)).reshape(shape)


class _RotatedInt8Base(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, codes, scale, bias):
        dtype = x.dtype
        xr = _fwht128(x)
        w = codes.to(dtype) * scale.to(dtype).unsqueeze(1)
        y = F.linear(xr, w, None if bias is None else bias.to(dtype))
        ctx.save_for_backward(codes, scale)
        return y

    @staticmethod
    def backward(ctx, dy):
        codes, scale = ctx.saved_tensors
        dtype = dy.dtype
        w = codes.to(dtype) * scale.to(dtype).unsqueeze(1)
        dxr = dy.matmul(w)
        dx = _fwht128(dxr)
        return dx, None, None, None


def _rotated_forward(self, x):
    return _RotatedInt8Base.apply(x, self.weight, self._rot_scale, self.bias)


def _quantize_module(mod):
    w = mod.weight
    if (
        not isinstance(w, torch.Tensor)
        or w.dim() != 2
        or w.shape[1] % _BLOCK
        or getattr(w, "requires_grad", False)
    ):
        return False
    if mod.bias is not None and getattr(mod.bias, "requires_grad", False):
        return False
    if getattr(mod, "_sm70_rotated_int8", False):
        return False
    with torch.no_grad():
        wf = _fwht128(w.detach().float())
        max_abs = wf.abs().amax(dim=1)
        scale = (max_abs / 127.0).clamp_min(1e-12)
        codes = torch.round(wf / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    mod.weight = torch.nn.Parameter(codes, requires_grad=False)
    mod.register_buffer("_rot_scale", scale.to(dtype=torch.float32), persistent=False)
    mod.forward = types.MethodType(_rotated_forward, mod)
    mod._sm70_rotated_int8 = True
    return True


def quantize_rotated_int8(model):
    """Quantize all frozen transformer Linear layers (skip lora adapters,
    lm_head and embedding). Returns (count, skipped_names)."""
    count = 0
    skipped = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, torch.nn.Linear):
            continue
        if "lora_A" in name or "lora_B" in name:
            continue
        if "lm_head" in name or "embed_tokens" in name:
            continue
        w = getattr(mod, "weight", None)
        if w is None or getattr(w, "requires_grad", False):
            continue
        if _quantize_module(mod):
            count += 1
        else:
            skipped.append(name)
    return count, skipped
