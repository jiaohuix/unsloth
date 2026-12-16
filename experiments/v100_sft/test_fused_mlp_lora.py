#!/usr/bin/env python3
"""Check whether Unsloth's fused LoRA MLP path works on Qwen3.5's standard MLP."""
import json
import time

import unsloth
import torch
from unsloth import FastLanguageModel


def bench(fn, iters=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    model, tokenizer = FastLanguageModel.from_pretrained(
        "/models/Qwen3.5-0.8B", max_seq_length=1024, dtype=torch.float16,
        load_in_4bit=False, full_finetuning=False, text_only=True,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
            "down_proj", "in_proj_qkv", "in_proj_z", "out_proj",
        ],
        use_gradient_checkpointing=True, random_state=3407, bias="none",
        use_rslora=False, loftq_config=None,
    )
    mlp = None
    for name, mod in model.named_modules():
        if name.endswith("layers.0.mlp"):
            mlp = mod
            break
    print("mlp", type(mlp), type(mlp.gate_proj), type(mlp.gate_proj.lora_A["default"]))
    x = torch.randn(16, 512, 1024, device="cuda", dtype=torch.float16, requires_grad=True)
    dy = torch.randn_like(x)
    from unsloth.kernels.fast_lora import apply_lora_mlp_swiglu

    def run_ref():
        mlp.zero_grad(set_to_none=True)
        if x.grad is not None:
            x.grad = None
        y = mlp(x)
        y.backward(dy)
        return y

    y_ref = run_ref()
    grads_ref = {
        n: (p.grad.detach().clone() if p.grad is not None else None)
        for n, p in mlp.named_parameters()
    }
    x2 = x.detach().clone().requires_grad_(True)
    def run_fused():
        mlp.zero_grad(set_to_none=True)
        if x2.grad is not None:
            x2.grad = None
        y = apply_lora_mlp_swiglu(mlp, x2)
        y.backward(dy)
        return y
    try:
        y_fused = run_fused()
        grads_fused = {
            n: (p.grad.detach().clone() if p.grad is not None else None)
            for n, p in mlp.named_parameters()
        }
        rel = lambda a, b: float((a.float() - b.float()).abs().max() / max(1e-12, b.float().abs().max()))
        info = {
            "op_ok": True,
            "out_rel": rel(y_fused, y_ref),
            "dx_rel": rel(x2.grad, x.grad),
            "grads": {},
        }
        for n in grads_ref:
            if grads_ref[n] is not None and grads_fused.get(n) is not None:
                info["grads"][n] = rel(grads_fused[n], grads_ref[n])
        x3 = x.detach().clone().requires_grad_(True)
        x4 = x.detach().clone().requires_grad_(True)
        def step_ref():
            mlp.zero_grad(set_to_none=True)
            if x3.grad is not None:
                x3.grad = None
            y = mlp(x3)
            y.backward(dy)
        def step_fused():
            mlp.zero_grad(set_to_none=True)
            if x4.grad is not None:
                x4.grad = None
            y = apply_lora_mlp_swiglu(mlp, x4)
            y.backward(dy)
        t_ref = bench(step_ref, 5)
        t_fused = bench(step_fused, 5)
        info["standard_ms"] = t_ref * 1000
        info["fused_ms"] = t_fused * 1000
        info["speedup"] = t_ref / t_fused
        print(json.dumps(info, indent=2))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print("FUSED_FAILED", repr(exc))


if __name__ == "__main__":
    main()
