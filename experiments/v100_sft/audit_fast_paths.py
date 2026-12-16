#!/usr/bin/env python3
"""Runtime audit of Unsloth fast paths for Qwen3.5 on the current GPU.

This prints the actual patched module classes and forward implementations after
FastLanguageModel.from_pretrained + get_peft_model. It does not infer behavior
from config flags; it inspects the instantiated Python objects.
"""
import argparse
import importlib
import inspect
import json
import os
import sys
from collections import Counter

import unsloth  # must be imported before transformers
import torch


def _code_loc(obj):
    """Return module/qualname/source for a callable, following __wrapped__."""
    chain = []
    cur = obj
    for _ in range(12):
        if cur is None:
            break
        try:
            nxt = getattr(cur, "__wrapped__", None)
        except Exception:
            nxt = None
        code = getattr(cur, "__code__", None)
        if code is None:
            func = getattr(cur, "__func__", None)
            code = getattr(func, "__code__", None)
        if code is None and isinstance(cur, type):
            code = getattr(cur, "__code__", None)
        name = (
            getattr(cur, "__module__", None),
            getattr(cur, "__qualname__", getattr(cur, "__name__", None)),
            getattr(cur, "__name__", None),
            getattr(code, "co_filename", None) if code is not None else None,
            type(cur).__module__ + "." + type(cur).__name__,
        )
        chain.append(name)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return [
        {"module": a, "qualname": b, "name": c, "file": d, "callable_type": e}
        for a, b, c, d, e in chain
    ]


def describe(mod, attr="forward"):
    try:
        fn = getattr(mod, attr)
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}
    return {
        "type": type(mod).__module__ + "." + type(mod).__name__,
        "attr": attr,
        "chain": _code_loc(fn),
        "dict_keys": [
            k for k in getattr(mod, "__dict__", {})
            if any(s in k.lower() for s in ("lora", "apply", "unsloth", "forward", "gradient"))
        ][:40],
    }


def find_layers(model):
    layers = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if cls.endswith("DecoderLayer"):
            layers.append((name, mod))
    return layers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/models/Qwen3.5-0.8B")
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--gradient-checkpointing", choices=["off", "standard", "unsloth"], default="standard")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        args.model,
        max_seq_length=args.max_seq_len,
        dtype=dtype,
        load_in_4bit=False,
        full_finetuning=False,
        text_only=True,
    )
    gc = False if args.gradient_checkpointing == "off" else (
        True if args.gradient_checkpointing == "standard" else "unsloth"
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
            "down_proj", "in_proj_qkv", "in_proj_z", "out_proj",
        ],
        use_gradient_checkpointing=gc,
        random_state=3407,
        bias="none",
        use_rslora=False,
        loftq_config=None,
    )

    module_counts = Counter(
        type(m).__module__ + "." + type(m).__name__
        for _, m in model.named_modules()
    )
    interesting = {
        k: v for k, v in module_counts.items()
        if any(s in k.lower() for s in (
            "norm", "rotary", "attention", "deltanet", "mlp", "lora",
            "linear", "embedding", "conv", "checkpoint",
        ))
    }

    layers = find_layers(model)
    layer_info = []
    for name, layer in layers[:2] + layers[-1:]:
        rec = {"name": name, "class": type(layer).__module__ + "." + type(layer).__name__}
        for attr in ("input_layernorm", "post_attention_layernorm", "self_attn", "mlp", "linear_attn"):
            if hasattr(layer, attr):
                rec[attr] = describe(getattr(layer, attr))
        rec["gradient_checkpointing"] = repr(getattr(layer, "gradient_checkpointing", None))
        rec["forced_float32"] = getattr(layer, "_unsloth_forced_float32", None)
        # Fused LoRA hook attributes on attention/MLP.
        for attr in ("self_attn", "mlp"):
            sub = getattr(layer, attr, None)
            if sub is not None:
                rec[attr + "_apply_attrs"] = {
                    a: str(getattr(sub, a, None))
                    for a in (
                        "apply_qkv", "apply_o", "apply_gate", "apply_up",
                        "apply_down", "apply_mlp", "base_layer", "lora_A", "lora_B",
                    )
                    if hasattr(sub, a)
                }
        layer_info.append(rec)

    # PEFT LoRA module wiring / dtypes (one sample).
    lora_examples = []
    for name, mod in model.named_modules():
        if type(mod).__module__.startswith("peft.tuners.lora"):
            lora_examples.append((name, mod))
            if len(lora_examples) >= 3:
                break
    lora_info = []
    for name, mod in lora_examples:
        d = {
            "name": name,
            "type": type(mod).__module__ + "." + type(mod).__name__,
            "forward": describe(mod),
            "dict_keys": list(mod.__dict__.keys())[:60],
            "has_lora_A": hasattr(mod, "lora_A"),
            "has_lora_B": hasattr(mod, "lora_B"),
            "has_base_layer": hasattr(mod, "base_layer"),
        }
        for attr in ("lora_A", "lora_B", "base_layer", "lora_dropout"):
            sub = getattr(mod, attr, None)
            if sub is None:
                continue
            if hasattr(sub, "items"):
                d[attr] = {
                    k: {
                        "type": type(v).__module__ + "." + type(v).__name__,
                        "weight_dtype": str(getattr(v, "weight", None).dtype) if hasattr(v, "weight") else None,
                        "forward": describe(v),
                    }
                    for k, v in sub.items()
                }
            else:
                d[attr] = {
                    "type": type(sub).__module__ + "." + type(sub).__name__,
                    "weight_dtype": str(getattr(sub, "weight", None).dtype) if hasattr(sub, "weight") else None,
                    "forward": describe(sub),
                }
        lora_info.append(d)

    # Norms / rotary / relevant globals in the modeling module.
    qwen = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    rms_plain = getattr(qwen, "Qwen3_5RMSNorm", None)
    rms_gated = getattr(qwen, "Qwen3_5RMSNormGated", None)
    rotary_cls = getattr(qwen, "Qwen3_5TextRotaryEmbedding", None)
    conv_fn = getattr(qwen, "causal_conv1d_fn", None)
    delta_rule = getattr(qwen, "torch_chunk_gated_delta_rule", None)
    rotary_emb = getattr(getattr(getattr(model, "base_model", model), "model", None), "rotary_emb", None)
    if rotary_emb is None:
        rotary_emb = getattr(getattr(model, "model", None), "rotary_emb", None)
    if rotary_emb is None:
        for _, m in model.named_modules():
            if type(m).__name__.endswith("RotaryEmbedding"):
                rotary_emb = m
                break

    base = getattr(model, "base_model", model)
    base = getattr(base, "model", base)
    out = {
        "env": {
            k: v for k, v in os.environ.items()
            if "FLA" in k or "UNSLOTH" in k or "SM70" in k
        },
        "device": {
            "name": torch.cuda.get_device_name(0),
            "capability": torch.cuda.get_device_capability(0),
            "bf16_supported": torch.cuda.is_bf16_supported(),
        },
        "model_type": type(model).__module__ + "." + type(model).__name__,
        "base_model_type": type(base).__module__ + "." + type(base).__name__,
        "forced_float32": {
            "model": getattr(model, "_unsloth_forced_float32", None),
            "base": getattr(base, "_unsloth_forced_float32", None),
            "first_layer": getattr(layers[0][1], "_unsloth_forced_float32", None) if layers else None,
        },
        "gradient_checkpointing": {
            "model": getattr(model, "_unsloth_gradient_checkpointing", None),
            "base": getattr(base, "_unsloth_gradient_checkpointing", None),
            "first_layer": repr(getattr(layers[0][1], "gradient_checkpointing", None)) if layers else None,
            "layer_class_mro": [c.__name__ for c in type(layers[0][1]).__mro__] if layers else None,
        },
        "module_counts": dict(sorted(interesting.items())),
        "layers": layer_info,
        "peft_lora": lora_info,
        "globs": {
            "Qwen3_5RMSNorm": describe(rms_plain) if rms_plain else None,
            "Qwen3_5RMSNormGated": describe(rms_gated) if rms_gated else None,
            "Qwen3_5TextRotaryEmbedding": describe(rotary_cls) if rotary_cls else None,
            "causal_conv1d_fn": _code_loc(conv_fn) if conv_fn else None,
            "torch_chunk_gated_delta_rule": _code_loc(delta_rule) if delta_rule else None,
            "rotary_emb_instance": describe(rotary_emb) if rotary_emb is not None else None,
        },
    }
    # Model forward / loss function details.
    out["model_forward"] = describe(model)
    for cand in (base, getattr(base, "model", None)):
        if cand is not None:
            out["base_forward"] = describe(cand)
            break
    for name in ("loss_function",):
        if hasattr(model, name):
            out[name] = str(getattr(model, name))
        if hasattr(base, name):
            out["base_" + name] = str(getattr(base, name))
    text = json.dumps(out, indent=2, ensure_ascii=False, default=str)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
