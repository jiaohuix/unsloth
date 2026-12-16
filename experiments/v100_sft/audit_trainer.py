#!/usr/bin/env python3
"""Runtime audit of trainer-level fast paths (loss, optimizer, GC, dtypes)."""
import argparse
import inspect
import json
import os
import time

import unsloth  # must be imported before transformers
import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only


def loc(obj):
    fn = inspect.unwrap(obj)
    return {
        "module": getattr(fn, "__module__", None),
        "qualname": getattr(fn, "__qualname__", None),
        "file": inspect.getsourcefile(fn) if callable(fn) else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/models/Qwen3.5-0.8B")
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--gradient-checkpointing", choices=["off", "standard", "unsloth"], default="standard")
    p.add_argument("--optim", choices=["adamw_8bit", "adamw_torch"], default="adamw_8bit")
    p.add_argument("--out", default="results/audit_trainer.json")
    p.add_argument("--output-dir", default="results/audit_trainer")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--per-device-batch", type=int, default=16)
    args = p.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    model, tokenizer = FastLanguageModel.from_pretrained(
        args.model, max_seq_length=args.max_seq_len, dtype=dtype,
        load_in_4bit=False, full_finetuning=False, text_only=True,
    )
    gc = False if args.gradient_checkpointing == "off" else (
        True if args.gradient_checkpointing == "standard" else "unsloth"
    )
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
            "down_proj", "in_proj_qkv", "in_proj_z", "out_proj",
        ],
        use_gradient_checkpointing=gc, random_state=3407, bias="none",
        use_rslora=False, loftq_config=None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    texts, lengths = [], []
    with open("data/processed/gsm8k/train.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= args.per_device_batch:
                break
            row = json.loads(line)
            text = tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=False
            )
            texts.append(text)
            lengths.append(min(len(tokenizer(text, add_special_tokens=False)["input_ids"]), args.max_seq_len))
    ds = Dataset.from_dict({"text": texts, "length": lengths})

    # Dtype hooks: record actual input/output dtype signatures for key modules.
    dtype_sigs = {}

    def set_sig(label, in_dtypes, out_dtype, extra=None):
        key = {
            "inputs": tuple(str(x) for x in in_dtypes),
            "output": str(out_dtype),
            "extra": extra,
        }
        key = json.dumps(key, sort_keys=True, default=str)
        bucket = dtype_sigs.setdefault(label, {})
        bucket[key] = bucket.get(key, 0) + 1

    def hook_factory(label, extra_fn=None):
        def hook(mod, inputs, output):
            try:
                ins = []
                for x in inputs:
                    if torch.is_tensor(x):
                        ins.append(x.dtype)
                out = output[0] if isinstance(output, tuple) else output
                set_sig(label, ins, getattr(out, "dtype", None), extra_fn(mod) if extra_fn else None)
            except Exception:
                pass
        return hook

    handles = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        label = None
        extra = None
        if cls in ("Qwen3_5RMSNorm", "Qwen3_5RMSNormGated", "Qwen3_5MLP",
                   "Qwen3_5Attention", "Qwen3_5GatedDeltaNet", "Qwen3_5DecoderLayer"):
            label = cls
            if cls in ("Qwen3_5RMSNorm", "Qwen3_5RMSNormGated"):
                extra = lambda m: f"weight={getattr(m, 'weight', None).dtype if getattr(m, 'weight', None) is not None else None}"
        elif type(mod).__module__.startswith("peft.tuners.lora") or (
            hasattr(mod, "lora_A") and hasattr(mod, "lora_B")
        ):
            label = "PEFT_LoraLayer"
            extra = lambda m: "base=%s loraA=%s loraB=%s" % (
                getattr(getattr(m, "base_layer", None), "weight", None).dtype,
                getattr(m.lora_A.get("default", None), "weight", None).dtype,
                getattr(m.lora_B.get("default", None), "weight", None).dtype,
            )
        elif "lora_A" in name or "lora_B" in name:
            label = "PEFT_lora_" + ("A" if "lora_A" in name else "B")
            extra = lambda m: f"weight={getattr(m, 'weight', None).dtype}"
        elif type(mod) is torch.nn.Linear and ".base_layer" in name:
            label = "PEFT_base_linear"
            extra = lambda m: f"weight={m.weight.dtype}"
        elif cls == "Conv1d" and ".conv1d" in name:
            label = "GDN_conv1d"
            extra = lambda m: f"weight={m.weight.dtype}"
        if label:
            handles.append(mod.register_forward_hook(hook_factory(label, extra)))

    os.makedirs(args.output_dir, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=args.max_seq_len,
            per_device_train_batch_size=args.per_device_batch,
            gradient_accumulation_steps=1,
            max_steps=args.steps,
            learning_rate=2e-4,
            logging_steps=1,
            optim=args.optim,
            lr_scheduler_type="linear",
            warmup_steps=0,
            seed=3407,
            output_dir=args.output_dir,
            report_to="none",
            save_strategy="no",
            fp16=(args.dtype == "fp16"),
            bf16=(args.dtype == "bf16"),
            packing=False,
            gradient_checkpointing=(args.gradient_checkpointing == "standard"),
            gradient_checkpointing_kwargs=(
                {"every_n_layers": 1} if args.gradient_checkpointing == "standard" else None
            ),
            disable_tqdm=True,
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    pre = {
        "args": {
            "fp16": trainer.args.fp16,
            "bf16": trainer.args.bf16,
            "gradient_checkpointing": trainer.args.gradient_checkpointing,
            "gradient_checkpointing_kwargs": trainer.args.gradient_checkpointing_kwargs,
            "optim": trainer.args.optim,
            "max_steps": trainer.args.max_steps,
        },
        "accelerator_mixed_precision": getattr(trainer.accelerator, "mixed_precision", None),
        "model": type(model).__module__ + "." + type(model).__name__,
        "compute_loss": loc(trainer.compute_loss),
        "compute_loss_func": str(trainer.compute_loss_func),
        "model_loss_function": str(getattr(model, "loss_function", None)),
        "base_loss_function": str(getattr(getattr(model, "base_model", None), "loss_function", None)),
        "forced_float32": {
            "model": getattr(model, "_unsloth_forced_float32", None),
            "base": getattr(getattr(model, "base_model", None), "_unsloth_forced_float32", None),
        },
        "gradient_checkpointing_attr": {
            "model": getattr(model, "_unsloth_gradient_checkpointing", None),
            "base": getattr(getattr(model, "base_model", None), "_unsloth_gradient_checkpointing", None),
        },
    }
    t0 = time.time()
    out = trainer.train()
    train_time = time.time() - t0
    for h in handles:
        h.remove()

    opt = trainer.optimizer
    opt_info = {
        "type": type(opt).__module__ + "." + type(opt).__name__ if opt is not None else None,
        "inner_type": (
            type(getattr(opt, "optimizer", None)).__module__ + "." + type(getattr(opt, "optimizer", None)).__name__
            if opt is not None and getattr(opt, "optimizer", None) is not None else None
        ),
        "state_count": len(getattr(opt, "state", {})) if opt is not None else None,
    }
    if opt is not None and getattr(opt, "state", None):
        for pid, st in list(opt.state.items())[:2]:
            opt_info.setdefault("sample_states", []).append({
                k: (str(v.dtype) + " " + str(tuple(v.shape)) if torch.is_tensor(v) else str(v))
                for k, v in st.items()
            })
        opt_info["param_group0_param_dtype"] = str(
            getattr(opt.param_groups[0]["params"][0], "dtype", None)
        )
    result = {
        "env": {k: v for k, v in os.environ.items() if "FLA" in k or "UNSLOTH" in k or "SM70" in k},
        "pre": pre,
        "train": {
            "metrics": out.metrics,
            "wall_s": train_time,
            "optimizer": opt_info,
        },
        "dtype_signatures": dtype_sigs,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
