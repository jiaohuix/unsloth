#!/usr/bin/env python3
"""LoRA SFT training/benchmark harness for the V100/RTX3090 Unsloth study.

Follows the official Unsloth Qwen3.5 recipe:
  FastLanguageModel/FastModel -> get_peft_model -> trl.SFTTrainer(SFTConfig)
  -> unsloth.chat_templates.train_on_responses_only(...)

Only the loss masking is delegated to Unsloth's native implementation. The
trainer subclass only counts tokens/timing and records machine-readable
metrics; it does not change training semantics.
"""
import argparse
import json
import math
from collections import defaultdict
import os
from contextlib import contextmanager, nullcontext
import random
import subprocess
import sys
import time

if "--expandable-segments" in sys.argv:
    # Must be set before torch initializes its caching allocator.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import unsloth  # must be imported before transformers
import torch
from torch.utils.checkpoint import checkpoint as _torch_checkpoint
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from transformers import TrainerCallback

from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * p
    f = int(k)
    c = min(f + 1, len(values) - 1)
    return values[f] + (values[c] - values[f]) * (k - f)


@contextmanager
def _skip_proj_recompute_context(proj):
    try:
        from unsloth.models._sm70_proj_fusion import skip_proj_recompute
    except Exception:
        yield
        return
    with skip_proj_recompute(proj):
        yield


@contextmanager
def _skip_down_recompute_context():
    """Let fast_lora skip the MLP down projection during a selective-GC recompute.

    The checkpointed function is only the MLP; its output is unobserved during
    replay and LoRA_MLP.backward rebuilds e/g/loRA gradients without h.
    """
    if os.environ.get("UNSLOTH_GC_SKIP_MLP_DOWN", "1") == "0":
        yield
        return
    try:
        from unsloth.kernels import fast_lora
    except Exception:
        yield
        return
    tls = fast_lora._SKIP_DOWN_TLS
    old = getattr(tls, "active", False)
    tls.active = True
    try:
        yield
    finally:
        tls.active = old


def _make_split_attention_wrapper(orig, owner):
    """Checkpoint the attention core after keeping q/k/v projections outside.

    The full-attention checkpoint normally replays q/k/v projections as part
    of every backward.  Those projections are linear in hidden_states, so it
    is equivalent (and cheaper) to run them once in the forward and pass their
    raw outputs as checkpoint inputs; replay then starts at q_norm/k_norm and
    only recomputes RoPE, SDPA and o_proj.  Only the training, no-cache,
    no-dropout, no-attn-weights path is eligible.
    """
    def wrapped(*args, **kwargs):
        if (
            args
            or not owner.training
            or not torch.is_grad_enabled()
            or kwargs.get("output_attentions", False)
        ):
            return orig(*args, **kwargs)
        hidden = kwargs.get("hidden_states")
        position_embeddings = kwargs.get("position_embeddings")
        attention_mask = kwargs.get("attention_mask")
        if (
            hidden is None
            or position_embeddings is None
            or kwargs.get("past_key_values") is not None
            or getattr(owner, "attention_dropout", 0.0) not in (0, 0.0, None)
            or not torch.is_tensor(hidden)
        ):
            return orig(*args, **kwargs)
        for name in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "o_proj", "head_dim"):
            if not hasattr(owner, name):
                return orig(*args, **kwargs)
        extra = {
            k: v for k, v in kwargs.items()
            if k not in ("hidden_states", "position_embeddings", "attention_mask", "past_key_values")
        }
        for value in extra.values():
            if torch.is_tensor(value) and value.requires_grad:
                return orig(*args, **kwargs)
        try:
            from transformers.models.qwen3_5.modeling_qwen3_5 import (
                apply_rotary_pos_emb, eager_attention_forward, ALL_ATTENTION_FUNCTIONS,
            )
        except Exception:
            return orig(*args, **kwargs)
        input_shape = hidden.shape[:-1]
        hidden_shape = (*input_shape, -1, owner.head_dim)
        q_only = os.environ.get("UNSLOTH_GC_SPLIT_ATTN", "0").lower() == "q"
        q_raw = owner.q_proj(hidden).view(*input_shape, -1, owner.head_dim * 2)
        if not q_only:
            k_raw = owner.k_proj(hidden)
            v_raw = owner.v_proj(hidden)
        cos, sin = position_embeddings
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            owner.config._attn_implementation, eager_attention_forward
        )
        returned_weights = [None]

        def inner_attention(qr, kr, vr):
            query_states, gate = torch.chunk(
                qr.view(*input_shape, -1, owner.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(*input_shape, -1)
            query_states = owner.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = owner.k_norm(kr.view(hidden_shape)).transpose(1, 2)
            value_states = vr.view(hidden_shape).transpose(1, 2)
            query_states, key_states = apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )
            if value_states.dtype != query_states.dtype:
                value_states = value_states.to(query_states.dtype)
            attn_output, attn_weights = attention_interface(
                owner,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not owner.training else owner.attention_dropout,
                scaling=owner.scaling,
                **extra,
            )
            returned_weights[0] = attn_weights
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            return owner.o_proj(attn_output)

        if q_only:
            def inner(_hs, qr):
                return inner_attention(qr, owner.k_proj(_hs), owner.v_proj(_hs))
            out = _torch_checkpoint(
                inner,
                hidden,
                q_raw,
                use_reentrant=False,
                determinism_check="none",
                preserve_rng_state=os.environ.get("UNSLOTH_GC_PRESERVE_RNG", "1") != "0",
            )
        else:
            out = _torch_checkpoint(
                inner_attention,
                q_raw,
                k_raw,
                v_raw,
                use_reentrant=False,
                determinism_check="none",
                preserve_rng_state=os.environ.get("UNSLOTH_GC_PRESERVE_RNG", "1") != "0",
            )
        return out, returned_weights[0]

    return wrapped


def _dynamic_gc_counts(length, attn0, mlp0):
    """Length-aware checkpoint counts.

    UNSLOTH_GC_DYNAMIC_LEVELS: comma-separated ``T:attn:mlp`` entries; the
    smallest threshold >= the padded sequence length selects its counts.
    UNSLOTH_GC_DYNAMIC_ALL_T: shorthand for ``T:0:0`` below this length.
    Above any matching threshold the static base counts are kept.
    """
    levels = os.environ.get("UNSLOTH_GC_DYNAMIC_LEVELS", "").strip()
    if levels:
        parsed = []
        for item in levels.split(","):
            parts = item.strip().split(":")
            if len(parts) != 3:
                continue
            try:
                parsed.append((float(parts[0]), int(parts[1]), int(parts[2])))
            except ValueError:
                continue
        parsed.sort(key=lambda x: x[0])
        for threshold, attn, mlp in parsed:
            if length <= threshold:
                return attn, mlp
        return attn0, mlp0
    all_t = float(os.environ.get("UNSLOTH_GC_DYNAMIC_ALL_T", "0") or 0)
    if all_t > 0 and length <= all_t:
        return 0, 0
    return attn0, mlp0


def apply_selective_gc(model, kind, skip_gdn=0, gdn_core_layers=0, gc_attn_layers=0, gc_mlp_layers=0):
    """Selective activation recomputation for Qwen3.5 decoder blocks.

    kind == "attn": checkpoint GDN + full-attention submodules.
    kind == "mlp":  checkpoint MLP submodule.
    kind == "gdn":  checkpoint GDN submodules (leave MLP/full-attention normal).
    For GDN targets, the first ``skip_gdn`` layers are left uncheckpointed, the
    next ``gdn_core_layers`` checkpoint only the chunk core (projections kept),
    and the rest get the whole-GDN checkpoint.
    """
    if kind not in ("attn", "attn_mlp", "mlp", "gdn", "gdn_mlp"):
        raise ValueError(f"unknown selective GC kind: {kind}")
    core_state = {"active": False}
    if kind in ("attn", "gdn", "gdn_mlp") and gdn_core_layers > 0:
        def wrap_core(orig):
            def core_call(q, k, v, g, beta, **kwargs):
                if core_state["active"] and torch.is_grad_enabled() and any(
                    isinstance(t, torch.Tensor) and t.requires_grad for t in (q, k, v, g, beta)
                ):
                    return _torch_checkpoint(
                        lambda qq, kk, vv, gg, bb: orig(qq, kk, vv, gg, bb, **kwargs),
                        q, k, v, g, beta, use_reentrant=False,
                    )
                return orig(q, k, v, g, beta, **kwargs)
            core_call._unsloth_selective_core = True
            return core_call
        for _name, _mod in list(sys.modules.items()):
            orig = getattr(_mod, "torch_chunk_gated_delta_rule", None)
            if orig is None or getattr(orig, "_unsloth_selective_core", False):
                continue
            setattr(_mod, "torch_chunk_gated_delta_rule", wrap_core(orig))

    count = 0
    dynamic = os.environ.get("UNSLOTH_GC_DYNAMIC", "0") != "0"
    gdn_index = 0
    attn_index = 0
    mlp_index = 0
    for module in model.modules():
        if not type(module).__name__.endswith("DecoderLayer"):
            continue
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = False
        targets = []
        if kind == "attn":
            for name in ("linear_attn", "self_attn"):
                target = getattr(module, name, None)
                if target is not None:
                    targets.append(target)
        elif kind == "attn_mlp":
            for name in ("linear_attn", "self_attn", "mlp"):
                target = getattr(module, name, None)
                if target is not None:
                    targets.append(target)
        elif kind == "gdn":
            target = getattr(module, "linear_attn", None)
            if target is not None:
                targets.append(target)
        elif kind == "gdn_mlp":
            for name in ("linear_attn", "mlp"):
                target = getattr(module, name, None)
                if target is not None:
                    targets.append(target)
        else:
            target = getattr(module, "mlp", None)
            if target is not None:
                targets.append(target)
        for target in targets:
            is_gdn = target is getattr(module, "linear_attn", None)
            is_attn = target is getattr(module, "self_attn", None)
            is_mlp = target is getattr(module, "mlp", None)
            if is_attn:
                this_attn = attn_index
                attn_index += 1
            if is_mlp:
                this_mlp = mlp_index
                mlp_index += 1
            if not dynamic and is_attn and gc_attn_layers > 0 and this_attn >= gc_attn_layers:
                continue
            if not dynamic and is_mlp and gc_mlp_layers > 0 and this_mlp >= gc_mlp_layers:
                continue
            if is_gdn and kind in ("attn", "gdn", "gdn_mlp", "attn_mlp"):
                this_gdn = gdn_index
                gdn_index += 1
                if this_gdn < skip_gdn:
                    continue
                if this_gdn < skip_gdn + gdn_core_layers:
                    original = target.forward

                    def make_outer(orig):
                        def outer(*args, **kwargs):
                            prev = core_state["active"]
                            core_state["active"] = True
                            try:
                                return orig(*args, **kwargs)
                            finally:
                                core_state["active"] = prev
                        return outer

                    target.forward = make_outer(original)
                    count += 1
                    continue
            original = target.forward

            def make_wrapper(
                orig, owner, skip_down_recompute=False, skip_proj_recompute=None,
                is_attn_target=False, is_mlp_target=False,
                attn_idx=0, mlp_idx=0,
            ):
                def wrapped(*args, **kwargs):
                    if not owner.training or not torch.is_grad_enabled():
                        return orig(*args, **kwargs)
                    hidden = kwargs.pop("hidden_states", None)
                    if hidden is not None:
                        args = (hidden,) + args
                    if not any(isinstance(a, torch.Tensor) and a.requires_grad for a in args):
                        return orig(*args, **kwargs)
                    if dynamic:
                        length = (
                            args[0].shape[1]
                            if args and isinstance(args[0], torch.Tensor) and args[0].ndim > 1
                            else 0
                        )
                        dyn_attn, dyn_mlp = _dynamic_gc_counts(
                            length, gc_attn_layers, gc_mlp_layers
                        )
                        if is_attn_target and attn_idx >= dyn_attn:
                            return orig(*args, **kwargs)
                        if is_mlp_target and mlp_idx >= dyn_mlp:
                            return orig(*args, **kwargs)
                    ckpt_kwargs = {}
                    if skip_down_recompute:
                        ckpt_kwargs["context_fn"] = lambda: (
                            nullcontext(), _skip_down_recompute_context()
                        )
                    elif skip_proj_recompute is not None:
                        ckpt_kwargs["context_fn"] = lambda: (
                            nullcontext(), _skip_proj_recompute_context(skip_proj_recompute)
                        )
                    ckpt_kwargs.setdefault("determinism_check", "none")
                    ckpt_kwargs.setdefault(
                        "preserve_rng_state",
                        os.environ.get("UNSLOTH_GC_PRESERVE_RNG", "1") != "0",
                    )
                    return _torch_checkpoint(
                        lambda *a: orig(*a, **kwargs), *args, use_reentrant=False, **ckpt_kwargs
                    )
                return wrapped

            _attn_proj = None
            if (
                os.environ.get("UNSLOTH_GC_SKIP_ATTN_OUT", "0") != "0"
                and target is getattr(module, "self_attn", None)
            ):
                _attn_proj = getattr(target, "o_proj", None)
            if (
                target is getattr(module, "self_attn", None)
                and os.environ.get("UNSLOTH_GC_SPLIT_ATTN", "0") != "0"
            ):
                target.forward = _make_split_attention_wrapper(original, target)
            else:
                target.forward = make_wrapper(
                    original,
                    target,
                    skip_down_recompute=(target is getattr(module, "mlp", None)),
                    skip_proj_recompute=_attn_proj,
                    is_attn_target=is_attn,
                    is_mlp_target=is_mlp,
                    attn_idx=this_attn if is_attn else 0,
                    mlp_idx=this_mlp if is_mlp else 0,
                )
            count += 1
    return count

def git_commit(path):
    try:
        return subprocess.run(
            ["git", "-C", path, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


class CountingSFTTrainer(SFTTrainer):
    """SFTTrainer that records non-padding/supervised tokens and timings."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.token_counter = 0
        self.padded_token_counter = 0
        self.supervised_counter = 0
        self.micro_counter = 0
        self.micro_times = []
        self.optimizer_times = []
        self.nan_micro_steps = 0
        self.step_end_times = []
        self.fwd_times = []
        self.bwd_times = []
        self.micro_seq_lens = []

    def training_step(self, model, inputs, num_items_in_batch=None):
        if "attention_mask" in inputs:
            self.token_counter += int(inputs["attention_mask"].sum().item())
        elif "input_ids" in inputs:
            self.token_counter += int(inputs["input_ids"].numel())
        if "input_ids" in inputs:
            self.padded_token_counter += int(inputs["input_ids"].numel())
            self.micro_seq_lens.append(int(inputs["input_ids"].shape[1]))
        if "labels" in inputs:
            self.supervised_counter += int((inputs["labels"] != -100).sum().item())
        self.micro_counter += 1
        t0 = time.perf_counter()
        if getattr(self, "profile_phases", False):
            from torch.profiler import record_function

            cp_context, prep_inputs = self._prepare_context_parallel_inputs(model, inputs)
            with cp_context():
                model.train()
                prep_inputs = self._prepare_inputs(prep_inputs)
                ev_f0 = torch.cuda.Event(enable_timing=True)
                ev_f1 = torch.cuda.Event(enable_timing=True)
                ev_b0 = torch.cuda.Event(enable_timing=True)
                ev_b1 = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                ev_f0.record()
                with record_function("FORWARD"), self.compute_loss_context_manager():
                    loss = self.compute_loss(model, prep_inputs, num_items_in_batch=num_items_in_batch)
                ev_f1.record()
                torch.cuda.synchronize()
                self.fwd_times.append(ev_f0.elapsed_time(ev_f1) / 1000.0)
                if (
                    not self.model_accepts_loss_kwargs or num_items_in_batch is None
                ) and self.compute_loss_func is None:
                    loss = loss / self.current_gradient_accumulation_steps
                ev_b0.record()
                with record_function("BACKWARD"):
                    self.accelerator.backward(loss)
                ev_b1.record()
                torch.cuda.synchronize()
                self.bwd_times.append(ev_b0.elapsed_time(ev_b1) / 1000.0)
                out = loss.detach()
        else:
            try:
                out = super().training_step(model, inputs, num_items_in_batch)
            except TypeError:
                out = super().training_step(model, inputs)
        self.micro_times.append(time.perf_counter() - t0)
        if torch.is_tensor(out) and not torch.isfinite(out).all():
            self.nan_micro_steps += 1
        return out

    def optimizer_step(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = super().optimizer_step(*args, **kwargs)
        self.optimizer_times.append(time.perf_counter() - t0)
        return out


class BudgetCallback(TrainerCallback):
    def __init__(self, max_tokens):
        self.max_tokens = max_tokens
        self.stop_reason = None
        self.trainer = None
        self.step_tokens = []
        self.step_padded_tokens = []

    def on_step_end(self, args, state, control, **kwargs):
        trainer = kwargs.get("trainer") or self.trainer
        if trainer is not None:
            trainer.step_end_times.append(time.time())
            self.step_tokens.append(trainer.token_counter)
            self.step_padded_tokens.append(trainer.padded_token_counter)
        if trainer is not None and self.max_tokens and trainer.token_counter >= self.max_tokens:
            self.stop_reason = "max_tokens"
            control.should_training_stop = True
        return control


def load_text_dataset(path, tokenizer, max_seq_len, limit=None):
    texts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            texts.append(
                tokenizer.apply_chat_template(
                    row["messages"], tokenize=False, add_generation_prompt=False
                )
            )
            if limit and len(texts) >= limit:
                break
    # Tokenized lengths (truncated like SFTConfig max_length) for budget planning.
    lengths = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        lengths.append(min(len(ids), max_seq_len))
    return Dataset.from_dict({"text": texts, "length": lengths}), lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/models/Qwen3.5-0.8B")
    parser.add_argument("--task", default="gsm8k")
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="QLoRA: frozen NF4 4-bit base, 16-bit LoRA adapters")
    parser.add_argument("--load-in-8bit", action="store_true",
                        help="8-bit frozen base path (bitsandbytes fallback on SM70)")
    parser.add_argument("--rotated-int8-base", action="store_true",
                        help="W8A16 frozen base: rotated int8 weights + FP16 LoRA")
    parser.add_argument("--nvfp4-base", action="store_true",
                        help="W4A16 NVFP4 frozen base (Unsloth load_in_4bit='nvfp4')")
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "auto"], default="auto")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--lr-scheduler-type", default="linear")
    parser.add_argument("--optimizer", choices=["adamw_torch", "adamw_8bit"], default="adamw_8bit")
    parser.add_argument("--gradient-checkpointing", choices=["unsloth", "standard", "off"], default="unsloth")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max-optimizer-steps", type=int, default=1000)
    parser.add_argument("--max-tokens", type=int, default=3_000_000)
    parser.add_argument("--max-epochs", type=int, default=1)
    parser.add_argument("--warmup-micro-steps", type=int, default=10)
    parser.add_argument("--packing", action="store_true")
    parser.add_argument("--max-train-examples", type=int, default=0)
    parser.add_argument("--save-adapter", action="store_true")
    parser.add_argument("--save-steps", type=int, default=0,
                        help="Save a resumable checkpoint every N optimizer steps (0=off)")
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--gdn-backend", choices=["auto", "stock", "sm70_torch"], default="stock",
        help="auto lets Unsloth's SM70 detector choose (formal backend); "
             "stock/sm70_torch force an arm for controlled comparison",
    )
    parser.add_argument("--sampling-strategy", choices=["random", "group_by_length", "batch_rebalance", "global_sort"], default="random")
    parser.add_argument("--gc-skip-every", type=int, default=0)
    parser.add_argument("--gc-attn-layers", type=int, default=0,
                        help="with attn_mlp, checkpoint at most this many self_attn modules (0=all)")
    parser.add_argument("--gc-mlp-layers", type=int, default=0,
                        help="with attn_mlp, checkpoint at most this many MLP modules (0=all)")
    parser.add_argument(
        "--selective-gc", choices=["none", "attn", "attn_mlp", "mlp", "gdn", "gdn_mlp"], default="none",
        help="checkpoint only attn/GDN, MLP, or GDN per decoder layer (whole-layer GC disabled)",
    )
    parser.add_argument("--selective-gc-skip-gdn", type=int, default=0,
                        help="with attn/gdn selective GC, leave the first N GDN modules uncheckpointed")
    parser.add_argument("--gdn-core-layers", type=int, default=0,
                        help="after skipped GDN layers, checkpoint only the GDN chunk core for the next N layers (projections kept)")
    parser.add_argument("--pad-to-multiple", type=int, default=0)
    parser.add_argument("--gc-every-n-layers", type=int, default=1)
    parser.add_argument("--expandable-segments", action="store_true")
    parser.add_argument("--no-forced-float32", action="store_true",
                        help="experimental: keep Qwen3.5 in FP16/autocast instead of Unsloth forced-float32")
    parser.add_argument("--block-compile", action="store_true")
    parser.add_argument(
        "--gdn-variant", choices=["current", "v2", "zoo"], default="current",
        help="Experimental candidate switch for operator A/B (not production default)",
    )
    parser.add_argument("--profile-dir", default=None)
    parser.add_argument("--phase-timing", action="store_true")
    parser.add_argument("--profile-after-steps", type=int, default=2)
    parser.add_argument("--profile-num-steps", type=int, default=1)
    parser.add_argument("--profile-with-stack", action="store_true")
    parser.add_argument("--profile-record-shapes", action="store_true")
    parser.add_argument("--gemm-shape-out", default=None,
                        help="write real Linear M/N/K call counts observed during training")
    args = parser.parse_args()
    if sum(bool(x) for x in (args.load_in_4bit, args.load_in_8bit, args.rotated_int8_base, args.nvfp4_base)) > 1:
        parser.error("only one base-loading mode may be selected")

    # Explicit backend choice also controls the core auto-detection added for
    # SM70. "stock" must stay stock for A/B runs even on a V100.
    if args.gdn_backend == "stock":
        os.environ["UNSLOTH_GDN_SM70_TORCH"] = "0"
    elif args.gdn_backend == "sm70_torch":
        os.environ.setdefault("UNSLOTH_GDN_SM70_TORCH", "1")

    try:
        from unsloth.models._sm70_fp32out import patch_fp32out_mm
        _fp32out = patch_fp32out_mm()
        if _fp32out:
            print(json.dumps({"event": "sm70_fp32out_mm", "patched": _fp32out}), flush=True)
    except Exception:
        pass

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.dtype == "auto":
        dtype_arg = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype_arg = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    use_fp16 = dtype_arg == torch.float16
    use_bf16 = dtype_arg == torch.bfloat16

    gpu = torch.cuda.current_device()
    gpu_name = torch.cuda.get_device_name(gpu)
    cap = torch.cuda.get_device_capability(gpu)
    torch.cuda.reset_peak_memory_stats(gpu)
    t_load = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        args.model,
        max_seq_length=args.max_seq_len,
        dtype=dtype_arg,
        load_in_4bit=("nvfp4" if args.nvfp4_base else args.load_in_4bit),
        load_in_8bit=args.load_in_8bit,
        full_finetuning=False,
        text_only=True,
    )
    load_time_s = time.perf_counter() - t_load
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[m.strip() for m in args.target_modules.split(",") if m.strip()],
        use_gradient_checkpointing=(
            False
            if args.gradient_checkpointing == "off" or args.selective_gc != "none"
            else True if args.gradient_checkpointing == "standard"
            else "unsloth"
        ),
        random_state=args.seed,
        bias="none",
        use_rslora=False,
        loftq_config=None,
    )
    if args.rotated_int8_base:
        from unsloth.models._sm70_rotated_int8 import quantize_rotated_int8
        n_rot, skipped_rot = quantize_rotated_int8(model)
        print(json.dumps({"event": "rotated_int8_base", "quantized": n_rot, "skipped": skipped_rot[:8]}), flush=True)
    if args.gdn_backend == "sm70_torch":
        from unsloth.models import _gdn_sm70 as sm70_gdn

        patched = sm70_gdn.patch_gdn_backend()
        print(json.dumps({"event": "gdn_patched", "modules": patched}), flush=True)
    if args.gdn_variant != "current":
        if args.gdn_variant == "v2":
            from unsloth.models._gdn_sm70 import (
                _chunk_gated_delta_rule_single_impl_v2 as _impl_v2,
            )

            def _variant(query, key, value, g, beta, chunk_size=None,
                         initial_state=None, output_final_state=False,
                         use_qk_l2norm_in_kernel=False, cu_seqlens=None, **kwargs):
                return _impl_v2(
                    query, key, value, g, beta,
                    chunk_size=(chunk_size or 64),
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )
        else:
            # The training process imports Unsloth, so unsloth_zoo's normal
            # package import is available here.
            from unsloth_zoo.gdn_torch_chunk import (
                torch_chunk_gated_delta_rule as _zoo,
            )

            def _variant(query, key, value, g, beta, chunk_size=None,
                         initial_state=None, output_final_state=False,
                         use_qk_l2norm_in_kernel=False, cu_seqlens=None, **kwargs):
                return _zoo(
                    query, key, value, g, beta,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    cu_seqlens=cu_seqlens,
                )
        variant_mods = []
        for _name, _mod in list(sys.modules.items()):
            if _mod is not None and hasattr(_mod, "torch_chunk_gated_delta_rule"):
                try:
                    setattr(_mod, "torch_chunk_gated_delta_rule", _variant)
                    variant_mods.append(_name)
                except Exception:
                    pass
        print(json.dumps({"event": "gdn_variant", "variant": args.gdn_variant, "modules": variant_mods}), flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    param_info = {
        "trainable_params": n_trainable,
        "total_params": n_total,
        "trainable_ratio": n_trainable / n_total,
        "param_dtypes": {},
        "target_modules": args.target_modules,
    }
    for p in model.parameters():
        key = str(p.dtype)
        param_info["param_dtypes"][key] = param_info["param_dtypes"].get(key, 0) + p.numel()
    print(json.dumps({"event": "model_loaded", "load_time_s": load_time_s, **param_info}), flush=True)

    train_path = args.train_file or f"data/processed/{args.task}/train.jsonl"
    t_data = time.perf_counter()
    dataset, lengths = load_text_dataset(
        train_path, tokenizer, args.max_seq_len, limit=(args.max_train_examples or None)
    )
    train_sampling = args.sampling_strategy
    data_time = time.perf_counter() - t_data
    n_examples = len(dataset)
    mean_len = sum(lengths) / max(n_examples, 1)
    epochs_steps = math.ceil(n_examples / max(args.micro_batch, 1) / max(args.grad_accum, 1)) * args.max_epochs
    budget_steps = max(1, int(args.max_tokens / max(mean_len * args.micro_batch * args.grad_accum, 1)))
    max_steps = min(args.max_optimizer_steps, epochs_steps, budget_steps)
    if args.sampling_strategy == "global_sort":
        # Preserve the unbiased sample subset of a partial epoch: randomly pick
        # the examples that the optimizer steps will consume, then sort only that
        # selected set by length.  This avoids selecting the longest examples in
        # a partial-epoch run.  Data, micro/effective batch and steps are unchanged.
        effective = max(args.micro_batch, 1) * max(args.grad_accum, 1)
        n_used = min(n_examples, max_steps * effective)
        rng = random.Random(args.seed)
        perm = list(range(n_examples))
        rng.shuffle(perm)
        used = perm[:n_used]
        used.sort(key=lambda i: lengths[i], reverse=True)
        rest = perm[n_used:]
        rest.sort(key=lambda i: lengths[i], reverse=True)
        order = used + rest
        dataset = dataset.select(order)
        lengths = [lengths[i] for i in order]
        train_sampling = "sequential"
    print(json.dumps({
        "event": "data_ready", "examples": n_examples, "mean_tokens": mean_len,
        "data_time_s": data_time, "epochs_steps": epochs_steps,
        "budget_steps": budget_steps, "max_steps": max_steps,
    }), flush=True)

    output_dir = args.output_dir or f"results/{args.task}_train"
    os.makedirs(output_dir, exist_ok=True)

    trainer = CountingSFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=args.max_seq_len,
            per_device_train_batch_size=args.micro_batch,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=args.warmup_steps,
            max_steps=max_steps,
            learning_rate=args.lr,
            logging_steps=args.log_every,
            optim=args.optimizer,
            weight_decay=args.weight_decay,
            lr_scheduler_type=args.lr_scheduler_type,
            seed=args.seed,
            output_dir=output_dir,
            report_to="none",
            save_strategy=("steps" if args.save_steps > 0 else "no"),
            save_steps=(args.save_steps if args.save_steps > 0 else 500),
            save_total_limit=(args.save_total_limit if args.save_steps > 0 else None),
            fp16=use_fp16,
            bf16=use_bf16,
            packing=args.packing,
            pad_to_multiple_of=(args.pad_to_multiple or None),
            train_sampling_strategy=train_sampling,
            length_column_name="length",
            gradient_checkpointing=(
                args.gradient_checkpointing == "standard" and args.selective_gc == "none"
            ),
            gradient_checkpointing_kwargs=(
                {"every_n_layers": args.gc_every_n_layers}
                if args.gradient_checkpointing == "standard" and args.selective_gc == "none"
                else None
            ),
            disable_tqdm=True,
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    trainer.profile_phases = bool(args.profile_dir or args.phase_timing)
    if args.block_compile:
        # Experimental: keep the trainer's forced-float32 mode but enable block
        # compilation (the flag is read per layer at forward time).
        os.environ["UNSLOTH_FORCE_FLOAT32"] = "0"
        os.environ.setdefault("UNSLOTH_BLOCK_COMPILE", "1")
        trainer.model._unsloth_forced_float32 = False
        for _m in trainer.model.modules():
            if "_unsloth_forced_float32" in _m.__dict__:
                _m.__dict__["_unsloth_forced_float32"] = False
        from unsloth.models._block_compile import patch_block_compile
        _wrapped = patch_block_compile(trainer.model)
        print({"event": "block_compile", "wrapped_classes": [str(c) for c in _wrapped]}, flush=True)

    if args.no_forced_float32:
        os.environ["UNSLOTH_FORCE_FLOAT32"] = "0"
        for _m in trainer.model.modules():
            if "_unsloth_forced_float32" in getattr(_m, "__dict__", {}):
                _m._unsloth_forced_float32 = False
        trainer.model._unsloth_forced_float32 = False
        print(json.dumps({"event": "no_forced_float32"}), flush=True)

    if args.selective_gc != "none":
        n_sel = apply_selective_gc(trainer.model, args.selective_gc,
                                   args.selective_gc_skip_gdn, args.gdn_core_layers,
                                   args.gc_attn_layers, args.gc_mlp_layers)
        print(json.dumps({"event": "selective_gc", "kind": args.selective_gc,
                          "modules": n_sel, "skip_gdn": args.selective_gc_skip_gdn,
                          "gdn_core_layers": args.gdn_core_layers,
                          "gc_attn_layers": args.gc_attn_layers,
                          "gc_mlp_layers": args.gc_mlp_layers}), flush=True)

    if os.environ.get("UNSLOTH_SM70_GDN_INNER_CKPT", "0").strip().lower() not in ("", "0", "false", "off", "no"):
        from unsloth.models._gdn_sm70_ckpt import patch_gdn_inner_checkpoint
        n_inner = patch_gdn_inner_checkpoint(trainer.model)
        print(json.dumps({"event": "gdn_inner_ckpt", "modules": n_inner}), flush=True)

    if args.gc_skip_every > 0:
        skipped = 0
        seen = 0
        for mod in trainer.model.modules():
            if type(mod).__name__.endswith("DecoderLayer") and hasattr(mod, "gradient_checkpointing"):
                if seen % args.gc_skip_every == 0:
                    mod.gradient_checkpointing = False
                    skipped += 1
                seen += 1
        print(json.dumps({"event": "gc_skip_layers", "seen": seen, "skipped": skipped}), flush=True)

    class GcSkipAfterEnableCallback(TrainerCallback):
        """Apply selective GC skipping after Trainer.train() enables GC.

        Pre-train attribute edits are overwritten by Trainer's
        gradient_checkpointing_enable() at the start of train().
        """

        def __init__(self, trainer, every):
            self.trainer = trainer
            self.every = every

        def on_train_begin(self, args, state, control, **kwargs):
            if self.every <= 0:
                return
            skipped = 0
            seen = 0
            for mod in self.trainer.model.modules():
                if type(mod).__name__.endswith("DecoderLayer") and hasattr(mod, "gradient_checkpointing"):
                    mod.gradient_checkpointing = (seen % self.every != 0)
                    if not mod.gradient_checkpointing:
                        skipped += 1
                    seen += 1
            print(json.dumps({"event": "gc_skip_after_enable", "seen": seen, "skipped": skipped}), flush=True)

    if args.profile_dir:
        # Module-level record_function labels so the profiler can attribute GPU time to
        # GDN / full attention / MLP / LM head / loss. Nested child modules are skipped.
        from torch.profiler import record_function

        def wrap_forward(module, label):
            original = module.forward

            def wrapped(*a, **kw):
                with record_function(label):
                    return original(*a, **kw)

            module.forward = wrapped

        prof_model = trainer.model
        wrapped_count = {}
        for name, module in prof_model.named_modules():
            label = None
            if name.endswith(".linear_attn"):
                label = "UNSLOTH_GDN"
            elif name.endswith(".self_attn"):
                label = "UNSLOTH_ATTN"
            elif name.endswith(".mlp"):
                label = "UNSLOTH_MLP"
            elif name.endswith(".lm_head") or name == "lm_head":
                label = "UNSLOTH_LM_HEAD"
            elif name.endswith(".embed_tokens"):
                label = "UNSLOTH_EMBED"
            elif name.endswith(".input_layernorm") or name.endswith(".post_attention_layernorm"):
                label = "UNSLOTH_NORM"
            if label:
                wrap_forward(module, label)
                wrapped_count[label] = wrapped_count.get(label, 0) + 1
        print(json.dumps({"event": "profile_wrapped", "modules": wrapped_count}), flush=True)
    gemm_records = None
    if args.gemm_shape_out:
        gemm_records = defaultdict(lambda: {"calls": 0, "total_M": 0, "M_values": set(), "dtype": None})
        leaf_classes = {"Linear", "Linear4bit", "Linear8bitLt"}

        def _gemm_pre_hook(name, mod):
            cls_name = type(mod).__name__
            if cls_name not in leaf_classes or hasattr(mod, "base_layer"):
                return None
            K = int(getattr(mod, "in_features", 0) or 0)
            N = int(getattr(mod, "out_features", 0) or 0)
            if K <= 0 or N <= 0:
                return None

            def hook(_mod, inputs):
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                x = inputs[0]
                if x.numel() == 0:
                    return
                M = int(x.numel() // K)
                key = (name, K, N)
                rec = gemm_records[key]
                rec["calls"] += 1
                rec["total_M"] += M
                rec["M_values"].add(M)
                rec["dtype"] = str(x.dtype)

            return mod.register_forward_pre_hook(hook)

        for _name, _mod in trainer.model.named_modules():
            _gemm_pre_hook(_name, _mod)
        print(json.dumps({"event": "gemm_shape_hooks", "modules": len(gemm_records)}), flush=True)

    budget_callback = BudgetCallback(args.max_tokens)
    budget_callback.trainer = trainer
    trainer.add_callback(budget_callback)
    if args.gc_skip_every > 0:
        trainer.add_callback(GcSkipAfterEnableCallback(trainer, args.gc_skip_every))

    class SteadyProfilerCallback(TrainerCallback):
        def __init__(self, out_dir, start_step, num_steps, with_stack=False, record_shapes=False):
            self.out_dir = out_dir
            self.start_step = start_step
            self.num_steps = num_steps
            self.with_stack = with_stack
            self.record_shapes = record_shapes
            self.prof = None
            self.table = None

        def on_step_begin(self, args, state, control, **kwargs):
            if state.global_step == self.start_step:
                from torch.profiler import ProfilerActivity, profile

                self.prof = profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=self.record_shapes,
                    profile_memory=False,
                    with_stack=self.with_stack,
                )
                torch.cuda.synchronize()
                self.prof.__enter__()

        def on_step_end(self, args, state, control, **kwargs):
            if self.prof is not None and state.global_step >= self.start_step + self.num_steps:
                torch.cuda.synchronize()
                self.prof.__exit__(None, None, None)
                os.makedirs(self.out_dir, exist_ok=True)
                trace_path = os.path.join(self.out_dir, "trace.json")
                self.prof.export_chrome_trace(trace_path)
                self.table = self.prof.key_averages().table(
                    sort_by="cuda_time_total", row_limit=60
                )
                with open(os.path.join(self.out_dir, "key_averages.txt"), "w", encoding="utf-8") as f:
                    f.write(self.table)
                self.prof = None

    if args.profile_dir:
        trainer.add_callback(
            SteadyProfilerCallback(
                args.profile_dir, args.profile_after_steps, args.profile_num_steps,
                with_stack=args.profile_with_stack, record_shapes=args.profile_record_shapes,
            )
        )
    train_start_unix = time.time()
    t_train = time.perf_counter()
    train_out = trainer.train(resume_from_checkpoint=args.resume)
    train_wall = time.perf_counter() - t_train
    train_end_unix = time.time()
    torch.cuda.synchronize(gpu)

    micro_times = trainer.micro_times
    opt_times = trainer.optimizer_times
    timed = micro_times[args.warmup_micro_steps:] if len(micro_times) > args.warmup_micro_steps else micro_times
    stop_reason = budget_callback.stop_reason or (
        "max_optimizer_steps" if trainer.state.global_step >= args.max_optimizer_steps else "schedule_complete"
    )
    if trainer.state.global_step >= max_steps and budget_callback.stop_reason is None:
        if max_steps == budget_steps and max_steps < args.max_optimizer_steps:
            stop_reason = "token_budget_planned_steps"
        elif max_steps == epochs_steps:
            stop_reason = "max_epochs"
        else:
            stop_reason = "max_optimizer_steps"

    log_history = list(trainer.state.log_history)
    loss_entries = [h for h in log_history if "loss" in h]
    step_diffs = [
        trainer.step_end_times[i + 1] - trainer.step_end_times[i]
        for i in range(len(trainer.step_end_times) - 1)
    ]
    step_token_counts = []
    prev_tokens = 0
    for cumulative in budget_callback.step_tokens:
        step_token_counts.append(max(0, cumulative - prev_tokens))
        prev_tokens = cumulative
    steps_done = len(trainer.step_end_times)
    # Steady window: optimizer steps 3..N (exclude the first two, whose
    # timing includes cache/compile warmup). step_diffs[i] is the duration
    # of step i+2, so step_diffs[1:] aligns with step_token_counts[2:].
    if len(step_token_counts) >= 3 and len(step_diffs) >= 2:
        steady_tokens = sum(step_token_counts[2:])
        steady_time = sum(step_diffs[1:])
    else:
        steady_tokens = None
        steady_time = None
    steady_step_diffs = step_diffs[1:] if len(step_diffs) > 1 else step_diffs
    steady_step_time = percentile(steady_step_diffs, 0.5)
    tokens_per_optimizer_step = (
        trainer.token_counter / steps_done if steps_done > 0 else None
    )
    metrics = {
        "config": vars(args),
        "environment": {
            "gpu_name": gpu_name,
            "capability": list(cap),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": __import__("transformers").__version__,
            "trl": __import__("trl").__version__,
            "unsloth_path": unsloth.__file__,
            "unsloth_version": getattr(unsloth, "__version__", None),
            "unsloth_zoo_version": __import__("unsloth_zoo").__version__,
            "unsloth_commit": git_commit("/work/unsloth"),
            "force_float32": os.environ.get("UNSLOTH_FORCE_FLOAT32"),
            "unsloth_compile_disable": os.environ.get("UNSLOTH_COMPILE_DISABLE"),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        },
        "param_info": param_info,
        "load_time_s": load_time_s,
        "data_time_s": data_time,
        "dataset_examples": n_examples,
        "dataset_mean_tokens": mean_len,
        "max_steps_planned": max_steps,
        "stop_reason": stop_reason,
        "micro_steps": trainer.micro_counter,
        "optimizer_steps": trainer.state.global_step,
        "optimizer_steps_this_run": steps_done,
        "nonpad_tokens": trainer.token_counter,
        "padded_tokens": trainer.padded_token_counter,
        "padding_ratio": (
            trainer.padded_token_counter / trainer.token_counter
            if trainer.token_counter > 0 else None
        ),
        "supervised_tokens": trainer.supervised_counter,
        "nan_micro_steps": trainer.nan_micro_steps,
        "train_wall_s": train_wall,
        "train_runtime_s": train_out.metrics.get("train_runtime"),
        "train_start_unix": train_start_unix,
        "train_end_unix": train_end_unix,
        "step_end_times": trainer.step_end_times,
        "step_nonpad_tokens": step_token_counts,
        "step_end_times_rel_s": (
            [t - trainer.step_end_times[0] for t in trainer.step_end_times]
            if trainer.step_end_times else []
        ),
        "forward_times_s": trainer.fwd_times,
        "backward_times_s": trainer.bwd_times,
        "micro_padded_seq_lens": trainer.micro_seq_lens,
        "micro_step_time_s": {
            "median": percentile(timed, 0.5),
            "p90": percentile(timed, 0.9),
            "mean": (sum(timed) / len(timed)) if timed else None,
            "timed_steps": len(timed),
        },
        "optimizer_step_time_s": {
            "median": percentile(opt_times, 0.5),
            "p90": percentile(opt_times, 0.9),
        },
        "optimizer_step_effective_s": {
            "median_excluding_first": steady_step_time,
            "p90_excluding_first": percentile(steady_step_diffs, 0.9),
            "all_diffs_s": step_diffs,
            "tokens_per_optimizer_step": tokens_per_optimizer_step,
            "effective_tokens_per_s": (
                tokens_per_optimizer_step / steady_step_time
                if tokens_per_optimizer_step and steady_step_time else None
            ),
            "steady_aggregate_tokens_per_s": (
                steady_tokens / steady_time
                if steady_tokens is not None and steady_time and steady_time > 0
                else None
            ),
            "steady_window_tokens": steady_tokens,
            "steady_window_s": steady_time,
            "steady_window_definition": "optimizer steps 3..N (first two excluded)",
        },
        "throughput": {
            "nonpad_tokens_per_s_wall": trainer.token_counter / train_wall if train_wall > 0 else None,
            "padded_tokens_per_s_wall": trainer.padded_token_counter / train_wall if train_wall > 0 else None,
            "supervised_tokens_per_s_wall": trainer.supervised_counter / train_wall if train_wall > 0 else None,
            "optimizer_steps_per_s_wall": trainer.state.global_step / train_wall if train_wall > 0 else None,
            "nonpad_tokens_per_s_steady": (
                (trainer.token_counter / train_wall) if train_wall > 0 else None
            ),
        },
        "peak_allocated_gb": torch.cuda.max_memory_allocated(gpu) / 1024**3,
        "peak_reserved_gb": torch.cuda.max_memory_reserved(gpu) / 1024**3,
        "trainer_metrics": {k: v for k, v in train_out.metrics.items() if isinstance(v, (int, float, str, bool))},
        "log_history_tail": loss_entries[-20:],
        "train_log_history": log_history,
    }
    if args.save_adapter:
        adapter_dir = os.path.join(output_dir, "adapter")
        trainer.model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        metrics["adapter_path"] = adapter_dir
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    if args.gemm_shape_out and gemm_records is not None:
        entries = []
        for (name, K, N), rec in sorted(gemm_records.items()):
            entries.append({
                "module": name, "K": K, "N": N, "calls": rec["calls"],
                "total_M": rec["total_M"], "calls_per_step": rec["calls"] / max(trainer.state.global_step, 1),
                "M_values": sorted(rec["M_values"]), "dtype": rec["dtype"],
            })
        shape_payload = {
            "optimizer_steps": trainer.state.global_step,
            "note": "counts include checkpoint recomputation forward calls",
            "entries": entries,
        }
        os.makedirs(os.path.dirname(args.gemm_shape_out) or ".", exist_ok=True)
        with open(args.gemm_shape_out, "w", encoding="utf-8") as f:
            json.dump(shape_payload, f, indent=2, ensure_ascii=False)
        print(json.dumps({"event": "gemm_shapes", "path": args.gemm_shape_out, "entries": len(entries)}), flush=True)
    print(json.dumps({
        "event": "done", "metrics_path": metrics_path,
        "throughput": metrics["throughput"],
        "stop_reason": stop_reason,
        "optimizer_steps": metrics["optimizer_steps"],
        "nonpad_tokens": metrics["nonpad_tokens"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
