"""Selective inner checkpointing for Qwen3.5 GDN training forwards.

The stock selective GC treats the whole linear-attention module as one unit or
checkpoints only the chunk core.  Both choices recompute the large frozen-base
projections for the layers that keep the outer checkpoint.  This wrapper moves
the projections *outside* the checkpoint and recomputes only causal-conv +
gates + chunk recurrence + gated norm from the projection outputs.  That keeps
the frozen-base GEMMs out of backward recompute while saving much less than the
full internal activation set.

Opt-in via UNSLOTH_SM70_GDN_INNER_CKPT=1.  This is an experimental training
path; inference/cache forwards and any module whose captured base parameters
need gradients fall back to the original forward unchanged.
"""
from __future__ import annotations

import os
import sys
import types

import torch
import torch.nn.functional as F


def _truthy_env(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "false", "off", "no")


def _is_qwen35_gdn(module) -> bool:
    return (
        "Qwen3_5GatedDeltaNet" in type(module).__name__
        and all(
            hasattr(module, attr)
            for attr in (
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_b",
                "in_proj_a",
                "conv1d",
                "norm",
                "out_proj",
                "A_log",
                "dt_bias",
            )
        )
    )


def _captured_params_need_grad(module) -> bool:
    params = []
    for owner in ("conv1d", "norm"):
        sub = getattr(module, owner, None)
        if sub is not None:
            params.extend(p for p in sub.parameters())
    params.extend([getattr(module, "A_log"), getattr(module, "dt_bias")])
    return any(p is not None and p.requires_grad for p in params)


def _make_inner_forward(module, original, compiled_globals):
    from torch.utils.checkpoint import checkpoint

    apply_mask = compiled_globals.get("apply_mask_to_padding_states")
    conv_fn = compiled_globals.get("causal_conv1d_fn")
    chunk_fn = compiled_globals.get("torch_chunk_gated_delta_rule")
    if apply_mask is None or conv_fn is None or chunk_fn is None:
        return None

    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        # Decode / cached generation keeps the stock implementation; only the
        # training (no cache) path is checkpointed here.
        if cache_params is not None or not torch.is_grad_enabled():
            return original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
        if _captured_params_need_grad(self):
            return original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)

        hidden = apply_mask(hidden_states, attention_mask) if apply_mask is not None else hidden_states
        batch_size, seq_len, _ = hidden.shape

        mixed_qkv = self.in_proj_qkv(hidden)
        recompute_z = _truthy_env("UNSLOTH_SM70_GDN_RECOMPUTE_Z")
        if recompute_z:
            # Pass the hidden states (already saved by the other projections) and
            # recompute the z projection inside the checkpoint on backward.  This
            # trades one z GEMM for not keeping the large z activation per layer.
            z = hidden
        else:
            z = self.in_proj_z(hidden)
            z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden)
        a = self.in_proj_a(hidden)

        conv_kwargs = dict(kwargs)
        chunk_kwargs = dict(kwargs)
        cu_seqlens = chunk_kwargs.pop("cu_seq_lens_q", None)

        def inner(mixed_qkv, z, b, a):
            mq = conv_fn(
                mixed_qkv.transpose(1, 2),
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                activation=self.activation,
                **conv_kwargs,
            )
            mq = mq.transpose(1, 2)
            query, key, value = torch.split(
                mq,
                [self.key_dim, self.key_dim, self.value_dim],
                dim=-1,
            )
            query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
            key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
            value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

            beta = b.sigmoid()
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
            if self.num_v_heads // self.num_k_heads > 1:
                query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
                key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

            core_attn_out, _ = chunk_fn(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
                **chunk_kwargs,
            )
            core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
            if recompute_z:
                z_ = self.in_proj_z(z).reshape(-1, self.head_v_dim)
            else:
                z_ = z.reshape(-1, self.head_v_dim)
            core_attn_out = self.norm(core_attn_out, z_)
            return core_attn_out.reshape(batch_size, seq_len, -1)

        skip_t = float(os.environ.get("UNSLOTH_SM70_GDN_INNER_CKPT_SKIP_T", "0") or 0)
        if skip_t > 0 and hidden.shape[1] <= skip_t:
            # Short batches have activation headroom; keep the full GDN core
            # activation graph instead of replaying conv/gates/scan/norm.
            out = inner(mixed_qkv, z, b, a)
        else:
            reentrant = _truthy_env("UNSLOTH_SM70_GDN_INNER_REENTRANT")
            out = checkpoint(
                inner,
                mixed_qkv,
                z,
                b,
                a,
                use_reentrant=reentrant,
                preserve_rng_state=False,
                determinism_check="none",
            )
        return self.out_proj(out)

    return forward


def patch_gdn_inner_checkpoint(model) -> int:
    """Install the inner-checkpoint training forward on GDN modules in *model*."""
    if not _truthy_env("UNSLOTH_SM70_GDN_INNER_CKPT"):
        return 0
    patched = 0
    limit = int(os.environ.get("UNSLOTH_SM70_GDN_INNER_CKPT_LAYERS", "0") or 0)
    for module in list(model.modules()):
        if limit > 0 and patched >= limit:
            break
        if not _is_qwen35_gdn(module):
            continue
        if getattr(module, "__sm70_inner_ckpt__", False):
            continue
        cls = type(module)
        compiled_module = sys.modules.get(cls.__module__)
        if compiled_module is None:
            continue
        new_forward = _make_inner_forward(module, module.forward, compiled_module.__dict__)
        if new_forward is None:
            continue
        original = module.forward
        module._sm70_original_forward = original
        module.forward = types.MethodType(new_forward, module)
        module.__sm70_inner_ckpt__ = True
        patched += 1
    return patched
