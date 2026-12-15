# V100 / RTX 3090 Unsloth LoRA SFT experiments

This directory contains the training, data-loading and SM70 kernel experiments
used for the V100 LoRA SFT speed study.  Core production changes are kept in the
Unsloth modules; these scripts make each experiment reproducible.

## Files

- `train_sft.py` — official Unsloth recipe (`FastLanguageModel` /
  `get_peft_model` / `trl.SFTTrainer` / `train_on_responses_only`) with
  machine-readable metrics (steady tokens/s, optimizer-step time, padding
  ratio, peak VRAM, loss, profiling hooks, forward/backward CUDA-event timing).
- `sm70_gdn.py` — experimental SM70 Gated DeltaNet backend.  It replaces the
  bundled FLA Triton kernels (Triton 3.6 lowers `tl.dot` to scalar FMA on
  sm_70, verified with generated PTX: 0 `mma.sync` on sm_70 vs 64 on sm_86)
  with a cuBLAS-HMMA PyTorch implementation.  Gates/decays and the UT
  triangular solve stay FP32.  It is opt-in via `--gdn-backend sm70_torch` and
  is only validated for the padded (non-packed) path; hybrid packing is left
  disabled.

## Reproduce (inside project container: scripts/docker_python.sh)

```bash
# V100 stock baseline (original config: mb1 x GA16, unsloth GC)
UNSLOTH_COMPILE_DISABLE=0 scripts/docker_python.sh "device=1" \
  unsloth/experiments/v100_sft/train_sft.py --model /models/Qwen3.5-0.8B \
  --task gsm8k --dtype fp16 --max-seq-len 512 --micro-batch 1 --grad-accum 16 \
  --max-optimizer-steps 5 --gradient-checkpointing unsloth --output-dir results/...

# V100 tuned stock (mb16, GC off, same effective batch 16)
 ... --micro-batch 16 --grad-accum 1 --gradient-checkpointing off

# V100 SM70 GDN + length-grouped sampling
UNSLOTH_DISABLE_VENDORED_FLA=1 UNSLOTH_COMPILE_DISABLE=1 \
scripts/docker_python.sh "device=1" unsloth/experiments/v100_sft/train_sft.py \
  --model /models/Qwen3.5-0.8B --task gsm8k --dtype fp16 --max-seq-len 512 \
  --micro-batch 16 --grad-accum 1 --gradient-checkpointing standard \
  --gdn-backend sm70_torch --sampling-strategy group_by_length \
  --max-optimizer-steps 10 --output-dir results/...
```

`--gdn-backend sm70_torch` currently requires `UNSLOTH_DISABLE_VENDORED_FLA=1`
(so Unsloth keeps the padded path and does not try to pass packed
`cu_seqlens` to the new kernel).  Hybrid packing is intentionally disabled in
these experiments and must not be enabled by faking kernel-hub attributes.

## Additional experiment switches

- `--sampling-strategy group_by_length` with a `length` column removes most
  padding on the padded path (measured padding ratio 1.85 -> 1.04).
- `--pad-to-multiple N` right-pads batches to N to make shapes repeatable.
- `--gc-every-n-layers N` uses transformers' official
  `gradient_checkpointing_kwargs={"every_n_layers": N}`; on V100 with the
  current GDN this OOMs for N=2 because saved activations are large.
- `--block-compile` is **experimental** (off by default).  It keeps the
  trainer's forced-fp32 numerical mode while enabling Unsloth's per-layer
  torch.compile region.  With fixed padding buckets and a warm
  `TORCHINDUCTOR_CACHE_DIR` it measured ~7.15k effective tokens/s at
  `--pad-to-multiple 128` (steady step ~0.75s); without stable shapes every
  new chunk count triggers 18-135s recompilation.  Do not enable it for
  one-off short runs or without a persistent compile cache.

See `reports/V100_100x_Experiments.md` for the measured A/B results and
`reports/EXPERIMENT_LOG.md` for failed attempts (flash_attn_v100, GC off,
baddbmm, fp16 block compile NaN, shape recompilation, etc.).
