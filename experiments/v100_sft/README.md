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
