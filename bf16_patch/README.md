# Standalone 16-bit Patch & Random-Unit Control (Qwen3.5-9B)

This folder provides a standalone script to apply the exact same 114 norm-preserving column rotations from Cuckoo v1 directly to the original 16-bit BF16 [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) checkpoint, independent of the 4-bit `.sph` format.

It also includes a matched `--random-control` mode for clean ablation studies.

## What Is Modified

- **Tensors touched:** `mlp.down_proj.weight` in layers `28, 29, 30, 31` (`28 + 21 + 26 + 39 = 114` columns total out of `12,288` per layer).
- **Norm invariant:** every rotated column preserves its exact Euclidean L2 norm in FP64 (`|kappa - 1| < 1e-9`, Frobenius drift `< 1e-6`).
- **Untouched guarantee:** layers `0..27`, `embed_tokens`, `lm_head`, and all attention, GatedDeltaNet, and norm weights stay 100% bit-identical to `Qwen/Qwen3.5-9B`.

## Files

- `apply_bf16_patch.py` - standalone patcher and matched random-unit control generator.
- `rotations_114.json` - the 114 `(layer, col, deg)` rotation entries.
- `rotation_axis.npy` - unit rotation axis vector (`float32`, shape `[4096]`, verified by SHA-256).

## Usage

### 1. Apply the 114-column Cuckoo v1 patch to 16-bit Qwen/Qwen3.5-9B

```bash
python3 bf16_patch/apply_bf16_patch.py \
  --target-hf /path/to/Qwen3.5-9B \
  --out-hf /path/to/Qwen3.5-9B-cuckoo-bf16
```

Untouched `.safetensors` shards are symlinked by default to save disk space (pass `--copy-untouched` to copy all shards instead). The output directory loads directly in `transformers`, `vLLM`, `MLX`, or `llama.cpp` converters.

### 2. Build a matched random-unit control

Applies the exact same per-layer column counts (`28, 21, 26, 39`), exact same signed angles, and the same rotation axis to 114 disjoint randomly sampled columns, and writes `random_control_seed<N>_manifest.json` into the output directory:

```bash
python3 bf16_patch/apply_bf16_patch.py \
  --target-hf /path/to/Qwen3.5-9B \
  --out-hf /path/to/Qwen3.5-9B-random114-seed42 \
  --random-control --seed 42
```

### 3. Dry-run verification (no disk writes)

```bash
python3 bf16_patch/apply_bf16_patch.py \
  --target-hf /path/to/Qwen3.5-9B \
  --dry-run
```
