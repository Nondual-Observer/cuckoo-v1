#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
apply_bf16_patch.py
Standalone open-verification patcher for the original 16-bit BF16 Qwen/Qwen3.5-9B.

Applies exact norm-preserving great-circle column rotations (||w_new||_2 == ||w||_2,
zero Frobenius norm drift) to 114 selected columns in SwiGLU down_proj across layers
L28..L31. Layers L00..L27, embed_tokens, lm_head, and all attention / GDN / norm
weights remain 100% bit-identical to the original Hugging Face checkpoint.

Includes a matched --random-control mode that applies the exact same per-layer counts,
signed rotation angles, and rotation axis to 114 disjoint randomly sampled columns.

Usage:
  # 1. Apply the 114-column Cuckoo v1 behavioral patch to 16-bit Qwen/Qwen3.5-9B:
  python3 apply_bf16_patch.py \
      --target-hf /path/to/Qwen3.5-9B \
      --out-hf /path/to/Qwen3.5-9B-cuckoo-bf16

  # 2. Build a matched random-unit control (same layers and angles on 114 random columns):
  python3 apply_bf16_patch.py \
      --target-hf /path/to/Qwen3.5-9B \
      --out-hf /path/to/Qwen3.5-9B-random114-seed42 \
      --random-control --seed 42

  # 3. Verify geometry and shard mapping without writing output files:
  python3 apply_bf16_patch.py \
      --target-hf /path/to/Qwen3.5-9B \
      --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

D_MODEL = 4096
DEFAULT_RECIPE = Path(__file__).resolve().parent / "rotations_114.json"


def load_recipe(recipe_path: Path) -> tuple[dict[str, Any], np.ndarray, list[dict[str, Any]]]:
    raw = json.loads(recipe_path.read_text(encoding="utf-8"))
    cols_raw = raw.get("columns")
    if not isinstance(cols_raw, list) or not cols_raw:
        raise ValueError(f"Missing or empty 'columns' list in {recipe_path}")

    ax_file = Path(raw["axis_file"])
    if not ax_file.is_absolute():
        ax_file = recipe_path.parent / ax_file
    ax_bytes = ax_file.read_bytes()
    ax_sha = hashlib.sha256(ax_bytes).hexdigest()
    expected_sha = str(raw.get("axis_sha256", ""))
    if expected_sha and not ax_sha.startswith(expected_sha):
        raise ValueError(f"Axis SHA-256 mismatch: got {ax_sha}, expected prefix {expected_sha}")

    u = np.load(str(ax_file)).astype(np.float64).reshape(D_MODEL)
    u = u / (float(np.linalg.norm(u)) + 1e-12)

    units: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for item in cols_raw:
        layer = int(item["layer"])
        col = int(item["col"])
        deg = float(item["deg"])
        if (layer, col) in seen:
            raise ValueError(f"Duplicate entry for (layer={layer}, col={col})")
        if abs(deg) > 20.0:
            raise ValueError(f"Rotation exceeds 20 deg at L{layer}:{col} ({deg})")
        seen.add((layer, col))
        units.append({"layer": layer, "col": col, "deg": deg, "rad": math.radians(deg)})
    return raw, u, units


def build_random_control_units(
    target_units: list[dict[str, Any]],
    n_cols: int,
    seed: int,
) -> list[dict[str, Any]]:
    """
    Replace target column indices with disjoint randomly sampled column indices
    in each layer while preserving the exact per-layer counts and signed angles.
    """
    rng = np.random.default_rng(seed)
    by_layer: dict[int, list[dict[str, Any]]] = {}
    for u in target_units:
        by_layer.setdefault(u["layer"], []).append(u)

    rand_units: list[dict[str, Any]] = []
    for layer in sorted(by_layer):
        layer_items = by_layer[layer]
        excluded = {u["col"] for u in layer_items}
        pool = np.array([c for c in range(n_cols) if c not in excluded], dtype=np.int64)
        if len(pool) < len(layer_items):
            raise ValueError(f"Not enough columns in layer {layer} for disjoint random control")
        chosen = rng.choice(pool, size=len(layer_items), replace=False)
        for u, rcol in zip(layer_items, chosen):
            rand_units.append({
                "layer": layer,
                "col": int(rcol),
                "deg": u["deg"],
                "rad": u["rad"],
            })
    return rand_units


def geodesic_rotate_f64(w: np.ndarray, u_axis: np.ndarray, rad: float) -> tuple[np.ndarray, float]:
    """Exact great-circle rotation on S^(d-1) in FP64 preserving Euclidean norm."""
    wf = w.astype(np.float64)
    n0 = float(np.linalg.norm(wf))
    if n0 < 1e-12 or abs(rad) < 1e-12:
        return w.astype(np.float32), 1.0
    w_hat = wf / n0
    d_perp = u_axis - float(np.dot(w_hat, u_axis)) * w_hat
    dn = float(np.linalg.norm(d_perp))
    if dn < 1e-12:
        return w.astype(np.float32), 1.0
    d_perp /= dn
    w_new = n0 * (math.cos(rad) * w_hat + math.sin(rad) * d_perp)
    kappa = float(np.linalg.norm(w_new) / n0)
    if abs(kappa - 1.0) > 1e-9:
        raise RuntimeError(f"Norm invariant violated: kappa={kappa:.12f}")
    return w_new.astype(np.float32), kappa


def patch_hf_bf16(
    target_hf: Path,
    out_hf: Path | None,
    recipe_path: Path,
    random_control: bool = False,
    seed: int = 42,
    copy_untouched: bool = False,
    dry_run: bool = False,
) -> None:
    t0 = time.perf_counter()
    raw, u_axis, target_units = load_recipe(recipe_path)

    idx_path = target_hf / "model.safetensors.index.json"
    if not idx_path.exists():
        raise FileNotFoundError(f"Expected sharded Hugging Face checkpoint with {idx_path.name} in {target_hf}")
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    pfx = (
        "model.language_model.layers"
        if any(k.startswith("model.language_model.layers.") for k in wmap)
        else "model.layers"
    )

    first_key = f"{pfx}.{target_units[0]['layer']}.mlp.down_proj.weight"
    with safe_open(str(target_hf / wmap[first_key]), framework="pt", device="cpu") as f0:
        d_model, n_cols = f0.get_slice(first_key).get_shape()
    if d_model != D_MODEL:
        raise ValueError(f"Unexpected hidden dim {d_model} in {first_key} (expected {D_MODEL})")

    if random_control:
        units = build_random_control_units(target_units, n_cols=n_cols, seed=seed)
        mode_tag = f"random_control(seed={seed})"
    else:
        units = target_units
        mode_tag = "cuckoo_v1_114"

    by_shard: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for u in units:
        tk = f"{pfx}.{u['layer']}.mlp.down_proj.weight"
        sh = wmap[tk]
        by_shard.setdefault(sh, {}).setdefault(tk, []).append(u)

    if not dry_run:
        if out_hf is None:
            raise ValueError("--out-hf is required unless --dry-run is set")
        out_hf.mkdir(parents=True, exist_ok=True)
        for p in target_hf.iterdir():
            dst = out_hf / p.name
            if p.name in by_shard:
                continue
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if p.suffix == ".safetensors" and not copy_untouched:
                dst.symlink_to(p.resolve())
            elif p.is_file():
                shutil.copy2(p, dst)

    max_kappa_err = 0.0
    max_frob_rel = 0.0
    for sh_name, k_map in sorted(by_shard.items()):
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(target_hf / sh_name), framework="pt", device="cpu") as f:
            keys_to_load = list(k_map.keys()) if dry_run else list(f.keys())
            for tk in keys_to_load:
                tensors[tk] = f.get_tensor(tk)

        for tk, lu in sorted(k_map.items()):
            orig_dt = tensors[tk].dtype
            w = tensors[tk].float().numpy()
            if w.shape != (D_MODEL, n_cols):
                raise ValueError(f"Unexpected shape {w.shape} for {tk}")
            fn0 = float(np.linalg.norm(w))
            for u in lu:
                w[:, u["col"]], kap = geodesic_rotate_f64(w[:, u["col"]], u_axis, u["rad"])
                max_kappa_err = max(max_kappa_err, abs(kap - 1.0))
            fn1 = float(np.linalg.norm(w))
            frob_rel = abs(fn1 - fn0) / (fn0 + 1e-12)
            max_frob_rel = max(max_frob_rel, frob_rel)
            if frob_rel > 1e-6:
                raise RuntimeError(f"Frobenius norm drift in {tk}: {frob_rel:.3e}")
            tensors[tk] = torch.from_numpy(w).to(orig_dt)

        if not dry_run and out_hf is not None:
            save_file(tensors, str(out_hf / sh_name))
        tag = "DRY-RUN VERIFIED" if dry_run else "SHARD PATCHED"
        print(
            f"  [{tag}] {sh_name} | cols={sum(len(v) for v in k_map.values())} | "
            f"max|kappa-1|={max_kappa_err:.2e} | max_dFrob={max_frob_rel:.2e}",
            flush=True,
        )

    if not dry_run and out_hf is not None and random_control:
        manifest = {
            "mode": "random_control",
            "seed": seed,
            "target_model": raw.get("target_model", "Qwen/Qwen3.5-9B"),
            "num_columns": len(units),
            "disjoint_from_cuckoo_114": True,
            "columns": [{"layer": u["layer"], "col": u["col"], "deg": u["deg"]} for u in units],
        }
        (out_hf / f"random_control_seed{seed}_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    print(
        f"[DONE] mode={mode_tag} | units={len(units)} | layers={sorted({u['layer'] for u in units})} | "
        f"max|kappa-1|={max_kappa_err:.2e} | max_dFrob={max_frob_rel:.2e} | "
        f"elapsed={time.perf_counter() - t0:.2f}s"
        + ("" if dry_run else f" | out={out_hf}"),
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Apply the 114-column norm-preserving rotations (or a matched random-unit control) to 16-bit Qwen/Qwen3.5-9B."
    )
    ap.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE, help="Path to rotations_114.json")
    ap.add_argument("--target-hf", type=Path, required=True, help="Path to original 16-bit Qwen/Qwen3.5-9B directory")
    ap.add_argument("--out-hf", type=Path, default=None, help="Output directory for patched 16-bit checkpoint")
    ap.add_argument(
        "--random-control",
        action="store_true",
        help="Rotate 114 disjoint random columns in the same layers with the exact same signed angles",
    )
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for --random-control (default: 42)")
    ap.add_argument(
        "--copy-untouched",
        action="store_true",
        help="Copy untouched safetensors shards instead of symlinking them",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all checks and FP64 rotations in memory without writing output files",
    )
    args = ap.parse_args()
    patch_hf_bf16(
        target_hf=args.target_hf,
        out_hf=args.out_hf,
        recipe_path=args.recipe,
        random_control=args.random_control,
        seed=args.seed,
        copy_untouched=args.copy_untouched,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
