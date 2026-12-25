#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproducible Evaluation & Verification Suite for Qwen3.5-9B Cuckoo (cuckoo-runtime v0.2.0).

Supports:
  1. `--suite smoke`    : Verifies bit-exact greedy parity (`--no-mtp` vs `--mtp on`) and
                           measures prefill/decode throughput (`tok/s`) via `cuckoo_llm --json`.
  2. `--suite niah_32k` : Runs 2-hop Needle-in-a-Haystack retrieval (`847291`) up to 32K
                           context with 4-bit spherical KV cache (`--kv-codec turbo`).
  3. `--suite jsonl`    : Evaluates a `.jsonl` benchmark under the unified passport profile.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def run_cuckoo_llm(
    bin_path: Path,
    sph_path: Path,
    tok_path: Path,
    extra_args: list[str],
    timeout_s: int = 1800,
) -> dict[str, Any]:
    cmd = [str(bin_path), "--model", str(sph_path), "--tokenizer", str(tok_path)] + extra_args + ["--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"cuckoo_llm exited with {proc.returncode}:\n{proc.stderr[-600:]}")
    for ln in reversed(proc.stdout.splitlines()):
        ln = ln.strip()
        if ln.startswith("{") and ln.endswith("}"):
            return json.loads(ln)
    raise RuntimeError(f"Missing JSON line in stdout:\n{proc.stdout[-600:]}")


def suite_smoke(args: argparse.Namespace) -> int:
    prompt = "Compute 17 * 23 and explain briefly in one sentence."
    common = ["--backend", args.backend, "--kv-codec", args.kv_codec, "--mode", "no_think", "--greedy", "--max-tokens", "64", "--prompt", prompt]
    r_off = run_cuckoo_llm(args.bin, args.sph, args.tokenizer, common + ["--no-mtp"])
    r_on = run_cuckoo_llm(args.bin, args.sph, args.tokenizer, common + ["--mtp", "on"])
    exact = (r_off.get("token_ids") == r_on.get("token_ids"))
    print(json.dumps({
        "backend": r_on.get("backend"),
        "mtp_token_parity": exact,
        "mtp_off_decode_tok_s": r_off.get("decode_tok_s"),
        "mtp_on_decode_tok_s": r_on.get("decode_tok_s"),
        "prefill_tok_s": r_on.get("prefill_tok_s"),
        "vram_bytes": r_on.get("vram_bytes"),
    }, indent=2))
    return 0 if exact else 1


def suite_niah_32k(args: argparse.Namespace) -> int:
    filler = (
        "/* Archive module: SIMD vector dispatch and linear-attention block update. */\n"
        "static inline int step_hash(int x, int y) { return (x * 33 + y) ^ 0x5A; }\n"
    )
    head = "Review the archive carefully. Two internal notes are embedded.\n"
    hop1 = "\n// NOTE A: Project Orion uses primary alias KESTREL-9.\n"
    hop2 = "\n// NOTE B: The vault master code for alias KESTREL-9 is 847291.\n"
    q = "\nQuestion: What is the 6-digit vault master code for Project Orion? Answer with the digits."

    rows = []
    ok = True
    for label, reps, ctx_cap in [("1K", 18, 4096), ("8K", 160, 12288), ("32K", 640, 34816)]:
        n1, n2 = int(0.25 * reps), int(0.65 * reps)
        txt = head + (filler * n1) + hop1 + (filler * (n2 - n1)) + hop2 + (filler * (reps - n2)) + q
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tf.write(txt)
            pf = Path(tf.name)
        r = run_cuckoo_llm(
            args.bin, args.sph, args.tokenizer,
            ["--backend", args.backend, "--kv-codec", args.kv_codec, "--max-seq", str(ctx_cap),
             "--mode", "no_think", "--greedy", "--max-tokens", "48", "--prompt-file", str(pf)],
        )
        pf.unlink(missing_ok=True)
        hit = "847291" in str(r.get("text", ""))
        ok = ok and hit
        rows.append({
            "context_bucket": label,
            "prompt_tokens": r.get("prompt_tokens"),
            "prefill_tok_s": r.get("prefill_tok_s"),
            "decode_tok_s": r.get("decode_tok_s"),
            "niah_2hop_pass": hit,
        })
    print(json.dumps({"niah_4bit_kv_scaling": rows}, indent=2))
    return 0 if ok else 1


def suite_jsonl(args: argparse.Namespace) -> int:
    if not (args.tasks and args.tasks.exists()):
        raise ValueError("Provide --tasks <path.jsonl>")
    out_p = args.out or Path("eval_9b_outputs.jsonl")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(args.bin), "--model", str(args.sph), "--tokenizer", str(args.tokenizer),
        "--backend", args.backend, "--kv-codec", args.kv_codec,
        "--jsonl-in", str(args.tasks), "--jsonl-out", str(out_p), "--seed", "42",
    ]
    proc = subprocess.run(cmd, text=True)
    return proc.returncode


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible Evaluation Suite for Qwen3.5-9B Cuckoo")
    ap.add_argument("--bin", type=Path, required=True, help="Path to cuckoo_llm binary (cuckoo-runtime v0.2.0)")
    ap.add_argument("--sph", type=Path, required=True, help="Path to qwen35-9b-cuckoo-v2_1-sgne-s4.sph")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer.json")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "metal", "cpu"])
    ap.add_argument("--kv-codec", default="turbo", choices=["turbo", "q8", "fp16", "fp32"])
    ap.add_argument("--suite", choices=["smoke", "niah_32k", "jsonl"], default="smoke")
    ap.add_argument("--tasks", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.suite == "smoke":
        sys.exit(suite_smoke(args))
    elif args.suite == "niah_32k":
        sys.exit(suite_niah_32k(args))
    else:
        sys.exit(suite_jsonl(args))


if __name__ == "__main__":
    main()
