# Cuckoo v1 (Qwen/Qwen3.5-9B · Release v1.1.0)

[![Release v1.1.0](https://img.shields.io/badge/Release-v1.1.0-2ea44f?logo=github)](https://github.com/Nondual-Observer/cuckoo-v1/releases/tag/v1.1.0) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nondual-Observer/cuckoo-v1/blob/main/notebooks/Cuckoo_v1_Colab_T4.ipynb) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) [![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24706353.svg)](https://doi.org/10.5281/zenodo.24706353) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Russian README](README_RU.md)** · **[Paper 1 (EN)](article/ARTICLE_EN.md)** · **[Paper 1 (RU)](article/ARTICLE_RU.md)** · **[Colab T4 Demo & Verify](notebooks/Cuckoo_v1_Colab_T4.ipynb)** · **[Container Spec](docs/SPH_V3_READER_SPEC.md)** · **[Datasets & Licenses](DATASETS_AND_LICENSES.md)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Base model:** [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0)  
> **Paper 1 DOI (Zenodo):** [10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353) (v1.0: [10.5281/zenodo.24706354](https://doi.org/10.5281/zenodo.24706354))  
> **Weights:** [Hugging Face](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) · **Theory (DOT):** [Hexagon Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) ([PDF](https://hexagonmath.org/pdf/2612.00140v1)) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) ([PDF](https://hexagonmath.org/pdf/2612.00141v1)) · [DOTheory](https://github.com/Nondual-Observer/DOTheory) ([DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
> **Prior releases:** SGNE-CC v1 + v2 ([Hexagon: 2611.00955v1](https://hexagonmath.org/abs/2611.00955v1) · [v1 DOI: 10.5281/zenodo.24235218](https://doi.org/10.5281/zenodo.24235218) · [v2 DOI: 10.5281/zenodo.24398165](https://doi.org/10.5281/zenodo.24398165))

Standard 4-bit compression breaks reasoning closure in models like Qwen3.5-9B: rounding noise triggers long self-checking loops, while the 16-bit original forces users to switch between two incompatible penalty profiles for code and math. Cuckoo v1 compresses Qwen3.5-9B (8.95B parameters, 262K context) to 4.45 GB (27% of 16-bit) without calibration data and repairs closure inside the weights via 114 exact norm-preserving rotations in the top four layers (28 to 31), leaving layers 0 to 27 untouched. Single-stream decode on Apple M1 Max reaches 41 tok/s plain and 61 tok/s with the optional 123 MB MTP accelerator (3.8x over 16-bit; up to 570 tok/s at batch 6) under one shared profile (temperature 0.6, presence penalty 0.75) across code, math, science, instructions, and 260K context.

Full methodology, charts, loop analysis, and limitations are in **[Paper 1](article/ARTICLE_EN.md)**.

> **What's New in v1.1.0 (2026-12-11):**
> - **Weights (`v1`, Dec 5) unchanged:** both `.sph` weight files (`4.45 GB` + `123 MB` MTP, SHA-256 `52d1e159...`) remain bit-exact - existing users **do NOT need to re-download weights**.
> - **Engine update (`git pull`):** added `engine/cuda_v2/` (`<= 5.0 GB` VRAM up to `64K` via 4-bit Spherical TieredKV + Triton W4A16), `QUAD_SWZ8` Apple Metal kernels + `61 tok/s` GPU MTP, and OpenAI `tools`, SSE, and `response_format` (`json_object` / `json_schema`).
> - **Expanded benchmarks:** full unified `32K` ceiling across 530 tasks (`89.4%`), full 100-doc `LongBench v2` (`65.0%`), and native `80K` `AIME 2026` (`86.7%` vs. `70.0%` standard 4-bit).

![Cuckoo v1 Model Specifications (EN)](cards/card_cuckoo_v1_01_specs_3way_en.png)

## Benchmark Summary

All baselines run in the official Qwen3.5-9B profiles (zero presence penalty for code; strong presence penalty 1.5 for math, science, and instructions) with external tools disabled. Cuckoo v1 uses one fixed profile everywhere. Exact unrounded metrics are stored in [METRICS_CERTIFICATE.json](verification/METRICS_CERTIFICATE.json).

### Accuracy

| Benchmark | 16-bit (17 GB) | 4-bit | **Cuckoo v1 (4.45 GB)** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code (48 tasks, 8K) | 77% | 60% | **79%** |
| GSM8K-200 (32K) | 92.5% | **97.0%** | **97.0%** |
| ARC-Challenge-200 (32K) | **98.0%** | 96.5% | 96.5% |
| AIME 2026 (30 tasks, 32K) | 66.0% | 63.3% | **66.7%** |
| AllenAI IFBench (100 paired, 32K) | 64.0% | 65.0% | **67.0%** |
| All 32K combined (530 tasks) | 87.7% | 88.9% | **89.4%** |
| AIME 2026 (30 tasks, 80K) | **88.3%** | 70.0% | 86.7% |

On the full 300-prompt AllenAI IFBench set, Cuckoo v1 reaches 63% strict and 65% loose (vs. 65% on the official 16-bit card). On complete LongBench v2 (100 real documents, 24K to 194K, 32K cap), Cuckoo v1 achieves **65.0% (65/100)** (vs. 55% on the official 16-bit card) with 3.0% cutoffs (1% loop, 2% cap limit).

### Cutoffs (3-Way Breakdown)

Unclosed `<think>` traces are scored strictly as 0 (only final stated answers after `</think>` receive credit). Every cutoff is split into three mutually exclusive types: **Healthy cut** (productive reasoning hitting the cap), **Stall · no answer** (loop or breakdown before finding an answer), and **Stall · has answer** (the correct answer or passing code already appears inside `<think>`, but the model fails to close `</think>`). Format below: `Total (Healthy / Stall no ans / Stall has ans)`.

| Benchmark | 16-bit | 4-bit | **Cuckoo v1** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code (8K) | 6.3% (0% / 2.1% / 4.2%) | 29% (12.5% / 6.2% / 10.4%) | **0% (0% / 0% / 0%)** |
| GSM8K-200 (32K) | 1.0% (0.5% / 0% / 0.5%) | **0% (0% / 0% / 0%)** | **0% (0% / 0% / 0%)** |
| ARC-Challenge-200 (32K) | **0% (0% / 0% / 0%)** | 0.5% (0.5% / 0% / 0%) | **0% (0% / 0% / 0%)** |
| AIME 2026 (32K) | 32.9% (31.9% / 0% / 1.0%) | 36.7% (30.0% / 6.7% / 0%) | **33.3% (30.0% / 0% / 3.3%)** |
| AllenAI IFBench (100 paired, 32K) | 15.0% (5.0% / 10.0% / 0%) | 22.0% (2.0% / 20.0% / 0%) | **12.0% (1.0% / 11.0% / 0%)** |
| All 32K combined (530 tasks) | 5.1% (2.9% / 1.9% / 0.2%) | 6.4% (2.3% / 4.2% / 0%) | **4.2% (1.9% / 2.1% / 0.2%)** |
| AIME 2026 (30 tasks, 80K) | **3.5% (3.5% / 0% / 0%)** | 16.7% (3.3% / 10.0% / 3.3%) | 6.7% (0% / 6.7% / 0%) |

### Mean Completed Answer Length (Tokens)

Clean average token length across finished responses only (excluding unfinished cutoff traces; overall means including cutoffs remain in [METRICS_CERTIFICATE.json](verification/METRICS_CERTIFICATE.json)):

| Benchmark | 16-bit | 4-bit | **Cuckoo v1** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code (8K) | 1.1k | 2.5k | **0.7k** |
| GSM8K-200 (32K) | 3.1k | 3.6k | **2.2k** |
| ARC-Challenge-200 (32K) | 1.3k | 2.0k | **0.9k** |
| AIME 2026 (32K) | 22k | 23k | **22k** |
| AllenAI IFBench (100 paired, 32K) | 7.1k | 7.0k | **5.4k** |
| AIME 2026 (30 tasks, 80K) | 29.7k | 29.4k | **27.8k** |

- **Official 80K olympiad headroom (AIME 2026):** lifting the generation ceiling from 32K to Qwen3.5-9B's native 80K olympiad cap eliminates healthy cap cutoffs (`0%`) and raises Cuckoo v1 to **86.7% (26/30)**, **+16.7 pp** above standard 4-bit (70.0%, 21/30) and close to 16-bit (88.3% across 480 rollouts) with 6.7% total cutoffs vs. 16.7% in 4-bit.

- **Long context and KV-cache up to 260K:** all 6 retrieval and arithmetic checks at 32K, 131K, and 260K pass on a single 16 GB NVIDIA Tesla T4. Uncompressed FP16 KV-cache occupies 1 GB at 32K, 4 GB at 131K, and 8 GB at 260K (plus a fixed 50 MB recurrent state), keeping total peak VRAM at 13 GB (vs. ~25 GB RAM in 16-bit). On full LongBench v2 (100 real documents, 24K to 194K input tokens), Cuckoo v1 finishes all 100 tasks at **65.0% accuracy** with 3.0% cutoffs (1 loop, 2 healthy cap limits) and 4.3k average completed output tokens.
- **Benchmark charts:** [Code 8K](cards/card_cuckoo_v1_b01_code48_8k_en.png) · [GSM8K 32K](cards/card_cuckoo_v1_b01_gsm8k200_32k_en.png) · [ARC 32K](cards/card_cuckoo_v1_b02_arc200_32k_en.png) · [AIME 2026 32K](cards/card_cuckoo_v1_b03_aime2026_32k_en.png) · [IFBench 32K](cards/card_cuckoo_v1_b04_ifbench_32k_en.png) · [AIME 2026 80K](cards/card_cuckoo_v1_b05_aime2026_80k_en.png)

## Weight Files

| File | Role | Exact Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph` | Main 4-bit weights | 4.45 GB (4,782,276,416 B) | `52d1e1597599012f7d651bb82e49bd09baa6224faaf70f850a564725da4eefba` |
| `Qwen35_9B_v31_MTP_S63_FP16.sph` | Optional MTP accelerator (1.49x, 91.5% accept) | 123 MB (129,324,416 B) | `3c60a7961eb134feee1cb7b7d46a1f5c2053653135ca3be1c2ca25916a6d6994` |

## Quickstart

```bash
# 1. Verify repository integrity (SHA-256 checksums, traces, links, Python syntax)
python3 verification/verify_repo_integrity.py

# 2. Run container self-test and inspect downloaded weights
python3 engine/sph3_codec_runtime.py --self-test
python3 engine/sph3_codec_runtime.py --inspect /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph

# 3. Generate text (unified mode: temperature 0.6, presence penalty 0.75)
python3 engine/cuckoo_engine.py \
  --sph /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \
  --tokenizer /path/to/tokenizer.json \
  --temp 0.6 --presence-penalty 0.75 --top-p 0.95 --top-k 20 --max-tokens 8192 \
  --prompt "Write a lock-free ring buffer in C++17 and explain memory ordering."

# 4. Optional: Apple Silicon with the 123 MB MTP accelerator (61 tok/s on M1 Max)
python3 engine/cuckoo_mtp_speculative.py \
  --sph /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \
  --mtp-sph /path/to/Qwen35_9B_v31_MTP_S63_FP16.sph \
  --tokenizer /path/to/tokenizer.json \
  --prompt "Prove that there are infinitely many prime numbers."

# 5. Local OpenAI-compatible API server (Bionic, Open WebUI, Continue, LM Studio clients)
#    Includes `--low-vram-6gb` mode (4-bit Spherical TieredKV + fused Triton W4A16 + optional MTP)
python3 engine/cuckoo_server.py \
  --sph /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \
  --mtp-sph /path/to/Qwen35_9B_v31_MTP_S63_FP16.sph \
  --tokenizer /path/to/tokenizer.json \
  --low-vram-6gb --max-context 32768 --port 8000
```

### 6 GB / 8 GB VRAM GPUs & Agent Frameworks (Bionic / OpenAI API)

The `engine/cuda_v2/` runtime runs the exact same existing Hugging Face `.sph` weights (no repackaging) under a strict `<= 5.0 GiB` VRAM ceiling via 4-bit Spherical TieredKV (`k4v4_s63`), CPU-resident embeddings, segmented `chunk=256` prefill, fused Triton W4A16 Tensor-Core kernels (`SM >= 80`), and optional 123 MB MTP speculative decoding. All numbers below were hardware-verified on `NVIDIA L4 (sm_89)` with `torch.cuda.set_per_process_memory_fraction` capped to `5.00 GiB` ([certificate](specs/BENCH_CUDA_V2_6GB_VRAM_L4.json)):

| Profile (`--low-vram-6gb`, `k4v4_s63`) | `lm_head` | Prompt / Context | Peak VRAM (`alloc / reserved`) | L4 Decode (`tok/s`) | Needle / Closure |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4K` plain (no MTP) | GPU | `37 / 4K` | `4.11 / 4.22 GiB` | `18.3 tok/s` | `</think>` closed |
| `4K` + MTP (`K=1`, 88.9% accept) | GPU | `37 / 4K` | `4.23 / 4.34 GiB` | **`30.8 tok/s`** | `</think>` closed |
| `32K` + MTP (`K=1`, 83.4% accept) | GPU | `26,929 / 32K` | **`4.71 / 4.80 GiB`** | **`25.6 tok/s`** | **PASS** (`32K` needle) |
| `4K` + MTP (`K=3`, ultra-safe WDDM) | pinned CPU | `37 / 4K` | **`3.76 / 3.80 GiB`** | `19.4 tok/s` | `</think>` closed |
| `64K` + MTP (`K=1`, 85.7% accept) | pinned CPU | `57,978 / 64K` | **`4.52 / 4.64 GiB`** | `14.2 tok/s` | **PASS** (`64K` needle) |

- **Connecting Bionic, Open WebUI, Continue, or any OpenAI SDK client:** point the client to Base URL `http://127.0.0.1:8000/v1`, model `cuckoo-v1`, API key `local` (any non-empty string). Both `/v1/models` and `/v1/chat/completions` (`stream=false` and live token-by-token SSE `stream=true` with `reasoning_content` separation, `stream_options.include_usage`, and full OpenAI `tools` / `tool_calls` / `tool_choice` using the official Qwen3.5 XML template with JSON Schema argument typing) are verified.
- **Linux / WSL2 vs. native Windows:** Triton fused kernels (`04b/04c/04d/04e`) run natively on Linux and **Windows WSL2 (Ubuntu)**. On native Windows without Triton, `cuckoo_server.py` automatically prints a startup tip and runs safely in PyTorch fallback mode (`--lm-head-cpu auto` moves `lm_head` to pinned CPU RAM to leave headroom for Windows WDDM). For best speed on 6 GB Windows GPUs (e.g. RTX 3050 6 GB Low Profile), run inside WSL2 with Triton (`--draft-steps 1` with GPU `lm_head`, or `--lm-head-cpu on --draft-steps 3` for ultra-low `3.8-4.6 GiB` VRAM).

## Repository Contents

- **article/**: Paper 1 ([English](article/ARTICLE_EN.md) and [Russian](article/ARTICLE_RU.md)) with charts, audit details, and limitations. Papers 2 and 3 (quantization math and weight-space analysis) will be published separately.
- **cards/**: 14 benchmark and specification charts (EN and RU).
- **docs/**: binary file reader specification ([SPH_V3_READER_SPEC.md](docs/SPH_V3_READER_SPEC.md)).
- **engine/**: standalone runtime for Apple Metal (`cuckoo_engine.py`, `cuckoo_mtp_speculative.py`), low-VRAM 6 GB+ NVIDIA CUDA/Triton runtime with 4-bit Spherical TieredKV (`engine/cuda_v2/`), and local OpenAI/Ollama-compatible live SSE API server (`cuckoo_server.py`).
- **notebooks/**: one-click Google Colab T4 interactive demo and verification notebook ([Cuckoo_v1_Colab_T4.ipynb](notebooks/Cuckoo_v1_Colab_T4.ipynb)).
- **datasets/**: benchmark prompts and licenses ([DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md)).
- **traces/**: complete raw JSONL outputs for Cuckoo v1 and local baselines.
- **specs/**: Apple M1 Max decode speed/MTP logs and hardware-capped `5.0 GiB` NVIDIA L4 verification certificate ([BENCH_CUDA_V2_6GB_VRAM_L4.json](specs/BENCH_CUDA_V2_6GB_VRAM_L4.json)).
- **verification/**: SHA-256 manifest, metrics certificate, and offline verifier.

## Supporting the Research

This is an independent open research project. Support goes toward compute and ongoing work on language model analysis, spherical quantization, localized weight editing, and open long-context evaluation.

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License & Patent Notice

Released under the **Cuckoo Non-Commercial Research License v1.0** ([`LICENSE`](LICENSE)) for non-commercial research, academic, and personal evaluation only. **No patent license is granted for commercial use.** Upstream base model `Qwen/Qwen3.5-9B` (Copyright Alibaba Cloud) is attributed under Apache-2.0 Section 4.
