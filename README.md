# Cuckoo v1 (Qwen/Qwen3.5-9B · Wave 1 Unified Runtime & Archived v1.0)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nondual-Observer/cuckoo-v1/blob/main/notebooks/Cuckoo_v1_Colab_T4.ipynb) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) [![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24706353.svg)](https://doi.org/10.5281/zenodo.24706353) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Russian README](README_RU.md)** · **[Paper 1 (EN)](article/ARTICLE_EN.md)** · **[Paper 1 (RU)](article/ARTICLE_RU.md)** · **[Colab T4 Demo & Verify](notebooks/Cuckoo_v1_Colab_T4.ipynb)** · **[Container Spec](docs/SPH_V3_READER_SPEC.md)** · **[Datasets & Licenses](DATASETS_AND_LICENSES.md)** · **[Cuckoo Collection](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Base model:** [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0)  
> **Paper 1 DOI (Zenodo):** [10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353) (v1.0: [10.5281/zenodo.24706354](https://doi.org/10.5281/zenodo.24706354))  
> **Weights:** [Hugging Face](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) · **Theory (DOT):** [Hexagon Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOTheory](https://github.com/Nondual-Observer/DOTheory) ([DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
> **Prior releases:** SGNE-CC v1 + v2 ([Hexagon: 2611.00955v1](https://hexagonmath.org/2611.00955v1) · [v1 DOI: 10.5281/zenodo.24235218](https://doi.org/10.5281/zenodo.24235218) · [v2 DOI: 10.5281/zenodo.24398165](https://doi.org/10.5281/zenodo.24398165))  
> **Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397.

Standard 4-bit compression breaks reasoning closure in models like Qwen3.5-9B: rounding noise triggers long self-checking loops, while the 16-bit original forces users to switch between two incompatible penalty profiles for code and math. Cuckoo v1 compresses Qwen3.5-9B (8.95B parameters, 262K context) to 4.45 GB (27% of 16-bit) without calibration data and repairs closure inside the weights via 114 exact norm-preserving rotations in the top four layers (28 – 31), leaving layers 0 – 27 untouched. Single-stream decode on Apple M1 Max reaches 41 tok/s plain and 61 tok/s with the optional 123 MB MTP accelerator (3.8x over 16-bit; up to 570 tok/s at batch 6) under one shared profile (temperature 0.6, presence penalty 0.75) across code, math, science, instructions, and 260K context.

Full methodology, charts, loop analysis, and limitations are in **[Paper 1](article/ARTICLE_EN.md)**.

> **Wave 1 Unified Release (2026-12-21):**
> - **New unified single-file container (`qwen35-9b-cuckoo-v4-sgne-s4.sph`, 6.97 GB):** packs all 442 tensors into one `SPH4F64` v4 file with an embedded 15-tensor MTP module, an embedded execution passport with unbounded penalty window, Pure-BF16 Stage-3D and QK-CS precision guards, and 98.35% Top-1 agreement with BF16.
> - **Prebuilt Variant B Binary SDK (`cuckoo_llm` + `libsph_shared` + `include/sph/*.h` + `python/cuckoo_engine.py`):** native zero-unpack runtimes for macOS Apple Silicon (Metal and NEON), Linux x86_64 CUDA, and Linux x86_64 pure CPU, backed by frozen C11 ABI headers and a zero-dependency Python ctypes wrapper.
> - **Archived v1.0 weights preserved on Hugging Face:** both original 4.45 GB + 123 MB `.sph` files remain bit-exact on Hugging Face for full reproducibility of Paper 1 (Zenodo DOI 10.5281/zenodo.24706353).

![Cuckoo v1 Model Specifications (EN)](cards/card_cuckoo_v1_01_specs_3way_en.png)

## Benchmark Summary

All baselines run in the official Qwen3.5-9B profiles (zero presence penalty for code; strong presence penalty 1.5 for math, science, and instructions) with external tools disabled. Cuckoo v1 uses one fixed profile everywhere. Exact unrounded Paper 1 metrics are stored in [self_reported_metrics.json](benchmarks/self_reported_metrics.json).

### Accuracy

| Benchmark | 16-bit (17 GB) | 4-bit | **Cuckoo v1 (4.45 GB)** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code, 8K | 77% | 60% | **79%** |
| GSM8K-200, 32K | 92.5% | **97.0%** | **97.0%** |
| ARC-Challenge-200, 32K | **98.0%** | 96.5% | 96.5% |
| AIME 2026, 32K | 66.0% | 63.3% | **66.7%** |
| AllenAI IFBench, 32K | 64.0% | 65.0% | **67.0%** |
| All 32K combined | 87.7% | 88.9% | **89.4%** |
| AIME 2026, 80K | **88.3%** | 70.0% | 86.7% |

*Sample counts: MultiPL-E Code 48 tasks at 8K ceiling; GSM8K-200 200 tasks, ARC-Challenge-200 200 tasks, AIME 2026 30 tasks, AllenAI IFBench 100 paired prompts (530 combined at 32K ceiling); AIME 2026 30 tasks at 80K ceiling (16-bit reference over 480 rollouts).*

On the full 300-prompt AllenAI IFBench set, Cuckoo v1 reaches 63% strict and 65% loose (vs. 65% on the official 16-bit card). On complete LongBench v2 (100 real documents spanning 24K to 194K tokens at a 32K cap), Cuckoo v1 achieves **65.0% (65/100)** (vs. 55% on the official 16-bit card) with 3.0% cutoffs (1% loop, 2% cap limit).

### Cutoffs (3-Way Breakdown)

Unclosed `<think>` traces are scored strictly as 0 (only final stated answers after `</think>` receive credit). Every cutoff falls into one of three mutually exclusive types: **Healthy cut** (productive reasoning hitting the cap), **Stall · no answer** (loop or breakdown before finding an answer), and **Stall · has answer** (the correct answer or passing code already appears inside `<think>`, yet the model fails to close `</think>`). Format below: Total (Healthy / Stall no ans / Stall has ans).

| Benchmark | 16-bit | 4-bit | **Cuckoo v1** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code, 8K | 6.3% (0% / 2.1% / 4.2%) | 29% (12.5% / 6.2% / 10.4%) | **0% (0% / 0% / 0%)** |
| GSM8K-200, 32K | 1.0% (0.5% / 0% / 0.5%) | **0% (0% / 0% / 0%)** | **0% (0% / 0% / 0%)** |
| ARC-Challenge-200, 32K | **0% (0% / 0% / 0%)** | 0.5% (0.5% / 0% / 0%) | **0% (0% / 0% / 0%)** |
| AIME 2026, 32K | 32.9% (31.9% / 0% / 1.0%) | 36.7% (30.0% / 6.7% / 0%) | **33.3% (30.0% / 0% / 3.3%)** |
| AllenAI IFBench, 32K | 15.0% (5.0% / 10.0% / 0%) | 22.0% (2.0% / 20.0% / 0%) | **12.0% (1.0% / 11.0% / 0%)** |
| All 32K combined | 5.1% (2.9% / 1.9% / 0.2%) | 6.4% (2.3% / 4.2% / 0%) | **4.2% (1.9% / 2.1% / 0.2%)** |
| AIME 2026, 80K | **3.5% (3.5% / 0% / 0%)** | 16.7% (3.3% / 10.0% / 3.3%) | 6.7% (0% / 6.7% / 0%) |

*Sample counts match the Accuracy table above (48 at 8K; 530 combined at 32K; 30 at 80K).*

### Mean Completed Answer Length (Tokens)

Clean average token length across finished responses only (excluding unfinished cutoff traces; overall means including cutoffs remain in [self_reported_metrics.json](benchmarks/self_reported_metrics.json)):

| Benchmark | 16-bit | 4-bit | **Cuckoo v1** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code, 8K | 1.1k | 2.5k | **0.7k** |
| GSM8K-200, 32K | 3.1k | 3.6k | **2.2k** |
| ARC-Challenge-200, 32K | 1.3k | 2.0k | **0.9k** |
| AIME 2026, 32K | 22k | 23k | **22k** |
| AllenAI IFBench, 32K | 7.1k | 7.0k | **5.4k** |
| AIME 2026, 80K | 29.7k | 29.4k | **27.8k** |

*Sample counts match the Accuracy table above.*

- **Official 80K olympiad headroom (AIME 2026):** lifting the generation ceiling from 32K to the native 80K olympiad cap eliminates healthy cap cutoffs (0%) and raises Cuckoo v1 to **86.7% (26/30)**, **+16.7 pp** above standard 4-bit (70.0%, 21/30) and close to 16-bit (88.3% across 480 rollouts) with 6.7% total cutoffs vs. 16.7% in 4-bit.
- **Long context and KV-cache up to 260K:** all 6 retrieval and arithmetic checks at 32K, 131K, and 260K pass on a single 16 GB NVIDIA Tesla T4. Uncompressed FP16 KV-cache occupies 1 GB at 32K, 4 GB at 131K, and 8 GB at 260K (plus a fixed 50 MB recurrent state), keeping total peak VRAM at 13 GB (vs. ~25 GB RAM in 16-bit). Archived v1.1 low-VRAM NVIDIA L4 measurements under a 5.4 GB ceiling are preserved in [BENCH_CUDA_V2_6GB_VRAM_L4.json](specs/BENCH_CUDA_V2_6GB_VRAM_L4.json).
- **Benchmark charts:** [Code 8K](cards/card_cuckoo_v1_b01_code48_8k_en.png) · [GSM8K 32K](cards/card_cuckoo_v1_b01_gsm8k200_32k_en.png) · [ARC 32K](cards/card_cuckoo_v1_b02_arc200_32k_en.png) · [AIME 2026 32K](cards/card_cuckoo_v1_b03_aime2026_32k_en.png) · [IFBench 32K](cards/card_cuckoo_v1_b04_ifbench_32k_en.png) · [AIME 2026 80K](cards/card_cuckoo_v1_b05_aime2026_80k_en.png)

## Weight Containers and Prebuilt Binary SDK

| File | Role | Exact Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-9b-cuckoo-v4-sgne-s4.sph` | Wave 1 unified v4 container + embedded 15-tensor MTP + D-15 passport (Top-1 98.35% vs. BF16) | 6.97 GB (6,967,843,200 bytes) | `fd62fdb9a56fe12f920bc87ef3383c351bc4ac29c385710ff52e9db3460691f6` |
| `tokenizer.json` | Standard Qwen3.5-9B BPE vocabulary | 12.81 MB (12,807,982 bytes) | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| `qwen35-9b-generation_config.json` | Reference Qwen3.5-9B generation config | 1.27 KB (1,268 bytes) | `59520e5bf692aa09ccb33aef2991c88f966b9ced27aaebe897f528ca2a72ef29` |
| `Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph` | Archived v1.0 main 4-bit weights (Zenodo DOI 10.5281/zenodo.24706353) | 4.45 GB (4,782,276,416 bytes) | `52d1e1597599012f7d651bb82e49bd09baa6224faaf70f850a564725da4eefba` |
| `Qwen35_9B_v31_MTP_S63_FP16.sph` | Archived v1.0 optional MTP accelerator (1.49x, 91.5% accept) | 123 MB (129,324,416 bytes) | `3c60a7961eb134feee1cb7b7d46a1f5c2053653135ca3be1c2ca25916a6d6994` |
| cuckoo-engine-bin-macos-arm64-metal.tar.gz | Prebuilt macOS Apple Silicon binary SDK (Metal + NEON) | 1.22 MB (1,218,144 bytes) | `176a3002e3e075f685266c7f9b559d5900d337b3df22b239378ef6cb25021fcb` |
| cuckoo-engine-bin-linux-x86_64-cuda.tar.gz | Prebuilt Linux x86_64 binary SDK (NVIDIA CUDA + AVX2) | 8.35 MB (8,352,848 bytes) | `b34fdcbc53b25b6acc68acb7db515315c5f1f805ca9a46f73bb2d6982b62d486` |
| cuckoo-engine-bin-linux-x86_64-cpu.tar.gz | Prebuilt Linux x86_64 binary SDK (Pure CPU AVX2) | 1.17 MB (1,171,423 bytes) | `aee308041b9266fab2791509e2771a25002aa7713bdfe4b12f62111c831c6127` |

## Quickstart

### Prebuilt Unified Binary SDK (Apple Metal, NVIDIA CUDA, CPU, and Python)

```bash
# 1. Verify repository integrity and frozen C11 ABI headers offline
python3 -O verification/verify_repo_integrity.py
python3 -O python/cuckoo_engine.py --verify-abi-headers include/sph/sph_format.h

# 2. Download the Wave 1 single-file container and tokenizer from Hugging Face
huggingface-cli download Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo \
  qwen35-9b-cuckoo-v4-sgne-s4.sph tokenizer.json --local-dir ./weights

# 3. Unpack the prebuilt binary SDK for your platform:
#    macOS Apple Silicon:  cuckoo-engine-bin-macos-arm64-metal.tar.gz
#    Linux x86_64 CUDA:    cuckoo-engine-bin-linux-x86_64-cuda.tar.gz
#    Linux x86_64 CPU:     cuckoo-engine-bin-linux-x86_64-cpu.tar.gz
tar -xzf cuckoo-engine-bin-macos-arm64-metal.tar.gz

# 4. Run generation via cuckoo_llm (auto-reads embedded passport, unbounded penalty window, and MTP)
./cuckoo-engine-bin-macos-arm64-metal/bin/cuckoo_llm \
  --model ./weights/qwen35-9b-cuckoo-v4-sgne-s4.sph \
  --tokenizer ./weights/tokenizer.json \
  --backend auto --mtp auto \
  --prompt "Write a lock-free ring buffer in C++17 and explain memory ordering."

# 5. Interactive ChatML REPL or NVIDIA CUDA backend
./cuckoo-engine-bin-linux-x86_64-cuda/bin/cuckoo_llm \
  --model ./weights/qwen35-9b-cuckoo-v4-sgne-s4.sph \
  --tokenizer ./weights/tokenizer.json \
  --backend cuda --mtp auto --chat

# 6. Zero-dependency Python ctypes SDK (python/cuckoo_engine.py)
python3 -c '
import sys; sys.path.insert(0, "python")
from cuckoo_engine import CuckooModel
with CuckooModel(
    "./weights/qwen35-9b-cuckoo-v4-sgne-s4.sph",
    lib_path="./cuckoo-engine-bin-macos-arm64-metal/lib/libsph_shared.dylib",
    tokenizer_path="./weights/tokenizer.json",
) as m:
    print("Arch:", m.arch_id, "| Passport max_new_tokens:", m.passport.max_new_tokens)
'
```

## Repository Contents

- `article/`: Paper 1 ([English](article/ARTICLE_EN.md) and [Russian](article/ARTICLE_RU.md)) with charts, audit details, and limitations. Papers 2 and 3 (quantization math and weight-space analysis) will be published separately.
- `benchmarks/`: self-reported Paper 1 benchmark metrics and trace counts ([self_reported_metrics.json](benchmarks/self_reported_metrics.json)).
- `bf16_patch/`: standalone 16-bit BF16 patcher and matched random-unit control ([README.md](bf16_patch/README.md)).
- `cards/`: 14 benchmark and specification charts (EN and RU).
- `datasets/`: benchmark prompts and licenses ([DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md)).
- `docs/`: binary container reader specification ([SPH_V3_READER_SPEC.md](docs/SPH_V3_READER_SPEC.md)).
- `include/` and `python/`: frozen C11 runtime ABI headers (`include/sph/*.h`) and zero-dependency Python ctypes SDK (`python/cuckoo_engine.py`).
- `notebooks/`: Google Colab T4 interactive demo and verification notebook ([Cuckoo_v1_Colab_T4.ipynb](notebooks/Cuckoo_v1_Colab_T4.ipynb)).
- `specs/`: Apple M1 Max decode speed logs and archived NVIDIA L4 low-VRAM benchmark log ([BENCH_CUDA_V2_6GB_VRAM_L4.json](specs/BENCH_CUDA_V2_6GB_VRAM_L4.json)).
- `traces/`: complete raw JSONL outputs for Cuckoo v1 and local baselines.
- `verification/` and `SHA256SUMS.txt`: offline integrity verifier (`verify_repo_integrity.py`) and complete SHA-256 manifest.

## Supporting the Research

This is an independent open research project. Support goes toward compute and ongoing work on language model analysis, spherical quantization, localized weight editing, and open long-context evaluation.

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License & Patent Notice

Released under the **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) for non-commercial research, academic, and personal evaluation only. **No patent license is granted for commercial use.** Covered by pending Russian Patent Applications No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, and No. 2026138397 (FIPS). Upstream base model Qwen/Qwen3.5-9B (Copyright Alibaba Cloud) is attributed under Apache-2.0 Section 4.
