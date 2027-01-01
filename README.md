> **Unified successor:** **[Cuckoo Engine v3.0.0 (libsph)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** runs all legacy v1/v2/v3/v4 LLM and ASR `.sph` containers natively without reconversion across Linux CUDA 12.4, macOS Apple Metal, Linux CPU, and Windows x64. See the [migration guide](https://github.com/Nondual-Observer/cuckoo-runtime/blob/main/docs/MIGRATION_V1_V2_TO_V3.md).

# Cuckoo 4-8-6 (4.9 bpw) on Qwen3.5-9B (5.61 GB Container for CUDA, Metal, and CPU)

[![Release](https://img.shields.io/badge/Model-v2.1.0-brightgreen.svg)](https://github.com/Nondual-Observer/cuckoo-v1) [![Cuckoo Runtime](https://img.shields.io/badge/Runtime-v3.0.0-blue.svg)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Русский README](README_RU.md)** · **[Release Article (EN)](article/ARTICLE_EN.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** · **[Cuckoo Collection](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Base model:** [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0)  
> **Inference Runtime (CUDA, Metal, CPU):** [Nondual-Observer/cuckoo-runtime](https://github.com/Nondual-Observer/cuckoo-runtime) · **Weights:** `qwen35-9b-cuckoo-v2_1-sgne-s4.sph` + `tokenizer.json`  
> **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **License:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397.

This release packages the hybrid reasoning model Qwen3.5-9B into a single 5.61 GB spherical container (`qwen35-9b-cuckoo-v2_1-sgne-s4.sph`, scheme Cuckoo 4-8-6 at 4.88 bpw total) built with zero external calibration corpora and zero fine-tuning. The file bundles 4-bit spherical base weights, 8-bit critical projections, 6-bit embeddings/head, FP32 recurrent gates, 114 exact norm-preserving rotations inside the upper layers, an embedded 15-tensor Multi-Token Prediction (MTP) draft module, and 4-bit spherical KV cache support up to 262,144 tokens under [Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) (snapshot `6ccfdc6`), shipping C11 ABI v1.7 with 213 exported symbols. Architecture, benchmark protocols, and limitations are detailed in the [release article](article/ARTICLE_EN.md).

![Qwen3.5-9B Cuckoo Specifications](cards/01_specs_en.png)

*Weight size drops to a single 5.61 GB file (29% of the 16-bit checkpoint) with embedded MTP drafting, protected reasoning closure, and compressed long-context cache.*

## Key Results

### Logit Fidelity, 262K Memory, and Decode Speed

Across the 56 multilingual prompts of c4_beacon56 (15,815 tokens), Kullback-Leibler divergence (KLD) against 16-bit BF16 is 0.0166 with 96.6% Top-1 token agreement and a 1.010 perplexity ratio (`benchmarks/c4_beacon56_9b_v2_1_verified.json`). Inside Cuckoo Runtime v0.2.3 on Tesla T4, M=1 B1 (29.91 tok/s) matches strict FP32 128/128 bit-exact, MTP K=1 to K=3 match M=1 auto1sl 128/128 bit-exact, and 4,195-token DeltaNet WY turbo matches WY FP32 128/128 bit-exact; M=1 auto1sl diverges from strict FP32 at token position 32 due to FP16 accumulation order (`benchmarks/t4_v023_roofline_report.json`).

![262K Context Memory on Apple Metal](cards/02_memory_262k_en.png)

At the full 262,144-token context on Apple M1 Max, the 4-bit spherical KV cache compresses context buffers from 8.59 GB to 3.09 GB (2.78x compression, saving 5.50 GB), lowering minimum memory from 26.5 GB (16-bit) and 14.2 GB (4-bit with FP16 KV) down to 8.51 GB while passing 12 out of 12 Pi agent tool-calling scenarios (`benchmarks/live_9b_metal_pi12_report.json`).

![GPU Decode Speed on Tesla T4 and Apple M1 Max](cards/03_speed_gpu_en.png)

Under Cuckoo Runtime v0.2.3 on NVIDIA Tesla T4 (CUDA 13.0, zero cuBLAS on the hot path, 0 B spills), single-step decode hits 33.31 tok/s (186.9 GB/s effective bandwidth), beating `llama.cpp Q4_K_M` (28.62 tok/s, 5.67 GB) by +16.4% without speculation; enabling embedded MTP lifts throughput to 52.09 tok/s at K=1 (292.2 GB/s effective) and 53.38 tok/s at K=2 (299.5 GB/s effective), with 475-token prefill at 699.9 tok/s and 4,195-token WY prefill at 717.2 tok/s. On Apple M1 Max Metal, decode reaches 38.8 tok/s base and 41.1 tok/s with MTP K=1 on prose, 46.7 tok/s in thinking mode, and 47.6 tok/s on code (267.0 GB/s effective), while 16K prefill speeds up 3.01x over strict FP32 to 143.5 tok/s (`benchmarks/t4_v023_roofline_report.json`, `benchmarks/mac_v023_metal_cpu_report.json`).

### Reasoning Benchmarks and Long Context

Whereas the original 16-bit card requires two conflicting profiles (zero penalty for code vs. 1.5 penalty at temperature 1 for reasoning), Cuckoo executes every domain under a single profile at temperature 0.6 and presence penalty 0.75. Across all 530 combined 32K tasks, Cuckoo achieves 88.9% accuracy (471/530) with total cutoffs reduced to 2.6% (0.8% healthy cap hits and 1.9% stalled loops) vs. 5.1% in 16-bit and 6.4% in standard 4-bit.

![MultiPL-E Code 8K](cards/04_b01_code48_en.png)

On 48 MultiPL-E live-compiler programming tasks (8K cap), Cuckoo closes 100% of responses with zero cutoffs and scores 83.3% (40/48), beating 16-bit (77.1%) by +6.2 pp and standard 4-bit (60.4% with 29.2% cutoffs) by +22.9 pp at 861 average tokens.

![GSM8K-200 32K](cards/04_b02_gsm8k200_en.png)

On GSM8K-200 (32K cap), Cuckoo finishes all 200 items with zero cutoffs at 96.5% accuracy (193/200) vs. 92.5% in 16-bit and 97.0% in 4-bit while producing 32% shorter chains than 4-bit (2.45k vs. 3.63k tokens).

![ARC-Challenge-200 32K](cards/04_b03_arc200_en.png)

On ARC-Challenge-200 (32K cap), Cuckoo closes 100% of responses with zero loops and 97.0% accuracy (194/200) vs. 98.0% in 16-bit and 96.5% in 4-bit while cutting completed length more than in half vs. 4-bit (0.90k vs. 1.95k tokens).

![AIME 2026 32K](cards/04_b04_aime2026_32k_en.png)

On AIME 2026 at the 32K cap, Cuckoo reaches 70.0% accuracy (21/30) with 30.0% cutoffs (13.3% healthy hits, 16.7% loops) vs. 66.0% in 16-bit (480 rollouts) and 63.3% in standard 4-bit.

![AllenAI IFBench 32K](cards/04_b05_ifbench_en.png)

On the paired 100-item AllenAI IFBench set (32K cap), Cuckoo scores 63.0% strict (64.0% loose) vs. 64.0% in 16-bit and 65.0% in 4-bit while lowering cutoffs from 15.0% and 22.0% to 5.0%. On the complete 300-prompt suite, strict accuracy is 60.0% (63.0% loose) at 2.3% cutoffs.

![AIME 2026 80K](cards/04_b06_aime2026_80k_en.png)

At the native 80K olympiad ceiling, healthy cutoffs drop to 0% (1 loop cutoff, 3.3%) and AIME 2026 accuracy rises from 70.0% to 83.3% (25/30), +13.3 pp above standard 4-bit (70.0%) and close to 16-bit (88.3% over 480 rollouts).

| Benchmark | 16-bit | 4-bit | **Cuckoo** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code, 8K | 77.1 | 60.4 | **83.3** |
| GSM8K, 32K | 92.5 | **97.0** | 96.5 |
| ARC-Challenge, 32K | **98.0** | 96.5 | 97.0 |
| AIME 2026, 32K | 66.0 | 63.3 | **70.0** |
| AllenAI IFBench, 32K | 64.0 | **65.0** | 63.0 |
| All 32K tasks combined | 87.7 | 88.9 | **88.9** |
| AIME 2026, 80K | **88.3** | 70.0 | 83.3 |
| LongBench v2, 32K | 55.0 | N/A | **67.1** |

*Values are percentages (unclosed reasoning chains score strictly 0). Sample counts: MultiPL-E Code 48 items; GSM8K 200 items; ARC-Challenge 200 items; AIME 2026 30 items (16-bit across 480 rollouts); AllenAI IFBench 100 paired prompts (530 combined at 32K); LongBench v2 85 of 100 unique documents (16-bit on full set). At release, LongBench v2 reaches 100% completion below 64K (80.6%, 25/31) and 64K to 128K (51.3%, 20/39), plus 15 of 30 documents in the 128K to 194K bucket (80.0%, 12/15). On 6 Tesla T4 NIAH probes (FP16 KV), 5 of 6 pass (3/3 greedy at 32K, 131K, and 260K; 32K and 131K passport; 260K passport failed second key and sum; `benchmarks/v2_9b_32k_80k_audit.json`).*

## Weight Container and Runtime Binaries (v3.0.0)

| File / Archive | Role | Exact Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-9b-cuckoo-v2_1-sgne-s4.sph` | Unified Cuckoo 4-8-6 (4.88 bpw) container + embedded 15-tensor MTP + 114 rotations (CUDA, Metal, CPU) | 5.61 GB (5,606,268,160 B) | `e67d9cb7fd9f6f5bd16e2e6126ffc38e0557ac61d67a4584ffc06bb89249e863` |
| `tokenizer.json` | Standard Qwen3.5-9B BPE vocabulary | 12.81 MB (12,807,982 B) | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| [cuckoo-engine-bin-linux-x86_64-cuda.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CUDA 12.4 static (sm_75 – sm_90, glibc 2.35) | 35.74 MB (35,743,054 B) | `42d12995ab98c6ebf3b78e02f247dda2386c6881ca440717ee227ea8eb740c47` |
| [cuckoo-engine-bin-macos-arm64-metal.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-macos-arm64-metal.tar.gz) | Cuckoo Engine v3.0.0 macOS arm64 Apple Metal (M1 – M4) + NEON CPU | 2.02 MB (2,024,167 B) | `ecfb2774e95eaca3aab43766aff48bb1925e96308e28fee505344bae8c9cefeb` |
| [cuckoo-engine-bin-linux-x86_64-cpu.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CPU (glibc 2.35, AVX-512 / AVX2 / scalar) | 1.84 MB (1,838,786 B) | `7480b5479ee7aa64618ec50bc67885cad35d9745a4064e638d5003dc6c4830ec` |
| [cuckoo-engine-bin-windows-x86_64.zip](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-windows-x86_64.zip) | Cuckoo Engine v3.0.0 Windows x64 MSVC 2022 CPU (AVX-512 / AVX2 / scalar) | 2.75 MB (2,745,953 B) | `239cc886d2ca1c31e8c40a4ab68e831ecfa5192d7b8fb2cdf597d470533828c9` |

## Quickstart (CLI, Python, and OpenAI HTTP Server)

```bash
# 1. Download weights (5.61 GB), tokenizer, and Cuckoo Engine v3.0.0
huggingface-cli download Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo   qwen35-9b-cuckoo-v2_1-sgne-s4.sph tokenizer.json --local-dir ./weights

| [cuckoo-engine-bin-linux-x86_64-cuda.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CUDA 12.4 static (sm_75 – sm_90, glibc 2.35) | 35.74 MB (35,743,054 B) | `42d12995ab98c6ebf3b78e02f247dda2386c6881ca440717ee227ea8eb740c47` |
| [cuckoo-engine-bin-macos-arm64-metal.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-macos-arm64-metal.tar.gz) | Cuckoo Engine v3.0.0 macOS arm64 Apple Metal (M1 – M4) + NEON CPU | 2.02 MB (2,024,167 B) | `ecfb2774e95eaca3aab43766aff48bb1925e96308e28fee505344bae8c9cefeb` |
| [cuckoo-engine-bin-linux-x86_64-cpu.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CPU (glibc 2.35, AVX-512 / AVX2 / scalar) | 1.84 MB (1,838,786 B) | `7480b5479ee7aa64618ec50bc67885cad35d9745a4064e638d5003dc6c4830ec` |
| [cuckoo-engine-bin-windows-x86_64.zip](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-windows-x86_64.zip) | Cuckoo Engine v3.0.0 Windows x64 MSVC 2022 CPU (AVX-512 / AVX2 / scalar) | 2.75 MB (2,745,953 B) | `239cc886d2ca1c31e8c40a4ab68e831ecfa5192d7b8fb2cdf597d470533828c9` |
mkdir -p ./cuckoo_sdk && tar -xzf cuckoo-engine-bin-macos-arm64-metal.tar.gz --strip-components=1 -C ./cuckoo_sdk

# 2. Direct reasoning CLI execution
./cuckoo_sdk/bin/cuckoo_llm   --model ./weights/qwen35-9b-cuckoo-v2_1-sgne-s4.sph   --tokenizer ./weights/tokenizer.json   --backend auto --mode thinking   --prompt "Write a lock-free ring buffer in Rust with O(1) push and pop."

# 3. OpenAI-compatible HTTP server up to 262,144 tokens with 4-bit spherical KV cache
python3 ./cuckoo_sdk/python/serve_cuckoo.py   --model ./weights/qwen35-9b-cuckoo-v2_1-sgne-s4.sph   --tokenizer ./weights/tokenizer.json   --lib ./cuckoo_sdk/lib/libsph_shared.dylib   --kv-codec turbo --max-seq 262144 --port 8080
```

## Limitations

- **Text-only modality:** the original vision encoder was removed during packaging to minimize memory footprint.
- **Strict character and syllable puzzles:** without external code tools, AllenAI IFBench triggers output loops at 12 – 24% rates across both 16-bit and Cuckoo.
- **Partial LongBench v2 top bucket and 260K passport NIAH:** LongBench v2 spans 85 of 100 documents (remaining 15 sit in the 128K to 194K bucket), and NIAH 260K passed greedy mode while failing the second key in passport mode.
- **Custom container format:** `.sph` files run through `cuckoo-runtime` v0.2.3 and are not loaded directly by standard PyTorch or vLLM loaders.

## Support Research

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License and Patent Notice

The model weights, `.sph` container, C11 headers, and accompanying runtime artifacts are released under the **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) strictly for personal and non-commercial research use. **No patent license is granted for commercial use.** Protected by pending RU Patent Applications No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, and No. 2026138397 (FIPS). Base model Qwen/Qwen3.5-9B (Copyright Alibaba Cloud) is attributed in [`NOTICE`](NOTICE) and [`THIRD_PARTY_LICENSES/APACHE-2.0-UPSTREAM.txt`](THIRD_PARTY_LICENSES/APACHE-2.0-UPSTREAM.txt).
