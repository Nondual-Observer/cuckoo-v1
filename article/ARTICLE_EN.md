# Cuckoo 4-8-6 (4.9 bpw) on Qwen3.5-9B: 5.61 GB Spherical Container for Reasoning and 262K Context

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Release Date:** December 27, 2026  
**Русская версия:** [ARTICLE_RU.md](ARTICLE_RU.md) · **Repositories:** [Cuckoo Runtime v0.2.3](https://github.com/Nondual-Observer/cuckoo-runtime) · [Hugging Face](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) · [GitHub](https://github.com/Nondual-Observer/cuckoo-v1)  
**Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
**License:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](../LICENSE)). **No patent license is granted for commercial use.**  
**Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397.

---

## 1. Introduction

The hybrid Qwen3.5-9B reasoning model combines 24 GatedDeltaNet linear-attention layers and 8 full-attention layers in an 8.95B-parameter text core supporting contexts up to 262,144 tokens. The unquantized 16-bit checkpoint occupies 19.31 GB on disk (17.9 GB text core) and requires roughly 26.5 GB total memory with a dense 262K KV cache, exceeding single 16 GB consumer GPUs. Standard uniform 4-bit compression reduces weight size but injects coordinate rounding noise, breaks reasoning termination on code and math, and leaves context cache memory uncompressed.

This release packages Qwen3.5-9B into a single 5.61 GB spherical container using the Cuckoo 4-8-6 scheme at 4.88 bpw total with zero external calibration texts and zero fine-tuning, preserves reasoning fidelity under one unified decoding profile, and supports a 4-bit spherical 262K KV cache under Cuckoo Runtime v0.2.3 (snapshot `6ccfdc6`), shipping C11 ABI v1.7 with 213 exported symbols.

All evaluations compare three configurations:
- **16-bit:** unquantized Qwen/Qwen3.5-9B (17.9 GB BF16 text core) evaluated under official reference profiles;
- **4-bit:** standard blockwise 4-bit quantization (group size 64) on the same benchmark suites and memory traces;
- **Cuckoo 4-8-6 (4.9 bpw):** unified 5.61 GB container `qwen35-9b-cuckoo-v2_1-sgne-s4.sph` (4.88 bpw total) with an embedded 15-tensor MTP draft module and 114 norm-preserving upper-layer rotations.

---

## 2. Container Design and Distribution Fidelity

![Qwen3.5-9B Cuckoo Specifications](../cards/01_specs_en.png)

*Architectural comparison across 16-bit BF16, standard 4-bit, and the 5.61 GB Cuckoo container.*

The container `qwen35-9b-cuckoo-v2_1-sgne-s4.sph` requires no external calibration corpora and relies on four mechanisms:
1. **Orthogonal spherical weight alignment.** Weight matrices are rotated onto the hypersphere before 4-bit quantization, spreading coordinate outliers smoothly without overfitting to WikiText or C4.
2. **Mixed-precision gate and projection protection.** Critical attention and upper output projections retain 8-bit or 6-bit precision while all layer norms and GatedDeltaNet recurrent decay gates remain in FP32 to prevent long-context state drift.
3. **114 norm-preserving upper-layer rotations.** Output projections across layers 28 – 31 apply 114 exact norm-preserving row rotations without retraining, stabilizing reasoning closure so a single sampling profile works across code and reasoning.
4. **Embedded 15-tensor MTP head and 4-bit spherical KV cache.** Multi-token speculative drafting resides inside the same 5.61 GB container, and positional rotary channels are separated from semantic value channels to shrink 262K KV cache from 8.59 GB to 3.09 GB.

Across the 56 multilingual prompts of c4_beacon56 (15,815 tokens), Kullback-Leibler divergence (KLD) against 16-bit BF16 is 0.0166 with 96.6% Top-1 token agreement and a 1.010 perplexity ratio (`benchmarks/c4_beacon56_9b_v2_1_verified.json`). Under Cuckoo Runtime v0.2.3 on Tesla T4, M=1 B1 (29.91 tok/s) matches strict FP32 128/128 bit-exact, MTP K=1 to K=3 match M=1 auto1sl 128/128 bit-exact, and 4,195-token DeltaNet WY turbo matches WY FP32 128/128 bit-exact; M=1 auto1sl diverges from strict FP32 at token position 32 due to FP16 accumulation order (`benchmarks/t4_v023_roofline_report.json`).

---

## 3. 262K Context Memory, Speed, and Agent Execution

In Qwen3.5-9B, 24 recurrent layers maintain a constant 50 MB state regardless of prompt length, so long-context memory growth comes strictly from the 8 full-attention layers (8.59 GB at 262K in uncompressed FP16).

![262K Context Memory on Apple Metal](../cards/02_memory_262k_en.png)

*Weight compression plus 4-bit spherical KV fit the entire 262,144-token window inside 8.51 GB minimum memory on Apple Metal, down from 26.5 GB in 16-bit and 14.2 GB in standard 4-bit with FP16 KV (`benchmarks/live_9b_metal_pi12_report.json`).*

On Apple M1 Max, 4-bit spherical KV compression shrinks 262K context buffers 2.78x down to 3.09 GB, saving 5.50 GB over FP16 and passing 12 of 12 Pi agentic tool-calling workflows (file read/edit, shell commands, parallel calls, error recovery, and client disconnect abort recovery).

![GPU Decode Speed on Tesla T4 and Apple M1 Max](../cards/03_speed_gpu_en.png)

*Cuckoo Runtime v0.2.3 GPU throughput: Tesla T4 reaches 33.31 tok/s single-step and 53.38 tok/s with MTP K=2 (299.5 GB/s effective), while Apple M1 Max Metal reaches 38.9 tok/s base and 47.6 tok/s with MTP K=1 on code (`benchmarks/t4_v023_roofline_report.json`, `benchmarks/mac_v023_metal_cpu_report.json`).*

On NVIDIA Tesla T4 (CUDA 13.0, zero cuBLAS on the hot path, 0 B spills), single-step decode reaches 33.31 tok/s (186.9 GB/s effective), beating `llama.cpp Q4_K_M` (28.62 tok/s, 5.67 GB) by +16.4% without speculation; MTP lifts throughput to 52.09 tok/s at K=1 and 53.38 tok/s at K=2, while 475-token prefill hits 699.9 tok/s and 4,195-token WY prefill hits 717.2 tok/s. On Apple M1 Max Metal, decode reaches 41.1 tok/s on prose (K=1), 46.7 tok/s in thinking mode, and 47.6 tok/s on code (267.0 GB/s effective), while 16K prefill speeds up 3.01x over strict FP32 to 143.5 tok/s.

---

## 4. Reasoning Benchmarks at 8K, 32K, 80K, and LongBench v2

Across every benchmark below, unclosed reasoning chains receive strictly 0 credit and token means cover completed responses only. Cutoffs are partitioned into three mutually exclusive types: **Healthy cut** (productive reasoning hitting the length cap), **Stall no answer** (loop or breakdown before finding a solution), and **Stall has answer** (the right solution already exists inside the reasoning trace without closing the tag). Across all 530 combined 32K tasks, Cuckoo scores 88.9% (471/530) with only 2.6% total cutoffs (0.8% healthy, 1.9% stalled) vs. 87.7% (5.1% cutoffs) in 16-bit and 88.9% (6.4% cutoffs) in standard 4-bit.

![MultiPL-E Code 8K](../cards/04_b01_code48_en.png)

On 48 MultiPL-E live-compiler coding tasks (8K cap), standard 4-bit under zero penalty stalls on 29.2% of tasks (including 10.4% that already contain working code). Cuckoo finishes 100% of tasks cleanly in 861 tokens on average (nearly 3x shorter than 4-bit) and reaches 83.3% (40/48), +6.2 pp above 16-bit (77.1%).

![GSM8K-200 32K](../cards/04_b02_gsm8k200_en.png)

On 200 GSM8K word math tasks (32K cap), Cuckoo finishes every prompt with zero cutoffs at 96.5% accuracy (193/200) vs. 92.5% in 16-bit and 97.0% in 4-bit while shortening completed chains to 2.45k tokens vs. 3.63k in 4-bit.

![ARC-Challenge-200 32K](../cards/04_b03_arc200_en.png)

On ARC-Challenge science items (32K cap), Cuckoo delivers 97.0% accuracy with zero loops and zero cutoffs, shrinking completed output length to 900 mean tokens vs. 1.95k in 4-bit and 1.34k in 16-bit.

![AIME 2026 32K](../cards/04_b04_aime2026_32k_en.png)

On AIME 2026 under the truncated 32K cap, Cuckoo achieves 70.0% accuracy (21 of 30), ahead of 16-bit and standard 4-bit, while holding total cutoffs at 30.0% with 13.3% healthy hits and 16.7% loops.

![AllenAI IFBench 32K](../cards/04_b05_ifbench_en.png)

On the paired 100-item AllenAI IFBench evaluation (32K cap), Cuckoo scores 63.0% strict and slashes unclosed traces three-fold vs. 16-bit and four-fold vs. 4-bit down to 5.0%. On the full 300-prompt suite, strict accuracy is 60.0% (63.0% loose) with 2.3% cutoffs.

![AIME 2026 80K](../cards/04_b06_aime2026_80k_en.png)

Expanding the ceiling from 32K to the native 80K olympiad limit removes all healthy cutoffs in Cuckoo and leaves just a single loop cutoff (3.3%). Accuracy on AIME 2026 rises to 83.3% (25 of 30), +13.3 pp above standard 4-bit and close to 16-bit.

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

*Sample sizes: MultiPL-E Code 48 items; GSM8K 200 items; ARC-Challenge 200 items; AIME 2026 30 items (16-bit across 480 rollouts); AllenAI IFBench 100 paired prompts (530 combined at 32K); LongBench v2 85 of 100 unique documents (16-bit on full set). On LongBench v2 at release time, 85 of 100 documents have finished at 67.1% accuracy (57/85) and 5.9% cutoffs: 80.6% below 64K, 51.3% for 64K to 128K, and 80.0% across 15 documents in 128K to 194K vs. 55.0% in 16-bit. On Tesla T4 NIAH probes (FP16 KV), 5 of 6 pass: 3/3 greedy at 32K, 131K, and 260K plus 32K and 131K passport, whereas 260K passport failed the second key and sum (`benchmarks/v2_9b_32k_80k_audit.json`).*

---

## 5. Limitations and Conclusion

The unified 5.61 GB Qwen3.5-9B Cuckoo container preserves 16-bit distribution fidelity (KLD 0.0166) without calibration corpora, cuts unclosed traces across 530 32K tasks down to 2.6%, accelerates decode 2.4x on Apple Metal, and runs a 262K 4-bit KV window inside 8.51 GB.

**Limitations:**
1. **Partial top bucket on LongBench v2:** 85 of 100 unique documents are finished at release time. All 70 documents up to 128K are complete, while half of the longest 128K to 194K bucket remains unfinished.
2. **260K stochastic passport NIAH discrepancy:** at 259,927 input tokens, greedy decoding retrieves both keys and their sum, while stochastic passport sampling misses the second key.
3. **Formal character constraints in IFBench:** without external scripts, strict syllable and character constraints still induce loops inside closed outputs (12 – 24%) in both 16-bit and Cuckoo.
4. **Text-only modality and custom runtime:** the vision encoder is removed and `.sph` files execute through `cuckoo-runtime` v0.2.0.

---

## 6. References

1. Qwen Team (2026). *Qwen3.5-9B Model Card and Weights*. [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0).
2. Zhuk, I. M. (2026). *Distinction Observable Theory (DOT), Volumes I and II*. [Hexagon Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643).
3. Tseng, A. et al. (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*. ICML 2024. [arXiv:2402.04396](https://arxiv.org/2402.04396).
4. Ashkboos, S. et al. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*. NeurIPS 2024. [arXiv:2404.00456](https://arxiv.org/2404.00456).
