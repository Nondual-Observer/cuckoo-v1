# Cuckoo v1 4-Bit Build of Qwen3.5-9B

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Release Date:** December 1, 2026 (Wave 1 Unified Runtime Addendum: December 21, 2026)  
**DOI (Zenodo):** [10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353) (v1.0: [10.5281/zenodo.24706354](https://doi.org/10.5281/zenodo.24706354))  
**Document:** Paper 1 of the Cuckoo v1 series (architecture, runtime budget, and benchmark audit)  
**Russian Version:** [ARTICLE_RU.md](ARTICLE_RU.md) · **GitHub:** [Nondual-Observer/cuckoo-v1](https://github.com/Nondual-Observer/cuckoo-v1) · **Hugging Face:** [Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo)  
**Theoretical Basis (DOT):** *Distinction Observable Theory (DOT)* ([Hexagon Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOTheory](https://github.com/Nondual-Observer/DOTheory) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397.

---

## 1. Introduction

Compressing a hybrid reasoning model such as Qwen3.5-9B to 4 bits destabilizes the transition out of internal reasoning. Reasoning models draft an internal chain inside `<think>...</think>` tags before writing a final answer. In 16-bit precision, Qwen3.5-9B combines 24 GatedDeltaNet recurrent layers with 8 full-attention layers across 8.95B parameters and a 262K native context. It completes both stages reliably, yet its official model card splits decoding into two incompatible profiles: presence penalty 1.5 at temperature 1 for math, science, and instructions to suppress repetition, and presence penalty 0 at temperature 0.6 for code so repeated identifiers and syntax remain intact.

Standard blockwise 4-bit quantization degrades reasoning termination further. Rounding noise perturbs the upper-layer closure signal, causing models to stall in repetitive self-checking even after finding a valid answer. Conventional 4-bit converters also quantize recurrent decay gates, accumulating drift over 32K to 260K inputs, and discard the built-in 243M-parameter Multi-Token Prediction (MTP) head.

Earlier releases on Qwen3.5-0.8B (SGNE-CC v1, [DOI: 10.5281/zenodo.24235218](https://doi.org/10.5281/zenodo.24235218)) and DeepSeek-R1-Distill-Qwen-1.5B (SGNE-CC v2, [DOI: 10.5281/zenodo.24398165](https://doi.org/10.5281/zenodo.24398165)) traced self-checking loops to localized units in the feed-forward output projection and suppressed them with norm-preserving weight edits. Cuckoo v1 repairs reasoning closure directly inside a data-free 4.45 GB weight file (27% of 16-bit) without calibration texts, retraining, or banned-word filters. Normalization layers and recurrent memory gates stay in FP32, an optional 123 MB MTP module is preserved, and 114 exact norm-preserving rotations are applied inside layers 28 – 31 while layers 0 – 27 remain unchanged.

Across five public benchmarks in one unified decoding mode, Cuckoo v1 outperforms the 4-bit baseline and exceeds 16-bit across the unified 32K suite at 89.4% vs. 87.7% across 530 tasks. Single-stream decode reaches 41 tok/s plain and 61 tok/s with MTP on Apple M1 Max (3.8x over 16-bit), and all 260K context checks pass in 13 GB VRAM. The Wave 1 update further packages all 442 tensors, the 15-tensor MTP head, and the execution passport with an unbounded penalty window into one 6.97 GB container (`qwen35-9b-cuckoo-v4-sgne-s4.sph`) reaching 98.4% Top-1 agreement with BF16, executed by prebuilt native Metal, CUDA, and CPU binaries alongside frozen C11 headers and a Python ctypes wrapper. This report documents the architecture, memory and cache footprint, speed measurements, and raw-trace benchmark audit across five public suites plus LongBench v2. The mathematical derivation of the spherical quantization format and whole-network weight tomography appear separately in Papers 2 and 3.

---

## 2. Architecture

Cuckoo v1 addresses four failure modes at once: monolithic 4-bit blocks, long-context memory drift, unstable reasoning closure, and memory-bound single-stream decoding. The layout follows Distinction Observable Theory ([DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)), separating direction from scale and preserving neuron identity under orthogonal rotation; binary framing details are documented in the [container specification](../docs/SPH_V3_READER_SPEC.md).

![Cuckoo v1 Model Specifications (EN)](../cards/card_cuckoo_v1_01_specs_3way_en.png)

*Figure 1. Fourfold compression without sacrificing speed, context length, or decoding simplicity: Cuckoo v1 occupies 27% of 16-bit storage, keeps the built-in MTP accelerator discarded by typical 4-bit conversions, and runs in one shared profile where the base model needs two.*

1. **Data-free spherical 4-bit packing with neuron isolation.** Linear weight matrices pass through an orthogonal Hadamard transform and quantize onto a symmetric 16-level spherical grid using zero calibration texts, avoiding dataset bias or benchmark overfitting. On the feed-forward output projection, the transform runs along the output axis, keeping every hidden neuron isolated in its own packed row so targeted edits cause zero cascade drift elsewhere in the file.
2. **Uncompressed FP32 norms and recurrent memory valves.** Small rounding errors inside GatedDeltaNet decay gates accumulate over tens of thousands of tokens. Storing all normalization vectors and recurrent valves in full FP32 adds negligible overhead and preserves state fidelity up to 262K tokens.
3. **Localized norm-preserving rotations in layers 28 – 31.** We apply 114 exact geodesic rotations in the top four feed-forward output projections: 28 edits in layer 28, 21 in layer 29, 26 in layer 30, and 39 in layer 31, without retraining or banned-word filters. Every edited row preserves its exact Euclidean length, layers 0 – 27 stay byte-identical to the unedited quantized base, and attention weights, recurrent gates, and embeddings remain untouched. Binary checks verify norm conservation on all edited rows after packing.
4. **Zero-unpack GPU kernels and preserved MTP accelerator.** Single-stream generation on local GPUs is limited by memory bandwidth. Custom Metal and CUDA kernels multiply activations directly against packed 4-bit weights in Hadamard space without materializing 17 GB matrices, while the quantized MTP module predicts multiple tokens ahead to retain speculative speedup.

### 2.1. Unified Decoding Mode and Release Artifacts

The base 16-bit Qwen3.5-9B requires two conflicting profiles because repetition control lives strictly in the sampler. Math and instruction benchmarks use presence penalty 1.5 at temperature 1 to break loops, whereas programming must set presence penalty to 0 at temperature 0.6 because a high penalty suppresses repeated variable names, brackets, keywords, and types. Any mixed session combining code, math, and instructions forces a trade-off between broken syntax and repetitive loops.

Moving primary loop suppression from the sampler into layers 28 – 31 resolves that conflict. Because the weight rotations stabilize reasoning closure on their own, the extreme 1.5 penalty is no longer needed. One moderate profile (temperature 0.6, presence penalty 0.75) leaves code identifiers intact while keeping math, science, instructions, and long documents clean across 8K, 32K, and 260K.

| File | Role | Exact Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-9b-cuckoo-v4-sgne-s4.sph` | Wave 1 unified v4 container + embedded 15-tensor MTP + D-15 passport (Top-1 98.35% vs. BF16) | 6.97 GB (6,967,843,200 bytes) | `fd62fdb9a56fe12f920bc87ef3383c351bc4ac29c385710ff52e9db3460691f6` |
| `Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph` | Archived v1.0 main 4-bit weights (Paper 1 benchmarks, Zenodo DOI 10.5281/zenodo.24706353) | 4.45 GB (4,782,276,416 bytes) | `52d1e1597599012f7d651bb82e49bd09baa6224faaf70f850a564725da4eefba` |
| `Qwen35_9B_v31_MTP_S63_FP16.sph` | Archived v1.0 optional MTP accelerator (1.49x, 91.5% accept) | 123 MB (129,324,416 bytes) | `3c60a7961eb134feee1cb7b7d46a1f5c2053653135ca3be1c2ca25916a6d6994` |

*All Paper 1 benchmark tables in Sections 3 – 6 were measured on the archived v1.0 4.45 GB weights under the unified profile (thinking enabled, temperature 0.6, presence penalty 0.75, top-p 0.95, top-k 20, seed 42, zero calibration texts). The Wave 1 unified container embeds the 15-tensor MTP module, Pure-BF16 Stage-3D and QK-CS precision guards, and an unbounded penalty window passport in one file for the prebuilt Metal, CUDA, and CPU runtime.*

---

## 3. Memory, Cache, and Speed

Single-stream decode speeds and memory footprints were measured on Apple Silicon M1 Max with 32 GB unified memory; raw measurement logs are stored in [specs/](../specs/).

| Build (M1 Max, single stream) | Disk Size (GB) | RAM Footprint (GB) | Decode Speed (tok/s) | Relative Speed |
| :--- | :---: | :---: | :---: | :---: |
| 16-bit | 17 | 17 | 16 | 1.0x |
| 4-bit | 5.2 – 6.6 | 5.2 | 43 | 2.6x |
| Cuckoo v1, no MTP | 4.45 | 4.6 | 41 | 2.5x |
| **Cuckoo v1, +MTP** | **4.57** | **4.75** | **61** | **3.8x** |

Zero-unpack Metal kernels run single-stream decode at 41 tok/s using 4.58 GB active GPU memory. Enabling the MTP module lifts speed by 49% at a 91.5% draft acceptance rate to 61 tok/s sampled and 63 tok/s greedy, running 43% faster than standard 4-bit. Multi-stream Metal batching reaches 364 tok/s at batch 4 and 570 tok/s at batch 6. Archived NVIDIA L4 low-VRAM runs also confirm execution inside a 5.4 GB hardware memory cap across 4K, 32K, and 64K contexts ([BENCH_CUDA_V2_6GB_VRAM_L4.json](../specs/BENCH_CUDA_V2_6GB_VRAM_L4.json)).

### 3.1. Context Cache up to 260K

On long prompts, total VRAM equals model weights plus context cache and runtime buffers. In Qwen3.5-9B, 24 of the 32 layers are GatedDeltaNet recurrent layers whose entire state takes a **fixed 50 MB in FP32** regardless of sequence length. Only the 8 full-attention layers allocate KV-cache at **32 KB per token in uncompressed FP16**, four times smaller than a pure 32-layer attention model with zero lossy KV compression.

| Input Context | Uncompressed FP16 KV-Cache (GB) | Recurrent State, 24 Layers (MB) | Cuckoo v1 Peak VRAM, Tesla T4 (GB) | 16-bit Total RAM (GB) |
| :--- | :---: | :---: | :---: | :---: |
| 32K tokens | 1 | 50 | **6.4** | ~18 |
| 131K tokens | 4 | 50 | **9.6** | ~21 |
| 260K tokens | 8 | 50 | **13** | ~25 |

On a single NVIDIA Tesla T4 with 16 GB VRAM ([260K trace log](../traces/CUCKOO_V1_LONG_CONTEXT_32K_131K_260K.json)), Cuckoo v1 passes all six multi-needle retrieval and arithmetic checks at 32K, 131K, and 260K at temperatures 0 and 0.6 with zero premature reasoning closures. The entire 260K window with uncompressed KV-cache fits on one 16 GB GPU or a 16 – 32 GB laptop, whereas 16-bit requires roughly 25 GB and cannot load its 17 GB weights into 16 GB VRAM.

---

## 4. 8K Code Evaluation

The MultiPL-E suite contains 48 paired tasks across Python, JavaScript, C++17, and Rust under an 8,192-token generation cap with external tools disabled. Hereafter, the 4-bit baseline refers to standard blockwise 4-bit quantization with group size 64. Both baselines run in their official Qwen3.5-9B profiles (zero presence penalty on code; temperature 1 and presence penalty 1.5 on math, science, and instructions), while Cuckoo v1 uses its single unified profile throughout. Unclosed `<think>` traces are scored strictly as 0 because only final stated answers after `</think>` receive credit. On every benchmark chart in Sections 4 and 5, the three bars show: (1) **Tokens**, clean average length of completed answers only; (2) **Accuracy**, strict final-answer pass rate; and (3) **Cutoffs**, stacked into three mutually exclusive layers separated by white hairlines: solid bottom for **Healthy cut** (productive reasoning hitting the token cap), translucent middle for **Stall · no answer** (loop or breakdown before finding an answer), and hollow top frame for **Stall · has answer** (the correct answer or passing code already appears inside `<think>`, yet the model fails to close `</think>`).

![MultiPL-E Code 8K (EN)](../cards/card_cuckoo_v1_b01_code48_8k_en.png)

*Figure 2. Code exposes 4-bit closure collapse first: under the zero-penalty code profile, the 4-bit baseline loses 29% to cutoffs (including 10.4% where working code already sits inside `<think>`), whereas Cuckoo v1 closes all 48 tasks cleanly (0% across all three cutoff layers) in 3.5x fewer completed tokens and edges past 16-bit.*

Compiled tasks test weight-level anti-stall protection without sampler assistance. Under the zero-penalty code profile, 16-bit loses 6.3% to stalls: 2.1% without an answer and 4.2% with passing code already written inside `<think>`. The 4-bit baseline loses 29.2% in total, splitting into 12.5% healthy cuts, 6.2% stalls without an answer, and 10.4% stalls with passing code, while inflating completed answers to 2.5k tokens. Because closure repair in Cuckoo v1 sits in layers 28 – 31, all 48 programs finish cleanly, 38 pass live compilers, average completed length drops to 0.7k tokens, and cutoffs reach 0% across all three layers.

---

## 5. Unified 32K Evaluation

To remove artificial 8K cap truncation on multi-step math and strict reasoning, all four remaining public benchmarks (530 tasks total) are evaluated uniformly at the full **32,768-token generation ceiling** across all three models. Pooled across all 530 tasks, Cuckoo v1 achieves **89.4% accuracy** (474 of 530), ahead of both 16-bit (87.7%) and 4-bit (88.9%), while cutting stalls without answer in half relative to 4-bit (**2.1% vs. 4.2%**).

![GSM8K-200 32K (EN)](../cards/card_cuckoo_v1_b01_gsm8k200_32k_en.png)

*Figure 3. Lifting the cap to 32K lets 4-bit finish its long GSM8K re-checking (97.0%, matching Cuckoo v1), yet Cuckoo v1 still saves 39% of generated length (2.2k vs. 3.6k tokens) and outperforms 16-bit (92.5%) by +4.5 points.*

On GSM8K-200 at 32K, matched item-for-item against public 16-bit traces on Hugging Face, expanding the window from 8K to 32K lets both 4-bit and Cuckoo v1 close all 200 items with 0% cutoffs at 97.0% accuracy (194 of 200). By contrast, 16-bit finishes at 92.5% and retains 1.0% cutoffs. The remaining gap is reasoning efficiency: standard 4-bit burns an average of 3.63k tokens per completed answer and 16-bit takes 3.13k, whereas closure edits let Cuckoo v1 hold the same 97.0% pass rate in **2.22k tokens**, 39% shorter than 4-bit and 29% shorter than 16-bit.

![ARC-Challenge-200 32K (EN)](../cards/card_cuckoo_v1_b02_arc200_32k_en.png)

*Figure 4. Control against premature closure at 32K: on ARC-Challenge-200, Cuckoo v1 ties 4-bit accuracy (96.5%) with zero cutoffs and less than half the completed tokens (0.9k vs. 2.0k).*

ARC-Challenge-200 checks whether closure edits cut short reasoning too early. Even at 32K, the 4-bit baseline averages 1.95k completed tokens and still leaves one cutoff (0.5% healthy cap hit) for 96.5% accuracy (193 of 200). Cuckoo v1 matches 96.5% accuracy (vs. 98.0% for 16-bit) with **zero cutoffs** and **0.91k completed tokens**, less than half of 4-bit and 32% shorter than 16-bit at 1.34k tokens.

![AIME 2026 32K (EN)](../cards/card_cuckoo_v1_b03_aime2026_32k_en.png)

*Figure 5. Closure rotations preserve long olympiad proofs while suppressing 4-bit empty loops: on AIME 2026 at 32K, Cuckoo v1 hits 66.7% (ahead of 16-bit at 66.0% and 4-bit at 63.3%) with 0% empty loops vs. 6.7% in 4-bit.*

AIME 2026 tests whether weight rotations distinguish repetitive stalling from legitimate 20,000-token proofs. The public 480-rollout 16-bit benchmark reaches 66.0% at 32K (MathArena reports 64% for 16-bit), while standard 4-bit solves 19 of 30 problems at 63.3% with 6.7% stalls without an answer. Cuckoo v1 solves 20 of 30 problems (**66.7%**) at a matching completed-answer length of 21.6k tokens compared to 22.5k for 4-bit.

**Every closed Cuckoo v1 trace on AIME 2026 at 32K gives the exact right answer**: 20 correct and zero errors. Total cutoffs are 33.3%, consisting of 30.0% healthy proofs, 3.3% ready-answer stall, and 0% empty loops. Standard 4-bit reaches 36.7% cutoffs (30.0% healthy and 6.7% empty loops), while 16-bit records 32.9% (31.9% healthy and 1.0% ready-answer stall).

![AIME 2026 80K (EN)](../cards/card_cuckoo_v1_b05_aime2026_80k_en.png)

*Figure 5b. Raising the ceiling from 32K to Qwen3.5-9B's official 80K olympiad headroom separates Cuckoo v1 from standard 4-bit by +16.7 percentage points: 86.7% accuracy (26/30) vs. 70.0% in 4-bit (21/30) and 88.3% in 16-bit.*

At the full 80K ceiling (81,920 tokens), removing healthy 32K length limits exposes true quantization stability. Standard 4-bit only improves to 70.0% (21 of 30) at 29.4k completed tokens because 13.3% of problems still enter loops: 10.0% stall without an answer, 3.3% stall after stating the answer, and another 3.3% hit the length limit.

Cuckoo v1 eliminates healthy cap cutoffs to 0%, cuts total cutoffs to 6.7%, shortens completed proofs to 27.8k tokens, and reaches **86.7%** (26 of 30). That result sits within 1.7 points of 16-bit, which scores 88.3% across 480 rollouts at 29.7k completed tokens and 3.5% healthy cutoffs.

![AllenAI IFBench 32K (EN)](../cards/card_cuckoo_v1_b04_ifbench_32k_en.png)

*Figure 6. Strict character and formatting puzzles at 32K separate weight repair from raw 4-bit quantization: Cuckoo v1 leads both 16-bit (64.0%) and 4-bit (65.0%) at 67.0% accuracy while cutting completed length to 5.4k tokens and cutting loops in half vs. 4-bit (11% vs. 20%).*

AllenAI IFBench combines strict character, word, syllable, and formatting counts without external code execution. Graded uniformly at 32K on the paired 100 prompts, Cuckoo v1 reaches **67.0% strict accuracy** (68.0% loose), ahead of both 4-bit (65.0% strict, 67.0% loose) and 16-bit (64.0% strict, 67.0% loose). Meanwhile Cuckoo v1 cuts completed-answer length to **5.36k tokens**, compared to 7.14k for 16-bit and 7.03k for 4-bit.

Total cutoffs on paired IFBench drop to **12.0%** (1.0% healthy, 11.0% stall without answer), compared to **22.0%** in standard 4-bit (2.0% healthy, **20.0% stall without answer**) and 15.0% in 16-bit (5.0% healthy, 10.0% stall without answer). On the full 300-prompt suite, Cuckoo v1 scores 63% strict and 65% loose, and reaches 63% strict and 66% loose on the 288 exact strict-reference prompts.

Against 16-bit, which applies double the presence penalty (1.5 vs. 0.75), raw loop count sits at 11 vs. 10 and nearly halves the 20 loops of standard 4-bit under that same 1.5 penalty. Within our 0.75 profile, moving from an intermediate partial-edit checkpoint (18 loops, 20% cutoffs) to the final build reduced loops by 39%. Ten of the 11 Cuckoo v1 loops occur on calculator-free character and syllable puzzles, including three **after `</think>` has closed** inside the final answer stream, marking a concrete target for future work.

---

## 6. LongBench v2

To test comprehension on real multi-document prose beyond synthetic needle probes, we evaluated all **100 documents** of LongBench v2 spanning 24K to 194K input tokens (median 100K) at a 32K generation cap with exact FlashAttention-2. Cuckoo v1 completes all 100 tasks at **65.0% accuracy** (65 of 100), ten points above the 55% score reported on the official 16-bit model card, with **3.0% total cutoffs** (1.0% loop, 2.0% healthy cap limit) and 4.3k mean completed output tokens (4,343 tokens).

---

## 7. Limitations and Conclusion

Three boundaries apply to these results. First, all Cuckoo v1 runs use a single sampling seed (seed 42), so shifts of 1 – 2 items on small suites (AIME 2026 with 30 items, MultiPL-E with 48) sit within normal single-run variance. Second, without external code execution, both 16-bit (10% loops) and Cuckoo v1 (11% loops on paired IFBench) still stall on strict character puzzles, including 3 post-`</think>` loops outside our edited circuit. Third, two common benchmarks were excluded: HumanEval-164 (87%, zero loops) is an older 2021 set near ceiling with no public 16-bit Qwen3.5-9B traces, and MMLU-Pro-140 (65% at 8K, zero loops) had public 16-bit traces that invoked external Python on 83 of 140 items, breaking tool-free parity. Every file, trace, chart, and SHA-256 digest in [Nondual-Observer/cuckoo-v1](https://github.com/Nondual-Observer/cuckoo-v1) can be verified offline with `python3 -O verification/verify_repo_integrity.py`.

Cuckoo v1 pairs a data-free spherical 4-bit layout with neuron isolation, FP32 recurrent memory gates, a preserved MTP accelerator, and norm-preserving rotations in the top four layers. The resulting quarter-size model outperforms both 16-bit (87.7%) and standard 4-bit (88.9%) across 530 unified 32K tasks (89.4%), runs 3.8x faster with MTP on Apple M1 Max (61 tok/s), fits 260K context with uncompressed FP16 KV-cache into 13 GB VRAM, achieves 65.0% on full 100-document LongBench v2, and runs every domain under one unified profile. The Wave 1 release packages the unified container and prebuilt native Metal, CUDA, and CPU binaries under a frozen C11 ABI. The mathematical derivation of the quantization format and MTP kernels will appear in Paper 2, and whole-network weight tomography and geodesic surgery in Paper 3:

- **Paper 2 (forthcoming):** *Data-Free Spherical Quantization, Output-Axis Hadamard Neuron Isolation, and Zero-Rollback MTP Kernels*.
- **Paper 3 (forthcoming):** *Whole-Network Weight Tomography and Exact Norm-Preserving Geodesic Surgery in Distinction Observable Theory (DOT)*.

### References
1. Qwen Team. *Qwen3.5-9B Model Card and Weights* ([Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), Apache-2.0, Hugging Face, 2026).
2. Zhuk, I. M. *Distinction Observable Theory (DOT), Volumes I-II*. Zenodo Concept DOI: [10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643), 2026.
3. Zhuk, I. M. *Weight-Space Audit of MIT-p50c and DNA Weight Editing (SGNE-CC v1) on Qwen3.5-0.8B at a 32,768-Token Generation Limit*. Zenodo DOI: [10.5281/zenodo.24235218](https://doi.org/10.5281/zenodo.24235218), 2026.
4. Zhuk, I. M. *SGNE-CC v2: Editing 205 Weight Columns in DeepSeek-R1-Distill-Qwen-1.5B Improves Greedy Accuracy and Reduces Unfinished Responses*. Zenodo DOI: [10.5281/zenodo.24398165](https://doi.org/10.5281/zenodo.24398165), 2026.
5. Cassano, F. et al. *MultiPL-E: A Scalable and Extensible Approach to Benchmarking Neural Code Generation*. IEEE TSE, 2023. [DOI: 10.1109/TSE.2023.3267446](https://doi.org/10.1109/TSE.2023.3267446) · [arXiv:2208.08227](https://arxiv.org/abs/2208.08227).
6. Cobbe, K. et al. *Training Verifiers to Solve Math Word Problems (GSM8K)*. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168), 2021.
7. Clark, P. et al. *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge*. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457), 2018.
8. Pyatkin, V. et al. (AllenAI). *Generalizing Verifiable Instruction Following (IFBench)*. NeurIPS, [arXiv:2507.02833](https://arxiv.org/abs/2507.02833), 2025.
9. Bai, Y. et al. *LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-Context Multitasks*. [arXiv:2412.15204](https://arxiv.org/abs/2412.15204), 2024.
