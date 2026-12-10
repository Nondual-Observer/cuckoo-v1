# Cuckoo v1 4-Bit Build of Qwen3.5-9B

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Release Date:** December 1, 2026  
**DOI (Zenodo):** [10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353) (v1.0: [10.5281/zenodo.24706354](https://doi.org/10.5281/zenodo.24706354))  
**Document:** Paper 1 of the Cuckoo v1 series (architecture, runtime budget, and benchmark audit)  
**Russian Version:** [ARTICLE_RU.md](ARTICLE_RU.md) · **GitHub:** [Nondual-Observer/cuckoo-v1](https://github.com/Nondual-Observer/cuckoo-v1) · **Hugging Face:** [Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo)  
**Theoretical Basis (DOT):** *Distinction Observable Theory (DOT)* ([DOTheory](https://github.com/Nondual-Observer/DOTheory) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))

---

## Abstract

Compressing a hybrid reasoning model such as Qwen3.5-9B to 4 bits destabilizes the transition out of internal reasoning. Rounding noise triggers repetitive self-checking until the token cap cuts the trace off, while even the 16-bit original forces users to switch between a harsh repetition penalty for math and zero penalty for code.

Cuckoo v1 repairs reasoning closure directly inside a 4.45 GB (27% of 16-bit) weight file without calibration texts, retraining, or banned-word filters. Normalization layers and recurrent memory gates stay in FP32, an optional 123 MB Multi-Token Prediction (MTP) module is preserved, and 114 exact norm-preserving rotations are applied inside layers 28 to 31 while layers 0 to 27 remain unchanged. Across five public benchmarks in one unified decoding mode, Cuckoo v1 outperforms the 4-bit baseline, matches or exceeds 16-bit at 8K and 32K (89.4% vs. 87.7% across 530 unified 32K tasks), reaches 41 tok/s plain and 61 tok/s with MTP on Apple M1 Max (3.8x over 16-bit), and passes all 260K context checks in 13 GB VRAM (plus <= 5.0 GiB CUDA v2 low-VRAM execution). Open weights, engine code, and raw traces are stored locally for [Nondual-Observer/cuckoo-v1](https://github.com/Nondual-Observer/cuckoo-v1) and [Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo).

---

## 1. Introduction

Reasoning models draft an internal chain inside `<think>...</think>` tags before writing a final answer. In 16-bit precision, Qwen3.5-9B (24 GatedDeltaNet recurrent layers and 8 full-attention layers, 8.95B parameters, 262K native context) completes both stages reliably, yet its official model card splits decoding into two incompatible profiles: presence penalty 1.5 at temperature 1 for math, science, and instructions to suppress repetition, and presence penalty 0 at temperature 0.6 for code so repeated identifiers and syntax remain intact.

Standard blockwise 4-bit quantization degrades reasoning termination further. Rounding noise perturbs the upper-layer closure signal, causing models to stall in repetitive checks even after finding a valid answer. Conventional 4-bit converters also quantize recurrent decay gates, accumulating drift over 32K to 260K inputs, and discard the built-in 243M-parameter MTP head.

Earlier releases on Qwen3.5-0.8B (SGNE-CC v1, [DOI: 10.5281/zenodo.24235218](https://doi.org/10.5281/zenodo.24235218)) and DeepSeek-R1-Distill-Qwen-1.5B (SGNE-CC v2, [DOI: 10.5281/zenodo.24398165](https://doi.org/10.5281/zenodo.24398165)) traced self-checking loops to localized units in the feed-forward output projection and suppressed them with norm-preserving weight edits. Cuckoo v1 applies that principle to a 9B hybrid 4-bit build to test one central claim: keeping hidden neurons addressable inside a data-free 4-bit container and repairing closure inside the top four layers restores 16-bit quality across 8K, 32K, and 260K under a single decoding mode.

This report documents the locked release, memory and cache footprint, speed measurements, and raw-trace benchmark audit across five public suites plus LongBench v2. The mathematical derivation of the spherical quantization format and the whole-network weight tomography appear separately in Papers 2 and 3.

---

## 2. Architecture

Cuckoo v1 addresses four failure modes at once: monolithic 4-bit blocks, long-context memory drift, unstable reasoning closure, and memory-bound single-stream decoding. The layout follows Distinction Observable Theory ([DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)), separating direction from scale and preserving neuron identity under orthogonal rotation; binary details are documented in the [container specification](../docs/SPH_V3_READER_SPEC.md).

![Cuckoo v1 Model Specifications (EN)](../cards/card_cuckoo_v1_01_specs_3way_en.png)

*Figure 1. Fourfold compression without sacrificing speed, context length, or decoding simplicity: Cuckoo v1 occupies 27% of 16-bit storage, keeps the built-in MTP accelerator discarded by typical 4-bit conversions, and runs in one shared profile where the base model needs two.*

1. **Data-free spherical 4-bit packing with neuron isolation.** Linear weight matrices pass through an orthogonal Hadamard transform and quantize onto a symmetric 16-level spherical grid using zero calibration texts, avoiding dataset bias or benchmark overfitting. On the feed-forward output projection, the transform runs along the output axis, keeping every hidden neuron isolated in its own packed row so targeted edits cause zero cascade drift elsewhere in the file.
2. **Uncompressed FP32 norms and recurrent memory valves.** Small rounding errors inside GatedDeltaNet decay gates accumulate over tens of thousands of tokens. Storing all normalization vectors and recurrent valves in full FP32 adds negligible overhead and preserves state fidelity up to 262K tokens.
3. **Localized norm-preserving rotations in layers 28 to 31.** We apply 114 exact geodesic rotations in the top four feed-forward output projections (28 in layer 28, 21 in layer 29, 26 in layer 30, 39 in layer 31) without retraining or banned-word filters. Every edited row preserves its exact Euclidean length, layers 0 to 27 stay byte-identical to the unedited quantized base, and attention weights, recurrent gates, and embeddings remain untouched. Binary checks verify norm conservation on all edited rows after packing.
4. **Zero-unpack GPU kernels and preserved MTP accelerator.** Single-stream generation on local GPUs is limited by memory bandwidth. Custom Metal and CUDA kernels multiply activations directly against packed 4-bit weights in Hadamard space without materializing 17 GB matrices, while the quantized MTP module predicts multiple tokens ahead to retain speculative speedup.

### 2.1. Unified Decoding Mode

The base 16-bit Qwen3.5-9B requires two conflicting profiles because repetition control lives strictly in the sampler. Math and instruction benchmarks use presence penalty 1.5 (temperature 1) to break loops, whereas programming must set presence penalty to 0 (temperature 0.6) because a high penalty suppresses repeated variable names, brackets, keywords, and types. Any mixed session combining code, math, and instructions forces a trade-off between broken syntax and repetitive loops.

Moving primary loop suppression from the sampler into layers 28 to 31 resolves that conflict. Because the weight rotations stabilize reasoning closure on their own, the extreme 1.5 penalty is no longer needed. One moderate profile (temperature 0.6, presence penalty 0.75) leaves code identifiers intact while keeping math, science, instructions, and long documents clean across 8K, 32K, and 260K.

| Property | Specification |
| :--- | :--- |
| Main weights | `Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph` (4.45 GB, 4,782,276,416 B) |
| Main SHA-256 | `52d1e1597599012f7d651bb82e49bd09baa6224faaf70f850a564725da4eefba` |
| MTP accelerator | `Qwen35_9B_v31_MTP_S63_FP16.sph` (123 MB, 129,324,416 B) |
| MTP SHA-256 | `3c60a7961eb134feee1cb7b7d46a1f5c2053653135ca3be1c2ca25916a6d6994` |
| Calibration data | 0 texts (data-free) |
| Unified decoding profile | thinking enabled, temperature 0.6, presence penalty 0.75, top-p 0.95, top-k 20, seed 42 |

---

## 3. Memory, Cache, and Speed

Single-stream decode speeds and memory footprints were measured on Apple Silicon M1 Max (32 GB unified memory; raw logs in [specs/](../specs/)).

| Metric (M1 Max, single stream) | 16-bit | 4-bit | Cuckoo v1 (no MTP) | **Cuckoo v1 (+MTP)** |
| :--- | :---: | :---: | :---: | :---: |
| Disk size | 17 GB | 5.2 to 6.6 GB | 4.45 GB (27%) | 4.57 GB (+123 MB) |
| Memory footprint (RAM) | 17 GB | 5.2 GB | 4.6 GB | 4.75 GB |
| Decode speed | 16 tok/s (1x) | 43 tok/s (2.6x) | 41 tok/s (2.5x) | **61 tok/s (3.8x)** |

Zero-unpack Metal kernels run single-stream decode at 41 tok/s (4.58 GB MLX active), and enabling the MTP module lifts speed by 49% (`91.5%` draft acceptance rate) to 61 tok/s (63 tok/s greedy, 43% faster than standard 4-bit) while multi-stream Metal batching reaches 364 tok/s at batch 4 and 570 tok/s at batch 6. Under `--low-vram-6gb` (`engine/cuda_v2/`), the exact same `.sph` weights fit within a hardware-capped `5.0 GiB` VRAM envelope on NVIDIA L4 (`4.34 GiB` reserved at 4K / `30.8 tok/s`; `4.80 GiB` at 32K / `25.6 tok/s`).

### 3.1. Context Cache up to 260K

On long prompts, total VRAM equals model weights plus context cache and runtime buffers. In Qwen3.5-9B, 24 of the 32 layers are GatedDeltaNet recurrent layers whose entire state takes a **fixed 50 MB in FP32** regardless of sequence length. Only the 8 full-attention layers allocate KV-cache at **32 KB per token in uncompressed FP16** (four times smaller than a pure 32-layer attention model, with zero lossy KV compression).

| Input context | Uncompressed FP16 KV-cache | Recurrent state (24 layers) | Cuckoo v1 peak VRAM (Tesla T4) | 16-bit total RAM |
| :--- | :---: | :---: | :---: | :---: |
| 32K tokens | 1 GB | 50 MB | **6.4 GB** | ~18 GB |
| 131K tokens | 4 GB | 50 MB | **9.6 GB** | ~21 GB |
| 260K tokens | 8 GB | 50 MB | **13 GB** | ~25 GB |

On a single NVIDIA Tesla T4 (16 GB VRAM; [260K trace log](../traces/CUCKOO_V1_LONG_CONTEXT_32K_131K_260K.json)), Cuckoo v1 passes all six multi-needle retrieval and arithmetic checks at 32K, 131K, and 260K at temperatures 0 and 0.6 with zero premature reasoning closures. The entire 260K window with uncompressed KV-cache fits on one 16 GB GPU or a 16 to 32 GB laptop, whereas 16-bit requires roughly 25 GB and cannot load its 17 GB weights into 16 GB VRAM.

---

## 4. 8K Code Evaluation

The MultiPL-E suite (48 paired tasks across Python, JavaScript, C++17, and Rust) uses an 8,192-token generation cap with external tools disabled. Hereafter, the 4-bit baseline refers to standard blockwise 4-bit quantization with group size 64. Both baselines run in their official Qwen3.5-9B profiles (zero presence penalty on code; temperature 1 and presence penalty 1.5 on math, science, and instructions), while Cuckoo v1 uses its single unified profile throughout. Unclosed `<think>` traces are scored strictly as 0 (only final stated answers after `</think>` receive credit). On every benchmark chart in Sections 4 and 5, the three bars show: (1) **Tokens**, clean average length of completed answers only (without mixing in tokens burned on cutoffs); (2) **Accuracy**, strict final-answer pass rate; and (3) **Cutoffs**, stacked into three mutually exclusive layers separated by white hairlines: solid bottom = **Healthy cut** (productive reasoning hitting the token cap), translucent middle = **Stall · no answer** (loop or generation breakdown before finding an answer), and hollow top frame = **Stall · has answer** (the correct answer or passing code already appears inside `<think>`, yet the model fails to close `</think>`).

![MultiPL-E Code 8K (EN)](../cards/card_cuckoo_v1_b01_code48_8k_en.png)

*Figure 2. Code exposes 4-bit closure collapse first: under the zero-penalty code profile, the 4-bit baseline loses 29% to cutoffs (including 10.4% where working code already sits inside `<think>`), whereas Cuckoo v1 closes all 48 tasks cleanly (0% across all three cutoff layers) in 3.5x fewer completed tokens and edges past 16-bit.*

Compiled tasks test weight-level anti-stall protection without sampler assistance. Under the zero-penalty code profile, 16-bit loses 6.3% to stalls (2.1% without answer, 4.2% with passing code already written inside `<think>`), while the 4-bit baseline loses 29.2% (12.5% healthy cuts, 6.2% stalls without answer, and 10.4% stalls with passing code) and inflates completed answers to 2.5k tokens. Because closure repair in Cuckoo v1 sits in layers 28 to 31, all 48 programs finish cleanly (38 pass live compilers) in 0.7k completed tokens with intact syntax and zero cutoffs.

---

## 5. Unified 32K Evaluation

To remove artificial 8K cap truncation on multi-step math and strict reasoning, all four remaining public benchmarks (530 tasks total) are evaluated uniformly at the full **32,768-token generation ceiling** across all three models (16-bit official profile, standard 4-bit official profile, and Cuckoo v1 unified profile). Pooled across all 530 tasks, Cuckoo v1 achieves **89.4% accuracy** (474 of 530), ahead of both 16-bit (87.7%) and 4-bit (88.9%), while cutting stalls without answer in half relative to 4-bit (**2.1% vs. 4.2%**).

![GSM8K-200 32K (EN)](../cards/card_cuckoo_v1_b01_gsm8k200_32k_en.png)

*Figure 3. Lifting the cap to 32K lets 4-bit finish its long GSM8K re-checking (97.0%, matching Cuckoo v1), yet Cuckoo v1 still saves 39% of generated length (2.2k vs. 3.6k tokens) and outperforms 16-bit (92.5%) by +4.5 points.*

On GSM8K-200 at 32K, matched item-for-item against public 16-bit traces on Hugging Face, expanding the window from 8K to 32K lets both 4-bit and Cuckoo v1 close all 200 items with 0% cutoffs at 97.0% accuracy (194 of 200 vs. 92.5% for 16-bit, which retains 1.0% cutoffs). The remaining gap is reasoning efficiency: standard 4-bit burns an average of 3.63k tokens per completed answer (16-bit takes 3.13k), whereas closure edits let Cuckoo v1 finish at the exact same 97.0% pass rate in **2.22k tokens** (39% shorter than 4-bit and 29% shorter than 16-bit).

![ARC-Challenge-200 32K (EN)](../cards/card_cuckoo_v1_b02_arc200_32k_en.png)

*Figure 4. Control against premature closure at 32K: on ARC-Challenge-200, Cuckoo v1 ties 4-bit accuracy (96.5%) with zero cutoffs and less than half the completed tokens (0.9k vs. 2.0k).*

ARC-Challenge-200 checks whether closure edits cut short reasoning too early. Even at 32K, the 4-bit baseline averages 1.95k completed tokens and still leaves one cutoff (0.5% healthy cap hit) for 96.5% accuracy (193 of 200). Cuckoo v1 achieves the exact same 96.5% (vs. 98.0% for 16-bit) with **zero cutoffs** and **0.91k completed tokens** (less than half of 4-bit and 32% shorter than 16-bit at 1.34k).

![AIME 2026 32K (EN)](../cards/card_cuckoo_v1_b03_aime2026_32k_en.png)

*Figure 5. Closure rotations preserve long olympiad proofs while suppressing 4-bit empty loops: on AIME 2026 at 32K, Cuckoo v1 hits 66.7% (ahead of 16-bit at 66.0% and 4-bit at 63.3%) with 0% empty loops vs. 6.7% in 4-bit.*

AIME 2026 tests whether weight rotations distinguish repetitive stalling from legitimate 20,000-token proofs. Against the public 480-rollout 16-bit benchmark (66.0% at 32K; MathArena 16-bit is 64%) and standard 4-bit (63.3%, 19 of 30, with 6.7% stalls without answer), Cuckoo v1 solves 20 of 30 problems (**66.7%**) at matching completed-answer length (21.6k tokens vs. 22.5k for 4-bit), and **every closed trace gives the exact right answer** (20 correct, zero errors). Total cutoffs are 33.3% (30.0% healthy proofs + 3.3% ready-answer stall, 0% empty loops) compared to 36.7% in 4-bit (30.0% healthy + 6.7% empty loops) and 32.9% in 16-bit (31.9% healthy + 1.0% ready-answer stall).

![AIME 2026 80K (EN)](../cards/card_cuckoo_v1_b05_aime2026_80k_en.png)

*Figure 5b. Raising the ceiling from 32K to Qwen3.5-9B's official 80K olympiad headroom separates Cuckoo v1 from standard 4-bit by +16.7 percentage points: 86.7% accuracy (26/30) vs. 70.0% in 4-bit (21/30) and 88.3% in 16-bit.*

At the full 80K ceiling (81,920 tokens), removing healthy 32K length limits exposes true quantization stability. Standard 4-bit only improves to 70.0% (21 of 30) because 13.3% of problems still enter loops (`10.0%` without answer, `3.3%` stalling after stating the answer, plus `3.3%` cap limit; 29.4k completed tokens). Cuckoo v1 eliminates healthy cap cutoffs (`0%`), cuts total cutoffs to 6.7%, shortens completed proofs to 27.8k tokens, and reaches **86.7%** (26 of 30), within 1.7 points of 16-bit (88.3% across 480 rollouts, 29.7k completed tokens, 3.5% healthy cutoffs).

![AllenAI IFBench 32K (EN)](../cards/card_cuckoo_v1_b04_ifbench_32k_en.png)

*Figure 6. Strict character and formatting puzzles at 32K separate weight repair from raw 4-bit quantization: Cuckoo v1 leads both 16-bit (64.0%) and 4-bit (65.0%) at 67.0% accuracy while cutting completed length to 5.4k tokens and cutting loops in half vs. 4-bit (11% vs. 20%).*

AllenAI IFBench combines strict character, word, syllable, and formatting counts without external code execution. Graded uniformly at 32K on the paired 100 prompts, Cuckoo v1 reaches **67.0% strict accuracy** (68.0% loose), ahead of both 4-bit (65.0% strict, 67.0% loose) and 16-bit (64.0% strict, 67.0% loose). Meanwhile Cuckoo v1 cuts completed-answer length to **5.36k tokens** (vs. 7.14k for 16-bit and 7.03k for 4-bit) and cuts total cutoffs to **12.0%** (1.0% healthy, 11.0% stall without answer) compared to **22.0%** in standard 4-bit (2.0% healthy, **20.0% stall without answer**) and 15.0% in 16-bit (5.0% healthy, 10.0% stall without answer). On the full 300-prompt suite, Cuckoo v1 scores 63% strict and 65% loose (63% strict / 66% loose on the 288 exact strict-reference prompts).

Against 16-bit, which applies double the presence penalty (1.5 vs. 0.75), raw loop count sits at 11 vs. 10 (and nearly halves the 20 loops of standard 4-bit under that same 1.5 penalty). Within our 0.75 profile, moving from an intermediate partial-edit checkpoint (18 loops, 20% cutoffs) to the final build reduced loops by 39%. Ten of the 11 Cuckoo v1 loops occur on calculator-free character and syllable puzzles, including three **after `</think>` has closed** inside the final answer stream, marking a concrete target for future work.

---

## 6. LongBench v2

To test comprehension on real multi-document prose beyond synthetic needle probes, we evaluated all **100 documents** of LongBench v2 spanning 24K to 194K input tokens (median 100K) at a 32K generation cap with exact FlashAttention-2. Cuckoo v1 completes all 100 tasks at **65.0% accuracy** (65 of 100, compared to 55% reported on the official 16-bit card) with **3.0% total cutoffs** (1.0% loop, 2.0% healthy cap limit) and 4.3k mean completed output tokens (4,343 tokens).

---

## 7. Limitations and Conclusion

Three boundaries apply to these results. First, all Cuckoo v1 runs use a single sampling seed (seed 42), so 1-to-2-item differences on small suites (AIME 2026 with 30 items, MultiPL-E with 48) sit within normal single-run variance. Second, without external code execution, both 16-bit (10% loops) and Cuckoo v1 (11% loops on paired IFBench) still stall on strict character puzzles, including 3 post-`</think>` loops outside our edited circuit. Third, two common benchmarks were excluded: HumanEval-164 (87%, zero loops) is an older 2021 set near ceiling with no public 16-bit Qwen3.5-9B traces, and MMLU-Pro-140 (65% at 8K, zero loops) had public 16-bit traces that invoked external Python on 83 of 140 items, breaking tool-free parity. Every file, trace, chart, and SHA-256 digest in [Nondual-Observer/cuckoo-v1](https://github.com/Nondual-Observer/cuckoo-v1) can be verified offline with `python3 verification/verify_repo_integrity.py`.

Cuckoo v1 pairs a data-free spherical 4-bit layout with neuron isolation, FP32 recurrent memory gates, a preserved MTP accelerator, and norm-preserving rotations in the top four layers. The resulting quarter-size model outperforms both 16-bit (87.7%) and standard 4-bit (88.9%) across 530 unified 32K tasks (89.4%), runs 3.8x faster with MTP on Apple M1 Max (61 tok/s, or <= 5.0 GiB CUDA v2 VRAM on L4), fits 260K context with uncompressed FP16 KV-cache into 13 GB VRAM, achieves 65.0% on full 100-document LongBench v2, and runs every domain under one unified profile. The mathematical derivation of the quantization format and MTP kernels will appear in Paper 2, and whole-network weight tomography and geodesic surgery in Paper 3:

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
