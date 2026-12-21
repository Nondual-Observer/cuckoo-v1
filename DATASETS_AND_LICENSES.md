# Datasets, Base Model, and Licensing

## License Scope (Cuckoo Non-Commercial Research License v1.0)
The [Cuckoo Non-Commercial Research License v1.0](LICENSE) applies to all original code (`include/sph/`, `python/`, `verification/`, `bf16_patch/`), documentation and Paper 1 (`README*.md`, `article/`, `docs/`), visualization cards (`cards/`), and generated model output traces (`traces/`) produced by the author (**No patent license is granted for commercial use.**).

## Base Model
- **Model:** [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) by the Qwen Team (Alibaba Cloud), licensed under **Apache-2.0**. Raw 16-bit weights are not redistributed here; the quantized Cuckoo v1 weights are hosted on Hugging Face.

## Benchmark Datasets Included in datasets/

| File | Benchmark | N | Upstream Source | Upstream License |
| :--- | :--- | :---: | :--- | :--- |
| `datasets/CODE_CHECK_48.jsonl` | **MultiPL-E Code 4-lang** (Python, JS, C++17, Rust) | 48 | nuprl/MultiPL-E | MIT / BSD-3-Clause |
| `datasets/GSM8K_200.jsonl` | **GSM8K-200** (stratified seed 42) | 200 | openai/grade-school-math (paired with public 16-bit traces) | MIT License |
| `datasets/ARC_200.jsonl` | **ARC-Challenge-200** (stratified seed 42) | 200 | allenai/ai2_arc (paired with public 16-bit traces) | CC BY-SA 4.0 |
| `datasets/AIME_2026_30.jsonl` | **AIME 2026** (Exam I + II) | 30 | Public AIME 2026 competition statements (paired with 480 public 16-bit rollouts) | Public contest statements |
| `datasets/IFBENCH_100.jsonl` | **AllenAI IFBench-100** (paired subset) | 100 | allenai/IFBench | Apache-2.0 / ODC-BY |
| `datasets/IFBENCH_300_IDS_MANIFEST.json` | **AllenAI IFBench Full (300 prompts)** | 300 | allenai/IFBench (IDs and SHA-256 prompt digests) | Apache-2.0 / ODC-BY |

See [licenses/UPSTREAM_NOTICES.md](licenses/UPSTREAM_NOTICES.md) for upstream attribution details.
