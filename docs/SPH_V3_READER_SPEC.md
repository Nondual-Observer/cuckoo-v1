# `SPH_V3` (`S63_FP16`) Binary Container Reader Specification

**Container Format:** `SPH_V3` (8-byte magic `SPH3V30\0`, header version `3`)  
**Quantization Mode:** `S63_FP16` (16-level symmetric spherical lookup table on $S^{63}$, `scale_group = 64`, `float16` group scales)  
**Target Release:** `Cuckoo v1` (`Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph`, `4,782,276,416` bytes = `4.4538 GiB`, `SHA-256: 52d1e1597599012f7d651bb82e49bd09baa6224faaf70f850a564725da4eefba`)  
**MTP Accelerator:** `Qwen35_9B_v31_MTP_S63_FP16.sph` (`129,324,416` bytes = `123.33 MiB`, `SHA-256: 3c60a7961eb134feee1cb7b7d46a1f5c2053653135ca3be1c2ca25916a6d6994`)

> **Scope note:** This document specifies the binary container layout and exact dequantization math required to load and execute `Cuckoo v1` in any inference runtime (`MLX`, `CUDA`, `C++`, `Rust`, `llama.cpp`). The data-free quantization algorithm and spherical weight-editing theory are published separately in Papers 2 and 3.

---

## 1. Binary File Framing

Every `.sph` v3 file starts with a fixed 16-byte prefix followed by a UTF-8 JSON header padded so `(16 + hdr_len) % 64 == 0`:

| Offset | Size | Type | Value / Description |
| :--- | :---: | :--- | :--- |
| `0` | `8 B` | `bytes` | Exact ASCII magic `b"SPH3V30\x00"` |
| `8` | `4 B` | `uint32 LE` | Container version (`3`) |
| `12` | `4 B` | `uint32 LE` | JSON header length `hdr_len` in bytes (`(16 + hdr_len) % 64 == 0`) |
| `16` | `hdr_len` | `UTF-8 JSON` | Header dictionary (`format`, `quant_mode`, `lut16`, `scale_dtype`, `scale_group`, `toc`) |
| `16 + hdr_len` | payload | raw bytes | Concatenated 64-byte-aligned tensor buffers referenced by relative offsets in `toc` |

## 2. Quantized Tensor Representation (`sph3_u4_fp16`)

Each quantized 2D weight matrix of stored shape `[R, C]` (where `C % 64 == 0`) is stored in two contiguous slices relative to `data_base = 16 + hdr_len`:

1. **Packed 4-bit nibble payload (`off_w`, `len_w = R * C / 2` bytes):**
   Two 4-bit indices per byte (`uint8`): even column `2k` in low nibble `b & 0x0F`, odd column `2k + 1` in high nibble `(b >> 4) & 0x0F`.
2. **Per-group `float16` scales (`off_sc`, `len_sc = R * (C / 64) * 2` bytes):**
   One IEEE-754 `float16` scale factor $\gamma_{r, g}$ per 64-element block (`scale_group = 64`).

### Exact `S63_FP16` 16-Level Symmetric Spherical Lookup Table (`lut16`)

All 16 symmetric reconstruction levels are embedded directly in the JSON header under `"lut16"`:

```text
idx  0..7 : [-1.00000, -0.76462, -0.60124, -0.46844, -0.35224, -0.24589, -0.14543, -0.04814]
idx  8..15: [+0.04814, +0.14543, +0.24589, +0.35224, +0.46844, +0.60124, +0.76462, +1.00000]
```

Dequantization in the rotated Hadamard basis for row $r$ and column $c = 64 g + m$ ($0 \le m < 64$):
$$\widehat{W}_{\text{rot}}[r, 64g + m] = \gamma_{r, g} \cdot \mathrm{lut16}[n_{r, 64g + m}].$$

## 3. Orthogonal `FWHT-64` Axis Convention

Let $H_{64} \in \mathbb{R}^{64 \times 64}$ be the orthonormal symmetric Walsh-Hadamard matrix ($H_{64} = H_{64}^\top = H_{64}^{-1}$). Each quantized tensor records `"fwht_axis"` in its TOC entry:

- **`fwht_axis == 1`** (all input projections `wqkv`, `wz`, `wout`, `wq`, `wk`, `wv`, `wo`, `wg`, `wu`, `embed_tokens`, `lm_head`):
  Stored as `W_rot = W @ H_64`. At inference time, transform the input activation vector once (`x_rot = x @ H_64`) and compute `y = x_rot @ W_rot^T` without transforming weights.
- **`fwht_axis == 0`** (`L*.wd` = SwiGLU `mlp.down_proj`, stored transposed as `[12288, 4096]`):
  Stored with `H_64` applied along the model output dimension `4096`, preserving each of the `12,288` SwiGLU neurons as an independently addressable 4,096-element row. At inference time, accumulate `y_rot = c @ W_wd_rot` and apply one inverse `FWHT-64` to the output vector (`y = y_rot @ H_64`).

## 4. Lossless `FP32` Recurrent Valves and Normalizations (`raw_fp32`)

All `RMSNorm` vectors (`in_ln`, `po_ln`, `qn`, `kn`, `la_n`, `final_ln`) and all `GatedDeltaNet` recurrent gate projections and dynamics parameters (`wa`, `wb`, `conv_w`, `A_log`, `dt_bias`) across all 24 linear-attention layers are stored uncompressed in `raw_fp32` to prevent recurrent state drift over long contexts up to `262,144` tokens.

## 5. Minimal Reference Reader Check

Run the bundled standalone inspector and self-test against the locked `.sph` weights:

```bash
python3 engine/sph3_codec_runtime.py --self-test
python3 engine/sph3_codec_runtime.py --inspect /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph
```
