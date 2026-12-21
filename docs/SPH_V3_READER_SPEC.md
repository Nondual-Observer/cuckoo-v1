# Binary Container Reader Specification (SPH4F64 Wave 1 and Archived SPH_V3)

**Wave 1 Unified Container:** `SPH4F64` v4 (`qwen35-9b-cuckoo-v4-sgne-s4.sph`, 6.97 GB / 6,967,843,200 bytes, SHA-256 `fd62fdb9a56fe12f920bc87ef3383c351bc4ac29c385710ff52e9db3460691f6`, 442 tensors including the embedded 15-tensor MTP module and D-15 execution passport with unbounded penalty window).  
**Archived v1.0 Container (Zenodo DOI 10.5281/zenodo.24706353):** `SPH_V3` (`Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph`, 4.45 GB / 4,782,276,416 bytes, SHA-256 `52d1e1597599012f7d651bb82e49bd09baa6224faaf70f850a564725da4eefba`) paired with `Qwen35_9B_v31_MTP_S63_FP16.sph` (123 MB / 129,324,416 bytes, SHA-256 `3c60a7961eb134feee1cb7b7d46a1f5c2053653135ca3be1c2ca25916a6d6994`).

> **Scope note:** This document specifies the binary container framing and exact dequantization math for the archived `SPH_V3` (`S63_FP16`) release and points to the frozen C11 ABI headers in [include/sph/sph_format.h](../include/sph/sph_format.h) and [include/sph/sph_runtime.h](../include/sph/sph_runtime.h) for the unified `SPH4F64` v4 runtime (`cuckoo_llm` and `libsph_shared`). The data-free quantization derivation and spherical weight-editing theory are published separately in Papers 2 and 3.

---

## 1. Binary File Framing (`SPH_V3` and `SPH4F64`)

Every archived `.sph` v3 file starts with a fixed 16-byte prefix followed by a UTF-8 JSON header padded so `(16 + hdr_len) % 64 == 0`:

| Offset | Size (bytes) | Type | Value / Description |
| :--- | :---: | :--- | :--- |
| 0 | 8 | bytes | Exact ASCII magic `b"SPH3V30\x00"` (Wave 1 unified files use 64-byte-aligned `SPH4F64` framing defined in `include/sph/sph_format.h`) |
| 8 | 4 | uint32 LE | Container version (3 for `SPH_V3`, 4 for `SPH4F64`) |
| 12 | 4 | uint32 LE | JSON header length `hdr_len` in bytes (`(16 + hdr_len) % 64 == 0`) |
| 16 | `hdr_len` | UTF-8 JSON | Header dictionary (`format`, `quant_mode`, `lut16`, `scale_dtype`, `scale_group`, `toc`, plus `generation_passport` in `SPH4F64`) |
| `16 + hdr_len` | payload | raw bytes | Concatenated 64-byte-aligned tensor buffers referenced by relative offsets in `toc` |

## 2. Quantized Tensor Representation (`sph3_u4_fp16`)

Each quantized 2D weight matrix of stored shape `[R, C]` (where `C % 64 == 0`) is stored in two contiguous slices relative to `data_base = 16 + hdr_len`:

1. **Packed 4-bit nibble payload (`off_w`, `len_w = R * C / 2` bytes):**
   Two 4-bit indices per byte (`uint8`): even column `2k` in low nibble `b & 0x0F`, odd column `2k + 1` in high nibble `(b >> 4) & 0x0F`.
2. **Per-group FP16 scales (`off_sc`, `len_sc = R * (C / 64) * 2` bytes):**
   One IEEE-754 half-precision scale factor $\gamma_{r, g}$ per 64-element block (`scale_group = 64`).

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
  Stored with `H_64` applied along the model output dimension 4,096, preserving each of the 12,288 SwiGLU neurons as an independently addressable 4,096-element row. At inference time, accumulate `y_rot = c @ W_wd_rot` and apply one inverse `FWHT-64` to the output vector (`y = y_rot @ H_64`).

## 4. Lossless FP32 Recurrent Valves and Normalizations (`raw_fp32`)

All RMSNorm vectors (`in_ln`, `po_ln`, `qn`, `kn`, `la_n`, `final_ln`) and all GatedDeltaNet recurrent gate projections and dynamics parameters (`wa`, `wb`, `conv_w`, `A_log`, `dt_bias`) across all 24 linear-attention layers are stored uncompressed in `raw_fp32` to prevent recurrent state drift over long contexts up to 262,144 tokens.

## 5. Frozen C11 ABI and Prebuilt Runtime Verification

Verify the frozen C11 ABI constants offline and run the prebuilt `cuckoo_llm` binary against the Wave 1 container:

```bash
python3 -O python/cuckoo_engine.py --verify-abi-headers include/sph/sph_format.h
./cuckoo-engine-bin-macos-arm64-metal/bin/cuckoo_llm \
  --model /path/to/qwen35-9b-cuckoo-v4-sgne-s4.sph \
  --tokenizer /path/to/tokenizer.json \
  --backend auto --mtp auto --prompt "Prove that there are infinitely many prime numbers."
```
