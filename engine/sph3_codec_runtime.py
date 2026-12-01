#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sph3_codec_runtime.py
================================================================================
Standalone clean-room reader, inspector, dequantizer, and FWHT-64 math module
for Cuckoo v1 `.sph` containers (`SPH_V3`, magic `SPH3V30\0`,
`quant_mode = S63_FP16`, `scale_group = 64`, `FP16` scales).

Zero converter/packer logic and zero weight-surgery logic are included here.

Usage:
  python3 engine/sph3_codec_runtime.py --self-test
  python3 engine/sph3_codec_runtime.py --inspect /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph
================================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

SPH3_MAGIC = b"SPH3V30\0"
HEADER_VERSION = 3

N_LAYERS = 32
D_MODEL = 4096
D_FFN = 12288
VOCAB_SIZE = 248320
FULL_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31}
N_ATTN_HEADS = 16
N_KV_HEADS = 4
ATTN_HD = 256
ROTARY_DIM = 64
ROPE_THETA = 10_000_000.0
ATTN_SCALE = 1.0 / math.sqrt(ATTN_HD)
RMS_EPS = 1e-6
DN_KEY_HEADS = 16
DN_VAL_HEADS = 32
DN_HD = 128
DN_Q_SCALE = 1.0 / math.sqrt(DN_HD)
EOS_IDS = {248044, 248046}
THINK_CLOSE_ID = 248069

S63_POS_LUT = np.array(
    [0.04814, 0.14543, 0.24589, 0.35224, 0.46844, 0.60124, 0.76462, 1.00000],
    dtype=np.float32,
)
S63_LUT16 = np.concatenate([-S63_POS_LUT[::-1], S63_POS_LUT]).astype(np.float32)


def make_fwht64_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]]) / math.sqrt(2.0)
    return np.ascontiguousarray(h, dtype=np.float32)


def make_fwht64_matrix(device: Any, dtype: Any):
    import torch
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device)
    for _ in range(5):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device))
    return (h / 8.0).to(dtype)


def fwht64_last_dim(x: Any, H64: Any):
    import torch
    orig = x.shape
    return torch.matmul(x.reshape(-1, 64), H64.to(x.dtype)).reshape(orig)


def rms_norm_fp32(x: Any, w_eff_fp32: Any, eps: float = RMS_EPS):
    """Exact FP32 RMSNorm returning the input tensor dtype."""
    import torch
    orig_dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps) * w_eff_fp32
    return y.to(orig_dtype)


def apply_partial_neox_rope_4d(x: Any, cos: Any, sin: Any):
    """Apply partial NeoX RoPE on channels [0:64]; leave [64:256] unchanged."""
    import torch
    xr = x[..., :ROTARY_DIM]
    xn = x[..., ROTARY_DIM:]
    half = ROTARY_DIM // 2
    x1 = xr[..., :half]
    x2 = xr[..., half:]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    return torch.cat([rot, xn], dim=-1)


def dequantize_sph3_s63_np(
    u4_bytes: bytes | np.ndarray,
    sc_fp16: bytes | np.ndarray,
    rows: int,
    cols: int,
    scale_group: int = 64,
    lut16: np.ndarray = S63_LUT16,
) -> np.ndarray:
    """Reference CPU dequantizer for SPH_V3 S63_FP16 tensors (in Hadamard space)."""
    u = np.frombuffer(u4_bytes, dtype=np.uint8) if isinstance(u4_bytes, (bytes, bytearray, memoryview)) else u4_bytes
    u = u.reshape(rows, cols // 2)
    lo = u & 0x0F
    hi = (u >> 4) & 0x0F
    nib = np.empty((rows, cols), dtype=np.uint8)
    nib[:, 0::2] = lo
    nib[:, 1::2] = hi
    sc = np.frombuffer(sc_fp16, dtype=np.float16) if isinstance(sc_fp16, (bytes, bytearray, memoryview)) else sc_fp16
    sc_f32 = sc.astype(np.float32).reshape(rows, cols // scale_group, 1)
    vals = lut16[nib].reshape(rows, cols // scale_group, scale_group) * sc_f32
    return vals.reshape(rows, cols)


def deltanet_prefill_sequential_ref(q, k, v, g_log, beta, S_init=None):
    import torch
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    S = torch.zeros((B, H, Dk, Dv), dtype=torch.float32, device=q.device) if S_init is None else S_init.clone()
    outs = torch.empty((B, T, H, Dv), dtype=torch.float32, device=q.device)
    for t in range(T):
        dec = torch.exp(g_log[:, t, :]).unsqueeze(-1).unsqueeze(-1)
        S = S * dec
        kt = k[:, t, :, :]
        vt = v[:, t, :, :]
        bt = beta[:, t, :].unsqueeze(-1)
        kv_mem = torch.einsum("bhk,bhkv->bhv", kt, S)
        delta = (vt - kv_mem) * bt
        S = S + torch.einsum("bhk,bhv->bhkv", kt, delta)
        outs[:, t, :, :] = torch.einsum("bhk,bhkv->bhv", q[:, t, :, :], S)
    return outs, S


def deltanet_prefill_chunkwise(q, k, v, g_log, beta, S_init=None, chunk_size: int = 64):
    import torch
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    S = torch.zeros((B, H, Dk, Dv), dtype=torch.float32, device=q.device) if S_init is None else S_init.clone()
    if T <= 8:
        return deltanet_prefill_sequential_ref(q, k, v, g_log, beta, S_init=S)
    outs = torch.empty((B, T, H, Dv), dtype=torch.float32, device=q.device)
    q_h, k_h, v_h = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    g_h, b_h = g_log.transpose(1, 2), beta.transpose(1, 2)
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        qc, kc, vc = q_h[:, :, start:end, :], k_h[:, :, start:end, :], v_h[:, :, start:end, :]
        gc, bc = g_h[:, :, start:end], b_h[:, :, start:end]
        L = torch.cumsum(gc, dim=-1)
        idx = torch.arange(C, device=q.device)
        tril_mask = idx[:, None] >= idx[None, :]
        strict_tril = idx[:, None] > idx[None, :]
        diff = L.unsqueeze(-1) - L.unsqueeze(-2)
        gamma = torch.where(tril_mask, torch.exp(torch.where(tril_mask, diff, torch.zeros_like(diff))), torch.zeros_like(diff))
        kk = torch.matmul(kc, kc.transpose(-1, -2))
        A = torch.where(strict_tril, bc.unsqueeze(-1) * gamma * kk, torch.zeros_like(kk))
        M = torch.eye(C, dtype=torch.float32, device=q.device).view(1, 1, C, C) + A
        exp_L = torch.exp(L)
        U = torch.linalg.solve_triangular(M, vc * bc.unsqueeze(-1), upper=False, unitriangular=True)
        W = torch.linalg.solve_triangular(M, kc * (bc * exp_L).unsqueeze(-1), upper=False, unitriangular=True)
        delta_c = U - torch.matmul(W, S)
        qk = torch.matmul(qc, kc.transpose(-1, -2)) * gamma
        out_c = torch.matmul(qc * exp_L.unsqueeze(-1), S) + torch.matmul(qk, delta_c)
        outs[:, start:end] = out_c.transpose(1, 2)
        L_last = L[:, :, -1:]
        exp_rem = torch.exp(L_last - L)
        S = S * torch.exp(L_last).unsqueeze(-1) + torch.matmul((kc * exp_rem.unsqueeze(-1)).transpose(-1, -2), delta_c)
    return outs, S


def deltanet_decode_step(S, q, k, v, dec, beta):
    import torch
    S_dec = S * dec[:, :, None, None]
    kv_mem = torch.einsum("bhk,bhkv->bhv", k, S_dec)
    delta = (v - kv_mem) * beta[:, :, None]
    S_next = S_dec + torch.einsum("bhk,bhv->bhkv", k, delta)
    out = torch.einsum("bhk,bhkv->bhv", q, S_next)
    return S_next, out


def inspect_sph_container(sph_path: Path) -> dict[str, Any]:
    with sph_path.open("rb") as f:
        magic, ver, hdr_len = struct.unpack("<8sII", f.read(16))
        assert magic == SPH3_MAGIC and ver == 3, f"Unsupported SPH container: magic={magic!r} ver={ver}"
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    toc = hdr.get("toc", [])
    counts: dict[str, int] = {}
    for e in toc:
        counts[e["fmt"]] = counts.get(e["fmt"], 0) + 1
    info = {
        "file": sph_path.name,
        "format": hdr.get("format"),
        "quant_mode": hdr.get("quant_mode"),
        "scale_dtype": hdr.get("scale_dtype"),
        "scale_group": hdr.get("scale_group"),
        "release_name": hdr.get("release_name", ""),
        "total_bytes": sph_path.stat().st_size,
        "total_gib": round(sph_path.stat().st_size / (1024**3), 4),
        "header_bytes": hdr_len,
        "data_base_offset": 16 + hdr_len,
        "alignment_mod64": (16 + hdr_len) % 64,
        "tensor_count": len(toc),
        "tensors_by_format": counts,
        "lut16_len": len(hdr.get("lut16", [])),
    }
    print(json.dumps(info, indent=2))
    return info


def self_test() -> None:
    H64 = make_fwht64_np()
    err_orth = float(np.max(np.abs(H64 @ H64 - np.eye(64, dtype=np.float32))))
    assert err_orth < 1e-6, f"FWHT-64 orthogonality error: {err_orth}"
    # Verify exact S63_FP16 symmetry and round-trip dequantization
    assert abs(float(S63_LUT16[0] + S63_LUT16[-1])) < 1e-7
    assert abs(float(S63_LUT16[7] + S63_LUT16[8])) < 1e-7
    nib_test = np.arange(64, dtype=np.uint8) % 16
    packed = (nib_test[0::2] | (nib_test[1::2] << 4)).astype(np.uint8)
    sc = np.array([2.0], dtype=np.float16)
    deq = dequantize_sph3_s63_np(packed, sc, 1, 64, 64, S63_LUT16)
    expected = S63_LUT16[nib_test] * 2.0
    err_deq = float(np.max(np.abs(deq[0] - expected)))
    assert err_deq < 1e-6, f"S63 dequant error: {err_deq}"
    print(f"[SELF-TEST PASS] FWHT-64 err={err_orth:.2e} | S63_FP16 LUT16 symmetry & dequant err={err_deq:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Cuckoo v1 SPH3V30 (S63_FP16) container inspector & self-test")
    ap.add_argument("--self-test", action="store_true", help="Run FWHT-64 and S63_FP16 dequantizer self-test")
    ap.add_argument("--inspect", type=Path, default=None, help="Inspect header and TOC of a .sph v3 file")
    args = ap.parse_args()
    if args.inspect is not None:
        inspect_sph_container(args.inspect)
    else:
        self_test()


if __name__ == "__main__":
    main()
