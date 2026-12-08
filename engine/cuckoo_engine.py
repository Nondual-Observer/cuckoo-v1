#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cuckoo_engine.py
================================================================================
Clean-Room Zero-Unpack Inference Engine for Cuckoo v1 (Qwen/Qwen3.5-9B,
4.45 GB) across Apple Silicon (Metal / MLX) and NVIDIA GPUs
(CUDA C++ LUT16 + CUDA Graph).

Unified Cuckoo v1 operating mode (all domains):
  temperature = 0.6, presence_penalty = 0.75, top_p = 0.95, top_k = 20

Quickstart:
  python3 engine/cuckoo_engine.py \
    --sph /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \
    --tokenizer /path/to/tokenizer.json \
    --prompt "Write a thread-safe LRU cache in Rust with O(1) get and put."
================================================================================
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent

N_LAYERS = 32
D_MODEL = 4096
D_FFN = 12288
VOCAB_SIZE = 248320
FULL_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31}
N_ATTN_HEADS = 16
N_KV_HEADS = 4
ATTN_HD = 256
ROTARY_DIM = 64
ROPE_BASE = 10_000_000.0
ATTN_SCALE = 1.0 / math.sqrt(ATTN_HD)
RMS_EPS = 1e-6
DN_KEY_HEADS = 16
DN_VAL_HEADS = 32
DN_HD = 128
DN_Q_SCALE = 1.0 / math.sqrt(DN_HD)
STOP_IDS = {248044, 248046}
THINK_CLOSE_ID = 248069


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_h64_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]]) / math.sqrt(2.0)
    return np.ascontiguousarray(h, dtype=np.float32)


def sample_token_from_logits_np(
    logits_1d: np.ndarray,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    seen_ids: set[int] | None = None,
    rng: np.random.Generator | None = None,
    return_probs: bool = False,
) -> tuple[int, np.ndarray | None]:
    """
    Exact Qwen3.5 sampling operator in FP32/FP64:
      1. Optional `presence_penalty` subtracted once per unique generated token in `seen_ids`.
      2. If `temperature <= 0`: deterministic `argmax` (degenerate one-hot if `return_probs`).
      3. Otherwise: `logits / T` -> `top_k` filter -> `top_p` nucleus filter -> normalized `probs`.
    """
    lg = np.array(logits_1d, dtype=np.float32, copy=True)
    if presence_penalty != 0.0 and seen_ids:
        idx_seen = np.fromiter(seen_ids, dtype=np.int64, count=len(seen_ids))
        lg[idx_seen] -= np.float32(presence_penalty)

    if temperature <= 1e-7:
        tok = int(np.argmax(lg))
        if not return_probs:
            return tok, None
        p = np.zeros_like(lg, dtype=np.float32)
        p[tok] = 1.0
        return tok, p

    inv_t = np.float32(1.0 / temperature)
    if 0 < top_k < lg.shape[0]:
        part_idx = np.argpartition(lg, -top_k)[-top_k:]
        sub_lg = lg[part_idx] * inv_t
        order = np.argsort(-sub_lg)
        cand_idx = part_idx[order]
        cand_lg = sub_lg[order].astype(np.float64)
    else:
        order = np.argsort(-lg)
        cand_idx = order
        cand_lg = (lg[order] * inv_t).astype(np.float64)

    cand_lg -= cand_lg[0]
    probs_c = np.exp(cand_lg)
    probs_c /= probs_c.sum()

    if 0.0 < top_p < 1.0:
        csum = np.cumsum(probs_c)
        keep = (csum - probs_c) < top_p
        keep[0] = True
        probs_c = np.where(keep, probs_c, 0.0)
        probs_c /= probs_c.sum()

    g = rng if rng is not None else np.random.default_rng()
    u = float(g.random())
    csum_final = np.cumsum(probs_c)
    pick_pos = int(np.searchsorted(csum_final, u, side="right"))
    if pick_pos >= len(cand_idx):
        pick_pos = len(cand_idx) - 1
    chosen = int(cand_idx[pick_pos])

    if not return_probs:
        return chosen, None
    full_p = np.zeros(lg.shape[0], dtype=np.float32)
    full_p[cand_idx] = probs_c.astype(np.float32)
    return chosen, full_p


# ==============================================================================
# PART 1: APPLE SILICON (`Metal / MLX`) ZERO-UNPACK FUSED `SPH15 / SPH3` TURBO ENGINE
# ==============================================================================

SPH3_MAGIC = b"SPH3V30\0"

_METAL_WDOWN_SRC_TEMPLATE = """
    LUT_DECL
    uint gid_x = threadgroup_position_in_grid.x; // 0 .. 63 (64 outputs = 8 uint32s)
    uint gid_y = threadgroup_position_in_grid.y; // 0 .. 3  (SPLIT_K = 4 -> 3072 K-rows/split)
    uint tid = thread_index_in_threadgroup;      // 0 .. 255
    uint tx = tid & 7;                           // 0 .. 7 (coalesced 32-byte load across 8 lanes)
    uint ty = tid >> 3;                          // 0 .. 31

    uint k_start = gid_y * 3072 + ty;
    uint k_end   = (gid_y + 1) * 3072;
    uint g_shift = (SC_G == 128) ? 1 : 0;
    uint n_gam_row = (SC_G == 128) ? 32 : 64;
    uint gam_col = gid_x >> g_shift;
    uint w_col = (gid_x << 3) + tx;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    for (uint k = k_start; k < k_end; k += 32) {
        float cv = float(c_in[k]);
        if (cv != 0.0f) {
            float cg = cv * float(gam[k * n_gam_row + gam_col]);
            uint w = w_u32[k * 512 + w_col];
            uint n0 = w & 0xFu, n1 = (w >> 4) & 0xFu, n2 = (w >> 8) & 0xFu, n3 = (w >> 12) & 0xFu;
            uint n4 = (w >> 16) & 0xFu, n5 = (w >> 20) & 0xFu, n6 = (w >> 24) & 0xFu, n7 = (w >> 28) & 0xFu;
            a0 = fma(NIB_DEQ(n0), cg, a0);
            a1 = fma(NIB_DEQ(n1), cg, a1);
            a2 = fma(NIB_DEQ(n2), cg, a2);
            a3 = fma(NIB_DEQ(n3), cg, a3);
            a4 = fma(NIB_DEQ(n4), cg, a4);
            a5 = fma(NIB_DEQ(n5), cg, a5);
            a6 = fma(NIB_DEQ(n6), cg, a6);
            a7 = fma(NIB_DEQ(n7), cg, a7);
        }
    }

    threadgroup float smem[32][64];
    uint oc = tx << 3;
    smem[ty][oc+0]=a0; smem[ty][oc+1]=a1; smem[ty][oc+2]=a2; smem[ty][oc+3]=a3;
    smem[ty][oc+4]=a4; smem[ty][oc+5]=a5; smem[ty][oc+6]=a6; smem[ty][oc+7]=a7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64) {
        float s = 0.0f;
        for (uint r = 0; r < 32; ++r) s += smem[r][tid];
        out_part[gid_y * 4096 + (gid_x << 6) + tid] = s;
    }
"""

# Ultra-fast Direct-L1 2-rows/warp float4 Metal GEMV for SPH3 S63_FP16 (M=1, K in {4096, 8192}, sg=64, 0 smem!)
_METAL_S63_ROW_SRC_TEMPLATE = """
    uint r0 = (threadgroup_position_in_grid.x * 4 + thread_position_in_threadgroup.y) * 2;
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint n_rows = (uint)w_u32_shape[0];
    if (r0 >= n_rows) return;
    bool has1 = (r0 + 1 < n_rows);

    device const uint4* w0 = (device const uint4*)(w_u32 + (uint64_t)r0 * (K_DIM / 8));
    device const uint4* w1 = (device const uint4*)(w_u32 + (uint64_t)(has1 ? r0 + 1 : r0) * (K_DIM / 8));
    device const half* g0  = gam + (uint64_t)r0 * (K_DIM / 64);
    device const half* g1  = gam + (uint64_t)(has1 ? r0 + 1 : r0) * (K_DIM / 64);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint it = 0; it < (K_DIM / 1024); ++it) {
        uint idx4 = it * 32 + lane;
        uint gid = idx4 >> 1;
        device const half4* xp = (device const half4*)(x_in + (idx4 << 5));
        float4 a0 = float4(xp[0]), a1 = float4(xp[1]), a2 = float4(xp[2]), a3 = float4(xp[3]);
        float4 a4 = float4(xp[4]), a5 = float4(xp[5]), a6 = float4(xp[6]), a7 = float4(xp[7]);
        #define DO_S63_R1(WP, GP, ACC) { \
            uint4 wv = WP[idx4]; float4 s = 0.0f; uint w; \
            w = wv.x; \
            s = fma(float4(LUT[(w>>0)&15u], LUT[(w>>4)&15u], LUT[(w>>8)&15u], LUT[(w>>12)&15u]), a0, s); \
            s = fma(float4(LUT[(w>>16)&15u], LUT[(w>>20)&15u], LUT[(w>>24)&15u], LUT[(w>>28)&15u]), a1, s); \
            w = wv.y; \
            s = fma(float4(LUT[(w>>0)&15u], LUT[(w>>4)&15u], LUT[(w>>8)&15u], LUT[(w>>12)&15u]), a2, s); \
            s = fma(float4(LUT[(w>>16)&15u], LUT[(w>>20)&15u], LUT[(w>>24)&15u], LUT[(w>>28)&15u]), a3, s); \
            w = wv.z; \
            s = fma(float4(LUT[(w>>0)&15u], LUT[(w>>4)&15u], LUT[(w>>8)&15u], LUT[(w>>12)&15u]), a4, s); \
            s = fma(float4(LUT[(w>>16)&15u], LUT[(w>>20)&15u], LUT[(w>>24)&15u], LUT[(w>>28)&15u]), a5, s); \
            w = wv.w; \
            s = fma(float4(LUT[(w>>0)&15u], LUT[(w>>4)&15u], LUT[(w>>8)&15u], LUT[(w>>12)&15u]), a6, s); \
            s = fma(float4(LUT[(w>>16)&15u], LUT[(w>>20)&15u], LUT[(w>>24)&15u], LUT[(w>>28)&15u]), a7, s); \
            ACC = fma((s.x + s.y) + (s.z + s.w), float(GP[gid]), ACC); \
        }
        DO_S63_R1(w0, g0, acc0);
        DO_S63_R1(w1, g1, acc1);
        #undef DO_S63_R1
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        y_out[r0] = half(acc0);
        if (has1) y_out[r0 + 1] = half(acc1);
    }
"""

# Ultra-fast Direct-L1 2-rows/warp float4 Metal GEMM for SPH3 S63_FP16 (M=2 MTP verify, K in {4096, 8192}, 0 smem!)
_METAL_S63_ROW_M2_SRC_TEMPLATE = """
    uint r0 = (threadgroup_position_in_grid.x * 4 + thread_position_in_threadgroup.y) * 2;
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint n_rows = (uint)w_u32_shape[0];
    if (r0 >= n_rows) return;
    bool has1 = (r0 + 1 < n_rows);

    device const uint4* w0 = (device const uint4*)(w_u32 + (uint64_t)r0 * (K_DIM / 8));
    device const uint4* w1 = (device const uint4*)(w_u32 + (uint64_t)(has1 ? r0 + 1 : r0) * (K_DIM / 8));
    device const half* g0  = gam + (uint64_t)r0 * (K_DIM / 64);
    device const half* g1  = gam + (uint64_t)(has1 ? r0 + 1 : r0) * (K_DIM / 64);

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    for (uint it = 0; it < (K_DIM / 1024); ++it) {
        uint idx4 = it * 32 + lane;
        uint gid = idx4 >> 1;
        uint xo = idx4 << 5;
        device const half4* xp0 = (device const half4*)(x_in + xo);
        device const half4* xp1 = (device const half4*)(x_in + K_DIM + xo);
        float4 a0 = float4(xp0[0]), a1 = float4(xp0[1]), a2 = float4(xp0[2]), a3 = float4(xp0[3]);
        float4 a4 = float4(xp0[4]), a5 = float4(xp0[5]), a6 = float4(xp0[6]), a7 = float4(xp0[7]);
        float4 b0 = float4(xp1[0]), b1 = float4(xp1[1]), b2 = float4(xp1[2]), b3 = float4(xp1[3]);
        float4 b4 = float4(xp1[4]), b5 = float4(xp1[5]), b6 = float4(xp1[6]), b7 = float4(xp1[7]);
        #define DO_S63_R2(WP, GP, A0, A1) { \
            uint4 wv = WP[idx4]; float4 sa = 0.0f, sb = 0.0f; uint w; float4 d0, d1; \
            w = wv.x; \
            d0 = float4(LUT[(w>>0)&15u], LUT[(w>>4)&15u], LUT[(w>>8)&15u], LUT[(w>>12)&15u]); \
            d1 = float4(LUT[(w>>16)&15u], LUT[(w>>20)&15u], LUT[(w>>24)&15u], LUT[(w>>28)&15u]); \
            sa = fma(d0, a0, sa); sa = fma(d1, a1, sa); sb = fma(d0, b0, sb); sb = fma(d1, b1, sb); \
            w = wv.y; \
            d0 = float4(LUT[(w>>0)&15u], LUT[(w>>4)&15u], LUT[(w>>8)&15u], LUT[(w>>12)&15u]); \
            d1 = float4(LUT[(w>>16)&15u], LUT[(w>>20)&15u], LUT[(w>>24)&15u], LUT[(w>>28)&15u]); \
            sa = fma(d0, a2, sa); sa = fma(d1, a3, sa); sb = fma(d0, b2, sb); sb = fma(d1, b3, sb); \
            w = wv.z; \
            d0 = float4(LUT[(w>>0)&15u], LUT[(w>>4)&15u], LUT[(w>>8)&15u], LUT[(w>>12)&15u]); \
            d1 = float4(LUT[(w>>16)&15u], LUT[(w>>20)&15u], LUT[(w>>24)&15u], LUT[(w>>28)&15u]); \
            sa = fma(d0, a4, sa); sa = fma(d1, a5, sa); sb = fma(d0, b4, sb); sb = fma(d1, b5, sb); \
            w = wv.w; \
            d0 = float4(LUT[(w>>0)&15u], LUT[(w>>4)&15u], LUT[(w>>8)&15u], LUT[(w>>12)&15u]); \
            d1 = float4(LUT[(w>>16)&15u], LUT[(w>>20)&15u], LUT[(w>>24)&15u], LUT[(w>>28)&15u]); \
            sa = fma(d0, a6, sa); sa = fma(d1, a7, sa); sb = fma(d0, b6, sb); sb = fma(d1, b7, sb); \
            float sc = float(GP[gid]); \
            A0 = fma((sa.x + sa.y) + (sa.z + sa.w), sc, A0); \
            A1 = fma((sb.x + sb.y) + (sb.z + sb.w), sc, A1); \
        }
        DO_S63_R2(w0, g0, acc00, acc01);
        DO_S63_R2(w1, g1, acc10, acc11);
        #undef DO_S63_R2
    }
    acc00 = simd_sum(acc00); acc01 = simd_sum(acc01);
    acc10 = simd_sum(acc10); acc11 = simd_sum(acc11);
    if (lane == 0) {
        y_out[r0] = half(acc00);
        y_out[n_rows + r0] = half(acc01);
        if (has1) {
            y_out[r0 + 1] = half(acc10);
            y_out[n_rows + r0 + 1] = half(acc11);
        }
    }
"""

# Fused multi-token (M_TOK in {2, 3, 4, 6, 8}) zero-unpack S63_FP16 Metal GEMM:
# Reads EVERY uint4 weight word ONCE from DRAM across ALL M_TOK tokens (9x less traffic than FP16 dequant!)
_METAL_S63_ROW_MTOK_SRC_TEMPLATE = """
    LUT_DECL
    uint row  = threadgroup_position_in_grid.x * 8 + thread_position_in_threadgroup.y;
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint tid  = thread_position_in_threadgroup.y * 32 + lane; // 0..255
    uint n_rows = (uint)w_u32_shape[0];

    threadgroup half s_x[M_TOK][1024];
    float acc[M_TOK];
    #pragma unroll
    for (uint b = 0; b < M_TOK; ++b) acc[b] = 0.0f;

    device const uint4* w_row = (device const uint4*)(w_u32 + (uint64_t)row * (K_DIM / 8));
    device const half*  g_row = gam + (uint64_t)row * (K_DIM / 64);

    for (uint it = 0; it < (K_DIM / 1024); ++it) {
        uint k_base = it * 1024u;
        uint total_u4 = M_TOK * 128u;
        for (uint i = tid; i < total_u4; i += 256u) {
            uint b = i >> 7;
            uint j = i & 127u;
            device const uint4* src = (device const uint4*)(x_in + b * K_DIM + k_base);
            threadgroup uint4*  dst = (threadgroup uint4*)(s_x[b]);
            dst[j] = src[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < n_rows) {
            uint idx4 = it * 32u + lane;
            uint4 wv  = w_row[idx4];
            float sc  = float(g_row[idx4 >> 1]);
            uint xo   = lane << 5;

            float st[M_TOK];
            #pragma unroll
            for (uint b = 0; b < M_TOK; ++b) st[b] = 0.0f;

            uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (uint wi = 0; wi < 4; ++wi) {
                uint ww = words[wi];
                float d0 = LUT[(ww >>  0) & 0xFu], d1 = LUT[(ww >>  4) & 0xFu];
                float d2 = LUT[(ww >>  8) & 0xFu], d3 = LUT[(ww >> 12) & 0xFu];
                float d4 = LUT[(ww >> 16) & 0xFu], d5 = LUT[(ww >> 20) & 0xFu];
                float d6 = LUT[(ww >> 24) & 0xFu], d7 = LUT[(ww >> 28) & 0xFu];
                uint xw = xo + (wi << 3);
                #pragma unroll
                for (uint b = 0; b < M_TOK; ++b) {
                    float sb = st[b];
                    sb = fma(d0, float(s_x[b][xw + 0]), sb);
                    sb = fma(d1, float(s_x[b][xw + 1]), sb);
                    sb = fma(d2, float(s_x[b][xw + 2]), sb);
                    sb = fma(d3, float(s_x[b][xw + 3]), sb);
                    sb = fma(d4, float(s_x[b][xw + 4]), sb);
                    sb = fma(d5, float(s_x[b][xw + 5]), sb);
                    sb = fma(d6, float(s_x[b][xw + 6]), sb);
                    sb = fma(d7, float(s_x[b][xw + 7]), sb);
                    st[b] = sb;
                }
            }
            #pragma unroll
            for (uint b = 0; b < M_TOK; ++b) {
                acc[b] = fma(st[b], sc, acc[b]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < n_rows) {
        #pragma unroll
        for (uint b = 0; b < M_TOK; ++b) {
            float v = simd_sum(acc[b]);
            if (lane == 0) {
                y_out[b * n_rows + row] = half(v);
            }
        }
    }
"""

# 4-token Split-K=4 Metal kernel for S63_FP16 W_down [12288, 4096] (reads each uint32 weight ONCE for 4 tokens!)
_SPH_QUAD_SWZ8_U4_SRC = """
    uint lane   = thread_position_in_threadgroup.x; // 0..31
    uint sg     = thread_position_in_threadgroup.y; // 0..1 (64 threads)
    uint n_rblk = (uint)w_swz_shape[0];
    uint rblk   = threadgroup_position_in_grid.y * 2u + sg;
    if (rblk >= n_rblk) return;

    uint r_loc = lane >> 2;  // 0..7
    uint c_grp = lane & 3u;  // 0..3

    float acc[M_TOK];
    #pragma unroll
    for (uint m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    constexpr uint N_KG = K_DIM / 64u;
    device const uint2* w_u2 = (device const uint2*)w_swz + (uint64_t)rblk * N_KG * 32u + lane;
    device const half*  g_p  = g_swz + (uint64_t)rblk * N_KG * 8u + r_loc;
    uint c_off = c_grp * 16u;

    for (uint kg = 0; kg < N_KG; ++kg) {
        uint k_off = kg * 64u + c_off;
        uint2 wv = w_u2[kg * 32u];
        float sc = float(g_p[kg * 8u]);

        uint w0 = wv.x, w1 = wv.y;
        half2 d0 = half2(C_LUT[(w0 >>  0) & 0xFu], C_LUT[(w0 >>  4) & 0xFu]);
        half2 d1 = half2(C_LUT[(w0 >>  8) & 0xFu], C_LUT[(w0 >> 12) & 0xFu]);
        half2 d2 = half2(C_LUT[(w0 >> 16) & 0xFu], C_LUT[(w0 >> 20) & 0xFu]);
        half2 d3 = half2(C_LUT[(w0 >> 24) & 0xFu], C_LUT[(w0 >> 28) & 0xFu]);
        half2 d4 = half2(C_LUT[(w1 >>  0) & 0xFu], C_LUT[(w1 >>  4) & 0xFu]);
        half2 d5 = half2(C_LUT[(w1 >>  8) & 0xFu], C_LUT[(w1 >> 12) & 0xFu]);
        half2 d6 = half2(C_LUT[(w1 >> 16) & 0xFu], C_LUT[(w1 >> 20) & 0xFu]);
        half2 d7 = half2(C_LUT[(w1 >> 24) & 0xFu], C_LUT[(w1 >> 28) & 0xFu]);

        #pragma unroll
        for (uint m = 0; m < M_TOK; ++m) {
            device const uint4* xp = (device const uint4*)(x_in + (uint64_t)m * K_DIM + k_off);
            uint4 u0 = xp[0], u1 = xp[1];
            half2 s = d0 * as_type<half2>(u0.x);
            s = fma(d1, as_type<half2>(u0.y), s);
            s = fma(d2, as_type<half2>(u0.z), s);
            s = fma(d3, as_type<half2>(u0.w), s);
            s = fma(d4, as_type<half2>(u1.x), s);
            s = fma(d5, as_type<half2>(u1.y), s);
            s = fma(d6, as_type<half2>(u1.z), s);
            s = fma(d7, as_type<half2>(u1.w), s);
            acc[m] = fma(float(s.x) + float(s.y), sc, acc[m]);
        }
    }

    uint out_r = (rblk << 3) + r_loc;
    #pragma unroll
    for (uint m = 0; m < M_TOK; ++m) {
        float v = quad_sum(acc[m]);
        if (c_grp == 0u && out_r < N_ROWS_ORIG) {
            y_out[(uint64_t)m * N_ROWS_ORIG + out_r] = half(v);
        }
    }
"""

_SPH_SWZ8_PREFILL_U4_SRC = """
    uint tg_n = threadgroup_position_in_grid.x;
    uint tg_m = threadgroup_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;
    uint sg   = thread_position_in_threadgroup.y;
    uint tid  = sg * 32u + lane;
    uint sg_m = sg >> 1; uint sg_n = sg & 1u;

    uint n_rblk = (uint)w_swz_shape[0];
    uint m_act  = (uint)x_in_shape[0];
    uint rblk_tg = tg_n * 4u;
    uint m_tg    = tg_m * BM_VAL;

    threadgroup half s_x[BM_VAL][72];
    threadgroup half s_w[32][72];
    constexpr uint TM = (BM_VAL / 2) / 8;
    constexpr uint TN = 2;
    simdgroup_float8x8 C[TM][TN];
    #pragma unroll
    for (uint i = 0; i < TM; ++i)
        #pragma unroll
        for (uint j = 0; j < TN; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint2* w_u2 = (device const uint2*)w_swz;
    device const uint4* x_u4 = (device const uint4*)x_in;
    constexpr uint N_KG = K_DIM / 64u;

    for (uint kg = 0; kg < N_KG; ++kg) {
        for (uint it = tid; it < (BM_VAL * 8u); it += 128u) {
            uint xm = it >> 3; uint xq = it & 7u;
            uint gm = m_tg + xm;
            threadgroup uint4* dst = (threadgroup uint4*)(&s_x[xm][xq << 3]);
            dst[0] = (gm < m_act) ? x_u4[(uint64_t)gm * (K_DIM / 8u) + (kg << 3) + xq] : uint4(0u);
        }
        uint rblk = rblk_tg + sg;
        uint r_loc = lane >> 2; uint cg = lane & 3u;
        uint2 wv = (rblk < n_rblk) ? w_u2[((uint64_t)rblk * N_KG + kg) * 32u + lane] : uint2(0u);
        half  sc = (rblk < n_rblk) ? g_swz[((uint64_t)rblk * N_KG + kg) * 8u + r_loc] : half(0.0h);
        uint w0 = wv.x, w1 = wv.y;
        threadgroup half4* sw_dst = (threadgroup half4*)(&s_w[sg * 8u + r_loc][cg << 4]);
        sw_dst[0] = half4(C_LUT[(w0 >>  0) & 0xFu], C_LUT[(w0 >>  4) & 0xFu], C_LUT[(w0 >>  8) & 0xFu], C_LUT[(w0 >> 12) & 0xFu]) * sc;
        sw_dst[1] = half4(C_LUT[(w0 >> 16) & 0xFu], C_LUT[(w0 >> 20) & 0xFu], C_LUT[(w0 >> 24) & 0xFu], C_LUT[(w0 >> 28) & 0xFu]) * sc;
        sw_dst[2] = half4(C_LUT[(w1 >>  0) & 0xFu], C_LUT[(w1 >>  4) & 0xFu], C_LUT[(w1 >>  8) & 0xFu], C_LUT[(w1 >> 12) & 0xFu]) * sc;
        sw_dst[3] = half4(C_LUT[(w1 >> 16) & 0xFu], C_LUT[(w1 >> 20) & 0xFu], C_LUT[(w1 >> 24) & 0xFu], C_LUT[(w1 >> 28) & 0xFu]) * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint m_off = sg_m * (BM_VAL / 2); uint n_off = sg_n * 16u;
        #pragma unroll
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 A[TM]; simdgroup_half8x8 B[TN];
            #pragma unroll
            for (uint i = 0; i < TM; ++i) simdgroup_load(A[i], &s_x[m_off + i * 8u][kk], 72, ulong2(0, 0), false);
            #pragma unroll
            for (uint j = 0; j < TN; ++j) simdgroup_load(B[j], &s_w[n_off + j * 8u][kk], 72, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < TM; ++i)
                #pragma unroll
                for (uint j = 0; j < TN; ++j)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float s_out[4][8][8];
    uint m_off = sg_m * (BM_VAL / 2); uint n_off = sg_n * 16u;
    uint row_tg = rblk_tg * 8u;
    #pragma unroll
    for (uint i = 0; i < TM; ++i) {
        #pragma unroll
        for (uint j = 0; j < TN; ++j) {
            simdgroup_store(C[i][j], &s_out[sg][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint om = idx >> 3; uint on = idx & 7u;
                uint gm = m_tg + m_off + i * 8u + om;
                uint row = row_tg + n_off + j * 8u + on;
                if (gm < m_act && row < N_ROWS_ORIG) y_out[(uint64_t)gm * N_ROWS_ORIG + row] = half(s_out[sg][om][on]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_METAL_WDOWN_4TOK_S63_SRC_TEMPLATE = """
    LUT_DECL
    uint gid_x = threadgroup_position_in_grid.x;
    uint gid_y = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint tx = tid & 7;
    uint ty = tid >> 3;

    uint k_start = gid_y * 3072 + ty;
    uint k_end   = (gid_y + 1) * 3072;
    uint g_shift = (SC_G == 128) ? 1 : 0;
    uint n_gam_row = (SC_G == 128) ? 32 : 64;
    uint gam_col = gid_x >> g_shift;
    uint w_col = (gid_x << 3) + tx;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    float b0=0.f, b1=0.f, b2=0.f, b3=0.f, b4=0.f, b5=0.f, b6=0.f, b7=0.f;
    float p0=0.f, p1=0.f, p2=0.f, p3=0.f, p4=0.f, p5=0.f, p6=0.f, p7=0.f;
    float q0=0.f, q1=0.f, q2=0.f, q3=0.f, q4=0.f, q5=0.f, q6=0.f, q7=0.f;
    for (uint k = k_start; k < k_end; k += 32) {
        float c0 = float(c_in[k]);
        float c1 = float(c_in[12288 + k]);
        float c2 = float(c_in[24576 + k]);
        float c3 = float(c_in[36864 + k]);
        if (c0 != 0.0f || c1 != 0.0f || c2 != 0.0f || c3 != 0.0f) {
            float gv = float(gam[k * n_gam_row + gam_col]);
            float cg0 = c0 * gv, cg1 = c1 * gv, cg2 = c2 * gv, cg3 = c3 * gv;
            uint w = w_u32[k * 512 + w_col];
            float d0 = LUT[(w >>  0) & 0xFu], d1 = LUT[(w >>  4) & 0xFu];
            float d2 = LUT[(w >>  8) & 0xFu], d3 = LUT[(w >> 12) & 0xFu];
            float d4 = LUT[(w >> 16) & 0xFu], d5 = LUT[(w >> 20) & 0xFu];
            float d6 = LUT[(w >> 24) & 0xFu], d7 = LUT[(w >> 28) & 0xFu];
            a0 = fma(d0, cg0, a0); b0 = fma(d0, cg1, b0); p0 = fma(d0, cg2, p0); q0 = fma(d0, cg3, q0);
            a1 = fma(d1, cg0, a1); b1 = fma(d1, cg1, b1); p1 = fma(d1, cg2, p1); q1 = fma(d1, cg3, q1);
            a2 = fma(d2, cg0, a2); b2 = fma(d2, cg1, b2); p2 = fma(d2, cg2, p2); q2 = fma(d2, cg3, q2);
            a3 = fma(d3, cg0, a3); b3 = fma(d3, cg1, b3); p3 = fma(d3, cg2, p3); q3 = fma(d3, cg3, q3);
            a4 = fma(d4, cg0, a4); b4 = fma(d4, cg1, b4); p4 = fma(d4, cg2, p4); q4 = fma(d4, cg3, q4);
            a5 = fma(d5, cg0, a5); b5 = fma(d5, cg1, b5); p5 = fma(d5, cg2, p5); q5 = fma(d5, cg3, q5);
            a6 = fma(d6, cg0, a6); b6 = fma(d6, cg1, b6); p6 = fma(d6, cg2, p6); q6 = fma(d6, cg3, q6);
            a7 = fma(d7, cg0, a7); b7 = fma(d7, cg1, b7); p7 = fma(d7, cg2, p7); q7 = fma(d7, cg3, q7);
        }
    }

    threadgroup float smem0[32][64];
    threadgroup float smem1[32][64];
    uint oc = tx << 3;
    uint col_out = (gid_x << 6) + tid;

    smem0[ty][oc+0]=a0; smem0[ty][oc+1]=a1; smem0[ty][oc+2]=a2; smem0[ty][oc+3]=a3;
    smem0[ty][oc+4]=a4; smem0[ty][oc+5]=a5; smem0[ty][oc+6]=a6; smem0[ty][oc+7]=a7;
    smem1[ty][oc+0]=b0; smem1[ty][oc+1]=b1; smem1[ty][oc+2]=b2; smem1[ty][oc+3]=b3;
    smem1[ty][oc+4]=b4; smem1[ty][oc+5]=b5; smem1[ty][oc+6]=b6; smem1[ty][oc+7]=b7;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        float s0 = 0.0f, s1 = 0.0f;
        for (uint r = 0; r < 32; ++r) { s0 += smem0[r][tid]; s1 += smem1[r][tid]; }
        out_part[(gid_y * 4 + 0) * 4096 + col_out] = s0;
        out_part[(gid_y * 4 + 1) * 4096 + col_out] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    smem0[ty][oc+0]=p0; smem0[ty][oc+1]=p1; smem0[ty][oc+2]=p2; smem0[ty][oc+3]=p3;
    smem0[ty][oc+4]=p4; smem0[ty][oc+5]=p5; smem0[ty][oc+6]=p6; smem0[ty][oc+7]=p7;
    smem1[ty][oc+0]=q0; smem1[ty][oc+1]=q1; smem1[ty][oc+2]=q2; smem1[ty][oc+3]=q3;
    smem1[ty][oc+4]=q4; smem1[ty][oc+5]=q5; smem1[ty][oc+6]=q6; smem1[ty][oc+7]=q7;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        float s2 = 0.0f, s3 = 0.0f;
        for (uint r = 0; r < 32; ++r) { s2 += smem0[r][tid]; s3 += smem1[r][tid]; }
        out_part[(gid_y * 4 + 2) * 4096 + col_out] = s2;
        out_part[(gid_y * 4 + 3) * 4096 + col_out] = s3;
    }
"""


def _build_metal_deq_macros(quant_mode: str, lut16: list[float] | None) -> tuple[str, str]:
    """Returns (LUT_DECL, NIB_DEQ_FN_NAME_OR_MACRO) for Metal kernel source specialization."""
    if quant_mode == "S63_FP16":
        assert lut16 is not None and len(lut16) == 16
        vals = ", ".join(f"{float(v):.6f}f" for v in lut16)
        return f"constexpr float LUT[16] = {{{vals}}};", "LUT"
    if quant_mode == "HI16_FP16":
        return "", "HI16"
    return "", "V2"


def _specialize_metal_wdown_src(sc_g: int, quant_mode: str, lut16: list[float] | None) -> str:
    lut_decl, tag = _build_metal_deq_macros(quant_mode, lut16)
    src = _METAL_WDOWN_SRC_TEMPLATE.replace("SC_G", str(sc_g)).replace("LUT_DECL", lut_decl)
    if tag == "LUT":
        import re
        src = re.sub(r"NIB_DEQ\(([^)]+)\)", r"LUT[\1]", src)
    elif tag == "HI16":
        import re
        src = re.sub(r"NIB_DEQ\(([^)]+)\)", r"(float(\1) - 7.5f)", src)
    else:
        import re
        src = re.sub(r"NIB_DEQ\(([^)]+)\)", r"float(int(\1) - 8)", src)
    return src

# Register-resident single-pass Metal kernel for GatedDeltaNet recurrent update (Kt=1, arbitrary B >= 1):
# Keeps S[h, :, col_v] (32 rows/thread) in registers -> eliminates 4x DRAM materialization of 2 MB S tensor!
_METAL_DN_STEP1_BATCHED_SRC = """
    uint tile_x = threadgroup_position_in_grid.x; // 0..3 (32 cols each)
    uint bh     = threadgroup_position_in_grid.y; // 0..(B*32 - 1)
    uint tid    = thread_index_in_threadgroup;    // 0..127
    uint tx     = tid & 31;                       // 0..31 (coalesced col offset)
    uint ty     = tid >> 5;                       // 0..3  (row chunk of 32)

    uint col_v  = (tile_x << 5) + tx;             // 0..127
    uint r_base = ty << 5;                        // 0, 32, 64, 96
    uint s_base = bh * 16384 + r_base * 128 + col_v;
    uint v_off  = bh * 128;

    threadgroup float smem[4][32];
    threadgroup float k_sh[128];
    threadgroup float q_sh[128];
    k_sh[tid] = kr[v_off + tid];
    q_sh[tid] = qr[v_off + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float d = dec[bh];
    float b = bet[bh];
    float s[32];
    float p_kv = 0.0f;
    for (uint r = 0; r < 32; ++r) {
        float sr = S0[s_base + r * 128] * d;
        s[r] = sr;
        p_kv = fma(sr, k_sh[r_base + r], p_kv);
    }
    smem[ty][tx] = p_kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float kv = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
    float dv = (vr[v_off + col_v] - kv) * b;

    float p_ot = 0.0f;
    for (uint r = 0; r < 32; ++r) {
        float sr = fma(k_sh[r_base + r], dv, s[r]);
        p_ot = fma(sr, q_sh[r_base + r], p_ot);
        S_out[s_base + r * 128] = sr;
    }
    smem[ty][tx] = p_ot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0) {
        ot_out[v_off + col_v] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
    }
"""


def _pack_q_i8_to_u32_np(q_i8: np.ndarray) -> np.ndarray:
    """Pack int8 [-7..+7] (R, C) into uint32 (R, C // 8) with +8 shift (nibbles 1..15)."""
    R, C = q_i8.shape
    assert C % 8 == 0
    u = (q_i8.astype(np.uint32) + 8).reshape(R, C // 8, 8)
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, :]
    return np.ascontiguousarray(np.bitwise_or.reduce(u << shifts, axis=-1))


class Sph15MetalTurboEngine:
    """
    Zero-Unpack Apple Silicon Metal/MLX Turbo Engine (~4.68 GiB Unified Memory vs ~17.9 GiB BF16).
    """

    def __init__(self, sph_path: Path, tokenizer_path: Path, codec_py: Path | None = None):
        import mlx.core as mx
        from tokenizers import Tokenizer

        self.mx = mx
        self.sph_path = sph_path
        self.codec_py = codec_py or (HERE / "sph3_codec_runtime.py")
        t0 = time.time()
        cod_m = load_mod(self.codec_py, "cod_m_metal")
        self._cod_m = cod_m
        self.tok = Tokenizer.from_file(str(tokenizer_path))

        with sph_path.open("rb") as fh:
            magic = fh.read(8)
            ver, hdr_len = struct.unpack("<II", fh.read(8))
            if magic != SPH3_MAGIC or ver != 3:
                raise ValueError(f"Unsupported .sph container: magic={magic!r} ver={ver} (expected SPH3V30 v3)")
            self.sph_version = 3
            self.header = json.loads(fh.read(hdr_len).decode("utf-8"))
            data_base = 16 + hdr_len

        self.quant_mode = str(self.header.get("quant_mode", "SPH15_V2")) if self.sph_version == 3 else "SPH15_V2"
        self.lut16_list = [float(x) for x in self.header["lut16"]] if "lut16" in self.header else None
        act_dt = mx.float16 if self.sph_version == 3 else mx.bfloat16
        self.act_dtype = act_dt
        self.h64_f32 = mx.array(build_h64_np())
        self.h64_mx = self.h64_f32.astype(act_dt)
        self.lut16_mx = mx.array(np.array(self.lut16_list, dtype=np.float16), dtype=mx.float16) if (self.quant_mode == "S63_FP16" and self.lut16_list is not None) else None
        
        qtag = self.quant_mode.lower()
        self._s63_lut_header = ""
        if self.quant_mode == "S63_FP16":
            lut_vals = ", ".join(f"{float(v):.6f}f" for v in self.lut16_list)
            self._s63_lut_header = f"constant float LUT[16] = {{{lut_vals}}};\n"
        self._kern_wd64 = mx.fast.metal_kernel(
            name=f"sph_wdown_split4_sg64_{qtag}",
            input_names=["c_in", "w_u32", "gam"],
            output_names=["out_part"],
            header=self._s63_lut_header,
            source=_specialize_metal_wdown_src(64, self.quant_mode, self.lut16_list).replace(f"constexpr float LUT[16] = {{{', '.join(f'{float(v):.6f}f' for v in (self.lut16_list or []))}}};", ""),
        )
        self._kern_wd128 = mx.fast.metal_kernel(
            name=f"sph_wdown_split4_sg128_{qtag}",
            input_names=["c_in", "w_u32", "gam"],
            output_names=["out_part"],
            header=self._s63_lut_header,
            source=_specialize_metal_wdown_src(128, self.quant_mode, self.lut16_list).replace(f"constexpr float LUT[16] = {{{', '.join(f'{float(v):.6f}f' for v in (self.lut16_list or []))}}};", ""),
        )
        self._kern_s63_rows: dict[int, Any] = {}
        self._kern_s63_m2: dict[int, Any] = {}
        self._kern_s63_mtok: dict[tuple[int, int], Any] = {}
        self._kern_swz8_qmv: dict[tuple[int, int, int, tuple[float, ...]], Any] = {}
        self._kern_swz8_pr: dict[tuple[int, int, tuple[float, ...]], Any] = {}
        self._s63_lut_tuple: tuple[float, ...] = tuple(float(v) for v in (self.lut16_list or ()))
        self._kern_wd4_s63_64 = None
        if self.quant_mode == "S63_FP16":
            lut_decl, _ = _build_metal_deq_macros("S63_FP16", self.lut16_list)
            self._s63_lut_decl = lut_decl
            for kdim in (4096, 8192):
                self._kern_s63_rows[kdim] = mx.fast.metal_kernel(
                    name=f"sph3_s63_row_2r_k{kdim}",
                    input_names=["x_in", "w_u32", "gam"],
                    output_names=["y_out"],
                    header=self._s63_lut_header,
                    source=_METAL_S63_ROW_SRC_TEMPLATE.replace("K_DIM", str(kdim)),
                )
                self._kern_s63_m2[kdim] = mx.fast.metal_kernel(
                    name=f"sph3_s63_row_m2_2r_k{kdim}",
                    input_names=["x_in", "w_u32", "gam"],
                    output_names=["y_out"],
                    header=self._s63_lut_header,
                    source=_METAL_S63_ROW_M2_SRC_TEMPLATE.replace("K_DIM", str(kdim)),
                )
            self._kern_wd4_s63_64 = mx.fast.metal_kernel(
                name="sph3_s63_wdown_4tok_split4_sg64",
                input_names=["c_in", "w_u32", "gam"],
                output_names=["out_part"],
                header=self._s63_lut_header,
                source=_METAL_WDOWN_4TOK_S63_SRC_TEMPLATE.replace("LUT_DECL", "").replace("SC_G", "64"),
            )
        self._kern_dn_step1 = mx.fast.metal_kernel(
            name="sph15_deltanet_step1_batched",
            input_names=["S0", "qr", "kr", "vr", "dec", "bet"],
            output_names=["S_out", "ot_out"],
            source=_METAL_DN_STEP1_BATCHED_SRC,
        )

        # Compiled fused subgraphs (FP32 inside RMSNorm / RoPE / GatedDeltaNet / lm_head!)
        @mx.compile
        def _rms_rot64(h, w_ln, h64):
            x = mx.fast.rms_norm(h, w_ln, RMS_EPS)
            xb = x.astype(act_dt)
            xr = mx.matmul(xb.reshape(-1, 64), h64).reshape(xb.shape)
            return x, xr

        @mx.compile
        def _rms_rot64_f32(h, w_ln, h64_f32):
            x = mx.fast.rms_norm(h, w_ln, RMS_EPS)
            xr = mx.matmul(x.reshape(-1, 64), h64_f32).reshape(x.shape)
            return x, xr

        @mx.compile
        def _rot64_only(x, h64):
            xb = x if x.dtype == h64.dtype else x.astype(h64.dtype)
            return mx.matmul(xb.reshape(-1, 64), h64).reshape(xb.shape)

        @mx.compile
        def _swiglu_act(gu):
            g = gu[..., :D_FFN]
            u = gu[..., D_FFN:]
            return (g * mx.sigmoid(g)) * u

        @mx.compile
        def _deltanet_decode_prep(qkvz, ab, ch, cw, dt_b, neg_exp_A):
            Ba = qkvz.shape[0]
            qkv = qkvz[:, 0, :8192]
            z = qkvz[:, 0, 8192:].reshape(Ba, DN_VAL_HEADS, DN_HD)
            a_raw = ab[:, 0, :32].astype(mx.float32)
            b_raw = ab[:, 0, 32:].astype(mx.float32)

            co = (
                ch[:, 0, :] * cw[:, 0][None, :]
                + ch[:, 1, :] * cw[:, 1][None, :]
                + ch[:, 2, :] * cw[:, 2][None, :]
                + qkv * cw[:, 3][None, :]
            )
            ch_next = mx.concatenate([ch[:, 1:, :], qkv[:, None, :]], axis=1)
            ca = co * mx.sigmoid(co)
            qr = mx.repeat(ca[:, :2048].reshape(Ba, 16, 1, 128).astype(mx.float32), 2, axis=2).reshape(Ba, 32, 128)
            kr = mx.repeat(ca[:, 2048:4096].reshape(Ba, 16, 1, 128).astype(mx.float32), 2, axis=2).reshape(Ba, 32, 128)
            vr = ca[:, 4096:].reshape(Ba, 32, 128).astype(mx.float32)
            qr = qr * mx.rsqrt(mx.sum(qr * qr, axis=-1, keepdims=True) + RMS_EPS) * DN_Q_SCALE
            kr = kr * mx.rsqrt(mx.sum(kr * kr, axis=-1, keepdims=True) + RMS_EPS)

            xsp = a_raw + dt_b
            sp_v = mx.maximum(xsp, 0.0) + mx.log1p(mx.exp(-mx.abs(xsp)))
            dec = mx.exp(neg_exp_A * sp_v)
            bet = mx.sigmoid(b_raw)
            return qr, kr, vr, dec, bet, z, ch_next

        @mx.compile
        def _deltanet_decode_post(ot, z, la_n):
            Ba = ot.shape[0]
            normed = mx.fast.rms_norm(ot, la_n, RMS_EPS)
            zf = z.astype(mx.float32)
            return (normed * (zf * mx.sigmoid(zf))).astype(act_dt).reshape(Ba, 1, D_MODEL)

        kern_dn1 = self._kern_dn_step1

        def _deltanet_decode_fused(qkvz, ab, ch, cw, dt_b, neg_exp_A, S_st, la_n):
            Ba = qkvz.shape[0]
            qr, kr, vr, dec, bet, z, ch_next = _deltanet_decode_prep(qkvz, ab, ch, cw, dt_b, neg_exp_A)
            S_next, ot = kern_dn1(
                inputs=[S_st, qr, kr, vr, dec, bet],
                grid=(4 * 128, Ba * DN_VAL_HEADS, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(Ba, DN_VAL_HEADS, DN_HD, DN_HD), (Ba, DN_VAL_HEADS, DN_HD)],
                output_dtypes=[mx.float32, mx.float32],
            )
            gated = _deltanet_decode_post(ot, z, la_n)
            return S_next, ch_next, gated

        @mx.compile
        def _fullattn_qkv_decode_prep(qkv_out, qn, kn, cos_p, sin_p):
            Ba = qkv_out.shape[0]
            qg = qkv_out[..., :8192].reshape(Ba, 1, N_ATTN_HEADS, 512)
            k_raw = qkv_out[..., 8192:9216].reshape(Ba, 1, N_KV_HEADS, ATTN_HD)
            v = qkv_out[..., 9216:10240].reshape(Ba, 1, N_KV_HEADS, ATTN_HD).transpose(0, 2, 1, 3)

            q = mx.fast.rms_norm(qg[..., :256], qn, RMS_EPS).transpose(0, 2, 1, 3)
            gate_sig = mx.sigmoid(qg[..., 256:].reshape(Ba, 1, D_MODEL))
            k = mx.fast.rms_norm(k_raw, kn, RMS_EPS).transpose(0, 2, 1, 3)

            qr, q_nope = q[..., :64], q[..., 64:]
            kr, k_nope = k[..., :64], k[..., 64:]
            qr = qr * cos_p + mx.concatenate([-qr[..., 32:], qr[..., :32]], axis=-1) * sin_p
            kr = kr * cos_p + mx.concatenate([-kr[..., 32:], kr[..., :32]], axis=-1) * sin_p
            q_out = mx.concatenate([qr, q_nope], axis=-1).astype(act_dt)
            k_out = mx.concatenate([kr, k_nope], axis=-1).astype(act_dt)
            return q_out, k_out, v, gate_sig

        self._rms_rot64 = _rms_rot64
        self._rms_rot64_f32 = _rms_rot64_f32
        self._rot64_only = _rot64_only
        self._swiglu_act = _swiglu_act
        self._deltanet_decode_fused = _deltanet_decode_fused
        self._fullattn_qkv_decode_prep = _fullattn_qkv_decode_prep

        with sph_path.open("rb") as f:
            toc = {e["name"]: e for e in self.header["toc"]}

            def read_raw_mx(name: str, out_dt=mx.float32):
                e = toc[name]
                f.seek(data_base + e["offset"])
                raw = f.read(e["nbytes"])
                if e["fmt"] == "raw_fp32":
                    arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(e["shape"])
                elif e["fmt"] == "raw_fp16":
                    arr = np.frombuffer(raw, dtype=np.float16).copy().reshape(e["shape"]).astype(np.float32)
                else:
                    u32_bf = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                    arr = u32_bf.view(np.float32).copy().reshape(e["shape"])
                a = mx.array(arr).astype(out_dt)
                mx.eval(a)
                return a

            def read_q_np(name: str) -> tuple[np.ndarray, np.ndarray, int]:
                e = toc[name]
                R_s, C_s = e["stored_shape"]
                sc_g = e["scale_group"]
                f.seek(data_base + e["off_w"])
                u32 = np.frombuffer(f.read(e["len_w"]), dtype=np.uint32).copy().reshape(R_s, C_s // 8)
                f.seek(data_base + e["off_sc"])
                sc_f16 = np.frombuffer(f.read(e["len_sc"]), dtype=np.float16).copy().reshape(R_s, C_s // sc_g)
                return u32, sc_f16, sc_g

            def make_qspec(names: list[str], swz8: bool = False) -> dict[str, Any]:
                parts = [read_q_np(nm) for nm in names]
                sc_g = parts[0][2]
                assert all(p[2] == sc_g for p in parts), f"Mixed scale_group in {names}"
                u32_cat = np.concatenate([p[0] for p in parts], axis=0) if len(parts) > 1 else parts[0][0]
                gam_cat = np.concatenate([p[1] for p in parts], axis=0) if len(parts) > 1 else parts[0][1]
                if swz8 and self.sph_version == 3 and self.quant_mode == "S63_FP16" and sc_g == 64 and (u32_cat.shape[1] % 8 == 0):
                    r_orig = int(u32_cat.shape[0])
                    r_pad = ((r_orig + 7) // 8) * 8
                    if r_pad > r_orig:
                        u32_cat = np.pad(u32_cat, ((0, r_pad - r_orig), (0, 0)))
                        gam_cat = np.pad(gam_cat, ((0, r_pad - r_orig), (0, 0)))
                    n_kg = int(u32_cat.shape[1]) // 8
                    w_swz = np.ascontiguousarray(u32_cat.reshape(r_pad // 8, 8, n_kg, 8).transpose(0, 2, 1, 3))
                    sc_swz = np.ascontiguousarray(gam_cat.reshape(r_pad // 8, 8, n_kg).transpose(0, 2, 1))
                    w_mx = mx.array(w_swz)
                    sc_mx = mx.array(sc_swz, dtype=mx.float16)
                    mx.eval(w_mx, sc_mx)
                    return {
                        "w": mx.zeros((r_orig, 0), dtype=mx.uint8),
                        "w_swz": w_mx, "sc_swz": sc_mx, "r_orig": r_orig, "swz8": True,
                        "sc": None, "bi": None, "sg": sc_g, "qm": self.quant_mode,
                    }
                w_mx = mx.array(u32_cat)
                if self.sph_version == 3:
                    sc_mx = mx.array(gam_cat, dtype=mx.float16)
                    if self.quant_mode == "HI16_FP16":
                        bi_mx = (-7.5 * sc_mx.astype(mx.float32)).astype(mx.float16)
                        mx.eval(w_mx, sc_mx, bi_mx)
                    else:
                        bi_mx = None
                        mx.eval(w_mx, sc_mx)
                else:
                    sc_mx = mx.array(gam_cat).astype(mx.bfloat16)
                    bi_mx = (-8.0 * sc_mx.astype(mx.float32)).astype(mx.bfloat16)
                    mx.eval(w_mx, sc_mx, bi_mx)
                return {"w": w_mx, "sc": sc_mx, "bi": bi_mx, "sg": sc_g, "qm": self.quant_mode}

            print(f"[METAL-TURBO] Loading {sph_path.name} ({sph_path.stat().st_size/(1024**3):.3f} GiB) directly in 4-bit {self.quant_mode} (v{self.sph_version})...", flush=True)
            self.embed_q = make_qspec(["embed_tokens"], swz8=False)
            self.lm_head_q = make_qspec(["lm_head"], swz8=True)
            self.final_ln = read_raw_mx("final_ln", mx.float32)

            self.layers: list[dict[str, Any]] = []
            for l in range(N_LAYERS):
                is_full = (l in FULL_LAYERS)
                lp: dict[str, Any] = {
                    "is_full": is_full,
                    "in_ln": read_raw_mx(f"L{l}.in_ln", mx.float32),
                    "po_ln": read_raw_mx(f"L{l}.po_ln", mx.float32),
                    "w_gu": make_qspec([f"L{l}.wg", f"L{l}.wu"], swz8=True),
                    "wd": make_qspec([f"L{l}.wd"], swz8=False),
                }
                if is_full:
                    lp.update({
                        "qn": read_raw_mx(f"L{l}.qn", mx.float32),
                        "kn": read_raw_mx(f"L{l}.kn", mx.float32),
                        "w_qkv": make_qspec([f"L{l}.wq", f"L{l}.wk", f"L{l}.wv"], swz8=True),
                        "wo": make_qspec([f"L{l}.wo"], swz8=True),
                    })
                else:
                    a_log = read_raw_mx(f"L{l}.A_log", mx.float32)
                    wa = read_raw_mx(f"L{l}.wa", mx.float32)
                    wb = read_raw_mx(f"L{l}.wb", mx.float32)
                    w_ab = mx.concatenate([wa, wb], axis=0)
                    mx.eval(w_ab)
                    cw_key = f"L{l}.conv_w" if f"L{l}.conv_w" in toc else f"L{l}.cw"
                    dt_key = f"L{l}.dt_bias" if f"L{l}.dt_bias" in toc else f"L{l}.dt_b"
                    lp.update({
                        "w_qkvz": make_qspec([f"L{l}.wqkv", f"L{l}.wz"], swz8=True),
                        "w_ab_T": w_ab.T,
                        "wout": make_qspec([f"L{l}.wout"], swz8=True),
                        "cw": read_raw_mx(cw_key, act_dt),
                        "neg_exp_A": (-mx.exp(a_log))[None, :],
                        "dt_b": read_raw_mx(dt_key, mx.float32)[None, :],
                        "la_n": read_raw_mx(f"L{l}.la_n", mx.float32),
                    })
                self.layers.append(lp)

        gc.collect()
        mx.clear_cache()
        act_gib = mx.get_active_memory() / (1024**3) if hasattr(mx, "get_active_memory") else mx.metal.get_active_memory() / (1024**3)
        self.resident_gib = act_gib
        print(f"[METAL-TURBO] Ready in {time.time()-t0:.2f}s | Resident Unified Memory = {act_gib:.3f} GiB!", flush=True)

    @staticmethod
    def build_rope_tables_mx(mx_mod, max_seq: int):
        inv_f64 = 1.0 / (ROPE_BASE ** (np.arange(0, ROTARY_DIM, 2, dtype=np.float64) / ROTARY_DIM))
        t_f64 = np.outer(np.arange(max_seq, dtype=np.float64), inv_f64)
        emb_f64 = np.concatenate([t_f64, t_f64], axis=-1)
        cos_tbl = mx_mod.array(np.cos(emb_f64).astype(np.float32))
        sin_tbl = mx_mod.array(np.sin(emb_f64).astype(np.float32))
        mx_mod.eval(cos_tbl, sin_tbl)
        return cos_tbl, sin_tbl

    def get_rope_tables_mx(self, min_seq: int):
        """Return cached RoPE cos/sin tables of length >= min_seq (avoids per-request FP64 rebuild)."""
        cached = getattr(self, "_rope_cache_mx", None)
        if cached is not None and cached[0] >= min_seq:
            return cached[1], cached[2]
        cap = max(int(min_seq), 4096)
        # Round up to next multiple of 4096 to avoid repeated reallocs across growing agent turns
        cap = ((cap + 4095) // 4096) * 4096
        cos_tbl, sin_tbl = self.build_rope_tables_mx(self.mx, cap)
        self._rope_cache_mx = (cap, cos_tbl, sin_tbl)
        return cos_tbl, sin_tbl

    def _dequant_s63_rows_mx(self, w_u32, sc_f16, sg: int):
        """Exact FP16 LUT16 dequantization for S63_FP16 rows [R, C//8] -> [R, C] float16."""
        mx = self.mx
        R, cw = int(w_u32.shape[0]), int(w_u32.shape[1])
        C = cw * 8
        shifts = mx.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=mx.uint32)
        mask15 = mx.array(0xF, dtype=mx.uint32)
        nib = ((w_u32[..., None] >> shifts) & mask15).reshape(R, C // sg, sg)
        vals = mx.take(self.lut16_mx, nib.astype(mx.int32), axis=0)
        return (vals * sc_f16[..., None]).reshape(R, C)

    def embed_lookup(self, idx_arr):
        mx = self.mx
        orig_sh = idx_arr.shape
        flat = idx_arr.reshape(-1)
        eq = self.embed_q
        w_sub = eq["w"][flat]
        sc_sub = eq["sc"][flat]
        if eq.get("qm") == "S63_FP16":
            rot = self._dequant_s63_rows_mx(w_sub, sc_sub, eq["sg"])
        else:
            bi_sub = eq["bi"][flat]
            rot = mx.dequantize(w_sub, scales=sc_sub, biases=bi_sub, group_size=eq["sg"], bits=4, mode="affine").astype(self.act_dtype)
        emb = self._rot64_only(rot, self.h64_mx)
        return emb.reshape(*orig_sh, D_MODEL)

    def _get_s63_mtok_kern(self, kdim: int, m_tok: int):
        key = (int(kdim), int(m_tok))
        if key not in self._kern_s63_mtok:
            self._kern_s63_mtok[key] = self.mx.fast.metal_kernel(
                name=f"sph3_s63_row_k{kdim}_m{m_tok}",
                input_names=["x_in", "w_u32", "gam"],
                output_names=["y_out"],
                header=self._s63_lut_header,
                source=(
                    _METAL_S63_ROW_MTOK_SRC_TEMPLATE
                    .replace("LUT_DECL", "")
                    .replace("K_DIM", str(kdim))
                    .replace("M_TOK", str(m_tok))
                ),
            )
        return self._kern_s63_mtok[key]

    def qmm_rot_in(self, xr, qspec: dict[str, Any]):
        mx = self.mx
        qm = qspec.get("qm", "SPH15_V2")
        if qm == "S63_FP16":
            in_was_f32 = (xr.dtype == mx.float32)
            orig_sh = xr.shape
            C = int(orig_sh[-1])
            M = int(xr.size // C)
            xr_h = xr.reshape(M, C) if xr.dtype == mx.float16 else xr.astype(mx.float16).reshape(M, C)
            if qspec.get("swz8"):
                R = int(qspec["r_orig"])
                n_rblk = int(qspec["w_swz"].shape[0])
                lut_t = tuple(float(v) for v in qspec["lut16"]) if qspec.get("lut16") else self._s63_lut_tuple
                if M <= 8:
                    k_key = (C, R, M, lut_t)
                    kern = self._kern_swz8_qmv.get(k_key)
                    if kern is None:
                        hdr = "constant half C_LUT[16] = {" + ", ".join(f"half({v:.6f}h)" for v in lut_t) + "};\n"
                        kern = mx.fast.metal_kernel(
                            name=f"sph_swz8_qmv_k{C}_r{R}_m{M}",
                            input_names=["x_in", "w_swz", "g_swz"],
                            output_names=["y_out"],
                            header=hdr,
                            source=_SPH_QUAD_SWZ8_U4_SRC.replace("K_DIM", str(C)).replace("N_ROWS_ORIG", str(R)).replace("M_TOK", str(M)),
                        )
                        self._kern_swz8_qmv[k_key] = kern
                    n_tg = (n_rblk + 1) // 2
                    y = kern(
                        inputs=[xr_h, qspec["w_swz"], qspec["sc_swz"]],
                        grid=(32, n_tg * 2, 1),
                        threadgroup=(32, 2, 1),
                        output_shapes=[(M, R)],
                        output_dtypes=[mx.float16],
                    )[0]
                else:
                    p_key = (C, R, lut_t)
                    pkern = self._kern_swz8_pr.get(p_key)
                    if pkern is None:
                        hdr = "#include <metal_simdgroup_matrix>\nconstant half C_LUT[16] = {" + ", ".join(f"half({v:.6f}h)" for v in lut_t) + "};\n"
                        pkern = mx.fast.metal_kernel(
                            name=f"sph_swz8_pr_k{C}_r{R}",
                            input_names=["x_in", "w_swz", "g_swz"],
                            output_names=["y_out"],
                            header=hdr,
                            source=_SPH_SWZ8_PREFILL_U4_SRC.replace("K_DIM", str(C)).replace("N_ROWS_ORIG", str(R)).replace("BM_VAL", "64"),
                        )
                        self._kern_swz8_pr[p_key] = pkern
                    gx = ((n_rblk + 3) // 4) * 32
                    gy = ((M + 63) // 64) * 4
                    y = pkern(
                        inputs=[xr_h, qspec["w_swz"], qspec["sc_swz"]],
                        grid=(gx, gy, 1),
                        threadgroup=(32, 4, 1),
                        output_shapes=[(M, R)],
                        output_dtypes=[mx.float16],
                    )[0]
                y = y.reshape(*orig_sh[:-1], R)
                return y.astype(mx.float32) if in_was_f32 else y
            R = int(qspec["w"].shape[0])
            if C in self._kern_s63_rows and qspec["sg"] == 64 and M <= 16:
                grid_x = ((R + 7) // 8) * 32
                if M == 1:
                    y = self._kern_s63_rows[C](
                        inputs=[xr_h, qspec["w"], qspec["sc"]],
                        grid=(grid_x, 4, 1),
                        threadgroup=(32, 4, 1),
                        output_shapes=[(1, R)],
                        output_dtypes=[mx.float16],
                    )[0]
                elif M == 2:
                    y = self._kern_s63_m2[C](
                        inputs=[xr_h, qspec["w"], qspec["sc"]],
                        grid=(grid_x, 4, 1),
                        threadgroup=(32, 4, 1),
                        output_shapes=[(2, R)],
                        output_dtypes=[mx.float16],
                    )[0]
                elif M in (3, 4, 6, 8):
                    kern = self._get_s63_mtok_kern(C, M)
                    y = kern(
                        inputs=[xr_h, qspec["w"], qspec["sc"]],
                        grid=(grid_x, 8, 1),
                        threadgroup=(32, 8, 1),
                        output_shapes=[(M, R)],
                        output_dtypes=[mx.float16],
                    )[0]
                else:
                    # Split M in {5, 7, 9..16} into zero-unpack fused chunks (4 / remainder)
                    chunks = []
                    pos = 0
                    while pos < M:
                        rem = M - pos
                        step = 4 if rem >= 4 else rem
                        if step == 1:
                            yk = self._kern_s63_rows[C](
                                inputs=[xr_h[pos : pos + 1], qspec["w"], qspec["sc"]],
                                grid=(grid_x, 4, 1), threadgroup=(32, 4, 1),
                                output_shapes=[(1, R)], output_dtypes=[mx.float16],
                            )[0]
                        elif step == 2:
                            yk = self._kern_s63_m2[C](
                                inputs=[xr_h[pos : pos + 2], qspec["w"], qspec["sc"]],
                                grid=(grid_x, 4, 1), threadgroup=(32, 4, 1),
                                output_shapes=[(2, R)], output_dtypes=[mx.float16],
                            )[0]
                        else:
                            yk = self._get_s63_mtok_kern(C, step)(
                                inputs=[xr_h[pos : pos + step], qspec["w"], qspec["sc"]],
                                grid=(grid_x, 8, 1), threadgroup=(32, 8, 1),
                                output_shapes=[(step, R)], output_dtypes=[mx.float16],
                            )[0]
                        chunks.append(yk)
                        pos += step
                    y = mx.concatenate(chunks, axis=0)
            else:
                # Long prefill (M > 16): chunked FP16 LUT16 dequant + AMX mx.matmul (caps temp VRAM <= 0.25 GiB!)
                chunk_r = 32768
                if R <= chunk_r:
                    W_h = self._dequant_s63_rows_mx(qspec["w"], qspec["sc"], qspec["sg"])
                    y = mx.matmul(xr_h, W_h.T)
                else:
                    parts = []
                    for r0 in range(0, R, chunk_r):
                        r1 = min(R, r0 + chunk_r)
                        W_h = self._dequant_s63_rows_mx(qspec["w"][r0:r1], qspec["sc"][r0:r1], qspec["sg"])
                        parts.append(mx.matmul(xr_h, W_h.T))
                    y = mx.concatenate(parts, axis=-1)
            y = y.reshape(*orig_sh[:-1], R)
            return y.astype(mx.float32) if in_was_f32 else y

        if qm == "HI16_FP16":
            in_was_f32 = (xr.dtype == mx.float32)
            xr_q = xr if xr.dtype == mx.float16 else xr.astype(mx.float16)
            y = mx.quantized_matmul(
                xr_q, qspec["w"], scales=qspec["sc"], biases=qspec["bi"],
                transpose=True, group_size=qspec["sg"], bits=4, mode="affine",
            )
            return y.astype(mx.float32) if in_was_f32 else y

        return mx.quantized_matmul(
            xr, qspec["w"], scales=qspec["sc"], biases=qspec["bi"],
            transpose=True, group_size=qspec["sg"], bits=4, mode="affine",
        )

    def wdown_forward(self, c_act, wd_spec: dict[str, Any]):
        mx = self.mx
        qm = wd_spec.get("qm", "SPH15_V2")
        # Fast custom Split-K=4 Metal kernel for single-stream decode (c_act numel == 12288)!
        if c_act.size == D_FFN:
            kern = self._kern_wd128 if wd_spec["sg"] == 128 else self._kern_wd64
            parts = kern(
                inputs=[c_act.reshape(1, D_FFN), wd_spec["w"], wd_spec["sc"]],
                grid=(64 * 256, 4, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(4, D_MODEL)],
                output_dtypes=[mx.float32],
            )[0]
            y_had = mx.sum(parts, axis=0, keepdims=True).astype(self.act_dtype)
            return self._rot64_only(y_had, self.h64_mx).reshape(*c_act.shape[:-1], D_MODEL)

        if qm == "S63_FP16":
            orig_sh = c_act.shape
            M = int(c_act.size // D_FFN)
            c_2d = c_act.reshape(M, D_FFN)
            if M <= 16 and wd_spec["sg"] == 64 and self._kern_wd4_s63_64 is not None:
                rows = []
                pos = 0
                while pos < M:
                    if M - pos >= 4:
                        parts = self._kern_wd4_s63_64(
                            inputs=[c_2d[pos : pos + 4], wd_spec["w"], wd_spec["sc"]],
                            grid=(64 * 256, 4, 1),
                            threadgroup=(256, 1, 1),
                            output_shapes=[(4, 4, D_MODEL)],
                            output_dtypes=[mx.float32],
                        )[0]
                        rows.append(mx.sum(parts, axis=0).astype(mx.float16))
                        pos += 4
                    else:
                        parts = self._kern_wd64(
                            inputs=[c_2d[pos : pos + 1], wd_spec["w"], wd_spec["sc"]],
                            grid=(64 * 256, 4, 1),
                            threadgroup=(256, 1, 1),
                            output_shapes=[(4, D_MODEL)],
                            output_dtypes=[mx.float32],
                        )[0]
                        rows.append(mx.sum(parts, axis=0, keepdims=True).astype(mx.float16))
                        pos += 1
                y_had = mx.concatenate(rows, axis=0).reshape(*orig_sh[:-1], D_MODEL)
            else:
                # Long prefill (M > 16): FP16 LUT16 dequant [12288, 4096] (96 MiB) + AMX mx.matmul
                WdT_h = self._dequant_s63_rows_mx(wd_spec["w"], wd_spec["sc"], wd_spec["sg"])
                c_h = c_2d if c_2d.dtype == mx.float16 else c_2d.astype(mx.float16)
                y_had = mx.matmul(c_h, WdT_h).reshape(*orig_sh[:-1], D_MODEL)
            return self._rot64_only(y_had, self.h64_mx)

        # Batched / multi-token prefill path (v2.1 & HI16_FP16):
        c_q = c_act if c_act.dtype == wd_spec["sc"].dtype else c_act.astype(wd_spec["sc"].dtype)
        y_had = mx.quantized_matmul(
            c_q, wd_spec["w"], scales=wd_spec["sc"], biases=wd_spec["bi"],
            transpose=False, group_size=wd_spec["sg"], bits=4, mode="affine",
        )
        return self._rot64_only(y_had, self.h64_mx)

    def prefill_logits_only(self, prompt_ids: list[int]):
        """Exact single-prompt prefill returning final-token float32 logits (for numerical parity verification)."""
        mx = self.mx
        Tp = len(prompt_ids)
        idx = mx.array(prompt_ids, dtype=mx.int32)
        h = self.embed_lookup(idx)[None, :, :]
        for l, lp in enumerate(self.layers):
            x, xr = self._rms_rot64(h, lp["in_ln"], self.h64_mx)
            if lp["is_full"]:
                qkv = self.qmm_rot_in(xr, lp["w_qkv"])
                qg = qkv[..., :8192].reshape(1, Tp, N_ATTN_HEADS, 512)
                q = mx.fast.rms_norm(qg[..., :256], lp["qn"], RMS_EPS).transpose(0, 2, 1, 3)
                gate_a = qg[..., 256:].reshape(1, Tp, D_MODEL)
                k = mx.fast.rms_norm(qkv[..., 8192:9216].reshape(1, Tp, N_KV_HEADS, ATTN_HD), lp["kn"], RMS_EPS).transpose(0, 2, 1, 3)
                v = qkv[..., 9216:10240].reshape(1, Tp, N_KV_HEADS, ATTN_HD).transpose(0, 2, 1, 3)
                q = mx.fast.rope(q, dims=ROTARY_DIM, traditional=False, base=ROPE_BASE, scale=1.0, offset=0).astype(self.act_dtype)
                k = mx.fast.rope(k, dims=ROTARY_DIM, traditional=False, base=ROPE_BASE, scale=1.0, offset=0).astype(self.act_dtype)
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=ATTN_SCALE, mask="causal" if Tp > 1 else None)
                att = att.transpose(0, 2, 1, 3).reshape(1, Tp, D_MODEL) * mx.sigmoid(gate_a)
                y_a = self.qmm_rot_in(self._rot64_only(att, self.h64_mx), lp["wo"])
            else:
                qkvz = self.qmm_rot_in(xr, lp["w_qkvz"])
                qkv = qkvz[..., :8192]
                z = qkvz[..., 8192:].reshape(1, Tp, DN_VAL_HEADS, DN_HD)
                ab = mx.matmul(x, lp["w_ab_T"])
                a_raw, b_raw = ab[..., :32], ab[..., 32:]
                pad3 = mx.zeros((1, 3, 8192), dtype=qkv.dtype)
                xp = mx.concatenate([pad3, qkv], axis=1)
                cw = lp["cw"]
                co = (
                    xp[:, 0:Tp, :] * cw[:, 0][None, None, :]
                    + xp[:, 1:Tp+1, :] * cw[:, 1][None, None, :]
                    + xp[:, 2:Tp+2, :] * cw[:, 2][None, None, :]
                    + xp[:, 3:Tp+3, :] * cw[:, 3][None, None, :]
                )
                ca = co * mx.sigmoid(co)
                qr = mx.repeat(ca[:, :, :2048].reshape(1, Tp, 16, 1, 128).astype(mx.float32), 2, axis=3).reshape(1, Tp, 32, 128)
                kr = mx.repeat(ca[:, :, 2048:4096].reshape(1, Tp, 16, 1, 128).astype(mx.float32), 2, axis=3).reshape(1, Tp, 32, 128)
                vr = ca[:, :, 4096:].reshape(1, Tp, 32, 128).astype(mx.float32)
                qr = qr * mx.rsqrt(mx.sum(qr * qr, axis=-1, keepdims=True) + RMS_EPS) * DN_Q_SCALE
                kr = kr * mx.rsqrt(mx.sum(kr * kr, axis=-1, keepdims=True) + RMS_EPS)
                xsp = a_raw + lp["dt_b"][None, :, :]
                sp_v = mx.maximum(xsp, 0.0) + mx.log1p(mx.exp(-mx.abs(xsp)))
                g_log = lp["neg_exp_A"][None, :, :] * sp_v
                bet = mx.sigmoid(b_raw)
                core, _ = self._deltanet_prefill_chunkwise_mx(qr, kr, vr, g_log, bet, chunk_size=64)
                normed = mx.fast.rms_norm(core, lp["la_n"], RMS_EPS)
                zf = z.astype(mx.float32)
                gated = (normed * (zf * mx.sigmoid(zf))).astype(self.act_dtype).reshape(1, Tp, D_MODEL)
                y_a = self.qmm_rot_in(self._rot64_only(gated, self.h64_mx), lp["wout"])
            h = h + y_a
            _, xfr = self._rms_rot64(h, lp["po_ln"], self.h64_mx)
            c_act = self._swiglu_act(self.qmm_rot_in(xfr, lp["w_gu"]))
            h = h + self.wdown_forward(c_act, lp["wd"])
            mx.eval(h)

        _, hlr = self._rms_rot64_f32(h[:, -1:, :], self.final_ln, self.h64_f32)
        logits = self.qmm_rot_in(hlr[:, 0, :], self.lm_head_q)
        mx.eval(logits)
        return np.array(logits[0], dtype=np.float32)

    @staticmethod
    def _block_dc_unit_lower_inv_mx(mx, M_pad, P: int):
        """Exact 2x2 Block Divide-and-Conquer inverse on [..., P, P] unit-lower-triangular tensor."""
        lead = M_pad.shape[:-2]
        cur = mx.ones((*lead, P, 1, 1), dtype=mx.float32)
        bsz = 1
        while bsz < P:
            npairs = P // (2 * bsz)
            eye_p = mx.eye(npairs, dtype=mx.float32).reshape(*(1 for _ in lead), npairs, 1, npairs, 1)
            diag_2b = mx.sum(M_pad.reshape(*lead, npairs, 2 * bsz, npairs, 2 * bsz) * eye_p, axis=-2)
            L21 = diag_2b[..., bsz:, :bsz]
            pair = cur.reshape(*lead, npairs, 2, bsz, bsz)
            i11, i22 = pair[..., 0, :, :], pair[..., 1, :, :]
            bl = -mx.matmul(mx.matmul(i22, L21), i11)
            z_blk = mx.zeros_like(i11)
            cur = mx.concatenate(
                [mx.concatenate([i11, z_blk], axis=-1), mx.concatenate([bl, i22], axis=-1)],
                axis=-2,
            )
            bsz *= 2
        return cur[..., 0, :, :]

    def _deltanet_prefill_chunkwise_mx(self, q, k, v, g_log, beta, chunk_size: int = 64, S_init=None):
        """
        Exact WY Block-Divide-and-Conquer parallel GatedDeltaNet prefill on Apple Silicon Metal:
        Computes intra-chunk `(I + A)^-1` across ALL full 64-token chunks simultaneously in `[B, H, N_full, 64, 64]`,
        then propagates exact `FP32` state `S` across chunks (`<= 4.0e-6` error up to `L = 31,008`!).
        Supports `S_init` for exact outer-chunked prefill and prefix-cache continuation.
        """
        mx = self.mx
        B, T, H, Dk = q.shape
        Dv = v.shape[-1]
        S = mx.zeros((B, H, Dk, Dv), dtype=mx.float32) if S_init is None else S_init
        if T <= 8:
            dec = mx.exp(g_log)
            outs = []
            for t in range(T):
                S_dec = S * dec[:, t, :, None, None]
                kv_mem = mx.sum(S_dec * k[:, t, :, :, None], axis=-2)
                delta = (v[:, t] - kv_mem) * beta[:, t, :, None]
                S = S_dec + k[:, t, :, :, None] * delta[:, :, None, :]
                outs.append(mx.sum(S * q[:, t, :, :, None], axis=-2))
            return mx.stack(outs, axis=1), S

        q_h = q.transpose(0, 2, 1, 3)
        k_h = k.transpose(0, 2, 1, 3)
        v_h = v.transpose(0, 2, 1, 3)
        g_h = g_log.transpose(0, 2, 1)
        b_h = beta.transpose(0, 2, 1)
        out_chunks = []

        n_full = T // chunk_size
        if n_full > 0:
            T_full = n_full * chunk_size
            qc_a = q_h[:, :, :T_full, :].reshape(B, H, n_full, chunk_size, Dk)
            kc_a = k_h[:, :, :T_full, :].reshape(B, H, n_full, chunk_size, Dk)
            vc_a = v_h[:, :, :T_full, :].reshape(B, H, n_full, chunk_size, Dv)
            gc_a = g_h[:, :, :T_full].reshape(B, H, n_full, chunk_size)
            bc_a = b_h[:, :, :T_full].reshape(B, H, n_full, chunk_size)

            L_a = mx.cumsum(gc_a, axis=-1)
            idx = mx.arange(chunk_size, dtype=mx.int32)
            tril = (idx[:, None] >= idx[None, :])[None, None, None, :, :]
            stril = (idx[:, None] > idx[None, :])[None, None, None, :, :]
            diff_a = mx.where(tril, L_a[..., :, None] - L_a[..., None, :], 0.0)
            gamma_a = mx.where(tril, mx.exp(diff_a), 0.0)
            kk_a = mx.matmul(kc_a, kc_a.transpose(0, 1, 2, 4, 3))
            A_a = mx.where(stril, bc_a[..., :, None] * gamma_a * kk_a, 0.0)
            eye_a = mx.eye(chunk_size, dtype=mx.float32)[None, None, None, :, :]
            M_inv_a = self._block_dc_unit_lower_inv_mx(mx, eye_a + A_a, chunk_size)

            exp_L_a = mx.exp(L_a)
            U_a = mx.matmul(M_inv_a, vc_a * bc_a[..., :, None])
            W_a = mx.matmul(M_inv_a, kc_a * (bc_a * exp_L_a)[..., :, None])
            qk_a = mx.matmul(qc_a, kc_a.transpose(0, 1, 2, 4, 3)) * gamma_a
            q_exp_a = qc_a * exp_L_a[..., :, None]
            L_last_a = L_a[..., -1:]
            k_rem_t_a = (kc_a * mx.exp(L_last_a - L_a)[..., :, None]).transpose(0, 1, 2, 4, 3)
            dec_last_a = mx.exp(L_last_a)[..., None]
            mx.eval(U_a, W_a, qk_a, q_exp_a, k_rem_t_a, dec_last_a)

            for ci in range(n_full):
                U_c = U_a[:, :, ci]
                W_c = W_a[:, :, ci]
                delta_c = U_c - mx.matmul(W_c, S)
                out_c = mx.matmul(q_exp_a[:, :, ci], S) + mx.matmul(qk_a[:, :, ci], delta_c)
                out_chunks.append(out_c.transpose(0, 2, 1, 3))
                S = S * dec_last_a[:, :, ci] + mx.matmul(k_rem_t_a[:, :, ci], delta_c)
                if (ci + 1) % 16 == 0:
                    mx.eval(S)

        if T > n_full * chunk_size:
            start = n_full * chunk_size
            C = T - start
            qc = q_h[:, :, start:T, :]
            kc = k_h[:, :, start:T, :]
            vc = v_h[:, :, start:T, :]
            gc_t = g_h[:, :, start:T]
            bc = b_h[:, :, start:T]

            L = mx.cumsum(gc_t, axis=-1)
            idx = mx.arange(C, dtype=mx.int32)
            tril = idx[:, None] >= idx[None, :]
            stril = idx[:, None] > idx[None, :]
            diff = mx.where(tril[None, None, :, :], L[:, :, :, None] - L[:, :, None, :], 0.0)
            gamma = mx.where(tril[None, None, :, :], mx.exp(diff), 0.0)
            kk = mx.matmul(kc, kc.transpose(0, 1, 3, 2))
            A = mx.where(stril[None, None, :, :], bc[:, :, :, None] * gamma * kk, 0.0)
            P = 1
            while P < C:
                P *= 2
            if C < P:
                A_pad = mx.zeros((B, H, P, P), dtype=mx.float32)
                A_pad[:, :, :C, :C] = A
                M_pad = mx.eye(P, dtype=mx.float32)[None, None, :, :] + A_pad
            else:
                M_pad = mx.eye(C, dtype=mx.float32)[None, None, :, :] + A
            M_inv = self._block_dc_unit_lower_inv_mx(mx, M_pad, P)[:, :, :C, :C]

            exp_L = mx.exp(L)
            U = mx.matmul(M_inv, vc * bc[:, :, :, None])
            W = mx.matmul(M_inv, kc * (bc * exp_L)[:, :, :, None])
            delta_c = U - mx.matmul(W, S)
            qk = mx.matmul(qc, kc.transpose(0, 1, 3, 2)) * gamma
            out_c = mx.matmul(qc * exp_L[:, :, :, None], S) + mx.matmul(qk, delta_c)
            out_chunks.append(out_c.transpose(0, 2, 1, 3))
            L_last = L[:, :, -1:]
            exp_rem = mx.exp(L_last - L)
            S = S * mx.exp(L_last)[:, :, :, None] + mx.matmul(
                (kc * exp_rem[:, :, :, None]).transpose(0, 1, 3, 2), delta_c
            )

        mx.eval(S)
        return mx.concatenate(out_chunks, axis=1), S

    def _prefill_one_into_slot(
        self,
        pids_1d: list[int],
        slot_b: int,
        k_cache_flat: list,
        v_cache_flat: list,
        max_seq: int,
        S_states: list,
        conv_hist: list,
        full_map: dict[int, int],
        dn_map: dict[int, int],
        return_all_hidden: bool = False,
        cancel_event: Any = None,
        start_pos: int = 0,
        prefill_chunk: int = 1024,
    ):
        """
        Outer-chunked exact prefill (`<= 180 MiB` peak temp RAM even at 32K, zero swap on 32 GiB Mac!)
        supporting `start_pos > 0` prefix-cache continuation and mid-prefill `cancel_event`.
        Returns `(logits_f32_np, last_h_mx | all_h_mx)`.
        """
        mx = self.mx
        Tp = len(pids_1d)
        chunk_sz = max(64, int(prefill_chunk))
        neg_inf_val = -60000.0 if self.act_dtype == mx.float16 else -1.0e9
        zero_dt = mx.array(0.0, dtype=self.act_dtype)
        ninf_dt = mx.array(neg_inf_val, dtype=self.act_dtype)
        all_h_chunks: list = []
        last_h_chunk = None

        for c0 in range(0, Tp, chunk_sz):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Generation cancelled during prefill.")
            c1 = min(Tp, c0 + chunk_sz)
            Tc = c1 - c0
            g0 = start_pos + c0
            g1 = start_pos + c1

            idx = mx.array(pids_1d[c0:c1], dtype=mx.int32)
            h = self.embed_lookup(idx)[None, :, :]
            if g0 > 0:
                q_pos_c = mx.arange(g0, g1, dtype=mx.int32)[:, None]
                k_pos_c = mx.arange(0, g1, dtype=mx.int32)[None, :]
                m_causal_c = mx.where(k_pos_c <= q_pos_c, zero_dt, ninf_dt)[None, None, :, :]
            else:
                m_causal_c = None

            for l, lp in enumerate(self.layers):
                if cancel_event is not None and (l & 3) == 0 and cancel_event.is_set():
                    raise InterruptedError("Generation cancelled during prefill.")
                x, xr = self._rms_rot64(h, lp["in_ln"], self.h64_mx)
                if lp["is_full"]:
                    fi = full_map[l]
                    qkv = self.qmm_rot_in(xr, lp["w_qkv"])
                    qg = qkv[..., :8192].reshape(1, Tc, N_ATTN_HEADS, 512)
                    q = mx.fast.rms_norm(qg[..., :256], lp["qn"], RMS_EPS).transpose(0, 2, 1, 3)
                    gate_a = qg[..., 256:].reshape(1, Tc, D_MODEL)
                    k = mx.fast.rms_norm(qkv[..., 8192:9216].reshape(1, Tc, N_KV_HEADS, ATTN_HD), lp["kn"], RMS_EPS).transpose(0, 2, 1, 3)
                    v = qkv[..., 9216:10240].reshape(1, Tc, N_KV_HEADS, ATTN_HD).transpose(0, 2, 1, 3)
                    q = mx.fast.rope(q, dims=ROTARY_DIM, traditional=False, base=ROPE_BASE, scale=1.0, offset=g0).astype(self.act_dtype)
                    k = mx.fast.rope(k, dims=ROTARY_DIM, traditional=False, base=ROPE_BASE, scale=1.0, offset=g0).astype(self.act_dtype)
                    for h_kv in range(N_KV_HEADS):
                        r0 = (slot_b * N_KV_HEADS + h_kv) * max_seq
                        k_cache_flat[fi][r0 + g0 : r0 + g1] = k[0, h_kv]
                        v_cache_flat[fi][r0 + g0 : r0 + g1] = v[0, h_kv]
                    if g0 == 0:
                        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=ATTN_SCALE, mask="causal" if Tc > 1 else None)
                    else:
                        B_tot = int(k_cache_flat[fi].shape[0] // (N_KV_HEADS * max_seq))
                        k_all = k_cache_flat[fi].reshape(B_tot, N_KV_HEADS, max_seq, ATTN_HD)[slot_b : slot_b + 1, :, :g1, :]
                        v_all = v_cache_flat[fi].reshape(B_tot, N_KV_HEADS, max_seq, ATTN_HD)[slot_b : slot_b + 1, :, :g1, :]
                        att = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=ATTN_SCALE, mask=m_causal_c)
                    att = att.transpose(0, 2, 1, 3).reshape(1, Tc, D_MODEL) * mx.sigmoid(gate_a)
                    y_a = self.qmm_rot_in(self._rot64_only(att, self.h64_mx), lp["wo"])
                else:
                    di = dn_map[l]
                    qkvz = self.qmm_rot_in(xr, lp["w_qkvz"])
                    qkv = qkvz[..., :8192]
                    z = qkvz[..., 8192:].reshape(1, Tc, DN_VAL_HEADS, DN_HD)
                    ab = mx.matmul(x, lp["w_ab_T"])
                    a_raw, b_raw = ab[..., :32], ab[..., 32:]
                    pad3 = mx.zeros((1, 3, 8192), dtype=qkv.dtype) if g0 == 0 else conv_hist[di][slot_b : slot_b + 1]
                    xp = mx.concatenate([pad3, qkv], axis=1)
                    cw = lp["cw"]
                    co = (
                        xp[:, 0:Tc, :] * cw[:, 0][None, None, :]
                        + xp[:, 1:Tc+1, :] * cw[:, 1][None, None, :]
                        + xp[:, 2:Tc+2, :] * cw[:, 2][None, None, :]
                        + xp[:, 3:Tc+3, :] * cw[:, 3][None, None, :]
                    )
                    conv_hist[di][slot_b : slot_b + 1] = xp[:, Tc : Tc + 3, :]
                    ca = co * mx.sigmoid(co)
                    qr = mx.repeat(ca[:, :, :2048].reshape(1, Tc, 16, 1, 128).astype(mx.float32), 2, axis=3).reshape(1, Tc, 32, 128)
                    kr = mx.repeat(ca[:, :, 2048:4096].reshape(1, Tc, 16, 1, 128).astype(mx.float32), 2, axis=3).reshape(1, Tc, 32, 128)
                    vr = ca[:, :, 4096:].reshape(1, Tc, 32, 128).astype(mx.float32)
                    qr = qr * mx.rsqrt(mx.sum(qr * qr, axis=-1, keepdims=True) + RMS_EPS) * DN_Q_SCALE
                    kr = kr * mx.rsqrt(mx.sum(kr * kr, axis=-1, keepdims=True) + RMS_EPS)
                    xsp = a_raw + lp["dt_b"][None, :, :]
                    sp_v = mx.maximum(xsp, 0.0) + mx.log1p(mx.exp(-mx.abs(xsp)))
                    g_log = lp["neg_exp_A"][None, :, :] * sp_v
                    bet = mx.sigmoid(b_raw)
                    S_in_c = None if g0 == 0 else S_states[di][slot_b : slot_b + 1]
                    core, S_b = self._deltanet_prefill_chunkwise_mx(qr, kr, vr, g_log, bet, S_init=S_in_c)
                    S_states[di][slot_b : slot_b + 1] = S_b
                    normed = mx.fast.rms_norm(core, lp["la_n"], RMS_EPS)
                    zf = z.astype(mx.float32)
                    gated = (normed * (zf * mx.sigmoid(zf))).astype(self.act_dtype).reshape(1, Tc, D_MODEL)
                    y_a = self.qmm_rot_in(self._rot64_only(gated, self.h64_mx), lp["wout"])
                h = h + y_a
                _, xfr = self._rms_rot64(h, lp["po_ln"], self.h64_mx)
                c_act = self._swiglu_act(self.qmm_rot_in(xfr, lp["w_gu"]))
                h = h + self.wdown_forward(c_act, lp["wd"])
                if Tc >= 256 and ((l + 1) % 2 == 0):
                    mx.eval(h)

            mx.eval(h, k_cache_flat, v_cache_flat, S_states, conv_hist)
            if return_all_hidden:
                all_h_chunks.append(h)
            last_h_chunk = h

        assert last_h_chunk is not None
        h_out = (mx.concatenate(all_h_chunks, axis=1) if len(all_h_chunks) > 1 else all_h_chunks[0]) if return_all_hidden else last_h_chunk[:, -1:, :]
        _, hlr = self._rms_rot64_f32(last_h_chunk[:, -1:, :], self.final_ln, self.h64_f32)
        logits = self.qmm_rot_in(hlr[:, 0, :], self.lm_head_q)
        mx.eval(logits, h_out)
        logits_np = np.array(logits[0], dtype=np.float32)
        if Tp > chunk_sz:
            gc.collect()
            mx.clear_cache()
        return logits_np, h_out

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 256,
        ignore_eos: bool = False,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        stop: list[str] | None = None,
        on_token: Any = None,
        cancel_event: Any = None,
    ) -> list[dict[str, Any]]:
        mx = self.mx
        B = len(prompts)
        pids = [self.tok.encode(p, add_special_tokens=False).ids for p in prompts]
        lens = [len(x) for x in pids]
        max_p = max(lens)
        max_seq = max_p + max_new_tokens + 8
        is_pure_greedy = (temperature <= 1e-7 and presence_penalty == 0.0)
        stop_list = [s for s in (stop or []) if isinstance(s, str) and s]
        max_stop_len = max((len(s) for s in stop_list), default=0)
        b1_stream = (B == 1) and (on_token is not None or bool(stop_list) or cancel_event is not None)
        stop_reason_0: str | None = None
        cancelled_0 = False

        # O(1) 8-token anchor UTF-8-safe incremental stream emitter + stop-sequence holdback for B=1
        _emitted_idx = 0
        _stream_buf = ""
        _acc_text = ""

        def _emit_b1_tokens(new_count: int) -> bool:
            """Decode newly appended tokens in gen_ids[0], check stop sequences, and fire on_token. Returns True if stop matched."""
            nonlocal _emitted_idx, _stream_buf, _acc_text, stop_reason_0
            if not b1_stream or new_count <= 0:
                return False
            g0 = gen_ids[0]
            start = max(0, _emitted_idx - 8)
            pref = self.tok.decode(g0[start:_emitted_idx], skip_special_tokens=False)
            full = self.tok.decode(g0[start:], skip_special_tokens=False)
            delta = full[len(pref):] if full.startswith(pref) else self.tok.decode(g0[_emitted_idx:], skip_special_tokens=False)
            if delta.endswith("\ufffd"):
                return False
            _emitted_idx = len(g0)
            if not delta:
                return False
            _acc_text += delta
            if stop_list:
                _stream_buf += delta
                best_pos = -1
                for st in stop_list:
                    idx_s = _stream_buf.find(st)
                    if idx_s != -1 and (best_pos == -1 or idx_s < best_pos):
                        best_pos = idx_s
                if best_pos != -1:
                    if on_token is not None and best_pos > 0:
                        on_token(_stream_buf[:best_pos])
                    # Trim _acc_text at the earliest matched stop string
                    cut_all = -1
                    for st in stop_list:
                        idx_a = _acc_text.find(st)
                        if idx_a != -1 and (cut_all == -1 or idx_a < cut_all):
                            cut_all = idx_a
                    if cut_all != -1:
                        _acc_text = _acc_text[:cut_all]
                    _stream_buf = ""
                    stop_reason_0 = "stop"
                    return True
                keep_n = max(0, max_stop_len - 1)
                if len(_stream_buf) > keep_n:
                    emit_now = _stream_buf[:-keep_n] if keep_n > 0 else _stream_buf
                    _stream_buf = _stream_buf[-keep_n:] if keep_n > 0 else ""
                    if on_token is not None and emit_now:
                        on_token(emit_now)
            elif on_token is not None:
                on_token(delta)
            return False

        def _flush_b1_tail() -> None:
            nonlocal _emitted_idx, _stream_buf, _acc_text
            if not b1_stream:
                return
            g0 = gen_ids[0]
            if _emitted_idx < len(g0):
                start = max(0, _emitted_idx - 8)
                pref = self.tok.decode(g0[start:_emitted_idx], skip_special_tokens=False)
                full = self.tok.decode(g0[start:], skip_special_tokens=False)
                tail = full[len(pref):] if full.startswith(pref) else self.tok.decode(g0[_emitted_idx:], skip_special_tokens=False)
                _emitted_idx = len(g0)
                if tail:
                    _acc_text += tail
                    _stream_buf += tail
            if _stream_buf and on_token is not None and stop_reason_0 != "stop":
                on_token(_stream_buf)
                _stream_buf = ""

        full_map = {l: i for i, l in enumerate(sorted(FULL_LAYERS))}
        dn_map = {l: i for i, l in enumerate(l for l in range(N_LAYERS) if l not in FULL_LAYERS)}

        kv_cap = min(max_seq, ((max_p + 1024 + 1023) // 1024) * 1024) if B == 1 else max_seq
        k_cache_flat = [mx.zeros((B * N_KV_HEADS * kv_cap, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        v_cache_flat = [mx.zeros((B * N_KV_HEADS * kv_cap, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        S_states = [mx.zeros((B, DN_VAL_HEADS, DN_HD, DN_HD), dtype=mx.float32) for _ in range(len(dn_map))]
        conv_hist = [mx.zeros((B, 3, 8192), dtype=self.act_dtype) for _ in range(len(dn_map))]
        cos_tbl, sin_tbl = self.get_rope_tables_mx(max_seq + 8)
        mx.eval(k_cache_flat, v_cache_flat, S_states, conv_hist)

        rngs = [np.random.Generator(np.random.PCG64(seed + b)) for b in range(B)]
        seen_sets: list[set[int]] = [set() for _ in range(B)]
        use_b1_gpu_pipe = (B == 1) and (is_pure_greedy or (temperature > 1e-7 and top_k > 0))

        t_pref0 = time.perf_counter()
        next_toks = [0] * B
        cur_pos = [0] * B
        gen_ids: list[list[int]] = [[] for _ in range(B)]
        active = [True] * B
        closed_th = [False] * B
        hit_eos = [False] * B
        think_toks = [0] * B
        vocab_size_b1 = 0

        for b in range(B):
            if B == 1:
                p0 = pids[0]
                Tp0 = len(p0)
                pc = getattr(self, "_b1_prefix_cache", None)
                pc_hit = (
                    pc is not None
                    and Tp0 > len(pc["pids"])
                    and p0[: len(pc["pids"])] == pc["pids"]
                )
                prefix_cut = (Tp0 - 3) if Tp0 >= 516 else 0
                if pc_hit:
                    P_c = len(pc["pids"])
                    for fi in range(len(full_map)):
                        for h_kv in range(N_KV_HEADS):
                            r0 = h_kv * kv_cap
                            k_cache_flat[fi][r0 : r0 + P_c] = pc["k"][fi][0, h_kv]
                            v_cache_flat[fi][r0 : r0 + P_c] = pc["v"][fi][0, h_kv]
                    S_states = [mx.array(s) for s in pc["S"]]
                    conv_hist = [mx.array(c) for c in pc["conv"]]
                    mx.eval(k_cache_flat, v_cache_flat, S_states, conv_hist)
                    if prefix_cut > P_c:
                        self._prefill_one_into_slot(
                            p0[P_c:prefix_cut], 0, k_cache_flat, v_cache_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                            cancel_event=cancel_event, start_pos=P_c,
                        )
                        self._b1_prefix_cache = {
                            "pids": list(p0[:prefix_cut]),
                            "k": [kf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :prefix_cut, :] for kf in k_cache_flat],
                            "v": [vf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :prefix_cut, :] for vf in v_cache_flat],
                            "S": [mx.array(s) for s in S_states],
                            "conv": [mx.array(c) for c in conv_hist],
                        }
                        mx.eval(self._b1_prefix_cache["k"], self._b1_prefix_cache["v"])
                        lg0, _ = self._prefill_one_into_slot(
                            p0[prefix_cut:], 0, k_cache_flat, v_cache_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                            cancel_event=cancel_event, start_pos=prefix_cut,
                        )
                    else:
                        lg0, _ = self._prefill_one_into_slot(
                            p0[P_c:], 0, k_cache_flat, v_cache_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                            cancel_event=cancel_event, start_pos=P_c,
                        )
                elif prefix_cut >= 512:
                    self._prefill_one_into_slot(
                        p0[:prefix_cut], 0, k_cache_flat, v_cache_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                        cancel_event=cancel_event, start_pos=0,
                    )
                    self._b1_prefix_cache = {
                        "pids": list(p0[:prefix_cut]),
                        "k": [kf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :prefix_cut, :] for kf in k_cache_flat],
                        "v": [vf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :prefix_cut, :] for vf in v_cache_flat],
                        "S": [mx.array(s) for s in S_states],
                        "conv": [mx.array(c) for c in conv_hist],
                    }
                    mx.eval(self._b1_prefix_cache["k"], self._b1_prefix_cache["v"])
                    lg0, _ = self._prefill_one_into_slot(
                        p0[prefix_cut:], 0, k_cache_flat, v_cache_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                        cancel_event=cancel_event, start_pos=prefix_cut,
                    )
                else:
                    lg0, _ = self._prefill_one_into_slot(
                        p0, 0, k_cache_flat, v_cache_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                        cancel_event=cancel_event,
                    )
                vocab_size_b1 = int(lg0.shape[-1])
            else:
                lg0, _ = self._prefill_one_into_slot(
                    pids[b], b, k_cache_flat, v_cache_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                    cancel_event=None,
                )
            nxt, _ = sample_token_from_logits_np(
                lg0, temperature=temperature, top_p=top_p, top_k=top_k,
                presence_penalty=presence_penalty, seen_ids=seen_sets[b], rng=rngs[b],
            )
            cur_pos[b] = lens[b]
            next_toks[b] = nxt
            if (nxt in STOP_IDS) and not ignore_eos:
                active[b] = False
                hit_eos[b] = True
            else:
                gen_ids[b].append(nxt)
                seen_sets[b].add(nxt)
                if nxt == THINK_CLOSE_ID:
                    closed_th[b] = True
                    think_toks[b] = 1
                if b == 0 and _emit_b1_tokens(1):
                    active[0] = False
                    hit_eos[0] = True
        mx.eval(k_cache_flat, v_cache_flat, S_states, conv_hist)
        if B > 1:
            gc.collect()
            mx.clear_cache()
        prefill_s = time.perf_counter() - t_pref0

        t_dec0 = time.perf_counter()
        dec_tokens = 0
        kv_h_ar = mx.arange(N_KV_HEADS, dtype=mx.int32)[None, :]

        if use_b1_gpu_pipe and active[0] and max_new_tokens > 1:
            mx.random.seed(int(seed) + 1337)
            pos = cur_pos[0]
            tok_mx = mx.array([next_toks[0]], dtype=mx.int32)
            k_views = [kf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD) for kf in k_cache_flat]
            v_views = [vf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD) for vf in v_cache_flat]
            del k_cache_flat, v_cache_flat

            use_pp = (not is_pure_greedy) and (abs(float(presence_penalty)) > 1e-9)
            k_use = min(max(1, int(top_k)), vocab_size_b1) if not is_pure_greedy else 1
            inv_temp = mx.array(1.0 / max(float(temperature), 1e-8), dtype=mx.float32)
            top_p_f = mx.array(float(top_p), dtype=mx.float32)
            pp_f32 = mx.array(float(presence_penalty), dtype=mx.float32)
            zero_f32 = mx.array(0.0, dtype=mx.float32)
            eps_f32 = mx.array(1e-12, dtype=mx.float32)
            k_max_i32 = mx.array(k_use - 1, dtype=mx.int32)
            seen_mask = mx.zeros((vocab_size_b1,), dtype=mx.float32) if use_pp else None
            if use_pp:
                t_init_mx = mx.array(next_toks[0], dtype=mx.int32)
                seen_mask = seen_mask.at[t_init_mx].add(pp_f32 - seen_mask[t_init_mx])

            def _step_one(t_arr, p_int: int, sm_in):
                cos_p = cos_tbl[p_int:p_int+1][:, None, None, :]
                sin_p = sin_tbl[p_int:p_int+1][:, None, None, :]
                h_s = self.embed_lookup(t_arr)[:, None, :]
                for l, lp in enumerate(self.layers):
                    x, xr = self._rms_rot64(h_s, lp["in_ln"], self.h64_mx)
                    if lp["is_full"]:
                        fi = full_map[l]
                        qkv = self.qmm_rot_in(xr, lp["w_qkv"])
                        q, k, v, gate_sig = self._fullattn_qkv_decode_prep(qkv, lp["qn"], lp["kn"], cos_p, sin_p)
                        k_views[fi][:, :, p_int:p_int+1, :] = k
                        v_views[fi][:, :, p_int:p_int+1, :] = v
                        att = mx.fast.scaled_dot_product_attention(
                            q, k_views[fi][:, :, :p_int+1, :], v_views[fi][:, :, :p_int+1, :],
                            scale=ATTN_SCALE, mask=None,
                        )
                        att = att.transpose(0, 2, 1, 3).reshape(1, 1, D_MODEL) * gate_sig
                        y_a = self.qmm_rot_in(self._rot64_only(att, self.h64_mx), lp["wo"])
                    else:
                        di = dn_map[l]
                        qkvz = self.qmm_rot_in(xr, lp["w_qkvz"])
                        ab = mx.matmul(x, lp["w_ab_T"])
                        S_n, ch_n, gated = self._deltanet_decode_fused(
                            qkvz, ab, conv_hist[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"], S_states[di], lp["la_n"]
                        )
                        S_states[di] = S_n
                        conv_hist[di] = ch_n
                        y_a = self.qmm_rot_in(self._rot64_only(gated, self.h64_mx), lp["wout"])
                    h_s = h_s + y_a
                    _, xfr = self._rms_rot64(h_s, lp["po_ln"], self.h64_mx)
                    c_act = self._swiglu_act(self.qmm_rot_in(xfr, lp["w_gu"]))
                    h_s = h_s + self.wdown_forward(c_act, lp["wd"])
                _, hlr = self._rms_rot64_f32(h_s, self.final_ln, self.h64_f32)
                logits_s = self.qmm_rot_in(hlr[:, 0, :], self.lm_head_q)  # [1, V]
                if is_pure_greedy:
                    return mx.argmax(logits_s, axis=-1).astype(mx.int32), sm_in
                lg = logits_s[0].astype(mx.float32)
                if use_pp:
                    lg = lg - sm_in
                pidx = mx.argpartition(-lg, k_use - 1)[:k_use]
                pval = mx.take_along_axis(lg, pidx, axis=0)
                ord_i = mx.argsort(-pval)
                ids_s = mx.take_along_axis(pidx, ord_i, axis=0).astype(mx.int32)
                val_s = mx.take_along_axis(pval, ord_i, axis=0)
                p_raw = mx.softmax((val_s - val_s[0]) * inv_temp, axis=0)
                if 0.0 < float(top_p) < 1.0:
                    cs_excl = mx.cumsum(p_raw, axis=0) - p_raw
                    p_m = mx.where(cs_excl < top_p_f, p_raw, zero_f32)
                    p_m = p_m / mx.maximum(mx.sum(p_m), eps_f32)
                else:
                    p_m = p_raw
                cdf = mx.cumsum(p_m, axis=0)
                u_v = mx.random.uniform(shape=())
                pick = mx.minimum(mx.sum((cdf <= u_v).astype(mx.int32)), k_max_i32)
                tok_out = ids_s[pick]
                sm_nxt = sm_in.at[tok_out].add(pp_f32 - sm_in[tok_out]) if use_pp else sm_in
                return tok_out.reshape(1), sm_nxt

            if cancel_event is None or not cancel_event.is_set():
                nxt_arr, seen_mask = _step_one(tok_mx, pos, seen_mask)
                if use_pp:
                    mx.async_eval(nxt_arr, seen_mask, k_views, v_views, S_states, conv_hist)
                else:
                    mx.async_eval(nxt_arr, k_views, v_views, S_states, conv_hist)
                pos += 1
                for step in range(3, max_new_tokens + 1):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled_0 = True
                        active[0] = False
                        break
                    can_pipe = (pos + 2 <= kv_cap)
                    if can_pipe:
                        nxt_next_arr, seen_mask = _step_one(nxt_arr, pos, seen_mask)
                        if use_pp:
                            mx.async_eval(nxt_next_arr, seen_mask, k_views, v_views, S_states, conv_hist)
                        else:
                            mx.async_eval(nxt_next_arr, k_views, v_views, S_states, conv_hist)
                    else:
                        nxt_next_arr = None

                    tok_id = int(nxt_arr[0].item())
                    dec_tokens += 1
                    if (tok_id in STOP_IDS) and not ignore_eos:
                        hit_eos[0] = True
                        active[0] = False
                        break
                    gen_ids[0].append(tok_id)
                    if tok_id == THINK_CLOSE_ID and not closed_th[0]:
                        closed_th[0] = True
                        think_toks[0] = len(gen_ids[0])
                    if _emit_b1_tokens(1):
                        hit_eos[0] = True
                        active[0] = False
                        break
                    if nxt_next_arr is not None:
                        nxt_arr = nxt_next_arr
                        pos += 1
                    else:
                        if pos + 2 > kv_cap and kv_cap < max_seq:
                            new_cap = min(max_seq, max(pos + 1024, kv_cap * 2))
                            ext = new_cap - kv_cap
                            z_ext = mx.zeros((1, N_KV_HEADS, ext, ATTN_HD), dtype=self.act_dtype)
                            k_views = [mx.concatenate([kv, z_ext], axis=2) for kv in k_views]
                            v_views = [mx.concatenate([vv, z_ext], axis=2) for vv in v_views]
                            mx.eval(k_views, v_views)
                            kv_cap = new_cap
                        nxt_arr, seen_mask = _step_one(mx.array([tok_id], dtype=mx.int32), pos, seen_mask)
                        if use_pp:
                            mx.async_eval(nxt_arr, seen_mask, k_views, v_views, S_states, conv_hist)
                        else:
                            mx.async_eval(nxt_arr, k_views, v_views, S_states, conv_hist)
                        pos += 1

                if active[0] and not cancelled_0:
                    tok_id = int(nxt_arr[0].item())
                    dec_tokens += 1
                    if (tok_id in STOP_IDS) and not ignore_eos:
                        hit_eos[0] = True
                    else:
                        gen_ids[0].append(tok_id)
                        if tok_id == THINK_CLOSE_ID and not closed_th[0]:
                            closed_th[0] = True
                            think_toks[0] = len(gen_ids[0])
                        if _emit_b1_tokens(1):
                            hit_eos[0] = True
            k_cache_flat = k_views
            v_cache_flat = v_views
            if seen_mask is not None:
                del seen_mask
        elif max_new_tokens > 1:
            ar_mx = mx.arange(max_seq, dtype=mx.int32)[None, :]
            neg_inf_val = -60000.0 if self.act_dtype == mx.float16 else -1.0e9
            neg_inf_bf16 = mx.array(neg_inf_val, dtype=self.act_dtype)
            zero_bf16 = mx.array(0.0, dtype=self.act_dtype)
            for step in range(2, max_new_tokens + 1):
                if B == 1 and cancel_event is not None and cancel_event.is_set():
                    cancelled_0 = True
                    break
                act_slots = [b for b in range(B) if active[b]]
                if not act_slots:
                    break
                Ba = len(act_slots)
                tok_arr = mx.array([next_toks[b] for b in act_slots], dtype=mx.int32)
                pos_list = [cur_pos[b] for b in act_slots]
                max_L = max(pos_list) + 1
                slot_idx = mx.array(act_slots, dtype=mx.int32)
                pos_arr = mx.array(pos_list, dtype=mx.int32)
                attn_mask = None
                if Ba > 1:
                    attn_mask = mx.where(ar_mx[:, :max_L] <= pos_arr[:, None], zero_bf16, neg_inf_bf16)[:, None, None, :]
                cos_p = cos_tbl[pos_arr][:, None, None, :]
                sin_p = sin_tbl[pos_arr][:, None, None, :]
                kv_fidx = ((slot_idx[:, None] * N_KV_HEADS + kv_h_ar) * max_seq + pos_arr[:, None]).reshape(-1)

                h = self.embed_lookup(tok_arr)[:, None, :]
                for l, lp in enumerate(self.layers):
                    x, xr = self._rms_rot64(h, lp["in_ln"], self.h64_mx)
                    if lp["is_full"]:
                        fi = full_map[l]
                        qkv = self.qmm_rot_in(xr, lp["w_qkv"])
                        q, k, v, gate_sig = self._fullattn_qkv_decode_prep(qkv, lp["qn"], lp["kn"], cos_p, sin_p)
                        k_cache_flat[fi][kv_fidx] = k[:, :, 0, :].reshape(-1, ATTN_HD)
                        v_cache_flat[fi][kv_fidx] = v[:, :, 0, :].reshape(-1, ATTN_HD)
                        k_view = k_cache_flat[fi].reshape(B, N_KV_HEADS, max_seq, ATTN_HD)
                        v_view = v_cache_flat[fi].reshape(B, N_KV_HEADS, max_seq, ATTN_HD)
                        if Ba == B:
                            k_sl = k_view[:, :, :max_L, :]
                            v_sl = v_view[:, :, :max_L, :]
                        else:
                            k_sl = k_view[slot_idx, :, :max_L, :]
                            v_sl = v_view[slot_idx, :, :max_L, :]
                        att = mx.fast.scaled_dot_product_attention(q, k_sl, v_sl, scale=ATTN_SCALE, mask=attn_mask)
                        att = att.transpose(0, 2, 1, 3).reshape(Ba, 1, D_MODEL) * gate_sig
                        y_a = self.qmm_rot_in(self._rot64_only(att, self.h64_mx), lp["wo"])
                    else:
                        di = dn_map[l]
                        qkvz = self.qmm_rot_in(xr, lp["w_qkvz"])
                        ab = mx.matmul(x, lp["w_ab_T"])
                        ch_in = conv_hist[di] if Ba == B else conv_hist[di][slot_idx]
                        S_in = S_states[di] if Ba == B else S_states[di][slot_idx]
                        S_n, ch_n, gated = self._deltanet_decode_fused(
                            qkvz, ab, ch_in, lp["cw"], lp["dt_b"], lp["neg_exp_A"], S_in, lp["la_n"]
                        )
                        if Ba == B:
                            S_states[di] = S_n
                            conv_hist[di] = ch_n
                        else:
                            S_states[di][slot_idx] = S_n
                            conv_hist[di][slot_idx] = ch_n
                        y_a = self.qmm_rot_in(self._rot64_only(gated, self.h64_mx), lp["wout"])
                    h = h + y_a
                    _, xfr = self._rms_rot64(h, lp["po_ln"], self.h64_mx)
                    c_act = self._swiglu_act(self.qmm_rot_in(xfr, lp["w_gu"]))
                    h = h + self.wdown_forward(c_act, lp["wd"])

                _, hlr = self._rms_rot64_f32(h, self.final_ln, self.h64_f32)
                logits = self.qmm_rot_in(hlr[:, 0, :], self.lm_head_q)
                if is_pure_greedy:
                    nxts = mx.argmax(logits, axis=-1).tolist()
                else:
                    mx.eval(logits, k_cache_flat, v_cache_flat, S_states, conv_hist)
                    lg_np = np.array(logits, dtype=np.float32)
                    nxts = [
                        sample_token_from_logits_np(
                            lg_np[ii], temperature=temperature, top_p=top_p, top_k=top_k,
                            presence_penalty=presence_penalty, seen_ids=seen_sets[act_slots[ii]], rng=rngs[act_slots[ii]],
                        )[0]
                        for ii in range(Ba)
                    ]
                dec_tokens += Ba
                for sb, nxt in zip(act_slots, nxts):
                    cur_pos[sb] += 1
                    next_toks[sb] = int(nxt)
                    if (nxt in STOP_IDS) and not ignore_eos:
                        active[sb] = False
                        hit_eos[sb] = True
                    else:
                        gen_ids[sb].append(int(nxt))
                        seen_sets[sb].add(int(nxt))
                        if nxt == THINK_CLOSE_ID and not closed_th[sb]:
                            closed_th[sb] = True
                            think_toks[sb] = len(gen_ids[sb])
                        if sb == 0 and _emit_b1_tokens(1):
                            active[0] = False
                            hit_eos[0] = True

        _flush_b1_tail()
        decode_s = max(1e-6, time.perf_counter() - t_dec0)
        del k_cache_flat, v_cache_flat, S_states, conv_hist
        mx.clear_cache()
        out_rows = []
        for b in range(B):
            txt_b = _acc_text if (b == 0 and b1_stream and stop_reason_0 == "stop") else self.tok.decode(gen_ids[b], skip_special_tokens=False)
            row: dict[str, Any] = {
                "text": txt_b,
                "gen_ids": gen_ids[b],
                "total_tokens": len(gen_ids[b]),
                "think_tokens": think_toks[b] if closed_th[b] else len(gen_ids[b]),
                "decode_tokens": dec_tokens,
                "prefill_s": prefill_s,
                "decode_s": decode_s,
                "decode_tok_s": dec_tokens / decode_s,
                "closed_think": closed_th[b],
                "hit_eos": hit_eos[b],
            }
            if b == 0:
                row["stop_reason"] = stop_reason_0 or ("stop" if hit_eos[0] else ("cancelled" if cancelled_0 else "length"))
                row["cancelled"] = cancelled_0
            out_rows.append(row)
        return out_rows

    def generate_batch_greedy(self, prompts: list[str], max_new_tokens: int = 256, ignore_eos: bool = False) -> list[dict[str, Any]]:
        return self.generate_batch(prompts, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos, temperature=0.0)

    def generate_continuous_refill(
        self,
        tasks: list[dict[str, Any]],
        batch_size: int = 8,
        default_max_new_tokens: int = 8192,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        on_finish_cb=None,
        label: str = "METAL-CR",
    ) -> list[dict[str, Any]]:
        """
        Continuous-Refill multi-stream evaluator on Apple Silicon Metal (`B = 4..16`):
        Immediately refills any finished slot from the pending queue, supporting per-task
        `max_new_tokens` and printing a live heartbeat at least every 45s.
        """
        if not tasks:
            return []
        mx = self.mx
        B = min(batch_size, len(tasks))
        is_pure_greedy = (temperature <= 1e-7 and presence_penalty == 0.0)

        enc_prompts = []
        max_seq_req = 256
        for idx_t, t in enumerate(tasks):
            pr = t.get("prompt_formatted") or t["prompt"]
            pids_i = self.tok.encode(pr, add_special_tokens=False).ids
            cap_i = int(t.get("max_new_tokens", default_max_new_tokens))
            if t.get("sphere") == "long_context":
                cap_i = min(cap_i, 1024)
            enc_prompts.append((idx_t, t, pids_i, cap_i))
            max_seq_req = max(max_seq_req, len(pids_i) + cap_i + 16)

        full_map = {l: i for i, l in enumerate(sorted(FULL_LAYERS))}
        dn_map = {l: i for i, l in enumerate(l for l in range(N_LAYERS) if l not in FULL_LAYERS)}

        # Dynamic Growing KV Cache (`cur_cap`: 512 -> 1024 -> 2048 -> 4096 -> max_seq_req)
        # Keeps MLX unified memory well below macOS wired limit (prevents SSD swap thrashing!)
        cur_cap = min(max_seq_req, 1024) if (B > 2) else max_seq_req
        k_cache_flat = [mx.zeros((B * N_KV_HEADS * cur_cap, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        v_cache_flat = [mx.zeros((B * N_KV_HEADS * cur_cap, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        S_states = [mx.zeros((B, DN_VAL_HEADS, DN_HD, DN_HD), dtype=mx.float32) for _ in range(len(dn_map))]
        conv_hist = [mx.zeros((B, 3, 8192), dtype=self.act_dtype) for _ in range(len(dn_map))]
        cos_tbl, sin_tbl = self.build_rope_tables_mx(mx, max_seq_req)
        ar_mx = mx.arange(max_seq_req, dtype=mx.int32)[None, :]
        kv_h_ar = mx.arange(N_KV_HEADS, dtype=mx.int32)[None, :]
        neg_inf_val = -60000.0 if self.act_dtype == mx.float16 else -1.0e9
        neg_inf_bf16 = mx.array(neg_inf_val, dtype=self.act_dtype)
        zero_bf16 = mx.array(0.0, dtype=self.act_dtype)
        mx.eval(k_cache_flat, v_cache_flat, S_states, conv_hist)

        def _grow_kv_cap(needed_len: int) -> None:
            nonlocal cur_cap, k_cache_flat, v_cache_flat
            if needed_len <= cur_cap:
                return
            new_cap = cur_cap
            while new_cap < needed_len:
                step_inc = new_cap if new_cap < 4096 else 2048
                new_cap = min(max_seq_req, new_cap + step_inc)
            pad_len = new_cap - cur_cap
            pad_z = mx.zeros((B, N_KV_HEADS, pad_len, ATTN_HD), dtype=self.act_dtype)
            mx.eval(pad_z)
            for fi in range(len(full_map)):
                kv = k_cache_flat[fi].reshape(B, N_KV_HEADS, cur_cap, ATTN_HD)
                vv = v_cache_flat[fi].reshape(B, N_KV_HEADS, cur_cap, ATTN_HD)
                k_new = mx.concatenate([kv, pad_z], axis=2).reshape(B * N_KV_HEADS * new_cap, ATTN_HD)
                v_new = mx.concatenate([vv, pad_z], axis=2).reshape(B * N_KV_HEADS * new_cap, ATTN_HD)
                mx.eval(k_new, v_new)
                k_cache_flat[fi] = k_new
                v_cache_flat[fi] = v_new
                del kv, vv
                mx.clear_cache()
            del pad_z
            cur_cap = new_cap
            mx.clear_cache()

        queue_ptr = 0
        results: list[dict[str, Any] | None] = [None] * len(tasks)
        slot_task_idx = [-1] * B
        slot_cap = [0] * B
        slot_pos = [0] * B
        slot_next = [0] * B
        slot_gen: list[list[int]] = [[] for _ in range(B)]
        slot_seen: list[set[int]] = [set() for _ in range(B)]
        slot_rng: list[np.random.Generator | None] = [None] * B
        slot_closed = [False] * B
        slot_think = [0] * B
        slot_eos = [False] * B
        slot_t0 = [0.0] * B
        active = [False] * B

        def _fill_slot(sb: int) -> bool:
            nonlocal queue_ptr
            if queue_ptr >= len(enc_prompts):
                active[sb] = False
                return False
            idx_t, t_obj, pids_i, cap_i = enc_prompts[queue_ptr]
            queue_ptr += 1
            if len(pids_i) + 2 > cur_cap:
                _grow_kv_cap(len(pids_i) + 2)
            t_start = time.perf_counter()
            rng_i = np.random.Generator(np.random.PCG64(seed * 100003 + int(t_obj.get("_orig_idx", idx_t))))
            seen_i: set[int] = set()
            # Zero state for this slot
            for di in range(len(dn_map)):
                S_states[di][sb : sb + 1] = 0.0
                conv_hist[di][sb : sb + 1] = 0.0
            lg0, _ = self._prefill_one_into_slot(
                pids_i, sb, k_cache_flat, v_cache_flat, cur_cap, S_states, conv_hist, full_map, dn_map
            )
            nxt, _ = sample_token_from_logits_np(
                lg0, temperature=temperature, top_p=top_p, top_k=top_k,
                presence_penalty=presence_penalty, seen_ids=seen_i, rng=rng_i,
            )
            slot_task_idx[sb] = idx_t
            slot_cap[sb] = cap_i
            slot_pos[sb] = len(pids_i)
            slot_next[sb] = nxt
            slot_gen[sb] = []
            slot_seen[sb] = seen_i
            slot_rng[sb] = rng_i
            slot_closed[sb] = False
            slot_think[sb] = 0
            slot_eos[sb] = False
            slot_t0[sb] = t_start

            if nxt in STOP_IDS:
                slot_eos[sb] = True
                _finish_slot(sb)
                return _fill_slot(sb)
            slot_gen[sb].append(nxt)
            seen_i.add(nxt)
            if nxt == THINK_CLOSE_ID:
                slot_closed[sb] = True
                slot_think[sb] = 1
            if len(slot_gen[sb]) >= cap_i:
                _finish_slot(sb)
                return _fill_slot(sb)
            active[sb] = True
            return True

        def _finish_slot(sb: int) -> None:
            idx_t = slot_task_idx[sb]
            _, t_obj, pids_i, cap_i = enc_prompts[idx_t]
            gids = slot_gen[sb]
            txt = self.tok.decode(gids, skip_special_tokens=False)
            rec = {
                "task_id": t_obj.get("task_id", f"T_{idx_t}"),
                "sphere": t_obj.get("sphere", ""),
                "output_text": txt,
                "prompt_tokens": len(pids_i),
                "generated_tokens": len(gids),
                "max_new_tokens": cap_i,
                "think_tokens": slot_think[sb] if slot_closed[sb] else len(gids),
                "closed_think": slot_closed[sb],
                "hit_eos": slot_eos[sb],
                "elapsed_s": round(time.perf_counter() - slot_t0[sb], 3),
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "presence_penalty": presence_penalty,
                "seed": seed,
            }
            results[idx_t] = rec
            active[sb] = False
            if on_finish_cb is not None:
                on_finish_cb(rec)

        t_run0 = time.perf_counter()
        last_hb = t_run0
        total_dec_toks = 0
        for sb in range(B):
            _fill_slot(sb)

        step_cnt = 0
        use_gpu_topk = (not is_pure_greedy) and (top_k > 0) and (temperature > 1e-7)
        while any(active):
            act_slots = [b for b in range(B) if active[b]]
            Ba = len(act_slots)
            tok_arr = mx.array([slot_next[b] for b in act_slots], dtype=mx.int32)
            pos_list = [slot_pos[b] for b in act_slots]
            max_L = max(pos_list) + 1
            if max_L > cur_cap:
                _grow_kv_cap(max_L)
            slot_idx = mx.array(act_slots, dtype=mx.int32)
            pos_arr = mx.array(pos_list, dtype=mx.int32)
            attn_mask = mx.where(ar_mx[:, :max_L] <= pos_arr[:, None], zero_bf16, neg_inf_bf16)[:, None, None, :] if Ba > 1 else None
            cos_p = cos_tbl[pos_arr][:, None, None, :]
            sin_p = sin_tbl[pos_arr][:, None, None, :]
            kv_fidx = ((slot_idx[:, None] * N_KV_HEADS + kv_h_ar) * cur_cap + pos_arr[:, None]).reshape(-1)

            h = self.embed_lookup(tok_arr)[:, None, :]
            for l, lp in enumerate(self.layers):
                x, xr = self._rms_rot64(h, lp["in_ln"], self.h64_mx)
                if lp["is_full"]:
                    fi = full_map[l]
                    qkv = self.qmm_rot_in(xr, lp["w_qkv"])
                    q, k, v, gate_sig = self._fullattn_qkv_decode_prep(qkv, lp["qn"], lp["kn"], cos_p, sin_p)
                    k_cache_flat[fi][kv_fidx] = k[:, :, 0, :].reshape(-1, ATTN_HD)
                    v_cache_flat[fi][kv_fidx] = v[:, :, 0, :].reshape(-1, ATTN_HD)
                    k_view = k_cache_flat[fi].reshape(B, N_KV_HEADS, cur_cap, ATTN_HD)
                    v_view = v_cache_flat[fi].reshape(B, N_KV_HEADS, cur_cap, ATTN_HD)
                    if Ba == B:
                        k_sl, v_sl = k_view[:, :, :max_L, :], v_view[:, :, :max_L, :]
                    else:
                        k_sl, v_sl = k_view[slot_idx, :, :max_L, :], v_view[slot_idx, :, :max_L, :]
                    att = mx.fast.scaled_dot_product_attention(q, k_sl, v_sl, scale=ATTN_SCALE, mask=attn_mask)
                    att = att.transpose(0, 2, 1, 3).reshape(Ba, 1, D_MODEL) * gate_sig
                    y_a = self.qmm_rot_in(self._rot64_only(att, self.h64_mx), lp["wo"])
                else:
                    di = dn_map[l]
                    qkvz = self.qmm_rot_in(xr, lp["w_qkvz"])
                    ab = mx.matmul(x, lp["w_ab_T"])
                    ch_in = conv_hist[di] if Ba == B else conv_hist[di][slot_idx]
                    S_in = S_states[di] if Ba == B else S_states[di][slot_idx]
                    S_n, ch_n, gated = self._deltanet_decode_fused(
                        qkvz, ab, ch_in, lp["cw"], lp["dt_b"], lp["neg_exp_A"], S_in, lp["la_n"]
                    )
                    if Ba == B:
                        S_states[di], conv_hist[di] = S_n, ch_n
                    else:
                        S_states[di][slot_idx], conv_hist[di][slot_idx] = S_n, ch_n
                    y_a = self.qmm_rot_in(self._rot64_only(gated, self.h64_mx), lp["wout"])
                h = h + y_a
                _, xfr = self._rms_rot64(h, lp["po_ln"], self.h64_mx)
                c_act = self._swiglu_act(self.qmm_rot_in(xfr, lp["w_gu"]))
                h = h + self.wdown_forward(c_act, lp["wd"])

            _, hlr = self._rms_rot64_f32(h, self.final_ln, self.h64_f32)
            logits = self.qmm_rot_in(hlr[:, 0, :], self.lm_head_q)
            if is_pure_greedy:
                nxts_mx = mx.argmax(logits, axis=-1)
                mx.eval(nxts_mx, k_cache_flat, v_cache_flat, S_states, conv_hist)
                nxts = nxts_mx.tolist()
            elif use_gpu_topk and presence_penalty == 0.0:
                k_u = min(int(top_k), int(logits.shape[-1]))
                pidx = mx.argpartition(-logits, k_u - 1, axis=-1)[..., :k_u]
                pval = mx.take_along_axis(logits, pidx, axis=-1)
                mx.eval(pidx, pval, k_cache_flat, v_cache_flat, S_states, conv_hist)
                pidx_np = np.array(pidx, dtype=np.int32)
                pval_np = np.array(pval, dtype=np.float32)
                inv_t = 1.0 / float(temperature)
                nxts = []
                for ii in range(Ba):
                    sb = act_slots[ii]
                    ord_i = np.argsort(-pval_np[ii])
                    ci = pidx_np[ii][ord_i]
                    cl = pval_np[ii][ord_i].astype(np.float64) * inv_t
                    cl -= float(cl[0])
                    pr = np.exp(cl)
                    pr /= float(pr.sum())
                    if 0.0 < top_p < 1.0:
                        cs = np.cumsum(pr)
                        keep = (cs - pr) < top_p
                        keep[0] = True
                        pr = np.where(keep, pr, 0.0)
                        pr /= float(pr.sum())
                    u_r = float(slot_rng[sb].random())
                    pk = int(min(len(ci) - 1, int(np.searchsorted(np.cumsum(pr), u_r, side="right"))))
                    nxts.append(int(ci[pk]))
            else:
                mx.eval(logits, k_cache_flat, v_cache_flat, S_states, conv_hist)
                lg_np = np.array(logits, dtype=np.float32)
                nxts = [
                    sample_token_from_logits_np(
                        lg_np[ii], temperature=temperature, top_p=top_p, top_k=top_k,
                        presence_penalty=presence_penalty, seen_ids=slot_seen[act_slots[ii]], rng=slot_rng[act_slots[ii]],
                    )[0]
                    for ii in range(Ba)
                ]

            total_dec_toks += Ba
            step_cnt += 1
            for sb, nxt in zip(act_slots, nxts):
                slot_pos[sb] += 1
                slot_next[sb] = int(nxt)
                if nxt in STOP_IDS:
                    slot_eos[sb] = True
                    _finish_slot(sb)
                    _fill_slot(sb)
                else:
                    slot_gen[sb].append(int(nxt))
                    slot_seen[sb].add(int(nxt))
                    if nxt == THINK_CLOSE_ID and not slot_closed[sb]:
                        slot_closed[sb] = True
                        slot_think[sb] = len(slot_gen[sb])
                    if len(slot_gen[sb]) >= slot_cap[sb]:
                        _finish_slot(sb)
                        _fill_slot(sb)

            now = time.perf_counter()
            if now - last_hb >= 30.0:
                done_n = sum(1 for r in results if r is not None)
                el = now - t_run0
                print(
                    f"  [{label}] done={done_n}/{len(tasks)} active={sum(active)}/{B} "
                    f"max_L={max_L} tok={total_dec_toks} ({total_dec_toks/max(el,1e-6):.1f} tok/s) elapsed={el:.0f}s",
                    flush=True,
                )
                last_hb = now

        del k_cache_flat, v_cache_flat, S_states, conv_hist
        gc.collect()
        mx.clear_cache()
        return [r for r in results if r is not None]


# ==============================================================================
# PART 2: NVIDIA CUDA (`CuSph15 C++ + CUDA Graph`) ZERO-UNPACK TURBO ENGINE
# ==============================================================================

_CUDA_CUSPH15_CPP = r"""
#include <torch/extension.h>
torch::Tensor cusph15_gemv_row_zp_cuda(torch::Tensor x_rot, torch::Tensor w_u4, torch::Tensor gam, int sc_g, float zp);
torch::Tensor cusph15_gemv_wdown_zp_cuda(torch::Tensor c_in, torch::Tensor w_u4, torch::Tensor gam, torch::Tensor scratch_f32, int sc_g, float zp);
torch::Tensor cusph15_gemv_row_lut16_cuda(torch::Tensor x_rot, torch::Tensor w_u4, torch::Tensor gam, torch::Tensor lut16, int sc_g);
torch::Tensor cusph15_gemv_wdown_lut16_cuda(torch::Tensor c_in, torch::Tensor w_u4, torch::Tensor gam, torch::Tensor lut16, torch::Tensor scratch_f32, int sc_g);

static torch::Tensor cusph15_gemv_row_cuda(torch::Tensor x_rot, torch::Tensor w_u4, torch::Tensor gam, int sc_g) {
    return cusph15_gemv_row_zp_cuda(x_rot, w_u4, gam, sc_g, 8.0f);
}
static torch::Tensor cusph15_gemv_wdown_cuda(torch::Tensor c_in, torch::Tensor w_u4, torch::Tensor gam, torch::Tensor scratch_f32, int sc_g) {
    return cusph15_gemv_wdown_zp_cuda(c_in, w_u4, gam, scratch_f32, sc_g, 8.0f);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemv_row", &cusph15_gemv_row_cuda, "CuSph15 Zero-Unpack Row GEMV v2 (C=4096, zp=8.0)");
    m.def("gemv_wdown", &cusph15_gemv_wdown_cuda, "CuSph15 Zero-Unpack W_down Split-K=4 GEMV v2 (zp=8.0)");
    m.def("gemv_row_zp", &cusph15_gemv_row_zp_cuda, "CuSph15/SPH3 Zero-Unpack Row GEMV (zp=8.0 or 7.5)");
    m.def("gemv_wdown_zp", &cusph15_gemv_wdown_zp_cuda, "CuSph15/SPH3 Zero-Unpack W_down Split-K=4 GEMV (zp=8.0 or 7.5)");
    m.def("gemv_row_lut16", &cusph15_gemv_row_lut16_cuda, "SPH3 S63_FP16 Zero-Unpack Row GEMV (LUT16)");
    m.def("gemv_wdown_lut16", &cusph15_gemv_wdown_lut16_cuda, "SPH3 S63_FP16 Zero-Unpack W_down Split-K=4 GEMV (LUT16)");
}
"""

_CUDA_CUSPH15_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

template <typename scalar_t>
__device__ __forceinline__ float to_f32(scalar_t v) { return static_cast<float>(v); }
template <>
__device__ __forceinline__ float to_f32<at::Half>(at::Half v) { return __half2float(*reinterpret_cast<const __half*>(&v)); }
template <>
__device__ __forceinline__ float to_f32<at::BFloat16>(at::BFloat16 v) { return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v)); }

template <typename scalar_t>
__device__ __forceinline__ scalar_t from_f32(float v) { return static_cast<scalar_t>(v); }
template <>
__device__ __forceinline__ at::Half from_f32<at::Half>(float v) {
    __half h = __float2half_rn(v);
    return *reinterpret_cast<at::Half*>(&h);
}
template <>
__device__ __forceinline__ at::BFloat16 from_f32<at::BFloat16>(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<at::BFloat16*>(&b);
}

__device__ __forceinline__ float dot8_u32(uint32_t w, const float* __restrict__ xp) {
    float s = 0.0f;
    s = fmaf(float(w & 0xFu), xp[0], s);
    s = fmaf(float((w >> 4) & 0xFu), xp[1], s);
    s = fmaf(float((w >> 8) & 0xFu), xp[2], s);
    s = fmaf(float((w >> 12) & 0xFu), xp[3], s);
    s = fmaf(float((w >> 16) & 0xFu), xp[4], s);
    s = fmaf(float((w >> 20) & 0xFu), xp[5], s);
    s = fmaf(float((w >> 24) & 0xFu), xp[6], s);
    s = fmaf(float((w >> 28) & 0xFu), xp[7], s);
    return s;
}

__device__ __forceinline__ float dot8_u32_lut(uint32_t w, const float* __restrict__ xp, const float* __restrict__ lut) {
    float s = 0.0f;
    s = fmaf(lut[w & 0xFu], xp[0], s);
    s = fmaf(lut[(w >> 4) & 0xFu], xp[1], s);
    s = fmaf(lut[(w >> 8) & 0xFu], xp[2], s);
    s = fmaf(lut[(w >> 12) & 0xFu], xp[3], s);
    s = fmaf(lut[(w >> 16) & 0xFu], xp[4], s);
    s = fmaf(lut[(w >> 20) & 0xFu], xp[5], s);
    s = fmaf(lut[(w >> 24) & 0xFu], xp[6], s);
    s = fmaf(lut[(w >> 28) & 0xFu], xp[7], s);
    return s;
}

// 128 threads = 4 warps = 4 output rows per CTA; C = 4096 (2048 packed bytes = 128 uint4s/row)
template <typename scalar_t, int G_SHIFT>
__global__ void cusph15_gemv_row_zp_kernel(
    const scalar_t* __restrict__ x_in,   // [4096]
    const uint8_t* __restrict__ w_u4,    // [R, 2048]
    const scalar_t* __restrict__ gam,    // [R * (4096 >> (5 + G_SHIFT))]
    scalar_t* __restrict__ out,          // [R]
    int R,
    float zp
) {
    __shared__ float s_x[4096];
    __shared__ float s_xsum32[128];

    int tid = threadIdx.x; // 0..127
    int base32 = tid << 5;
    float xsum = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < 32; ++i) {
        float xv = to_f32<scalar_t>(x_in[base32 + i]);
        s_x[base32 + i] = xv;
        xsum += xv;
    }
    s_xsum32[tid] = xsum;
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= R) return;

    constexpr int N_GAM_ROW = 128 >> G_SHIFT; // 64 for sc_g=64, 32 for sc_g=128
    const uint4* w_row = reinterpret_cast<const uint4*>(w_u4 + (size_t)row * 2048);
    const scalar_t* g_row = gam + (size_t)row * N_GAM_ROW;

    float acc = 0.0f;
    #pragma unroll 4
    for (int it = 0; it < 4; ++it) {
        int blk32 = (it << 5) + lane; // 0..127 (coalesced 512B warp load!)
        uint4 v = w_row[blk32];
        const float* xp = s_x + (blk32 << 5);
        float d32 = dot8_u32(v.x, xp)
                  + dot8_u32(v.y, xp + 8)
                  + dot8_u32(v.z, xp + 16)
                  + dot8_u32(v.w, xp + 24);
        float g = to_f32<scalar_t>(g_row[blk32 >> G_SHIFT]);
        acc = fmaf(g, d32 - zp * s_xsum32[blk32], acc);
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) {
        out[row] = from_f32<scalar_t>(acc);
    }
}

template <typename scalar_t, int G_SHIFT>
__global__ void cusph15_gemv_row_lut16_kernel(
    const scalar_t* __restrict__ x_in,   // [4096]
    const uint8_t* __restrict__ w_u4,    // [R, 2048]
    const scalar_t* __restrict__ gam,    // [R * (4096 >> (5 + G_SHIFT))]
    const float* __restrict__ lut16,     // [16]
    scalar_t* __restrict__ out,          // [R]
    int R
) {
    __shared__ float s_x[4096];
    __shared__ float s_lut[16];

    int tid = threadIdx.x;
    if (tid < 16) s_lut[tid] = lut16[tid];
    int base32 = tid << 5;
    #pragma unroll 8
    for (int i = 0; i < 32; ++i) {
        s_x[base32 + i] = to_f32<scalar_t>(x_in[base32 + i]);
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= R) return;

    constexpr int N_GAM_ROW = 128 >> G_SHIFT;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_u4 + (size_t)row * 2048);
    const scalar_t* g_row = gam + (size_t)row * N_GAM_ROW;

    float acc = 0.0f;
    #pragma unroll 4
    for (int it = 0; it < 4; ++it) {
        int blk32 = (it << 5) + lane;
        uint4 v = w_row[blk32];
        const float* xp = s_x + (blk32 << 5);
        float d32 = dot8_u32_lut(v.x, xp, s_lut)
                  + dot8_u32_lut(v.y, xp + 8, s_lut)
                  + dot8_u32_lut(v.z, xp + 16, s_lut)
                  + dot8_u32_lut(v.w, xp + 24, s_lut);
        float g = to_f32<scalar_t>(g_row[blk32 >> G_SHIFT]);
        acc = fmaf(g, d32, acc);
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) {
        out[row] = from_f32<scalar_t>(acc);
    }
}

// Split-K=4 W_down [K=12288, N=4096] (stored as [12288, 2048] u4): grid=(64, 4), block=256
template <typename scalar_t, int G_SHIFT>
__global__ void cusph15_gemv_wdown_zp_kernel(
    const scalar_t* __restrict__ c_in,   // [12288]
    const uint32_t* __restrict__ w_u32,  // [12288, 512]
    const scalar_t* __restrict__ gam,    // [12288, 64 or 32]
    float* __restrict__ out_f32,         // [4096] zeroed before launch
    float zp
) {
    int gid_x = blockIdx.x;  // 0..63 (64 outputs)
    int gid_y = blockIdx.y;  // 0..3  (3072 K-rows per split)
    int tid = threadIdx.x;   // 0..255
    int tx = tid & 7;        // 0..7  (coalesced 32B load)
    int ty = tid >> 3;       // 0..31

    int k_start = gid_y * 3072 + ty;
    int k_end   = (gid_y + 1) * 3072;
    constexpr int N_GAM_ROW = 64 >> G_SHIFT; // 64 for sc_g=64, 32 for sc_g=128
    int gam_col = gid_x >> G_SHIFT;
    int w_col   = (gid_x << 3) + tx;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    for (int k = k_start; k < k_end; k += 32) {
        float cv = to_f32<scalar_t>(c_in[k]);
        if (cv != 0.0f) {
            float cg = cv * to_f32<scalar_t>(gam[k * N_GAM_ROW + gam_col]);
            uint32_t w = w_u32[(size_t)k * 512 + w_col];
            a0 = fmaf(float(w & 0xFu) - zp, cg, a0);
            a1 = fmaf(float((w >> 4) & 0xFu) - zp, cg, a1);
            a2 = fmaf(float((w >> 8) & 0xFu) - zp, cg, a2);
            a3 = fmaf(float((w >> 12) & 0xFu) - zp, cg, a3);
            a4 = fmaf(float((w >> 16) & 0xFu) - zp, cg, a4);
            a5 = fmaf(float((w >> 20) & 0xFu) - zp, cg, a5);
            a6 = fmaf(float((w >> 24) & 0xFu) - zp, cg, a6);
            a7 = fmaf(float((w >> 28) & 0xFu) - zp, cg, a7);
        }
    }

    __shared__ float smem[32][64];
    int oc = tx << 3;
    smem[ty][oc+0]=a0; smem[ty][oc+1]=a1; smem[ty][oc+2]=a2; smem[ty][oc+3]=a3;
    smem[ty][oc+4]=a4; smem[ty][oc+5]=a5; smem[ty][oc+6]=a6; smem[ty][oc+7]=a7;
    __syncthreads();

    if (tid < 64) {
        float s = 0.0f;
        #pragma unroll 32
        for (int r = 0; r < 32; ++r) s += smem[r][tid];
        atomicAdd(&out_f32[(gid_x << 6) + tid], s);
    }
}

template <typename scalar_t, int G_SHIFT>
__global__ void cusph15_gemv_wdown_lut16_kernel(
    const scalar_t* __restrict__ c_in,   // [12288]
    const uint32_t* __restrict__ w_u32,  // [12288, 512]
    const scalar_t* __restrict__ gam,    // [12288, 64 or 32]
    const float* __restrict__ lut16,     // [16]
    float* __restrict__ out_f32          // [4096] zeroed before launch
) {
    __shared__ float s_lut[16];
    int tid = threadIdx.x;
    if (tid < 16) s_lut[tid] = lut16[tid];
    __syncthreads();

    int gid_x = blockIdx.x;
    int gid_y = blockIdx.y;
    int tx = tid & 7;
    int ty = tid >> 3;

    int k_start = gid_y * 3072 + ty;
    int k_end   = (gid_y + 1) * 3072;
    constexpr int N_GAM_ROW = 64 >> G_SHIFT;
    int gam_col = gid_x >> G_SHIFT;
    int w_col   = (gid_x << 3) + tx;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    for (int k = k_start; k < k_end; k += 32) {
        float cv = to_f32<scalar_t>(c_in[k]);
        if (cv != 0.0f) {
            float cg = cv * to_f32<scalar_t>(gam[k * N_GAM_ROW + gam_col]);
            uint32_t w = w_u32[(size_t)k * 512 + w_col];
            a0 = fmaf(s_lut[w & 0xFu], cg, a0);
            a1 = fmaf(s_lut[(w >> 4) & 0xFu], cg, a1);
            a2 = fmaf(s_lut[(w >> 8) & 0xFu], cg, a2);
            a3 = fmaf(s_lut[(w >> 12) & 0xFu], cg, a3);
            a4 = fmaf(s_lut[(w >> 16) & 0xFu], cg, a4);
            a5 = fmaf(s_lut[(w >> 20) & 0xFu], cg, a5);
            a6 = fmaf(s_lut[(w >> 24) & 0xFu], cg, a6);
            a7 = fmaf(s_lut[(w >> 28) & 0xFu], cg, a7);
        }
    }

    __shared__ float smem[32][64];
    int oc = tx << 3;
    smem[ty][oc+0]=a0; smem[ty][oc+1]=a1; smem[ty][oc+2]=a2; smem[ty][oc+3]=a3;
    smem[ty][oc+4]=a4; smem[ty][oc+5]=a5; smem[ty][oc+6]=a6; smem[ty][oc+7]=a7;
    __syncthreads();

    if (tid < 64) {
        float s = 0.0f;
        #pragma unroll 32
        for (int r = 0; r < 32; ++r) s += smem[r][tid];
        atomicAdd(&out_f32[(gid_x << 6) + tid], s);
    }
}

torch::Tensor cusph15_gemv_row_zp_cuda(torch::Tensor x_rot, torch::Tensor w_u4, torch::Tensor gam, int sc_g, float zp) {
    int R = w_u4.size(0);
    auto orig_sizes = x_rot.sizes().vec();
    orig_sizes.back() = R;
    auto out = torch::empty(orig_sizes, x_rot.options());
    dim3 grid((R + 3) / 4);
    dim3 block(128);
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, x_rot.scalar_type(), "cusph15_row_zp", ([&] {
        if (sc_g == 128) {
            cusph15_gemv_row_zp_kernel<scalar_t, 2><<<grid, block, 0, stream>>>(
                x_rot.data_ptr<scalar_t>(), w_u4.data_ptr<uint8_t>(), gam.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), R, zp
            );
        } else {
            cusph15_gemv_row_zp_kernel<scalar_t, 1><<<grid, block, 0, stream>>>(
                x_rot.data_ptr<scalar_t>(), w_u4.data_ptr<uint8_t>(), gam.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), R, zp
            );
        }
    }));
    return out;
}

torch::Tensor cusph15_gemv_row_lut16_cuda(torch::Tensor x_rot, torch::Tensor w_u4, torch::Tensor gam, torch::Tensor lut16, int sc_g) {
    int R = w_u4.size(0);
    auto orig_sizes = x_rot.sizes().vec();
    orig_sizes.back() = R;
    auto out = torch::empty(orig_sizes, x_rot.options());
    dim3 grid((R + 3) / 4);
    dim3 block(128);
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, x_rot.scalar_type(), "cusph15_row_lut16", ([&] {
        if (sc_g == 128) {
            cusph15_gemv_row_lut16_kernel<scalar_t, 2><<<grid, block, 0, stream>>>(
                x_rot.data_ptr<scalar_t>(), w_u4.data_ptr<uint8_t>(), gam.data_ptr<scalar_t>(), lut16.data_ptr<float>(), out.data_ptr<scalar_t>(), R
            );
        } else {
            cusph15_gemv_row_lut16_kernel<scalar_t, 1><<<grid, block, 0, stream>>>(
                x_rot.data_ptr<scalar_t>(), w_u4.data_ptr<uint8_t>(), gam.data_ptr<scalar_t>(), lut16.data_ptr<float>(), out.data_ptr<scalar_t>(), R
            );
        }
    }));
    return out;
}

torch::Tensor cusph15_gemv_wdown_zp_cuda(torch::Tensor c_in, torch::Tensor w_u4, torch::Tensor gam, torch::Tensor scratch_f32, int sc_g, float zp) {
    auto stream = at::cuda::getCurrentCUDAStream();
    scratch_f32.zero_();
    dim3 grid(64, 4);
    dim3 block(256);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, c_in.scalar_type(), "cusph15_wd_zp", ([&] {
        if (sc_g == 128) {
            cusph15_gemv_wdown_zp_kernel<scalar_t, 1><<<grid, block, 0, stream>>>(
                c_in.data_ptr<scalar_t>(), reinterpret_cast<const uint32_t*>(w_u4.data_ptr<uint8_t>()),
                gam.data_ptr<scalar_t>(), scratch_f32.data_ptr<float>(), zp
            );
        } else {
            cusph15_gemv_wdown_zp_kernel<scalar_t, 0><<<grid, block, 0, stream>>>(
                c_in.data_ptr<scalar_t>(), reinterpret_cast<const uint32_t*>(w_u4.data_ptr<uint8_t>()),
                gam.data_ptr<scalar_t>(), scratch_f32.data_ptr<float>(), zp
            );
        }
    }));
    auto orig_sizes = c_in.sizes().vec();
    orig_sizes.back() = 4096;
    return scratch_f32.to(c_in.scalar_type()).view(orig_sizes);
}

torch::Tensor cusph15_gemv_wdown_lut16_cuda(torch::Tensor c_in, torch::Tensor w_u4, torch::Tensor gam, torch::Tensor lut16, torch::Tensor scratch_f32, int sc_g) {
    auto stream = at::cuda::getCurrentCUDAStream();
    scratch_f32.zero_();
    dim3 grid(64, 4);
    dim3 block(256);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, c_in.scalar_type(), "cusph15_wd_lut16", ([&] {
        if (sc_g == 128) {
            cusph15_gemv_wdown_lut16_kernel<scalar_t, 1><<<grid, block, 0, stream>>>(
                c_in.data_ptr<scalar_t>(), reinterpret_cast<const uint32_t*>(w_u4.data_ptr<uint8_t>()),
                gam.data_ptr<scalar_t>(), lut16.data_ptr<float>(), scratch_f32.data_ptr<float>()
            );
        } else {
            cusph15_gemv_wdown_lut16_kernel<scalar_t, 0><<<grid, block, 0, stream>>>(
                c_in.data_ptr<scalar_t>(), reinterpret_cast<const uint32_t*>(w_u4.data_ptr<uint8_t>()),
                gam.data_ptr<scalar_t>(), lut16.data_ptr<float>(), scratch_f32.data_ptr<float>()
            );
        }
    }));
    auto orig_sizes = c_in.sizes().vec();
    orig_sizes.back() = 4096;
    return scratch_f32.to(c_in.scalar_type()).view(orig_sizes);
}
"""


def load_cusph15_cuda_ext():
    from torch.utils.cpp_extension import load_inline
    t0 = time.time()
    print("[CUCKOO-CUDA] Compiling / loading inline CUDA C++ extension (LUT16 fused GEMV)...", flush=True)
    ext = load_inline(
        name="cuckoo_sph3_cuda_ext",
        cpp_sources=_CUDA_CUSPH15_CPP,
        cuda_sources=_CUDA_CUSPH15_CU,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )
    print(f"[CUCKOO-CUDA] CUDA C++ extension ready in {time.time()-t0:.2f}s!", flush=True)
    return ext


class CuSph15TurboEngine:
    """
    Zero-Unpack NVIDIA CUDA Inference Engine (LUT16 fused GEMV + CUDA Graph)
    for Cuckoo v1 (.sph v3, SPH3V30 / S63_FP16).
    """

    def __init__(
        self,
        sph_path: Path,
        tokenizer_path: Path,
        engine_py: Path | None = None,
        codec_py: Path | None = None,
        sph_eval_py: Path | None = None,
        max_pos_cache: int = 36864,
    ):
        import torch
        import torch.nn.functional as F
        from tokenizers import Tokenizer

        self.torch = torch
        self.F = F
        self.device = torch.device("cuda")
        self.ext = load_cusph15_cuda_ext()

        t0 = time.time()
        self.cod_m = load_mod(codec_py or (HERE / "sph3_codec_runtime.py"), "cod_m_cu")
        self.eng_m = load_mod(engine_py, "eng_m_cu") if engine_py else self.cod_m
        self.ev_m = load_mod(sph_eval_py, "ev_m_cu") if sph_eval_py else self.cod_m
        self.tok = Tokenizer.from_file(str(tokenizer_path))

        with sph_path.open("rb") as fh:
            magic = fh.read(8)
            ver, hdr_len = struct.unpack("<II", fh.read(8))
            if magic != SPH3_MAGIC or ver != 3:
                raise ValueError(f"Unsupported .sph container: magic={magic!r} ver={ver} (expected SPH3V30 v3)")
            self.sph_version = 3
            self.header = json.loads(fh.read(hdr_len).decode("utf-8"))
            data_base = 16 + hdr_len

        self.quant_mode = str(self.header.get("quant_mode", "S63_FP16"))
        self.zp = 7.5 if self.quant_mode == "HI16_FP16" else 8.0
        self.lut16_t = (
            torch.tensor(self.header["lut16"], dtype=torch.float32, device=self.device)
            if (self.quant_mode == "S63_FP16" and "lut16" in self.header)
            else None
        )
        self.mat_dtype = torch.float16
        self.H64 = self.cod_m.make_fwht64_matrix(self.device, self.mat_dtype)
        self.wd_scratch_f32 = torch.zeros((D_MODEL,), dtype=torch.float32, device=self.device)

        with sph_path.open("rb") as f:
            toc = {e["name"]: e for e in self.header["toc"]}

            def read_raw(name: str, to_dtype=torch.float32) -> torch.Tensor:
                e = toc[name]
                f.seek(data_base + e["offset"])
                raw = f.read(e["nbytes"])
                if e["fmt"] == "raw_fp32":
                    t = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(e["shape"]))
                elif e["fmt"] == "raw_fp16":
                    t = torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy().reshape(e["shape"]))
                else:
                    t = torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).copy().reshape(e["shape"])).view(torch.bfloat16)
                return t.to(device=self.device, dtype=to_dtype)

            def read_q_part(name: str):
                e = toc[name]
                R_s, C_s = e["stored_shape"]
                sc_g = e["scale_group"]
                f.seek(data_base + e["off_w"])
                u4_np = np.frombuffer(f.read(e["len_w"]), dtype=np.uint8).copy().reshape(R_s, C_s // 2)
                u4 = torch.from_numpy(u4_np).to(device=self.device, dtype=torch.uint8)
                f.seek(data_base + e["off_sc"])
                sc_np = np.frombuffer(f.read(e["len_sc"]), dtype=np.float16).copy().reshape(R_s * (C_s // sc_g))
                gam = torch.from_numpy(sc_np).to(device=self.device, dtype=self.mat_dtype)
                return u4, gam, sc_g

            def make_qspec(names: list[str]) -> dict[str, Any]:
                parts = [read_q_part(nm) for nm in names]
                sc_g = parts[0][2]
                assert all(p[2] == sc_g for p in parts)
                u4 = torch.cat([p[0] for p in parts], dim=0).contiguous() if len(parts) > 1 else parts[0][0].contiguous()
                gam = torch.cat([p[1] for p in parts], dim=0).contiguous() if len(parts) > 1 else parts[0][1].contiguous()
                return {"u4": u4, "gam": gam, "sc_g": sc_g}

            # Keep embed_tokens u4 ON GPU (~0.50 GiB) so B=1 decode runs 100% inside CUDA Graph with 0 CPU syncs!
            self.embed_q = make_qspec(["embed_tokens"])
            self.final_ln = read_raw("final_ln", torch.float32)
            self.lm_head_q = make_qspec(["lm_head"])

            self.layers: list[dict[str, Any]] = []
            for l in range(N_LAYERS):
                is_full = (l in FULL_LAYERS)
                lp: dict[str, Any] = {
                    "is_full": is_full,
                    "in_ln": read_raw(f"L{l}.in_ln", torch.float32),
                    "po_ln": read_raw(f"L{l}.po_ln", torch.float32),
                    "w_gu": make_qspec([f"L{l}.wg", f"L{l}.wu"]),
                    "wd": make_qspec([f"L{l}.wd"]),
                }
                if is_full:
                    lp.update({
                        "qn": read_raw(f"L{l}.qn", torch.float32),
                        "kn": read_raw(f"L{l}.kn", torch.float32),
                        "w_qkv": make_qspec([f"L{l}.wq", f"L{l}.wk", f"L{l}.wv"]),
                        "wo": make_qspec([f"L{l}.wo"]),
                    })
                else:
                    a_log = read_raw(f"L{l}.A_log", torch.float32)
                    wa = read_raw(f"L{l}.wa", torch.float32)
                    wb = read_raw(f"L{l}.wb", torch.float32)
                    cw_key = f"L{l}.conv_w" if f"L{l}.conv_w" in toc else f"L{l}.cw"
                    dt_key = f"L{l}.dt_bias" if f"L{l}.dt_bias" in toc else f"L{l}.dt_b"
                    lp.update({
                        "w_ab": torch.cat([wa, wb], dim=0).contiguous(),
                        "conv_w": read_raw(cw_key, torch.float32),
                        "neg_exp_A": -torch.exp(a_log),
                        "dt_bias": read_raw(dt_key, torch.float32),
                        "la_n": read_raw(f"L{l}.la_n", torch.float32),
                        "w_qkvz": make_qspec([f"L{l}.wqkv", f"L{l}.wz"]),
                        "wout": make_qspec([f"L{l}.wout"]),
                    })
                self.layers.append(lp)

        inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float64, device=self.device) / ROTARY_DIM))
        pos = torch.arange(max_pos_cache, dtype=torch.float64, device=self.device)
        freqs = torch.outer(pos, inv_freq)
        self.rope_cos = freqs.cos().float()
        self.rope_sin = freqs.sin().float()
        gc.collect()
        torch.cuda.empty_cache()
        self.resident_gib = torch.cuda.memory_allocated(self.device) / (1024**3)
        print(f"[CUSPH15] Ready ({self.quant_mode} v{self.sph_version}) in {time.time()-t0:.2f}s | Resident GPU VRAM = {self.resident_gib:.3f} GiB!", flush=True)

    def _dequant_u4_rot_cuda(self, u4, gam, sc_g: int):
        """Exact CUDA dequantization of [R, C//2] uint8 -> [R, C] mat_dtype for SPH3 S63_FP16 / HI16_FP16."""
        R, Ch = u4.shape
        C = Ch * 2
        g_row = C // sc_g
        if self.quant_mode == "S63_FP16":
            lut_m = self.lut16_t.to(self.mat_dtype)
            lo = lut_m[(u4 & 0x0F).to(self.torch.int32)]
            hi = lut_m[(u4 >> 4).to(self.torch.int32)]
        else:
            lo = (u4 & 0x0F).to(self.mat_dtype) - self.zp
            hi = (u4 >> 4).to(self.mat_dtype) - self.zp
        w_rot = self.torch.stack((lo, hi), dim=-1).reshape(R, g_row, sc_g) * gam.view(R, g_row, 1)
        return w_rot.reshape(R, C)

    def embed_lookup_gpu(self, tok_ids):
        orig_sh = tok_ids.shape
        flat = tok_ids.reshape(-1)
        sub_u4 = self.embed_q["u4"].index_select(0, flat)
        sc_g = self.embed_q["sc_g"]
        g_row = D_MODEL // sc_g
        gam_sub = self.embed_q["gam"].view(-1, g_row).index_select(0, flat)
        if self.quant_mode == "S63_FP16":
            lut_m = self.lut16_t.to(self.mat_dtype)
            lo = lut_m[(sub_u4 & 0x0F).long()]
            hi = lut_m[(sub_u4 >> 4).long()]
        else:
            lo = (sub_u4 & 0x0F).to(self.mat_dtype) - self.zp
            hi = (sub_u4 >> 4).to(self.mat_dtype) - self.zp
        w_rot = (self.torch.stack((lo, hi), dim=-1).reshape(flat.shape[0], g_row, sc_g) * gam_sub.unsqueeze(-1)).reshape(flat.shape[0], D_MODEL)
        emb = self.cod_m.fwht64_last_dim(w_rot, self.H64)
        return emb.reshape(*orig_sh, D_MODEL)

    def lin_rot_in(self, x_rot, qspec: dict[str, Any]):
        if x_rot.numel() == D_MODEL:
            if self.quant_mode == "S63_FP16":
                return self.ext.gemv_row_lut16(x_rot.contiguous(), qspec["u4"], qspec["gam"], self.lut16_t, int(qspec["sc_g"]))
            return self.ext.gemv_row_zp(x_rot.contiguous(), qspec["u4"], qspec["gam"], int(qspec["sc_g"]), float(self.zp))
        W_rot = self._dequant_u4_rot_cuda(qspec["u4"], qspec["gam"], qspec["sc_g"])
        return self.F.linear(x_rot, W_rot)

    def wdown_forward(self, c_act, wd_spec: dict[str, Any]):
        if c_act.numel() == D_FFN:
            if self.quant_mode == "S63_FP16":
                y_had = self.ext.gemv_wdown_lut16(c_act.contiguous(), wd_spec["u4"], wd_spec["gam"], self.lut16_t, self.wd_scratch_f32, int(wd_spec["sc_g"]))
            else:
                y_had = self.ext.gemv_wdown_zp(c_act.contiguous(), wd_spec["u4"], wd_spec["gam"], self.wd_scratch_f32, int(wd_spec["sc_g"]), float(self.zp))
            return self.cod_m.fwht64_last_dim(y_had, self.H64)
        WdT = self._dequant_u4_rot_cuda(wd_spec["u4"], wd_spec["gam"], wd_spec["sc_g"])
        y_had = self.torch.matmul(c_act, WdT)
        return self.cod_m.fwht64_last_dim(y_had, self.H64)

    def prefill_single(self, pids: list[int], kv_k, kv_v, dn_S, dn_conv, chunk_size: int = 1024):
        torch, F = self.torch, self.F
        Tp = len(pids)
        last_h = None
        for pos0 in range(0, Tp, chunk_size):
            pos1 = min(Tp, pos0 + chunk_size)
            Tc = pos1 - pos0
            idx = torch.tensor(pids[pos0:pos1], dtype=torch.long, device=self.device)
            h = self.embed_lookup_gpu(idx).unsqueeze(0)
            cos_p = self.rope_cos[pos0:pos1].view(1, Tc, 1, ROTARY_DIM // 2)
            sin_p = self.rope_sin[pos0:pos1].view(1, Tc, 1, ROTARY_DIM // 2)
            if pos0 > 0:
                q_pos = torch.arange(pos0, pos1, device=self.device).unsqueeze(1)
                k_pos = torch.arange(0, pos1, device=self.device).unsqueeze(0)
                chunk_mask = q_pos >= k_pos
            else:
                chunk_mask = None
            fi = di = 0
            for l, lp in enumerate(self.layers):
                x = self.eng_m.rms_norm_fp32(h, lp["in_ln"]).to(self.mat_dtype)
                x_rot = self.cod_m.fwht64_last_dim(x, self.H64)
                if lp["is_full"]:
                    qkv = self.lin_rot_in(x_rot, lp["w_qkv"])
                    qg = qkv[..., :8192].view(1, Tc, N_ATTN_HEADS, 2 * ATTN_HD)
                    q = self.eng_m.rms_norm_fp32(qg[..., :ATTN_HD], lp["qn"]).to(self.mat_dtype)
                    gate = qg[..., ATTN_HD:].reshape(1, Tc, D_MODEL)
                    k = self.eng_m.rms_norm_fp32(qkv[..., 8192:9216].view(1, Tc, N_KV_HEADS, ATTN_HD), lp["kn"]).to(self.mat_dtype)
                    v = qkv[..., 9216:10240].view(1, Tc, N_KV_HEADS, ATTN_HD)
                    q = self.eng_m.apply_partial_neox_rope_4d(q, cos_p, sin_p)
                    k = self.eng_m.apply_partial_neox_rope_4d(k, cos_p, sin_p)
                    kv_k[fi][0, :, pos0:pos1, :] = k[0].transpose(0, 1)
                    kv_v[fi][0, :, pos0:pos1, :] = v[0].transpose(0, 1)
                    if pos0 == 0:
                        att = F.scaled_dot_product_attention(
                            q.transpose(1, 2),
                            k.transpose(1, 2).repeat_interleave(4, dim=1),
                            v.transpose(1, 2).repeat_interleave(4, dim=1),
                            is_causal=(Tc > 1),
                            scale=ATTN_SCALE,
                        )
                    else:
                        k_all = kv_k[fi][:, :, :pos1, :].repeat_interleave(4, dim=1)
                        v_all = kv_v[fi][:, :, :pos1, :].repeat_interleave(4, dim=1)
                        att = F.scaled_dot_product_attention(
                            q.transpose(1, 2),
                            k_all,
                            v_all,
                            attn_mask=chunk_mask,
                            is_causal=False,
                            scale=ATTN_SCALE,
                        )
                    att = att.transpose(1, 2).reshape(1, Tc, D_MODEL) * torch.sigmoid(gate.float()).to(self.mat_dtype)
                    h = h + self.lin_rot_in(self.cod_m.fwht64_last_dim(att, self.H64), lp["wo"])
                    fi += 1
                else:
                    qkvz = self.lin_rot_in(x_rot, lp["w_qkvz"]).float()
                    qkv_c = qkvz[..., :8192]
                    z_c = qkvz[..., 8192:].view(1, Tc, DN_VAL_HEADS, DN_HD)
                    ab = F.linear(x.float(), lp["w_ab"])
                    a_raw, b_raw = ab[..., :32], ab[..., 32:]
                    qkv_cat = torch.cat([dn_conv[di], qkv_c.transpose(1, 2)], dim=2)
                    dn_conv[di][0].copy_(qkv_cat[0, :, -3:])
                    c_act = F.silu(F.conv1d(qkv_cat, lp["conv_w"].unsqueeze(1), groups=8192)).transpose(1, 2)
                    qr = F.normalize(c_act[..., :2048].view(1, Tc, DN_KEY_HEADS, DN_HD), p=2.0, dim=-1, eps=RMS_EPS) * DN_Q_SCALE
                    kr = F.normalize(c_act[..., 2048:4096].view(1, Tc, DN_KEY_HEADS, DN_HD), p=2.0, dim=-1, eps=RMS_EPS)
                    vr = c_act[..., 4096:].view(1, Tc, DN_VAL_HEADS, DN_HD)
                    qr = qr.repeat_interleave(2, dim=2)
                    kr = kr.repeat_interleave(2, dim=2)
                    g_log = lp["neg_exp_A"].view(1, 1, -1) * F.softplus(a_raw + lp["dt_bias"].view(1, 1, -1))
                    beta = torch.sigmoid(b_raw)
                    core, S_cur = self.eng_m.deltanet_prefill_chunkwise(qr, kr, vr, g_log, beta, S_init=dn_S[di], chunk_size=64)
                    dn_S[di][0].copy_(S_cur[0])
                    normed = self.eng_m.rms_norm_fp32(core, lp["la_n"])
                    gated = (normed * F.silu(z_c)).reshape(1, Tc, D_MODEL).to(self.mat_dtype)
                    h = h + self.lin_rot_in(self.cod_m.fwht64_last_dim(gated, self.H64), lp["wout"])
                    di += 1

                xf = self.eng_m.rms_norm_fp32(h, lp["po_ln"]).to(self.mat_dtype)
                xfr = self.cod_m.fwht64_last_dim(xf, self.H64)
                gu = self.lin_rot_in(xfr, lp["w_gu"])
                c_mlp = (F.silu(gu[..., :D_FFN].float()).to(self.mat_dtype) * gu[..., D_FFN:])
                h = h + self.wdown_forward(c_mlp, lp["wd"])
            last_h = h[:, -1:, :]

        hl = self.eng_m.rms_norm_fp32(last_h, self.final_ln).to(self.mat_dtype)
        hl_rot = self.cod_m.fwht64_last_dim(hl, self.H64)
        logits = self.lin_rot_in(hl_rot[:, 0, :], self.lm_head_q).float()
        return logits[0]

    def _decode_one_graphable(self, static_tok, static_pos, ar_buf, kv_k, kv_v, dn_S, dn_conv):
        """100% static-shape GPU-only B=1 decode step for torch.cuda.CUDAGraph capture."""
        torch, F = self.torch, self.F
        h = self.embed_lookup_gpu(static_tok).view(1, 1, D_MODEL)
        cos_p = self.rope_cos.index_select(0, static_pos).view(1, 1, 1, ROTARY_DIM // 2)
        sin_p = self.rope_sin.index_select(0, static_pos).view(1, 1, 1, ROTARY_DIM // 2)
        attn_bias = torch.where(ar_buf <= static_pos.unsqueeze(1), 0.0, -1.0e9).view(1, 1, 1, -1)

        fi = di = 0
        for l, lp in enumerate(self.layers):
            x = self.eng_m.rms_norm_fp32(h, lp["in_ln"]).to(self.mat_dtype)
            x_rot = self.cod_m.fwht64_last_dim(x, self.H64)
            if lp["is_full"]:
                qkv = self.lin_rot_in(x_rot, lp["w_qkv"])
                qg = qkv[..., :8192].view(1, 1, N_ATTN_HEADS, 2 * ATTN_HD)
                q = self.eng_m.rms_norm_fp32(qg[..., :ATTN_HD], lp["qn"]).to(self.mat_dtype)
                gate = qg[..., ATTN_HD:].reshape(1, 1, D_MODEL)
                k = self.eng_m.rms_norm_fp32(qkv[..., 8192:9216].view(1, 1, N_KV_HEADS, ATTN_HD), lp["kn"]).to(self.mat_dtype)
                v = qkv[..., 9216:10240].view(1, 1, N_KV_HEADS, ATTN_HD)
                q = self.eng_m.apply_partial_neox_rope_4d(q, cos_p, sin_p)
                k = self.eng_m.apply_partial_neox_rope_4d(k, cos_p, sin_p)
                idx_kv = static_pos.view(1, 1, 1, 1).expand(1, N_KV_HEADS, 1, ATTN_HD)
                kv_k[fi].scatter_(2, idx_kv, k.transpose(1, 2))
                kv_v[fi].scatter_(2, idx_kv, v.transpose(1, 2))
                q_grp = q[:, 0].view(1, N_KV_HEADS, 4, ATTN_HD)
                scores = torch.matmul(q_grp.float(), kv_k[fi].float().transpose(-1, -2)) * ATTN_SCALE + attn_bias
                probs = F.softmax(scores, dim=-1).to(self.mat_dtype)
                att = torch.matmul(probs, kv_v[fi]).reshape(1, 1, D_MODEL)
                att = att * torch.sigmoid(gate.float()).to(self.mat_dtype)
                y_mix = self.lin_rot_in(self.cod_m.fwht64_last_dim(att, self.H64), lp["wo"])
                fi += 1
            else:
                qkvz = self.lin_rot_in(x_rot, lp["w_qkvz"]).float()
                qkv = qkvz[:, 0, :8192]
                z = qkvz[:, 0, 8192:].view(1, DN_VAL_HEADS, DN_HD)
                ab = F.linear(x[:, 0, :].float(), lp["w_ab"])
                a_raw, b_raw = ab[:, :32], ab[:, 32:]
                hist = dn_conv[di]
                cw = lp["conv_w"]
                co = hist[:, :, 0] * cw[:, 0] + hist[:, :, 1] * cw[:, 1] + hist[:, :, 2] * cw[:, 2] + qkv * cw[:, 3]
                dn_conv[di].copy_(torch.cat([hist[:, :, 1:], qkv.unsqueeze(-1)], dim=-1))
                c_act = F.silu(co)
                qr = F.normalize(c_act[:, :2048].view(1, DN_KEY_HEADS, DN_HD), p=2.0, dim=-1, eps=RMS_EPS) * DN_Q_SCALE
                kr = F.normalize(c_act[:, 2048:4096].view(1, DN_KEY_HEADS, DN_HD), p=2.0, dim=-1, eps=RMS_EPS)
                vr = c_act[:, 4096:].view(1, DN_VAL_HEADS, DN_HD)
                qr = qr.repeat_interleave(2, dim=1)
                kr = kr.repeat_interleave(2, dim=1)
                dec = torch.exp(lp["neg_exp_A"].unsqueeze(0) * F.softplus(a_raw + lp["dt_bias"].unsqueeze(0)))
                beta = torch.sigmoid(b_raw)
                S_next, core = self.eng_m.deltanet_decode_step(dn_S[di], qr, kr, vr, dec, beta)
                dn_S[di].copy_(S_next)
                normed = self.eng_m.rms_norm_fp32(core, lp["la_n"])
                gated = (normed * F.silu(z)).reshape(1, 1, D_MODEL).to(self.mat_dtype)
                y_mix = self.lin_rot_in(self.cod_m.fwht64_last_dim(gated, self.H64), lp["wout"])
                di += 1

            h = h + y_mix
            xf = self.eng_m.rms_norm_fp32(h, lp["po_ln"]).to(self.mat_dtype)
            xfr = self.cod_m.fwht64_last_dim(xf, self.H64)
            gu = self.lin_rot_in(xfr, lp["w_gu"])
            c_mlp = (F.silu(gu[..., :D_FFN].float()).to(self.mat_dtype) * gu[..., D_FFN:])
            h = h + self.wdown_forward(c_mlp, lp["wd"])

        hl = self.eng_m.rms_norm_fp32(h[:, 0, :], self.final_ln).to(self.mat_dtype)
        hl_rot = self.cod_m.fwht64_last_dim(hl, self.H64)
        logits = self.lin_rot_in(hl_rot, self.lm_head_q)
        return logits[0]

    def _sample_from_gpu_logits(
        self,
        logits_1d,
        seen_mask,
        temperature: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
        rng: np.random.Generator,
    ) -> int:
        torch = self.torch
        if temperature <= 1e-7 and presence_penalty == 0.0:
            return int(torch.argmax(logits_1d).item())
        lg = logits_1d.float()
        if presence_penalty != 0.0:
            lg = lg - seen_mask.float() * float(presence_penalty)
        if temperature <= 1e-7:
            return int(torch.argmax(lg).item())
        if 0 < top_k < lg.shape[0]:
            vals, idxs = torch.topk(lg, top_k)
            vals_np = vals.cpu().numpy().astype(np.float64)
            idxs_np = idxs.cpu().numpy()
        else:
            vals_np = lg.cpu().numpy().astype(np.float64)
            idxs_np = np.arange(lg.shape[0], dtype=np.int64)
        scaled = (vals_np - vals_np.max()) / float(temperature)
        probs = np.exp(scaled)
        probs /= probs.sum()
        if 0.0 < top_p < 1.0:
            order = np.argsort(-probs)
            probs = probs[order]
            idxs_np = idxs_np[order]
            csum = np.cumsum(probs)
            keep = (csum - probs) < top_p
            keep[0] = True
            probs = probs[keep]
            idxs_np = idxs_np[keep]
            probs /= probs.sum()
        return int(rng.choice(idxs_np, p=probs))

    def generate_b1_cudagraph(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        kv_window: int = 1024,
        ignore_eos: bool = False,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        on_token=None,
    ) -> dict[str, Any]:
        torch = self.torch
        with torch.no_grad():
            pids = self.tok.encode(prompt, add_special_tokens=False).ids
            Tp = len(pids)
            max_seq = max(kv_window, Tp + max_new_tokens + 8)
            if max_seq > self.rope_cos.shape[0]:
                inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float64, device=self.device) / ROTARY_DIM))
                pos = torch.arange(max_seq + 1024, dtype=torch.float64, device=self.device)
                freqs = torch.outer(pos, inv_freq)
                self.rope_cos = freqs.cos().float()
                self.rope_sin = freqs.sin().float()

            kv_k = [torch.zeros((1, N_KV_HEADS, max_seq, ATTN_HD), dtype=self.mat_dtype, device=self.device) for _ in range(len(FULL_LAYERS))]
            kv_v = [torch.zeros((1, N_KV_HEADS, max_seq, ATTN_HD), dtype=self.mat_dtype, device=self.device) for _ in range(len(FULL_LAYERS))]
            dn_S = [torch.zeros((1, DN_VAL_HEADS, DN_HD, DN_HD), dtype=torch.float32, device=self.device) for _ in range(N_LAYERS - len(FULL_LAYERS))]
            dn_conv = [torch.zeros((1, 8192, 3), dtype=torch.float32, device=self.device) for _ in range(N_LAYERS - len(FULL_LAYERS))]
            seen_mask = torch.zeros((VOCAB_SIZE,), dtype=torch.bool, device=self.device)
            rng = np.random.Generator(np.random.PCG64(seed))

            torch.cuda.synchronize()
            t_p0 = time.perf_counter()
            logits0 = self.prefill_single(pids, kv_k, kv_v, dn_S, dn_conv)
            nxt0 = self._sample_from_gpu_logits(logits0, seen_mask, temperature, top_p, top_k, presence_penalty, rng)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t_p0

            if (nxt0 in STOP_IDS) and not ignore_eos:
                return {
                    "text": "",
                    "gen_ids": [],
                    "total_tokens": 0,
                    "think_tokens": 0,
                    "decode_tokens": 0,
                    "prefill_s": prefill_s,
                    "decode_s": 0.0,
                    "decode_tok_s": 0.0,
                    "closed_think": False,
                    "hit_eos": True,
                    "peak_vram_gib": torch.cuda.max_memory_allocated(self.device) / (1024**3),
                }

            gen_ids = [nxt0]
            seen_mask[nxt0] = True
            closed_th = (nxt0 == THINK_CLOSE_ID)
            think_toks = 1 if closed_th else 0
            hit_eos = False
            if on_token is not None:
                on_token(self.tok.decode([nxt0], skip_special_tokens=False))

            static_tok = torch.tensor([nxt0], dtype=torch.long, device=self.device)
            static_pos = torch.tensor([Tp], dtype=torch.long, device=self.device)
            ar_buf = torch.arange(max_seq, device=self.device, dtype=torch.long).unsqueeze(0)

            S_bak = [s.clone() for s in dn_S]
            c_bak = [c.clone() for c in dn_conv]
            for _ in range(2):
                _ = self._decode_one_graphable(static_tok, static_pos, ar_buf, kv_k, kv_v, dn_S, dn_conv)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out_logits = self._decode_one_graphable(static_tok, static_pos, ar_buf, kv_k, kv_v, dn_S, dn_conv)

            for s, sb in zip(dn_S, S_bak):
                s.copy_(sb)
            for c, cb in zip(dn_conv, c_bak):
                c.copy_(cb)
            static_tok.fill_(nxt0)
            static_pos.fill_(Tp)
            torch.cuda.synchronize()

            t_d0 = time.perf_counter()
            dec_tokens = 0
            for _ in range(2, max_new_tokens + 1):
                g.replay()
                tid = self._sample_from_gpu_logits(static_out_logits, seen_mask, temperature, top_p, top_k, presence_penalty, rng)
                dec_tokens += 1
                if (tid in STOP_IDS) and not ignore_eos:
                    hit_eos = True
                    break
                gen_ids.append(tid)
                seen_mask[tid] = True
                if tid == THINK_CLOSE_ID and not closed_th:
                    closed_th = True
                    think_toks = len(gen_ids)
                if on_token is not None:
                    on_token(self.tok.decode([tid], skip_special_tokens=False))
                static_tok.fill_(tid)
                static_pos.add_(1)
            torch.cuda.synchronize()
            decode_s = max(1e-6, time.perf_counter() - t_d0)
            return {
                "text": self.tok.decode(gen_ids, skip_special_tokens=False),
                "gen_ids": gen_ids,
                "total_tokens": len(gen_ids),
                "think_tokens": think_toks if closed_th else len(gen_ids),
                "decode_tokens": dec_tokens,
                "prefill_s": prefill_s,
                "decode_s": decode_s,
                "decode_tok_s": dec_tokens / decode_s,
                "closed_think": closed_th,
                "hit_eos": hit_eos,
                "peak_vram_gib": torch.cuda.max_memory_allocated(self.device) / (1024**3),
            }


def format_chat_prompt(user_prompt: str, enable_thinking: bool = True) -> str:
    if enable_thinking:
        return f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    return f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def format_messages_prompt(messages: list[dict[str, Any]], enable_thinking: bool = True) -> str:
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict) and part.get("type") == "text"
            )
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if enable_thinking:
        parts.append("<|im_start|>assistant\n<think>\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def _format_qwen_prompt(user_prompt: str) -> str:
    return format_chat_prompt(user_prompt, enable_thinking=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cuckoo v1 Inference CLI (Apple Metal & NVIDIA CUDA)")
    ap.add_argument("--sph", type=Path, required=True, help="Path to Cuckoo v1 .sph file")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to Qwen3.5-9B tokenizer.json")
    ap.add_argument("--prompt", type=str, required=True, help="User prompt text")
    ap.add_argument("--backend", choices=["auto", "metal", "cuda"], default="auto")
    ap.add_argument("--temp", type=float, default=0.60, help="Sampling temperature (default: 0.60)")
    ap.add_argument("--presence-penalty", type=float, default=0.75, help="Presence penalty (default: 0.75)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    backend = args.backend
    if backend == "auto":
        try:
            import mlx.core  # noqa: F401
            backend = "metal"
        except Exception:
            backend = "cuda"

    prompt_fmt = format_chat_prompt(args.prompt, enable_thinking=True)
    if backend == "metal":
        eng = Sph15MetalTurboEngine(args.sph, args.tokenizer, codec_py=HERE / "sph3_codec_runtime.py")
        out = eng.generate_batch(
            [prompt_fmt],
            max_new_tokens=args.max_tokens,
            temperature=args.temp,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            seed=args.seed,
        )[0]
        print(out["text"])
        print(f"\n[CUCKOO-METAL] tokens={out['total_tokens']} | speed={out['decode_tok_s']:.2f} tok/s", flush=True)
    else:
        eng = CuSph15TurboEngine(args.sph, args.tokenizer, codec_py=HERE / "sph3_codec_runtime.py", max_pos_cache=max(8192, args.max_tokens + 2048))
        out = eng.generate_b1_cudagraph(
            prompt_fmt,
            max_new_tokens=args.max_tokens,
            kv_window=max(4096, args.max_tokens + 1024),
            temperature=args.temp,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            seed=args.seed,
        )
        print(out["text"])
        print(
            f"\n[CUCKOO-CUDA] tokens={out['total_tokens']} | speed={out['decode_tok_s']:.2f} tok/s | "
            f"peak_vram={out['peak_vram_gib']:.2f} GiB",
            flush=True,
        )


if __name__ == "__main__":
    main()
