#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cuckoo_mtp_speculative.py
================================================================================
Zero-Rollback Native Multi-Token Prediction (`MTP`, `123.3 MiB` `.sph` sidecar)
Self-Speculative Decoding Engine for `Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo`
on Apple Silicon (`Metal / MLX`, `58.8 tok/s` mean / `60.1 tok/s` peak).

Quickstart:
  python3 engine/cuckoo_mtp_speculative.py \
    --sph Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \
    --mtp-sph Qwen35_9B_v31_MTP_S63_FP16.sph \
    --tokenizer tokenizer.json \
    --prompt "Write a binary search function in Rust with unit tests."
================================================================================
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
D_MODEL = 4096
D_FFN = 12288
N_ATTN_HEADS = 16
N_KV_HEADS = 4
ATTN_HD = 256
ROTARY_DIM = 64
ROPE_BASE = 10_000_000.0
ATTN_SCALE = 1.0 / math.sqrt(ATTN_HD)
RMS_EPS = 1e-6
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


SPH3_MAGIC = b"SPH3V30\0"


def _specialize_mtp_wdown_src(tmpl: str, sc_g: int, quant_mode: str, lut16: list[float] | None) -> str:
    """Specializes 2-tok / 4-tok Metal W_down template for v2.1 (-8), SPH3 HI16_FP16 (-7.5f), or SPH3 S63_FP16 (LUT[n])."""
    import re
    qm = str(quant_mode).upper()
    if qm == "S63_FP16":
        assert lut16 is not None and len(lut16) == 16, f"S63_FP16 requires 16-entry lut16 (got {lut16})"
        vals = ", ".join(f"{float(v):.6f}f" for v in lut16)
        lut_decl = f"constexpr float LUT[16] = {{{vals}}};"
        repl = r"LUT[\1]"
    elif qm == "HI16_FP16":
        lut_decl = ""
        repl = r"(float(\1) - 7.5f)"
    else:
        lut_decl = ""
        repl = r"float(int(\1) - 8)"
    src = tmpl.replace("SC_G", str(sc_g)).replace("LUT_DECL", lut_decl)
    return re.sub(r"NIB_DEQ\(([^)]+)\)", repl, src)


# Custom 2-token Split-K=4 Metal kernel for W_down [12288, 4096]:
# Reads every uint32 weight word ONCE from DRAM and accumulates BOTH c_in[0, k] and c_in[1, k]!
_METAL_WDOWN_2TOK_SRC_TEMPLATE = """
    LUT_DECL
    uint gid_x = threadgroup_position_in_grid.x; // 0 .. 63 (64 outputs)
    uint gid_y = threadgroup_position_in_grid.y; // 0 .. 3  (SPLIT_K = 4 -> 3072 K-rows/split)
    uint tid = thread_index_in_threadgroup;      // 0 .. 255
    uint tx = tid & 7;                           // 0 .. 7
    uint ty = tid >> 3;                          // 0 .. 31

    uint k_start = gid_y * 3072 + ty;
    uint k_end   = (gid_y + 1) * 3072;
    uint g_shift = (SC_G == 128) ? 1 : 0;
    uint n_gam_row = (SC_G == 128) ? 32 : 64;
    uint gam_col = gid_x >> g_shift;
    uint w_col = (gid_x << 3) + tx;

    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    float b0=0.f, b1=0.f, b2=0.f, b3=0.f, b4=0.f, b5=0.f, b6=0.f, b7=0.f;
    for (uint k = k_start; k < k_end; k += 32) {
        float c0 = float(c_in[k]);
        float c1 = float(c_in[12288 + k]);
        if (c0 != 0.0f || c1 != 0.0f) {
            float gv = float(gam[k * n_gam_row + gam_col]);
            float cg0 = c0 * gv;
            float cg1 = c1 * gv;
            uint w = w_u32[k * 512 + w_col];
            uint n0 = w & 0xFu, n1 = (w >> 4) & 0xFu, n2 = (w >> 8) & 0xFu, n3 = (w >> 12) & 0xFu;
            uint n4 = (w >> 16) & 0xFu, n5 = (w >> 20) & 0xFu, n6 = (w >> 24) & 0xFu, n7 = (w >> 28) & 0xFu;
            float d0 = NIB_DEQ(n0), d1 = NIB_DEQ(n1), d2 = NIB_DEQ(n2), d3 = NIB_DEQ(n3);
            float d4 = NIB_DEQ(n4), d5 = NIB_DEQ(n5), d6 = NIB_DEQ(n6), d7 = NIB_DEQ(n7);
            a0 = fma(d0, cg0, a0); b0 = fma(d0, cg1, b0);
            a1 = fma(d1, cg0, a1); b1 = fma(d1, cg1, b1);
            a2 = fma(d2, cg0, a2); b2 = fma(d2, cg1, b2);
            a3 = fma(d3, cg0, a3); b3 = fma(d3, cg1, b3);
            a4 = fma(d4, cg0, a4); b4 = fma(d4, cg1, b4);
            a5 = fma(d5, cg0, a5); b5 = fma(d5, cg1, b5);
            a6 = fma(d6, cg0, a6); b6 = fma(d6, cg1, b6);
            a7 = fma(d7, cg0, a7); b7 = fma(d7, cg1, b7);
        }
    }

    threadgroup float smem0[32][64];
    threadgroup float smem1[32][64];
    uint oc = tx << 3;
    smem0[ty][oc+0]=a0; smem0[ty][oc+1]=a1; smem0[ty][oc+2]=a2; smem0[ty][oc+3]=a3;
    smem0[ty][oc+4]=a4; smem0[ty][oc+5]=a5; smem0[ty][oc+6]=a6; smem0[ty][oc+7]=a7;
    smem1[ty][oc+0]=b0; smem1[ty][oc+1]=b1; smem1[ty][oc+2]=b2; smem1[ty][oc+3]=b3;
    smem1[ty][oc+4]=b4; smem1[ty][oc+5]=b5; smem1[ty][oc+6]=b6; smem1[ty][oc+7]=b7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64) {
        float s0 = 0.0f, s1 = 0.0f;
        for (uint r = 0; r < 32; ++r) {
            s0 += smem0[r][tid];
            s1 += smem1[r][tid];
        }
        uint col_out = (gid_x << 6) + tid;
        out_part[(gid_y * 2 + 0) * 4096 + col_out] = s0;
        out_part[(gid_y * 2 + 1) * 4096 + col_out] = s1;
    }
"""

# Custom 4-token Split-K=4 Metal kernel for W_down [12288, 4096] (K=3 draft -> 4-token verify!):
# Reads every uint32 weight word ONCE from DRAM and accumulates ALL 4 tokens in registers (16 KB smem)!
_METAL_WDOWN_4TOK_SRC_TEMPLATE = """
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
            uint n0 = w & 0xFu, n1 = (w >> 4) & 0xFu, n2 = (w >> 8) & 0xFu, n3 = (w >> 12) & 0xFu;
            uint n4 = (w >> 16) & 0xFu, n5 = (w >> 20) & 0xFu, n6 = (w >> 24) & 0xFu, n7 = (w >> 28) & 0xFu;
            float d0 = NIB_DEQ(n0), d1 = NIB_DEQ(n1), d2 = NIB_DEQ(n2), d3 = NIB_DEQ(n3);
            float d4 = NIB_DEQ(n4), d5 = NIB_DEQ(n5), d6 = NIB_DEQ(n6), d7 = NIB_DEQ(n7);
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

# Register-resident multi-step Metal kernel for GatedDeltaNet speculative verification (Kt = 2, 3, 4):
# Reads S0 ONCE into thread registers, executes ALL Kt steps in registers, and emits [S1..SKt] + ot!
# Cuts 24 DeltaNet layers from 16-19.5 ms down to 1.86-2.27 ms on Apple Silicon Metal (~9x faster!).
_METAL_DN_VERIFY_K_TEMPLATE = """
    uint tile_x = threadgroup_position_in_grid.x; // 0..3 (32 cols each)
    uint h      = threadgroup_position_in_grid.y; // 0..31 (32 val heads)
    uint tid    = thread_index_in_threadgroup;    // 0..127
    uint tx     = tid & 31;                       // 0..31 (coalesced col offset)
    uint ty     = tid >> 5;                       // 0..3  (row chunk of 32)

    uint col_v  = (tile_x << 5) + tx;             // 0..127
    uint r_base = ty << 5;                        // 0, 32, 64, 96
    uint s_base = h * 16384 + r_base * 128 + col_v;

    float s[32];
    for (uint r = 0; r < 32; ++r) {
        s[r] = S0[s_base + r * 128];
    }

    threadgroup float smem[4][32];
    threadgroup float k_sh[128];
    threadgroup float q_sh[128];

    for (uint step = 0; step < KT_STEPS; ++step) {
        uint sh_idx = step * 32 + h;
        uint v_off  = sh_idx * 128;
        k_sh[tid] = kr[v_off + tid];
        q_sh[tid] = qr[v_off + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float d = dec[sh_idx];
        float b = bet[sh_idx];
        float p_kv = 0.0f;
        for (uint r = 0; r < 32; ++r) {
            float sr = s[r] * d;
            s[r] = sr;
            p_kv = fma(sr, k_sh[r_base + r], p_kv);
        }
        smem[ty][tx] = p_kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
        float dv = (vr[v_off + col_v] - kv) * b;

        float p_ot = 0.0f;
        uint out_step_base = step * 524288 + s_base; // 32 * 16384 = 524288
        for (uint r = 0; r < 32; ++r) {
            float sr = fma(k_sh[r_base + r], dv, s[r]);
            s[r] = sr;
            p_ot = fma(sr, q_sh[r_base + r], p_ot);
            S_out[out_step_base + r * 128] = sr;
        }
        smem[ty][tx] = p_ot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ty == 0) {
            ot_out[v_off + col_v] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


class MtpSph15MetalSpecEngine:
    """
    Attaches a `~123.3 MiB` `qwen35_9b_mtp_sph15_*.sph` sidecar to `Sph15MetalTurboEngine`
    for Zero-Rollback 2-Token Lossless Self-Speculative Decoding!
    """

    def __init__(self, turbo, mtp_sph_path: Path):
        self.turbo = turbo
        mx = turbo.mx
        self.mx = mx
        self.act_dtype = getattr(turbo, "act_dtype", mx.float16)
        act_dt = self.act_dtype
        self._neg_inf_val = -60000.0 if act_dt == mx.float16 else -1.0e9
        self.main_quant_mode = str(getattr(turbo, "quant_mode", "S63_FP16")).upper()
        self.main_lut16 = getattr(turbo, "lut16_list", None)
        eng_mod = load_mod(HERE / "cuckoo_engine.py", "cuckoo_eng_spec_ref")
        self.sample_fn = eng_mod.sample_token_from_logits_np
        self._wd_kern_cache: dict[tuple[int, int, str], Any] = {}

        def _get_wd_kern(kt_tok: int, sc_g: int, qm: str, lut16: list[float] | None):
            qm_u = str(qm).upper()
            key = (int(kt_tok), int(sc_g), qm_u)
            if key not in self._wd_kern_cache:
                tmpl = _METAL_WDOWN_4TOK_SRC_TEMPLATE if kt_tok == 4 else _METAL_WDOWN_2TOK_SRC_TEMPLATE
                hdr_lut = ""
                src = _specialize_mtp_wdown_src(tmpl, sc_g, qm_u, lut16)
                if qm_u == "S63_FP16" and lut16 is not None:
                    vals = ", ".join(f"{float(v):.6f}f" for v in lut16)
                    hdr_lut = f"constant float LUT[16] = {{{vals}}};\n"
                    src = src.replace(f"constexpr float LUT[16] = {{{vals}}};", "")
                self._wd_kern_cache[key] = mx.fast.metal_kernel(
                    name=f"sph_wdown_{kt_tok}tok_split4_sg{sc_g}_{qm_u.lower()}",
                    input_names=["c_in", "w_u32", "gam"],
                    output_names=["out_part"],
                    header=hdr_lut,
                    source=src,
                )
            return self._wd_kern_cache[key]

        self._get_wd_kern = _get_wd_kern
        self._kern_wd2_64 = _get_wd_kern(2, 64, self.main_quant_mode, self.main_lut16)
        self._kern_wd2_128 = _get_wd_kern(2, 128, self.main_quant_mode, self.main_lut16)
        self._kern_wd4_64 = _get_wd_kern(4, 64, self.main_quant_mode, self.main_lut16)
        self._kern_wd4_128 = _get_wd_kern(4, 128, self.main_quant_mode, self.main_lut16)
        self._kern_dn_k = {
            kt: mx.fast.metal_kernel(
                name=f"sph15_deltanet_verify_k{kt}",
                input_names=["S0", "qr", "kr", "vr", "dec", "bet"],
                output_names=["S_out", "ot_out"],
                source=_METAL_DN_VERIFY_K_TEMPLATE.replace("KT_STEPS", str(kt)),
            )
            for kt in (2, 3, 4)
        }

        @mx.compile
        def _dn_prep_k(qkvz_k, ab_k, ch0, cw, dt_b, neg_exp_A):
            Kt = qkvz_k.shape[1]
            qkv = qkvz_k[:, :, :8192]
            z = qkvz_k[:, :, 8192:].reshape(1, Kt, DN_VAL_HEADS, DN_HD)
            a_raw = ab_k[:, :, :32].astype(mx.float32)
            b_raw = ab_k[:, :, 32:].astype(mx.float32)

            xp = mx.concatenate([ch0, qkv], axis=1)
            co = (
                xp[:, 0:Kt] * cw[:, 0][None, None, :]
                + xp[:, 1 : Kt + 1] * cw[:, 1][None, None, :]
                + xp[:, 2 : Kt + 2] * cw[:, 2][None, None, :]
                + xp[:, 3 : Kt + 3] * cw[:, 3][None, None, :]
            )
            ca = co * mx.sigmoid(co)
            qr = mx.repeat(ca[:, :, :2048].reshape(1, Kt, 16, 1, 128).astype(mx.float32), 2, axis=3).reshape(1, Kt, 32, 128)
            kr = mx.repeat(ca[:, :, 2048:4096].reshape(1, Kt, 16, 1, 128).astype(mx.float32), 2, axis=3).reshape(1, Kt, 32, 128)
            vr = ca[:, :, 4096:].reshape(1, Kt, 32, 128).astype(mx.float32)
            qr = qr * mx.rsqrt(mx.sum(qr * qr, axis=-1, keepdims=True) + RMS_EPS) * DN_Q_SCALE
            kr = kr * mx.rsqrt(mx.sum(kr * kr, axis=-1, keepdims=True) + RMS_EPS)

            xsp = a_raw + dt_b[None, :, :]
            sp_v = mx.maximum(xsp, 0.0) + mx.log1p(mx.exp(-mx.abs(xsp)))
            dec = mx.exp(neg_exp_A[None, :, :] * sp_v)
            bet = mx.sigmoid(b_raw)
            return qr, kr, vr, dec, bet, z, xp

        @mx.compile
        def _dn_post_k(ot, z, la_n):
            Kt = ot.shape[1]
            normed = mx.fast.rms_norm(ot, la_n, RMS_EPS)
            zf = z.astype(mx.float32)
            return (normed * (zf * mx.sigmoid(zf))).astype(act_dt).reshape(1, Kt, D_MODEL)

        kern_dn_k = self._kern_dn_k

        # Fused 2-token GatedDeltaNet step returning BOTH (S_1, ch_1) AND (S_2, ch_2)!
        def _deltanet_verify2_fused(qkvz2, ab2, ch0, cw, dt_b, neg_exp_A, S0, la_n):
            qr, kr, vr, dec, bet, z, xp = _dn_prep_k(qkvz2, ab2, ch0, cw, dt_b, neg_exp_A)
            S_stack, ot = kern_dn_k[2](
                inputs=[S0, qr, kr, vr, dec, bet],
                grid=(4 * 128, DN_VAL_HEADS, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(2, 1, DN_VAL_HEADS, DN_HD, DN_HD), (1, 2, DN_VAL_HEADS, DN_HD)],
                output_dtypes=[mx.float32, mx.float32],
            )
            gated = _dn_post_k(ot, z, la_n)
            return S_stack[0], xp[:, 1:4, :], S_stack[1], xp[:, 2:5, :], gated

        @mx.compile
        def _fullattn_qkv_2tok_prep(qkv_out, qn, kn, cos_2, sin_2):
            # qkv_out: [1, 2, 10240], cos_2 / sin_2: [1, 1, 2, 64]
            qg = qkv_out[..., :8192].reshape(1, 2, N_ATTN_HEADS, 512)
            k_raw = qkv_out[..., 8192:9216].reshape(1, 2, N_KV_HEADS, ATTN_HD)
            v = qkv_out[..., 9216:10240].reshape(1, 2, N_KV_HEADS, ATTN_HD).transpose(0, 2, 1, 3)

            q = mx.fast.rms_norm(qg[..., :256], qn, RMS_EPS).transpose(0, 2, 1, 3)
            gate_sig = mx.sigmoid(qg[..., 256:].reshape(1, 2, D_MODEL))
            k = mx.fast.rms_norm(k_raw, kn, RMS_EPS).transpose(0, 2, 1, 3)

            qr, q_nope = q[..., :64], q[..., 64:]
            kr, k_nope = k[..., :64], k[..., 64:]
            qr = qr * cos_2 + mx.concatenate([-qr[..., 32:], qr[..., :32]], axis=-1) * sin_2
            kr = kr * cos_2 + mx.concatenate([-kr[..., 32:], kr[..., :32]], axis=-1) * sin_2
            q_out = mx.concatenate([qr, q_nope], axis=-1).astype(act_dt)
            k_out = mx.concatenate([kr, k_nope], axis=-1).astype(act_dt)
            return q_out, k_out, v, gate_sig

        def _deltanet_verify4_fused(qkvz4, ab4, ch0, cw, dt_b, neg_exp_A, S0, la_n):
            qr, kr, vr, dec, bet, z, xp = _dn_prep_k(qkvz4, ab4, ch0, cw, dt_b, neg_exp_A)
            S_stack, ot = kern_dn_k[4](
                inputs=[S0, qr, kr, vr, dec, bet],
                grid=(4 * 128, DN_VAL_HEADS, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(4, 1, DN_VAL_HEADS, DN_HD, DN_HD), (1, 4, DN_VAL_HEADS, DN_HD)],
                output_dtypes=[mx.float32, mx.float32],
            )
            ch_stack = [xp[:, 1:4, :], xp[:, 2:5, :], xp[:, 3:6, :], xp[:, 4:7, :]]
            gated = _dn_post_k(ot, z, la_n)
            return S_stack, ch_stack, gated

        self._dn_prep_k = _dn_prep_k
        self._dn_post_k = _dn_post_k

        @mx.compile
        def _fullattn_qkv_4tok_prep(qkv_out, qn, kn, cos_4, sin_4):
            qg = qkv_out[..., :8192].reshape(1, 4, N_ATTN_HEADS, 512)
            k_raw = qkv_out[..., 8192:9216].reshape(1, 4, N_KV_HEADS, ATTN_HD)
            v = qkv_out[..., 9216:10240].reshape(1, 4, N_KV_HEADS, ATTN_HD).transpose(0, 2, 1, 3)

            q = mx.fast.rms_norm(qg[..., :256], qn, RMS_EPS).transpose(0, 2, 1, 3)
            gate_sig = mx.sigmoid(qg[..., 256:].reshape(1, 4, D_MODEL))
            k = mx.fast.rms_norm(k_raw, kn, RMS_EPS).transpose(0, 2, 1, 3)

            qr, q_nope = q[..., :64], q[..., 64:]
            kr, k_nope = k[..., :64], k[..., 64:]
            qr = qr * cos_4 + mx.concatenate([-qr[..., 32:], qr[..., :32]], axis=-1) * sin_4
            kr = kr * cos_4 + mx.concatenate([-kr[..., 32:], kr[..., :32]], axis=-1) * sin_4
            q_out = mx.concatenate([qr, q_nope], axis=-1).astype(act_dt)
            k_out = mx.concatenate([kr, k_nope], axis=-1).astype(act_dt)
            return q_out, k_out, v, gate_sig

        self._deltanet_verify2_fused = _deltanet_verify2_fused
        self._deltanet_verify4_fused = _deltanet_verify4_fused
        self._fullattn_qkv_2tok_prep = _fullattn_qkv_2tok_prep
        self._fullattn_qkv_4tok_prep = _fullattn_qkv_4tok_prep
        self._prefix_cache: dict[str, Any] | None = None
        self.load_sidecar(mtp_sph_path)

    def load_sidecar(self, mtp_sph_path: Path) -> None:
        mx = self.mx

        with mtp_sph_path.open("rb") as f:
            magic = f.read(8)
            ver, hdr_len = struct.unpack("<II", f.read(8))
            if magic != SPH3_MAGIC or ver != 3:
                raise ValueError(f"Unsupported MTP .sph format: magic={magic!r}, ver={ver} (expected SPH3V30 v3)")
            mtp_ver = 3
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 16 + hdr_len
            toc = {e["name"]: e for e in hdr["toc"]}

            mtp_qm = str(hdr.get("quant_mode", "S63_FP16")).upper()
            mtp_lut16 = [float(x) for x in hdr["lut16"]] if "lut16" in hdr else None
            self.mtp_sph_version = mtp_ver
            self.mtp_quant_mode = mtp_qm
            self.mtp_lut16 = mtp_lut16

            def rd_raw(nm: str):
                e = toc[nm]
                f.seek(data_base + e["offset"])
                raw = f.read(e["nbytes"])
                fmt_str = str(e.get("fmt", e.get("dtype", "raw_fp32"))).lower()
                if fmt_str in ("raw_fp16", "float16"):
                    arr = np.frombuffer(raw, dtype=np.float16).copy().reshape(e["shape"]).astype(np.float32)
                elif fmt_str in ("raw_bf16", "bfloat16"):
                    u32_bf = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                    arr = u32_bf.view(np.float32).copy().reshape(e["shape"])
                else:
                    arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(e["shape"])
                a = mx.array(arr, dtype=mx.float32)
                mx.eval(a)
                return a

            def rd_q(nm: str):
                e = toc[nm]
                R_s, C_s = e["stored_shape"]
                sc_g = e["scale_group"]
                f.seek(data_base + e["off_w"])
                u32 = np.frombuffer(f.read(e["len_w"]), dtype=np.uint32).copy().reshape(R_s, C_s // 8)
                f.seek(data_base + e["off_sc"])
                sc_f16 = np.frombuffer(f.read(e["len_sc"]), dtype=np.float16).copy().reshape(R_s, C_s // sc_g)
                return u32, sc_f16, sc_g

            def mk_qspec(names: list[str], swz8: bool = False) -> dict[str, Any]:
                parts = [rd_q(nm) for nm in names]
                sc_g = parts[0][2]
                u32_c = np.concatenate([p[0] for p in parts], axis=0) if len(parts) > 1 else parts[0][0]
                gam_c = np.concatenate([p[1] for p in parts], axis=0) if len(parts) > 1 else parts[0][1]
                if swz8 and mtp_ver == 3 and mtp_qm == "S63_FP16" and sc_g == 64 and (u32_c.shape[1] % 8 == 0):
                    r_orig = int(u32_c.shape[0])
                    r_pad = ((r_orig + 7) // 8) * 8
                    if r_pad > r_orig:
                        u32_c = np.pad(u32_c, ((0, r_pad - r_orig), (0, 0)))
                        gam_c = np.pad(gam_c, ((0, r_pad - r_orig), (0, 0)))
                    n_kg = int(u32_c.shape[1]) // 8
                    w_swz = np.ascontiguousarray(u32_c.reshape(r_pad // 8, 8, n_kg, 8).transpose(0, 2, 1, 3))
                    sc_swz = np.ascontiguousarray(gam_c.reshape(r_pad // 8, 8, n_kg).transpose(0, 2, 1))
                    w_mx = mx.array(w_swz)
                    sc_mx = mx.array(sc_swz, dtype=mx.float16)
                    mx.eval(w_mx, sc_mx)
                    return {
                        "w": mx.zeros((r_orig, 0), dtype=mx.uint8),
                        "w_swz": w_mx, "sc_swz": sc_mx, "r_orig": r_orig, "swz8": True,
                        "sc": None, "bi": None, "sg": sc_g, "qm": mtp_qm, "lut16": mtp_lut16,
                    }
                w_mx = mx.array(u32_c)
                if mtp_ver == 3:
                    sc_mx = mx.array(gam_c, dtype=mx.float16)
                    if mtp_qm == "HI16_FP16":
                        bi_mx = (-7.5 * sc_mx.astype(mx.float32)).astype(mx.float16)
                        mx.eval(w_mx, sc_mx, bi_mx)
                    else:
                        bi_mx = None
                        mx.eval(w_mx, sc_mx)
                else:
                    sc_mx = mx.array(gam_c).astype(mx.bfloat16)
                    bi_mx = (-8.0 * sc_mx.astype(mx.float32)).astype(mx.bfloat16)
                    mx.eval(w_mx, sc_mx, bi_mx)
                return {"w": w_mx, "sc": sc_mx, "bi": bi_mx, "sg": sc_g, "qm": mtp_qm, "lut16": mtp_lut16}

            self.mtp_hdr = hdr
            self.rope_offset = int(hdr.get("rope_offset", 0))
            self.emb_first = bool(hdr.get("emb_first", True))
            self.mtp = {
                "pre_emb_ln": rd_raw("mtp.pre_fc_norm_embedding"),
                "pre_hid_ln": rd_raw("mtp.pre_fc_norm_hidden"),
                "fc": mk_qspec(["mtp.fc"], swz8=True),
                "in_ln": rd_raw("mtp.in_ln"),
                "po_ln": rd_raw("mtp.po_ln"),
                "qn": rd_raw("mtp.qn"),
                "kn": rd_raw("mtp.kn"),
                "norm": rd_raw("mtp.norm"),
                "w_qkv": mk_qspec(["mtp.wq", "mtp.wk", "mtp.wv"], swz8=True),
                "wo": mk_qspec(["mtp.wo"], swz8=True),
                "w_gu": mk_qspec(["mtp.wg", "mtp.wu"], swz8=True),
                "wd": mk_qspec(["mtp.wd"], swz8=False),
            }

    def wdown_2tok_or_any(self, c_act, wd_spec: dict[str, Any]):
        mx = self.mx
        qm = wd_spec.get("qm", self.main_quant_mode)
        lut = wd_spec.get("lut16", self.main_lut16)
        if c_act.size == 4 * D_FFN:
            kern = self._get_wd_kern(4, wd_spec["sg"], qm, lut)
            parts = kern(
                inputs=[c_act.reshape(4, D_FFN), wd_spec["w"], wd_spec["sc"]],
                grid=(64 * 256, 4, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(4, 4, D_MODEL)],
                output_dtypes=[mx.float32],
            )[0]
            y_had = mx.sum(parts, axis=0, keepdims=True).astype(self.act_dtype)
            return self.turbo._rot64_only(y_had, self.turbo.h64_mx).reshape(*c_act.shape[:-1], D_MODEL)
        if c_act.size == 2 * D_FFN:
            kern = self._get_wd_kern(2, wd_spec["sg"], qm, lut)
            parts = kern(
                inputs=[c_act.reshape(2, D_FFN), wd_spec["w"], wd_spec["sc"]],
                grid=(64 * 256, 4, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(4, 2, D_MODEL)],
                output_dtypes=[mx.float32],
            )[0]
            y_had = mx.sum(parts, axis=0, keepdims=True).astype(self.act_dtype)
            return self.turbo._rot64_only(y_had, self.turbo.h64_mx).reshape(*c_act.shape[:-1], D_MODEL)
        return self.turbo.wdown_forward(c_act, wd_spec)

    def _deltanet_verify_k(self, qkvz_k, ab_k, ch0, cw, dt_b, neg_exp_A, S0, la_n):
        """Exact K_tot-step GatedDeltaNet verification returning (S_stack/list, ch_list, gated [1,K_tot,4096])."""
        mx = self.mx
        Kt = int(qkvz_k.shape[1])
        qr, kr, vr, dec, bet, z, xp = self._dn_prep_k(qkvz_k, ab_k, ch0, cw, dt_b, neg_exp_A)
        ch_list = [xp[:, j + 1 : j + 4, :] for j in range(Kt)]
        if Kt in self._kern_dn_k:
            S_stack, ot = self._kern_dn_k[Kt](
                inputs=[S0, qr, kr, vr, dec, bet],
                grid=(4 * 128, DN_VAL_HEADS, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(Kt, 1, DN_VAL_HEADS, DN_HD, DN_HD), (1, Kt, DN_VAL_HEADS, DN_HD)],
                output_dtypes=[mx.float32, mx.float32],
            )
            gated = self._dn_post_k(ot, z, la_n)
            return S_stack, ch_list, gated
        S_cur = S0
        S_list = []
        ot_list = []
        for j in range(Kt):
            S_d = S_cur * dec[:, j, :, None, None]
            kv_j = mx.sum(S_d * kr[:, j, :, :, None], axis=-2)
            del_j = (vr[:, j] - kv_j) * bet[:, j, :, None]
            S_cur = S_d + kr[:, j, :, :, None] * del_j[:, :, None, :]
            S_list.append(S_cur)
            ot_list.append(mx.sum(S_cur * qr[:, j, :, :, None], axis=-2))
        ot = mx.stack(ot_list, axis=1)
        gated = self._dn_post_k(ot, z, la_n)
        return S_list, ch_list, gated

    def _mtp_forward_step(self, tok_ids_1d, h_prev_3d, mtp_pos_start: int, mtp_k_view, mtp_v_view, cos_tbl, sin_tbl, return_u: bool = False, priming_only: bool = False):
        """
        Runs `MTP` across `Km = len(tok_ids_1d)` (`1..Tp`) steps starting at `mtp_pos_start`,
        writing into `mtp_k_view, mtp_v_view` `[1, N_KV_HEADS, max_seq, ATTN_HD]` and returning
        last-position `FP32` logits `[VOCAB_SIZE]` (and optionally `u[:, -1:, :]` for chained drafts!).
        Chunks `Km > 1024` into 1024-token slices to cap peak Metal memory on 16K-32K prompts.
        """
        mx = self.mx
        tb = self.turbo
        mp = self.mtp
        Km = int(tok_ids_1d.shape[0])
        if Km > 1024:
            last_out = None
            for c0 in range(0, Km, 1024):
                c1 = min(Km, c0 + 1024)
                is_last = (c1 == Km)
                last_out = self._mtp_forward_step(
                    tok_ids_1d[c0:c1],
                    h_prev_3d[:, c0:c1, :],
                    mtp_pos_start + c0,
                    mtp_k_view,
                    mtp_v_view,
                    cos_tbl,
                    sin_tbl,
                    return_u=(return_u and is_last),
                    priming_only=(priming_only or (not is_last)),
                )
                mx.eval(mtp_k_view, mtp_v_view)
            return last_out

        emb = tb.embed_lookup(tok_ids_1d)[None, :, :]  # [1, Km, 4096]
        _, emb_r = tb._rms_rot64(emb, mp["pre_emb_ln"], tb.h64_mx)
        _, hid_r = tb._rms_rot64(h_prev_3d, mp["pre_hid_ln"], tb.h64_mx)
        fc_in_r = mx.concatenate([emb_r, hid_r], axis=-1) if self.emb_first else mx.concatenate([hid_r, emb_r], axis=-1)
        u = tb.qmm_rot_in(fc_in_r, mp["fc"])  # [1, Km, 4096]

        _, xr = tb._rms_rot64(u, mp["in_ln"], tb.h64_mx)
        qkv = tb.qmm_rot_in(xr, mp["w_qkv"])
        r_start = mtp_pos_start + self.rope_offset
        if Km == 1:
            cp = cos_tbl[r_start : r_start + 1][:, None, None, :]
            sp = sin_tbl[r_start : r_start + 1][:, None, None, :]
            q, k, v, gate_sig = tb._fullattn_qkv_decode_prep(qkv, mp["qn"], mp["kn"], cp, sp)
            mtp_k_view[:, :, mtp_pos_start : mtp_pos_start + 1, :] = k
            mtp_v_view[:, :, mtp_pos_start : mtp_pos_start + 1, :] = v
            if priming_only:
                return None
            att = mx.fast.scaled_dot_product_attention(
                q, mtp_k_view[:, :, : mtp_pos_start + 1, :], mtp_v_view[:, :, : mtp_pos_start + 1, :],
                scale=ATTN_SCALE, mask=None,
            )
            att = att.transpose(0, 2, 1, 3).reshape(1, 1, D_MODEL) * gate_sig
        else:
            k = mx.fast.rms_norm(qkv[..., 8192:9216].reshape(1, Km, N_KV_HEADS, ATTN_HD), mp["kn"], RMS_EPS).transpose(0, 2, 1, 3)
            v = qkv[..., 9216:10240].reshape(1, Km, N_KV_HEADS, ATTN_HD).transpose(0, 2, 1, 3)
            cp = cos_tbl[r_start : r_start + Km][None, None, :, :]
            sp = sin_tbl[r_start : r_start + Km][None, None, :, :]
            kr, kn_p = k[..., :64], k[..., 64:]
            kr = kr * cp + mx.concatenate([-kr[..., 32:], kr[..., :32]], axis=-1) * sp
            k = mx.concatenate([kr, kn_p], axis=-1).astype(self.act_dtype)
            mtp_k_view[:, :, mtp_pos_start : mtp_pos_start + Km, :] = k
            mtp_v_view[:, :, mtp_pos_start : mtp_pos_start + Km, :] = v
            if priming_only:
                return None
            # Exact M103 optimization: only the LAST token needs Q/SDPA/O/MLP to predict next draft!
            qg_last = qkv[:, -1:, :8192].reshape(1, 1, N_ATTN_HEADS, 512)
            q_l = mx.fast.rms_norm(qg_last[..., :256], mp["qn"], RMS_EPS).transpose(0, 2, 1, 3)
            gate_l = mx.sigmoid(qg_last[..., 256:].reshape(1, 1, D_MODEL))
            cp_l = cp[:, :, -1:, :]
            sp_l = sp[:, :, -1:, :]
            qr_l, qn_l = q_l[..., :64], q_l[..., 64:]
            qr_l = qr_l * cp_l + mx.concatenate([-qr_l[..., 32:], qr_l[..., :32]], axis=-1) * sp_l
            q_l = mx.concatenate([qr_l, qn_l], axis=-1).astype(self.act_dtype)
            tot_k = mtp_pos_start + Km
            att = mx.fast.scaled_dot_product_attention(
                q_l, mtp_k_view[:, :, :tot_k, :], mtp_v_view[:, :, :tot_k, :], scale=ATTN_SCALE, mask=None
            )
            att = att.transpose(0, 2, 1, 3).reshape(1, 1, D_MODEL) * gate_l
            u = u[:, -1:, :]

        u = u + tb.qmm_rot_in(tb._rot64_only(att, tb.h64_mx), mp["wo"])
        _, xfr = tb._rms_rot64(u, mp["po_ln"], tb.h64_mx)
        c_act = tb._swiglu_act(tb.qmm_rot_in(xfr, mp["w_gu"]))
        u = u + self.wdown_2tok_or_any(c_act, mp["wd"])

        # MTP is strictly a draft proposer: bf16 lm_head saves ~1.36 ms/draft while Main Model stays pure FP32 (100% bit-exact)!
        _, hlr = tb._rms_rot64(u[:, -1:, :], mp["norm"], tb.h64_mx)
        logits_mtp = tb.qmm_rot_in(hlr[:, 0, :], tb.lm_head_q)
        if return_u:
            return logits_mtp[0], u[:, -1:, :]
        return logits_mtp[0]

    @staticmethod
    def _sparse_topk_probs(idx_np: np.ndarray, val_np: np.ndarray, temperature: float, top_p: float) -> tuple[list[int], np.ndarray, dict[int, float]]:
        """Exact top_k + top_p sparse probability distribution over <= top_k GPU-extracted candidates (~0.01 ms!)."""
        order = np.argsort(-val_np)
        idx_s = idx_np[order]
        val_s = val_np[order].astype(np.float64) / max(float(temperature), 1e-8)
        val_s -= float(val_s[0])
        p = np.exp(val_s)
        p /= float(p.sum())
        if 0.0 < top_p < 1.0:
            cs = np.cumsum(p)
            cut = int(np.searchsorted(cs, top_p, side="left")) + 1
            cut = max(1, min(cut, len(p)))
            idx_s = idx_s[:cut]
            p = p[:cut]
            p /= float(p.sum())
        ids_list = [int(i) for i in idx_s]
        p_dict = {int(i): float(pr) for i, pr in zip(ids_list, p)}
        return ids_list, p, p_dict

    def _gpu_extract_topk(self, logits_mx, top_k: int, presence_penalty: float, seen_ids: set[int]):
        """Extracts exact top_k (indices, float32 values) on GPU after optional presence_penalty."""
        mx = self.mx
        lg = logits_mx.astype(mx.float32)
        if presence_penalty != 0.0 and seen_ids:
            s_idx = mx.array(list(seen_ids), dtype=mx.int32)
            pen = mx.full((len(seen_ids),), float(presence_penalty), dtype=mx.float32)
            if lg.ndim == 1:
                lg = lg.at[s_idx].subtract(pen)
            else:
                lg = lg.at[:, s_idx].subtract(pen[None, :])
        k_use = min(int(top_k), int(lg.shape[-1]))
        part_idx = mx.argpartition(-lg, k_use - 1, axis=-1)[..., :k_use]
        part_val = mx.take_along_axis(lg, part_idx, axis=-1)
        return part_idx, part_val

    def _make_stream_emitter(self, gen_ids: list[int], stop: list[str] | None, on_token: Any):
        """O(1) 8-token anchor UTF-8-safe incremental stream emitter with stop-sequence holdback."""
        tok = self.turbo.tok
        stop_list = [s for s in (stop or []) if isinstance(s, str) and s]
        max_stop_len = max((len(s) for s in stop_list), default=0)
        active = (on_token is not None) or bool(stop_list)
        state: dict[str, Any] = {
            "emitted_idx": 0,
            "buf": "",
            "acc": "",
            "stopped": False,
        }

        def push() -> bool:
            if not active or state["emitted_idx"] >= len(gen_ids):
                return False
            ei = state["emitted_idx"]
            start = max(0, ei - 8)
            pref = tok.decode(gen_ids[start:ei], skip_special_tokens=False)
            full = tok.decode(gen_ids[start:], skip_special_tokens=False)
            delta = full[len(pref):] if full.startswith(pref) else tok.decode(gen_ids[ei:], skip_special_tokens=False)
            if delta.endswith("\ufffd"):
                return False
            state["emitted_idx"] = len(gen_ids)
            if not delta:
                return False
            state["acc"] += delta
            if stop_list:
                state["buf"] += delta
                best_pos = -1
                for st in stop_list:
                    idx_s = state["buf"].find(st)
                    if idx_s != -1 and (best_pos == -1 or idx_s < best_pos):
                        best_pos = idx_s
                if best_pos != -1:
                    if on_token is not None and best_pos > 0:
                        on_token(state["buf"][:best_pos])
                    cut_all = -1
                    for st in stop_list:
                        idx_a = state["acc"].find(st)
                        if idx_a != -1 and (cut_all == -1 or idx_a < cut_all):
                            cut_all = idx_a
                    if cut_all != -1:
                        state["acc"] = state["acc"][:cut_all]
                    state["buf"] = ""
                    state["stopped"] = True
                    return True
                keep_n = max(0, max_stop_len - 1)
                if len(state["buf"]) > keep_n:
                    emit_now = state["buf"][:-keep_n] if keep_n > 0 else state["buf"]
                    state["buf"] = state["buf"][-keep_n:] if keep_n > 0 else ""
                    if on_token is not None and emit_now:
                        on_token(emit_now)
            elif on_token is not None:
                on_token(delta)
            return False

        def flush() -> None:
            if not active:
                return
            ei = state["emitted_idx"]
            if ei < len(gen_ids):
                start = max(0, ei - 8)
                pref = tok.decode(gen_ids[start:ei], skip_special_tokens=False)
                full = tok.decode(gen_ids[start:], skip_special_tokens=False)
                tail = full[len(pref):] if full.startswith(pref) else tok.decode(gen_ids[ei:], skip_special_tokens=False)
                state["emitted_idx"] = len(gen_ids)
                if tail:
                    state["acc"] += tail
                    state["buf"] += tail
            if state["buf"] and on_token is not None and not state["stopped"]:
                on_token(state["buf"])
                state["buf"] = ""

        return state, push, flush

    def _prefill_b1_with_prefix_cache(
        self,
        pids: list[int],
        kv_cap: int,
        k_flat: list[Any],
        v_flat: list[Any],
        S_states: list[Any],
        conv_hist: list[Any],
        mtp_k: Any,
        mtp_v: Any,
        full_map: dict[int, int],
        dn_map: dict[int, int],
        cos_tbl: Any,
        sin_tbl: Any,
        cancel_event: Any = None,
    ) -> tuple[np.ndarray, int, list[int], Any, bool, list[Any], list[Any]]:
        """
        Exact Single-Session Prefix Cache for B=1 Metal interactive & agent loops:
        Reuses exact KV + DeltaNet + MTP state across consecutive turns sharing a prefix >= 512 tokens.
        """
        mx = self.mx
        tb = self.turbo
        Tp = len(pids)
        pc = self._prefix_cache
        pc_hit = (
            pc is not None
            and Tp > len(pc["pids"])
            and pids[: len(pc["pids"])] == pc["pids"]
        )
        prefix_cut = (Tp - 3) if Tp >= 516 else 0

        if pc_hit:
            P_c = len(pc["pids"])
            for fi in range(len(full_map)):
                for h_kv in range(N_KV_HEADS):
                    r0 = h_kv * kv_cap
                    k_flat[fi][r0 : r0 + P_c] = pc["k"][fi][0, h_kv]
                    v_flat[fi][r0 : r0 + P_c] = pc["v"][fi][0, h_kv]
            S_states = [mx.array(s) for s in pc["S"]]
            conv_hist = [mx.array(c) for c in pc["conv"]]
            mtp_k[:, :, : P_c - 1, :] = pc["mtp_k"]
            mtp_v[:, :, : P_c - 1, :] = pc["mtp_v"]
            h_prev_last = pc["h_last"]
            mx.eval(k_flat, v_flat, S_states, conv_hist, mtp_k, mtp_v)

            if prefix_cut > P_c:
                _, h_mid = tb._prefill_one_into_slot(
                    pids[P_c:prefix_cut], 0, k_flat, v_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                    return_all_hidden=True, cancel_event=cancel_event, start_pos=P_c,
                )
                h_mtp_mid = mx.concatenate([h_prev_last, h_mid[:, :-1, :]], axis=1)
                self._mtp_forward_step(
                    mx.array(pids[P_c:prefix_cut], dtype=mx.int32), h_mtp_mid, P_c - 1,
                    mtp_k, mtp_v, cos_tbl, sin_tbl, priming_only=True,
                )
                mx.eval(mtp_k, mtp_v)
                h_cut_last = h_mid[:, -1:, :]
                self._prefix_cache = {
                    "pids": list(pids[:prefix_cut]),
                    "k": [kf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :prefix_cut, :] for kf in k_flat],
                    "v": [vf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :prefix_cut, :] for vf in v_flat],
                    "S": [mx.array(s) for s in S_states],
                    "conv": [mx.array(c) for c in conv_hist],
                    "mtp_k": mtp_k[:, :, : prefix_cut - 1, :],
                    "mtp_v": mtp_v[:, :, : prefix_cut - 1, :],
                    "h_last": h_cut_last,
                }
                mx.eval(self._prefix_cache["k"], self._prefix_cache["v"], self._prefix_cache["mtp_k"], self._prefix_cache["mtp_v"], h_cut_last)
                del h_mid, h_mtp_mid

                lg0, h_tail = tb._prefill_one_into_slot(
                    pids[prefix_cut:], 0, k_flat, v_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                    return_all_hidden=True, cancel_event=cancel_event, start_pos=prefix_cut,
                )
                mtp_start_pos = prefix_cut - 1
                mtp_tok_ids_tail = pids[prefix_cut:]
                h_mtp_tail = mx.concatenate([h_cut_last, h_tail], axis=1)
                del h_tail
            else:
                lg0, h_tail = tb._prefill_one_into_slot(
                    pids[P_c:], 0, k_flat, v_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                    return_all_hidden=True, cancel_event=cancel_event, start_pos=P_c,
                )
                mtp_start_pos = P_c - 1
                mtp_tok_ids_tail = pids[P_c:]
                h_mtp_tail = mx.concatenate([h_prev_last, h_tail], axis=1)
                del h_tail
        elif prefix_cut >= 512:
            _, h_pre = tb._prefill_one_into_slot(
                pids[:prefix_cut], 0, k_flat, v_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                return_all_hidden=True, cancel_event=cancel_event, start_pos=0,
            )
            self._mtp_forward_step(
                mx.array(pids[1:prefix_cut], dtype=mx.int32), h_pre[:, :-1, :], 0,
                mtp_k, mtp_v, cos_tbl, sin_tbl, priming_only=True,
            )
            mx.eval(mtp_k, mtp_v)
            h_cut_last = h_pre[:, -1:, :]
            self._prefix_cache = {
                "pids": list(pids[:prefix_cut]),
                "k": [kf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :prefix_cut, :] for kf in k_flat],
                "v": [vf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :prefix_cut, :] for vf in v_flat],
                "S": [mx.array(s) for s in S_states],
                "conv": [mx.array(c) for c in conv_hist],
                "mtp_k": mtp_k[:, :, : prefix_cut - 1, :],
                "mtp_v": mtp_v[:, :, : prefix_cut - 1, :],
                "h_last": h_cut_last,
            }
            mx.eval(self._prefix_cache["k"], self._prefix_cache["v"], self._prefix_cache["mtp_k"], self._prefix_cache["mtp_v"], h_cut_last)
            del h_pre

            lg0, h_tail = tb._prefill_one_into_slot(
                pids[prefix_cut:], 0, k_flat, v_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                return_all_hidden=True, cancel_event=cancel_event, start_pos=prefix_cut,
            )
            mtp_start_pos = prefix_cut - 1
            mtp_tok_ids_tail = pids[prefix_cut:]
            h_mtp_tail = mx.concatenate([h_cut_last, h_tail], axis=1)
            del h_tail
        else:
            lg0, h_pref = tb._prefill_one_into_slot(
                pids, 0, k_flat, v_flat, kv_cap, S_states, conv_hist, full_map, dn_map,
                return_all_hidden=True, cancel_event=cancel_event,
            )
            mtp_start_pos = 0
            mtp_tok_ids_tail = pids[1:]
            h_mtp_tail = h_pref

        return lg0, mtp_start_pos, mtp_tok_ids_tail, h_mtp_tail, pc_hit, S_states, conv_hist

    def _grow_kv_flat_buffers(
        self,
        k_flat: list[Any],
        v_flat: list[Any],
        mtp_k_flat: Any,
        mtp_v_flat: Any,
        old_cap: int,
        new_cap: int,
    ) -> tuple[list[Any], list[Any], Any, Any]:
        """Dynamically grows flat `[N_KV_HEADS * cap, ATTN_HD]` KV buffers from `old_cap` to `new_cap`."""
        mx = self.mx
        ext = new_cap - old_cap
        z_ext = mx.zeros((1, N_KV_HEADS, ext, ATTN_HD), dtype=self.act_dtype)
        nk = [
            mx.concatenate([kf.reshape(1, N_KV_HEADS, old_cap, ATTN_HD), z_ext], axis=2).reshape(N_KV_HEADS * new_cap, ATTN_HD)
            for kf in k_flat
        ]
        nv = [
            mx.concatenate([vf.reshape(1, N_KV_HEADS, old_cap, ATTN_HD), z_ext], axis=2).reshape(N_KV_HEADS * new_cap, ATTN_HD)
            for vf in v_flat
        ]
        nmk = mx.concatenate([mtp_k_flat.reshape(1, N_KV_HEADS, old_cap, ATTN_HD), z_ext], axis=2).reshape(N_KV_HEADS * new_cap, ATTN_HD)
        nmv = mx.concatenate([mtp_v_flat.reshape(1, N_KV_HEADS, old_cap, ATTN_HD), z_ext], axis=2).reshape(N_KV_HEADS * new_cap, ATTN_HD)
        mx.eval(nk, nv, nmk, nmv)
        return nk, nv, nmk, nmv

    def generate_b1_speculative_k1_fused_greedy(
        self,
        prompt: str,
        max_new_tokens: int = 8192,
        ignore_eos: bool = False,
        stop: list[str] | None = None,
        on_token: Any = None,
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        """
        Zero-Mid-Sync Single-Graph Fused K=1 Greedy Self-Speculative Decoding:
          - Runs Verify(2) + GPU mx.where DeltaNet Commit + Causal MTP(2->1) in ONE GPU eval per step!
          - 100% BIT-IDENTICAL to non-speculative greedy decoding (`Sph15MetalTurboEngine`).
          - Supports Prefix Cache, dynamic KV growth (`kv_cap`), live streaming, `stop`, and `cancel_event`.
        """
        mx = self.mx
        tb = self.turbo
        mp = self.mtp
        pids = tb.tok.encode(prompt, add_special_tokens=False).ids
        Tp = len(pids)
        max_seq = Tp + max_new_tokens + 24
        kv_cap = min(max_seq, ((Tp + 1024 + 1023) // 1024) * 1024)

        full_map = {l: i for i, l in enumerate(sorted({3, 7, 11, 15, 19, 23, 27, 31}))}
        dn_map = {l: i for i, l in enumerate(l for l in range(32) if l not in full_map)}

        k_flat = [mx.zeros((N_KV_HEADS * kv_cap, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        v_flat = [mx.zeros((N_KV_HEADS * kv_cap, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        S_states = [mx.zeros((1, DN_VAL_HEADS, DN_HD, DN_HD), dtype=mx.float32) for _ in range(len(dn_map))]
        conv_hist = [mx.zeros((1, 3, 8192), dtype=self.act_dtype) for _ in range(len(dn_map))]
        mtp_k_init = mx.zeros((1, N_KV_HEADS, kv_cap, ATTN_HD), dtype=self.act_dtype)
        mtp_v_init = mx.zeros((1, N_KV_HEADS, kv_cap, ATTN_HD), dtype=self.act_dtype)
        cos_tbl, sin_tbl = tb.get_rope_tables_mx(max_seq + 8) if hasattr(tb, "get_rope_tables_mx") else tb.build_rope_tables_mx(mx, max_seq + 8)
        mx.eval(k_flat, v_flat, S_states, conv_hist, mtp_k_init, mtp_v_init)

        t_pref0 = time.perf_counter()
        lg0, mtp_start_pos, mtp_tok_ids_tail, h_mtp_tail, pc_hit, S_states, conv_hist = self._prefill_b1_with_prefix_cache(
            pids, kv_cap, k_flat, v_flat, S_states, conv_hist, mtp_k_init, mtp_v_init,
            full_map, dn_map, cos_tbl, sin_tbl, cancel_event=cancel_event,
        )
        tok_cur = int(np.argmax(lg0))
        if (tok_cur in STOP_IDS) and not ignore_eos:
            del k_flat, v_flat, S_states, conv_hist, mtp_k_init, mtp_v_init, h_mtp_tail
            mx.clear_cache()
            return {
                "text": "", "gen_ids": [], "total_tokens": 0, "think_tokens": 0,
                "decode_tokens": 0, "prefill_s": time.perf_counter() - t_pref0, "decode_s": 0.0,
                "decode_tok_s": 0.0, "closed_think": False, "hit_eos": True, "stop_reason": "stop",
                "cancelled": False, "draft_steps": 1, "prefix_cache_hit": pc_hit,
                "mtp_accepted": 0, "mtp_drafted": 0, "mtp_accept_rate": 0.0, "avg_toks_per_step": 0.0,
                "mtp_near_close_acc": 0, "mtp_near_close_tot": 0,
            }

        gen_ids = [tok_cur]
        st_em, push_em, flush_em = self._make_stream_emitter(gen_ids, stop, on_token)
        closed_th = (tok_cur == THINK_CLOSE_ID)
        think_toks = 1 if closed_th else 0
        hit_eos = False
        cancelled = False
        if push_em() or max_new_tokens <= 1:
            if st_em["stopped"]:
                hit_eos = True
            flush_em()
            del k_flat, v_flat, S_states, conv_hist, mtp_k_init, mtp_v_init, h_mtp_tail
            mx.clear_cache()
            return {
                "text": st_em["acc"] if st_em["stopped"] else tb.tok.decode(gen_ids, skip_special_tokens=False),
                "gen_ids": gen_ids, "total_tokens": len(gen_ids),
                "think_tokens": think_toks if closed_th else len(gen_ids),
                "decode_tokens": 0, "prefill_s": time.perf_counter() - t_pref0, "decode_s": 0.0,
                "decode_tok_s": 0.0, "closed_think": closed_th, "hit_eos": hit_eos,
                "stop_reason": "stop" if hit_eos else "length", "cancelled": False,
                "draft_steps": 1, "prefix_cache_hit": pc_hit,
                "mtp_accepted": 0, "mtp_drafted": 0, "mtp_accept_rate": 0.0, "avg_toks_per_step": 0.0,
                "mtp_near_close_acc": 0, "mtp_near_close_tot": 0,
            }

        lg_m0 = self._mtp_forward_step(
            mx.array(mtp_tok_ids_tail + [tok_cur], dtype=mx.int32), h_mtp_tail, mtp_start_pos,
            mtp_k_init, mtp_v_init, cos_tbl, sin_tbl,
        )
        mtp_k_flat = mtp_k_init.reshape(N_KV_HEADS * kv_cap, ATTN_HD)
        mtp_v_flat = mtp_v_init.reshape(N_KV_HEADS * kv_cap, ATTN_HD)
        del mtp_k_init, mtp_v_init
        d0_mx = mx.argmax(lg_m0, axis=-1).astype(mx.int32).reshape(1)
        tok_pair = mx.concatenate([mx.array([tok_cur], dtype=mx.int32), d0_mx], axis=0)
        mx.eval(tok_pair, mtp_k_flat, mtp_v_flat)
        del h_mtp_tail
        prefill_s = time.perf_counter() - t_pref0

        zero_bf16 = mx.array(0.0, dtype=self.act_dtype)
        ninf_bf16 = mx.array(self._neg_inf_val, dtype=self.act_dtype)
        one_i32 = mx.array([1], dtype=mx.int32)
        two_i32 = mx.array([2], dtype=mx.int32)
        ar2 = mx.array([0, 1], dtype=mx.int32)
        h_base = (mx.arange(N_KV_HEADS, dtype=mx.int32) * kv_cap)[:, None]
        ar_seq = mx.arange(kv_cap, dtype=mx.int32)[None, :]
        rope_off_mx = mx.array([self.rope_offset], dtype=mx.int32)

        def _submit_k1_step(tot_kv: int, tok_p, pos_m, S_in, ch_in):
            nonlocal mtp_k_flat, mtp_v_flat
            idx2 = pos_m + ar2  # [2] GPU int32
            fidx = (h_base + idx2[None, :]).reshape(-1)  # [8]
            cp = cos_tbl[idx2][None, None, :, :]
            sp_r = sin_tbl[idx2][None, None, :, :]
            mk = mx.where(ar_seq[:, :tot_kv] <= idx2[:, None], zero_bf16, ninf_bf16)[None, None, :, :]

            h_s = tb.embed_lookup(tok_p)[None, :, :]
            S1_l = [None] * len(dn_map)
            c1_l = [None] * len(dn_map)
            S2_l = [None] * len(dn_map)
            c2_l = [None] * len(dn_map)

            for l, lp in enumerate(tb.layers):
                x, xr = tb._rms_rot64(h_s, lp["in_ln"], tb.h64_mx)
                if lp["is_full"]:
                    fi = full_map[l]
                    qkv = tb.qmm_rot_in(xr, lp["w_qkv"])
                    q, k, v, gs = self._fullattn_qkv_2tok_prep(qkv, lp["qn"], lp["kn"], cp, sp_r)
                    k_flat[fi][fidx] = k.reshape(-1, ATTN_HD)
                    v_flat[fi][fidx] = v.reshape(-1, ATTN_HD)
                    kv_k_v = k_flat[fi].reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :tot_kv, :]
                    kv_v_v = v_flat[fi].reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :tot_kv, :]
                    att = mx.fast.scaled_dot_product_attention(q, kv_k_v, kv_v_v, scale=ATTN_SCALE, mask=mk)
                    att = att.transpose(0, 2, 1, 3).reshape(1, 2, D_MODEL) * gs
                    ya = tb.qmm_rot_in(tb._rot64_only(att, tb.h64_mx), lp["wo"])
                else:
                    di = dn_map[l]
                    qkvz = tb.qmm_rot_in(xr, lp["w_qkvz"])
                    ab = mx.matmul(x, lp["w_ab_T"])
                    S1, c1, S2, c2, gated = self._deltanet_verify2_fused(
                        qkvz, ab, ch_in[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"], S_in[di], lp["la_n"]
                    )
                    S1_l[di], c1_l[di], S2_l[di], c2_l[di] = S1, c1, S2, c2
                    ya = tb.qmm_rot_in(tb._rot64_only(gated, tb.h64_mx), lp["wout"])
                h_s = h_s + ya
                _, xfr = tb._rms_rot64(h_s, lp["po_ln"], tb.h64_mx)
                h_s = h_s + self.wdown_2tok_or_any(tb._swiglu_act(tb.qmm_rot_in(xfr, lp["w_gu"])), lp["wd"])

            _, hlr = tb._rms_rot64_f32(h_s, tb.final_ln, tb.h64_f32)
            top2 = mx.argmax(tb.qmm_rot_in(hlr[0], tb.lm_head_q), axis=-1).astype(mx.int32)
            draft_prev = tok_p[1]
            acc_mx = (top2[0] == draft_prev)

            S_nxt = [mx.where(acc_mx, S2_l[di], S1_l[di]) for di in range(len(dn_map))]
            c_nxt = [mx.where(acc_mx, c2_l[di], c1_l[di]) for di in range(len(dn_map))]

            emb_m = tb.embed_lookup(top2)[None, :, :]
            _, er = tb._rms_rot64(emb_m, mp["pre_emb_ln"], tb.h64_mx)
            _, hr = tb._rms_rot64(h_s, mp["pre_hid_ln"], tb.h64_mx)
            fc_in = mx.concatenate([er, hr], axis=-1) if self.emb_first else mx.concatenate([hr, er], axis=-1)
            u = tb.qmm_rot_in(fc_in, mp["fc"])
            _, xmr = tb._rms_rot64(u, mp["in_ln"], tb.h64_mx)
            idx2_m = idx2 + rope_off_mx
            cp_m = cos_tbl[idx2_m][None, None, :, :]
            sp_m = sin_tbl[idx2_m][None, None, :, :]
            mq, mk_m, mv_m, mgs = self._fullattn_qkv_2tok_prep(tb.qmm_rot_in(xmr, mp["w_qkv"]), mp["qn"], mp["kn"], cp_m, sp_m)
            mtp_k_flat[fidx] = mk_m.reshape(-1, ATTN_HD)
            mtp_v_flat[fidx] = mv_m.reshape(-1, ATTN_HD)
            mk_v = mtp_k_flat.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :tot_kv, :]
            mv_v = mtp_v_flat.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :tot_kv, :]
            matt = mx.fast.scaled_dot_product_attention(mq, mk_v, mv_v, scale=ATTN_SCALE, mask=mk)
            matt = matt.transpose(0, 2, 1, 3).reshape(1, 2, D_MODEL) * mgs
            u = u + tb.qmm_rot_in(tb._rot64_only(matt, tb.h64_mx), mp["wo"])
            _, xmfr = tb._rms_rot64(u, mp["po_ln"], tb.h64_mx)
            u = u + self.wdown_2tok_or_any(tb._swiglu_act(tb.qmm_rot_in(xmfr, mp["w_gu"])), mp["wd"])
            u_pick = mx.where(acc_mx, u[:, 1:2, :], u[:, 0:1, :])
            _, mlr = tb._rms_rot64(u_pick, mp["norm"], tb.h64_mx)
            nxt_draft = mx.argmax(tb.qmm_rot_in(mlr[:, 0, :], tb.lm_head_q), axis=-1).astype(mx.int32).reshape(1)
            nxt_cur = mx.where(acc_mx, top2[1], top2[0]).reshape(1)
            tok_p_nxt = mx.concatenate([nxt_cur, nxt_draft], axis=0)
            pos_nxt = pos_m + mx.where(acc_mx, two_i32, one_i32)
            meta_o = mx.stack([top2[0], top2[1], draft_prev, acc_mx.astype(mx.int32)], axis=0)
            mx.async_eval(meta_o, tok_p_nxt, pos_nxt, S_nxt, c_nxt, k_flat, v_flat, mtp_k_flat, mtp_v_flat)
            return meta_o, tok_p_nxt, pos_nxt, S_nxt, c_nxt

        t_dec0 = time.perf_counter()
        pos_mx = mx.array([Tp], dtype=mx.int32)
        pos_cpu = Tp
        mtp_accepted = 0
        mtp_drafted = 0
        verify_steps = 0
        near_close_acc = 0
        near_close_tot = 0

        if len(gen_ids) < max_new_tokens and (cancel_event is None or not cancel_event.is_set()):
            pend_meta, tok_pair, pos_mx, S_states, conv_hist = _submit_k1_step(min(kv_cap, pos_cpu + 4), tok_pair, pos_mx, S_states, conv_hist)
            while len(gen_ids) < max_new_tokens:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                # Pipeline next GPU step BEFORE waiting on `pend_meta` whenever KV capacity & token budget permit!
                can_pipe = (
                    (len(gen_ids) + 2 < max_new_tokens)
                    and (pos_cpu + 6 <= kv_cap)
                    and (cancel_event is None or not cancel_event.is_set())
                )
                if can_pipe:
                    nxt_meta, tok_pair, pos_mx, S_states, conv_hist = _submit_k1_step(min(kv_cap, pos_cpu + 6), tok_pair, pos_mx, S_states, conv_hist)
                else:
                    nxt_meta = None

                t0_v, t1_v, dp_v, acc_v = pend_meta.tolist()
                verify_steps += 1
                mtp_drafted += 1
                pos_cpu += 2 if acc_v else 1
                is_cl = (t0_v == THINK_CLOSE_ID or dp_v == THINK_CLOSE_ID)
                if is_cl:
                    near_close_tot += 1
                if acc_v:
                    mtp_accepted += 1
                    if is_cl:
                        near_close_acc += 1
                    if (t0_v in STOP_IDS) and not ignore_eos:
                        hit_eos = True
                        break
                    gen_ids.append(t0_v)
                    if t0_v == THINK_CLOSE_ID and not closed_th:
                        closed_th = True
                        think_toks = len(gen_ids)
                    if push_em():
                        hit_eos = True
                        break
                    if len(gen_ids) >= max_new_tokens:
                        break
                    if (t1_v in STOP_IDS) and not ignore_eos:
                        hit_eos = True
                        break
                    gen_ids.append(t1_v)
                    if t1_v == THINK_CLOSE_ID and not closed_th:
                        closed_th = True
                        think_toks = len(gen_ids)
                    if push_em():
                        hit_eos = True
                        break
                else:
                    if (t0_v in STOP_IDS) and not ignore_eos:
                        hit_eos = True
                        break
                    gen_ids.append(t0_v)
                    if t0_v == THINK_CLOSE_ID and not closed_th:
                        closed_th = True
                        think_toks = len(gen_ids)
                    if push_em():
                        hit_eos = True
                        break

                if len(gen_ids) >= max_new_tokens:
                    break
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                if nxt_meta is not None:
                    pend_meta = nxt_meta
                else:
                    if pos_cpu + 6 > kv_cap and kv_cap < max_seq:
                        new_cap = min(max_seq, max(pos_cpu + 1024, kv_cap * 2))
                        k_flat, v_flat, mtp_k_flat, mtp_v_flat = self._grow_kv_flat_buffers(
                            k_flat, v_flat, mtp_k_flat, mtp_v_flat, kv_cap, new_cap
                        )
                        kv_cap = new_cap
                        h_base = (mx.arange(N_KV_HEADS, dtype=mx.int32) * kv_cap)[:, None]
                        ar_seq = mx.arange(kv_cap, dtype=mx.int32)[None, :]
                    pend_meta, tok_pair, pos_mx, S_states, conv_hist = _submit_k1_step(min(kv_cap, pos_cpu + 4), tok_pair, pos_mx, S_states, conv_hist)

        flush_em()
        decode_s = max(1e-6, time.perf_counter() - t_dec0)
        dec_tokens = max(0, len(gen_ids) - 1) + (1 if hit_eos else 0)
        del k_flat, v_flat, S_states, conv_hist, mtp_k_flat, mtp_v_flat
        mx.clear_cache()
        txt_final = st_em["acc"] if st_em["stopped"] else tb.tok.decode(gen_ids, skip_special_tokens=False)
        return {
            "text": txt_final,
            "gen_ids": gen_ids,
            "total_tokens": len(gen_ids),
            "think_tokens": think_toks if closed_th else len(gen_ids),
            "decode_tokens": dec_tokens,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "decode_tok_s": dec_tokens / decode_s,
            "closed_think": closed_th,
            "hit_eos": hit_eos,
            "stop_reason": "stop" if (hit_eos or st_em["stopped"]) else ("cancelled" if cancelled else "length"),
            "cancelled": cancelled,
            "draft_steps": 1,
            "prefix_cache_hit": pc_hit,
            "mtp_accepted": mtp_accepted,
            "mtp_drafted": mtp_drafted,
            "mtp_accept_rate": round(mtp_accepted / max(1, mtp_drafted), 4),
            "avg_toks_per_step": round(dec_tokens / max(1, verify_steps), 3),
            "mtp_near_close_acc": near_close_acc,
            "mtp_near_close_tot": near_close_tot,
        }

    def generate_b1_speculative_k1_fused_stochastic(
        self,
        prompt: str,
        max_new_tokens: int = 8192,
        ignore_eos: bool = False,
        temperature: float = 0.60,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.75,
        seed: int = 42,
        stop: list[str] | None = None,
        on_token: Any = None,
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        """
        Zero-Mid-Sync Single-Graph Fused K=1 Stochastic Self-Speculative Decoding (Metal / MLX):
          - Runs Verify(2) + exact GPU presence_penalty mask + GPU top_k/top_p + exact GPU Leviathan-Chen
            rejection & residual sampling + GPU mx.where DeltaNet Commit + Causal MTP(2->1) in ONE
            `mx.async_eval` pipelined GPU graph per step!
          - Eliminates the 2x synchronous `mx.eval` + NumPy CPU stalls in the production sampling regime
            (`T=0.60, pp=0.75, top_p=0.95, top_k=20`).
        """
        mx = self.mx
        tb = self.turbo
        mp = self.mtp
        mx.random.seed(int(seed))
        pids = tb.tok.encode(prompt, add_special_tokens=False).ids
        Tp = len(pids)
        max_seq = Tp + max_new_tokens + 24
        kv_cap = min(max_seq, ((Tp + 1024 + 1023) // 1024) * 1024)

        full_map = {l: i for i, l in enumerate(sorted({3, 7, 11, 15, 19, 23, 27, 31}))}
        dn_map = {l: i for i, l in enumerate(l for l in range(32) if l not in full_map)}

        k_flat = [mx.zeros((N_KV_HEADS * kv_cap, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        v_flat = [mx.zeros((N_KV_HEADS * kv_cap, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        S_states = [mx.zeros((1, DN_VAL_HEADS, DN_HD, DN_HD), dtype=mx.float32) for _ in range(len(dn_map))]
        conv_hist = [mx.zeros((1, 3, 8192), dtype=self.act_dtype) for _ in range(len(dn_map))]
        mtp_k_init = mx.zeros((1, N_KV_HEADS, kv_cap, ATTN_HD), dtype=self.act_dtype)
        mtp_v_init = mx.zeros((1, N_KV_HEADS, kv_cap, ATTN_HD), dtype=self.act_dtype)
        cos_tbl, sin_tbl = tb.get_rope_tables_mx(max_seq + 8) if hasattr(tb, "get_rope_tables_mx") else tb.build_rope_tables_mx(mx, max_seq + 8)
        mx.eval(k_flat, v_flat, S_states, conv_hist, mtp_k_init, mtp_v_init)

        t_pref0 = time.perf_counter()
        lg0, mtp_start_pos, mtp_tok_ids_tail, h_mtp_tail, pc_hit, S_states, conv_hist = self._prefill_b1_with_prefix_cache(
            pids, kv_cap, k_flat, v_flat, S_states, conv_hist, mtp_k_init, mtp_v_init,
            full_map, dn_map, cos_tbl, sin_tbl, cancel_event=cancel_event,
        )

        vocab_size = int(lg0.shape[-1])
        k_use = min(max(1, int(top_k)), vocab_size)
        use_pp = abs(float(presence_penalty)) > 1e-9
        inv_temp = mx.array(1.0 / max(float(temperature), 1e-8), dtype=mx.float32)
        top_p_f = mx.array(float(top_p), dtype=mx.float32)
        pp_f32 = mx.array(float(presence_penalty), dtype=mx.float32)
        zero_f32 = mx.array(0.0, dtype=mx.float32)
        one_f32 = mx.array(1.0, dtype=mx.float32)
        eps_f32 = mx.array(1e-12, dtype=mx.float32)
        eps_div = mx.array(1e-30, dtype=mx.float32)
        k_max_i32 = mx.array(k_use - 1, dtype=mx.int32)

        def _gpu_sample_from_sorted(ids_s, probs_s, u_val):
            cdf = mx.cumsum(probs_s, axis=0)
            pick = mx.minimum(mx.sum((cdf <= u_val).astype(mx.int32)), k_max_i32)
            return ids_s[pick]

        def _gpu_topk_dist(logits_1d, sm_vec):
            lg = logits_1d.reshape(-1).astype(mx.float32)
            if use_pp:
                lg = lg - sm_vec
            part_idx = mx.argpartition(-lg, k_use - 1)[:k_use]
            part_val = mx.take_along_axis(lg, part_idx, axis=0)
            ord_i = mx.argsort(-part_val)
            ids_s = mx.take_along_axis(part_idx, ord_i, axis=0).astype(mx.int32)
            val_s = mx.take_along_axis(part_val, ord_i, axis=0)
            p_raw = mx.softmax((val_s - val_s[0]) * inv_temp, axis=0)
            if 0.0 < float(top_p) < 1.0:
                cs_excl = mx.cumsum(p_raw, axis=0) - p_raw
                p_m = mx.where(cs_excl < top_p_f, p_raw, zero_f32)
                p_m = p_m / mx.maximum(mx.sum(p_m), eps_f32)
            else:
                p_m = p_raw
            return ids_s, p_m

        seen_mask = mx.zeros((vocab_size,), dtype=mx.float32)
        lg0_mx = mx.array(lg0, dtype=mx.float32)
        t0_ids, t0_p = _gpu_topk_dist(lg0_mx, seen_mask)
        t0_mx = _gpu_sample_from_sorted(t0_ids, t0_p, mx.random.uniform(shape=()))
        tok_cur = int(t0_mx.item())

        if (tok_cur in STOP_IDS) and not ignore_eos:
            del k_flat, v_flat, S_states, conv_hist, mtp_k_init, mtp_v_init, h_mtp_tail, seen_mask
            mx.clear_cache()
            return {
                "text": "", "gen_ids": [], "total_tokens": 0, "think_tokens": 0,
                "decode_tokens": 0, "prefill_s": time.perf_counter() - t_pref0, "decode_s": 0.0,
                "decode_tok_s": 0.0, "closed_think": False, "hit_eos": True, "stop_reason": "stop",
                "cancelled": False, "draft_steps": 1, "prefix_cache_hit": pc_hit,
                "mtp_accepted": 0, "mtp_drafted": 0, "mtp_accept_rate": 0.0, "avg_toks_per_step": 0.0,
                "mtp_near_close_acc": 0, "mtp_near_close_tot": 0,
            }

        gen_ids = [tok_cur]
        if use_pp:
            seen_mask = seen_mask.at[t0_mx].add(pp_f32 - seen_mask[t0_mx])
        st_em, push_em, flush_em = self._make_stream_emitter(gen_ids, stop, on_token)
        closed_th = (tok_cur == THINK_CLOSE_ID)
        think_toks = 1 if closed_th else 0
        hit_eos = False
        cancelled = False
        if push_em() or max_new_tokens <= 1:
            if st_em["stopped"]:
                hit_eos = True
            flush_em()
            del k_flat, v_flat, S_states, conv_hist, mtp_k_init, mtp_v_init, h_mtp_tail, seen_mask
            mx.clear_cache()
            return {
                "text": st_em["acc"] if st_em["stopped"] else tb.tok.decode(gen_ids, skip_special_tokens=False),
                "gen_ids": gen_ids, "total_tokens": len(gen_ids),
                "think_tokens": think_toks if closed_th else len(gen_ids),
                "decode_tokens": 0, "prefill_s": time.perf_counter() - t_pref0, "decode_s": 0.0,
                "decode_tok_s": 0.0, "closed_think": closed_th, "hit_eos": hit_eos,
                "stop_reason": "stop" if hit_eos else "length", "cancelled": False,
                "draft_steps": 1, "prefix_cache_hit": pc_hit,
                "mtp_accepted": 0, "mtp_drafted": 0, "mtp_accept_rate": 0.0, "avg_toks_per_step": 0.0,
                "mtp_near_close_acc": 0, "mtp_near_close_tot": 0,
            }

        lg_m0 = self._mtp_forward_step(
            mx.array(mtp_tok_ids_tail + [tok_cur], dtype=mx.int32), h_mtp_tail, mtp_start_pos,
            mtp_k_init, mtp_v_init, cos_tbl, sin_tbl,
        )
        mtp_k_flat = mtp_k_init.reshape(N_KV_HEADS * kv_cap, ATTN_HD)
        mtp_v_flat = mtp_v_init.reshape(N_KV_HEADS * kv_cap, ATTN_HD)
        del mtp_k_init, mtp_v_init
        q_ids_prev, q_probs_prev = _gpu_topk_dist(lg_m0, seen_mask)
        d0_mx = _gpu_sample_from_sorted(q_ids_prev, q_probs_prev, mx.random.uniform(shape=())).reshape(1)
        tok_pair = mx.concatenate([mx.array([tok_cur], dtype=mx.int32), d0_mx], axis=0)
        mx.eval(tok_pair, q_ids_prev, q_probs_prev, seen_mask, mtp_k_flat, mtp_v_flat)
        del h_mtp_tail
        prefill_s = time.perf_counter() - t_pref0

        zero_bf16 = mx.array(0.0, dtype=self.act_dtype)
        ninf_bf16 = mx.array(self._neg_inf_val, dtype=self.act_dtype)
        one_i32 = mx.array([1], dtype=mx.int32)
        two_i32 = mx.array([2], dtype=mx.int32)
        ar2 = mx.array([0, 1], dtype=mx.int32)
        h_base = (mx.arange(N_KV_HEADS, dtype=mx.int32) * kv_cap)[:, None]
        ar_seq = mx.arange(kv_cap, dtype=mx.int32)[None, :]
        rope_off_mx = mx.array([self.rope_offset], dtype=mx.int32)

        def _submit_k1_stoch_step(tot_kv: int, tok_p, q_ids_in, q_probs_in, sm_in, pos_m, S_in, ch_in):
            nonlocal mtp_k_flat, mtp_v_flat
            idx2 = pos_m + ar2
            fidx = (h_base + idx2[None, :]).reshape(-1)
            cp = cos_tbl[idx2][None, None, :, :]
            sp_r = sin_tbl[idx2][None, None, :, :]
            mk = mx.where(ar_seq[:, :tot_kv] <= idx2[:, None], zero_bf16, ninf_bf16)[None, None, :, :]

            h_s = tb.embed_lookup(tok_p)[None, :, :]
            S1_l = [None] * len(dn_map)
            c1_l = [None] * len(dn_map)
            S2_l = [None] * len(dn_map)
            c2_l = [None] * len(dn_map)

            for l, lp in enumerate(tb.layers):
                x, xr = tb._rms_rot64(h_s, lp["in_ln"], tb.h64_mx)
                if lp["is_full"]:
                    fi = full_map[l]
                    qkv = tb.qmm_rot_in(xr, lp["w_qkv"])
                    q, k, v, gs = self._fullattn_qkv_2tok_prep(qkv, lp["qn"], lp["kn"], cp, sp_r)
                    k_flat[fi][fidx] = k.reshape(-1, ATTN_HD)
                    v_flat[fi][fidx] = v.reshape(-1, ATTN_HD)
                    kv_k_v = k_flat[fi].reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :tot_kv, :]
                    kv_v_v = v_flat[fi].reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :tot_kv, :]
                    att = mx.fast.scaled_dot_product_attention(q, kv_k_v, kv_v_v, scale=ATTN_SCALE, mask=mk)
                    att = att.transpose(0, 2, 1, 3).reshape(1, 2, D_MODEL) * gs
                    ya = tb.qmm_rot_in(tb._rot64_only(att, tb.h64_mx), lp["wo"])
                else:
                    di = dn_map[l]
                    qkvz = tb.qmm_rot_in(xr, lp["w_qkvz"])
                    ab = mx.matmul(x, lp["w_ab_T"])
                    S1, c1, S2, c2, gated = self._deltanet_verify2_fused(
                        qkvz, ab, ch_in[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"], S_in[di], lp["la_n"]
                    )
                    S1_l[di], c1_l[di], S2_l[di], c2_l[di] = S1, c1, S2, c2
                    ya = tb.qmm_rot_in(tb._rot64_only(gated, tb.h64_mx), lp["wout"])
                h_s = h_s + ya
                _, xfr = tb._rms_rot64(h_s, lp["po_ln"], tb.h64_mx)
                h_s = h_s + self.wdown_2tok_or_any(tb._swiglu_act(tb.qmm_rot_in(xfr, lp["w_gu"])), lp["wd"])

            _, hlr = tb._rms_rot64_f32(h_s, tb.final_ln, tb.h64_f32)
            logits_2 = tb.qmm_rot_in(hlr[0], tb.lm_head_q)  # [2, V] float32
            draft_prev = tok_p[1]

            # Exact GPU Leviathan-Chen rejection sampling at pos 0
            m0_ids, m0_p = _gpu_topk_dist(logits_2[0], sm_in)
            p_m_d = mx.sum(mx.where(m0_ids == draft_prev, m0_p, zero_f32))
            p_q_d = mx.sum(mx.where(q_ids_in == draft_prev, q_probs_in, zero_f32))
            u_acc = mx.random.uniform(shape=())
            acc_mx = (p_q_d > zero_f32) & (u_acc < mx.minimum(one_f32, p_m_d / mx.maximum(p_q_d, eps_div)))

            # Residual token if rejected: max(0, p_m - p_q) over exact top_k sparse supports
            match_mq = (m0_ids[:, None] == q_ids_in[None, :])
            q_on_m0 = mx.sum(mx.where(match_mq, q_probs_in[None, :], zero_f32), axis=1)
            res_w = mx.maximum(zero_f32, m0_p - q_on_m0)
            res_sum = mx.sum(res_w)
            res_p = mx.where(res_sum > eps_f32, res_w / mx.maximum(res_sum, eps_f32), m0_p)
            tok_corr = _gpu_sample_from_sorted(m0_ids, res_p, mx.random.uniform(shape=()))

            # Bonus token at pos 1 (with exact presence_penalty including draft_prev)
            if use_pp:
                sm_plus_d = sm_in.at[draft_prev].add(pp_f32 - sm_in[draft_prev])
            else:
                sm_plus_d = sm_in
            m1_ids, m1_p = _gpu_topk_dist(logits_2[1], sm_plus_d)
            tok_bonus = _gpu_sample_from_sorted(m1_ids, m1_p, mx.random.uniform(shape=()))

            tok_emit0 = mx.where(acc_mx, draft_prev, tok_corr)
            tok_emit1 = tok_bonus
            if use_pp:
                sm_a = sm_in.at[tok_emit0].add(pp_f32 - sm_in[tok_emit0])
                sm_nxt = sm_a.at[tok_emit1].add(mx.where(acc_mx, pp_f32 - sm_a[tok_emit1], zero_f32))
            else:
                sm_nxt = sm_in

            S_nxt = [mx.where(acc_mx, S2_l[di], S1_l[di]) for di in range(len(dn_map))]
            c_nxt = [mx.where(acc_mx, c2_l[di], c1_l[di]) for di in range(len(dn_map))]

            top2_mtp = mx.stack([tok_emit0, tok_emit1], axis=0)
            emb_m = tb.embed_lookup(top2_mtp)[None, :, :]
            _, er = tb._rms_rot64(emb_m, mp["pre_emb_ln"], tb.h64_mx)
            _, hr = tb._rms_rot64(h_s, mp["pre_hid_ln"], tb.h64_mx)
            fc_in = mx.concatenate([er, hr], axis=-1) if self.emb_first else mx.concatenate([hr, er], axis=-1)
            u = tb.qmm_rot_in(fc_in, mp["fc"])
            _, xmr = tb._rms_rot64(u, mp["in_ln"], tb.h64_mx)
            idx2_m = idx2 + rope_off_mx
            cp_m = cos_tbl[idx2_m][None, None, :, :]
            sp_m = sin_tbl[idx2_m][None, None, :, :]
            mq, mk_m, mv_m, mgs = self._fullattn_qkv_2tok_prep(tb.qmm_rot_in(xmr, mp["w_qkv"]), mp["qn"], mp["kn"], cp_m, sp_m)
            mtp_k_flat[fidx] = mk_m.reshape(-1, ATTN_HD)
            mtp_v_flat[fidx] = mv_m.reshape(-1, ATTN_HD)
            mk_v = mtp_k_flat.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :tot_kv, :]
            mv_v = mtp_v_flat.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD)[:, :, :tot_kv, :]
            matt = mx.fast.scaled_dot_product_attention(mq, mk_v, mv_v, scale=ATTN_SCALE, mask=mk)
            matt = matt.transpose(0, 2, 1, 3).reshape(1, 2, D_MODEL) * mgs
            u = u + tb.qmm_rot_in(tb._rot64_only(matt, tb.h64_mx), mp["wo"])
            _, xmfr = tb._rms_rot64(u, mp["po_ln"], tb.h64_mx)
            u = u + self.wdown_2tok_or_any(tb._swiglu_act(tb.qmm_rot_in(xmfr, mp["w_gu"])), mp["wd"])
            u_pick = mx.where(acc_mx, u[:, 1:2, :], u[:, 0:1, :])
            _, mlr = tb._rms_rot64(u_pick, mp["norm"], tb.h64_mx)
            logits_mtp = tb.qmm_rot_in(mlr[:, 0, :], tb.lm_head_q)
            q_ids_nxt, q_probs_nxt = _gpu_topk_dist(logits_mtp, sm_nxt)
            nxt_draft = _gpu_sample_from_sorted(q_ids_nxt, q_probs_nxt, mx.random.uniform(shape=())).reshape(1)

            nxt_cur = mx.where(acc_mx, tok_emit1, tok_emit0).reshape(1)
            tok_p_nxt = mx.concatenate([nxt_cur, nxt_draft], axis=0)
            pos_nxt = pos_m + mx.where(acc_mx, two_i32, one_i32)
            meta_o = mx.stack([tok_emit0, tok_emit1, draft_prev, acc_mx.astype(mx.int32)], axis=0)
            mx.async_eval(meta_o, tok_p_nxt, q_ids_nxt, q_probs_nxt, sm_nxt, pos_nxt, S_nxt, c_nxt, k_flat, v_flat, mtp_k_flat, mtp_v_flat)
            return meta_o, tok_p_nxt, q_ids_nxt, q_probs_nxt, sm_nxt, pos_nxt, S_nxt, c_nxt

        t_dec0 = time.perf_counter()
        pos_mx = mx.array([Tp], dtype=mx.int32)
        pos_cpu = Tp
        mtp_accepted = 0
        mtp_drafted = 0
        verify_steps = 0
        near_close_acc = 0
        near_close_tot = 0

        if len(gen_ids) < max_new_tokens and (cancel_event is None or not cancel_event.is_set()):
            pend_meta, tok_pair, q_ids_prev, q_probs_prev, seen_mask, pos_mx, S_states, conv_hist = _submit_k1_stoch_step(
                min(kv_cap, pos_cpu + 4), tok_pair, q_ids_prev, q_probs_prev, seen_mask, pos_mx, S_states, conv_hist
            )
            while len(gen_ids) < max_new_tokens:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                can_pipe = (
                    (len(gen_ids) + 2 < max_new_tokens)
                    and (pos_cpu + 6 <= kv_cap)
                    and (cancel_event is None or not cancel_event.is_set())
                )
                if can_pipe:
                    nxt_meta, tok_pair, q_ids_prev, q_probs_prev, seen_mask, pos_mx, S_states, conv_hist = _submit_k1_stoch_step(
                        min(kv_cap, pos_cpu + 6), tok_pair, q_ids_prev, q_probs_prev, seen_mask, pos_mx, S_states, conv_hist
                    )
                else:
                    nxt_meta = None

                t0_v, t1_v, dp_v, acc_v = pend_meta.tolist()
                verify_steps += 1
                mtp_drafted += 1
                pos_cpu += 2 if acc_v else 1
                is_cl = (t0_v == THINK_CLOSE_ID or dp_v == THINK_CLOSE_ID)
                if is_cl:
                    near_close_tot += 1
                if acc_v:
                    mtp_accepted += 1
                    if is_cl:
                        near_close_acc += 1
                    if (t0_v in STOP_IDS) and not ignore_eos:
                        hit_eos = True
                        break
                    gen_ids.append(t0_v)
                    if t0_v == THINK_CLOSE_ID and not closed_th:
                        closed_th = True
                        think_toks = len(gen_ids)
                    if push_em():
                        hit_eos = True
                        break
                    if len(gen_ids) >= max_new_tokens:
                        break
                    if (t1_v in STOP_IDS) and not ignore_eos:
                        hit_eos = True
                        break
                    gen_ids.append(t1_v)
                    if t1_v == THINK_CLOSE_ID and not closed_th:
                        closed_th = True
                        think_toks = len(gen_ids)
                    if push_em():
                        hit_eos = True
                        break
                else:
                    if (t0_v in STOP_IDS) and not ignore_eos:
                        hit_eos = True
                        break
                    gen_ids.append(t0_v)
                    if t0_v == THINK_CLOSE_ID and not closed_th:
                        closed_th = True
                        think_toks = len(gen_ids)
                    if push_em():
                        hit_eos = True
                        break

                if len(gen_ids) >= max_new_tokens:
                    break
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                if nxt_meta is not None:
                    pend_meta = nxt_meta
                else:
                    if pos_cpu + 6 > kv_cap and kv_cap < max_seq:
                        new_cap = min(max_seq, max(pos_cpu + 1024, kv_cap * 2))
                        k_flat, v_flat, mtp_k_flat, mtp_v_flat = self._grow_kv_flat_buffers(
                            k_flat, v_flat, mtp_k_flat, mtp_v_flat, kv_cap, new_cap
                        )
                        kv_cap = new_cap
                        h_base = (mx.arange(N_KV_HEADS, dtype=mx.int32) * kv_cap)[:, None]
                        ar_seq = mx.arange(kv_cap, dtype=mx.int32)[None, :]
                    pend_meta, tok_pair, q_ids_prev, q_probs_prev, seen_mask, pos_mx, S_states, conv_hist = _submit_k1_stoch_step(
                        min(kv_cap, pos_cpu + 4), tok_pair, q_ids_prev, q_probs_prev, seen_mask, pos_mx, S_states, conv_hist
                    )

        flush_em()
        decode_s = max(1e-6, time.perf_counter() - t_dec0)
        dec_tokens = max(0, len(gen_ids) - 1) + (1 if hit_eos else 0)
        del k_flat, v_flat, S_states, conv_hist, mtp_k_flat, mtp_v_flat, seen_mask
        mx.clear_cache()
        txt_final = st_em["acc"] if st_em["stopped"] else tb.tok.decode(gen_ids, skip_special_tokens=False)
        return {
            "text": txt_final,
            "gen_ids": gen_ids,
            "total_tokens": len(gen_ids),
            "think_tokens": think_toks if closed_th else len(gen_ids),
            "decode_tokens": dec_tokens,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "decode_tok_s": dec_tokens / decode_s,
            "closed_think": closed_th,
            "hit_eos": hit_eos,
            "stop_reason": "stop" if (hit_eos or st_em["stopped"]) else ("cancelled" if cancelled else "length"),
            "cancelled": cancelled,
            "draft_steps": 1,
            "prefix_cache_hit": pc_hit,
            "mtp_accepted": mtp_accepted,
            "mtp_drafted": mtp_drafted,
            "mtp_accept_rate": round(mtp_accepted / max(1, mtp_drafted), 4),
            "avg_toks_per_step": round(dec_tokens / max(1, verify_steps), 3),
            "mtp_near_close_acc": near_close_acc,
            "mtp_near_close_tot": near_close_tot,
        }

    def generate_b1_speculative_k(
        self,
        prompt: str,
        draft_steps: int = 3,
        max_new_tokens: int = 8192,
        ignore_eos: bool = False,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        stop: list[str] | None = None,
        on_token: Any = None,
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        """
        General Zero-Rollback K-Draft (`K = 1..4`, verifying `K + 1` tokens in ONE 32-layer pass!)
        Lossless Self-Speculative Decoding Engine:
          - Greedy (`T=0, pp=0`): 100% BIT-IDENTICAL to non-speculative generation for ANY K!
          - Stochastic (`T>0`): Exact sequential Leviathan-Chen rejection sampling (`p_target == p_main`)!
          - Supports live `on_token` streaming, `stop` sequences, `cancel_event`, and dynamic KV growth.
        """
        mx = self.mx
        tb = self.turbo
        K = int(draft_steps)
        assert 1 <= K <= 4
        is_pure_greedy = (temperature <= 1e-7 and presence_penalty == 0.0)
        if K == 1 and is_pure_greedy:
            return self.generate_b1_speculative_k1_fused_greedy(
                prompt,
                max_new_tokens=max_new_tokens,
                ignore_eos=ignore_eos,
                stop=stop,
                on_token=on_token,
                cancel_event=cancel_event,
            )
        if K == 1 and (not is_pure_greedy) and (temperature > 1e-7) and (top_k > 0):
            return self.generate_b1_speculative_k1_fused_stochastic(
                prompt,
                max_new_tokens=max_new_tokens,
                ignore_eos=ignore_eos,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=presence_penalty,
                seed=seed,
                stop=stop,
                on_token=on_token,
                cancel_event=cancel_event,
            )
        Kt = K + 1
        use_gpu_topk = (not is_pure_greedy) and (top_k > 0) and (temperature > 1e-7)
        pids = tb.tok.encode(prompt, add_special_tokens=False).ids
        Tp = len(pids)
        max_seq = Tp + max_new_tokens + 24
        # Dynamic initial KV capacity (avoids allocating 1.2 GiB of zeros on short tool-call turns!)
        kv_cap = min(max_seq, ((Tp + 1024 + 1023) // 1024) * 1024)

        full_map = {l: i for i, l in enumerate(sorted({3, 7, 11, 15, 19, 23, 27, 31}))}
        dn_map = {l: i for i, l in enumerate(l for l in range(32) if l not in full_map)}

        k_flat = [mx.zeros((N_KV_HEADS * kv_cap, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        v_flat = [mx.zeros((N_KV_HEADS * kv_cap, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        S_states = [mx.zeros((1, DN_VAL_HEADS, DN_HD, DN_HD), dtype=mx.float32) for _ in range(len(dn_map))]
        conv_hist = [mx.zeros((1, 3, 8192), dtype=self.act_dtype) for _ in range(len(dn_map))]
        mtp_k = mx.zeros((1, N_KV_HEADS, kv_cap, ATTN_HD), dtype=self.act_dtype)
        mtp_v = mx.zeros((1, N_KV_HEADS, kv_cap, ATTN_HD), dtype=self.act_dtype)
        cos_tbl, sin_tbl = tb.get_rope_tables_mx(max_seq + 8) if hasattr(tb, "get_rope_tables_mx") else tb.build_rope_tables_mx(mx, max_seq + 8)
        mx.eval(k_flat, v_flat, S_states, conv_hist, mtp_k, mtp_v)

        rng = np.random.Generator(np.random.PCG64(seed))
        rng_mtp = np.random.Generator(np.random.PCG64(seed + 7919))
        seen_ids: set[int] = set()

        def _draft_k_from_mtp(tok_list_1d, h_in_3d, mtp_start: int):
            """Advances MTP across confirmed `tok_list_1d`, then chains K-1 extra draft tokens purely on GPU (1 eval!)."""
            lg_m, u_m = self._mtp_forward_step(tok_list_1d, h_in_3d, mtp_start, mtp_k, mtp_v, cos_tbl, sin_tbl, return_u=True)
            cur_mtp_pos = mtp_start + int(tok_list_1d.shape[0])
            if is_pure_greedy:
                dt_arrs = []
                for dk in range(K):
                    dt_mx = mx.argmax(lg_m, axis=-1).astype(mx.int32).reshape(1)
                    dt_arrs.append(dt_mx)
                    if dk < K - 1:
                        lg_m, u_m = self._mtp_forward_step(dt_mx, u_m, cur_mtp_pos, mtp_k, mtp_v, cos_tbl, sin_tbl, return_u=True)
                        cur_mtp_pos += 1
                all_dt = mx.concatenate(dt_arrs, axis=0)
                mx.eval(all_dt, mtp_k, mtp_v)
                return all_dt.tolist(), [None] * K
            draft_toks = []
            draft_probs = []
            seen_d = set(seen_ids)
            for dk in range(K):
                if use_gpu_topk:
                    pidx, pval = self._gpu_extract_topk(lg_m, top_k, presence_penalty, seen_d)
                    mx.eval(pidx, pval, u_m, mtp_k, mtp_v)
                    ids_l, p_arr, p_dict = self._sparse_topk_probs(
                        np.array(pidx, dtype=np.int32), np.array(pval, dtype=np.float32), temperature, top_p
                    )
                    dt = ids_l[int(min(len(ids_l) - 1, int(np.searchsorted(np.cumsum(p_arr), float(rng_mtp.random()), side="right"))))]
                    pm = p_dict
                else:
                    mx.eval(lg_m, u_m, mtp_k, mtp_v)
                    dt, pm = self.sample_fn(
                        np.array(lg_m, dtype=np.float32), temperature=temperature, top_p=top_p, top_k=top_k,
                        presence_penalty=presence_penalty, seen_ids=seen_d, rng=rng_mtp, return_probs=True,
                    )
                draft_toks.append(dt)
                draft_probs.append(pm)
                seen_d.add(dt)
                if dk < K - 1:
                    lg_m, u_m = self._mtp_forward_step(
                        mx.array([dt], dtype=mx.int32), u_m, cur_mtp_pos, mtp_k, mtp_v, cos_tbl, sin_tbl, return_u=True
                    )
                    cur_mtp_pos += 1
            return draft_toks, draft_probs

        t_pref0 = time.perf_counter()
        lg0, mtp_start_pos, mtp_tok_ids_tail, h_mtp_tail, pc_hit, S_states, conv_hist = self._prefill_b1_with_prefix_cache(
            pids, kv_cap, k_flat, v_flat, S_states, conv_hist, mtp_k, mtp_v,
            full_map, dn_map, cos_tbl, sin_tbl, cancel_event=cancel_event,
        )

        tok_cur, _ = self.sample_fn(
            lg0, temperature=temperature, top_p=top_p, top_k=top_k,
            presence_penalty=presence_penalty, seen_ids=seen_ids, rng=rng, return_probs=False,
        )
        if (tok_cur in STOP_IDS) and not ignore_eos:
            del k_flat, v_flat, S_states, conv_hist, mtp_k, mtp_v, h_mtp_tail
            mx.clear_cache()
            return {
                "text": "", "gen_ids": [], "total_tokens": 0, "think_tokens": 0,
                "decode_tokens": 0, "prefill_s": time.perf_counter() - t_pref0, "decode_s": 0.0,
                "decode_tok_s": 0.0, "closed_think": False, "hit_eos": True, "stop_reason": "stop",
                "cancelled": False, "draft_steps": K, "prefix_cache_hit": pc_hit,
                "mtp_accepted": 0, "mtp_drafted": 0, "mtp_accept_rate": 0.0, "avg_toks_per_step": 0.0,
            }

        gen_ids = [tok_cur]
        seen_ids.add(tok_cur)
        st_em, push_em, flush_em = self._make_stream_emitter(gen_ids, stop, on_token)
        closed_th = (tok_cur == THINK_CLOSE_ID)
        think_toks = 1 if closed_th else 0
        hit_eos = False
        cancelled = False

        # Emit first token immediately for lowest possible TTFT!
        if push_em() or max_new_tokens <= 1:
            if st_em["stopped"]:
                hit_eos = True
            flush_em()
            del k_flat, v_flat, S_states, conv_hist, mtp_k, mtp_v, h_mtp_tail
            mx.clear_cache()
            return {
                "text": st_em["acc"] if st_em["stopped"] else tb.tok.decode(gen_ids, skip_special_tokens=False),
                "gen_ids": gen_ids, "total_tokens": len(gen_ids),
                "think_tokens": think_toks if closed_th else len(gen_ids),
                "decode_tokens": 0, "prefill_s": time.perf_counter() - t_pref0, "decode_s": 0.0,
                "decode_tok_s": 0.0, "closed_think": closed_th, "hit_eos": hit_eos,
                "stop_reason": "stop" if hit_eos else "length", "cancelled": False, "draft_steps": K,
                "prefix_cache_hit": pc_hit,
                "mtp_accepted": 0, "mtp_drafted": 0, "mtp_accept_rate": 0.0, "avg_toks_per_step": 0.0,
            }

        draft_toks, draft_probs = _draft_k_from_mtp(mx.array(mtp_tok_ids_tail + [tok_cur], dtype=mx.int32), h_mtp_tail, mtp_start_pos)
        del h_mtp_tail
        gc.collect()
        mx.clear_cache()
        prefill_s = time.perf_counter() - t_pref0

        k_views = [kf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD) for kf in k_flat]
        v_views = [vf.reshape(1, N_KV_HEADS, kv_cap, ATTN_HD) for vf in v_flat]
        del k_flat, v_flat
        zero_bf16 = mx.array(0.0, dtype=self.act_dtype)
        ninf_bf16 = mx.array(self._neg_inf_val, dtype=self.act_dtype)

        t_dec0 = time.perf_counter()
        pos_cur = Tp
        mtp_accepted = 0
        mtp_drafted = 0
        verify_steps = 0
        near_close_acc = 0
        near_close_tot = 0

        while len(gen_ids) < max_new_tokens:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            # Grow KV buffers dynamically if generation approaches current kv_cap
            if pos_cur + Kt + 8 > kv_cap:
                new_cap = min(max_seq, max(pos_cur + Kt + 1024, kv_cap * 2))
                ext = new_cap - kv_cap
                if ext > 0:
                    pad_kv = mx.zeros((1, N_KV_HEADS, ext, ATTN_HD), dtype=self.act_dtype)
                    k_views = [mx.concatenate([kv, pad_kv], axis=2) for kv in k_views]
                    v_views = [mx.concatenate([vv, pad_kv], axis=2) for vv in v_views]
                    mtp_k = mx.concatenate([mtp_k, pad_kv], axis=2)
                    mtp_v = mx.concatenate([mtp_v, pad_kv], axis=2)
                    mx.eval(k_views, v_views, mtp_k, mtp_v)
                    kv_cap = new_cap
            verify_steps += 1
            in_toks = [tok_cur] + draft_toks
            tokk_mx = mx.array(in_toks, dtype=mx.int32)
            tot_kv = pos_cur + Kt
            cp = cos_tbl[pos_cur : tot_kv][None, None, :, :]
            sp = sin_tbl[pos_cur : tot_kv][None, None, :, :]
            q_pos = mx.arange(pos_cur, tot_kv, dtype=mx.int32)[:, None]
            k_pos = mx.arange(tot_kv, dtype=mx.int32)[None, :]
            mk_attn = mx.where(k_pos <= q_pos, zero_bf16, ninf_bf16)[None, None, :, :]

            h_s = tb.embed_lookup(tokk_mx)[None, :, :]  # [1, Kt, 4096]
            S_all_dn = [None] * len(dn_map)
            ch_all_dn = [None] * len(dn_map)

            for l, lp in enumerate(tb.layers):
                x, xr = tb._rms_rot64(h_s, lp["in_ln"], tb.h64_mx)
                if lp["is_full"]:
                    fi = full_map[l]
                    qkv = tb.qmm_rot_in(xr, lp["w_qkv"])
                    if Kt == 4:
                        q, k, v, gate_sig = self._fullattn_qkv_4tok_prep(qkv, lp["qn"], lp["kn"], cp, sp)
                    elif Kt == 2:
                        q, k, v, gate_sig = self._fullattn_qkv_2tok_prep(qkv, lp["qn"], lp["kn"], cp, sp)
                    else:
                        qg = qkv[..., :8192].reshape(1, Kt, N_ATTN_HEADS, 512)
                        q = mx.fast.rms_norm(qg[..., :256], lp["qn"], RMS_EPS).transpose(0, 2, 1, 3)
                        gate_sig = mx.sigmoid(qg[..., 256:].reshape(1, Kt, D_MODEL))
                        k = mx.fast.rms_norm(qkv[..., 8192:9216].reshape(1, Kt, N_KV_HEADS, ATTN_HD), lp["kn"], RMS_EPS).transpose(0, 2, 1, 3)
                        v = qkv[..., 9216:10240].reshape(1, Kt, N_KV_HEADS, ATTN_HD).transpose(0, 2, 1, 3)
                        qr, qn_p = q[..., :64], q[..., 64:]
                        kr, kn_p = k[..., :64], k[..., 64:]
                        qr = qr * cp + mx.concatenate([-qr[..., 32:], qr[..., :32]], axis=-1) * sp
                        kr = kr * cp + mx.concatenate([-kr[..., 32:], kr[..., :32]], axis=-1) * sp
                        q = mx.concatenate([qr, qn_p], axis=-1).astype(self.act_dtype)
                        k = mx.concatenate([kr, kn_p], axis=-1).astype(self.act_dtype)
                    k_views[fi][:, :, pos_cur:tot_kv, :] = k
                    v_views[fi][:, :, pos_cur:tot_kv, :] = v
                    att = mx.fast.scaled_dot_product_attention(
                        q, k_views[fi][:, :, :tot_kv, :], v_views[fi][:, :, :tot_kv, :], scale=ATTN_SCALE, mask=mk_attn
                    )
                    att = att.transpose(0, 2, 1, 3).reshape(1, Kt, D_MODEL) * gate_sig
                    y_a = tb.qmm_rot_in(tb._rot64_only(att, tb.h64_mx), lp["wo"])
                else:
                    di = dn_map[l]
                    qkvz = tb.qmm_rot_in(xr, lp["w_qkvz"])
                    ab = mx.matmul(x, lp["w_ab_T"])
                    if Kt == 4:
                        S_st_k, ch_st_k, gated = self._deltanet_verify4_fused(
                            qkvz, ab, conv_hist[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"], S_states[di], lp["la_n"]
                        )
                        S_all_dn[di], ch_all_dn[di] = S_st_k, ch_st_k
                    elif Kt == 2:
                        S1, ch1, S2, ch2, gated = self._deltanet_verify2_fused(
                            qkvz, ab, conv_hist[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"], S_states[di], lp["la_n"]
                        )
                        S_all_dn[di], ch_all_dn[di] = [S1, S2], [ch1, ch2]
                    else:
                        S_lst, ch_lst, gated = self._deltanet_verify_k(
                            qkvz, ab, conv_hist[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"], S_states[di], lp["la_n"]
                        )
                        S_all_dn[di], ch_all_dn[di] = S_lst, ch_lst
                    y_a = tb.qmm_rot_in(tb._rot64_only(gated, tb.h64_mx), lp["wout"])
                h_s = h_s + y_a
                _, xfr = tb._rms_rot64(h_s, lp["po_ln"], tb.h64_mx)
                c_act = tb._swiglu_act(tb.qmm_rot_in(xfr, lp["w_gu"]))
                h_s = h_s + self.wdown_2tok_or_any(c_act, lp["wd"])

            _, hlr = tb._rms_rot64_f32(h_s, tb.final_ln, tb.h64_f32)
            logits_k = tb.qmm_rot_in(hlr[0], tb.lm_head_q)  # [Kt, V] float32

            if is_pure_greedy:
                topk_mx = mx.argmax(logits_k, axis=-1)
                mx.eval(topk_mx, h_s, k_views, v_views, S_all_dn, ch_all_dn)
                main_top = topk_mx.tolist()
            elif use_gpu_topk:
                k_ext = top_k + (Kt if presence_penalty != 0.0 else 0)
                pidx_k, pval_k = self._gpu_extract_topk(logits_k, k_ext, presence_penalty, seen_ids)
                mx.eval(pidx_k, pval_k, h_s, k_views, v_views, S_all_dn, ch_all_dn)
                pidx_np = np.array(pidx_k, dtype=np.int32)
                pval_np = np.array(pval_k, dtype=np.float32)
                newly_seen_step: set[int] = set()
            else:
                mx.eval(logits_k, h_s, k_views, v_views, S_all_dn, ch_all_dn)
                lgk_np = np.array(logits_k, dtype=np.float32)

            # Verify draft_toks[0..K-1] sequentially!
            n_acc = 0
            new_emitted = []
            stopped = False
            for j in range(K):
                mtp_drafted += 1
                dt_j = draft_toks[j]
                if is_pure_greedy:
                    t_m = int(main_top[j])
                    ok_j = (dt_j == t_m)
                    is_cl = (dt_j == THINK_CLOSE_ID or t_m == THINK_CLOSE_ID)
                elif use_gpu_topk:
                    ij = pidx_np[j]
                    vj = pval_np[j].copy()
                    if presence_penalty != 0.0 and newly_seen_step:
                        for kk_i in range(len(ij)):
                            if int(ij[kk_i]) in newly_seen_step:
                                vj[kk_i] -= presence_penalty
                        ord_j = np.argsort(-vj)[:top_k]
                        ij = ij[ord_j]
                        vj = vj[ord_j]
                    ids_m, p_m_arr, p_m_dict = self._sparse_topk_probs(ij, vj, temperature, top_p)
                    p_q_dict = draft_probs[j]
                    u_a = float(rng.random())
                    ok_j = (u_a < min(1.0, p_m_dict.get(dt_j, 0.0) / max(p_q_dict.get(dt_j, 0.0), 1e-30)))
                    is_cl = (dt_j == THINK_CLOSE_ID or ids_m[0] == THINK_CLOSE_ID)
                else:
                    _, p_m = self.sample_fn(
                        lgk_np[j], temperature=temperature, top_p=top_p, top_k=top_k,
                        presence_penalty=presence_penalty, seen_ids=seen_ids, rng=rng, return_probs=True,
                    )
                    p_q = draft_probs[j]
                    u_a = float(rng.random())
                    ok_j = (u_a < min(1.0, float(p_m[dt_j]) / max(float(p_q[dt_j]), 1e-30)))
                    is_cl = (dt_j == THINK_CLOSE_ID or int(np.argmax(p_m)) == THINK_CLOSE_ID)
                if is_cl:
                    near_close_tot += 1
                if ok_j:
                    mtp_accepted += 1
                    n_acc += 1
                    if is_cl:
                        near_close_acc += 1
                    if (dt_j in STOP_IDS) and not ignore_eos:
                        hit_eos = True; stopped = True; break
                    if use_gpu_topk and dt_j not in seen_ids:
                        newly_seen_step.add(dt_j)
                    gen_ids.append(dt_j); seen_ids.add(dt_j); new_emitted.append(dt_j)
                    if dt_j == THINK_CLOSE_ID and not closed_th:
                        closed_th = True; think_toks = len(gen_ids)
                    if len(gen_ids) >= max_new_tokens:
                        stopped = True; break
                else:
                    # Rejected at step j -> sample corrected token and stop verifying!
                    if is_pure_greedy:
                        tok_corr = int(main_top[j])
                    elif use_gpu_topk:
                        res_w = np.array([max(0.0, p_m_dict[t] - p_q_dict.get(t, 0.0)) for t in ids_m], dtype=np.float64)
                        rs = float(res_w.sum())
                        if rs > 1e-15:
                            res_w /= rs
                            tok_corr = ids_m[int(min(len(ids_m) - 1, int(np.searchsorted(np.cumsum(res_w), float(rng.random()), side="right"))))]
                        else:
                            tok_corr = ids_m[int(min(len(ids_m) - 1, int(np.searchsorted(np.cumsum(p_m_arr), float(rng.random()), side="right"))))]
                    else:
                        res_p = np.maximum(0.0, p_m.astype(np.float64) - p_q.astype(np.float64))
                        rs = float(res_p.sum())
                        if rs > 1e-15:
                            res_p /= rs
                            tok_corr = int(min(len(res_p) - 1, int(np.searchsorted(np.cumsum(res_p), float(rng.random()), side="right"))))
                        else:
                            tok_corr = int(min(len(p_m) - 1, int(np.searchsorted(np.cumsum(p_m.astype(np.float64)), float(rng.random()), side="right"))))
                    if (tok_corr in STOP_IDS) and not ignore_eos:
                        hit_eos = True; stopped = True; break
                    gen_ids.append(tok_corr); seen_ids.add(tok_corr); new_emitted.append(tok_corr)
                    if tok_corr == THINK_CLOSE_ID and not closed_th:
                        closed_th = True; think_toks = len(gen_ids)
                    if len(gen_ids) >= max_new_tokens:
                        stopped = True; break
                    break

            if stopped:
                if push_em():
                    hit_eos = True
                break

            # If ALL K drafts were accepted, ALSO emit the free bonus token from logits_k[K]!
            if n_acc == K:
                if is_pure_greedy:
                    tok_bonus = int(main_top[K])
                elif use_gpu_topk:
                    ik = pidx_np[K]
                    vk = pval_np[K].copy()
                    if presence_penalty != 0.0 and newly_seen_step:
                        for kk_i in range(len(ik)):
                            if int(ik[kk_i]) in newly_seen_step:
                                vk[kk_i] -= presence_penalty
                        ord_k = np.argsort(-vk)[:top_k]
                        ik = ik[ord_k]
                        vk = vk[ord_k]
                    ids_b, p_b_arr, _ = self._sparse_topk_probs(ik, vk, temperature, top_p)
                    tok_bonus = ids_b[int(min(len(ids_b) - 1, int(np.searchsorted(np.cumsum(p_b_arr), float(rng.random()), side="right"))))]
                else:
                    tok_bonus, _ = self.sample_fn(
                        lgk_np[K], temperature=temperature, top_p=top_p, top_k=top_k,
                        presence_penalty=presence_penalty, seen_ids=seen_ids, rng=rng, return_probs=False,
                    )
                if (tok_bonus in STOP_IDS) and not ignore_eos:
                    hit_eos = True
                    push_em()
                    break
                gen_ids.append(tok_bonus); seen_ids.add(tok_bonus); new_emitted.append(tok_bonus)
                if tok_bonus == THINK_CLOSE_ID and not closed_th:
                    closed_th = True; think_toks = len(gen_ids)
                if len(gen_ids) >= max_new_tokens:
                    if push_em():
                        hit_eos = True
                    break

            # Stream newly verified tokens live on every verify step (~33 ms latency!)
            if push_em():
                hit_eos = True
                break
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            # Exact state commit at index `n_acc` (`0 .. K`): ALREADY materialized -> 0 extra eval!
            commit_idx = n_acc
            S_states = [S_all_dn[di][commit_idx] for di in range(len(dn_map))]
            conv_hist = [ch_all_dn[di][commit_idx] for di in range(len(dn_map))]

            # Advance MTP across all `commit_idx + 1` newly confirmed pairs & chain K drafts!
            n_adv = len(new_emitted)  # equals commit_idx + 1!
            draft_toks, draft_probs = _draft_k_from_mtp(
                mx.array(new_emitted, dtype=mx.int32), h_s[:, :n_adv, :], pos_cur
            )
            tok_cur = new_emitted[-1]
            pos_cur += n_adv

        flush_em()
        decode_s = max(1e-6, time.perf_counter() - t_dec0)
        dec_tokens = max(0, len(gen_ids) - 1) + (1 if hit_eos else 0)
        del k_views, v_views, S_states, conv_hist, mtp_k, mtp_v
        mx.clear_cache()
        txt_final = st_em["acc"] if st_em["stopped"] else tb.tok.decode(gen_ids, skip_special_tokens=False)
        return {
            "text": txt_final,
            "gen_ids": gen_ids,
            "total_tokens": len(gen_ids),
            "think_tokens": think_toks if closed_th else len(gen_ids),
            "decode_tokens": dec_tokens,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "decode_tok_s": dec_tokens / decode_s,
            "closed_think": closed_th,
            "hit_eos": hit_eos,
            "stop_reason": "stop" if (hit_eos or st_em["stopped"]) else ("cancelled" if cancelled else "length"),
            "cancelled": cancelled,
            "draft_steps": K,
            "prefix_cache_hit": pc_hit,
            "mtp_accepted": mtp_accepted,
            "mtp_drafted": mtp_drafted,
            "mtp_accept_rate": round(mtp_accepted / max(1, mtp_drafted), 4),
            "avg_toks_per_step": round(dec_tokens / max(1, verify_steps), 3),
            "mtp_near_close_acc": near_close_acc,
            "mtp_near_close_tot": near_close_tot,
        }

    def generate_b1_speculative(
        self,
        prompt: str,
        max_new_tokens: int = 8192,
        ignore_eos: bool = False,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        """
        Zero-Rollback 2-Token Self-Speculative Decoding:
          - Greedy (`T=0, pp=0`): 100% bit-identical to `Sph15MetalTurboEngine.generate_batch`!
          - Stochastic (`T>0`): Exact Leviathan-Chen rejection sampling (`p_target == p_main` identically!).
        """
        mx = self.mx
        tb = self.turbo
        pids = tb.tok.encode(prompt, add_special_tokens=False).ids
        Tp = len(pids)
        max_seq = Tp + max_new_tokens + 16
        is_pure_greedy = (temperature <= 1e-7 and presence_penalty == 0.0)

        full_map = {l: i for i, l in enumerate(sorted({3, 7, 11, 15, 19, 23, 27, 31}))}
        dn_map = {l: i for i, l in enumerate(l for l in range(32) if l not in full_map)}

        k_flat = [mx.zeros((N_KV_HEADS * max_seq, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        v_flat = [mx.zeros((N_KV_HEADS * max_seq, ATTN_HD), dtype=self.act_dtype) for _ in range(len(full_map))]
        S_states = [mx.zeros((1, DN_VAL_HEADS, DN_HD, DN_HD), dtype=mx.float32) for _ in range(len(dn_map))]
        conv_hist = [mx.zeros((1, 3, 8192), dtype=self.act_dtype) for _ in range(len(dn_map))]
        mtp_k = mx.zeros((1, N_KV_HEADS, max_seq, ATTN_HD), dtype=self.act_dtype)
        mtp_v = mx.zeros((1, N_KV_HEADS, max_seq, ATTN_HD), dtype=self.act_dtype)
        cos_tbl, sin_tbl = tb.build_rope_tables_mx(mx, max_seq + 8)
        mx.eval(k_flat, v_flat, S_states, conv_hist, mtp_k, mtp_v)

        rng = np.random.Generator(np.random.PCG64(seed))
        rng_mtp = np.random.Generator(np.random.PCG64(seed + 7919))
        seen_ids: set[int] = set()

        t_pref0 = time.perf_counter()
        lg0, h_pref = tb._prefill_one_into_slot(
            pids, 0, k_flat, v_flat, max_seq, S_states, conv_hist, full_map, dn_map, return_all_hidden=True
        )
        tok_cur, _ = self.sample_fn(
            lg0, temperature=temperature, top_p=top_p, top_k=top_k,
            presence_penalty=presence_penalty, seen_ids=seen_ids, rng=rng, return_probs=False,
        )
        if (tok_cur in STOP_IDS) and not ignore_eos:
            return {
                "text": "", "gen_ids": [], "total_tokens": 0, "think_tokens": 0,
                "decode_tokens": 0, "prefill_s": time.perf_counter() - t_pref0, "decode_s": 0.0,
                "decode_tok_s": 0.0, "closed_think": False, "hit_eos": True,
                "mtp_accepted": 0, "mtp_drafted": 0, "mtp_accept_rate": 0.0,
            }

        gen_ids = [tok_cur]
        seen_ids.add(tok_cur)
        closed_th = (tok_cur == THINK_CLOSE_ID)
        think_toks = 1 if closed_th else 0
        hit_eos = False

        if max_new_tokens <= 1:
            return {
                "text": tb.tok.decode(gen_ids, skip_special_tokens=False), "gen_ids": gen_ids,
                "total_tokens": 1, "think_tokens": think_toks if closed_th else 1,
                "decode_tokens": 0, "prefill_s": time.perf_counter() - t_pref0, "decode_s": 0.0,
                "decode_tok_s": 0.0, "closed_think": closed_th, "hit_eos": False,
                "mtp_accepted": 0, "mtp_drafted": 0, "mtp_accept_rate": 0.0,
            }

        # Prefill MTP across all Tp positions `[pids[1..Tp-1], tok_cur]` + `h_pref[:, 0..Tp-1]`!
        mtp_pref_toks = mx.array(pids[1:] + [tok_cur], dtype=mx.int32)
        lg_mtp0 = self._mtp_forward_step(mtp_pref_toks, h_pref, 0, mtp_k, mtp_v, cos_tbl, sin_tbl)
        mx.eval(lg_mtp0, mtp_k, mtp_v)
        if is_pure_greedy:
            tok_draft = int(mx.argmax(lg_mtp0).item())
            p_mtp = None
        else:
            tok_draft, p_mtp = self.sample_fn(
                np.array(lg_mtp0, dtype=np.float32), temperature=temperature, top_p=top_p, top_k=top_k,
                presence_penalty=presence_penalty, seen_ids=seen_ids, rng=rng_mtp, return_probs=True,
            )
        gc.collect()
        mx.clear_cache()
        prefill_s = time.perf_counter() - t_pref0

        k_views = [kf.reshape(1, N_KV_HEADS, max_seq, ATTN_HD) for kf in k_flat]
        v_views = [vf.reshape(1, N_KV_HEADS, max_seq, ATTN_HD) for vf in v_flat]

        t_dec0 = time.perf_counter()
        pos_cur = Tp
        mtp_accepted = 0
        mtp_drafted = 0
        near_close_acc = 0
        near_close_tot = 0

        while len(gen_ids) < max_new_tokens:
            # 2-token verification pass on `[tok_cur, tok_draft]` at `[pos_cur, pos_cur + 1]`
            tok2_mx = mx.array([tok_cur, tok_draft], dtype=mx.int32)
            cos_2 = cos_tbl[pos_cur : pos_cur + 2][None, None, :, :]
            sin_2 = sin_tbl[pos_cur : pos_cur + 2][None, None, :, :]
            tot_kv = pos_cur + 2
            m2_attn = mx.zeros((1, 1, 2, tot_kv), dtype=self.act_dtype)
            m2_attn[:, :, 0, tot_kv - 1] = mx.array(self._neg_inf_val, dtype=self.act_dtype)

            h_s = tb.embed_lookup(tok2_mx)[None, :, :]  # [1, 2, 4096]
            S1_list = [None] * len(dn_map)
            ch1_list = [None] * len(dn_map)
            S2_list = [None] * len(dn_map)
            ch2_list = [None] * len(dn_map)

            for l, lp in enumerate(tb.layers):
                x, xr = tb._rms_rot64(h_s, lp["in_ln"], tb.h64_mx)
                if lp["is_full"]:
                    fi = full_map[l]
                    qkv = tb.qmm_rot_in(xr, lp["w_qkv"])
                    q, k, v, gate_sig = self._fullattn_qkv_2tok_prep(qkv, lp["qn"], lp["kn"], cos_2, sin_2)
                    k_views[fi][:, :, pos_cur : pos_cur + 2, :] = k
                    v_views[fi][:, :, pos_cur : pos_cur + 2, :] = v
                    att = mx.fast.scaled_dot_product_attention(
                        q, k_views[fi][:, :, :tot_kv, :], v_views[fi][:, :, :tot_kv, :],
                        scale=ATTN_SCALE, mask=m2_attn,
                    )
                    att = att.transpose(0, 2, 1, 3).reshape(1, 2, D_MODEL) * gate_sig
                    y_a = tb.qmm_rot_in(tb._rot64_only(att, tb.h64_mx), lp["wo"])
                else:
                    di = dn_map[l]
                    qkvz = tb.qmm_rot_in(xr, lp["w_qkvz"])
                    ab = mx.matmul(x, lp["w_ab_T"])
                    S1, ch1, S2, ch2, gated = self._deltanet_verify2_fused(
                        qkvz, ab, conv_hist[di], lp["cw"], lp["dt_b"], lp["neg_exp_A"], S_states[di], lp["la_n"]
                    )
                    S1_list[di], ch1_list[di] = S1, ch1
                    S2_list[di], ch2_list[di] = S2, ch2
                    y_a = tb.qmm_rot_in(tb._rot64_only(gated, tb.h64_mx), lp["wout"])
                h_s = h_s + y_a
                _, xfr = tb._rms_rot64(h_s, lp["po_ln"], tb.h64_mx)
                c_act = tb._swiglu_act(tb.qmm_rot_in(xfr, lp["w_gu"]))
                h_s = h_s + self.wdown_2tok_or_any(c_act, lp["wd"])

            _, hlr = tb._rms_rot64_f32(h_s, tb.final_ln, tb.h64_f32)
            logits2 = tb.qmm_rot_in(hlr[0], tb.lm_head_q)  # [2, VOCAB_SIZE] float32

            if is_pure_greedy:
                top2_mx = mx.argmax(logits2, axis=-1)
                mx.eval(top2_mx, h_s, k_views, v_views, S1_list, S2_list, ch1_list, ch2_list)
                t0_main, t1_main = int(top2_mx[0].item()), int(top2_mx[1].item())
                accepted = (tok_draft == t0_main)
                is_close_step = (t0_main == THINK_CLOSE_ID or tok_draft == THINK_CLOSE_ID)
            else:
                mx.eval(logits2, h_s, k_views, v_views, S1_list, S2_list, ch1_list, ch2_list)
                lg2_np = np.array(logits2, dtype=np.float32)
                _, p_main_0 = self.sample_fn(
                    lg2_np[0], temperature=temperature, top_p=top_p, top_k=top_k,
                    presence_penalty=presence_penalty, seen_ids=seen_ids, rng=rng, return_probs=True,
                )
                assert p_mtp is not None and p_main_0 is not None
                pm = float(p_main_0[tok_draft])
                pq = float(p_mtp[tok_draft])
                u_acc = float(rng.random())
                accepted = (u_acc < min(1.0, pm / max(pq, 1e-30)))
                is_close_step = (tok_draft == THINK_CLOSE_ID or int(np.argmax(p_main_0)) == THINK_CLOSE_ID)

            mtp_drafted += 1
            if is_close_step:
                near_close_tot += 1

            if accepted:
                mtp_accepted += 1
                if is_close_step:
                    near_close_acc += 1
                if (tok_draft in STOP_IDS) and not ignore_eos:
                    hit_eos = True
                    break
                gen_ids.append(tok_draft)
                seen_ids.add(tok_draft)
                if tok_draft == THINK_CLOSE_ID and not closed_th:
                    closed_th = True
                    think_toks = len(gen_ids)
                if len(gen_ids) >= max_new_tokens:
                    break

                # Commit S2, ch2 and sample bonus token at pos_cur + 2 from exact logits2[1]!
                S_states = S2_list
                conv_hist = ch2_list
                if is_pure_greedy:
                    tok_bonus = t1_main
                else:
                    tok_bonus, _ = self.sample_fn(
                        lg2_np[1], temperature=temperature, top_p=top_p, top_k=top_k,
                        presence_penalty=presence_penalty, seen_ids=seen_ids, rng=rng, return_probs=False,
                    )
                if (tok_bonus in STOP_IDS) and not ignore_eos:
                    hit_eos = True
                    break
                gen_ids.append(tok_bonus)
                seen_ids.add(tok_bonus)
                if tok_bonus == THINK_CLOSE_ID and not closed_th:
                    closed_th = True
                    think_toks = len(gen_ids)
                if len(gen_ids) >= max_new_tokens:
                    break

                # Advance MTP by 2 steps `[(tok_draft, h_s[0]), (tok_bonus, h_s[1])]` at `mtp_pos = pos_cur`!
                lg_mtp_next = self._mtp_forward_step(
                    mx.array([tok_draft, tok_bonus], dtype=mx.int32),
                    h_s, pos_cur, mtp_k, mtp_v, cos_tbl, sin_tbl,
                )
                if is_pure_greedy:
                    nxt_d_mx = mx.argmax(lg_mtp_next)
                    mx.eval(nxt_d_mx, mtp_k, mtp_v)
                    tok_draft = int(nxt_d_mx.item())
                else:
                    mx.eval(lg_mtp_next, mtp_k, mtp_v)
                    tok_draft, p_mtp = self.sample_fn(
                        np.array(lg_mtp_next, dtype=np.float32), temperature=temperature, top_p=top_p, top_k=top_k,
                        presence_penalty=presence_penalty, seen_ids=seen_ids, rng=rng_mtp, return_probs=True,
                    )
                tok_cur = tok_bonus
                pos_cur += 2
            else:
                # Rejected: commit exact S1, ch1 (zero recomputation!) and sample residual token!
                S_states = S1_list
                conv_hist = ch1_list
                if is_pure_greedy:
                    tok_corr = t0_main
                else:
                    res_p = np.maximum(0.0, p_main_0.astype(np.float64) - p_mtp.astype(np.float64))
                    res_sum = float(res_p.sum())
                    if res_sum > 1e-15:
                        res_p /= res_sum
                        u_r = float(rng.random())
                        cs_r = np.cumsum(res_p)
                        tok_corr = int(min(len(res_p) - 1, int(np.searchsorted(cs_r, u_r, side="right"))))
                    else:
                        u_r = float(rng.random())
                        cs_m = np.cumsum(p_main_0.astype(np.float64))
                        tok_corr = int(min(len(p_main_0) - 1, int(np.searchsorted(cs_m, u_r, side="right"))))

                if (tok_corr in STOP_IDS) and not ignore_eos:
                    hit_eos = True
                    break
                gen_ids.append(tok_corr)
                seen_ids.add(tok_corr)
                if tok_corr == THINK_CLOSE_ID and not closed_th:
                    closed_th = True
                    think_toks = len(gen_ids)
                if len(gen_ids) >= max_new_tokens:
                    break

                # Advance MTP by 1 step `(tok_corr, h_s[:, 0:1, :])` at `mtp_pos = pos_cur`!
                lg_mtp_next = self._mtp_forward_step(
                    mx.array([tok_corr], dtype=mx.int32),
                    h_s[:, 0:1, :], pos_cur, mtp_k, mtp_v, cos_tbl, sin_tbl,
                )
                if is_pure_greedy:
                    nxt_d_mx = mx.argmax(lg_mtp_next)
                    mx.eval(nxt_d_mx, mtp_k, mtp_v)
                    tok_draft = int(nxt_d_mx.item())
                else:
                    mx.eval(lg_mtp_next, mtp_k, mtp_v)
                    tok_draft, p_mtp = self.sample_fn(
                        np.array(lg_mtp_next, dtype=np.float32), temperature=temperature, top_p=top_p, top_k=top_k,
                        presence_penalty=presence_penalty, seen_ids=seen_ids, rng=rng_mtp, return_probs=True,
                    )
                tok_cur = tok_corr
                pos_cur += 1

        decode_s = max(1e-6, time.perf_counter() - t_dec0)
        dec_tokens = max(0, len(gen_ids) - 1) + (1 if hit_eos else 0)
        return {
            "text": tb.tok.decode(gen_ids, skip_special_tokens=False),
            "gen_ids": gen_ids,
            "total_tokens": len(gen_ids),
            "think_tokens": think_toks if closed_th else len(gen_ids),
            "decode_tokens": dec_tokens,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "decode_tok_s": dec_tokens / decode_s,
            "closed_think": closed_th,
            "hit_eos": hit_eos,
            "mtp_accepted": mtp_accepted,
            "mtp_drafted": mtp_drafted,
            "mtp_accept_rate": round(mtp_accepted / max(1, mtp_drafted), 4),
            "mtp_near_close_acc": near_close_acc,
            "mtp_near_close_tot": near_close_tot,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Cuckoo v1 Zero-Rollback MTP Speculative Engine (Apple Metal)")
    ap.add_argument("--sph", "--sph-path", dest="sph_path", type=Path, required=True, help="Path to Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph")
    ap.add_argument("--mtp-sph", "--mtp-sph-path", dest="mtp_sph_path", type=Path, required=True, help="Path to Qwen35_9B_v31_MTP_S63_FP16.sph")
    ap.add_argument("--tokenizer", "--tokenizer-path", dest="tokenizer_path", type=Path, default=None, help="Path to tokenizer.json")
    ap.add_argument("--prompt", type=str, default="Compute 17 * 29 step by step and put the final integer inside \\boxed{}.", help="User prompt")
    ap.add_argument("--max-tokens", type=int, default=2048, help="Maximum new tokens")
    ap.add_argument("--temp", type=float, default=0.60, help="Sampling temperature (default: 0.60, 0.0 for greedy bit-exact verification)")
    ap.add_argument("--presence-penalty", type=float, default=0.75, help="Presence penalty (default: 0.75)")
    ap.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus threshold")
    ap.add_argument("--top-k", type=int, default=20, help="Top-k sampling cap")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--draft-steps", type=int, choices=[1, 3], default=1, help="Speculative draft horizon (1 = 2-token verify, optimal on M1 Max)")
    ap.add_argument("--engine", type=Path, default=None, help="Optional path to cuckoo_engine.py")
    ap.add_argument("--bench", action="store_true", help="Compare standard vs MTP tok/s and verify greedy bit-exactness")
    args = ap.parse_args()

    tok_path = args.tokenizer_path or (args.sph_path.resolve().parent / "tokenizer.json")
    if not tok_path.exists():
        raise FileNotFoundError(f"tokenizer.json not found at {tok_path}; pass --tokenizer /path/to/tokenizer.json")

    eng_path = args.engine or (HERE / "cuckoo_engine.py")
    eng_mod = load_mod(eng_path, "cuckoo_inf_mod")
    turbo = eng_mod.Sph15MetalTurboEngine(args.sph_path, tok_path)
    spec = MtpSph15MetalSpecEngine(turbo, args.mtp_sph_path)
    formatted = eng_mod.format_chat_prompt(args.prompt)

    if args.bench:
        r_std = turbo.generate_batch([formatted], max_new_tokens=256, temperature=0.0)[0]
        r_mtp = spec.generate_b1_speculative_k(formatted, draft_steps=args.draft_steps, max_new_tokens=256, temperature=0.0)
        report = {
            "greedy_bit_exact_match": bool(r_std["gen_ids"] == r_mtp["gen_ids"]),
            "std_b1_decode_tok_s": round(r_std["decode_tok_s"], 2),
            "mtp_b1_decode_tok_s": round(r_mtp["decode_tok_s"], 2),
            "speedup_x": round(r_mtp["decode_tok_s"] / max(r_std["decode_tok_s"], 1e-6), 3),
            "mtp_accept_rate": r_mtp["mtp_accept_rate"],
        }
        print(json.dumps(report, indent=2))
        return

    res = spec.generate_b1_speculative_k(
        formatted,
        draft_steps=args.draft_steps,
        max_new_tokens=args.max_tokens,
        temperature=args.temp,
        top_p=args.top_p,
        top_k=args.top_k,
        presence_penalty=args.presence_penalty,
        seed=args.seed,
    )
    print(res["text"])
    print(
        f"\n[MTP STATS] tokens={res['total_tokens']} | decode={res['decode_tok_s']:.2f} tok/s | "
        f"accept_rate={100.0 * res['mtp_accept_rate']:.1f}%"
    )


if __name__ == "__main__":
    main()
