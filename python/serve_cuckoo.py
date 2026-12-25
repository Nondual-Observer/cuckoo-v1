#!/usr/bin/env python3
"""
python/serve_cuckoo.py — Zero-Framework OpenAI-Compatible HTTP Server for Cuckoo Runtime
========================================================================================
Cuckoo Non-Commercial Research License v1.0 (see LICENSE in repository root).
No patent license is granted for commercial use.
Pending RU Patent Applications (FIPS): 2026137954, 2026137952, 2026138012,
2026138010, 2026138007, 2026138397.

Lightweight OpenAI-compatible HTTP server built directly on top of the frozen C11 ABI
(`libsph_shared.{dylib,so,dll}` via `cuckoo_engine.py`) with zero PyTorch/cuDNN/FastAPI
dependencies. Designed for local serving, agent harnesses (`Pi 1.10.0`, `terminus-2`),
and `OpenEvals/local-llm-leaderboard` (`NielsRogge/harbor-hf-jobs`).

Endpoints:
  GET  /health               Health & readiness probe
  GET  /v1/models            OpenAI model listing
  GET  /v1/memory            Exact live memory passport (weights + 4-bit spherical KV + state)
  GET  /metrics              Prometheus text telemetry (tokens/s, in-flight, prefix cache, spec)
  POST /apply-template       Render chat template prompt (compatible with harbor probe_chat.py)
  POST /v1/chat/completions  OpenAI Chat Completions (JSON & SSE stream, tools, tool_calls, thinking)
  POST /v1/completions       OpenAI Legacy Completions (JSON & SSE stream, compatible with bench_openai.py)

Usage:
  python3 python/serve_cuckoo.py \\
      --model /path/to/qwen35-9b-cuckoo-v2_1-sgne-s4.sph \\
      --tokenizer /path/to/tokenizer.json \\
      --kv-codec turbo --max-seq 262144 --port 8080
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import re
import select
import signal
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union
import uuid

# Ensure sibling `cuckoo_engine.py` is importable regardless of working directory.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import cuckoo_engine as ce  # noqa: E402

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None

try:
    from tokenizers import Tokenizer as _HfTokenizer  # type: ignore
except ImportError:
    _HfTokenizer = None

try:
    import jinja2 as _jinja2  # type: ignore
except ImportError:
    _jinja2 = None


SERVER_VERSION = "0.2.0"
DEFAULT_MAX_SEQ = 262144
DEFAULT_PREFILL_CHUNK = 2048


# =========================================================================== #
# Tokenizer (Fast Rust `tokenizers` Path + Pure-Python Stdlib BPE Fallback)
# =========================================================================== #


def _gpt2_bytes_to_unicode() -> Tuple[Dict[int, str], Dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


class _StdlibBpeTokenizer:
    """Zero-dependency pure-Python HuggingFace `tokenizer.json` ByteLevel BPE fallback."""

    _PRETOK_RE = re.compile(
        r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )

    def __init__(self, raw_json: bytes):
        obj = json.loads(raw_json.decode("utf-8"))
        model = obj.get("model") or {}
        if model.get("type") not in (None, "BPE"):
            raise ValueError(f"Stdlib tokenizer fallback supports BPE only, got {model.get('type')!r}")
        self._vocab: Dict[str, int] = {str(k): int(v) for k, v in (model.get("vocab") or {}).items()}
        self._id_to_tok: Dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._added: Dict[str, int] = {}
        self._added_ids: Dict[int, str] = {}
        for item in obj.get("added_tokens") or []:
            if isinstance(item, dict) and isinstance(item.get("content"), str) and isinstance(item.get("id"), int):
                c = item["content"]
                tid = int(item["id"])
                self._added[c] = tid
                self._added_ids[tid] = c
                self._id_to_tok[tid] = c
        self._bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, pair in enumerate(model.get("merges") or []):
            if isinstance(pair, str):
                parts = pair.split(" ", 1)
                if len(parts) == 2:
                    self._bpe_ranks[(parts[0], parts[1])] = rank
            elif isinstance(pair, (list, tuple)) and len(pair) == 2:
                self._bpe_ranks[(str(pair[0]), str(pair[1]))] = rank
        self._b2u, self._u2b = _gpt2_bytes_to_unicode()
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}
        if self._added:
            escaped = sorted((re.escape(k) for k in self._added), key=len, reverse=True)
            self._added_re: Optional[re.Pattern[str]] = re.compile("(" + "|".join(escaped) + ")")
        else:
            self._added_re = None

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            res = tuple(word)
            self._bpe_cache[token] = res
            return res
        while True:
            best_rank = None
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self._bpe_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break
        res = tuple(word)
        if len(self._bpe_cache) < 200000:
            self._bpe_cache[token] = res
        return res

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        segments = self._added_re.split(text) if self._added_re is not None else [text]
        ids: List[int] = []
        b2u = self._b2u
        vocab = self._vocab
        added = self._added
        for seg in segments:
            if not seg:
                continue
            atid = added.get(seg)
            if atid is not None:
                ids.append(atid)
                continue
            for m in self._PRETOK_RE.finditer(seg):
                chunk = m.group(0)
                byte_str = "".join(b2u[b] for b in chunk.encode("utf-8"))
                for piece in self._bpe(byte_str):
                    tid = vocab.get(piece)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        for ch in piece:
                            ctid = vocab.get(ch)
                            if ctid is not None:
                                ids.append(ctid)
        return ids

    def decode(self, token_ids: Sequence[int]) -> str:
        out_chunks: List[str] = []
        byte_buf = bytearray()
        u2b = self._u2b
        added_ids = self._added_ids
        id_to_tok = self._id_to_tok
        for tid in token_ids:
            itid = int(tid)
            if itid in added_ids:
                if byte_buf:
                    out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                out_chunks.append(added_ids[itid])
                continue
            piece = id_to_tok.get(itid)
            if piece is None:
                continue
            for ch in piece:
                b = u2b.get(ch)
                if b is not None:
                    byte_buf.append(b)
                else:
                    if byte_buf:
                        out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
                        byte_buf.clear()
                    out_chunks.append(ch)
        if byte_buf:
            out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out_chunks)

    def token_to_id(self, token: str) -> Optional[int]:
        if token in self._added:
            return self._added[token]
        return self._vocab.get(token)


class CuckooTokenizer:
    """Unified HuggingFace `tokenizer.json` wrapper (Rust fast path + stdlib BPE fallback)."""

    def __init__(self, raw_json: bytes, source_desc: str = "tokenizer.json"):
        self.source = source_desc
        self._lock = threading.Lock()
        if _HfTokenizer is not None:
            self._backend = "tokenizers"
            self._hf = _HfTokenizer.from_str(raw_json.decode("utf-8"))
            self._py = None
        else:
            self._backend = "stdlib_bpe"
            self._hf = None
            self._py = _StdlibBpeTokenizer(raw_json)

    @classmethod
    def load(
        cls,
        *,
        tokenizer_path: Optional[Union[str, Path]] = None,
        model: Optional[ce.CuckooModel] = None,
        model_path: Optional[Union[str, Path]] = None,
    ) -> "CuckooTokenizer":
        if tokenizer_path:
            p = Path(tokenizer_path)
            if not p.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {p}")
            return cls(p.read_bytes(), str(p))
        if model is not None:
            for key in ("tokenizer_json", "tokenizer.json", "qwen_tokenizer_json"):
                raw = model.get_asset_bytes(key)
                if raw:
                    return cls(raw, f"embedded:{key}")
        if model_path is not None:
            sib = Path(model_path).resolve().parent / "tokenizer.json"
            if sib.is_file():
                return cls(sib.read_bytes(), str(sib))
        raise FileNotFoundError(
            "Could not locate tokenizer.json (pass --tokenizer, embed in .sph, or place next to .sph)"
        )

    @property
    def backend_name(self) -> str:
        return self._backend

    def encode(self, text: str) -> List[int]:
        if self._hf is not None:
            with self._lock:
                return list(self._hf.encode(text, add_special_tokens=False).ids)
        if self._py is None:
            raise RuntimeError("Tokenizer backend is not initialized")
        return self._py.encode(text)

    def decode(self, token_ids: Sequence[int]) -> str:
        if not token_ids:
            return ""
        if self._hf is not None:
            with self._lock:
                return str(self._hf.decode([int(x) for x in token_ids], skip_special_tokens=False))
        if self._py is None:
            raise RuntimeError("Tokenizer backend is not initialized")
        return self._py.decode(token_ids)

    def token_to_id(self, token: str) -> Optional[int]:
        if self._hf is not None:
            with self._lock:
                tid = self._hf.token_to_id(token)
                return int(tid) if tid is not None else None
        if self._py is None:
            raise RuntimeError("Tokenizer backend is not initialized")
        return self._py.token_to_id(token)


class IncrementalUtf8Decoder:
    """Buffers split multi-byte UTF-8 byte-level BPE tokens so streaming never emits U+FFFD."""

    def __init__(self, tokenizer: CuckooTokenizer, max_buffer_tokens: int = 8):
        self._tok = tokenizer
        self._buf: List[int] = []
        self._max_buf = max_buffer_tokens

    def push(self, token_id: int) -> str:
        self._buf.append(int(token_id))
        text = self._tok.decode(self._buf)
        if "\ufffd" in text and len(self._buf) < self._max_buf:
            return ""
        self._buf.clear()
        return text

    def flush(self) -> str:
        if not self._buf:
            return ""
        text = self._tok.decode(self._buf)
        self._buf.clear()
        return text


# =========================================================================== #
# Official Qwen3.5 / Qwen3.8 Chat Template Renderer & Tool Call Protocol
# =========================================================================== #

_QWEN_TOOLS_REMINDER = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)

_QWEN38_EFFORT_INSTRUCTIONS: Dict[str, str] = {
    "xhigh": (
        "Reasoning effort is set to xhigh. Please think carefully through the task, "
        "validate key assumptions, consider plausible alternatives, and prioritize "
        "correctness, consistency, and clarity in the final answer."
    ),
    "high": (
        "Reasoning effort is set to xhigh. Please think carefully through the task, "
        "validate key assumptions, consider plausible alternatives, and prioritize "
        "correctness, consistency, and clarity in the final answer."
    ),
    "medium": "",
    "low": (
        "Reasoning effort is set to low. Keep your thinking brief and focused, "
        "moving directly to the conclusion without unnecessary elaboration."
    ),
    "minimal": (
        "Reasoning effort is set to low. Keep your thinking brief and focused, "
        "moving directly to the conclusion without unnecessary elaboration."
    ),
}


def extract_text_content(content: Any) -> str:
    """Normalize OpenAI string / None / list-of-content-parts into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                elif item.get("type") == "input_text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif "image" in item or "image_url" in item or item.get("type") == "image":
                    parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                elif "video" in item or item.get("type") == "video":
                    parts.append("<|vision_start|><|video_pad|><|vision_end|>")
        return "".join(parts)
    return str(content)


def _parse_tool_arguments_obj(raw_args: Any) -> Dict[str, Any]:
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw": raw_args}
    return {"value": raw_args}


def _normalize_tools_for_choice(
    tools: Optional[Sequence[Dict[str, Any]]],
    tool_choice: Any,
) -> Tuple[List[Dict[str, Any]], str, Optional[str], bool]:
    """
    Resolve OpenAI `tools` + `tool_choice` into:
      (active_tools, extra_system_directive, forced_function_name, allow_tools)
    """
    tool_list = [t for t in (tools or []) if isinstance(t, dict)]
    if not tool_list:
        return [], "", None, False

    if tool_choice is None or tool_choice == "auto":
        return tool_list, "", None, True

    if tool_choice == "none":
        return [], "", None, False

    if tool_choice == "required":
        directive = (
            "Tool policy: You MUST call at least one function from <tools> using "
            "the <tool_call><function=...></function></tool_call> format. Do not answer without calling a tool."
        )
        return tool_list, directive, None, True

    if isinstance(tool_choice, dict):
        fn_obj = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else tool_choice
        forced_name = fn_obj.get("name") if isinstance(fn_obj, dict) else None
        if isinstance(forced_name, str) and forced_name.strip():
            fname = forced_name.strip()
            matched = [
                t
                for t in tool_list
                if (
                    (isinstance(t.get("function"), dict) and t["function"].get("name") == fname)
                    or t.get("name") == fname
                )
            ]
            active = matched if matched else tool_list
            directive = (
                f"Tool policy: You MUST call ONLY the function `{fname}` using "
                f"<tool_call>\n<function={fname}>\n...\n</function>\n</tool_call>."
            )
            return active, directive, fname, True

    return tool_list, "", None, True


def _format_assistant_tool_calls_xml(tool_calls: Sequence[Dict[str, Any]], has_text: bool) -> str:
    chunks: List[str] = []
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        args = _parse_tool_arguments_obj(fn.get("arguments"))
        prefix = ("\n\n" if has_text else "") if idx == 0 else "\n"
        parts = [f"{prefix}<tool_call>\n<function={name}>\n"]
        for k, v in args.items():
            parts.append(f"<parameter={k}>\n")
            if isinstance(v, (dict, list)):
                parts.append(json.dumps(v, ensure_ascii=False))
            elif isinstance(v, bool):
                parts.append("true" if v else "false")
            elif v is None:
                parts.append("null")
            else:
                parts.append(str(v))
            parts.append("\n</parameter>\n")
        parts.append("</function>\n</tool_call>")
        chunks.append("".join(parts))
    return "".join(chunks)


def resolve_thinking_config(
    req: Dict[str, Any],
    *,
    default_enable_thinking: bool = True,
    template_family: str = "qwen35",
) -> Tuple[bool, Optional[str], bool]:
    """
    Determine `(enable_thinking, reasoning_effort, preserve_thinking)` from an OpenAI request.
    """
    ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
    enable_thinking = default_enable_thinking

    if "enable_thinking" in req and isinstance(req["enable_thinking"], bool):
        enable_thinking = req["enable_thinking"]
    if "enable_thinking" in ctk and isinstance(ctk["enable_thinking"], bool):
        enable_thinking = ctk["enable_thinking"]

    raw_effort = req.get("reasoning_effort") or ctk.get("reasoning_effort")
    effort: Optional[str] = None
    if isinstance(raw_effort, str) and raw_effort.strip():
        eff = raw_effort.strip().lower()
        if eff in ("off", "none", "disabled"):
            enable_thinking = False
            effort = None
        else:
            effort = eff

    preserve_thinking = template_family == "qwen38"
    if "preserve_thinking" in ctk and isinstance(ctk["preserve_thinking"], bool):
        preserve_thinking = ctk["preserve_thinking"]
    elif "preserve_thinking" in req and isinstance(req["preserve_thinking"], bool):
        preserve_thinking = req["preserve_thinking"]

    return enable_thinking, effort, preserve_thinking


def render_chat_template(
    messages: Sequence[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    tool_choice: Any = "auto",
    add_generation_prompt: bool = True,
    enable_thinking: bool = True,
    reasoning_effort: Optional[str] = None,
    preserve_thinking: Optional[bool] = None,
    template_family: str = "qwen35",
    custom_jinja_template: Optional[Any] = None,
) -> Tuple[str, bool, Optional[str], bool]:
    """
    Render messages + tools to exact Qwen3.5 / Qwen3.8 ChatML prompt string.

    Returns:
      (prompt_text, starts_in_think, forced_tool_name, allow_tools)
    """
    if not messages:
        raise ValueError("messages must be a non-empty list")

    active_tools, tool_directive, forced_name, allow_tools = _normalize_tools_for_choice(
        tools, tool_choice
    )
    eff_preserve = (template_family == "qwen38") if preserve_thinking is None else bool(preserve_thinking)

    # Optional user-supplied Jinja2 template override (--chat-template-file)
    if custom_jinja_template is not None:
        norm_msgs: List[Dict[str, Any]] = []
        for m in messages:
            mc = dict(m)
            if mc.get("role") == "developer":
                mc["role"] = "system"
            if mc.get("role") == "assistant" and isinstance(mc.get("tool_calls"), list):
                tcs = []
                for tc in mc["tool_calls"]:
                    tcc = dict(tc)
                    if isinstance(tcc.get("function"), dict):
                        fn = dict(tcc["function"])
                        fn["arguments"] = _parse_tool_arguments_obj(fn.get("arguments"))
                        tcc["function"] = fn
                    tcs.append(tcc)
                mc["tool_calls"] = tcs
            norm_msgs.append(mc)
        prompt = str(
            custom_jinja_template.render(
                messages=norm_msgs,
                tools=active_tools if active_tools else None,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort or "xhigh",
                preserve_thinking=eff_preserve,
            )
        )
        starts_in_think = bool(add_generation_prompt and prompt.endswith("<think>\n"))
        return prompt, starts_in_think, forced_name, allow_tools

    # Normalize messages: fold leading/multiple system/developer messages cleanly
    system_parts: List[str] = []
    conv_msgs: List[Dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").strip().lower()
        if role in ("system", "developer"):
            txt = extract_text_content(m.get("content")).strip()
            if txt:
                system_parts.append(txt)
        else:
            conv_msgs.append(m)

    if tool_directive:
        system_parts.append(tool_directive)
    system_text = "\n\n".join(system_parts).strip()

    reasoning_instructions = ""
    if template_family == "qwen38" and enable_thinking:
        eff_key = reasoning_effort or "xhigh"
        reasoning_instructions = _QWEN38_EFFORT_INSTRUCTIONS.get(eff_key, "")

    out: List[str] = []

    # 1. System + Tools header (exact match to Qwen3.5 / Qwen3.8 chat_template.jinja)
    if active_tools:
        out.append("<|im_start|>system\n")
        if reasoning_instructions:
            out.append(reasoning_instructions + "\n\n")
        out.append("# Tools\n\nYou have access to the following functions:\n\n<tools>")
        for tool in active_tools:
            out.append("\n" + json.dumps(tool, ensure_ascii=False))
        out.append("\n</tools>")
        out.append(_QWEN_TOOLS_REMINDER)
        if system_text:
            out.append("\n\n" + system_text)
        out.append("<|im_end|>\n")
    else:
        if system_text or reasoning_instructions:
            out.append("<|im_start|>system\n")
            if reasoning_instructions and system_text:
                out.append(reasoning_instructions + "\n\n" + system_text)
            elif system_text:
                out.append(system_text)
            else:
                out.append(reasoning_instructions)
            out.append("<|im_end|>\n")

    # 2. Find last_query_index (last user message that is not a raw <tool_response>)
    last_query_index = -1
    for idx in range(len(conv_msgs) - 1, -1, -1):
        m = conv_msgs[idx]
        if str(m.get("role") or "").strip().lower() == "user":
            c = extract_text_content(m.get("content")).strip()
            if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                last_query_index = idx
                break

    # 3. Render conversation turns
    n_conv = len(conv_msgs)
    for idx, m in enumerate(conv_msgs):
        role = str(m.get("role") or "").strip().lower()
        content = extract_text_content(m.get("content")).strip()

        if role == "user":
            out.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            reasoning = ""
            raw_rc = m.get("reasoning_content")
            if isinstance(raw_rc, str):
                reasoning = raw_rc.strip()
            elif "</think>" in content:
                head, tail = content.split("</think>", 1)
                reasoning = head.split("<think>")[-1].strip()
                content = tail.lstrip("\n").strip()

            keep_think = eff_preserve or (idx > last_query_index)
            if template_family == "chatml":
                out.append(f"<|im_start|>assistant\n{content}")
            elif keep_think and (reasoning or template_family in ("qwen35", "qwen38")):
                out.append(f"<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}")
            else:
                out.append(f"<|im_start|>assistant\n{content}")

            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                out.append(_format_assistant_tool_calls_xml(tcs, bool(content)))
            out.append("<|im_end|>\n")
        elif role == "tool":
            prev_role = str(conv_msgs[idx - 1].get("role") or "").strip().lower() if idx > 0 else ""
            next_role = str(conv_msgs[idx + 1].get("role") or "").strip().lower() if idx + 1 < n_conv else ""
            if idx == 0 or prev_role != "tool":
                out.append("<|im_start|>user")
            out.append(f"\n<tool_response>\n{content}\n</tool_response>")
            if idx + 1 == n_conv or next_role != "tool":
                out.append("<|im_end|>\n")
        else:
            # Unknown role fallback -> treat as user
            out.append(f"<|im_start|>{role or 'user'}\n{content}<|im_end|>\n")

    # 4. Generation prompt
    starts_in_think = False
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
        if template_family != "chatml":
            if enable_thinking:
                out.append("<think>\n")
                starts_in_think = True
            else:
                out.append("<think>\n\n</think>\n\n")
                starts_in_think = False

    return "".join(out), starts_in_think, forced_name, allow_tools


# =========================================================================== #
# Tool Schema Type Coercion + XML / JSON Tool Call Parser + Streaming FSM
# =========================================================================== #

_XML_FUNC_RE = re.compile(r"<function=([^>\r\n]+)>")
_XML_PARAM_RE = re.compile(
    r"<parameter=([^>\r\n]+)>\r?\n?(.*?)\r?\n?(?:</parameter>|(?=<parameter=)|(?=</function>)|$)",
    re.S,
)


def build_tool_schema_index(tools: Optional[Sequence[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Map function name -> JSON Schema `properties` dict for typed parameter coercion."""
    idx: Dict[str, Dict[str, Any]] = {}
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        params = fn.get("parameters")
        props = params.get("properties") if isinstance(params, dict) and isinstance(params.get("properties"), dict) else {}
        idx[name] = props
    return idx


def _coerce_param_value(raw_val: str, prop_schema: Optional[Dict[str, Any]]) -> Any:
    """Coerce an XML `<parameter=k>raw_val</parameter>` string using its JSON schema type."""
    declared_type = None
    if isinstance(prop_schema, dict):
        t = prop_schema.get("type")
        if isinstance(t, str):
            declared_type = t.lower()
        elif isinstance(t, list):
            non_null = [str(x).lower() for x in t if str(x).lower() != "null"]
            declared_type = non_null[0] if len(non_null) == 1 else None

    if declared_type == "string":
        return raw_val

    stripped = raw_val.strip()
    if declared_type == "integer":
        try:
            return int(stripped)
        except ValueError:
            try:
                f = float(stripped)
                if f.is_integer():
                    return int(f)
            except ValueError:
                pass
        return raw_val

    if declared_type == "number":
        try:
            return int(stripped) if re.fullmatch(r"-?\d+", stripped) else float(stripped)
        except ValueError:
            return raw_val

    if declared_type == "boolean":
        low = stripped.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return raw_val

    if declared_type in ("array", "object"):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return raw_val

    if declared_type == "null":
        return None if stripped.lower() in ("null", "none", "") else raw_val

    # Untyped / union schema fallback: parse obvious JSON literals safely
    if stripped in ("true", "false", "null"):
        return json.loads(stripped)
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return raw_val
    if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?", stripped):
        try:
            return int(stripped) if "." not in stripped else float(stripped)
        except ValueError:
            return raw_val
    return raw_val


def parse_tool_call_block(
    block_text: str,
    schema_index: Dict[str, Dict[str, Any]],
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Parse the inside of one `<tool_call>...</tool_call>` block.
    Supports:
      1. Official Qwen3.5 / Qwen3.8 XML format: `<function=name><parameter=k>v</parameter></function>`
      2. JSON fallback: `{"name": "...", "arguments": {...}}`
    """
    body = block_text.strip()
    if not body:
        return None

    # 1. Qwen3.5 / Qwen3.8 XML format
    fm = _XML_FUNC_RE.search(body)
    if fm:
        fn_name = fm.group(1).strip()
        inner = body[fm.end() :]
        end_idx = inner.rfind("</function>")
        if end_idx >= 0:
            inner = inner[:end_idx]
        props = schema_index.get(fn_name) or {}
        args: Dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(inner):
            key = pm.group(1).strip()
            val = pm.group(2)
            args[key] = _coerce_param_value(val, props.get(key))
        return fn_name, args

    # 2. JSON fallback (Qwen3 / generic OpenAI JSON tool calls)
    j_start = body.find("{")
    j_end = body.rfind("}")
    if j_start >= 0 and j_end > j_start:
        try:
            obj = json.loads(body[j_start : j_end + 1])
            if isinstance(obj, dict):
                fn_name = obj.get("name")
                if not fn_name and isinstance(obj.get("function"), dict):
                    fn_name = obj["function"].get("name")
                    raw_args = obj["function"].get("arguments")
                else:
                    raw_args = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(fn_name, str) and fn_name.strip():
                    return fn_name.strip(), _parse_tool_arguments_obj(raw_args)
        except json.JSONDecodeError:
            pass

    return None


def _partial_tag_holdback(text: str, tags: Sequence[str]) -> int:
    """Return length of longest suffix of `text` that is a strict prefix of any tag in `tags`."""
    best = 0
    for tag in tags:
        max_k = min(len(text), len(tag) - 1)
        for k in range(max_k, best, -1):
            if text.endswith(tag[:k]):
                best = k
                break
    return best


@dataclass
class ParsedDelta:
    reasoning: str = ""
    content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)


class AssistantOutputParser:
    """
    Incremental state machine separating:
      - `<think>...</think>` -> `reasoning_content`
      - `<tool_call>...</tool_call>` -> OpenAI `tool_calls` (XML & JSON)
      - normal assistant text -> `content`

    Guarantees that control tags (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`)
    never leak into streamed `content` or `reasoning_content`.
    """

    _ST_THINK = 0
    _ST_CONTENT = 1
    _ST_TOOL = 2

    def __init__(
        self,
        *,
        starts_in_think: bool,
        allow_tools: bool,
        schema_index: Dict[str, Dict[str, Any]],
    ):
        self._state = self._ST_THINK if starts_in_think else self._ST_CONTENT
        self._allow_tools = allow_tools
        self._schema_index = schema_index
        self._buf = ""
        self._strip_leading_nl = False
        self._seen_any_tool = False
        self.reasoning_parts: List[str] = []
        self.content_parts: List[str] = []
        self.tool_calls: List[Dict[str, Any]] = []

    def _emit_tool_block(self, raw_block: str, delta: ParsedDelta) -> None:
        parsed = parse_tool_call_block(raw_block, self._schema_index)
        if parsed is None:
            # Malformed block fallback: preserve visibly instead of silently losing output
            fallback = raw_block.strip()
            if fallback:
                delta.content += fallback
                self.content_parts.append(fallback)
            return
        fn_name, args_dict = parsed
        tc_idx = len(self.tool_calls)
        tc_id = f"call_{uuid.uuid4().hex[:16]}"
        args_json = json.dumps(args_dict, ensure_ascii=False)
        tc_obj = {
            "id": tc_id,
            "type": "function",
            "function": {"name": fn_name, "arguments": args_json},
        }
        self.tool_calls.append(tc_obj)
        self._seen_any_tool = True
        delta.tool_calls.append(
            {
                "index": tc_idx,
                "id": tc_id,
                "type": "function",
                "function": {"name": fn_name, "arguments": args_json},
            }
        )

    def feed(self, chunk: str) -> ParsedDelta:
        delta = ParsedDelta()
        if not chunk:
            return delta
        self._buf += chunk

        while self._buf:
            if self._state == self._ST_THINK:
                end_think = self._buf.find("</think>")
                start_tc = self._buf.find("<tool_call>") if self._allow_tools else -1

                # Pick earliest closing event
                if end_think >= 0 and (start_tc < 0 or end_think < start_tc):
                    piece = self._buf[:end_think]
                    if piece:
                        delta.reasoning += piece
                        self.reasoning_parts.append(piece)
                    self._buf = self._buf[end_think + len("</think>") :]
                    self._state = self._ST_CONTENT
                    self._strip_leading_nl = True
                    continue

                if start_tc >= 0:
                    piece = self._buf[:start_tc]
                    if piece:
                        delta.reasoning += piece
                        self.reasoning_parts.append(piece)
                    self._buf = self._buf[start_tc + len("<tool_call>") :]
                    self._state = self._ST_TOOL
                    continue

                tags = ("</think>", "<tool_call>") if self._allow_tools else ("</think>",)
                hold = _partial_tag_holdback(self._buf, tags)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    piece = self._buf[:emit_len]
                    delta.reasoning += piece
                    self.reasoning_parts.append(piece)
                    self._buf = self._buf[emit_len:]
                break

            elif self._state == self._ST_CONTENT:
                if self._strip_leading_nl:
                    stripped = self._buf.lstrip("\r\n")
                    if not stripped:
                        self._buf = ""
                        break
                    self._buf = stripped
                    self._strip_leading_nl = False

                start_tc = self._buf.find("<tool_call>") if self._allow_tools else -1
                start_think = self._buf.find("<think>")

                if start_tc >= 0 and (start_think < 0 or start_tc < start_think):
                    piece = self._buf[:start_tc]
                    # Suppress whitespace-only gaps between parallel <tool_call> blocks
                    if piece and not (self._seen_any_tool and not piece.strip()):
                        if not self.content_parts and not piece.strip():
                            pass
                        else:
                            delta.content += piece
                            self.content_parts.append(piece)
                    self._buf = self._buf[start_tc + len("<tool_call>") :]
                    self._state = self._ST_TOOL
                    continue

                if start_think >= 0 and not self.content_parts and not self._buf[:start_think].strip():
                    # Model emitted an explicit <think> right at start of content
                    self._buf = self._buf[start_think + len("<think>") :]
                    self._state = self._ST_THINK
                    continue

                tags = ("<tool_call>", "<think>") if self._allow_tools else ("<think>",)
                hold = _partial_tag_holdback(self._buf, tags)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    piece = self._buf[:emit_len]
                    if self._seen_any_tool and not piece.strip():
                        # Wait in case another <tool_call> follows whitespace
                        if len(self._buf) < 16:
                            break
                    if not self.content_parts and not self._seen_any_tool and not piece.strip():
                        # Hold short leading whitespace in case <tool_call> immediately follows
                        if len(self._buf) < 16:
                            break
                    delta.content += piece
                    self.content_parts.append(piece)
                    self._buf = self._buf[emit_len:]
                break

            elif self._state == self._ST_TOOL:
                end_tc = self._buf.find("</tool_call>")
                next_tc = self._buf.find("<tool_call>")
                if end_tc >= 0 and (next_tc < 0 or end_tc < next_tc):
                    raw_block = self._buf[:end_tc]
                    self._buf = self._buf[end_tc + len("</tool_call>") :]
                    self._emit_tool_block(raw_block, delta)
                    self._state = self._ST_CONTENT
                    self._strip_leading_nl = True
                    continue
                if next_tc >= 0:
                    raw_block = self._buf[:next_tc]
                    self._buf = self._buf[next_tc + len("<tool_call>") :]
                    self._emit_tool_block(raw_block, delta)
                    continue
                # Still accumulating inside <tool_call>
                break

        return delta

    def finish(self) -> ParsedDelta:
        delta = ParsedDelta()
        if not self._buf:
            return delta
        rem = self._buf
        self._buf = ""
        if self._state == self._ST_THINK:
            if rem:
                delta.reasoning += rem
                self.reasoning_parts.append(rem)
        elif self._state == self._ST_TOOL:
            if rem.strip():
                self._emit_tool_block(rem, delta)
        else:
            if self._strip_leading_nl:
                rem = rem.lstrip("\r\n")
            if rem and not (self._seen_any_tool and not rem.strip()):
                delta.content += rem
                self.content_parts.append(rem)
        return delta

    @property
    def full_reasoning(self) -> str:
        return "".join(self.reasoning_parts).strip()

    @property
    def full_content(self) -> str:
        return "".join(self.content_parts).strip() if self.tool_calls else "".join(self.content_parts)


class StopSequenceFilter:
    """Streaming stop-sequence detector that holds back the minimum tail and strips matches."""

    def __init__(self, stop_sequences: Optional[Sequence[str]]):
        self._stops = [s for s in (stop_sequences or []) if isinstance(s, str) and len(s) > 0]
        self._max_len = max((len(s) for s in self._stops), default=0)
        self._buf = ""
        self.matched_stop: Optional[str] = None

    def push(self, chunk: str) -> Tuple[str, bool]:
        if not self._stops:
            return chunk, False
        self._buf += chunk
        earliest_idx = -1
        earliest_stop = None
        for s in self._stops:
            idx = self._buf.find(s)
            if idx >= 0 and (earliest_idx < 0 or idx < earliest_idx):
                earliest_idx = idx
                earliest_stop = s
        if earliest_idx >= 0:
            emit = self._buf[:earliest_idx]
            self._buf = ""
            self.matched_stop = earliest_stop
            return emit, True
        keep = self._max_len - 1
        if len(self._buf) > keep:
            emit = self._buf[: len(self._buf) - keep]
            self._buf = self._buf[len(self._buf) - keep :]
            return emit, False
        return "", False

    def flush(self) -> str:
        out = self._buf
        self._buf = ""
        return out


# =========================================================================== #
# Per-Request Logit Sampler (Used Only When Request Overrides Session Passport)
# =========================================================================== #


@dataclass
class SamplingParams:
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: float = 0.0
    presence_penalty: Optional[float] = None
    frequency_penalty: float = 0.0
    repeat_penalty: Optional[float] = None
    seed: Optional[int] = None
    ignore_eos: bool = False


def sample_token_from_logits(
    logits_buf: ctypes.Array,
    vocab_size: int,
    params: SamplingParams,
    seen_counts: Dict[int, int],
    rng: random.Random,
    ban_ids: Optional[Set[int]] = None,
) -> int:
    """
    Exact OpenAI-compatible sampler over `float[vocab_size]` logits.
    Uses vectorized NumPy when available, with a pure-Python fallback.
    """
    temp = 1.0 if params.temperature is None else float(params.temperature)
    top_p = 1.0 if params.top_p is None else float(params.top_p)
    top_k = 0 if params.top_k is None else int(params.top_k)
    min_p = float(params.min_p or 0.0)
    pp = 0.0 if params.presence_penalty is None else float(params.presence_penalty)
    fp = float(params.frequency_penalty or 0.0)
    rp = 1.0 if params.repeat_penalty is None else float(params.repeat_penalty)

    if _np is not None:
        arr = _np.ctypeslib.as_array(logits_buf).astype(_np.float32, copy=True)
        if ban_ids:
            for bid in ban_ids:
                if 0 <= bid < vocab_size:
                    arr[bid] = -_np.inf
        if seen_counts and (pp != 0.0 or fp != 0.0 or (rp != 1.0 and rp > 0.0)):
            for tid, cnt in seen_counts.items():
                if 0 <= tid < vocab_size:
                    v = float(arr[tid])
                    if rp != 1.0 and rp > 0.0:
                        v = (v / rp) if v > 0.0 else (v * rp)
                    if pp != 0.0:
                        v -= pp
                    if fp != 0.0:
                        v -= fp * cnt
                    arr[tid] = v

        if temp <= 0.0:
            return int(_np.argmax(arr))

        if temp != 1.0:
            arr /= temp

        # Top-K pre-filter
        if 0 < top_k < vocab_size:
            k_idx = _np.argpartition(arr, -top_k)[-top_k:]
            sub_logits = arr[k_idx]
        else:
            k_idx = None
            sub_logits = arr

        max_v = float(_np.max(sub_logits))
        if not math.isfinite(max_v):
            return 0
        probs = _np.exp(sub_logits - max_v).astype(_np.float64)
        total = float(_np.sum(probs))
        if total <= 0.0 or not math.isfinite(total):
            return int(k_idx[int(_np.argmax(sub_logits))]) if k_idx is not None else int(_np.argmax(arr))
        probs /= total

        if min_p > 0.0:
            pmax = float(_np.max(probs))
            mask = probs >= (min_p * pmax)
            if _np.any(mask):
                probs = _np.where(mask, probs, 0.0)
                probs /= float(_np.sum(probs))

        if 0.0 < top_p < 1.0:
            order = _np.argsort(probs)[::-1]
            sorted_p = probs[order]
            csum = _np.cumsum(sorted_p)
            cutoff = int(_np.searchsorted(csum, top_p, side="left")) + 1
            cutoff = max(1, min(cutoff, len(order)))
            kept_idx = order[:cutoff]
            kept_p = sorted_p[:cutoff]
            kept_p = kept_p / float(_np.sum(kept_p))
            u = rng.random()
            acc = 0.0
            chosen_local = int(kept_idx[-1])
            for idx_pos, p_val in zip(kept_idx, kept_p):
                acc += float(p_val)
                if u <= acc:
                    chosen_local = int(idx_pos)
                    break
            return int(k_idx[chosen_local]) if k_idx is not None else chosen_local

        # Multinomial sample from probs
        u = rng.random()
        csum = _np.cumsum(probs)
        chosen_local = int(_np.searchsorted(csum, u, side="left"))
        chosen_local = min(chosen_local, len(probs) - 1)
        return int(k_idx[chosen_local]) if k_idx is not None else chosen_local

    # Pure-Python fallback (zero NumPy required)
    vals = [float(logits_buf[i]) for i in range(vocab_size)]
    if ban_ids:
        for bid in ban_ids:
            if 0 <= bid < vocab_size:
                vals[bid] = float("-inf")
    if seen_counts and (pp != 0.0 or fp != 0.0 or (rp != 1.0 and rp > 0.0)):
        for tid, cnt in seen_counts.items():
            if 0 <= tid < vocab_size:
                v = vals[tid]
                if rp != 1.0 and rp > 0.0:
                    v = (v / rp) if v > 0.0 else (v * rp)
                if pp != 0.0:
                    v -= pp
                if fp != 0.0:
                    v -= fp * cnt
                vals[tid] = v

    if temp <= 0.0:
        best_i = 0
        best_v = vals[0]
        for i, v in enumerate(vals):
            if v > best_v:
                best_v = v
                best_i = i
        return best_i

    inv_t = 1.0 / temp
    pairs = [(v * inv_t, i) for i, v in enumerate(vals) if math.isfinite(v)]
    if not pairs:
        return 0
    pairs.sort(reverse=True)
    if 0 < top_k < len(pairs):
        pairs = pairs[:top_k]
    max_v = pairs[0][0]
    exp_pairs = [(math.exp(v - max_v), i) for v, i in pairs]
    s = sum(p for p, _ in exp_pairs)
    norm_pairs = [(p / s, i) for p, i in exp_pairs]
    if min_p > 0.0 and norm_pairs:
        thresh = norm_pairs[0][0] * min_p
        filtered = [x for x in norm_pairs if x[0] >= thresh]
        if filtered:
            norm_pairs = filtered
    if 0.0 < top_p < 1.0:
        kept = []
        acc = 0.0
        for p, i in norm_pairs:
            kept.append((p, i))
            acc += p
            if acc >= top_p:
                break
        norm_pairs = kept
    s2 = sum(p for p, _ in norm_pairs)
    u = rng.random() * s2
    acc = 0.0
    for p, i in norm_pairs:
        acc += p
        if u <= acc:
            return i
    return norm_pairs[-1][1]


# =========================================================================== #
# Engine Runtime Wrapper (Session Lock, v15 Prefix Checkpoint, Metrics)
# =========================================================================== #


class ServerMetrics:
    """Thread-safe Prometheus counters mirroring llama-server's harbor metrics loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.prompt_tokens_total = 0
        self.tokens_predicted_total = 0
        self.tokens_predicted_seconds_total = 0.0
        self.prompt_seconds_total = 0.0
        self.requests_total = 0
        self.requests_processing = 0
        self.requests_aborted = 0
        self.prefix_cache_hits_total = 0
        self.prefix_cache_tokens_saved_total = 0

    def begin_request(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.requests_processing += 1

    def end_request(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        prompt_sec: float,
        decode_sec: float,
        cached_tokens: int,
        aborted: bool,
    ) -> None:
        with self._lock:
            self.requests_processing = max(0, self.requests_processing - 1)
            self.prompt_tokens_total += int(prompt_tokens)
            self.tokens_predicted_total += int(completion_tokens)
            self.prompt_seconds_total += max(0.0, float(prompt_sec))
            self.tokens_predicted_seconds_total += max(0.0, float(decode_sec))
            if cached_tokens > 0:
                self.prefix_cache_hits_total += 1
                self.prefix_cache_tokens_saved_total += int(cached_tokens)
            if aborted:
                self.requests_aborted += 1

    def render_prometheus(self, spec_stats: Optional[ce.SphSpecStatsV12b], guard_triggers: int) -> str:
        with self._lock:
            lines = [
                "# TYPE cuckoo:prompt_tokens_total counter",
                f"cuckoo:prompt_tokens_total {self.prompt_tokens_total}",
                "# TYPE cuckoo:tokens_predicted_total counter",
                f"cuckoo:tokens_predicted_total {self.tokens_predicted_total}",
                "# TYPE cuckoo:prompt_seconds_total counter",
                f"cuckoo:prompt_seconds_total {self.prompt_seconds_total:.6f}",
                "# TYPE cuckoo:tokens_predicted_seconds_total counter",
                f"cuckoo:tokens_predicted_seconds_total {self.tokens_predicted_seconds_total:.6f}",
                "# TYPE cuckoo:requests_processing gauge",
                f"cuckoo:requests_processing {self.requests_processing}",
                "# TYPE cuckoo:requests_total counter",
                f"cuckoo:requests_total {self.requests_total}",
                "# TYPE cuckoo:requests_aborted_total counter",
                f"cuckoo:requests_aborted_total {self.requests_aborted}",
                "# TYPE cuckoo:prefix_cache_hits_total counter",
                f"cuckoo:prefix_cache_hits_total {self.prefix_cache_hits_total}",
                "# TYPE cuckoo:prefix_cache_tokens_saved_total counter",
                f"cuckoo:prefix_cache_tokens_saved_total {self.prefix_cache_tokens_saved_total}",
                "# TYPE cuckoo:loop_guard_triggers_total counter",
                f"cuckoo:loop_guard_triggers_total {int(guard_triggers)}",
            ]
            if spec_stats is not None:
                lines.extend(
                    [
                        f"cuckoo:draft_accepted_tokens_total {int(spec_stats.accepted_tokens)}",
                        f"cuckoo:draft_verified_tokens_total {int(spec_stats.verified_tokens)}",
                        f"cuckoo:draft_steps_total {int(spec_stats.draft_steps)}",
                    ]
                )
        return "\n".join(lines) + "\n"


@dataclass
class GenerationStats:
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    finish_reason: str
    prompt_sec: float
    decode_sec: float
    used_native_sampler: bool
    aborted: bool = False


class CuckooEngineServer:
    """Owns the loaded `.sph` model, pre-allocated session, tokenizer, and v15 prefix cache."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.created_ts = int(time.time())
        self.model_path = Path(args.model).resolve()
        self.alias = args.alias or self.model_path.stem

        # Auto-detect template family if requested
        if args.template_family == "auto":
            low = self.model_path.name.lower()
            if "qwen38" in low or "qwen3.8" in low or "qwen3_8" in low:
                self.template_family = "qwen38"
            elif "qwen" in low:
                self.template_family = "qwen35"
            else:
                self.template_family = "qwen35"
        else:
            self.template_family = args.template_family

        self.custom_jinja_template = None
        if args.chat_template_file:
            if _jinja2 is None:
                raise RuntimeError("--chat-template-file requires jinja2 installed")
            tpl_src = Path(args.chat_template_file).read_text(encoding="utf-8")
            env = _jinja2.Environment(
                autoescape=False,
                extensions=["jinja2.ext.do", "jinja2.ext.loopcontrols"],
            )
            env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
            self.custom_jinja_template = env.from_string(tpl_src)

        self.model = ce.CuckooModel(
            self.model_path,
            lib_path=args.lib,
            tokenizer_path=args.tokenizer,
        )
        self.tokenizer = CuckooTokenizer.load(
            tokenizer_path=args.tokenizer,
            model=self.model,
            model_path=self.model_path,
        )

        # Auto-select FlashDecoding-M-safe batch tile size for libsph_shared v0.2.0:
        # splitk_scratch holds 64 split-slots -> Metal requires split_k >= 2 (<= 32),
        # CUDA activates FlashDecoding-M at split_k >= 1 (<= 64).
        eff_bcap = int(args.max_batch_tokens)
        if eff_bcap <= 0:
            if args.backend == "metal" or (args.backend == "auto" and sys.platform == "darwin"):
                eff_bcap = 32
            else:
                eff_bcap = 64

        self.session = self.model.create_session(
            backend=args.backend,
            max_seq=args.max_seq,
            max_batch_tokens=eff_bcap,
            threads=args.threads,
            seed=args.seed,
            guard_mode=args.loop_guard,
            compute="strict_fp32" if args.strict_fp32 else "turbo",
            host_embed=args.host_embed,
            cuda_graph=not args.no_cuda_graph,
            mtp=args.mtp,
            sphota=args.sphota,
            draft_len=args.draft_len,
            kv_codec=args.kv_codec,
            sparse_cat0=args.sparse_cat0,
            sparse_topk=args.sparse_topk,
            sparse_local=args.sparse_local,
            sparse_sink=args.sparse_sink,
            greedy=args.greedy,
            temperature=args.temp,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            repeat_penalty=args.repeat_penalty,
            prefix_checkpoint=not args.no_prefix_cache,
            penalty_window=args.penalty_window,
            vram_budget_mb=args.vram_budget_mb,
            ram_budget_mb=args.ram_budget_mb,
        )

        self.vocab_size = self.model.vocab_size
        self.eos_ids: Set[int] = set(self.session.resolve_eos_ids())
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.token_to_id(tok_str)
            if tid is not None:
                self.eos_ids.add(tid)

        self.effective_cfg = self.session.effective_config()
        self.mem_passport = self.session.memory_passport(runtime_overhead_gb=args.runtime_overhead_gb)
        self.max_seq = int(self.effective_cfg["max_seq"])
        self.passport = self.model.passport
        self.policy = self.session.policy
        self.prefill_chunk = max(128, int(args.prefill_chunk))

        # Effective session-level sampling defaults (from passport + CLI overrides)
        self.default_do_sample = bool(self.policy.passport_do_sample)
        self.default_temp = float(self.policy.passport_temperature) if self.default_do_sample else 0.0
        self.default_top_p = float(args.top_p) if args.top_p is not None else float(self.passport.top_p or 0.95)
        self.default_top_k = int(args.top_k) if args.top_k is not None else int(self.passport.top_k)
        self.default_pp = float(self.policy.passport_presence_penalty)
        self.default_rp = float(args.repeat_penalty) if args.repeat_penalty is not None else float(self.passport.repeat_penalty or 1.0)

        self._logits_buf = (ctypes.c_float * self.vocab_size)()
        self._lock = threading.Lock()
        self._cp_enabled = bool(self.session.checkpoint_info.checkpoint_enabled)
        self._cp_tokens: List[int] = []
        self._session_dirty = False
        self.metrics = ServerMetrics()

    def close(self) -> None:
        with self._lock:
            self.session.close()
            self.model.close()

    def _can_use_native_sampler(self, sp: SamplingParams) -> bool:
        if sp.ignore_eos or sp.seed is not None:
            return False
        if sp.frequency_penalty != 0.0 or sp.min_p != 0.0:
            return False
        if sp.temperature is not None:
            if abs(float(sp.temperature) - self.default_temp) > 1e-4:
                return False
        if sp.top_p is not None and abs(float(sp.top_p) - self.default_top_p) > 1e-4:
            return False
        if sp.top_k is not None and int(sp.top_k) != self.default_top_k:
            return False
        if sp.presence_penalty is not None and abs(float(sp.presence_penalty) - self.default_pp) > 1e-4:
            return False
        if sp.repeat_penalty is not None and abs(float(sp.repeat_penalty) - self.default_rp) > 1e-4:
            return False
        return True

    def _eval_chunks_cancellable(
        self,
        tokens: Sequence[int],
        is_cancelled: Callable[[], bool],
    ) -> bool:
        """Evaluate `tokens` in bounded chunks so client aborts interrupt long prefills quickly."""
        n = len(tokens)
        pos = 0
        while pos < n:
            if is_cancelled():
                return False
            end = min(n, pos + self.prefill_chunk)
            self.session.eval_tokens_into(tokens[pos:end], self._logits_buf)
            pos = end
        return True

    def _prefill_with_prefix_cache(
        self,
        prompt_ids: Sequence[int],
        is_cancelled: Callable[[], bool],
    ) -> Tuple[int, bool]:
        """
        Prefill `prompt_ids` into `self.session`, exploiting `v15` prefix checkpoint when valid.
        Returns `(cached_tokens_reused, ok_not_cancelled)`.
        """
        n = len(prompt_ids)
        cp_len = len(self._cp_tokens)
        can_reuse = (
            self._cp_enabled
            and cp_len > 0
            and n > cp_len
            and list(prompt_ids[:cp_len]) == self._cp_tokens
        )

        if can_reuse:
            try:
                self.session.truncate_kv(cp_len)
            except ce.CuckooError:
                self._cp_tokens = []
                can_reuse = False

        if can_reuse:
            cached = cp_len
            delta_prefix = prompt_ids[cp_len : n - 1]
            if delta_prefix:
                if not self._eval_chunks_cancellable(delta_prefix, is_cancelled):
                    return cached, False
                try:
                    pos = self.session.save_prefix_checkpoint()
                    if pos == n - 1:
                        self._cp_tokens = list(prompt_ids[: n - 1])
                except ce.CuckooError:
                    pass
            if is_cancelled():
                return cached, False
            self.session.eval_tokens_into(prompt_ids[n - 1 : n], self._logits_buf)
            return cached, True

        # Cold prefill
        if self._session_dirty:
            self.session.reset()
        self._cp_tokens = []
        self._session_dirty = True
        if n == 1:
            if is_cancelled():
                return 0, False
            self.session.eval_tokens_into(prompt_ids, self._logits_buf)
            return 0, True

        if not self._eval_chunks_cancellable(prompt_ids[: n - 1], is_cancelled):
            return 0, False

        if self._cp_enabled:
            try:
                pos = self.session.save_prefix_checkpoint()
                if pos == n - 1:
                    self._cp_tokens = list(prompt_ids[: n - 1])
            except ce.CuckooError:
                self._cp_tokens = []

        if is_cancelled():
            return 0, False
        self.session.eval_tokens_into(prompt_ids[n - 1 : n], self._logits_buf)
        return 0, True

    def generate_tokens(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int,
        sampling: SamplingParams,
        is_cancelled: Callable[[], bool],
        on_token: Callable[[int], bool],
    ) -> GenerationStats:
        """
        Serialize session access, prefill `prompt_ids`, and stream generated token IDs
        to `on_token(tid) -> continue_bool`. Guarantees zero KV/slot leaks on abort or error.
        """
        if not prompt_ids:
            raise ValueError("Prompt tokenized to 0 tokens")
        prompt_len = len(prompt_ids)
        if prompt_len >= self.max_seq:
            raise ValueError(
                f"Prompt length ({prompt_len}) exceeds or equals session max_seq ({self.max_seq})"
            )

        eff_max = min(max(1, int(max_tokens)), self.max_seq - prompt_len)
        use_native = self._can_use_native_sampler(sampling)
        self.metrics.begin_request()

        cached_tokens = 0
        completion_tokens = 0
        finish_reason = "stop"
        prompt_sec = 0.0
        decode_sec = 0.0
        aborted = False

        with self._lock:
            try:
                t_pre0 = time.perf_counter()
                cached_tokens, ok = self._prefill_with_prefix_cache(prompt_ids, is_cancelled)
                prompt_sec = time.perf_counter() - t_pre0
                if not ok:
                    aborted = True
                    self.session.reset()
                    self._cp_tokens = []
                    self._session_dirty = False
                    return GenerationStats(
                        prompt_tokens=prompt_len,
                        cached_tokens=cached_tokens,
                        completion_tokens=0,
                        finish_reason="stop",
                        prompt_sec=prompt_sec,
                        decode_sec=0.0,
                        used_native_sampler=use_native,
                        aborted=True,
                    )

                t_dec0 = time.perf_counter()
                sp_stats = self.session.spec_stats
                use_spec = use_native and bool(sp_stats.mtp_active or sp_stats.sphota_active)

                # Effective custom sampling values (filled from session defaults when omitted)
                eff_sp = SamplingParams(
                    temperature=self.default_temp if sampling.temperature is None else sampling.temperature,
                    top_p=self.default_top_p if sampling.top_p is None else sampling.top_p,
                    top_k=self.default_top_k if sampling.top_k is None else sampling.top_k,
                    min_p=sampling.min_p,
                    presence_penalty=self.default_pp if sampling.presence_penalty is None else sampling.presence_penalty,
                    frequency_penalty=sampling.frequency_penalty,
                    repeat_penalty=self.default_rp if sampling.repeat_penalty is None else sampling.repeat_penalty,
                    seed=sampling.seed,
                    ignore_eos=sampling.ignore_eos,
                )
                rng = random.Random(
                    sampling.seed if sampling.seed is not None else random.SystemRandom().randint(0, (1 << 63) - 1)
                )
                seen_counts: Dict[int, int] = {}
                ban_ids = self.eos_ids if sampling.ignore_eos else None

                # First token from prefill logits
                if use_native:
                    tid, _ = self.session.sample_next_from(self._logits_buf)
                else:
                    tid = sample_token_from_logits(
                        self._logits_buf, self.vocab_size, eff_sp, seen_counts, rng, ban_ids
                    )

                if (not sampling.ignore_eos) and (tid in self.eos_ids):
                    decode_sec = time.perf_counter() - t_dec0
                    finish_reason = "stop"
                else:
                    completion_tokens += 1
                    seen_counts[tid] = seen_counts.get(tid, 0) + 1
                    keep_going = on_token(tid)
                    last_tid = tid

                    if not keep_going:
                        aborted = is_cancelled()
                        finish_reason = "stop"
                    elif completion_tokens >= eff_max:
                        finish_reason = "length"
                    elif use_spec:
                        while completion_tokens < eff_max:
                            if is_cancelled():
                                aborted = True
                                break
                            committed, eos_hit, _ = self.session.spec_step(last_tid)
                            if not committed:
                                break
                            stopped = False
                            for ctid in committed:
                                if (not sampling.ignore_eos) and (ctid in self.eos_ids):
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                completion_tokens += 1
                                last_tid = ctid
                                if not on_token(ctid):
                                    aborted = is_cancelled()
                                    finish_reason = "stop"
                                    stopped = True
                                    break
                                if completion_tokens >= eff_max:
                                    finish_reason = "length"
                                    stopped = True
                                    break
                            if stopped or eos_hit:
                                break
                    else:
                        one = [0]
                        while completion_tokens < eff_max:
                            if is_cancelled():
                                aborted = True
                                break
                            one[0] = last_tid
                            self.session.eval_tokens_into(one, self._logits_buf)
                            if use_native:
                                tid, _ = self.session.sample_next_from(self._logits_buf)
                            else:
                                tid = sample_token_from_logits(
                                    self._logits_buf, self.vocab_size, eff_sp, seen_counts, rng, ban_ids
                                )
                            if (not sampling.ignore_eos) and (tid in self.eos_ids):
                                finish_reason = "stop"
                                break
                            completion_tokens += 1
                            seen_counts[tid] = seen_counts.get(tid, 0) + 1
                            last_tid = tid
                            if not on_token(tid):
                                aborted = is_cancelled()
                                finish_reason = "stop"
                                break
                        else:
                            finish_reason = "length"

                    decode_sec = time.perf_counter() - t_dec0
            except Exception:
                # Guarantee zero leaked/corrupted session KV/GDN state on any failure
                aborted = True
                try:
                    self.session.reset()
                    self._session_dirty = False
                except Exception:
                    pass
                self._cp_tokens = []
                raise
            finally:
                # On abort/disconnect, reset active session state (checkpoint preserved if untouched, or clean reset)
                if aborted:
                    try:
                        if self._cp_enabled and self._cp_tokens:
                            self.session.truncate_kv(len(self._cp_tokens))
                        else:
                            self.session.reset()
                            self._session_dirty = False
                    except Exception:
                        self._cp_tokens = []
                        try:
                            self.session.reset()
                            self._session_dirty = False
                        except Exception:
                            pass
                self.metrics.end_request(
                    prompt_tokens=prompt_len,
                    completion_tokens=completion_tokens,
                    prompt_sec=prompt_sec,
                    decode_sec=decode_sec,
                    cached_tokens=cached_tokens,
                    aborted=aborted,
                )

        return GenerationStats(
            prompt_tokens=prompt_len,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
            prompt_sec=prompt_sec,
            decode_sec=decode_sec,
            used_native_sampler=use_native,
            aborted=aborted,
        )


# =========================================================================== #
# HTTP Request Handler (OpenAI v1 JSON + SSE Streaming + Disconnect Handling)
# =========================================================================== #


def _parse_stop_param(raw_stop: Any) -> List[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        return [str(s) for s in raw_stop if isinstance(s, str) and s]
    return []


def _parse_sampling_params(body: Dict[str, Any]) -> SamplingParams:
    def _opt_float(key: str) -> Optional[float]:
        v = body.get(key)
        return float(v) if v is not None else None

    def _opt_int(key: str) -> Optional[int]:
        v = body.get(key)
        return int(v) if v is not None else None

    return SamplingParams(
        temperature=_opt_float("temperature"),
        top_p=_opt_float("top_p"),
        top_k=_opt_int("top_k"),
        min_p=float(body.get("min_p") or 0.0),
        presence_penalty=_opt_float("presence_penalty"),
        frequency_penalty=float(body.get("frequency_penalty") or 0.0),
        repeat_penalty=_opt_float("repeat_penalty") if body.get("repeat_penalty") is not None else _opt_float("repetition_penalty"),
        seed=_opt_int("seed"),
        ignore_eos=bool(body.get("ignore_eos") or body.get("ban_eos_token")),
    )


class CuckooHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: Tuple[str, int], engine: CuckooEngineServer):
        self.engine = engine
        super().__init__(server_address, CuckooRequestHandler)


class CuckooRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: CuckooHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        if not self.server.engine.args.quiet:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            try:
                sys.stderr.write(f"[{ts}] {self.address_string()} {format % args}\n")
                sys.stderr.flush()
            except OSError:
                pass

    def _send_json(self, code: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def _send_error_json(self, code: int, message: str, err_type: str = "invalid_request_error") -> None:
        self._send_json(code, {"error": {"message": message, "type": err_type, "code": code}})

    def _read_json_body(self) -> Dict[str, Any]:
        cl = self.headers.get("Content-Length")
        if cl is None:
            raise ValueError("Missing Content-Length header")
        n = int(cl)
        if n < 0 or n > 128 * 1024 * 1024:
            raise ValueError(f"Invalid Content-Length: {n}")
        raw = self.rfile.read(n) if n > 0 else b"{}"
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("Request body must be a JSON object")
        return obj

    def _is_peer_disconnected(self) -> bool:
        """Non-blocking TCP peer close check (detects FIN/RST mid-prefill or mid-decode)."""
        sock = getattr(self, "connection", None)
        if sock is None:
            return True
        try:
            r, _, _ = select.select([sock], [], [], 0.0)
            if not r:
                return False
            data = sock.recv(1, socket.MSG_PEEK)
            return len(data) == 0
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True

    def _begin_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_sse(self, payload: Union[Dict[str, Any], str]) -> bool:
        try:
            if isinstance(payload, str):
                line = f"data: {payload}\n\n".encode("utf-8")
            else:
                line = ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return False

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        eng = self.server.engine
        if path in ("/health", "/v1/health"):
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": eng.alias,
                    "arch": eng.effective_cfg.get("arch"),
                    "backend": eng.effective_cfg.get("backend"),
                    "max_seq": eng.max_seq,
                    "kv_codec": eng.effective_cfg.get("kv_codec"),
                    "min_vram_gb": eng.mem_passport.get("min_vram_gb"),
                    "requests_processing": eng.metrics.requests_processing,
                },
            )
            return

        if path in ("/v1/models", "/models"):
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": eng.alias,
                            "object": "model",
                            "created": eng.created_ts,
                            "owned_by": "cuckoo-runtime",
                            "max_model_len": eng.max_seq,
                            "meta": {
                                "arch": eng.effective_cfg.get("arch"),
                                "backend": eng.effective_cfg.get("backend"),
                                "kv_codec": eng.effective_cfg.get("kv_codec"),
                                "min_vram_gb": eng.mem_passport.get("min_vram_gb"),
                            },
                        }
                    ],
                },
            )
            return

        if path in ("/v1/memory", "/memory"):
            self._send_json(HTTPStatus.OK, eng.mem_passport)
            return

        if path == "/metrics":
            with eng._lock:
                sp = eng.session.spec_stats
                pol = eng.session.policy
            txt = eng.metrics.render_prometheus(sp, int(pol.guard_triggers)).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(txt)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(txt)
            self.wfile.flush()
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json_body()
        except Exception as e:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON request body: {e}")
            return

        if path == "/apply-template":
            self._handle_apply_template(body)
        elif path in ("/v1/chat/completions", "/chat/completions"):
            self._handle_chat_completions(body)
        elif path in ("/v1/completions", "/completions"):
            self._handle_completions(body)
        else:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")

    def _handle_apply_template(self, body: Dict[str, Any]) -> None:
        eng = self.server.engine
        try:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a non-empty list")
            enable_think, effort, preserve_think = resolve_thinking_config(
                body,
                default_enable_thinking=not eng.args.no_think,
                template_family=eng.template_family,
            )
            prompt, starts_in_think, _, _ = render_chat_template(
                messages,
                tools=body.get("tools"),
                tool_choice=body.get("tool_choice", "auto"),
                add_generation_prompt=bool(body.get("add_generation_prompt", True)),
                enable_thinking=enable_think,
                reasoning_effort=effort,
                preserve_thinking=preserve_think,
                template_family=eng.template_family,
                custom_jinja_template=eng.custom_jinja_template,
            )
            self._send_json(
                HTTPStatus.OK,
                {"prompt": prompt, "starts_in_think": starts_in_think},
            )
        except Exception as e:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(e))

    def _handle_chat_completions(self, body: Dict[str, Any]) -> None:
        eng = self.server.engine
        try:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("`messages` must be a non-empty list")
            tools = body.get("tools")
            tool_choice = body.get("tool_choice", "auto")
            stream = bool(body.get("stream", False))
            stream_opts = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
            include_usage = bool(stream_opts.get("include_usage", False))

            raw_max = body.get("max_completion_tokens")
            if raw_max is None:
                raw_max = body.get("max_tokens")
            default_max = int(eng.passport.max_new_tokens) if int(eng.passport.max_new_tokens) > 0 else 32768
            max_tokens = int(raw_max) if raw_max is not None else default_max
            if max_tokens <= 0:
                raise ValueError("max_tokens must be positive")

            enable_think, effort, preserve_think = resolve_thinking_config(
                body,
                default_enable_thinking=not eng.args.no_think,
                template_family=eng.template_family,
            )
            prompt_text, starts_in_think, forced_fn, allow_tools = render_chat_template(
                messages,
                tools=tools,
                tool_choice=tool_choice,
                add_generation_prompt=True,
                enable_thinking=enable_think,
                reasoning_effort=effort,
                preserve_thinking=preserve_think,
                template_family=eng.template_family,
                custom_jinja_template=eng.custom_jinja_template,
            )

            # For explicit forced tool_choice with thinking disabled, seed `<tool_call>\n<function=NAME>\n`
            forced_prefix = ""
            if forced_fn and not starts_in_think:
                forced_prefix = f"<tool_call>\n<function={forced_fn}>\n"
                prompt_text += forced_prefix

            prompt_ids = eng.tokenizer.encode(prompt_text)
            if len(prompt_ids) >= eng.max_seq:
                self._send_error_json(
                    HTTPStatus.BAD_REQUEST,
                    f"Prompt length ({len(prompt_ids)} tokens) exceeds max_seq ({eng.max_seq}).",
                    err_type="context_length_exceeded",
                )
                return

            stop_seqs = _parse_stop_param(body.get("stop"))
            sampling = _parse_sampling_params(body)
        except Exception as e:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(e))
            return

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_id = str(body.get("model") or eng.alias)
        schema_index = build_tool_schema_index(tools if allow_tools else None)
        parser = AssistantOutputParser(
            starts_in_think=starts_in_think,
            allow_tools=allow_tools,
            schema_index=schema_index,
        )
        if forced_prefix:
            parser.feed(forced_prefix)
        stop_filter = StopSequenceFilter(stop_seqs)
        utf8_dec = IncrementalUtf8Decoder(eng.tokenizer)

        client_disconnected = False

        def _is_cancelled() -> bool:
            nonlocal client_disconnected
            if client_disconnected:
                return True
            if self._is_peer_disconnected():
                client_disconnected = True
                return True
            return False

        if stream:
            self._begin_sse()
            # Initial OpenAI role chunk
            if not self._write_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
            ):
                return

            def _emit_parsed_delta(pd: ParsedDelta) -> bool:
                nonlocal client_disconnected
                d: Dict[str, Any] = {}
                if pd.reasoning:
                    d["reasoning_content"] = pd.reasoning
                if pd.content:
                    d["content"] = pd.content
                if pd.tool_calls:
                    d["tool_calls"] = pd.tool_calls
                if not d:
                    return True
                ok = self._write_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": d, "finish_reason": None}],
                    }
                )
                if not ok:
                    client_disconnected = True
                return ok

            def _on_token_stream(tid: int) -> bool:
                nonlocal client_disconnected
                piece = utf8_dec.push(tid)
                if not piece:
                    return True
                clean, hit_stop = stop_filter.push(piece)
                if clean:
                    pd = parser.feed(clean)
                    if not _emit_parsed_delta(pd):
                        return False
                if hit_stop:
                    return False
                return True

            try:
                stats = eng.generate_tokens(
                    prompt_ids,
                    max_tokens=max_tokens,
                    sampling=sampling,
                    is_cancelled=_is_cancelled,
                    on_token=_on_token_stream,
                )
            except Exception as e:
                if not client_disconnected:
                    self._write_sse({"error": {"message": str(e), "type": "server_error"}})
                    self._write_sse("[DONE]")
                return

            if client_disconnected:
                return

            tail_utf8 = utf8_dec.flush()
            if tail_utf8:
                clean, _ = stop_filter.push(tail_utf8)
                if clean:
                    _emit_parsed_delta(parser.feed(clean))
            if stop_filter.matched_stop is None:
                rem = stop_filter.flush()
                if rem:
                    _emit_parsed_delta(parser.feed(rem))
            _emit_parsed_delta(parser.finish())

            final_reason = stats.finish_reason
            if final_reason == "stop" and parser.tool_calls:
                final_reason = "tool_calls"

            usage_obj = {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                "prompt_tokens_details": {"cached_tokens": stats.cached_tokens},
            }
            self._write_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": final_reason}],
                }
            )
            if include_usage:
                self._write_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [],
                        "usage": usage_obj,
                    }
                )
            self._write_sse("[DONE]")
            return

        # Non-streaming JSON response
        def _on_token_sync(tid: int) -> bool:
            piece = utf8_dec.push(tid)
            if not piece:
                return True
            clean, hit_stop = stop_filter.push(piece)
            if clean:
                parser.feed(clean)
            return not hit_stop

        try:
            stats = eng.generate_tokens(
                prompt_ids,
                max_tokens=max_tokens,
                sampling=sampling,
                is_cancelled=_is_cancelled,
                on_token=_on_token_sync,
            )
        except Exception as e:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(e), err_type="server_error")
            return

        tail_utf8 = utf8_dec.flush()
        if tail_utf8:
            clean, _ = stop_filter.push(tail_utf8)
            if clean:
                parser.feed(clean)
        if stop_filter.matched_stop is None:
            rem = stop_filter.flush()
            if rem:
                parser.feed(rem)
        parser.finish()

        final_reason = stats.finish_reason
        if final_reason == "stop" and parser.tool_calls:
            final_reason = "tool_calls"

        content_out: Optional[str] = parser.full_content
        if parser.tool_calls and not content_out:
            content_out = None
        msg_obj: Dict[str, Any] = {
            "role": "assistant",
            "content": content_out,
        }
        if parser.full_reasoning:
            msg_obj["reasoning_content"] = parser.full_reasoning
        if parser.tool_calls:
            msg_obj["tool_calls"] = parser.tool_calls

        resp = {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": final_reason,
                }
            ],
            "usage": {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                "prompt_tokens_details": {"cached_tokens": stats.cached_tokens},
            },
            "timings": {
                "prompt_ms": round(stats.prompt_sec * 1000.0, 2),
                "decode_ms": round(stats.decode_sec * 1000.0, 2),
                "prompt_tok_s": round(
                    max(0, stats.prompt_tokens - stats.cached_tokens) / stats.prompt_sec, 2
                )
                if stats.prompt_sec > 0
                else 0.0,
                "decode_tok_s": round(stats.completion_tokens / stats.decode_sec, 2)
                if stats.decode_sec > 0
                else 0.0,
            },
        }
        self._send_json(HTTPStatus.OK, resp)

    def _handle_completions(self, body: Dict[str, Any]) -> None:
        """OpenAI Legacy `/v1/completions` (used by `harbor-hf-jobs/scripts/bench_openai.py`)."""
        eng = self.server.engine
        try:
            prompt = body.get("prompt")
            if isinstance(prompt, list):
                prompt = "".join(str(x) for x in prompt)
            if not isinstance(prompt, str) or not prompt:
                raise ValueError("`prompt` must be a non-empty string")
            stream = bool(body.get("stream", False))
            max_tokens = int(body.get("max_tokens") or 512)
            if max_tokens <= 0:
                raise ValueError("max_tokens must be positive")
            prompt_ids = eng.tokenizer.encode(prompt)
            if len(prompt_ids) >= eng.max_seq:
                self._send_error_json(
                    HTTPStatus.BAD_REQUEST,
                    f"Prompt length ({len(prompt_ids)}) exceeds max_seq ({eng.max_seq}).",
                    err_type="context_length_exceeded",
                )
                return
            stop_seqs = _parse_stop_param(body.get("stop"))
            sampling = _parse_sampling_params(body)
        except Exception as e:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(e))
            return

        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_id = str(body.get("model") or eng.alias)
        stop_filter = StopSequenceFilter(stop_seqs)
        utf8_dec = IncrementalUtf8Decoder(eng.tokenizer)
        client_disconnected = False

        if stream:
            self._begin_sse()

            def _on_tok_s(tid: int) -> bool:
                nonlocal client_disconnected
                piece = utf8_dec.push(tid)
                if not piece:
                    return True
                clean, hit_stop = stop_filter.push(piece)
                if clean:
                    ok = self._write_sse(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "text": clean, "finish_reason": None}],
                        }
                    )
                    if not ok:
                        client_disconnected = True
                        return False
                return not hit_stop

            try:
                stats = eng.generate_tokens(
                    prompt_ids,
                    max_tokens=max_tokens,
                    sampling=sampling,
                    is_cancelled=lambda: client_disconnected or self._is_peer_disconnected(),
                    on_token=_on_tok_s,
                )
            except Exception as e:
                if not client_disconnected:
                    self._write_sse({"error": {"message": str(e), "type": "server_error"}})
                    self._write_sse("[DONE]")
                return

            if client_disconnected:
                return
            tail = utf8_dec.flush()
            if tail:
                clean, _ = stop_filter.push(tail)
                if clean:
                    self._write_sse(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "text": clean, "finish_reason": None}],
                        }
                    )
            if stop_filter.matched_stop is None:
                rem = stop_filter.flush()
                if rem:
                    self._write_sse(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "text": rem, "finish_reason": None}],
                        }
                    )
            self._write_sse(
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "text": "", "finish_reason": stats.finish_reason}],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.completion_tokens,
                        "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                    },
                }
            )
            self._write_sse("[DONE]")
            return

        chunks: List[str] = []

        def _on_tok_sync(tid: int) -> bool:
            piece = utf8_dec.push(tid)
            if not piece:
                return True
            clean, hit_stop = stop_filter.push(piece)
            if clean:
                chunks.append(clean)
            return not hit_stop

        try:
            stats = eng.generate_tokens(
                prompt_ids,
                max_tokens=max_tokens,
                sampling=sampling,
                is_cancelled=self._is_peer_disconnected,
                on_token=_on_tok_sync,
            )
        except Exception as e:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(e), err_type="server_error")
            return

        tail = utf8_dec.flush()
        if tail:
            clean, _ = stop_filter.push(tail)
            if clean:
                chunks.append(clean)
        if stop_filter.matched_stop is None:
            rem = stop_filter.flush()
            if rem:
                chunks.append(rem)

        self._send_json(
            HTTPStatus.OK,
            {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "text": "".join(chunks), "finish_reason": stats.finish_reason}],
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.completion_tokens,
                    "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                },
            },
        )


# =========================================================================== #
# CLI Entrypoint
# =========================================================================== #


def _parse_penalty_window(val: Optional[str]) -> Optional[Union[int, str]]:
    if val is None:
        return None
    low = val.strip().lower()
    if low in ("unbounded", "off", "none"):
        return low
    return int(val)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="OpenAI-compatible HTTP server for Cuckoo Runtime (.sph)"
    )
    ap.add_argument("--model", required=True, help="Path to .sph LLM container")
    ap.add_argument("--tokenizer", default=None, help="Path to HuggingFace tokenizer.json")
    ap.add_argument("--lib", default=None, help="Path to libsph_shared.{dylib,so,dll}")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    ap.add_argument("--alias", default=None, help="Model ID reported on /v1/models")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "metal", "cpu"])
    ap.add_argument(
        "--max-seq",
        type=int,
        default=DEFAULT_MAX_SEQ,
        help=f"KV context capacity (default: {DEFAULT_MAX_SEQ})",
    )
    ap.add_argument(
        "--max-batch-tokens",
        type=int,
        default=0,
        help="Prefill GEMM batch tile capacity (default: 0 = FlashDecoding-M auto: 32 Metal / 64 CUDA)",
    )
    ap.add_argument(
        "--kv-codec",
        default="turbo",
        choices=["turbo", "q8", "fp16", "fp32"],
        help="Live KV-cache codec: turbo (4-bit spherical SPLIT_Q4_ROPE+Q4_NOPE), q8, fp16, fp32",
    )
    ap.add_argument(
        "--sparse-cat0",
        action="store_true",
        help="Enable opt-in CAT(0) 1-Pole sparse attention (O(L) long-context prefill/decode; default off = exact dense)",
    )
    ap.add_argument("--sparse-topk", type=int, default=2048, help="CAT(0) top-K retrieved tokens (default: 2048)")
    ap.add_argument("--sparse-local", type=int, default=512, help="CAT(0) pinned local window tokens (default: 512)")
    ap.add_argument("--sparse-sink", type=int, default=64, help="CAT(0) pinned sink tokens (default: 64)")
    ap.add_argument("--mtp", default="auto", choices=["auto", "on", "off"], help="MTP speculative mode")
    ap.add_argument("--sphota", default="auto", choices=["auto", "on", "off"], help="Sphota n-gram drafter")
    ap.add_argument("--draft-len", type=int, default=None, help="Speculative draft length K (0..8)")
    ap.add_argument("--host-embed", action="store_true", help="Keep embed_tokens in host RAM for lower VRAM")
    ap.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph M=1 capture")
    ap.add_argument("--strict-fp32", action="store_true", help="0-ULP strict FP32 compute mode")
    ap.add_argument("--threads", type=int, default=0, help="CPU worker threads (0=auto)")
    ap.add_argument("--seed", type=int, default=42, help="Session deterministic PRNG seed")
    ap.add_argument("--loop-guard", default="active", choices=["active", "dry-run", "off"])
    ap.add_argument("--greedy", action="store_true", help="Default session sampling to greedy T=0")
    ap.add_argument("--temp", type=float, default=None, help="Override default sampling temperature")
    ap.add_argument("--top-p", type=float, default=None, help="Override default top_p")
    ap.add_argument("--top-k", type=int, default=None, help="Override default top_k")
    ap.add_argument("--presence-penalty", type=float, default=None, help="Override default presence_penalty")
    ap.add_argument("--repeat-penalty", type=float, default=None, help="Override default repeat_penalty")
    ap.add_argument("--penalty-window", default=None, help="Sliding penalty_last_n (N|unbounded|off)")
    ap.add_argument("--vram-budget-mb", type=int, default=0, help="Pre-flight GPU VRAM cap in MiB")
    ap.add_argument("--ram-budget-mb", type=int, default=0, help="Pre-flight host RAM cap in MiB")
    ap.add_argument(
        "--runtime-overhead-gb",
        type=float,
        default=0.25,
        help="Runtime context overhead added to min_vram_gb passport (default: 0.25 GB)",
    )
    ap.add_argument(
        "--template-family",
        default="auto",
        choices=["auto", "qwen35", "qwen38", "chatml"],
        help="Chat template family (default: auto)",
    )
    ap.add_argument("--chat-template-file", default=None, help="Optional custom Jinja2 chat template file")
    ap.add_argument("--no-think", action="store_true", help="Disable thinking mode by default")
    ap.add_argument("--no-prefix-cache", action="store_true", help="Disable v15 prefix checkpointing")
    ap.add_argument(
        "--prefill-chunk",
        type=int,
        default=DEFAULT_PREFILL_CHUNK,
        help=f"Prefill chunk size for cancellable long-context eval (default: {DEFAULT_PREFILL_CHUNK})",
    )
    ap.add_argument(
        "--print-memory-passport",
        action="store_true",
        help="Load model/session, print exact JSON memory passport at --max-seq, and exit 0",
    )
    ap.add_argument("--quiet", action="store_true", help="Suppress per-request HTTP access logs")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    args.penalty_window = _parse_penalty_window(args.penalty_window)

    t0 = time.perf_counter()
    engine = CuckooEngineServer(args)
    load_s = time.perf_counter() - t0

    if args.print_memory_passport:
        print(json.dumps(engine.mem_passport, indent=2, ensure_ascii=False))
        engine.close()
        return 0

    mp = engine.mem_passport
    print(
        f"cuckoo-server v{SERVER_VERSION} ready in {load_s:.2f}s | "
        f"model={engine.alias} arch={mp['arch']} backend={mp['backend']} "
        f"layers={mp['gpu_layers']}/{mp['total_layers']} max_seq={mp['max_seq']} "
        f"kv={mp['kv_k_codec']}/{mp['kv_v_codec']} ({mp['kv_cache_gb']:.3f} GB vs "
        f"{mp['fp16_kv_reference_gb']:.3f} GB FP16, {mp['kv_compression_ratio_vs_fp16']:.2f}x) "
        f"min_vram={mp['min_vram_gb']:.2f} GB min_unified={mp['min_unified_gb']:.2f} GB "
        f"mtp={int(mp['mtp_active'])} prefix_cp={int(mp['prefix_checkpoint_enabled'])} "
        f"tok={engine.tokenizer.backend_name} template={engine.template_family}",
        flush=True,
    )

    httpd = CuckooHTTPServer((args.host, args.port), engine)
    shutdown_evt = threading.Event()

    def _handle_sig(signum: int, _frame: Any) -> None:
        if not shutdown_evt.is_set():
            shutdown_evt.set()
            threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        print(f"Listening on http://{args.host}:{args.port} (OpenAI base: /v1)", flush=True)
        httpd.serve_forever(poll_interval=0.25)
    finally:
        httpd.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
