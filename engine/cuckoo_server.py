#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cuckoo_server.py
================================================================================
Standalone local OpenAI-compatible and Ollama-compatible HTTP API server for
Cuckoo v1 / v1.1 (Qwen/Qwen3.5-9B, 4.45 GB .sph v3).

Connect Bionic, Open WebUI, Continue, Cherry Studio, LangChain, LM Studio
clients, or any OpenAI / Ollama client directly to the native zero-unpack
Cuckoo runtime:
  - NVIDIA CUDA v2 (default on CUDA): 4-bit Spherical TieredKV (`k4v4_s63`),
    fused Tensor-Core W4A16 Triton kernels, optional 123 MB MTP accelerator,
    and `--low-vram-6gb` mode fitting strictly <= 5.0 GiB VRAM (RTX 3050 6 GB,
    RTX 3060 / 4060 8 GB, etc.) up to 32K-64K context.
  - Apple Silicon Metal / MLX: zero-unpack Metal runtime + optional MTP.

Endpoints:
  GET  /health               -> health, VRAM / Triton diagnostics, and model info
  GET  /v1/models            -> OpenAI model list
  POST /v1/chat/completions  -> OpenAI chat completions (JSON and live SSE stream)
  GET  /api/tags             -> Ollama model list
  POST /api/chat             -> Ollama chat API (JSON and NDJSON stream)
  POST /api/generate         -> Ollama generate API (JSON and NDJSON stream)

Quickstart (6 GB VRAM GPU, e.g. RTX 3050 6 GB + Bionic / OpenAI API):
  python3 engine/cuckoo_server.py \\
    --sph ./weights/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \\
    --mtp-sph ./weights/Qwen35_9B_v31_MTP_S63_FP16.sph \\
    --tokenizer ./weights/tokenizer.json \\
    --low-vram-6gb --port 8000
================================================================================
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import importlib.util
import json
import os
import platform
import queue
import re
import select
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

# Reduce PyTorch CUDA allocator fragmentation on 6 GB / 8 GB VRAM GPUs
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = Path(__file__).resolve().parent


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader, f"Unable to load module: {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _extract_message_text(content: Any) -> str:
    """Extract plain text from OpenAI string or multipart list content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in ("text", "input_text", "output_text") or "text" in item:
                    parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return "" if content is None else str(content)


_QWEN35_TOOLS_INSTRUCTIONS = (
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


def _normalize_tool_choice(tool_choice: Any) -> tuple[str, str | None]:
    """Return `(mode, forced_fn_name)` where mode is 'none' | 'auto' | 'required' | 'function'."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        tc = tool_choice.strip().lower()
        if tc in ("none", "auto", "required"):
            return tc, None
        return "auto", None
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return "function", str(fn["name"])
        if tool_choice.get("name"):
            return "function", str(tool_choice["name"])
    return "auto", None


def _format_tool_arg_value(val: Any) -> str:
    if isinstance(val, (dict, list)):
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, bool):
        return "true" if val else "false"
    if val is None:
        return "null"
    return str(val)


def format_qwen35_messages(
    messages: list[dict[str, Any]],
    enable_thinking: bool = True,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> str:
    """
    Exact Qwen3.5 chat_template.jinja formatter supporting:
      - Official XML `# Tools` system injection (`<tools>...</tools>` + `<tool_call><function=...>`)
      - Multi-turn `assistant` history with `reasoning_content` (`last_query_index` rule) and `tool_calls`
      - Grouped `role == "tool"` `<tool_response>` turns inside `<|im_start|>user`
      - OpenAI multipart content blocks (`[{"type": "text", "text": "..."}]`) and full UTF-8
    """
    if not messages:
        return "<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")

    tc_mode, forced_fn = _normalize_tool_choice(tool_choice)
    active_tools: list[dict[str, Any]] = []
    if tools and isinstance(tools, list) and tc_mode != "none":
        active_tools = [t for t in tools if isinstance(t, dict)]
        if tc_mode == "function" and forced_fn:
            matched = [
                t for t in active_tools
                if ((t.get("function") or {}).get("name") == forced_fn) or (t.get("name") == forced_fn)
            ]
            if matched:
                active_tools = matched

    # Normalize optional leading developer role as system
    norm_msgs: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, dict):
            role = str(m.get("role", "user")).strip() or "user"
            if role == "developer":
                role = "system"
            norm_msgs.append({**m, "role": role})

    parts: list[str] = []
    first_is_sys = bool(norm_msgs and norm_msgs[0]["role"] == "system")
    first_sys_text = _extract_message_text(norm_msgs[0].get("content", "")).strip() if first_is_sys else ""

    if active_tools:
        parts.append("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>")
        for tool in active_tools:
            parts.append("\n" + json.dumps(tool, ensure_ascii=False))
        parts.append("\n</tools>")
        parts.append(_QWEN35_TOOLS_INSTRUCTIONS)
        if tc_mode == "function" and forced_fn:
            parts.append(f"\n\nYou MUST call the function `{forced_fn}` using the XML `<tool_call>` format above.")
        elif tc_mode == "required":
            parts.append("\n\nYou MUST call one of the provided functions using the XML `<tool_call>` format above.")
        if first_sys_text:
            parts.append("\n\n" + first_sys_text)
        parts.append("<|im_end|>\n")
    elif first_is_sys:
        parts.append(f"<|im_start|>system\n{first_sys_text}<|im_end|>\n")

    # Find last_query_index (last user turn that is not a raw <tool_response>)
    last_query_index = -1
    for idx in range(len(norm_msgs) - 1, -1, -1):
        m = norm_msgs[idx]
        if m["role"] == "user":
            c_trim = _extract_message_text(m.get("content", "")).strip()
            if not (c_trim.startswith("<tool_response>") and c_trim.endswith("</tool_response>")):
                last_query_index = idx
                break

    n_msgs = len(norm_msgs)
    for idx, msg in enumerate(norm_msgs):
        role = msg["role"]
        content = _extract_message_text(msg.get("content", "")).strip()

        if role == "system":
            if idx == 0:
                continue
            if content:
                parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            reasoning_content = ""
            if isinstance(msg.get("reasoning_content"), str):
                reasoning_content = msg["reasoning_content"]
            elif "</think>" in content:
                reasoning_content = content.split("</think>", 1)[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                content = content.split("</think>", 1)[-1].lstrip("\n")
            reasoning_content = reasoning_content.strip()

            if idx > last_query_index and last_query_index != -1:
                parts.append(f"<|im_start|>assistant\n<think>\n{reasoning_content}\n</think>\n\n{content}")
            else:
                parts.append(f"<|im_start|>assistant\n{content}")

            tcalls = msg.get("tool_calls")
            if isinstance(tcalls, list) and tcalls:
                for tc_i, tc in enumerate(tcalls):
                    if not isinstance(tc, dict):
                        continue
                    fn_obj = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    fn_name = str(fn_obj.get("name", "")).strip()
                    if not fn_name:
                        continue
                    if tc_i == 0:
                        prefix = "\n\n" if content.strip() else ""
                    else:
                        prefix = "\n"
                    parts.append(f"{prefix}<tool_call>\n<function={fn_name}>\n")
                    raw_args = fn_obj.get("arguments")
                    args_dict: dict[str, Any] = {}
                    if isinstance(raw_args, dict):
                        args_dict = raw_args
                    elif isinstance(raw_args, str) and raw_args.strip():
                        try:
                            parsed_a = json.loads(raw_args)
                            if isinstance(parsed_a, dict):
                                args_dict = parsed_a
                        except Exception:
                            pass
                    for ak, av in args_dict.items():
                        parts.append(f"<parameter={ak}>\n{_format_tool_arg_value(av)}\n</parameter>\n")
                    parts.append("</function>\n</tool_call>")
            parts.append("<|im_end|>\n")
        elif role == "tool":
            if idx == 0 or norm_msgs[idx - 1]["role"] != "tool":
                parts.append("<|im_start|>user")
            parts.append(f"\n<tool_response>\n{content}\n</tool_response>")
            if idx == n_msgs - 1 or norm_msgs[idx + 1]["role"] != "tool":
                parts.append("<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    parts.append("<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"))
    return "".join(parts)


def format_qwen35_prompt(prompt: str, system_prompt: str = "", enable_thinking: bool = True) -> str:
    msgs: list[dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        msgs.append({"role": "system", "content": system_prompt.strip()})
    msgs.append({"role": "user", "content": prompt.strip()})
    return format_qwen35_messages(msgs, enable_thinking=enable_thinking)


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FUNC_RE = re.compile(r"<function\s*=\s*([^>\s]+)\s*>(.*?)</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)


def _build_tool_schema_map(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Map function name -> JSON Schema `properties` dict."""
    smap: dict[str, dict[str, Any]] = {}
    if not isinstance(tools, list):
        return smap
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        params = fn.get("parameters")
        if isinstance(name, str) and name:
            props = params.get("properties") if isinstance(params, dict) else {}
            smap[name] = props if isinstance(props, dict) else {}
    return smap


def _extract_schema_types(prop_schema: dict[str, Any] | None) -> set[str]:
    if not isinstance(prop_schema, dict):
        return set()
    types: set[str] = set()
    t = prop_schema.get("type")
    if isinstance(t, str):
        types.add(t.lower())
    elif isinstance(t, list):
        types.update(str(x).lower() for x in t)
    for k in ("anyOf", "oneOf"):
        opts = prop_schema.get(k)
        if isinstance(opts, list):
            for o in opts:
                if isinstance(o, dict) and isinstance(o.get("type"), str):
                    types.add(o["type"].lower())
    return types


def _coerce_param_value(raw_val: str, prop_schema: dict[str, Any] | None) -> Any:
    """Coerce XML parameter string into exact JSON Schema type (int/float/bool/array/object/null/str)."""
    # Strip at most one leading and one trailing newline added by `<parameter=k>\nVAL\n</parameter>`
    val = raw_val
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]

    s = val.strip()
    types = _extract_schema_types(prop_schema)

    if "null" in types and s.lower() in ("null", "none", ""):
        return None
    if "boolean" in types:
        sl = s.lower()
        if sl in ("true", "1", "yes"):
            return True
        if sl in ("false", "0", "no"):
            return False
    if "integer" in types:
        try:
            return int(s)
        except ValueError:
            try:
                f = float(s)
                if f.is_integer():
                    return int(f)
            except ValueError:
                pass
    if "number" in types:
        try:
            f = float(s)
            return int(f) if (f.is_integer() and "." not in s and "e" not in s.lower()) else f
        except ValueError:
            pass
    if "array" in types or "object" in types:
        try:
            parsed = json.loads(s)
            if ("array" in types and isinstance(parsed, list)) or ("object" in types and isinstance(parsed, dict)):
                return parsed
        except Exception:
            pass
    if "string" in types:
        return val

    # Undeclared parameter fallback: parse explicit JSON containers/literals, preserve plain strings
    if not types and s:
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except Exception:
                return val
        if s.lower() == "true":
            return True
        if s.lower() == "false":
            return False
        if s.lower() == "null":
            return None
    return val


def parse_tool_calls(
    text: str,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Parse Qwen3.5 XML `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`
    AND fallback JSON `<tool_call>{"name": ..., "arguments": ...}</tool_call>` blocks.
    Returns `(cleaned_content, openai_tool_calls_list)`.
    """
    tc_mode, _ = _normalize_tool_choice(tool_choice)
    if tc_mode == "none" or "<tool_call>" not in text:
        return text.strip(), []

    schema_map = _build_tool_schema_map(tools)
    parsed_calls: list[dict[str, Any]] = []
    matched_spans: list[tuple[int, int]] = []

    for m in _TOOL_CALL_BLOCK_RE.finditer(text):
        inner = m.group(1).strip()
        block_calls: list[tuple[str, dict[str, Any]]] = []

        # 1. Native Qwen3.5 XML format
        xml_funcs = list(_XML_FUNC_RE.finditer(inner))
        if xml_funcs:
            for fm in xml_funcs:
                fn_name = fm.group(1).strip()
                fn_body = fm.group(2)
                props = schema_map.get(fn_name, {})
                args_dict: dict[str, Any] = {}
                for pm in _XML_PARAM_RE.finditer(fn_body):
                    p_key = pm.group(1).strip()
                    p_raw = pm.group(2)
                    args_dict[p_key] = _coerce_param_value(p_raw, props.get(p_key))
                block_calls.append((fn_name, args_dict))
        else:
            # 2. JSON fallback format: {"name": ..., "arguments": {...}}
            try:
                obj = json.loads(inner)
                objs = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
                for item in objs:
                    if not isinstance(item, dict) or not item.get("name"):
                        continue
                    fn_name = str(item["name"]).strip()
                    raw_a = item.get("arguments", {})
                    if isinstance(raw_a, str):
                        try:
                            raw_a = json.loads(raw_a)
                        except Exception:
                            raw_a = {}
                    args_dict = raw_a if isinstance(raw_a, dict) else {}
                    props = schema_map.get(fn_name, {})
                    typed_args: dict[str, Any] = {}
                    for ak, av in args_dict.items():
                        if isinstance(av, str) and ak in props:
                            typed_args[ak] = _coerce_param_value(av, props.get(ak))
                        else:
                            typed_args[ak] = av
                    block_calls.append((fn_name, typed_args))
            except Exception:
                pass

        if block_calls:
            matched_spans.append(m.span())
            for fn_name, args_dict in block_calls:
                parsed_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": json.dumps(args_dict, ensure_ascii=False),
                    },
                })

    if not parsed_calls:
        return text.strip(), []

    # Remove matched <tool_call>...</tool_call> spans from visible content
    out_parts: list[str] = []
    cur = 0
    for s0, s1 in matched_spans:
        if s0 > cur:
            out_parts.append(text[cur:s0])
        cur = s1
    if cur < len(text):
        out_parts.append(text[cur:])
    cleaned = "".join(out_parts).strip()
    return cleaned, parsed_calls


def _split_think(text: str) -> tuple[str, str]:
    """Split <think> reasoning from the final visible answer."""
    marker = "</think>"
    if marker in text:
        think_part, ans_part = text.split(marker, 1)
        think_part = think_part.replace("<think>", "").strip()
        return think_part, ans_part.strip()
    return "", text.strip()


def _normalize_stop(stop_val: Any) -> list[str]:
    if not stop_val:
        return []
    if isinstance(stop_val, str):
        return [stop_val] if stop_val else []
    if isinstance(stop_val, list):
        return [str(s) for s in stop_val if isinstance(s, str) and s]
    return []


class _LiveThinkSplitter:
    """
    Incremental parser that splits live token deltas into `(reasoning_delta, content_delta)`
    AND buffers `<tool_call>...</tool_call>` blocks when `parse_tools=True` so raw XML never
    leaks into `delta.content` before structured `delta.tool_calls` SSE emission.
    """

    _CLOSE = "</think>"
    _TC_OPEN = "<tool_call>"

    def __init__(self, enable_thinking: bool, include_thinking: bool, parse_tools: bool = False):
        self.enable_thinking = bool(enable_thinking)
        self.include_thinking = bool(include_thinking)
        self.parse_tools = bool(parse_tools)
        self.in_think = bool(enable_thinking)
        self.in_tool_call = False
        self.buf = ""
        self.tool_raw_buf = ""
        self._opened_emitted = False

    def _feed_answer(self, txt: str) -> list[tuple[str, str]]:
        if not txt:
            return []
        if not self.parse_tools:
            return [("", txt)]
        if self.in_tool_call:
            self.tool_raw_buf += txt
            return []
        self.buf += txt
        idx = self.buf.find(self._TC_OPEN)
        if idx != -1:
            before = self.buf[:idx].rstrip()
            self.tool_raw_buf = self.buf[idx:]
            self.buf = ""
            self.in_tool_call = True
            return [("", before)] if before else []
        keep = len(self._TC_OPEN) - 1
        if len(self.buf) > keep:
            emit = self.buf[:-keep]
            self.buf = self.buf[-keep:]
            return [("", emit)]
        return []

    def feed(self, delta: str) -> list[tuple[str, str]]:
        """Return list of `(reasoning_chunk, content_chunk)` pairs ready to stream."""
        if not delta:
            return []
        if not self.in_think:
            return self._feed_answer(delta)

        self.buf += delta
        out: list[tuple[str, str]] = []
        idx = self.buf.find(self._CLOSE)
        if idx != -1:
            r_part = self.buf[:idx]
            a_part = self.buf[idx + len(self._CLOSE):].lstrip("\n")
            self.buf = ""
            self.in_think = False
            if r_part:
                if self.include_thinking:
                    prefix = "<think>\n" if not self._opened_emitted else ""
                    self._opened_emitted = True
                    out.append((r_part, f"{prefix}{r_part}\n</think>\n\n"))
                else:
                    out.append((r_part, ""))
            elif self.include_thinking and self._opened_emitted:
                out.append(("", "\n</think>\n\n"))
            if a_part:
                out.extend(self._feed_answer(a_part))
            return out

        # Hold back up to len("</think>") - 1 chars in case marker splits across token boundaries
        keep = len(self._CLOSE) - 1
        if len(self.buf) > keep:
            emit = self.buf[:-keep]
            self.buf = self.buf[-keep:]
            if self.include_thinking:
                prefix = "<think>\n" if not self._opened_emitted else ""
                self._opened_emitted = True
                out.append((emit, f"{prefix}{emit}"))
            else:
                out.append((emit, ""))
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        rem = self.buf
        self.buf = ""
        if self.in_think:
            if self.include_thinking:
                prefix = "<think>\n" if not self._opened_emitted else ""
                self._opened_emitted = True
                return [(rem, f"{prefix}{rem}")]
            return [(rem, "")]
        if self.in_tool_call:
            self.tool_raw_buf += rem
            return []
        return [("", rem)]


def _print_cuda_diagnostics(
    low_vram_6gb: bool,
    kv_mode: str,
    max_context: int,
    lm_head_cpu: str,
    engine: Any | None = None,
) -> dict[str, Any]:
    """Print clear startup hardware / VRAM / Triton diagnostics and Windows WSL2 guidance."""
    diag: dict[str, Any] = {
        "platform": sys.platform,
        "cuda_available": False,
        "gpu_name": None,
        "sm": None,
        "vram_total_gib": 0.0,
        "vram_free_gib": 0.0,
        "triton_available": False,
        "low_vram_6gb": bool(low_vram_6gb),
        "kv_mode": kv_mode,
        "max_context": int(max_context),
        "lm_head_on_cpu": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            props = torch.cuda.get_device_properties(dev)
            free_b, tot_b = torch.cuda.mem_get_info(dev)
            cap = torch.cuda.get_device_capability(dev)
            diag["cuda_available"] = True
            diag["gpu_name"] = props.name
            diag["sm"] = f"sm_{cap[0]}{cap[1]}"
            diag["vram_total_gib"] = round(tot_b / (1024**3), 2)
            diag["vram_free_gib"] = round(free_b / (1024**3), 2)
    except Exception:
        pass

    try:
        import triton  # noqa: F401
        diag["triton_available"] = True
    except Exception:
        diag["triton_available"] = False

    if engine is not None:
        diag["low_vram_6gb"] = bool(getattr(engine, "low_vram_6gb", low_vram_6gb))
        diag["lm_head_on_cpu"] = bool(getattr(engine, "lm_head_on_cpu", False))
        diag["triton_available"] = bool(getattr(engine, "has_triton", diag["triton_available"]))
        diag["embed_on_cpu"] = bool(getattr(engine, "embed_on_cpu", True))
        diag["prefill_chunk"] = int(getattr(engine, "prefill_chunk", 256))

    print(
        f"[CUCKOO-DIAG] GPU={diag['gpu_name']} ({diag['sm']}) | "
        f"VRAM free={diag['vram_free_gib']:.2f}/{diag['vram_total_gib']:.2f} GiB | "
        f"Triton={'ON' if diag['triton_available'] else 'OFF'} | "
        f"low_vram_6gb={diag['low_vram_6gb']} | kv={kv_mode} | max_ctx={max_context} | "
        f"lm_head={'pinned-CPU' if diag['lm_head_on_cpu'] else ('GPU' if diag['lm_head_on_cpu'] is False else lm_head_cpu)}",
        flush=True,
    )
    if sys.platform == "win32" and diag["cuda_available"] and not diag["triton_available"]:
        print(
            "[CUCKOO-TIP] Running on native Windows without Triton: Cuckoo works in safe PyTorch fallback mode,\n"
            "             but running inside WSL2 (Ubuntu) with Triton enables fused W4A16 Tensor-Core kernels\n"
            "             and 4-bit Spherical TieredKV attention for ~2x-3x higher decode speed and lower VRAM.",
            flush=True,
        )
    return diag


class CuckooRuntimeBridge:
    """Runs engine initialization and all GPU inference on one dedicated worker thread (required by Metal/MLX streams and CUDA contexts)."""

    def __init__(
        self,
        sph_path: Path,
        tokenizer_path: Path,
        backend: str = "auto",
        mtp_sph_path: Path | None = None,
        draft_steps: int = 1,
        max_context: int = 32768,
        model_id: str = "cuckoo-v1",
        low_vram_6gb: bool | None = None,
        kv_mode: str = "k4v4_s63",
        lm_head_cpu: str = "auto",
        prefill_chunk: int | None = None,
    ):
        self.model_id = model_id
        self.draft_steps = int(draft_steps)
        self.max_context = int(max_context)
        self.kv_mode = str(kv_mode)
        self.low_vram_6gb_req = low_vram_6gb
        self.lm_head_cpu_req = str(lm_head_cpu)
        self.prefill_chunk = prefill_chunk
        self._jobs: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._init_err: BaseException | None = None
        self.eng_mod = None
        self.engine = None
        self.spec = None
        self.backend = backend
        self.diag: dict[str, Any] = {}

        def _worker() -> None:
            try:
                bk = backend
                if bk == "cuda":
                    bk = "cuda_v2"
                if bk == "auto":
                    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
                        try:
                            import mlx.core  # noqa: F401
                            bk = "metal"
                        except Exception:
                            bk = "cuda_v2"
                    else:
                        bk = "cuda_v2"
                self.backend = bk

                if bk == "metal":
                    self.eng_mod = _load_mod(HERE / "cuckoo_engine.py", "cuckoo_server_eng")
                    self.engine = self.eng_mod.Sph15MetalTurboEngine(
                        sph_path, tokenizer_path, codec_py=HERE / "sph3_codec_runtime.py"
                    )
                    if mtp_sph_path is not None:
                        mtp_mod = _load_mod(HERE / "cuckoo_mtp_speculative.py", "cuckoo_server_mtp")
                        self.spec = mtp_mod.MtpSph15MetalSpecEngine(self.engine, mtp_sph_path)
                    self.diag = {
                        "platform": sys.platform,
                        "backend": "metal",
                        "mtp_enabled": self.spec is not None,
                        "max_context": self.max_context,
                    }
                elif bk == "cuda_v2":
                    cuda_v2_py = HERE / "cuda_v2" / "04_sph3_universal_cuda_engine.py"
                    assert cuda_v2_py.exists(), f"Missing CUDA v2 engine: {cuda_v2_py}"
                    self.eng_mod = _load_mod(cuda_v2_py, "cuckoo_cuda_v2_eng")
                    self.engine = self.eng_mod.UniversalSph3CUDAEngine(
                        sph_path=sph_path,
                        tokenizer_path=tokenizer_path,
                        max_pos_cache=self.max_context,
                        mtp_path=mtp_sph_path,
                        low_vram_6gb=self.low_vram_6gb_req,
                        embed_on_cpu=True if self.low_vram_6gb_req else None,
                        lm_head_on_cpu=self.lm_head_cpu_req,
                        prefill_chunk=self.prefill_chunk,
                        fuse_weights=True,
                    )
                    self.diag = _print_cuda_diagnostics(
                        low_vram_6gb=bool(self.engine.low_vram_6gb),
                        kv_mode=self.kv_mode,
                        max_context=self.max_context,
                        lm_head_cpu=self.lm_head_cpu_req,
                        engine=self.engine,
                    )
                else:
                    self.eng_mod = _load_mod(HERE / "cuckoo_engine.py", "cuckoo_server_eng")
                    self.engine = self.eng_mod.CuSph15TurboEngine(
                        sph_path,
                        tokenizer_path,
                        codec_py=HERE / "sph3_codec_runtime.py",
                        max_pos_cache=self.max_context,
                    )
                    self.diag = _print_cuda_diagnostics(
                        low_vram_6gb=False,
                        kv_mode="dense",
                        max_context=self.max_context,
                        lm_head_cpu="off",
                    )
            except BaseException as exc:
                self._init_err = exc
                self._ready.set()
                return
            self._ready.set()

            while True:
                item = self._jobs.get()
                if item is None:
                    break
                kwargs, res_box, done_ev = item
                cancel_ev = kwargs.get("cancel_event")
                if cancel_ev is not None and cancel_ev.is_set():
                    res_box["err"] = InterruptedError("Request cancelled before start.")
                    done_ev.set()
                    continue
                try:
                    res_box["out"] = self._generate_on_gpu(**kwargs)
                except BaseException as exc:
                    res_box["err"] = exc
                    # Clean GPU/Metal allocator on OOM / cancellation so subsequent requests stay healthy
                    gc.collect()
                    if self.backend == "metal":
                        try:
                            import mlx.core as mx
                            mx.clear_cache()
                        except Exception:
                            pass
                    else:
                        try:
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                finally:
                    done_ev.set()

        self._thread = threading.Thread(target=_worker, name="cuckoo-gpu-worker", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_err is not None:
            raise self._init_err

    @property
    def mtp_enabled(self) -> bool:
        if self.backend == "metal":
            return self.spec is not None
        if self.backend == "cuda_v2":
            return getattr(self.engine, "mtp", None) is not None
        return False

    def format_messages(
        self,
        messages: list[dict[str, Any]],
        enable_thinking: bool = True,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> str:
        return format_qwen35_messages(messages, enable_thinking=enable_thinking, tools=tools, tool_choice=tool_choice)

    def format_prompt(self, prompt: str, enable_thinking: bool = True) -> str:
        return format_qwen35_prompt(prompt, enable_thinking=enable_thinking)

    def _generate_on_gpu(
        self,
        prompt_formatted: str,
        max_tokens: int,
        temperature: float,
        presence_penalty: float,
        top_p: float,
        top_k: int,
        seed: int,
        stop: list[str] | None = None,
        on_token: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if self.backend == "cuda_v2":
            return self.engine.generate_b1(
                prompt_formatted=prompt_formatted,
                max_new_tokens=max_tokens,
                max_total_len=self.max_context,
                kv_mode=self.kv_mode,
                use_mtp=self.mtp_enabled,
                mtp_k=self.draft_steps,
                temperature=temperature,
                presence_penalty=presence_penalty,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                stop=stop,
                on_token=on_token,
                cancel_event=cancel_event,
            )
        if self.backend == "metal":
            if self.spec is not None:
                return self.spec.generate_b1_speculative_k(
                    prompt_formatted,
                    draft_steps=self.draft_steps,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=presence_penalty,
                    seed=seed,
                    stop=stop,
                    on_token=on_token,
                    cancel_event=cancel_event,
                )
            return self.engine.generate_batch(
                [prompt_formatted],
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=presence_penalty,
                seed=seed,
                stop=stop,
                on_token=on_token,
                cancel_event=cancel_event,
            )[0]

        out = self.engine.generate_b1_cudagraph(
            prompt_formatted,
            max_new_tokens=max_tokens,
            kv_window=max(4096, max_tokens + 2048),
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=seed,
        )
        if on_token is not None and out.get("text"):
            on_token(out["text"])
        return out

    def generate(
        self,
        prompt_formatted: str,
        max_tokens: int = 4096,
        temperature: float = 0.60,
        presence_penalty: float = 0.75,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
        stop: list[str] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        res_box: dict[str, Any] = {}
        done_ev = threading.Event()
        self._jobs.put((
            {
                "prompt_formatted": prompt_formatted,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "presence_penalty": presence_penalty,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "stop": stop,
                "on_token": on_token,
            },
            res_box,
            done_ev,
        ))
        done_ev.wait()
        if "err" in res_box:
            raise res_box["err"]
        return res_box["out"]

    def start_generate_async(
        self,
        prompt_formatted: str,
        max_tokens: int = 4096,
        temperature: float = 0.60,
        presence_penalty: float = 0.75,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
        stop: list[str] | None = None,
        on_token: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, Any], threading.Event]:
        res_box: dict[str, Any] = {}
        done_ev = threading.Event()
        self._jobs.put((
            {
                "prompt_formatted": prompt_formatted,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "presence_penalty": presence_penalty,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "stop": stop,
                "on_token": on_token,
                "cancel_event": cancel_event,
            },
            res_box,
            done_ev,
        ))
        return res_box, done_ev


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


_MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB cap (comfortably fits 64K-262K prompts)


def _coalesce_num(req: dict[str, Any], opts: dict[str, Any], key: str, default: float) -> float:
    v = req.get(key)
    if v is None:
        v = opts.get(key)
    return float(default if v is None else v)


def _coalesce_int(req: dict[str, Any], opts: dict[str, Any], key: str, default: int) -> int:
    v = req.get(key)
    if v is None:
        v = opts.get(key)
    return int(default if v is None else v)


def _apply_response_format_messages(messages: list[dict[str, Any]], rf: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Inject concise JSON output rules when OpenAI response_format is json_object/json_schema."""
    if not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema"):
        return messages
    hint = "\n\nRespond ONLY with valid JSON (no markdown code fences, no extra prose)."
    if rf.get("type") == "json_schema":
        js = rf.get("json_schema") if isinstance(rf.get("json_schema"), dict) else {}
        schema = js.get("schema") if isinstance(js.get("schema"), dict) else None
        if schema is not None:
            schema_txt = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
            if len(schema_txt) <= 4096:
                hint = f"{hint}\nJSON Schema: {schema_txt}"
    out = [dict(m) if isinstance(m, dict) else m for m in messages]
    if out and isinstance(out[0], dict) and out[0].get("role") in ("system", "developer"):
        sys_txt = _extract_message_text(out[0].get("content", ""))
        if "Respond ONLY with valid JSON" not in sys_txt:
            out[0]["content"] = (sys_txt + hint).strip()
    else:
        out.insert(0, {"role": "system", "content": hint.strip()})
    return out


def _strip_json_markdown_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return text


def _is_utility_short_title_request(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> bool:
    """Detect background session-title generation requests (e.g. Goose or Dictator) that stall GPU if run on the model."""
    if tools:
        return False
    if not messages or not isinstance(messages[0], dict):
        return False
    if messages[0].get("role") not in ("system", "developer"):
        return False
    sys_txt = _extract_message_text(messages[0].get("content", "")).lstrip().lower()
    return (
        sys_txt.startswith("generate a short title")
        or sys_txt.startswith("generate a concise, 3-5 word title")
        or sys_txt.startswith("create a concise title")
        or sys_txt.startswith("you name chats in a telegram assistant's chat list")
    )


def _fast_sidebar_title_from_messages(messages: list[dict[str, Any]]) -> str:
    """Derive a clean 3-4 word sidebar title in <1 ms so background title calls never stall the GPU."""
    raw = _extract_message_text(messages[-1].get("content", "")) if messages and isinstance(messages[-1], dict) else ""
    body = raw
    for sep in ("---END HINTS---", "Messages:", "Conversation:", "User's first message:"):
        if sep in body:
            body = body.split(sep, 1)[-1]
    lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("<")]
    text = lines[-1] if lines else "Chat Session"
    for prefix in ("user:", "assistant:", "system:"):
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip()
    words = re.findall(r"[0-9A-Za-zА-Яа-яЁё_-]+", text)
    if not words:
        return "Chat Session"
    picked = words[:4]
    title = " ".join(picked)
    return title[0].upper() + title[1:] if title else "Chat Session"


def _make_handler(
    bridge: CuckooRuntimeBridge,
    default_max_tokens: int,
    include_thinking: bool,
    default_enable_thinking: bool = True,
    fast_title: bool = True,
    log_requests_path: Path | None = None,
):
    _log_lock = threading.Lock()

    def _log_req_event(rec: dict[str, Any]) -> None:
        if log_requests_path is None:
            return
        try:
            log_requests_path.parent.mkdir(parents=True, exist_ok=True)
            with _log_lock, log_requests_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            ts = dt.datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] {self.address_string()} {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                buf = bytearray()
                while True:
                    sz_line = self.rfile.readline()
                    if not sz_line:
                        break
                    chunk_sz = int(sz_line.strip().split(b";", 1)[0], 16)
                    if chunk_sz == 0:
                        self.rfile.readline()
                        break
                    if len(buf) + chunk_sz > _MAX_REQUEST_BODY_BYTES:
                        raise ValueError("Request body exceeds 32 MiB limit.")
                    buf.extend(self.rfile.read(chunk_sz))
                    self.rfile.readline()
                body = bytes(buf) if buf else b"{}"
            else:
                n = int(self.headers.get("Content-Length", "0") or "0")
                if n > _MAX_REQUEST_BODY_BYTES:
                    raise ValueError("Request body exceeds 32 MiB limit.")
                body = self.rfile.read(n) if n > 0 else b"{}"
            parsed = json.loads(body.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON root must be an object.")
            return parsed

        def _write_sse(self, payload: dict[str, Any] | str) -> None:
            if isinstance(payload, str):
                chunk = f"data: {payload}\n\n".encode("utf-8")
            else:
                chunk = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def _client_disconnected(self) -> bool:
            """Non-blocking TCP EOF probe so client Stop/cancel aborts GPU work even during prefill."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0.0)
                if r:
                    peek = self.connection.recv(1, socket.MSG_PEEK)
                    if peek == b"":
                        return True
            except Exception:
                return True
            return False

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            now = int(time.time())
            if path in ("/", "/health"):
                self._send_json(200, {
                    "status": "ok",
                    "model": bridge.model_id,
                    "backend": bridge.backend,
                    "mtp_enabled": bridge.mtp_enabled,
                    "kv_mode": bridge.kv_mode,
                    "max_context": bridge.max_context,
                    "diagnostics": bridge.diag,
                    "unified_profile": {"temperature": 0.6, "presence_penalty": 0.75, "top_p": 0.95, "top_k": 20},
                })
                return
            if path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": bridge.model_id,
                        "object": "model",
                        "created": now,
                        "owned_by": "Nondual-Observer",
                        "context_length": int(bridge.max_context),
                        "max_model_len": int(bridge.max_context),
                        "max_context_length": int(bridge.max_context),
                    }],
                })
                return
            if path == "/props":
                self._send_json(200, {
                    "default_generation_settings": {
                        "n_ctx": int(bridge.max_context),
                    },
                    "total_slots": 1,
                    "model_alias": bridge.model_id,
                })
                return
            if path == "/api/tags":
                self._send_json(200, {
                    "models": [{
                        "name": f"{bridge.model_id}:latest",
                        "model": f"{bridge.model_id}:latest",
                        "modified_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "size": 4782276416,
                        "details": {
                            "format": "sph3",
                            "family": "qwen3.5",
                            "parameter_size": "8.95B",
                            "quantization_level": "S63_FP16_4BIT",
                        },
                    }],
                })
                return
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                req = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            if path in ("/v1/chat/completions", "/chat/completions"):
                self._handle_openai_chat(req)
                return
            if path == "/api/chat":
                self._handle_ollama_chat(req)
                return
            if path == "/api/generate":
                self._handle_ollama_generate(req)
                return
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def _extract_params(self, req: dict[str, Any]) -> dict[str, Any]:
            opts = req.get("options") if isinstance(req.get("options"), dict) else {}
            raw_max = req.get("max_tokens")
            if raw_max is None:
                raw_max = req.get("max_completion_tokens")
            if raw_max is None:
                raw_max = opts.get("num_predict")
            max_tok = int(default_max_tokens if raw_max is None else raw_max)
            temp = max(0.0, _coalesce_num(req, opts, "temperature", 0.60))
            pp = _coalesce_num(req, opts, "presence_penalty", 0.75)
            top_p = min(1.0, max(1e-6, _coalesce_num(req, opts, "top_p", 0.95)))
            top_k = max(0, _coalesce_int(req, opts, "top_k", 20))
            seed = _coalesce_int(req, opts, "seed", 42)
            msgs_raw = req.get("messages") if isinstance(req.get("messages"), list) else []
            tools_raw = req.get("tools") if isinstance(req.get("tools"), list) else None
            is_util_req = _is_utility_short_title_request(msgs_raw, tools_raw)
            rf_raw = req.get("response_format")
            rf_obj = rf_raw if isinstance(rf_raw, dict) and rf_raw.get("type") in ("json_object", "json_schema") else None
            et_val = req.get("enable_thinking")
            if et_val is not None:
                enable_thinking = bool(et_val)
            else:
                re_val = str(req.get("reasoning_effort", "")).strip().lower()
                if rf_obj is not None:
                    # Structured JSON extraction/memory jobs stall if wrapped in multi-thousand-token <think> traces
                    enable_thinking = False
                elif re_val in ("none", "off", "disabled", "false", "0"):
                    enable_thinking = False
                elif re_val in ("low", "medium", "high", "xhigh"):
                    enable_thinking = True
                else:
                    enable_thinking = bool(default_enable_thinking)
                # Prevent background title-generation calls from spending 2K thinking tokens ahead of user turns
                if is_util_req:
                    enable_thinking = False
                    if raw_max is None:
                        max_tok = min(max_tok, 64)
            stop = _normalize_stop(req.get("stop") if req.get("stop") is not None else opts.get("stop"))
            stream_opts = req.get("stream_options") if isinstance(req.get("stream_options"), dict) else {}
            return {
                "max_tokens": max(1, max_tok),
                "temperature": temp,
                "presence_penalty": pp,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "enable_thinking": enable_thinking,
                "is_utility": is_util_req,
                "response_format": rf_obj,
                "stop": stop,
                "include_usage": bool(stream_opts.get("include_usage", False)),
            }

        def _handle_openai_chat(self, req: dict[str, Any]) -> None:
            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "'messages' must be a non-empty list.", "type": "invalid_request_error"}})
                return
            tools = req.get("tools") if isinstance(req.get("tools"), list) else None
            tool_choice = req.get("tool_choice")
            tc_mode, _ = _normalize_tool_choice(tool_choice)
            parse_tools = bool(tools and tc_mode != "none")
            p = self._extract_params(req)
            fmt_messages = _apply_response_format_messages(messages, p.get("response_format"))
            prompt_fmt = bridge.format_messages(
                fmt_messages, enable_thinking=p["enable_thinking"], tools=tools, tool_choice=tool_choice
            )
            prompt_tokens = len(bridge.engine.tok.encode(prompt_fmt, add_special_tokens=False).ids)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            model_name = str(req.get("model") or bridge.model_id)
            t_req_start = time.perf_counter()
            if log_requests_path is not None:
                _log_req_event({
                    "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "event": "request",
                    "cid": cid,
                    "keys": sorted(req.keys()),
                    "model": model_name,
                    "stream": bool(req.get("stream")),
                    "stream_options": req.get("stream_options"),
                    "max_tokens": req.get("max_tokens"),
                    "max_completion_tokens": req.get("max_completion_tokens"),
                    "temperature": req.get("temperature"),
                    "tool_choice": tool_choice,
                    "parallel_tool_calls": req.get("parallel_tool_calls"),
                    "n_tools": len(tools) if tools else 0,
                    "tool_names": [((t.get("function") or {}).get("name") or t.get("name")) for t in (tools or []) if isinstance(t, dict)],
                    "n_messages": len(messages),
                    "roles": [m.get("role") for m in messages if isinstance(m, dict)],
                    "is_utility": bool(p.get("is_utility", False)),
                    "prompt_tokens": prompt_tokens,
                    "first_sys_preview": _extract_message_text(messages[0].get("content", ""))[:120] if messages and isinstance(messages[0], dict) else "",
                })

            if fast_title and p.get("is_utility"):
                quick_title = _fast_sidebar_title_from_messages(messages)
                if req.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self._write_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": quick_title}, "finish_reason": None}],
                    })
                    self._write_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    })
                    if p["include_usage"]:
                        self._write_sse({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                            "choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 4, "total_tokens": prompt_tokens + 4},
                        })
                    self._write_sse("[DONE]")
                    return
                self._send_json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": quick_title}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 4, "total_tokens": prompt_tokens + 4},
                    "cuckoo_stats": {"fast_title": True},
                })
                return

            if req.get("stream"):
                tok_q: queue.Queue[str | None] = queue.Queue()
                cancel_ev = threading.Event()

                def _on_tok(delta: str) -> None:
                    if delta and not cancel_ev.is_set():
                        tok_q.put(delta)

                res_box, done_ev = bridge.start_generate_async(
                    prompt_fmt,
                    max_tokens=p["max_tokens"],
                    temperature=p["temperature"],
                    presence_penalty=p["presence_penalty"],
                    top_p=p["top_p"],
                    top_k=p["top_k"],
                    seed=p["seed"],
                    stop=p["stop"],
                    on_token=_on_tok,
                    cancel_event=cancel_ev,
                )

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close")
                self.end_headers()

                # Initial role chunk (standard OpenAI SSE convention)
                self._write_sse({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                })

                splitter = _LiveThinkSplitter(p["enable_thinking"], include_thinking, parse_tools=parse_tools)

                def _emit_pairs(pairs: list[tuple[str, str]]) -> None:
                    for r_txt, c_txt in pairs:
                        delta_obj: dict[str, Any] = {}
                        if c_txt:
                            delta_obj["content"] = c_txt
                        if r_txt:
                            delta_obj["reasoning_content"] = r_txt
                        if delta_obj:
                            self._write_sse({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                            })

                try:
                    while True:
                        if self._client_disconnected():
                            cancel_ev.set()
                            return
                        try:
                            piece = tok_q.get(timeout=0.05)
                            if piece:
                                _emit_pairs(splitter.feed(piece))
                        except queue.Empty:
                            if done_ev.is_set() and tok_q.empty():
                                break
                    # Drain any remaining queued pieces + flush splitter buffer
                    while not tok_q.empty():
                        piece = tok_q.get_nowait()
                        if piece:
                            _emit_pairs(splitter.feed(piece))
                    _emit_pairs(splitter.flush())

                    if "err" in res_box:
                        self._write_sse({"error": {"message": str(res_box["err"]), "type": "server_error"}})
                        self._write_sse("[DONE]")
                        return

                    out = res_box["out"]
                    finish = out.get("stop_reason") or ("stop" if out.get("hit_eos", True) else "length")

                    parsed_calls: list[dict[str, Any]] = []
                    if parse_tools and splitter.tool_raw_buf:
                        rem_text, parsed_calls = parse_tool_calls(splitter.tool_raw_buf, tools=tools, tool_choice=tool_choice)
                        if parsed_calls:
                            if rem_text:
                                _emit_pairs([("", rem_text)])
                            for tc_idx, tc_item in enumerate(parsed_calls):
                                self._write_sse({
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": tc_idx,
                                                "id": tc_item["id"],
                                                "type": "function",
                                                "function": {
                                                    "name": tc_item["function"]["name"],
                                                    "arguments": tc_item["function"]["arguments"],
                                                },
                                            }]
                                        },
                                        "finish_reason": None,
                                    }],
                                })
                            finish = "tool_calls"
                        else:
                            # Unparsed malformed <tool_call>: emit as plain text so nothing is lost
                            _emit_pairs([("", splitter.tool_raw_buf)])

                    self._write_sse({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    })
                    if p["include_usage"]:
                        comp_toks = int(out["total_tokens"])
                        self._write_sse({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": comp_toks,
                                "total_tokens": prompt_tokens + comp_toks,
                            },
                        })
                    self._write_sse("[DONE]")
                    if log_requests_path is not None:
                        _log_req_event({
                            "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                            "event": "response_stream",
                            "cid": cid,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": int(out.get("total_tokens", 0)),
                            "prefill_s": round(float(out.get("prefill_s", 0.0)), 3),
                            "decode_s": round(float(out.get("decode_s", 0.0)), 3),
                            "decode_tok_s": round(float(out.get("decode_tok_s", 0.0)), 2),
                            "elapsed_s": round(time.perf_counter() - t_req_start, 3),
                            "finish_reason": finish,
                            "n_tool_calls": len(parsed_calls),
                            "tool_calls_names": [tc["function"]["name"] for tc in parsed_calls],
                            "closed_think": bool(out.get("closed_think", False)),
                            "prefix_cache_hit": bool(out.get("prefix_cache_hit", False)),
                        })
                except (BrokenPipeError, ConnectionResetError, OSError):
                    cancel_ev.set()
                finally:
                    if not done_ev.is_set():
                        cancel_ev.set()
                return

            cancel_ev = threading.Event()
            res_box, done_ev = bridge.start_generate_async(
                prompt_fmt,
                max_tokens=p["max_tokens"],
                temperature=p["temperature"],
                presence_penalty=p["presence_penalty"],
                top_p=p["top_p"],
                top_k=p["top_k"],
                seed=p["seed"],
                stop=p["stop"],
                cancel_event=cancel_ev,
            )
            while not done_ev.wait(timeout=0.05):
                if self._client_disconnected():
                    cancel_ev.set()
                    done_ev.wait(timeout=1.0)
                    return
            if "err" in res_box:
                self._send_json(500, {"error": {"message": str(res_box["err"]), "type": "server_error"}})
                return
            out = res_box["out"]

            reasoning, answer = _split_think(out["text"])
            parsed_calls: list[dict[str, Any]] = []
            if parse_tools:
                answer, parsed_calls = parse_tool_calls(answer, tools=tools, tool_choice=tool_choice)
            elif p.get("response_format") is not None:
                answer = _strip_json_markdown_fence(answer)

            if parsed_calls:
                visible: str | None = (
                    (f"<think>\n{reasoning}\n</think>\n\n{answer}".strip() if (include_thinking and reasoning) else (answer or None))
                )
                finish = "tool_calls"
            else:
                visible = f"<think>\n{reasoning}\n</think>\n\n{answer}" if (include_thinking and reasoning) else answer
                finish = out.get("stop_reason") or ("stop" if out.get("hit_eos", True) else "length")

            msg_obj: dict[str, Any] = {
                "role": "assistant",
                "content": visible,
                "reasoning_content": reasoning,
            }
            if parsed_calls:
                msg_obj["tool_calls"] = parsed_calls

            comp_toks = int(out["total_tokens"])
            if log_requests_path is not None:
                _log_req_event({
                    "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "event": "response_sync",
                    "cid": cid,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_toks,
                    "prefill_s": round(float(out.get("prefill_s", 0.0)), 3),
                    "decode_s": round(float(out.get("decode_s", 0.0)), 3),
                    "decode_tok_s": round(float(out.get("decode_tok_s", 0.0)), 2),
                    "elapsed_s": round(time.perf_counter() - t_req_start, 3),
                    "finish_reason": finish,
                    "n_tool_calls": len(parsed_calls),
                    "tool_calls_names": [tc["function"]["name"] for tc in parsed_calls],
                    "closed_think": bool(out.get("closed_think", False)),
                })
            self._send_json(200, {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": finish,
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_tokens + comp_toks,
                },
                "cuckoo_stats": {
                    "decode_tok_s": round(float(out.get("decode_tok_s", 0.0)), 2),
                    "prefill_s": round(float(out.get("prefill_s", 0.0)), 3),
                    "closed_think": bool(out.get("closed_think", False)),
                    "mtp_enabled": bool(out.get("mtp_enabled", bridge.mtp_enabled)),
                    "kv_mode": out.get("kv_mode", bridge.kv_mode),
                },
            })

        def _handle_ollama_chat(self, req: dict[str, Any]) -> None:
            messages = req.get("messages") or []
            p = self._extract_params(req)
            prompt_fmt = bridge.format_messages(messages, enable_thinking=p["enable_thinking"])
            try:
                out = bridge.generate(
                    prompt_fmt,
                    max_tokens=p["max_tokens"],
                    temperature=p["temperature"],
                    presence_penalty=p["presence_penalty"],
                    top_p=p["top_p"],
                    top_k=p["top_k"],
                    seed=p["seed"],
                    stop=p["stop"],
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
                return
            reasoning, answer = _split_think(out["text"])
            visible = f"<think>\n{reasoning}\n</think>\n\n{answer}" if (include_thinking and reasoning) else answer
            payload = {
                "model": req.get("model") or bridge.model_id,
                "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "message": {"role": "assistant", "content": visible, "thinking": reasoning},
                "done": True,
                "eval_count": int(out["total_tokens"]),
                "eval_duration": int(float(out.get("decode_s", 0.0)) * 1e9),
            }
            if req.get("stream", True):
                raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(200, payload)

        def _handle_ollama_generate(self, req: dict[str, Any]) -> None:
            prompt = str(req.get("prompt", ""))
            p = self._extract_params(req)
            prompt_fmt = bridge.format_prompt(prompt, enable_thinking=p["enable_thinking"])
            try:
                out = bridge.generate(
                    prompt_fmt,
                    max_tokens=p["max_tokens"],
                    temperature=p["temperature"],
                    presence_penalty=p["presence_penalty"],
                    top_p=p["top_p"],
                    top_k=p["top_k"],
                    seed=p["seed"],
                    stop=p["stop"],
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
                return
            reasoning, answer = _split_think(out["text"])
            visible = f"<think>\n{reasoning}\n</think>\n\n{answer}" if (include_thinking and reasoning) else answer
            payload = {
                "model": req.get("model") or bridge.model_id,
                "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "response": visible,
                "thinking": reasoning,
                "done": True,
                "eval_count": int(out["total_tokens"]),
                "eval_duration": int(float(out.get("decode_s", 0.0)) * 1e9),
            }
            if req.get("stream", True):
                raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(200, payload)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Cuckoo v1.1 Local OpenAI & Ollama-Compatible API Server (6 GB+ VRAM CUDA & Apple Metal)")
    ap.add_argument("--sph", type=Path, required=True, help="Path to Cuckoo v1 .sph file")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to Qwen3.5-9B tokenizer.json")
    ap.add_argument("--mtp-sph", type=Path, default=None, help="Optional path to 123 MB MTP .sph (CUDA v2 and Apple Metal)")
    ap.add_argument("--draft-steps", type=int, choices=[1, 2, 3, 4], default=1, help="MTP speculative draft steps K (default: 1)")
    ap.add_argument("--backend", choices=["auto", "metal", "cuda_v2", "cuda", "cuda_legacy"], default="auto")
    ap.add_argument("--low-vram-6gb", action="store_true", help="Force 6 GB VRAM profile (<= 5.0 GiB reserved: CPU embed, chunk=256, 4-bit KV, auto lm_head)")
    ap.add_argument("--kv-mode", choices=["k4v4_s63", "k8v4_s63", "dense"], default="k4v4_s63", help="KV cache format on CUDA v2 (default: k4v4_s63)")
    ap.add_argument("--lm-head-cpu", choices=["auto", "on", "off"], default="auto", help="Place lm_head on pinned CPU RAM (auto: GPU <=32K on Linux/WSL2, CPU at 64K/Windows)")
    ap.add_argument("--max-context", "--max-pos-cache", dest="max_context", type=int, default=32768, help="Max total context length (default: 32768; 4096..65536)")
    ap.add_argument("--prefill-chunk", type=int, default=None, help="Prefill chunk size (default: 256 in low-VRAM mode, 1024 otherwise)")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11434)
    ap.add_argument("--model-id", type=str, default="cuckoo-v1")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--include-thinking", action="store_true", help="Include <think> block inside assistant content")
    ap.add_argument("--no-thinking", action="store_true", help="Default to direct answers without <think> blocks unless requested")
    ap.add_argument("--no-fast-title", action="store_true", help="Run background sidebar/chat title calls on the GPU instead of instant <1ms extraction")
    ap.add_argument("--log-requests", type=Path, default=None, help="Optional JSONL path to log incoming OpenAI request/response diagnostics")
    args = ap.parse_args()

    for label, p_arg in [("--sph", args.sph), ("--tokenizer", args.tokenizer)]:
        if not p_arg.is_file():
            ap.error(f"{label} file not found: {p_arg}")
    if args.mtp_sph is not None and not args.mtp_sph.is_file():
        ap.error(f"--mtp-sph file not found: {args.mtp_sph}")

    low_vram_arg = True if args.low_vram_6gb else None
    bridge = CuckooRuntimeBridge(
        sph_path=args.sph,
        tokenizer_path=args.tokenizer,
        backend=args.backend,
        mtp_sph_path=args.mtp_sph,
        draft_steps=args.draft_steps,
        max_context=args.max_context,
        model_id=args.model_id,
        low_vram_6gb=low_vram_arg,
        kv_mode=args.kv_mode,
        lm_head_cpu=args.lm_head_cpu,
        prefill_chunk=args.prefill_chunk,
    )
    server = _ReusableThreadingHTTPServer(
        (args.host, args.port),
        _make_handler(
            bridge,
            args.max_tokens,
            args.include_thinking,
            default_enable_thinking=(not args.no_thinking),
            fast_title=(not args.no_fast_title),
            log_requests_path=args.log_requests,
        ),
    )
    print(
        f"[CUCKOO-SERVER] Listening on http://{args.host}:{args.port} | "
        f"model={args.model_id} | backend={bridge.backend} | kv={bridge.kv_mode} | "
        f"max_ctx={bridge.max_context} | mtp={bridge.mtp_enabled}\n"
        f"  OpenAI Base URL: http://{args.host}:{args.port}/v1\n"
        f"  OpenAI Chat API: http://{args.host}:{args.port}/v1/chat/completions\n"
        f"  Ollama Chat API: http://{args.host}:{args.port}/api/chat",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[CUCKOO-SERVER] Shutting down.", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
