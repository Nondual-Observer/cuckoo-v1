#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cuckoo_server.py
================================================================================
Standalone local OpenAI-compatible and Ollama-compatible HTTP API server for
Cuckoo v1 (Qwen/Qwen3.5-9B, 4.45 GB .sph v3).

Connect Open WebUI, Cursor, Continue, Cherry Studio, LangChain, or any OpenAI
or Ollama client directly to the native zero-unpack Cuckoo v1 runtime (Apple
Silicon Metal with optional 123 MB MTP accelerator, or NVIDIA CUDA).

Endpoints:
  GET  /health               -> health and model info
  GET  /v1/models            -> OpenAI model list
  POST /v1/chat/completions  -> OpenAI chat completions (JSON and SSE stream)
  GET  /api/tags             -> Ollama model list
  POST /api/chat             -> Ollama chat API (JSON and NDJSON stream)
  POST /api/generate         -> Ollama generate API (JSON and NDJSON stream)

Quickstart:
  python3 engine/cuckoo_server.py \
    --sph ./weights/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \
    --tokenizer ./weights/tokenizer.json \
    --port 11434
================================================================================
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _split_think(text: str) -> tuple[str, str]:
    """Split <think> reasoning from the final visible answer."""
    marker = "</think>"
    if marker in text:
        think_part, ans_part = text.split(marker, 1)
        think_part = think_part.replace("<think>", "").strip()
        return think_part, ans_part.strip()
    return "", text.strip()


class CuckooRuntimeBridge:
    """Runs engine initialization and all GPU inference on one dedicated worker thread (required by Metal/MLX streams and CUDA contexts)."""

    def __init__(
        self,
        sph_path: Path,
        tokenizer_path: Path,
        backend: str = "auto",
        mtp_sph_path: Path | None = None,
        draft_steps: int = 1,
        max_pos_cache: int = 32768,
        model_id: str = "cuckoo-v1",
    ):
        self.model_id = model_id
        self.draft_steps = int(draft_steps)
        self._jobs: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._init_err: BaseException | None = None
        self.eng_mod = None
        self.engine = None
        self.spec = None
        self.backend = backend

        def _worker() -> None:
            try:
                self.eng_mod = _load_mod(HERE / "cuckoo_engine.py", "cuckoo_server_eng")
                bk = backend
                if bk == "auto":
                    try:
                        import mlx.core  # noqa: F401
                        bk = "metal"
                    except Exception:
                        bk = "cuda"
                self.backend = bk
                if bk == "metal":
                    self.engine = self.eng_mod.Sph15MetalTurboEngine(
                        sph_path, tokenizer_path, codec_py=HERE / "sph3_codec_runtime.py"
                    )
                    if mtp_sph_path is not None:
                        mtp_mod = _load_mod(HERE / "cuckoo_mtp_speculative.py", "cuckoo_server_mtp")
                        self.spec = mtp_mod.MtpSph15MetalSpecEngine(self.engine, mtp_sph_path)
                else:
                    self.engine = self.eng_mod.CuSph15TurboEngine(
                        sph_path,
                        tokenizer_path,
                        codec_py=HERE / "sph3_codec_runtime.py",
                        max_pos_cache=max_pos_cache,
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
                try:
                    res_box["out"] = self._generate_on_gpu(**kwargs)
                except BaseException as exc:
                    res_box["err"] = exc
                finally:
                    done_ev.set()

        self._thread = threading.Thread(target=_worker, name="cuckoo-gpu-worker", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_err is not None:
            raise self._init_err

    def _generate_on_gpu(
        self,
        prompt_formatted: str,
        max_tokens: int,
        temperature: float,
        presence_penalty: float,
        top_p: float,
        top_k: int,
        seed: int,
    ) -> dict[str, Any]:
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
                )
            return self.engine.generate_batch(
                [prompt_formatted],
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=presence_penalty,
                seed=seed,
            )[0]
        return self.engine.generate_b1_cudagraph(
            prompt_formatted,
            max_new_tokens=max_tokens,
            kv_window=max(4096, max_tokens + 2048),
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=seed,
        )

    def generate(
        self,
        prompt_formatted: str,
        max_tokens: int = 4096,
        temperature: float = 0.60,
        presence_penalty: float = 0.75,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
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
            },
            res_box,
            done_ev,
        ))
        done_ev.wait()
        if "err" in res_box:
            raise res_box["err"]
        return res_box["out"]


def _make_handler(bridge: CuckooRuntimeBridge, default_max_tokens: int, include_thinking: bool):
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
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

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
                    "mtp_enabled": bridge.spec is not None,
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
                    }],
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
            max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or opts.get("num_predict") or default_max_tokens)
            temp = float(req.get("temperature", opts.get("temperature", 0.60)))
            pp = float(req.get("presence_penalty", opts.get("presence_penalty", 0.75)))
            top_p = float(req.get("top_p", opts.get("top_p", 0.95)))
            top_k = int(req.get("top_k", opts.get("top_k", 20)))
            seed = int(req.get("seed", opts.get("seed", 42)))
            enable_thinking = bool(req.get("enable_thinking", True))
            return {
                "max_tokens": max(1, max_tok),
                "temperature": temp,
                "presence_penalty": pp,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "enable_thinking": enable_thinking,
            }

        def _handle_openai_chat(self, req: dict[str, Any]) -> None:
            messages = req.get("messages") or []
            p = self._extract_params(req)
            prompt_fmt = bridge.eng_mod.format_messages_prompt(messages, enable_thinking=p["enable_thinking"])
            prompt_tokens = len(bridge.engine.tok.encode(prompt_fmt, add_special_tokens=False).ids)
            out = bridge.generate(
                prompt_fmt,
                max_tokens=p["max_tokens"],
                temperature=p["temperature"],
                presence_penalty=p["presence_penalty"],
                top_p=p["top_p"],
                top_k=p["top_k"],
                seed=p["seed"],
            )
            reasoning, answer = _split_think(out["text"])
            visible = f"<think>\n{reasoning}\n</think>\n\n{answer}" if (include_thinking and reasoning) else answer
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            finish = "stop" if out.get("hit_eos", True) else "length"

            if req.get("stream"):
                chunks = [
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.get("model") or bridge.model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": visible, "reasoning_content": reasoning}, "finish_reason": None}],
                    },
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.get("model") or bridge.model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    },
                ]
                body = "".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                raw = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json(200, {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": req.get("model") or bridge.model_id,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": visible,
                        "reasoning_content": reasoning,
                    },
                    "finish_reason": finish,
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": int(out["total_tokens"]),
                    "total_tokens": prompt_tokens + int(out["total_tokens"]),
                },
                "cuckoo_stats": {
                    "decode_tok_s": round(float(out.get("decode_tok_s", 0.0)), 2),
                    "closed_think": bool(out.get("closed_think", False)),
                },
            })

        def _handle_ollama_chat(self, req: dict[str, Any]) -> None:
            messages = req.get("messages") or []
            p = self._extract_params(req)
            prompt_fmt = bridge.eng_mod.format_messages_prompt(messages, enable_thinking=p["enable_thinking"])
            out = bridge.generate(
                prompt_fmt,
                max_tokens=p["max_tokens"],
                temperature=p["temperature"],
                presence_penalty=p["presence_penalty"],
                top_p=p["top_p"],
                top_k=p["top_k"],
                seed=p["seed"],
            )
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
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(200, payload)

        def _handle_ollama_generate(self, req: dict[str, Any]) -> None:
            prompt = str(req.get("prompt", ""))
            p = self._extract_params(req)
            prompt_fmt = bridge.eng_mod.format_chat_prompt(prompt, enable_thinking=p["enable_thinking"])
            out = bridge.generate(
                prompt_fmt,
                max_tokens=p["max_tokens"],
                temperature=p["temperature"],
                presence_penalty=p["presence_penalty"],
                top_p=p["top_p"],
                top_k=p["top_k"],
                seed=p["seed"],
            )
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
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(200, payload)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Cuckoo v1 Local OpenAI & Ollama-Compatible API Server")
    ap.add_argument("--sph", type=Path, required=True, help="Path to Cuckoo v1 .sph file")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to Qwen3.5-9B tokenizer.json")
    ap.add_argument("--mtp-sph", type=Path, default=None, help="Optional path to 123 MB MTP .sph (Apple Metal)")
    ap.add_argument("--draft-steps", type=int, choices=[1, 3], default=1)
    ap.add_argument("--backend", choices=["auto", "metal", "cuda"], default="auto")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11434)
    ap.add_argument("--model-id", type=str, default="cuckoo-v1")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-pos-cache", type=int, default=32768)
    ap.add_argument("--include-thinking", action="store_true", help="Include <think> block inside assistant content")
    args = ap.parse_args()

    bridge = CuckooRuntimeBridge(
        sph_path=args.sph,
        tokenizer_path=args.tokenizer,
        backend=args.backend,
        mtp_sph_path=args.mtp_sph,
        draft_steps=args.draft_steps,
        max_pos_cache=args.max_pos_cache,
        model_id=args.model_id,
    )
    server = ThreadingHTTPServer((args.host, args.port), _make_handler(bridge, args.max_tokens, args.include_thinking))
    print(
        f"[CUCKOO-SERVER] Listening on http://{args.host}:{args.port} | "
        f"model={args.model_id} | backend={bridge.backend} | mtp={bridge.spec is not None}\n"
        f"  OpenAI API:  http://{args.host}:{args.port}/v1/chat/completions\n"
        f"  Ollama API:  http://{args.host}:{args.port}/api/chat",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[CUCKOO-SERVER] Shutting down.", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
