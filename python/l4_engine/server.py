"""Zero-dependency OpenAI-compatible HTTP + SSE streaming server for l4-engine."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import uuid
from typing import Any

from .engine import DEFAULT_DFLASH2_REPO, DEFAULT_MODEL_REPO, EngineConfig, Qwen4Engine


def _make_handler(engine: Qwen4Engine, model_name: str):
    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep server stdout clean unless debugging
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _read_json(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                return json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid JSON: {exc}"}})
                return None

        def _start_sse(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

        def _write_sse(self, data: dict[str, Any] | str) -> bool:
            try:
                line = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
                self.wfile.write(f"data: {line}\n\n".encode("utf-8"))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", **engine.health()})
                return
            if path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "l4-engine",
                            }
                        ],
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            body = self._read_json()
            if body is None:
                return
            if path == "/v1/chat/completions":
                self._handle_chat(body)
                return
            if path == "/v1/completions":
                self._handle_completion(body)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})

        def _handle_chat(self, body: dict[str, Any]) -> None:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "`messages` must be a non-empty list"}})
                return

            max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 512)
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.95))
            top_k = int(body.get("top_k", 20))
            seed = int(body.get("seed", 42))
            stop = body.get("stop")
            stream = bool(body.get("stream", False))
            reasoning_effort = body.get("reasoning_effort", "off")
            enable_thinking = body.get("enable_thinking")
            tools = body.get("tools")
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not stream:
                res = engine.chat(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed,
                    stop=stop,
                    reasoning_effort=reasoning_effort,
                    enable_thinking=enable_thinking,
                    tools=tools,
                )
                msg: dict[str, Any] = {"role": "assistant", "content": res.text}
                if res.reasoning_content:
                    msg["reasoning_content"] = res.reasoning_content
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "message": msg, "finish_reason": res.finish_reason}],
                        "usage": {
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "total_tokens": res.prompt_tokens + res.completion_tokens,
                        },
                        "l4_stats": {
                            "prefill_ms": round(res.prefill_ms, 2),
                            "decode_ms": round(res.decode_ms, 2),
                            "prefill_tok_s": round(res.prefill_tok_s, 2),
                            "decode_tok_s": round(res.decode_tok_s, 2),
                            "avg_accept_len": round(res.avg_accept_len, 3),
                            "vram_used_mib": res.vram_used_mib,
                            "vram_free_mib": res.vram_free_mib,
                        },
                    },
                )
                return

            self._start_sse()
            first = True
            for ev in engine.stream_chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                stop=stop,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
                tools=tools,
            ):
                delta: dict[str, Any] = {}
                if first:
                    delta["role"] = "assistant"
                    first = False
                if ev.get("reasoning_content") is not None:
                    delta["reasoning_content"] = ev["reasoning_content"]
                if ev.get("content") is not None:
                    delta["content"] = ev["content"]
                chunk: dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": ev.get("finish_reason")}],
                }
                if ev.get("usage"):
                    chunk["usage"] = ev["usage"]
                if ev.get("l4_stats"):
                    chunk["l4_stats"] = ev["l4_stats"]
                if not self._write_sse(chunk):
                    return
            self._write_sse("[DONE]")

        def _handle_completion(self, body: dict[str, Any]) -> None:
            prompt = body.get("prompt")
            if not isinstance(prompt, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "`prompt` must be a string"}})
                return
            max_tokens = int(body.get("max_tokens", 256))
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.95))
            top_k = int(body.get("top_k", 20))
            seed = int(body.get("seed", 42))
            stop = body.get("stop")
            stream = bool(body.get("stream", False))
            req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not stream:
                res = engine.generate(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed,
                    stop=stop,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": res.text, "finish_reason": res.finish_reason}],
                        "usage": {
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "total_tokens": res.prompt_tokens + res.completion_tokens,
                        },
                        "l4_stats": {
                            "prefill_tok_s": round(res.prefill_tok_s, 2),
                            "decode_tok_s": round(res.decode_tok_s, 2),
                            "avg_accept_len": round(res.avg_accept_len, 3),
                        },
                    },
                )
                return

            self._start_sse()
            prompt_ids = engine.tokenizer.encode(prompt, add_special_tokens=True)
            for ev in engine.stream_ids(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                stop=stop,
                parse_thinking=False,
            ):
                chunk: dict[str, Any] = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {"index": 0, "text": ev.get("content") or "", "finish_reason": ev.get("finish_reason")}
                    ],
                }
                if ev.get("usage"):
                    chunk["usage"] = ev["usage"]
                if ev.get("l4_stats"):
                    chunk["l4_stats"] = ev["l4_stats"]
                if not self._write_sse(chunk):
                    return
            self._write_sse("[DONE]")

    return OpenAIHandler


def create_server(
    engine: Qwen4Engine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_name: str | None = None,
) -> ThreadingHTTPServer:
    name = model_name or engine.config.model
    return ThreadingHTTPServer((host, port), _make_handler(engine, name))


def serve(
    engine: Qwen4Engine,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    model_name: str | None = None,
) -> None:
    srv = create_server(engine, host=host, port=port, model_name=model_name)
    print(f"[l4-serve] OpenAI API listening on http://{host}:{port}/v1 (model={model_name or engine.config.model})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def serve_in_background(
    engine: Qwen4Engine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_name: str | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start the OpenAI server on a daemon thread (ideal for Google Colab notebooks)."""
    srv = create_server(engine, host=host, port=port, model_name=model_name)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


def main() -> None:
    p = argparse.ArgumentParser(description="l4-engine OpenAI-compatible SSE server for Qwen4-35B-A3B on Colab L4")
    p.add_argument("--model", default=DEFAULT_MODEL_REPO, help="Local dir or HF repo ID (zero-disk HTTP stream)")
    p.add_argument("--dflash2", default=DEFAULT_DFLASH2_REPO, help="Local dir or HF repo ID for DFlash2 (pass '' to disable)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-seq", type=int, default=8192)
    p.add_argument("--max-chunk", type=int, default=256)
    p.add_argument("--nvfp4-kv", action="store_true")
    p.add_argument("--http-streams", type=int, default=12)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    cfg = EngineConfig(
        model=args.model,
        dflash2=args.dflash2 or None,
        max_seq_len=args.max_seq,
        max_prefill_chunk=args.max_chunk,
        nvfp4_kv=args.nvfp4_kv,
        http_streams=args.http_streams,
        verbose=not args.quiet,
    )
    with Qwen4Engine(config=cfg) as eng:
        serve(eng, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
