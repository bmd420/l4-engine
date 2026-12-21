"""Zero-dependency OpenAI-compatible HTTP + SSE streaming server for l4-engine."""
from __future__ import annotations

import argparse
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import math
import os
import threading
import time
import uuid
from typing import Any

from .engine import DEFAULT_DFLASH2_REPO, DEFAULT_MODEL_REPO, EngineConfig, Qwen4Engine
from .tool_calls import build_tool_schema_map


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_stop(raw: Any) -> list[str] | str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        if len(raw) > 256:
            raise ValueError("`stop` string exceeds 256 characters")
        return raw
    if isinstance(raw, list) and len(raw) <= 16 and all(isinstance(x, str) and len(x) <= 256 for x in raw):
        return raw
    raise ValueError("`stop` must be a string or list of up to 16 strings (<= 256 chars each)")


def _parse_sampling_args(
    body: dict[str, Any],
    *,
    default_max_tokens: int,
    max_output_tokens: int,
) -> dict[str, Any]:
    raw_max = body.get("max_completion_tokens")
    if raw_max is None:
        raw_max = body.get("max_tokens", default_max_tokens)
    if isinstance(raw_max, bool) or not isinstance(raw_max, int):
        raise ValueError("`max_tokens` must be an integer")
    if raw_max < 1 or raw_max > max_output_tokens:
        raise ValueError(f"`max_tokens` must be in [1, {max_output_tokens}]")

    raw_temp = body.get("temperature", 0.0)
    if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)) or not math.isfinite(float(raw_temp)):
        raise ValueError("`temperature` must be a finite number")
    temperature = float(raw_temp)
    if temperature < 0.0 or temperature > 5.0:
        raise ValueError("`temperature` must be in [0.0, 5.0]")

    raw_top_p = body.get("top_p", 0.95)
    if isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)) or not math.isfinite(float(raw_top_p)):
        raise ValueError("`top_p` must be a finite number")
    top_p = float(raw_top_p)
    if top_p <= 0.0 or top_p > 1.0:
        raise ValueError("`top_p` must be in (0.0, 1.0]")

    raw_top_k = body.get("top_k", 20)
    if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k < 0 or raw_top_k > 64:
        raise ValueError("`top_k` must be an integer in [0, 64]")

    raw_seed = body.get("seed", 42)
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        raise ValueError("`seed` must be an integer")

    raw_stream = body.get("stream", False)
    if not isinstance(raw_stream, bool):
        raise ValueError("`stream` must be a boolean")

    return {
        "max_tokens": raw_max,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": raw_top_k,
        "seed": raw_seed & 0xFFFFFFFFFFFFFFFF,
        "stop": _validate_stop(body.get("stop")),
        "stream": raw_stream,
    }


def _make_handler(
    engine: Qwen4Engine,
    model_name: str,
    *,
    api_key: str = "",
    cors_origin: str = "",
    max_body_bytes: int = 4 * 1024 * 1024,
    max_prompt_tokens: int | None = None,
    max_output_tokens: int = 4096,
    max_queue: int = 4,
):
    prompt_limit = max_prompt_tokens if (max_prompt_tokens and max_prompt_tokens > 0) else engine.config.max_seq_len
    admission = threading.BoundedSemaphore(1 + max(0, max_queue))

    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _add_cors(self) -> None:
            if cors_origin:
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Vary", "Origin")

        def _send_json(
            self,
            code: int,
            payload: dict[str, Any],
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._add_cors()
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _send_error(self, code: int, message: str, err_type: str = "invalid_request_error", extra_headers: dict[str, str] | None = None) -> None:
            self._send_json(code, {"error": {"message": message, "type": err_type}}, extra_headers=extra_headers)

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            hdr = self.headers.get("Authorization", "")
            if not hdr.startswith("Bearer "):
                self._send_error(HTTPStatus.UNAUTHORIZED, "Missing or invalid Bearer token", "authentication_error")
                return False
            supplied = hdr[7:].strip()
            if not hmac.compare_digest(supplied, api_key):
                self._send_error(HTTPStatus.UNAUTHORIZED, "Invalid API key", "authentication_error")
                return False
            return True

        def _read_json(self) -> dict[str, Any] | None:
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                self._send_error(HTTPStatus.LENGTH_REQUIRED, "Chunked request bodies are not supported; send Content-Length")
                return None
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                length = 0
            else:
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_error(HTTPStatus.BAD_REQUEST, "Invalid Content-Length header")
                    return None
            if length < 0:
                self._send_error(HTTPStatus.BAD_REQUEST, "Negative Content-Length header")
                return None
            if length > max_body_bytes:
                if length <= 65536:
                    try:
                        self.rfile.read(length)
                    except OSError:
                        pass
                self.close_connection = True
                self._send_error(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    f"Request body exceeds limit ({max_body_bytes} bytes)",
                    extra_headers={"Connection": "close"},
                )
                return None
            try:
                raw = self.rfile.read(length) if length > 0 else b"{}"
                parsed = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_error(HTTPStatus.BAD_REQUEST, f"Invalid JSON: {exc}")
                return None
            if not isinstance(parsed, dict):
                self._send_error(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object")
                return None
            return parsed

        def _start_sse(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self._add_cors()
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
            self._add_cors()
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
                if not self._check_auth():
                    return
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
            self._send_error(HTTPStatus.NOT_FOUND, f"Unknown path: {path}")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_error(HTTPStatus.NOT_FOUND, f"Unknown path: {path}")
                return
            if not self._check_auth():
                return
            body = self._read_json()
            if body is None:
                return
            if not admission.acquire(blocking=False):
                self._send_error(
                    HTTPStatus.TOO_MANY_REQUESTS,
                    "Server queue is full; retry shortly",
                    "rate_limit_error",
                    extra_headers={"Retry-After": "1"},
                )
                return
            try:
                if path == "/v1/chat/completions":
                    self._handle_chat(body)
                else:
                    self._handle_completion(body)
            except ValueError as exc:
                self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception as exc:
                self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Engine error: {exc}", "server_error")
            finally:
                admission.release()

        def _handle_chat(self, body: dict[str, Any]) -> None:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                raise ValueError("`messages` must be a non-empty list of objects")

            sp = _parse_sampling_args(body, default_max_tokens=512, max_output_tokens=max_output_tokens)
            reasoning_effort = body.get("reasoning_effort") or "off"
            enable_thinking = body.get("enable_thinking")
            tools = body.get("tools")
            if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
                raise ValueError("`tools` must be a list of objects")
            tool_choice = body.get("tool_choice")
            if tool_choice == "none" or not tools:
                effective_tools = None
                parse_tools = False
                tool_schemas = None
            else:
                effective_tools = tools
                parse_tools = True
                tool_schemas = build_tool_schema_map(effective_tools)

            prompt_ids, started_in_thinking = engine.tokenizer.encode_chat(
                messages,
                add_generation_prompt=True,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
                tools=effective_tools,
            )
            if len(prompt_ids) > prompt_limit:
                raise ValueError(f"Prompt length {len(prompt_ids)} exceeds limit ({prompt_limit} tokens)")

            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not sp["stream"]:
                res = engine._generate_from_ids(
                    prompt_ids,
                    max_tokens=sp["max_tokens"],
                    temperature=sp["temperature"],
                    top_p=sp["top_p"],
                    top_k=sp["top_k"],
                    seed=sp["seed"],
                    stop=sp["stop"],
                    stop_token_ids=None,
                    parse_thinking=True,
                    started_in_thinking=started_in_thinking,
                    parse_tools=parse_tools,
                    tool_schemas=tool_schemas,
                )
                msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": (res.text if (res.text or not res.tool_calls) else None),
                }
                if res.reasoning_content:
                    msg["reasoning_content"] = res.reasoning_content
                if res.tool_calls:
                    msg["tool_calls"] = res.tool_calls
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
            try:
                for ev in engine.stream_ids(
                    prompt_ids,
                    max_tokens=sp["max_tokens"],
                    temperature=sp["temperature"],
                    top_p=sp["top_p"],
                    top_k=sp["top_k"],
                    seed=sp["seed"],
                    stop=sp["stop"],
                    parse_thinking=True,
                    started_in_thinking=started_in_thinking,
                    parse_tools=parse_tools,
                    tool_schemas=tool_schemas,
                ):
                    if ev.get("tool_call") is not None:
                        tc = ev["tool_call"]
                        idx = int(ev.get("tool_call_index", 0))
                        hdr_delta: dict[str, Any] = {}
                        if first:
                            hdr_delta["role"] = "assistant"
                            first = False
                        hdr_delta["tool_calls"] = [
                            {
                                "index": idx,
                                "id": tc["id"],
                                "type": tc["type"],
                                "function": {"name": tc["function"]["name"], "arguments": ""},
                            }
                        ]
                        hdr_chunk: dict[str, Any] = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": hdr_delta, "finish_reason": None}],
                        }
                        if not self._write_sse(hdr_chunk):
                            return
                        arg_chunk: dict[str, Any] = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": idx,
                                                "function": {"arguments": tc["function"]["arguments"]},
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                        if not self._write_sse(arg_chunk):
                            return
                        continue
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
            except Exception as exc:
                self._write_sse({"error": {"message": str(exc), "type": "server_error"}})

        def _handle_completion(self, body: dict[str, Any]) -> None:
            prompt = body.get("prompt")
            if not isinstance(prompt, str):
                raise ValueError("`prompt` must be a string")

            sp = _parse_sampling_args(body, default_max_tokens=256, max_output_tokens=max_output_tokens)
            prompt_ids = engine.tokenizer.encode(prompt, add_special_tokens=True)
            if len(prompt_ids) > prompt_limit:
                raise ValueError(f"Prompt length {len(prompt_ids)} exceeds limit ({prompt_limit} tokens)")

            req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not sp["stream"]:
                res = engine._generate_from_ids(
                    prompt_ids,
                    max_tokens=sp["max_tokens"],
                    temperature=sp["temperature"],
                    top_p=sp["top_p"],
                    top_k=sp["top_k"],
                    seed=sp["seed"],
                    stop=sp["stop"],
                    stop_token_ids=None,
                    parse_thinking=False,
                    started_in_thinking=False,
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
            try:
                for ev in engine.stream_ids(
                    prompt_ids,
                    max_tokens=sp["max_tokens"],
                    temperature=sp["temperature"],
                    top_p=sp["top_p"],
                    top_k=sp["top_k"],
                    seed=sp["seed"],
                    stop=sp["stop"],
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
            except Exception as exc:
                self._write_sse({"error": {"message": str(exc), "type": "server_error"}})

    return OpenAIHandler


def create_server(
    engine: Qwen4Engine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_name: str | None = None,
    api_key: str = "",
    cors_origin: str = "",
    max_body_bytes: int = 4 * 1024 * 1024,
    max_prompt_tokens: int | None = None,
    max_output_tokens: int = 4096,
    max_queue: int = 4,
) -> ThreadingHTTPServer:
    name = model_name or engine.config.model
    return ThreadingHTTPServer(
        (host, port),
        _make_handler(
            engine,
            name,
            api_key=api_key,
            cors_origin=cors_origin,
            max_body_bytes=max_body_bytes,
            max_prompt_tokens=max_prompt_tokens,
            max_output_tokens=max_output_tokens,
            max_queue=max_queue,
        ),
    )


def serve(
    engine: Qwen4Engine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_name: str | None = None,
    api_key: str = "",
    cors_origin: str = "",
    max_body_bytes: int = 4 * 1024 * 1024,
    max_prompt_tokens: int | None = None,
    max_output_tokens: int = 4096,
    max_queue: int = 4,
) -> None:
    if not api_key and not _is_loopback_host(host):
        print(
            f"[l4-serve] WARNING: binding non-loopback host {host} without --api-key / L4_API_KEY!",
            flush=True,
        )
    srv = create_server(
        engine,
        host=host,
        port=port,
        model_name=model_name,
        api_key=api_key,
        cors_origin=cors_origin,
        max_body_bytes=max_body_bytes,
        max_prompt_tokens=max_prompt_tokens,
        max_output_tokens=max_output_tokens,
        max_queue=max_queue,
    )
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
    api_key: str = "",
    cors_origin: str = "",
    max_body_bytes: int = 4 * 1024 * 1024,
    max_prompt_tokens: int | None = None,
    max_output_tokens: int = 4096,
    max_queue: int = 4,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start the OpenAI server on a daemon thread (ideal for Google Colab notebooks)."""
    srv = create_server(
        engine,
        host=host,
        port=port,
        model_name=model_name,
        api_key=api_key,
        cors_origin=cors_origin,
        max_body_bytes=max_body_bytes,
        max_prompt_tokens=max_prompt_tokens,
        max_output_tokens=max_output_tokens,
        max_queue=max_queue,
    )
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


def main() -> None:
    p = argparse.ArgumentParser(description="l4-engine OpenAI-compatible SSE server for Qwen4-35B-A3B on Colab L4")
    p.add_argument("--model", default=DEFAULT_MODEL_REPO, help="Local dir or HF repo ID (zero-disk HTTP stream)")
    p.add_argument("--dflash2", default=DEFAULT_DFLASH2_REPO, help="Local dir or HF repo ID for DFlash2 (pass '' to disable)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--api-key", default=os.environ.get("L4_API_KEY", ""), help="Optional Bearer token (or L4_API_KEY env)")
    p.add_argument("--cors-origin", default="", help="Optional Access-Control-Allow-Origin value (disabled by default)")
    p.add_argument("--max-body-bytes", type=int, default=4 * 1024 * 1024)
    p.add_argument("--max-prompt-tokens", type=int, default=0, help="0 = engine max_seq_len")
    p.add_argument("--max-output-tokens", type=int, default=4096)
    p.add_argument("--max-queue", type=int, default=4)
    p.add_argument("--max-seq", type=int, default=8192)
    p.add_argument("--max-chunk", type=int, default=512)
    p.add_argument("--nvfp4-kv", action="store_true")
    p.add_argument("--kv-vram-tokens", type=int, default=0)
    p.add_argument("--moe-spec-budget", type=int, default=0, help="Opt-in MoE-Spec max unique experts/layer during verify (0=OFF/exact)")
    p.add_argument("--moe-spec-exact-slots", type=int, default=1, help="Fixed exact prefix slots (>=1) or 0 for auto confidence-gated")
    p.add_argument("--moe-spec-conf-thresh", type=float, default=0.70, help="Cumulative confidence threshold when --moe-spec-exact-slots=0")
    p.add_argument("--http-streams", type=int, default=12)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    cfg = EngineConfig(
        model=args.model,
        dflash2=args.dflash2 or None,
        max_seq_len=args.max_seq,
        max_prefill_chunk=args.max_chunk,
        nvfp4_kv=args.nvfp4_kv,
        kv_vram_tokens=args.kv_vram_tokens,
        moe_spec_budget=args.moe_spec_budget,
        moe_spec_exact_slots=args.moe_spec_exact_slots,
        moe_spec_conf_thresh=args.moe_spec_conf_thresh,
        http_streams=args.http_streams,
        hf_token=os.environ.get("HF_TOKEN", ""),
        verbose=not args.quiet,
    )
    with Qwen4Engine(config=cfg) as eng:
        serve(
            eng,
            host=args.host,
            port=args.port,
            api_key=args.api_key,
            cors_origin=args.cors_origin,
            max_body_bytes=args.max_body_bytes,
            max_prompt_tokens=args.max_prompt_tokens or None,
            max_output_tokens=args.max_output_tokens,
            max_queue=args.max_queue,
        )


if __name__ == "__main__":
    main()
