"""Zero-GPU unit tests for Milestone 3C P0 hardening:
- O(n) StreamingDetokenizer equivalence vs full decode() and linear scaling
- O(n) _RollingStopMatcher boundary/overlap correctness
- l4-serve auth, CORS, body/prompt/output caps, parameter validation, 429 queue bound, exception isolation
"""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import time
import types
import unittest
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

# Stub compiled CUDA extension so P0 Python modules can be tested cleanly without a GPU.
stub = types.ModuleType("l4_engine._l4_engine")


class _StubOpts:
    pass


class _StubParams:
    pass


class _StubTiming:
    prefill_ms = 1.0
    decode_ms_total = 2.0
    prefill_tokens = 4
    decode_tokens = 2
    prefill_tok_s = 4000.0
    decode_tok_s = 1000.0
    avg_accept_len = 2.0
    vram_used_mib = 100
    vram_free_mib = 200


stub.RunnerOptions = _StubOpts
stub.SamplingParams = _StubParams
stub.StepTiming = _StubTiming
stub.build_info = lambda: {"version": "0.3.1", "cuda_arch": "sm_89"}
stub.is_remote_model_source = lambda s: False
stub.resolve_remote_base_url = lambda s: s
stub.Qwen4Runner = object
sys.modules["l4_engine._l4_engine"] = stub

from l4_engine.engine import GenerationResult, _RollingStopMatcher  # noqa: E402
from l4_engine.server import create_server  # noqa: E402
from l4_engine.tokenizer import StreamingDetokenizer  # noqa: E402


class _ByteTokenizer:
    """Minimal byte-level tokenizer simulating split multi-byte UTF-8 sequences & special tokens."""

    def __init__(self) -> None:
        self._buf_special = 999

    def decode(self, ids, skip_special_tokens=True):
        raw = bytearray()
        for tid in ids:
            if tid == self._buf_special:
                if not skip_special_tokens:
                    raw.extend(b"<eos>")
            else:
                raw.append(tid & 0xFF)
        return raw.decode("utf-8", errors="replace")


class _CountingTokenizer(_ByteTokenizer):
    def __init__(self) -> None:
        super().__init__()
        self.total_ids_decoded = 0

    def decode(self, ids, skip_special_tokens=True):
        self.total_ids_decoded += len(ids)
        return super().decode(ids, skip_special_tokens=skip_special_tokens)


class _MockTokenizer:
    stop_token_ids = [248046, 248044]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(range(len(text.split()))) if text else []

    def encode_chat(self, messages, **kwargs):
        txt = " ".join(str(m.get("content", "")) for m in messages)
        return list(range(max(1, len(txt.split())))), False

    def decode(self, ids, skip_special_tokens=True):
        return "ok"

    def new_stream_detokenizer(self, skip_special_tokens=True):
        return StreamingDetokenizer(_ByteTokenizer(), skip_special_tokens=skip_special_tokens)


class _MockRunner:
    def eos_token_id(self) -> int:
        return 248044

    def has_dflash2(self) -> bool:
        return True

    def is_paged_kv(self) -> bool:
        return False

    def paged_hot_tokens(self) -> int:
        return 0


class _MockConfig:
    model = "mock-qwen4"
    max_seq_len = 64
    nvfp4_kv = True


class _MockEngine:
    def __init__(self) -> None:
        self.config = _MockConfig()
        self.tokenizer = _MockTokenizer()
        self.runner = _MockRunner()
        self.hold_event: threading.Event | None = None
        self.entered_event = threading.Event()
        self.next_exc: Exception | None = None

    def health(self):
        return {"version": "0.3.1", "dflash2": True, "max_seq_len": self.config.max_seq_len}

    def _generate_from_ids(self, prompt_ids, *, max_tokens, temperature, top_p, top_k, seed, stop, stop_token_ids, parse_thinking, started_in_thinking):
        self.entered_event.set()
        if self.hold_event is not None:
            self.hold_event.wait(timeout=5.0)
        if self.next_exc is not None:
            exc = self.next_exc
            self.next_exc = None
            raise exc
        return GenerationResult(
            text="hello",
            token_ids=[1, 2],
            prompt_tokens=len(prompt_ids),
            completion_tokens=2,
            finish_reason="stop",
            prefill_ms=1.0,
            decode_ms=2.0,
            prefill_tok_s=1000.0,
            decode_tok_s=500.0,
            avg_accept_len=2.0,
        )

    def stream_ids(self, prompt_ids, **kwargs):
        yield {"reasoning_content": None, "content": "hel", "finish_reason": None}
        yield {"reasoning_content": None, "content": "lo", "finish_reason": None}
        yield {
            "reasoning_content": None,
            "content": None,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": 2, "total_tokens": len(prompt_ids) + 2},
        }


class TestDetokenizerAndStops(unittest.TestCase):
    def test_streaming_detokenizer_exact_utf8_and_special(self) -> None:
        sample = "Hello world! 🚀 日本語テスト café naïve\n```python\nprint('hi')\n```"
        tok = _ByteTokenizer()
        ids = list(sample.encode("utf-8"))
        # Inject special tokens mid-stream
        ids_with_spec = ids[:12] + [999] + ids[12:30] + [999] + ids[30:]
        det = StreamingDetokenizer(tok, skip_special_tokens=True)
        out = "".join(det.push(t) for t in ids_with_spec) + det.flush()
        self.assertEqual(out, sample)
        self.assertEqual(det.text, sample)

    def test_streaming_detokenizer_linear_scaling(self) -> None:
        tok = _CountingTokenizer()
        ids = list(("abcdef0123456789 " * 120).encode("utf-8"))  # 2,040 tokens
        det = StreamingDetokenizer(tok, skip_special_tokens=True)
        out = "".join(det.push(t) for t in ids) + det.flush()
        self.assertEqual(out, tok.decode(ids))
        # O(n) sliding window stays << n^2/2 (~2M); 2040 tokens with window<=24 should decode < 80K ids!
        self.assertLess(tok.total_ids_decoded, 80_000, f"Unexpectedly high decode work: {tok.total_ids_decoded}")

    def test_rolling_stop_matcher(self) -> None:
        m = _RollingStopMatcher(["STOP", "```"])
        self.assertIsNone(m.feed("hello "))
        self.assertIsNone(m.feed("ST"))
        cut = m.feed("OP world")
        self.assertEqual(cut, -2)  # started 2 chars earlier inside tail

        m2 = _RollingStopMatcher(["</end>", "END"])
        self.assertIsNone(m2.feed("abc "))
        self.assertEqual(m2.feed("xxENDyy"), 2)

        m3 = _RollingStopMatcher(["\n\n"])
        self.assertIsNone(m3.feed("line1\n"))
        self.assertEqual(m3.feed("\nline2"), -1)

    def test_rolling_stop_holdback_no_prefix_leak(self) -> None:
        m = _RollingStopMatcher(["STOP", "```"])
        out = []
        for tok in ["hello ", "ST", "OP world"]:
            emitted, matched = m.holdback_feed(tok)
            out.append(emitted)
            if matched:
                break
        # "ST" must NEVER leak before "OP" arrives!
        self.assertEqual("".join(out), "hello ")

        m2 = _RollingStopMatcher(["STOP"])
        out2 = []
        for tok in ["hello ", "ST", "AR"]:
            emitted, matched = m2.holdback_feed(tok)
            self.assertFalse(matched)
            out2.append(emitted)
        out2.append(m2.flush())
        self.assertEqual("".join(out2), "hello STAR")

    def test_reasoning_effort_null_defaults_off(self) -> None:
        from l4_engine.tokenizer import Qwen4Tokenizer, _FALLBACK_CHAT_TEMPLATE

        tok = Qwen4Tokenizer(_ByteTokenizer(), _FALLBACK_CHAT_TEMPLATE)
        rendered, started_in_thinking = tok.render_chat_prompt(
            [{"role": "user", "content": "hi"}],
            reasoning_effort=None,
            enable_thinking=None,
        )
        self.assertFalse(started_in_thinking)
        self.assertIn("Reasoning effort is set to off.", rendered)
        rendered_on, started_on = tok.render_chat_prompt(
            [{"role": "user", "content": "hi"}],
            reasoning_effort=None,
            enable_thinking=True,
        )
        self.assertTrue(started_on)
        self.assertIn("Reasoning effort is set to high.", rendered_on)

    def test_thinking_special_tokens_stripped_by_detokenizer(self) -> None:
        from l4_engine.engine import Qwen4Engine
        from l4_engine.tokenizer import Qwen4Tokenizer

        class _SpecialThinkTok(_ByteTokenizer):
            THINK_S = 1001
            THINK_E = 1002

            def token_to_id(self, s: str):
                if s == "<think>":
                    return self.THINK_S
                if s == "</think>":
                    return self.THINK_E
                return None

            def decode(self, ids, skip_special_tokens=True):
                raw = bytearray()
                for tid in ids:
                    if tid in (self._buf_special, self.THINK_S, self.THINK_E):
                        if not skip_special_tokens:
                            raw.extend(b"<think>" if tid == self.THINK_S else (b"</think>" if tid == self.THINK_E else b"<eos>"))
                    else:
                        raw.append(tid & 0xFF)
                return raw.decode("utf-8", errors="replace")

        class _SeqRunner(_MockRunner):
            def __init__(self, out_ids):
                self._out = out_ids

            def generate(self, prompt_ids, sp, cb):
                if cb is not None:
                    for t in self._out:
                        if not cb(t):
                            break
                return self._out, stub.StepTiming()

        raw_tok = _SpecialThinkTok()
        tpl = "{{ '<|im_start|>assistant\\n<think>\\n' }}"
        qtok = Qwen4Tokenizer(raw_tok, tpl)
        _, started = qtok.render_chat_prompt([{"role": "user", "content": "hi"}], reasoning_effort="high")
        self.assertTrue(started)  # trailing newline after <think> must still be detected!

        # 1. started_in_thinking=True, </think> is special=true (stripped by skip_special_tokens=True!)
        ids_started = list(b"Step 1") + [_SpecialThinkTok.THINK_E] + list(b"\n\n42") + [248044]
        eng = object.__new__(Qwen4Engine)
        eng._lock = threading.Lock()
        eng.tokenizer = qtok
        eng.runner = _SeqRunner(ids_started)

        res = eng._generate_from_ids(
            [1], max_tokens=64, temperature=0.0, top_p=1.0, top_k=20, seed=0,
            stop=None, stop_token_ids=None, parse_thinking=True, started_in_thinking=True,
        )
        self.assertEqual(res.reasoning_content, "Step 1")
        self.assertEqual(res.text, "42")

        r_chunks, c_chunks = [], []
        for ev in eng.stream_ids([1], max_tokens=64, parse_thinking=True, started_in_thinking=True):
            if ev.get("reasoning_content"):
                r_chunks.append(ev["reasoning_content"])
            if ev.get("content"):
                c_chunks.append(ev["content"])
        self.assertEqual("".join(r_chunks), "Step 1")
        self.assertEqual("".join(c_chunks), "42")

        # 2. started_in_thinking=False, model emits special <think>...</think> tokens
        ids_unstarted = [_SpecialThinkTok.THINK_S] + list(b"plan") + [_SpecialThinkTok.THINK_E] + list(b"\nfinal") + [248044]
        eng.runner = _SeqRunner(ids_unstarted)
        res2 = eng._generate_from_ids(
            [1], max_tokens=64, temperature=0.0, top_p=1.0, top_k=20, seed=0,
            stop=None, stop_token_ids=None, parse_thinking=True, started_in_thinking=False,
        )
        self.assertEqual(res2.reasoning_content, "plan")
        self.assertEqual(res2.text, "final")

        r2, c2 = [], []
        for ev in eng.stream_ids([1], max_tokens=64, parse_thinking=True, started_in_thinking=False):
            if ev.get("reasoning_content"):
                r2.append(ev["reasoning_content"])
            if ev.get("content"):
                c2.append(ev["content"])
        self.assertEqual("".join(r2), "plan")
        self.assertEqual("".join(c2), "final")

        # 3. Plain-text <think>...</think> split across tokens in stream_ids (no special IDs)
        plain_qtok = Qwen4Tokenizer(_ByteTokenizer(), tpl)
        eng.tokenizer = plain_qtok
        eng.runner = _SeqRunner(list(b"pre <thi") + list(b"nk>hmm</th") + list(b"ink>\nans"))
        r3, c3 = [], []
        for ev in eng.stream_ids([1], max_tokens=64, parse_thinking=True, started_in_thinking=False):
            if ev.get("reasoning_content"):
                r3.append(ev["reasoning_content"])
            if ev.get("content"):
                c3.append(ev["content"])
        self.assertEqual("".join(r3), "hmm")
        self.assertEqual("".join(c3), "pre ans")


class TestServerHardening(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = _MockEngine()
        self.srv = create_server(
            self.engine,
            host="127.0.0.1",
            port=0,
            model_name="mock-qwen4",
            api_key="secret-token",
            cors_origin="https://example.test",
            max_body_bytes=512,
            max_prompt_tokens=10,
            max_output_tokens=64,
            max_queue=0,
        )
        self.port = self.srv.server_address[1]
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.th.join(timeout=2.0)

    def _req(self, method: str, path: str, body: dict | bytes | None = None, headers: dict | None = None):
        hdrs = dict(headers or {})
        data = None
        if isinstance(body, dict):
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        elif isinstance(body, bytes):
            data = body
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    def test_health_and_auth(self) -> None:
        st, hdrs, _ = self._req("GET", "/health")
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("Access-Control-Allow-Origin"), "https://example.test")

        st, _, _ = self._req("GET", "/v1/models")
        self.assertEqual(st, 401)

        st, _, _ = self._req("GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
        self.assertEqual(st, 401)

        st, _, body = self._req("GET", "/v1/models", headers={"Authorization": "Bearer secret-token"})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["data"][0]["id"], "mock-qwen4")

    def test_limits_and_validation(self) -> None:
        auth = {"Authorization": "Bearer secret-token"}
        # Oversized body -> 413
        st, _, _ = self._req("POST", "/v1/completions", body=b'{"prompt":"' + b"a" * 600 + b'"}', headers=auth)
        self.assertEqual(st, 413)
        # Invalid temperature -> 400
        st, _, _ = self._req("POST", "/v1/completions", body={"prompt": "hi", "temperature": -0.5}, headers=auth)
        self.assertEqual(st, 400)
        # Oversized max_tokens -> 400
        st, _, _ = self._req("POST", "/v1/completions", body={"prompt": "hi", "max_tokens": 999}, headers=auth)
        self.assertEqual(st, 400)
        # Prompt exceeding max_prompt_tokens (10) -> 400
        st, _, _ = self._req("POST", "/v1/completions", body={"prompt": " ".join(["w"] * 12), "max_tokens": 4}, headers=auth)
        self.assertEqual(st, 400)
        # Invalid top_k -> 400
        st, _, _ = self._req("POST", "/v1/completions", body={"prompt": "hi", "top_k": 100}, headers=auth)
        self.assertEqual(st, 400)

    def test_exception_isolation_and_queue_bound(self) -> None:
        auth = {"Authorization": "Bearer secret-token"}
        # ValueError -> 400, server stays alive
        self.engine.next_exc = ValueError("bad seq length")
        st, _, _ = self._req("POST", "/v1/completions", body={"prompt": "hi", "max_tokens": 4}, headers=auth)
        self.assertEqual(st, 400)

        # RuntimeError -> 500, server stays alive
        self.engine.next_exc = RuntimeError("cuda oom")
        st, _, _ = self._req("POST", "/v1/completions", body={"prompt": "hi", "max_tokens": 4}, headers=auth)
        self.assertEqual(st, 500)

        # Subsequent request succeeds -> 200
        st, _, data = self._req("POST", "/v1/completions", body={"prompt": "hi", "max_tokens": 4}, headers=auth)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(data)["choices"][0]["text"], "hello")

        # Queue bound (max_queue=0 -> 1 active slot): 2nd concurrent request gets 429 immediately
        self.engine.hold_event = threading.Event()
        self.engine.entered_event.clear()
        res_holder = []

        def worker():
            res_holder.append(self._req("POST", "/v1/completions", body={"prompt": "hi", "max_tokens": 4}, headers=auth))

        t1 = threading.Thread(target=worker)
        t1.start()
        self.assertTrue(self.engine.entered_event.wait(timeout=2.0))
        st2, hdrs2, _ = self._req("POST", "/v1/completions", body={"prompt": "hi", "max_tokens": 4}, headers=auth)
        self.assertEqual(st2, 429)
        self.assertEqual(hdrs2.get("Retry-After"), "1")
        self.engine.hold_event.set()
        self.engine.hold_event = None
        t1.join(timeout=3.0)
        self.assertEqual(res_holder[0][0], 200)

    def test_sse_stream_happy_path(self) -> None:
        auth = {"Authorization": "Bearer secret-token"}
        st, _, body = self._req("POST", "/v1/chat/completions", body={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": True}, headers=auth)
        self.assertEqual(st, 200)
        txt = body.decode("utf-8")
        self.assertIn("data: [DONE]", txt)
        self.assertIn('"content": "hel"', txt)
        self.assertIn('"content": "lo"', txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
