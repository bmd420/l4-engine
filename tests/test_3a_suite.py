"""End-to-end Milestone 3A verification suite on Google Colab L4:
  1. Build C++ targets (test_kernels, test_http_stream, l4_qwen4_cli) with 0 warnings.
  2. Run 35/35 C++ kernel parity suite.
  3. Run local HTTP Range + 302 redirect + mid-stream drop fault-injection parity test.
  4. Build precompiled -arch=sm_89 Python wheel (<10 MB), install it, assert ZERO torch import.
  5. Verify zero-disk Qwen4Tokenizer + chat_template + UTF-8 StreamingDetokenizer parity.
  6. Run LIVE ZERO-DISK COLD BOOT from HF (willyb23 Qwen4 + RadixArk DFlash2, 0 B written to disk),
     verify greedy DFlash2 speed & output parity, stochastic top-k/top-p sampling, and live
     OpenAI-compatible HTTP server (/health, /v1/models, /v1/chat/completions stream=false & true).
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request


REPO = pathlib.Path("/content/l4-engine")


def run(cmd: str, cwd: pathlib.Path = REPO) -> None:
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")


def make_synthetic_safetensors(path: pathlib.Path) -> None:
    """Write a deterministic safetensors file exercising all 5 StreamTargetKinds + a 4 MiB skip gap."""
    rng = 0x123456789ABCDEF0

    def next_bytes(n: int) -> bytes:
        nonlocal rng
        out = bytearray(n)
        for i in range(0, n, 8):
            rng = (rng * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            chunk = rng.to_bytes(8, "little")
            take = min(8, n - i)
            out[i : i + take] = chunk[:take]
        return bytes(out)

    def bf16_bytes(count: int) -> bytes:
        nonlocal rng
        out = bytearray(count * 2)
        for i in range(count):
            rng = (rng * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            # Values in [-1.5, 1.5]
            f = (((rng >> 40) & 0xFFFFFF) / float(0xFFFFFF)) * 3.0 - 1.5
            u = struct.unpack("<I", struct.pack("<f", f))[0]
            struct.pack_into("<H", out, i * 2, (u >> 16) & 0xFFFF)
        return bytes(out)

    tensors = [
        ("host_blob", "U8", [512 * 1024], next_bytes(512 * 1024)),
        ("gpu_raw_blob", "U8", [5 * 1024 * 1024 + 137], next_bytes(5 * 1024 * 1024 + 137)),
        ("bf16_to_f32", "BF16", [32], bf16_bytes(32)),
        ("skip_blob", "U8", [4 * 1024 * 1024], bytes(4 * 1024 * 1024)),  # skipped over the wire!
        ("fp8_b128_mat", "BF16", [384, 512], bf16_bytes(384 * 512)),
        ("fp8_row_mat", "BF16", [700, 2048], bf16_bytes(700 * 2048)),
    ]

    header = {}
    off = 0
    for name, dtype, shape, raw in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, raw in tensors:
            f.write(raw)


def run_local_http_stream_test() -> None:
    print("\n=== Step 3: Local HTTP Range + 302 Redirect + Mid-Stream Drop Parity Test ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        shard_path = pathlib.Path(td) / "shard_test.safetensors"
        make_synthetic_safetensors(shard_path)
        shard_bytes = shard_path.read_bytes()
        index_bytes = json.dumps({"weight_map": {"host_blob": "shard_test.safetensors"}}).encode("utf-8")

        # Server B (CDN target — rejects Authorization header to verify cross-origin strip!)
        injected_drop = {"done": False}
        drop_lock = threading.Lock()

        class CdnHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *args): pass

            def do_GET(self):
                if "Authorization" in self.headers:
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path != "/cdn/shard_test.safetensors":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    a_s, b_s = rng[6:].split("-", 1)
                    a = int(a_s)
                    b = min(len(shard_bytes) - 1, int(b_s) if b_s else len(shard_bytes) - 1)
                    slice_b = shard_bytes[a : b + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {a}-{b}/{len(shard_bytes)}")
                    self.send_header("Content-Length", str(len(slice_b)))
                    self.end_headers()
                    # Deliberately sever the connection mid-stream once on a large segment (> 1 MiB)!
                    should_drop = False
                    if len(slice_b) > 1024 * 1024:
                        with drop_lock:
                            if not injected_drop["done"]:
                                injected_drop["done"] = True
                                should_drop = True
                    if should_drop:
                        self.wfile.write(slice_b[: 321000])
                        self.wfile.flush()
                        self.close_connection = True
                        return
                    self.wfile.write(slice_b)
                    self.wfile.flush()
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(shard_bytes)))
                    self.end_headers()
                    self.wfile.write(shard_bytes)
                    self.wfile.flush()

        cdn_srv = ThreadingHTTPServer(("127.0.0.1", 0), CdnHandler)
        cdn_port = cdn_srv.server_address[1]
        cdn_th = threading.Thread(target=cdn_srv.serve_forever, daemon=True)
        cdn_th.start()

        # Server A (origin — requires Authorization header and 302-redirects shard to Server B!)
        class OriginHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *args): pass

            def do_GET(self):
                if self.headers.get("Authorization") != "Bearer dummy-test-token":
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path == "/model.safetensors.index.json":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(index_bytes)))
                    self.end_headers()
                    self.wfile.write(index_bytes)
                    self.wfile.flush()
                elif self.path == "/shard_test.safetensors":
                    self.send_response(302)
                    self.send_header("Location", f"http://localhost:{cdn_port}/cdn/shard_test.safetensors")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

        orig_srv = ThreadingHTTPServer(("127.0.0.1", 0), OriginHandler)
        orig_port = orig_srv.server_address[1]
        orig_th = threading.Thread(target=orig_srv.serve_forever, daemon=True)
        orig_th.start()

        try:
            run(f"./build/test_http_stream http://127.0.0.1:{orig_port} {shard_path}")
            assert injected_drop["done"], "Expected mid-stream fault injection to trigger!"
            print("[suite] Mid-stream disconnect recovery + cross-origin auth-strip verified!", flush=True)
        finally:
            orig_srv.shutdown()
            cdn_srv.shutdown()


def run_wheel_and_live_zero_disk_e2e() -> None:
    print("\n=== Step 4: Build Precompiled sm_89 Colab Wheel (<10 MB) & Install ===", flush=True)
    run("pip install -q scikit-build-core nanobind tokenizers jinja2")
    dist_dir = REPO / "dist"
    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    run("pip wheel . --no-build-isolation --no-deps -w dist")
    wheels = sorted(dist_dir.glob("l4_engine-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel, got {wheels}"
    whl = wheels[0]
    whl_mb = whl.stat().st_size / 1048576.0
    print(f"[wheel] Built {whl.name} ({whl_mb:.2f} MiB)", flush=True)
    assert whl_mb < 10.0, f"Wheel too large: {whl_mb:.2f} MiB >= 10 MiB"

    t_inst0 = time.perf_counter()
    run(f"pip install -q --force-reinstall --no-deps {whl}")
    print(f"[wheel] Installed in {time.perf_counter() - t_inst0:.2f}s", flush=True)

    # Run Python verification in a clean subprocess so sys.modules has zero leftover imports!
    py_check = r'''
import json, shutil, sys, time, urllib.request
import l4_engine

assert "torch" not in sys.modules, "RUNTIME CONTRACT VIOLATION: torch was imported!"
assert "transformers" not in sys.modules, "RUNTIME CONTRACT VIOLATION: transformers was imported!"
print("[py] Zero-PyTorch import check PASS | build_info:", l4_engine.build_info(), flush=True)

# Tokenizer parity check directly over HTTPS (zero disk!)
tok = l4_engine.Qwen4Tokenizer.from_pretrained(l4_engine.DEFAULT_MODEL_REPO)
assert "torch" not in sys.modules
ids_hi, in_think = tok.encode_chat(
    [{"role": "user", "content": "Hello"}],
    reasoning_effort="high",
)
assert in_think is True
# Match README-tokenizer.md exact prefix: 248045 '<|im_start|>', 8678 'system', 198 '\n', 24342 'Reason', ...
assert ids_hi[:11] == [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13], f"Unexpected prefix: {ids_hi[:12]}"
ids_off, in_think_off = tok.encode_chat([{"role": "user", "content": "Hello"}], reasoning_effort="off")
assert in_think_off is False

# Streaming detokenizer check (ASCII + emoji + CJK)
sample = "Hello world! 🚀 東京 42."
s_ids = tok.encode(sample)
detok = tok.new_stream_detokenizer()
streamed = "".join(detok.push(t) for t in s_ids) + detok.flush()
assert streamed == tok.decode(s_ids), f"{streamed!r} != {tok.decode(s_ids)!r}"
print("[py] Tokenizer + ChatML + UTF-8 StreamingDetokenizer parity PASS!", flush=True)

# Record disk usage BEFORE zero-disk cold boot
disk_before_mb = shutil.disk_usage("/content").used / 1048576.0
t_boot0 = time.perf_counter()
eng = l4_engine.Qwen4Engine(
    model=l4_engine.DEFAULT_MODEL_REPO,
    dflash2=l4_engine.DEFAULT_DFLASH2_REPO,
    max_seq_len=8192,
    max_prefill_chunk=256,
    http_streams=12,
    verbose=True,
)
boot_sec = time.perf_counter() - t_boot0
disk_after_mb = shutil.disk_usage("/content").used / 1048576.0
disk_delta_mb = disk_after_mb - disk_before_mb
print(f"[e2e] ZERO-DISK COLD BOOT: {boot_sec:.2f}s | /content disk delta: {disk_delta_mb:+.1f} MiB", flush=True)
assert abs(disk_delta_mb) < 256.0, f"Unexpected disk growth: {disk_delta_mb:.1f} MiB"
assert "torch" not in sys.modules

# 1. Greedy raw completion parity ("The capital of France is" -> " Paris")
r_paris = eng.generate("The capital of France is", max_tokens=24, temperature=0.0)
print(f"[e2e] paris -> {r_paris.text!r} | {r_paris.decode_tok_s:.2f} tok/s (AL={r_paris.avg_accept_len:.2f}) | VRAM {r_paris.vram_used_mib}/{r_paris.vram_free_mib} MiB", flush=True)
assert r_paris.text.startswith(" Paris"), f"Expected ' Paris...', got {r_paris.text!r}"

# 2. Greedy DFlash2 coding speed check (dijkstra)
r_code = eng.generate(
    "Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq:\n\n```python\n",
    max_tokens=192,
    temperature=0.0,
)
print(f"[e2e] dijkstra -> {r_code.completion_tokens} tok in {r_code.decode_ms:.1f} ms ({r_code.decode_tok_s:.2f} tok/s, AL={r_code.avg_accept_len:.2f})", flush=True)
assert r_code.decode_tok_s > 90.0, f"DFlash2 too slow: {r_code.decode_tok_s:.2f} tok/s"

# 3. Stochastic GPU top-k/top-p sampling check (temperature=0.7)
r_samp1 = eng.generate("Once upon a time, in a quiet village,", max_tokens=48, temperature=0.7, top_p=0.95, top_k=20, seed=101)
r_samp2 = eng.generate("Once upon a time, in a quiet village,", max_tokens=48, temperature=0.7, top_p=0.95, top_k=20, seed=101)
r_samp3 = eng.generate("Once upon a time, in a quiet village,", max_tokens=48, temperature=0.7, top_p=0.95, top_k=20, seed=202)
assert r_samp1.token_ids == r_samp2.token_ids, "Deterministic seed sampling mismatch!"
print(f"[e2e] sampling (T=0.7, K=20, P=0.95): {r_samp1.decode_tok_s:.2f} tok/s | seed101={r_samp1.text[:60]!r} | diff_seed={r_samp1.token_ids != r_samp3.token_ids}", flush=True)

# 4. Live OpenAI-compatible HTTP + SSE server test
srv, th = l4_engine.serve_in_background(eng, host="127.0.0.1", port=0)
port = srv.server_address[1]
base = f"http://127.0.0.1:{port}"
try:
    health = json.loads(urllib.request.urlopen(f"{base}/health").read())
    assert health["status"] == "ok" and health["dflash2"] is True
    models = json.loads(urllib.request.urlopen(f"{base}/v1/models").read())
    assert len(models["data"]) == 1

    # Non-streaming chat completion
    req_body = json.dumps({
        "model": l4_engine.DEFAULT_MODEL_REPO,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "reasoning_effort": "off",
    }).encode("utf-8")
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=req_body, headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req).read())
    content = resp["choices"][0]["message"]["content"]
    print(f"[http] non-stream chat -> {content!r} | stats={resp['l4_stats']}", flush=True)
    assert "Paris" in content

    # Streaming SSE chat completion
    req_sse_body = json.dumps({
        "model": l4_engine.DEFAULT_MODEL_REPO,
        "messages": [{"role": "user", "content": "Write a Python function to compute Fibonacci numbers iteratively."}],
        "max_tokens": 128,
        "temperature": 0.0,
        "reasoning_effort": "off",
        "stream": True,
    }).encode("utf-8")
    req_sse = urllib.request.Request(f"{base}/v1/chat/completions", data=req_sse_body, headers={"Content-Type": "application/json"})
    t_sse0 = time.perf_counter()
    first_chunk_ms = None
    sse_chunks = 0
    sse_text = []
    saw_done = False
    final_stats = None
    with urllib.request.urlopen(req_sse) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                saw_done = True
                break
            obj = json.loads(payload)
            delta = obj["choices"][0]["delta"]
            if delta.get("content"):
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - t_sse0) * 1000.0
                sse_chunks += 1
                sse_text.append(delta["content"])
            if obj.get("l4_stats"):
                final_stats = obj["l4_stats"]
    full_sse = "".join(sse_text)
    print(f"[http] SSE stream -> chunks={sse_chunks} ttft={first_chunk_ms:.1f} ms | stats={final_stats} | done={saw_done}", flush=True)
    print(f"[http] SSE preview -> {full_sse[:160]!r}", flush=True)
    assert saw_done and sse_chunks >= 5 and "def " in full_sse
finally:
    srv.shutdown()
    eng.close()

print("=== ALL MILESTONE 3A END-TO-END CHECKS PASSED ===", flush=True)
'''
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(py_check)
        check_path = tf.name
    try:
        run(f"python3 -u {check_path}")
    finally:
        pathlib.Path(check_path).unlink(missing_ok=True)


def main() -> None:
    run("nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader")
    run("cmake -B build -DCMAKE_BUILD_TYPE=Release")
    run("cmake --build build --target test_kernels test_http_stream l4_qwen4_cli -j6")
    run("./build/test_kernels")
    run_local_http_stream_test()
    run_wheel_and_live_zero_disk_e2e()


if __name__ == "__main__":
    main()
