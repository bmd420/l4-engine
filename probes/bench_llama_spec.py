"""Quick 30s check: llama-server built-in MTP + DFlash Q8_0 tok/s and peak VRAM on cached UD-IQ4_XS."""
import glob, json, os, subprocess, sys, time, urllib.request

so_dirs = sorted({os.path.dirname(p) for p in glob.glob("/content/llama/**/*.so*", recursive=True)})
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = ":".join(so_dirs + ["/usr/local/cuda/lib64", "/usr/local/nvidia/lib64", env.get("LD_LIBRARY_PATH", "")])

gguf = "/content/models/qwen4_iq4xs/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
dflash = "/content/models/qwen4_iq4xs/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"

def bench_server(label, extra_args):
    subprocess.run("pkill -9 llama-server || true", shell=True)
    time.sleep(1)
    print(f"\n=== {label} ===", flush=True)
    cmd = (
        f"/content/llama/llama-server -m {gguf} -ngl 99 -t 6 -fa 1 -ot per_layer_token_embd=CPU "
        f"-c 8192 --port 8099 {extra_args}"
    )
    print("$ " + cmd, flush=True)
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    ready = False
    t0 = time.perf_counter()
    for _ in range(120):
        if proc.poll() is not None:
            print(proc.stdout.read(), flush=True)
            return
        try:
            with urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=1) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.5)
    if not ready:
        proc.terminate()
        print("Server failed to become ready", flush=True)
        return
    load_s = time.perf_counter() - t0
    vram = subprocess.check_output(
        "nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader", shell=True, text=True
    ).strip()
    print(f"Ready in {load_s:.2f}s | nvidia-smi VRAM: {vram}", flush=True)
    payload = json.dumps({
        "prompt": "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, with type annotations and complexity analysis.\n\n```python\n",
        "n_predict": 192,
        "temperature": 0.0,
        "seed": 42,
    }).encode()
    req = urllib.request.Request("http://127.0.0.1:8099/completion", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode())
    timings = res.get("timings", {})
    print("timings:", json.dumps(timings, indent=2), flush=True)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    time.sleep(1)

bench_server("llama-server No-Spec (ctx=8192)", "")
bench_server("llama-server Built-in MTP (draft-n-max=3)", "--spec-type draft-mtp --spec-draft-n-max 3")
bench_server("llama-server DFlash Q8_0", f"--spec-type draft-dflash -md {dflash}")
