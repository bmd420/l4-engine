"""Step 0D-3 + 0C: Live Colab L4 MMA MoE PoC + PyTorch/cuBLAS overhead + GPU llama.cpp b13492 on Qwen4-35B-A3B."""
import glob
import os
import subprocess
import sys
import time

def run(cmd, check=True, env=None):
    print(f"$ {cmd}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert proc.stdout is not None
    out_lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        out_lines.append(line)
    rc = proc.wait()
    dt = time.perf_counter() - t0
    print(f"  [elapsed: {dt:.2f}s, rc={rc}]", flush=True)
    if check and rc != 0:
        sys.exit(rc)
    return dt, "".join(out_lines)

def main():
    print("\n================ STEP 0D-3: nvfp4_mma_moe ================", flush=True)
    if os.path.exists("/content/nvfp4_mma_moe.cu"):
        run("nvcc -O3 -std=c++20 -arch=sm_89 /content/nvfp4_mma_moe.cu -o /content/nvfp4_mma_moe")
        run("/content/nvfp4_mma_moe")

    print("\n================ STEP 0C-1: PYTORCH + cuBLAS OVERHEAD ================", flush=True)
    run(
        "python3 -c \""
        "import torch; "
        "a = torch.randn(2048, 2048, device='cuda', dtype=torch.bfloat16); "
        "b = torch.randn(2048, 2048, device='cuda', dtype=torch.bfloat16); "
        "c = a @ b; torch.cuda.synchronize(); "
        "del a, b, c; torch.cuda.empty_cache(); "
        "f, t = torch.cuda.mem_get_info(); "
        "print(f'PyTorch {torch.__version__} post-matmul empty_cache | Total={t/1048576:.1f} MiB | Free={f/1048576:.1f} MiB | Overhead={(t-f)/1048576:.1f} MiB')"
        "\"",
        check=False,
    )

    print("\n================ STEP 0C-2: INSTALL & VERIFY llama.cpp CUDA BACKEND ================", flush=True)
    os.makedirs("/content/llama", exist_ok=True)
    if not os.path.exists("/content/llama/llama-bench"):
        run(
            "curl -sL https://github.com/ggml-org/llama.cpp/releases/download/b13492/llama-b13492-bin-ubuntu-cuda-12.8-x64.tar.gz "
            "| tar -xz --strip-components=1 -C /content/llama && "
            "curl -sL https://github.com/ggml-org/llama.cpp/releases/download/b13492/cudart-llama-b13492-bin-ubuntu-cuda-12.8-x64.tar.gz "
            "| tar -xz -C /content/llama"
        )
    so_dirs = sorted({os.path.dirname(p) for p in glob.glob("/content/llama/**/*.so*", recursive=True)})
    print("Found llama .so dirs:", so_dirs, flush=True)
    env = os.environ.copy()
    ld_parts = so_dirs + ["/usr/local/cuda/lib64", "/usr/local/nvidia/lib64"]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

    _, out_dev = run("/content/llama/llama-bench --list-devices", check=False, env=env)
    if "CUDA" not in out_dev:
        print("CUDA not found in llama-bench --list-devices; checking ldd...", flush=True)
        run("find /content/llama -maxdepth 3", check=False)
        run("ldd /content/llama/libggml-cuda.so || true", check=False, env=env)
        sys.exit(1)

    print("\n================ STEP 0C-3: DOWNLOAD Qwen4-35B-A3B UD-IQ4_XS + DFlash Q8_0 ================", flush=True)
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    model_dir = "/content/models/qwen4_iq4xs"
    os.makedirs(model_dir, exist_ok=True)
    gguf_path = f"{model_dir}/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    dflash_path = f"{model_dir}/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
    if not os.path.exists(gguf_path):
        run(
            "python3 -c \""
            "from huggingface_hub import hf_hub_download; import time; "
            "t0 = time.perf_counter(); "
            "hf_hub_download('unsloth/Qwen4-35B-A3B-GGUF', 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf', local_dir='/content/models/qwen4_iq4xs'); "
            "t1 = time.perf_counter(); "
            "hf_hub_download('unsloth/Qwen4-35B-A3B-GGUF', 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf', local_dir='/content/models/qwen4_iq4xs'); "
            "t2 = time.perf_counter(); "
            "hf_hub_download('unsloth/Qwen4-35B-A3B-GGUF', 'MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf', local_dir='/content/models/qwen4_iq4xs'); "
            "t3 = time.perf_counter(); "
            "print(f'Xet High-Perf | Body(20.52GB): {t1-t0:.1f}s ({20520/(t1-t0):.0f} MB/s) | Engram(11.52GB): {t2-t1:.1f}s ({11520/(t2-t1):.0f} MB/s) | DFlash(0.43GB): {t3-t2:.1f}s | Total: {t3-t0:.1f}s')"
            "\"",
            env=env,
        )

    print("\n================ STEP 0C-4: llama-bench GPU L4 (Qwen4-35B-A3B UD-IQ4_XS) ================", flush=True)
    run(
        f"/content/llama/llama-bench -m {gguf_path} -ngl 99 -t 6 -fa 1 -ot per_layer_token_embd=CPU -p 512,2048 -n 128 -r 3",
        check=False,
        env=env,
    )

    print("\n================ STEP 0C-5: llama-completion (NO-MTP vs BUILT-IN MTP vs DFLASH) ================", flush=True)
    prompt = "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, with type annotations and complexity analysis."
    bin_name = "/content/llama/llama-completion" if os.path.exists("/content/llama/llama-completion") else "/content/llama/llama-cli"
    for label, extra in [
        ("No-MTP (ctx=4096)", "-c 4096"),
        ("No-MTP (ctx=32768, q8_0 KV)", "-c 32768 -ctk q8_0 -ctv q8_0"),
        ("Built-in MTP (draft-n-max=3, ctx=4096)", "-c 4096 --spec-type draft-mtp --spec-draft-n-max 3"),
        ("DFlash Q8_0 (ctx=4096)", f"-c 4096 --spec-type draft-dflash -md {dflash_path}"),
    ]:
        print(f"\n--- {label} ---", flush=True)
        run(
            f"{bin_name} -m {gguf_path} -ngl 99 -t 6 -fa 1 -ot per_layer_token_embd=CPU {extra} "
            f"--temp 0 --seed 42 -n 128 -p \"{prompt}\" --no-display-prompt",
            check=False,
            env=env,
        )

if __name__ == "__main__":
    main()
