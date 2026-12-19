import os
import subprocess
import sys

def run(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if res.stdout:
        print(res.stdout, end="", flush=True)
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr, flush=True)
    if check and res.returncode != 0:
        sys.exit(res.returncode)

def main():
    print("=== SYSTEM / HOST ENVIRONMENT ===", flush=True)
    run("nvcc --version", check=False)
    run("nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current,power.limit,ecc.mode.current --format=csv", check=False)
    run("lscpu | grep -E 'Model name|CPU\\(s\\)|Thread\\(s\\) per core|Core\\(s\\) per socket|Socket\\(s\\)|Flags' | head -n 10", check=False)
    run("free -h", check=False)
    run("df -h /content", check=False)

    cu_path = "/content/l4_fingerprint.cu"
    if not os.path.exists(cu_path):
        print(f"ERROR: {cu_path} not found!", file=sys.stderr)
        sys.exit(1)

    print("\n=== COMPILING probes/l4_fingerprint.cu (-arch=sm_89) ===", flush=True)
    run(
        "nvcc -O3 -std=c++20 -arch=sm_89 "
        "-Xcompiler '-O3 -march=native -fopenmp' "
        "/content/l4_fingerprint.cu -lcuda -lcublasLt -o /content/l4_fingerprint"
    )

    print("\n=== RUNNING l4_fingerprint ===", flush=True)
    run("/content/l4_fingerprint")

if __name__ == "__main__":
    main()
