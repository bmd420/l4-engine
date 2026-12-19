import subprocess
import sys

def run(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        sys.exit(rc)

def main():
    print("\n================ STEP 0B: l4_fingerprint ================", flush=True)
    run("nvcc -O3 -std=c++20 -arch=sm_89 -Xcompiler '-O3 -march=native -fopenmp' /content/l4_fingerprint.cu -lcuda -lcublasLt -o /content/l4_fingerprint")
    run("/content/l4_fingerprint")

    print("\n================ STEP 0D-1: nvfp4_persistent_moe ================", flush=True)
    run("nvcc -O3 -std=c++20 -arch=sm_89 /content/nvfp4_persistent_moe.cu -o /content/nvfp4_persistent_moe")
    run("/content/nvfp4_persistent_moe")

    print("\n================ STEP 0D-2: shortlist_lm_head ================", flush=True)
    run("nvcc -O3 -std=c++20 -arch=sm_89 /content/shortlist_lm_head.cu -o /content/shortlist_lm_head")
    run("/content/shortlist_lm_head")

if __name__ == "__main__":
    main()
