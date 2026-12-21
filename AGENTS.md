# AGENTS.md — `l4-engine` Operating Contract

This repository builds a razor-scoped, bare-metal C++20/CUDA inference engine engineered **strictly for Google Colab NVIDIA L4** (`AD104`, `sm_89`), targeting frontier sparse quantized models (**Qwen4-35B-A3B**, **Inkling 2 Mini**, and successors).

## 1. Strict Hardware & Architecture Contract
- **Single target GPU:** NVIDIA L4 (`-arch=sm_89`, CUDA 13.0, 58 SMs, `22,563 MiB` `cuMemGetInfo` total / `22,369 MiB` clean C++ free, `48 MiB` L2 / `33 MiB` persisting max, `264 GB/s` sustained GDDR6, 72W TDP, full-rate 120 TFLOPS FP16->FP32 & 240 TFLOPS FP8->FP32) on GCP `g2-standard-12` (6 physical Cascade Lake cores / 12 vCPUs, 52 GiB RAM, PCIe Gen3 x16 [`6.21 GB/s` HtoD / `13.18 GB/s` DtoH]).
- **No scope creep:** Do NOT add multi-GPU/TP/PP, Blackwell/Hopper/Volta/ROCm/Metal code paths, or generic multi-arch fatbins. Optimize directly for L4 silicon.
- **Zero PyTorch in runtime:** `csrc/` links only against CUDA Driver/Runtime APIs (`libcuda`, `libcudart`, and `cublasLt` only where explicitly justified). `python/l4_engine/` must never import `torch`. PyTorch/Transformers are permitted *only* inside offline/Colab parity harnesses in `tests/` and `probes/`.
- **Thin Python boundary:** Keep tokenization, chat templates, and HTTP serving in lightweight zero-PyTorch Python (`nanobind` + `tokenizers`); keep all compute, memory management, and streaming weight swizzling in C++20/CUDA.

## 2. Verification & Benchmarking Discipline ("Verify -> Measure -> Keep")
- **Parity before speed:** Every CUDA kernel MUST pass a deterministic FP32 CPU/reference parity test (fixed RNG seed, explicit `max_abs_err` / `rel_err` / cosine threshold) before any performance numbers are recorded.
- **No unmeasured claims:** Never report theoretical estimates as measured results. Always distinguish roofline ceilings from live Colab L4 measurements.
- **Append-only ledger (`BENCHMARKS.md`):** Log every hardware probe, baseline, and kernel optimization in `BENCHMARKS.md` with date, commit hash (or probe name), exact tensor/batch shapes, latency (ms), throughput (`GB/s` or `tok/s`), peak VRAM (MiB), and parity error. Revert or drop optimizations that add complexity without a clear measured L4 win.
- **Explicit error checking:** Every CUDA Driver/Runtime API call must be wrapped in a check macro that prints file, line, and error string on failure.

## 3. Autonomous Google Colab CLI (`colab`) Etiquette
- **Session hygiene:** Always pass explicit session names (e.g., `-s l4dev`). Run `colab sessions` before `colab new` so duplicate VMs are never leaked.
- **Zero idle burn:** Prefer `colab run --gpu L4 <script.py>` for self-cleaning one-shot runs. When using a persistent session (`colab new -s l4dev --gpu L4`) for rapid edit-compile-profile loops, **always run `colab stop -s l4dev`** as soon as the burst finishes, and verify `colab sessions` shows 0 active assignments before handing back to the user.
- **Non-interactive & hang-proof execution:** Never run TTY-interactive commands (`colab repl`, bare `colab ssh`, `colab auth`, `colab drivemount`), and never hold long-lived `colab exec` WebSockets open (Colab CLI hangs silently after `RuntimeError: Connection was lost.`). Always execute remote scripts through `python probes/colab_pack.py <session> <runner_py> [paths...]` (detached PID-1 launch + short-lived base64 log polling + Windows process-tree kill) and always set `NotificationTimeoutSeconds` on long `run_command` calls.
- **Minimize download churn:** Use synthetic tensors or HF HTTP Range single-layer slices for kernel unit tests; reserve full 18–44 GiB checkpoint downloads for end-to-end parity and baseline benchmarks. For multi-variant A/B sweeps in a single Colab session, run **one** zero-disk HTTP cold-boot test per session (to verify streaming and measure boot speed), then keep weights resident in VRAM via in-process runtime toggles (e.g., adaptive verify / shortlist / DFlash2 on-off) or load from a single local disk copy instead of re-streaming 40 GiB per CLI invocation.
- **Secrets:** Never commit, hardcode, or print `HF_TOKEN`, OAuth files, or local Colab CLI state.

## 4. Code & Repository Discipline
- Keep files small, cohesive, and single-purpose (one kernel primitive per `.cu`/`.cuh` file).
- Keep `DESIGN.md` synchronized with actual tensor layouts, static VRAM slab allocations, and execution graph contracts.
- Do not leave temporary scratch files or compiled binaries in the repository root.
