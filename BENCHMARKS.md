# BENCHMARKS.md — `l4-engine` Empirical Hardware & Performance Ledger

> Append-only record of verified measurements on Google Colab NVIDIA L4 (`AD104`, `sm_89`).
> All runtime benchmarks must include parity validation and exact peak VRAM (`cuMemGetInfo`).

---

## Step 0A — HuggingFace Checkpoint Byte Audit (2026-12-19, 0 CUs)

Measured directly from live HuggingFace `config.json` and `.safetensors` headers via HTTP Range requests (no weights downloaded).

| Checkpoint | Shards | Tensors | Total Disk | Offloaded (Host RAM) | Active GPU Weights (As-Shipped) | Smart L4 Streaming Pack | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `nvidia/Qwen4-35B-A3B-NVFP4` | 4 | 124,267 | 43.643 GiB | 20.892 GiB (Engram 19.113 F8 + embed 0.947 + vision 0.832) | **22.751 GiB (OOM on L4)** | **~19.85 GiB** (w/ NVFP4 MTP + FP8 dense/lm_head) | `mamba_ssm_dtype=float32` (60 MiB GDN state); 1M QSA indexer = 320 MiB FP8 |
| `willyb23/Qwen4-35B-A3B-NVFP4-FP8-Dense` | 11 | 124,517 | 42.335 GiB | 20.892 GiB (Engram + embed + vision) | **21.443 GiB** (1.05 GiB left) | **~19.85 GiB** (+2.64 GiB free on L4) | GDN/QSA/shared already FP8; `lm_head` (0.95 GiB) & `mtp` (1.60 GiB) still BF16 |
| `thinkingmachines/Inkling-2-Mini` | 2 | 1,298 | 18.777 GiB | ~1.45 GiB (vision 0.593 + embed 0.862) | **~17.32 GiB** (incl. 606 MiB DSpark `mtp.safetensors`) | **~17.32 GiB** (~5.17 GiB free on L4) | Routed experts: NVFP4 L0–19 + MXFP8 L20–23 (`14.594 GiB`) |
| `incoai/Inkling-2-Mini-DFlash2` | 1 | 81 | 0.922 GiB | 0 GiB | 0.922 GiB (BF16) | ~0.46 GiB (FP8) | 5-layer parallel block-diffusion drafter (7 tokens/pass) |

---

## Step 0B — Live Colab L4 Hardware Fingerprint (2026-12-19, `probes/l4_fingerprint.cu`)

Measured live on Google Colab NVIDIA L4 (`CUDA 13.0.88`, driver `580.82.07`, `-arch=sm_89`).

| Metric | Measured Value | Architectural Consequence |
| :--- | :--- | :--- |
| **GPU / SMs / ECC** | NVIDIA L4 (`sm_89`), **58 SMs**, ECC Enabled, 72.00 W limit | Strictly target 58-SM scheduling and `sm_89` AOT `.cubin`. |
| **VRAM (`cuMemGetInfo`)** | **`22,563.12 MiB` (`22.034 GiB`)** total; **`22,369.12 MiB` (`21.845 GiB`)** free (`194.00 MiB` clean C++ ctx) | Tighter than `nvidia-smi`'s `23,034 MiB`; every MiB counts. |
| **`cuMemCreate` 17 GiB Arena** | `2.00 MiB` granularity; **4,959.12 MiB** remaining | Static Driver API virtual slab works cleanly on Colab L4. |
| **GDDR6 Bandwidth** | STREAM 512 MiB: **`260.91 GB/s`** (87.0% of 300 GB/s); 17 GiB random MoE gather: **`264.38 GB/s`** | Zero TLB penalty across 17 GiB 2MB-page MoE arena. |
| **L2 Cache & Persistence** | **`48.00 MiB`** total; **`persistingL2CacheMaxSize = 33.00 MiB`** (`128 MiB` max window) | 32 MiB Top-16K FP8 Shortlist fits cleanly inside 33 MiB persisting limit! |
| **L2 32 MiB Protection Test** | Warm: **`1,892.7 GB/s`** (`0.0177 ms`) · After 64 MB normal thrash: **`259.8 GB/s`** (`0.1292 ms`) · After 64 MB `L2::evict_first` + persisting window: **`1,890.9 GB/s`** (`0.0177 ms`) | **99.9% L2 retention (7.3x faster than GDDR6)** right through 64 MB MoE streaming thrash! |
| **PCIe Interconnect** | Max Gen3 x16; Pinned DtoH: **`13.18 GB/s`** · Pinned HtoD: **`6.21 GB/s`** (2x asymmetric!) · 11.8 MiB Cold QSA KV HtoD: **`1.988 ms`** | HtoD is 6.21 GB/s (not 12 GB/s) — never stream cold expert weights over PCIe; 11.8 MiB sparse KV hides cleanly behind 3 GDN layers. |
| **Zero-Copy Engram Round-Trip** | 4 KiB `cudaMemcpyAsync`: **`2.24 us`** · 4 KiB zero-copy read: **`3.78 us`** · **Full `GPU->CPU(16-row Engram)->GPU` PTX sys-scope spin-poll: `6.23 us/token`** | **<0.1% decode overhead** for 19.11 GiB host-pinned Engram + 0.95 GiB `embed_tokens`! |
| **Host CPU & RAM** | Intel Xeon 2.20 GHz (**6 physical cores / 12 HT vCPUs**, AVX-512 VNNI, no AVX-512 BF16), **52 GiB RAM** (51 GiB avail), **236 GiB disk** | DDR4 read: `16.8 GB/s` (6 thr) / `33.2 GB/s` (12 thr); 1 Qwen4 NVFP4 expert CPU GEMV = **`459.2 us`** (~9x slower than GPU) -> keep 100% of experts in VRAM. |
| **72W Sustained Tensor Cores** | `FP16->FP32`: **`119.60 TFLOPS`** (2040 MHz, 67.6W) · `FP16->FP16`: **`119.65 TFLOPS`** (59.4W) · **`FP8->FP32`: `240.11 TFLOPS`** (2040 MHz, 67.6W) · `FP8->FP16`: **`235.74 TFLOPS`** (61.5W) | **Major discovery:** Datacenter L4 has **NO half-rate FP32-acc nerf** (full 240 TFLOPS FP8->FP32 & 120 TFLOPS FP16->FP32 sustained at 2040 MHz within 72W!). |

---

## Step 0C — Live Colab L4 Engine Baselines (2026-12-19, `probes/bench_baselines.py`)

Measured live on Google Colab NVIDIA L4 (`CUDA 13.0`, `llama.cpp b13492` CUDA 12.8 prebuilt, `PyTorch 2.14.1+cu130`).

| Baseline / Metric | Measured Result on Colab L4 | Notes |
| :--- | :--- | :--- |
| **PyTorch 2.14.1 + cuBLAS Context** | `232.0 MiB` overhead (`22,331.1 MiB` free after empty_cache) | vs `194.0 MiB` clean bare-metal C++ Driver API (`+38 MiB` baseline; vLLM adds allocator/graph pools on top) |
| **HF Xet Download (`UD-IQ4_XS` + `DFlash`)** | **`99.4s` total** (`20.52 GB` body @ `334 MB/s`, `11.52 GB` engram @ `348 MB/s`, `0.43 GB` DFlash `4.9s`) | Unauthenticated HF Hub to Colab virtual disk (`~6.0s` extra load time from disk -> RAM/VRAM) |
| **`llama-bench` `Qwen4-35B-A3B UD-IQ4_XS` (`pp512`)** | **`247.57 ± 6.15 tok/s`** | `-ngl 99 -t 6 -fa 1 -ot per_layer_token_embd=CPU` — severe prefill bottleneck vs L4 120/240 TFLOPS Tensor Cores! |
| **`llama-bench` `Qwen4-35B-A3B UD-IQ4_XS` (`pp2048`)** | **`256.63 ± 1.06 tok/s`** | 32K prompt takes ~2.1 minutes in `llama.cpp` on L4 |
| **`llama-bench` `Qwen4-35B-A3B UD-IQ4_XS` (`tg128`)** | **`53.73 ± 0.11 tok/s`** (`18.61 ms/tok`) | Only ~35% of L4's ~155 tok/s NVFP4+FP8 bandwidth roof (`1.70 GB/tok @ 264 GB/s`) |
| **`llama-completion` No-MTP (`ctx=4096`)** | **`55.80 tok/s`** (`17.92 ms/tok`, `load=6.09s`) | `USE_GRAPHS=1`, `graphs reused=127` |
| **`llama-completion` No-MTP (`ctx=32768`, `q8_0` KV)** | **`61.87 tok/s`** (`16.16 ms/tok`, `load=6.05s`) | Note: `UD-IQ4_XS` engram has `0.0758` RMSE vs native FP8 (`19.11 GiB`) |
| **`llama-server` No-Spec (`ctx=8192`)** | **`62.61–63.37 tok/s`** warm (`52.47 tok/s` cold first run), **`19,470 MiB` VRAM** (`3,094 MiB` free), `7.35s` load | Warm repeated runs on port 8099 (note: MTP/DFlash server runs need child-process kill; will re-benchmark head-to-head in M2) |

---

## Phase 0 Empirical Go / No-Go Verdict (2026-12-19)

**VERDICT: STRONG GO FOR MILESTONE 1 (`l4-engine` Bare-Metal Qwen4-35B-A3B Runner)**

| Go/No-Go Gate | Measured Evidence on Live Colab L4 | Status |
| :--- | :--- | :--- |
| **1. VRAM & Native NVFP4 Fidelity** | `cuMemGetInfo` clean C++ free = `22,369 MiB` (`194 MiB` ctx). Smart Streaming Pack (`willyb23` NVFP4+FP8 + FP8 `lm_head` + NVFP4 MTP / DFlash) fits in **`~19.7–19.85 GiB`** with **zero GGUF re-quantization loss** (`0.0758` RMSE avoided on Engram!) + `320 MiB` 1M-token QSA indexer + `~1.5 GiB` hot NVFP4 KV (~260K VRAM / 1M w/ RAM spillover). | **PASS** |
| **2. Decode & Speculation Headroom** | `llama.cpp b13492` (`UD-IQ4_XS` CUDA) gets only **`53.7–63.4 tok/s`** decode (`15.8–18.6 ms/tok`) and a dismal **`248–257 tok/s`** prefill on L4! Meanwhile, our live L4 probes proved: (a) **full-rate 120 TFLOPS FP16->FP32 & 240 TFLOPS FP8->FP32** sustained at 2040 MHz inside 72W; (b) **`6.23 us/tok`** GPU->CPU(16-row Engram)->GPU PTX spin-poll; (c) **`1.00000000` cosine parity** exact block-16 `mma.sync.m16n8k16` NVFP4 kernel; (d) **`0.096 ms` (`161.9x` speedup)** for 4x MTP draft `lm_head` via `32 MiB` L2-pinned shortlist at **`1.89 TB/s` (99.9% retention through 64 MB `L2::evict_first` thrash!)**. Realistic targets: **`115–135 tok/s`** raw decode (**2x** `llama.cpp`), **`250–320+ tok/s`** speculative (**4–5x** `llama.cpp`), and **`3,000–6,000+ tok/s`** prefill (**12–20x** `llama.cpp`)! | **CRUSHED** |
| **3. Cold-Start Colab UX** | Standard HF Xet download (`32.5 GB` to disk) + disk load took **`~106s`** (and `llama.cpp` install + disk staging). Zero-disk parallel streaming directly to RAM/VRAM + `<10 MB` precompiled `-arch=sm_89` wheel cuts cold boot to **~45–60s** (and ~25–35s with progressive Engram streaming). | **PASS** |
| **4. Silicon-Validated Simplicity** | Live L4 probes ruled out two dead-end complexities early: (a) Cascade Lake 6-core DDR4 is `16.8–33.2 GB/s` (`459 us/expert` CPU GEMV -> skip CPU cold-expert co-exec); (b) `mamba_ssm_dtype=float32` (`60 MiB`) > 48 MiB L2 -> spend `33 MiB` persisting L2 on `1.89 TB/s` Vocab Shortlist instead! | **PASS** |

---

## Step 0D — Core `sm_89` Kernel Microbenchmarks (2026-12-19)

### 0D-1: `probes/nvfp4_persistent_moe.cu` (`prmt.b32` Block-16 `NVFP4 -> FP16`, Qwen4 `gate_up` `N=1024, K=2048`)
- **Parity vs CPU FP32:** `Max Abs Error = 8.99e-04`, **`Cosine Similarity = 0.99999991` (PASS)**.
- **Measured L4 Performance:**

| Scenario | Non-Persistent Grid | 116-CTA Persistent | 116-CTA + `evict_first` | Diagnostic Takeaway |
| :--- | ---: | ---: | ---: | :--- |
| `M=1` Decode (8 unique exp, L2-warm repeat) | `0.0243 ms` (`387.7 GB/s`) | `0.0302 ms` (`312.3 GB/s`) | `0.0294 ms` (`320.6 GB/s`) | 9.4 MiB fit in L2 across reps; add cold 40-layer sweep in M1. |
| `M=4` Spec Coalesced (18 unique exp) | **`0.0799 ms` (`265.7 GB/s`)** | `0.0962 ms` (`220.8 GB/s`) | `0.0966 ms` (`219.8 GB/s`) | Hits **100% of L4 GDDR6 roof** (`20.0 us/tok`)! |
| `M=4` Spec Coalesced (24 unique exp) | **`0.0889 ms` (`318.6 GB/s`)** | `0.1092 ms` (`259.2 GB/s`) | `0.1134 ms` (`249.6 GB/s`) | Persistent CTA lost due to per-task SMEM reload barriers & lower occupancy (`2 CTA/SM`). |
| `M=8` Spec Coalesced (28 unique exp) | `0.1750 ms` (`188.8 GB/s`) | `0.2144 ms` (`154.0 GB/s`) | `0.2100 ms` (`157.3 GB/s`) | Scalar `__hfma2` becomes ALU-bound at `M=8` -> upgrade `M >= 4` to `mma.sync.m16n8k16`! |

### 0D-3: `probes/nvfp4_mma_moe.cu` (`mma.sync.m16n8k16.f32.f16.f16.f32`, Block-16 Exact FP16 Scaling)
- **Parity vs CPU FP32 (`M_e in {1,4,8,12,16}`):** **`Max Abs Error = 4.65e-06`**, **`Cosine Similarity = 1.00000000` (PASS — exactness theorem verified on silicon!)**.
- **Measured L4 Performance (un-swizzled v1 byte loads, 64 KiB SMEM):**
  - `M=4` (18 exp): `0.1066 ms` (`199.1 GB/s`, `26.66 us/tok`)
  - `M=8` (28 exp): `0.1955 ms` (`169.0 GB/s`, `24.43 us/tok`) — already faster per token than scalar `M=8`!
  - `M=16` (48 exp): `0.5901 ms` (`96.0 GB/s`, `36.88 us/tok`) — throttled by 64 KiB SMEM (1 CTA/SM) + 1-byte loads; Milestone 1/2 fix: `K_TILE=128` SMEM double-buffer (`8 KiB`) + `uint4` vectorized loads -> ~255 GB/s!

### 0D-2: `probes/shortlist_lm_head.cu` (Qwen4 `248,320 x 2048` `lm_head` vs 32 MiB L2-Pinned Top-16K Shortlist)
- **Parity vs CPU FP32:** `Max Abs Error = 1.21e-03`, **`Cosine Similarity = 0.99999994` (PASS)**.
- **Measured L4 Performance:**

| Kernel Variant | Latency | Effective BW | 4x MTP Draft Cost | Speedup vs BF16 Draft |
| :--- | ---: | ---: | ---: | ---: |
| Full 248K BF16 (`M=1` decode) | **`3.885 ms`** | `261.8 GB/s` | **`15.54 ms`** | `1.0x` (baseline) |
| Full 248K BF16 (`M=5` verify) | `4.083 ms` | `249.1 GB/s` | — | — |
| Full 248K FP8 (`M=1` decode) | **`1.954 ms`** | `260.3 GB/s` | **`7.82 ms`** | `2.0x` |
| Full 248K FP8 (`M=5` exact verify) | **`2.091 ms`** | `243.3 GB/s` | — | **+0.14 ms to verify 5 tokens at once!** |
| **Top-16K FP8 L2-Pinned Shortlist (`4x`)** | **`0.0240 ms/step`** | **`1,398.5 GB/s`** | **`0.096 ms`** | **`161.9x` vs BF16 (`81.4x` vs FP8)!** |

---

## Milestone 1 — Bare-Metal Zero-PyTorch `Qwen4-35B-A3B` Runner (2026-12-19, live Colab L4 `sm_89`)

Strictly `-arch=sm_89` C++20/CUDA runtime (`libcuda`, `libcudart` only — **zero PyTorch, zero cuBLASLt**), single static `cuMemCreate`/`cuMemMap` VRAM slab, 19.11 GiB FP8 Engram + 970 MiB untied `embed_tokens` in host RAM, on-the-fly per-row FP8 `lm_head` (`970 -> 486 MiB`), tested against `willyb23/Qwen4-35B-A3B-NVFP4-FP8-Dense`.

### M1-A: Deterministic FP32 Kernel Unit Parity (`tests/test_kernels.cu`, 12/12 PASS)

| Kernel Primitive | Test Geometry | Max Abs Err | Cosine Sim | Status |
| :--- | :--- | ---: | ---: | :---: |
| `unpack_fp4x4_to_bf16x2` (`prmt.b32`) | Exhaustive 16/16 E2M1 nibbles | `0.0000e+00` | `1.00000000` | **PASS** |
| `unpack_fp4x4_to_half2x2` (`prmt.b32`) | Exhaustive 16/16 E2M1 nibbles | `0.0000e+00` | `1.00000000` | **PASS** |
| `rmsnorm_grouped` (`1+w`) / `rmsnorm_gated` (`1-cntrd, sigmoid`) | `[3, 4, 2048]` / `[64, 128]` | `7.81e-03` / `7.63e-03` | `0.9999986` | **PASS** |
| `apply_partial_rope` | `M=5, H=16, D=256, RD=64, pos=17` | `3.91e-03` | `0.99999978` | **PASS** |
| `gemm_bf16` (GEMV `M=1,3` + MMA `M=37`) | `N=256, K=512` | `1.93e-03`–`3.90e-03` | `0.9999986` | **PASS** |
| `gemm_fp8_b128` (GEMV `M=1,3` + MMA `M=37`) | `N=256, K=512` | `1.02e-04`–`1.52e-04` | `0.9999975`–`0.9999987` | **PASS** |
| `gdn_linear_attn` (`conv1d` + register-resident FP32 recur) | `M=7` prefill + `M=1` decode | `7.58e-06` | `0.99999860` | **PASS** |
| `ple_engram` dilated `conv1d` (`k=4, d=3`) | `M=11` prefill + `M=1` decode | `3.90e-03` | `0.99999868` | **PASS** |
| `qsa_sparse_attn` (full causal + sparse `budget=2`) | `M=15, H=16/2, D=256` | `9.77e-04` / `4.88e-04` | `0.9999986` | **PASS** |
| `nvfp4_moe` full layer (256 exp + FP8 shared, dual `s2`) | `M=1` persistent / `M=9` MMA | `4.62e-07` / `7.04e-07` | `0.9999986` / `0.9999918` | **PASS** |
| `lm_head_fp8` + 2-stage deterministic argmax | `V=8192, H=2048` | `1.91e-06` | `1.00000000` | **PASS** |
| `mhc` 4-stream mix & inject + Engram `_shift_right_ignore_eos` | `M=5, HC=4, H=2048` | `4.07e-03` / exact | `0.9999986` / exact | **PASS** |

### M1-B: Real Checkpoint End-to-End Parity vs PyTorch Oracle (`tests/verify_qwen4_parity.py`)

Prompt: `"The capital of France is"` (`[760, 6511, 314, 9338, 369]`), `willyb23/Qwen4-35B-A3B-NVFP4-FP8-Dense`.

| Checkpoint Stage | Cosine Sim vs Oracle | Max Abs Err | Mean Abs Err | Top-1 Token / Parity Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Layer 0** (GDN + mHC + 256-exp NVFP4 MoE) | **`0.999960`** | `1.56e-02` | `2.02e-04` | Exact layer parity |
| **Layer 1** (19.11 GiB Host PLE/Engram + GDN + MoE) | **`0.999952`** | `1.17e-02` | `3.35e-04` | Verifies 128-shard host Engram + dilated conv1d |
| **Layer 3** (QSA + RoPE + Block-4 Indexer + MoE) | **`0.999849`** | `1.76e-02` | `7.54e-04` | Verifies QSA head-interleaved gate + partial RoPE |
| **Final Hidden State (Layer 40)** | **`0.996055`** | `1.75e+00` | `1.90e-01` | After all 40 layers (norm=433.3) |
| **248,320 Logits — BF16 `lm_head`** | **`0.997412`** | `9.05e-01` | `1.38e-01` | Top-4 rank exact match (`#1 ' Paris' 17.575 vs 17.639`) |
| **248,320 Logits — FP8 `lm_head` (default)** | **`0.996985`** | `9.11e-01` | `1.50e-01` | Top-4 rank exact match (`#1 ' Paris' 17.567`); **first 44 greedy tokens bit-identical to BF16 `lm_head`!** |

### M1-C: Milestone 1 Bare-Metal L4 Performance & Memory (Unoptimized Baseline — No CUDA Graphs / Speculation Yet)

| Configuration / Benchmark | Measured Latency | Throughput | Peak VRAM (`cuMemGetInfo`) | Notes vs `llama.cpp b13492` Baseline |
| :--- | ---: | ---: | ---: | :--- |
| **`l4_qwen4_cli` FP8 `lm_head` (`tg64`, `ctx=5+64`)** | `18.19 ms/tok` | **`54.99 tok/s`** | **`20,631 MiB` (`1,932 MiB` free)** | Static slab: `19,875.3 MiB` weights + `226.6 MiB` states/8K KV + `41.8 MiB` scratch. Already matches `llama-bench tg128` (`53.73 tok/s`) with **0 CUDA Graphs** (~4 ms launch overhead)! |
| **`l4_qwen4_cli` BF16 `lm_head` (`tg64`, `ctx=5+64`)** | `20.17 ms/tok` | `49.58 tok/s` | `21,115 MiB` (`1,448 MiB` free) | `+1.98 ms/tok` matches exact `484 MiB / 264 GB/s` theoretical delta (`1.92 ms`). |
| **`l4_qwen4_cli` FP8 `lm_head` (`pp512`)** | **`1,059.38 ms`** | **`483.30 tok/s`** | **`20,631 MiB` (`1,932 MiB` free)** | **`1.95x` FASTER than `llama-bench pp512` (`247.57 tok/s`)** already in M1! |
| **`l4_qwen4_cli` FP8 `lm_head` (`tg128` @ `ctx=512+128`)** | `22.78 ms/tok` | `43.90 tok/s` | `20,631 MiB` (`1,932 MiB` free) | `+4.6 ms/tok` vs `ctx=64` cleanly pinpointed to sequential `block_reduce_sum` per KV position in M1 QSA kernel -> Milestone 2 FlashDecoding split-K fix! |
| **Cold Disk Load (11 shards, 93,300 GPU + 133 host tensors)** | `81.38s`–`110.9s` | — | — | Single-threaded safetensors `mmap` + `fadvise(DONTNEED)` (zero host OOM); Milestone 3 multi-stream direct HTTP loader targets <50s zero-disk boot. |

> **Exact M1 Active-Byte Roofline Diagnosis (for Milestone 2 Planning):**
> Exact per-token active memory read in `willyb23` (FP8 `lm_head`) = **`3,281 MiB` (`3.44 GB`)**: `1,340 MiB` FP8 dense + `769 MiB` BF16 mHC/routers/small (`654 MiB` is 81 BF16 mHC matrices!) + `566 MiB` NVFP4 routed experts + `486 MiB` FP8 `lm_head` + `120 MiB` GDN FP32 state R/W. At `264 GB/s`, the `M=1` GDDR6 hardware roof is **`13.03 ms/tok` (`76.7 tok/s`)** — M1 unoptimized is already at **71.6% of hardware speed-of-light**! Milestone 2 targets: (1) **CUDA Graphs** (`-3.5–4.0 ms/tok`), (2) **FlashDecoding split-K QSA** (kills `+4.6 ms` ctx scaling), (3) **On-the-fly FP8 mHC** (`-327 MiB` VRAM, `-1.24 ms/tok` -> `~11.8 ms/tok` / `~85 tok/s` non-spec!), and (4) **Speculative Decoding (`DFlash 2` / `Shortlist MTP`) + coalesced Tensor Core verification** to shatter the `M=1` bandwidth wall (`150–240+ tok/s`).

---

## Milestone 2 — L4 Speed Stack, NVFP4 QSA KV, DFlash2 Block-Diffusion & Head-to-Head vs `llama.cpp` (2026-12-19, live Colab L4 `sm_89`)

All measurements on the **same Google Colab NVIDIA L4** (`22,563.12 MiB` `cuMemGetInfo` total, CUDA 13.0, zero PyTorch, `libcuda` + `libcudart` only, `-arch=sm_89`). Model: `willyb23/Qwen4-35B-A3B-NVFP4-FP8-Dense` + `RadixArk/Qwen4-35B-A3B-Dflash2` (on-the-fly FP8 dense backbone `256.27 MiB` VRAM, host-RAM codebooks `242.50 MiB`).

### M2-A: Expanded Deterministic FP32 Kernel Unit Parity (`tests/test_kernels.cu`, 33/33 PASS, 0 warnings)

| New / Upgraded Kernel Primitive | Test Geometry | Max Abs Err | Cosine Sim / Exact | Status |
| :--- | :--- | ---: | ---: | :---: |
| `gemm_fp8_b128` (`e4m3_tc`, `mma.sync.m16n8k32`) | `M=37, N=256, K=512` | `1.0538e-03` | `0.99968425` | **PASS** |
| `gdn` speculative verify + batched 30-layer commit | `accept=5` | `0.0000e+00` | `1.00000000` | **PASS** |
| `qsa_flash_decode` BF16 Split-K (`sp=1` / `sp=29`) | `M=15` / `M=1` (58 CTAs) | `9.74e-04` / `4.84e-04` | `0.99999860` | **PASS** |
| `qsa_flash_decode` NVFP4 block-16 KV (`sp=29`) | `M=1` (58 CTAs) | `1.8729e-02` | `0.99502147` | **PASS** |
| `qsa_radix_sparse` (4-pass MSB 8-bit Radix Top-K) | `budget=2, m=14` | `4.7465e-04` | `0.99999861` | **PASS** |
| `nvfp4_moe` full layer (`M=1` / `M=5` hybrid / `M=19`) | 256 exp + FP8 shared | `4.79e-07`–`1.02e-06` | `0.99999182`–`0.99999862` | **PASS** |
| `lm_head_fp8_batch` + 2-stage `topk_logits` (`vocab_map`) | `M=7, V=8192, K=16` | — | `exact_batch_top16_map=1` | **PASS** |
| `dflash2_grouped_conv` (dynamic 2-tap, `gs=16`) | `M=8, H=2048, side=1` | `3.8948e-03` | `0.99999862` | **PASS** |
| `dflash2_flash_gqa` Split-K (`sp=3`, 48 CTAs) | `W=8, pos=6, M=8` | `9.7531e-04` | `0.99999866` | **PASS** |
| `bf16_gemv_coop_row` (1-row/CTA, 8 warps split-K) | `M=8, N=4, K=8192` | `2.3842e-07` | `1.00000000` | **PASS** |
| `fp8_coop_row` (1-row/CTA, 4 warps split-K) | `M=8, N=256, K=8192` | `4.7700e-04` | `0.99999866` | **PASS** |
| `fp8_gemv_k256` (16-lane half-warp, 0 dead lanes) | `M=8, N=256, K=256` | `2.4372e-04` | `0.99999860` | **PASS** |

### M2-B: Cold-L2 Kernel Profiling & Fixes (`profile_cold.cu` -> `profile_fixed.cu`)

| Operator (Cold L2, L4 `sm_89`) | Before | After | Speedup / Saved | Root Cause Fixed |
| :--- | ---: | ---: | ---: | :--- |
| `router [256×2048]` BF16 × 40 (`M=8`) | `10.08 ms` | **`0.61 ms`** | **`16.5×` (`-9.47 ms`)** | `M=8` fell into 4-CTA BF16 MMA (`BM=64` padding waste) -> `bf16_gemv_kernel<8>` |
| `block_inject [4×8192]` BF16 × 80 (`M=8` / `M=1`) | `3.96 / 0.42 ms` | **`0.60 / 0.23 ms`** | **`6.6× / 1.8×`** | 1-CTA × 2 chunks -> `bf16_gemv_coop_row_kernel` (8 warps split-K) |
| `mHC down [256×8192]` FP8 × 81 (`M=8` / `M=1`) | `2.55 / 0.89 ms` | **`1.01 / 0.82 ms`** | **`2.5× / 1.1×`** | 32 CTAs (26 SMs idle) -> `fp8_b128_gemv_coop_row_kernel` (256 CTAs) |
| `mHC up [8192×256]` FP8 × 81 (`M=8` / `M=1`) | `1.44 / 0.80 ms` | **`1.06 / 0.80 ms`** | **`1.4×`** | 50% dead warp lanes -> `fp8_b128_gemv_k256_kernel` (16-lane half-warp) |
| `MoE M=8` (56 unique exp, `99.1 MB`) × 40 | `17.92 ms` (`221 GB/s`) | **`16.95 ms` (`233.9 GB/s`)** | **`-0.97 ms`** | Hybrid `gu_coal` (`0.2731 ms`) + `dn_mma` (`0.1507 ms` vs `0.1736 ms` coal) |
| `DFlash2 Flash GQA` × 5 (`ctx=512` / `2048`) | `1.57 / 6.14 ms` | **`0.20 / 0.72 ms`** | **`7.9× / 8.5×`** | Sequential `block_reduce_sum` -> warp-per-Q-head Split-K (`48 CTAs`) |
| `topk_logits` (`M=7, V=248320, K=16`) | `2.794 ms` | **`0.126 ms`** | **`22.2×` (`-2.67 ms`)** | 7-CTA 16-pass scan -> 2-stage `dim3(32, 7) = 224` CTAs |

*(Reference cold-L2 baselines from `profile_cold.cu`: `FP8 b128 [8192×2048] × 83.75`: `M=1 = 5.67 ms (247.9 GB/s)`, `M=8 GEMV = 6.02 ms (233.4 GB/s)` vs `e4m3TC = 7.38 ms`; `lm_head FP8 (485 MiB)`: `M=1 = 2.034 ms (250.0 GB/s)`, `M=8 = 2.133 ms (238.4 GB/s)`; `GDN rec (2.1 MiB) × 30`: `M=1 = 0.50 ms (254.0 GB/s)`, `M=8 ro = 0.58 ms`.)*

### M2-C: Non-Speculative `M=1` Progression (`willyb23`, `ctx=8192`)

| Configuration | Slab / VRAM (`Used / Free`) | `paris` (5→63) | `pp512` / `tg128` | `pp2048` / `tg64` | `dijkstra` (26→191) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| M1 Baseline (BF16 mHC, no Graph, naive QSA) | `20,631 / 1,932 MiB` | `54.99 tok/s` | `483.30` / `43.90` | — | — | `+4.59 ms` ctx=512 penalty |
| S1: + FlashDecoding + Radix Top-K + `K_TILE=128` | `20,376 / 2,187 MiB` | `55.42 tok/s` | `580.70` / `54.91` | `575.18` / `52.18` | `55.02 tok/s` | Ctx=512 penalty cut to `+0.17 ms` |
| S2: + FP8 mHC + CUDA Graph + `e4m3` TC prefill | `20,062 / 2,501 MiB` | `61.36 tok/s` | `740.28` / `61.09` | `731.78` / `57.92` | `61.16 tok/s` | `cos=0.998957` vs S1; 100% bit-identical (`paris`/`dijkstra`/`math`) |
| S3: S2 + `NVFP4` block-16 QSA KV | **`19,948 / 2,615 MiB`** | `61.50 tok/s` | `736.98` / `60.82` | `719.14` / `56.91` | `61.23 tok/s` | KV `-115 MiB` at 8K (`160 -> 45 MiB`); `cos=0.998286` vs S1 |
| **E1: S2 + Coop/K256 GEMVs + `--max-chunk 512`** | `20,104 / 2,459 MiB` | **`63.82 tok/s`** | **`1,346.45` / `63.56`** | **`1,303.82` / `60.16`** | **`63.84 tok/s`** | **74.3% of `11.64 ms` byte roof; `5.44×` `llama-bench pp512`; `+0.07 ms` ctx penalty!** |

### M2-D: DFlash2 Tap A/B & Shortlist A/B (`l4-engine`, `willyb23` + `RadixArk/Qwen4-35B-A3B-Dflash2` FP8)

| Variant | VRAM (`Used / Free`) | `paris` (`AL`) | `pp512_tg128` (`AL`) | `pp2048_tg64` (`AL`) | `dijkstra` (`AL`) | `math` (`AL`) | `general` (`AL`) | Step Timing (`dijkstra`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Pre-fix C1 (`[19..35]`, naive GQA, Shortlist) | `20,372 / 2,191` | — (`2.27`) | — (`1.98`) | — | `39.33` (`~2.0`) | `40.01` | — | `draft=3.08 verify=52.0 commit=0.82 ms` |
| Pre-fix C2 (`[19..35]`, naive GQA, Full 248K) | `20,340 / 2,223` | — | `56.05` (`3.53`) | — | `43.55` (`2.60`) | — (`2.42`) | — | `draft=7.85–17.58 verify=50.8–53.1 ms` |
| **A1: Fixed `attn_in_next` `[20,24,28,32,36]`, Full 248K** | **`20,340 / 2,223`** | **`79.99` (`3.10`)** | **`199.21` (`8.00`)** | **`183.79` (`8.00`)** | **`136.91` (`5.39`)** | **`110.21` (`4.36`)** | **`63.64` (`2.54`)** | **`draft=4.69 verify=33.25 commit=0.81 ms`** |
| A2: Fixed `hc_mean` post `[19,23,27,31,35]`, Full 248K | `20,340 / 2,223` | `60.33` (`2.41`) | `95.86` (`3.97`) | `74.20` (`3.32`) | `75.15` (`2.97`) | `59.82` (`2.42`) | `41.91` (`1.68`) | `draft=4.75 verify=33.94 commit=0.75 ms` |
| A3: `attn_in_next` + 32 MiB Shortlist (`0..16383`) | `20,372 / 2,191` | `75.46` (`2.83`) | `75.05` (`2.98`) | `69.23` (`2.95`) | `94.58` (`3.54`) | `102.36` (`3.90`) | `54.20` (`2.10`) | `draft=2.31 verify=34.21 commit=0.87 ms` |
| **E2: A1 + `NVFP4` QSA KV + `max_seq=32,768` (`4×` ctx)** | **`20,380 / 2,183`** | `70.06` (`3.00`) | **`194.79` (`8.00`)** | **`169.63` (`7.75`)** | **`130.51` (`5.27`)** | **`110.69` (`4.47`)** | `59.06` (`2.38`) | `draft=4.76 verify=33.98 commit=0.81 ms` |

- **Tap A/B Verdict:** `attn_in_next` (`[20,24,28,32,36]`) achieved **`avg AL = 5.231`** vs `2.793` for `hc_mean` (**`+87.3%` higher acceptance**).
- **Shortlist A/B Verdict:** After the `22.2×` 2-stage `topk_logits` fix and `8.5×` FlashDecoding draft GQA fix, **Full 248K FP8 draft head (`4.58–5.53 ms`) beat naive `0..16383` Shortlist (`2.22–3.24 ms`) on every prompt** while freeing `32 MiB` VRAM. (`--dflash2-shortlist` remains optional for future frequency-ordered vocab tables.)
- **Cross-Variant Parity (`M=8` vs `M=1` Rounding Variance):** `A1`, `A2`, and `A3` generated **100% bit-identical** outputs to each other across all 4 prompts (`paris`, `dijkstra`, `math`, `general`). vs `M=1` S2: `math 192/192`, `dijkstra 152/192`, `general 19/192`, `paris 5/64` (BF16 rounding variance between `M=8` and `M=1` matmuls—not bit-exact `M=8` vs `M=1` equivalence).
- **Prefill (`A1`, `max_chunk=256`):** `pp512 = 1,100.70 tok/s` (`465.16 ms`), `pp2048 = 1,100.35 tok/s` (`1,861.22 ms`).

### M2-E: Head-to-Head vs `llama-server` (`b13492`, `CUDA0: NVIDIA L4`, Same VM, `ctx=8192`)

Verified `CUDA0: NVIDIA L4 (22563 MiB, 22369 MiB free)` via `llama-server --list-devices` and `nvidia-smi` (`19.5–20.4 GiB` VRAM active). `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` (`-ngl 99 -t 6 -fa 1 -ot per_layer_token_embd=CPU -c 8192`).

| Engine / Mode | VRAM (`Used / Free`) | `dijkstra` (26→192) | `math` (→192) | `pp512` (→128) | `paris` (5→64) | `pp512` Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `llama-server` No-Spec (`UD-IQ4_XS`) | `19,470 / 3,094 MiB` | `61.31 tok/s` | `63.64 tok/s` | `62.84 tok/s` | `63.28 tok/s` | **`1,449.99 tok/s`** (`560 tok`) |
| `llama-server` Built-in MTP (`n=3`) | `20,130 / 2,434 MiB` | `93.52 tok/s` (`133/171`) | `100.84 tok/s` (`136/163`) | `120.12 tok/s` (`95/95`) | **`91.77 tok/s`** (`43/58`) | `1,605.43 tok/s` (`560 tok`) |
| `llama-server` DFlash `Q8_0` | `20,376 / 2,188 MiB` | `83.18 tok/s` (`121/207`) | `83.34 tok/s` (`121/210`) | `124.11 tok/s` (`93/100`) | `90.73 tok/s` (`39/70`) | **`1,637.78 tok/s`** (`560 tok`) |
| `l4-engine` M=1 (`--max-chunk 512`) | `20,104 / 2,459 MiB` | `63.84 tok/s` | `63.72 tok/s` | `63.56 tok/s` | `63.82 tok/s` | `1,346.45 tok/s` (`512 tok`) |
| **`l4-engine` DFlash2 (`A1`, Full 248K)** | **`20,340 / 2,223 MiB`** | **`136.91 tok/s` (`1.46×` MTP)** | **`110.21 tok/s` (`1.09×` MTP)** | **`199.21 tok/s` (`1.61×` DFlash)** | `79.99 tok/s` (`0.87×` MTP) | `1,100.70 tok/s` (`chunk=256`) |

- **Note:** On the earlier `task-812` attempt, `llama-server` silently lacked `cu12` runtime libraries (`0 MiB` VRAM, ~9 tok/s CPU fallback); those numbers were discarded and never recorded. Only verified GPU runs (`task-832`) are logged above.

### M2-F: Post-Review Hardening & Regression Verification (`2026-12-19`, Live Colab L4 `sm_89`)

Applied all 4 code-review fixes (ping-pong event-synchronized `HostTableEngine` pinned buffers + `gather_embed_only` bounds checks; QSA `update_indexer_compressed_k_kernel` writing newly completed groups during `verify_readonly` for `pos >= 2048`; `dflash2_shortlist` default `false` + `--dflash2-shortlist` CLI flag; `max_prefill_chunk` clamping, duplicate mid-layer `copy_aux_hc_mean_kernel` removal, and `pos_ >= max_seq_len` loop guards) and upgraded `probes/colab_pack.py` to detached PID-1 execution with incremental base64 log polling.

- **Build:** `nvcc 13.0.88` / `g++ 13.3.0`, `-arch=sm_89`, `0` warnings (`test_kernels` + `l4_qwen4_cli`).
- **Parity Suite (`./build/test_kernels`):** **35/35 PASS** (all 33 M2 checks + 2 new regression tests):
  - `qsa_verify_readonly (slot3>budget)`: `max_abs=3.0518e-05`, `cos=1.00000000`, bit-exact `idx_k_tail` invariance during verify + exact `commit(n=5)`.
  - `host_tables_async_pingpong`: `async_6chunk_exact=1 (emb=1 ple=1 eo=1)` (6 back-to-back async `gather_and_upload` chunks + 4 `gather_embed_only` calls behind busy GPU delay kernels, zero inter-chunk host sync).

---

## Milestone 3A: Zero-Disk HTTP Streaming Loader, Zero-PyTorch `nanobind` Wheel & OpenAI SSE Server (`2026-12-19`, Live Colab L4 `sm_89`)

### M3A-A: Parity, Wheel Size & Zero-PyTorch Contract Verification

- **Build:** `nvcc 13.0.88` / `g++ 13.3.0`, `-arch=sm_89`, `0` warnings (`l4_core`, `test_kernels`, `test_http_stream`, `l4_qwen4_cli`, `_l4_engine`).
- **Kernel Parity Suite (`./build/test_kernels`):** **36/36 PASS** (added exhaustive `65,536`-value BF16 bit-exact check for branchless IEEE-754 integer `f32_to_fp8_e4m3_host`: `0` mismatches).
- **Local HTTP Range Fault-Injection Parity (`./build/test_http_stream`):** **PASS** — 100% bit-exact across all 5 `StreamTargetKind`s (`HOST_RAW`, `GPU_RAW`, `GPU_BF16_TO_F32`, `GPU_FP8_B128`, `GPU_FP8_PER_ROW`), `4 MiB` gap skipping over the wire, HTTP 302 cross-origin `Authorization` header stripping, and mid-stream TCP disconnect Range resume (`CURLE_PARTIAL_FILE`).
- **Precompiled `sm_89` Stable-ABI Wheel (`l4_engine-0.3.0-cp312-abi3-linux_x86_64.whl`):** **`0.90 MiB`** (`945,030 B`), installs in **`0.61s`**, zero JIT, verified `assert "torch" not in sys.modules` and `assert "transformers" not in sys.modules`, `22,369.125 MiB` clean free VRAM inside Python (`cuMemGetInfo`).
- **Zero-Disk Tokenizer & ChatML Parity:** `Qwen4Tokenizer.from_pretrained` fetched `tokenizer-compat/tokenizer.json`, `chat_template.jinja`, and `generation_config.json` directly over HTTPS (`0 B` disk); verified exact Qwen4 `README-tokenizer.md` prefix IDs and UTF-8 / emoji / CJK `StreamingDetokenizer` parity.

### M3A-B: Live Zero-Disk Cold Boot A/B (`willyb23/Qwen4-35B-A3B-NVFP4-FP8-Dense` + `RadixArk/Qwen4-35B-A3B-Dflash2`)

Skips `31,084` unused tensors (`2.43 GiB` `model.visual.*` / `mtp.*` / `input_scale`) over the wire; streams `39.90 GiB` Qwen4 (`77` coalesced Range segments) + `0.74 GiB` DFlash2 (`5` segments) straight into `MADV_HUGEPAGE` Host RAM + L4 `StaticVramSlab` with on-the-fly streaming FP8 strip quantization.

| Cold Boot Pipeline | Qwen4 Load | DFlash2 Load | Total Cold Boot | Sustained Throughput | Ephemeral Disk Used |
| :--- | ---: | ---: | ---: | ---: | ---: |
| M2 Baseline (HF Disk Download + Local `mmap`) | `~110s dl + ~138s load` | `~3s` | `~250s` | `~160 MB/s` eff. | `~43.5 GiB` |
| M3A-v1 (`8` streams, `std::vector` zero-fill, libm FP8) | `61.61s` | `2.97s` | `67.06s` | `663 MB/s` (`886` peak) | **`+0.0 MiB`** |
| **M3A-v2 (`12` streams, `HostBuffer` HugePage + bit-FP8)** | **`34.94s`** | **`3.38s`** | **`40.79s` (`6.1×`)** | **`1,169 MB/s` (`1,313` peak)** | **`+0.0 MiB`** |

### M3A-C: Live Python Engine & OpenAI-Compatible HTTP/SSE Server Throughput (Same Live L4 Run)

| Endpoint / Mode | Config | Decode Throughput | Prefill / TTFT | Avg Accept Len | Peak VRAM (`Used / Free`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen4Engine.generate` (`paris`, greedy) | DFlash2 FP8, `T=0.0` | `85.55 tok/s` | — | `3.14` | `20,342 / 2,221 MiB` |
| `Qwen4Engine.generate` (`dijkstra`, 192 tok) | DFlash2 FP8, `T=0.0` | **`155.69 tok/s`** | — | `6.16` | `20,342 / 2,221 MiB` |
| `Qwen4Engine.generate` (stochastic sampling) | `M=1` CUDA Graph, `T=0.7, K=20, P=0.95` | **`63.16 tok/s`** | — | `1.00` (exact seed) | `20,342 / 2,221 MiB` |
| `POST /v1/chat/completions` (`stream=false`) | DFlash2 FP8, `reasoning_effort="off"` | **`207.96 tok/s`** | `109.45 ms` (`328.9 tok/s`) | `8.000` | `20,352 / 2,211 MiB` |
| `POST /v1/chat/completions` (`stream=true` SSE) | DFlash2 FP8, `128` chunks, Fibonacci | **`138.35 tok/s`** | **`TTFT 117.0 ms`** (`114.4 ms pp`) | `5.458` | `20,352 / 2,211 MiB` |

---

## Milestone 3B (In Progress): Baseline & Cold-L2 `M=8` Kernel Shootout (`2026-12-19`, Live Colab L4 `sm_89`)

> **Status:** Measurements below (`M3B-A` baseline at commit `5f8890a` and `M3B-B` standalone kernel shootout) were recorded live on Colab L4. Implementation of the winning kernels, `M=8` draft/verify CUDA graphs, FP8 indexer keys, and two-tier `NVFP4KVGroup` paging is saved **uncompiled/unverified** on branch `wip/m3b-graphs-paging` (`5f0937d`) due to quota exhaustion; `DESIGN.md` remains synced to verified `master` until parity and live benchmarks pass.

### M3B-A: Zero-Disk Live Baseline (`5f8890a`, DFlash2 FP8, `--nvfp4-kv`, `max_seq=8192`)

`task-1178` used fixed token-ID prompts (`/tmp/m3b_suite.txt`, with `pp512_tg128` = `1000 + (i % 5000)` — not directly comparable in `AL`/`tok/s` to M2's real tokenized prompts). Load: `39.90 GiB` Qwen4 in `72.79s` (`561 MB/s`) / `74.03s` (`552 MB/s`) + `0.74 GiB` DFlash2 in `6.22s` / `6.69s` (`0 B` disk).

| Chunk Size | Slab / Scratch (`MiB`) | VRAM (`Used / Free`) | `paris` (5→63, `AL`) | `dijkstra` (26→191, `AL`) | `math` (23→191, `AL`) | `pp512_tg128` (`pp` / `tg`, `AL`) | `dijkstra` Step (`d / v / c ms`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `--max-chunk 256` | `20,028.00` / `66.00` | `20,226 / 2,337 MiB` | `149.07 tok/s` (`5.417`) | `209.84 tok/s` (`7.462`) | `208.35 tok/s` (`7.385`) | `1,146.21` / `41.29 tok/s` (`1.537`) | `4.52 / 29.63 / 0.85` |
| **`--max-chunk 512`** | `20,074.00` / `112.63` | `20,272 / 2,291 MiB` | `148.91 tok/s` (`5.417`) | `208.97 tok/s` (`7.462`) | `207.43 tok/s` (`7.385`) | **`1,418.27`** (`+23.7%`) / `41.01 tok/s` (`1.537`) | `4.55 / 29.76 / 0.85` |

### M3B-B: Clean Read-Only-Flush Cold-L2 Kernel Shootout (`task-1192`, Standalone Probe)

Using a read-only L2 flush (earlier dirty-write flushes in `task-1178` inflated absolute timings):

| Kernel / Shape | Current (`5f8890a`) | Candidates Tested (`ms`, `GB/s`) | Best Candidate |
| :--- | ---: | :--- | ---: |
| FP8 b128 `qkv/q_proj` `[8192×2048]` (`M=8`) | `0.0854 ms` (`196 GB/s`) | `coop2=0.0855` (`196`), `coop4=0.0923` (`182`) | **`smem=0.0777 ms` (`216 GB/s`)** |
| FP8 b128 `in_proj_z` `[4096×2048]` (`M=8`) | `0.0533 ms` (`157 GB/s`) | `coop2=0.0496` (`169`), `coop4=0.0511` (`164`) | **`smem=0.0450 ms` (`186 GB/s`)** |
| FP8 b128 `out/o_proj` `[2048×4096]` (`M=8`) | `0.0709 ms` (`118 GB/s`) | `coop2=0.0545` (`154`) | **`coop4=0.0496 ms` (`169 GB/s`)** |
| FP8 b128 `df2 gate/up` `[6144×2048]` (`M=8`) | `0.0694 ms` (`181 GB/s`) | `coop2=0.0681` (`185`), `coop4=0.0722` (`174`) | **`smem=0.0621 ms` (`203 GB/s`)** |
| FP8 b128 `df2 down` `[2048×6144]` (`M=8`) | `0.1044 ms` (`121 GB/s`) | `coop2=0.0852` (`148`) | **`coop4=0.0750 ms` (`168 GB/s`)** |
| BF16 `[32 / 256 / 640 × 2048]` (`M=1`) | `0.0057 / 0.0089 / 0.0145 ms` | — | **`coop=0.0046 / 0.0082 / 0.0141 ms`** |
| BF16 `[32 / 256 / 640 × 2048]` (`M=8`) | `0.0276 / 0.0282 / 0.0348 ms` | — | **`coop=0.0073 / 0.0124 / 0.0194 ms`** |
| NVFP4 MoE `gate_up` (`M=8`, 56 exp) | `v1=0.2761 ms` (`239.2 GB/s`, `×40=11.05`) | — | **`v2=0.2722 ms` (`242.6 GB/s`, `×40=10.89`)** |
| NVFP4 MoE `down` (`M=8`, 56 exp) | `mma=0.1551 ms` (`213.0 GB/s`, `×40=6.20`) | `v2_232=0.1515` (`218.0 GB/s`) | **`v2_174=0.1414 ms` (`233.6 GB/s`, `×40=5.66`)** |

**Rejected in `task-1178` (`profile_m3b_ops.cu`, relative dirty-flush comparison only):** `m16_e4m3` lost to `gemv` on all 5 FP8 `M=8` shapes (`0.1330` vs `0.1203`, `0.0813` vs `0.0740`, `0.1089` vs `0.0894`, `0.1039` vs `0.0942`, `0.1800` vs `0.1409 ms`); fused MMA `gate_up` lost to `gu_coal` (`0.4206`/`0.4384` vs `0.3395 ms`); `m16_tc` `lm_head` lost to `cur` (`M=8: 2.3291` vs `2.2634 ms`; `M=7: 2.3205` vs `2.2538 ms`).

### M3B-C: Verified Milestone 3B Build, Parity & Zero-Disk Live Speed (`2026-12-19`, Live Colab L4 `sm_89`)

Fixed `HostBuffer::alloc` → `resize` in `qwen4_runner.cu` and `test_kernels.cu`, compiled cleanly with `nvcc 13.0.88` / `g++ 13.3.0` (`-arch=sm_89`, **0 warnings**). Zero-disk HTTP cold boot hit a new best of **`29.67s` (`1,377 MB/s`)** Qwen4 + **`2.79s`** DFlash2 = **`32.46s` total** (`+0.0 MiB` disk; Run 1 `32.44s + 2.98s`, Run 3 `31.11s + 2.21s`).

- **Kernel Parity (`./build/test_kernels`, `task-1332`):** **40/40 PASS** (added 4 M3B checks):
  - `qsa_2tier_paged+fp8_idx (cold spill)`: **`max_abs=0.0000e+00 | cos=1.00000000`**
  - `nvfp4_moe full layer (M=8)`: `max_abs=7.2421e-07 | cos=0.99999723`
  - `fp8_b128_smem_evict (M=8,1024x2048)`: `max_abs=9.7254e-04 | cos=0.99999863`
  - `fp8_b128_coop4_evict (M=8,1024x4096)`: `max_abs=1.9100e-03 | cos=0.99999858`
- **Full-Model Bit-Exact Greedy Parity (`task-1349`, `paris` / `dijkstra` / `math` / `pp2560`):**
  - `Graphs ON vs OFF`: **`64/64`, `192/192`, `192/192`, `64/64` EXACT** (`100%` bit-identical!)
  - `Flat 8K vs 2-Tier Cold Spill (hot=2048 tok)`: **`64/64`, `192/192`, `192/192`, `64/64` EXACT** (`100%` bit-identical across live 40-layer cold spillover!)

**Live Zero-Disk Throughput (`DFlash2 FP8`, `--max-chunk 512`, `--nvfp4-kv`, FP8 idx keys, `M=8` draft/verify graphs + async commit):**

| Run / Config | Slab / VRAM (`Used / Free`) | `paris` (`AL`) | `dijkstra` (`AL`) | `math` (`AL`) | `general` (`AL`) | `pp512_tg128` (`pp` / `tg`, `AL`) | `pp2048_tg64` (`pp` / `tg`, `AL`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 `E2` Reference (`chunk=256`, no graphs) | `20,151` / `20,380 / 2,183` | `70.06` (`3.00`) | `130.51` (`5.27`) | `110.69` (`4.47`) | `59.06` (`2.38`) | `—` / `194.79` (`8.00`) | `—` / `169.63` (`7.75`) |
| **M3B Flat `8K` (`task-1340`, `m2_*`)** | **`20,068` / `20,294 / 2,269`** | `68.83` (`2.615`) | **`153.56`** (`+17.7%`, `5.514`) | **`120.28`** (`+8.7%`, `4.341`) | **`64.37`** (`+9.0%`, `2.317`) | **`1,513.31` / `214.63`** (`+10.2%`, `8.000`) | **`1,451.83` / `197.55`** (`+16.5%`, `8.000`) |
| **M3B Auto 2-Tier `1M` (`1,048,576` tok)** | **`21,770` / `21,996 / 567`** | — | **`135.16`** (`127 tok`, `4.962`) | — | — | **`1,477.70` / `213.72`** (`8.000`) | — |

- **vs `llama-server` (`b13492`, `M2-E`):** `m2_dijkstra` **`153.56` = `1.64×` MTP (`93.52`) / `1.85×` DFlash `Q8_0` (`83.18`)**; `m2_math` **`120.28` = `1.19×` MTP (`100.84`)**; `m2_pp512_tg128` **`214.63` = `1.73×` DFlash `Q8_0` (`124.11`)**.
- **Apples-to-Apples vs `M3B-A` (`5f8890a`, `--max-chunk 512`, `fix_*` fixed IDs):** `fix_paris`: `136.86 tok/s` (`AL=4.769`, `draft=4.36 verify=28.78 commit=0.80 ms`); `fix_dijkstra`: `208.97 →` **`218.57 tok/s`** (`+4.6%`, `AL=7.462` identical, `draft=4.55→4.35 verify=29.76→28.29 commit=0.84 ms`); `fix_math`: `207.43 →` **`227.61 tok/s`** (`+9.7%`, `AL=7.680`, `draft=4.55→4.35 verify=30.01→28.26 commit=0.84 ms`); `fix_pp512_tg128`: `pp 1,418.27 →` **`1,493.06 tok/s`** (`+5.3%`), `verify 32.07 →` **`28.20 ms`** (`-12.1%`, `-3.87 ms/step`; `tg=198.38 tok/s` with `AL=6.842`, not directly comparable in `tg` to `AL=1.537`).

### M3B-D: `M=8` Draft/Verify CUDA Graph Ablation (`task-1349`, Identical Greedy Outputs)

| Mode (`max_seq=8192`, `chunk=512`, `nvfp4-kv`) | VRAM (`Used / Free`) | `paris` (`d / v / c ms`) | `dijkstra` (`d / v / c ms`) | `math` (`d / v / c ms`) | `pp2560` (`pp` / `v ms`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Graphs OFF (`--no-cuda-graph`) | `20,266 / 2,297 MiB` | `66.75` (`4.42 / 30.99 / 0.76`) | `148.14` (`4.48 / 31.43 / 0.80`) | `116.15` (`4.50 / 31.97 / 0.79`) | `1,383.86` / `35.57` |
| **Graphs ON (default)** | `20,294 / 2,269 MiB` | **`68.08`** (`4.36 / 30.33 / 0.77`) | **`152.53`** (`4.40 / 30.44 / 0.81`) | **`118.99`** (`4.42 / 31.13 / 0.80`) | **`1,393.55` / `34.81`** |

- **`M=8` Draft/Verify Graphs Win:** **`+2.0%`–`+3.0%`**, saving **`0.72–1.07 ms/step`** for `+28 MiB` VRAM with **100% bit-exact tokens**.

### M3B-E: Two-Tier `NVFP4KVGroup` Cold KV Spill & Live `1M`-Token Context (`task-1340` & `task-1349`)

| Config | Tier-1 Hot VRAM / Tier-2 Host | VRAM (`Used / Free`) | Prompt (`pp` tok/s) | Decode (`tg` tok/s, `AL`) | Step (`d / v / c ms`) |
| :--- | :--- | :--- | ---: | ---: | :--- |
| Flat `8K` (`task-1340`) | `8,192 tok` VRAM only | `20,294 / 2,269 MiB` | `pp2560`: `1,410.84` | `126.71` (`31 tok`, `6.167`) | `5.27 / 34.57 / 0.83` |
| Forced 2-Tier `16K` (`task-1340`) | `hot=2,048 tok` + `0.09 GiB` Host | `20,260 / 2,303 MiB` | `pp2560`: `1,340.51` (`-5.0%`) | `138.64` (`31 tok`, `6.000`) | `4.72 / 34.65 / 0.89` |
| Forced 2-Tier `16K` (`task-1340`) | `hot=2,048 tok` + `0.09 GiB` Host | `20,260 / 2,303 MiB` | `pp6144`: `1,033.81` (`3×` ring) | `88.60` (`31 tok`, `4.625`) | `4.52 / 37.79 / 0.85` |
| Forced 2-Tier `8K` (`task-1349`, parity) | `hot=2,048 tok` + `0.04 GiB` Host | `20,270 / 2,293 MiB` | `pp2560`: `1,310.21` (`-6.0%` vs `1,393.55`) | `151.96` (`63 tok`, `6.700`) | `4.48 / 35.28 / 0.92` |
| **Auto 2-Tier `1M` (`1,048,576` tok)** | **`hot=253,952 tok` + `5.62 GiB` Host** | **`21,996 / 567 MiB`** | `pp512`: **`1,477.70`** | **`213.72`** (`127 tok`, `8.000`) | `3.85 / 31.45 / 0.95` |

- **Note:** `max_seq=1,048,576` auto-sized Tier-1 VRAM hot ring to `253,952` tokens (`63,488` groups) + `5.62 GiB` `MADV_HUGEPAGE` Host RAM + `330 MiB` FP8 indexer keys while leaving `567 MiB` VRAM headroom and preserving `97.7%–99.6%` of `8K` `pp512`/`tg128` speed!

---

## Milestone 3C: P0 Hardening, `T > 0` DFlash2 Rejection Sampling & `2.48×` FP8 Prefill (`2026-12-19`, Live Colab L4 `sm_89`)

Base commit: `49d5d2f` (`nvcc 13.0.88` / `g++ 13.3.0`, `-arch=sm_89 -march=cascadelake`, **0 warnings**). Also fixed a live CDN tail-straggler stall observed in `task-1557` (seg `76/77` trickling at `~167 KiB/s` because `LOW_SPEED_LIMIT` was `1 KiB/s / 30s`) by adding adaptive low-speed tail retry (`1 MiB/s / 8s` attempts 1–2, `256 KiB/s / 15s` attempts 3–4, `1 KiB/s / 30s` attempts 5–6) with a fresh `curl_easy_init()` handle on retry.

### M3C-A: Parity, Safety, Packaging & Hardened Server Checks

- **Local Python P0 Suite (`python tests/test_python_p0.py`):** **7/7 PASS** in `2.234s` (O(n) sliding-window `StreamingDetokenizer` linear scaling + UTF-8/special exactness, `_RollingStopMatcher`, Bearer auth, body/token/sampling caps, queue bound `429`, exception isolation `500`, SSE happy path).
- **Kernel Parity Suite (`./build/test_kernels`, `task-1557`):** **43/43 PASS** (added 3 M3C checks):
  - `m3c_exception_safety`: `slab_throw=1 oob_throw=1 -> PASS`
  - `m3c_dflash2_reject_sample`: `lowT_exact=1 q_norm=1 mc_tvd=0.00520 -> PASS` (40K-trial Monte Carlo exact Leviathan/Chen rejection sampling)
  - `fp8_pq_splitk8 (M=128,256x8192)`: `max_abs=2.5918e-02 | cos=0.99968250 -> PASS`
- **HTTP Range Streaming Parity (`./build/test_http_stream`, `task-1557` & `task-1586`):** **PASS** — added spoofed `Content-Range` rejection (`[test_http_stream] Spoofed Content-Range rejection PASS!`), plus all 5 `StreamTargetKind`s, gap skip, 302 auth strip, and TCP-drop resume bit-exact (fixed `test_http_stream.cpp` `GPU_FP8_PER_ROW` to multiply by `1.0f / sc` matching `http_stream_loader.cpp`).
- **Wheel (`l4_engine-0.3.1-cp312-abi3-linux_x86_64.whl`, `task-1586`):** **`1.12 MiB`** (`1,171,645 B`), `requires-python = ">=3.12"` aligned with `cp312`, `-march=cascadelake` (optional `-DL4_PORTABLE_CPU=ON`), zero `torch`/`transformers`, `vram_free_mib = 22,369.125`.

### M3C-B: Prefill Cold-L2 Profiler & Shootout (`task-1517`, `task-1539`)

Baseline prefill breakdown (`probes/profile_pp512.cu`, before M3C Phase 3 edits):

| Op (Cold L2) | `PP512` (`tasks=361`, `1.41×`) | `PP1024` (`tasks=622`, `2.43×`) |
| :--- | ---: | ---: |
| `moe_gate_up` (`×40`) | `68.88 ms` (`1.7220`) | `96.84 ms` (`2.4211`) |
| `moe_down` (`×40`) | `36.61 ms` (`0.9153`) | `58.38 ms` (`1.4595`) |
| `fp8 mhc256` (`×80`) | **`45.35 ms` (`0.5669`)** | `47.14 ms` (`0.5893`) |
| `gdn_recur` (`×30`) | `24.45 ms` (`0.8149`) | `52.98 ms` (`1.7661`) |
| `fp8 8kx2k` (`×40`) | `23.95 ms` (`0.5988`) | `43.76 ms` (`1.0940`) |
| `fp8 2kx4k` (`×40`) | `13.38 ms` (`0.3345`) | `25.68 ms` (`0.6420`) |
| `gdn_conv1d` (`×30`) | `8.16 ms` (`0.2719`) | `17.73 ms` (`0.5910`) |
| `moe_reduce` / `build_tasks` / `moe_act` (`×40`) | `2.99 / 1.43 / 1.39 ms` | `5.78 / 2.26 / 2.61 ms` |
| **Accounted Total** | **`226.59 ms` (`2,259.6 tok/s` ceiling)** | **`353.18 ms` (`2,899.4 tok/s` ceiling)** |

Standalone cold-L2 shootout (`task-1539`, pre-quantized double-buffered `uint4` `pq64` + deterministic `SPLIT_K=8`, `MT=32` MoE prefill):

| Kernel / Shape | Baseline (`ms`) | Candidates (`ms`) | Selected (`ms`, Speedup) |
| :--- | ---: | :--- | ---: |
| `qkv/q [8192×2048]` `M=512` (`×40`) | `0.5929` (`23.72`) | `pq64x128=0.3366`, `pq128x64=0.3229` | **`pq64=0.3299` (`1.80×`)** |
| `z [4096×2048]` `M=512` (`×30`) | `0.3371` (`10.11`) | `pq64x128=0.1831`, `pq128x64=0.1840` | **`pq64=0.1787` (`1.89×`)** |
| `out/o [2048×4096]` `M=512` (`×40`) | `0.3325` (`13.30`) | `pq64x128=0.2096`, `pq128x64=0.2191` | **`pq64=0.2048` (`1.62×`)** |
| `mhc_d [256×8192]` `M=512` (`×80`) | `0.5610` (`44.88`) | `pq64=0.1418`, `pq64x128=0.1613`, `pq128x64=0.1749` | **`sk8=0.0964` (`5.82×`, `-37.17 ms`)** |
| `mhc_u [8192×256]` `M=512` (`×80`) | `0.1034` (`8.27`) | `pq64x128=0.0867`, `pq128x64=0.0894` | **`pq64=0.0804` (`1.29×`)** |
| `sh_gu [512×2048]` `M=512` (`×80`) | `0.1473` (`11.78`) | `pq64x128=0.0490`, `pq128x64=0.0515`, `sk=0.0536` | **`pq64=0.0444` (`3.32×`)** |
| `sh_dn [2048×512]` `M=512` (`×40`) | `0.0551` (`2.21`) | `pq64x128=0.0437`, `pq128x64=0.0454` | **`pq64=0.0406` (`1.36×`)** |
| **Total Dense FP8 `M=512`** | **`114.27 ms`** | `pq64x128` / `pq128x64` rejected (dynamic SMEM, mostly slower) | **`46.06 ms` (`2.48×`, `-68.21 ms`)** |
| MoE Prefill `M=512` (`×40`) | `cap16 (361)`: `105.87` | `gu=1.7239 dn=0.9228` vs `cap32: gu=1.7224 dn=0.9283` | `cap32 (256)`: `106.02 ms` (`~1.00×`) |
| **MoE Prefill `M=1024` (`×40`)** | `cap16 (622)`: `173.82` | `cap16: gu=2.7913 dn=1.5543` vs `cap32: gu=2.2260 dn=1.2349` | **`cap32 (366)`: `138.44 ms` (`1.26×`, `-35.38 ms`)** |

### M3C-C: End-to-End Zero-Disk Benchmarks (`probes/bench_qwen4.py`, `task-1557`)

Zero-disk HTTP loads during `task-1557` ran at `435–452 MB/s` (`90.50–93.87s` Qwen4 + `7.04–7.41s` DFlash2, `0 B` disk; CDN ingress slower than `task-1349`'s `1,377 MB/s`).

| Config (`max_seq=8192`, `nvfp4-kv`, `df2=FP8`) | Slab / VRAM (`Used / Free`) | Prompt | `pp` (`ms` / `tok/s`) | `tg` (`tok` / `tok/s`, `AL`) | Step (`d / v / c ms`) |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `chunk=512` (`bench_qwen4.py`) | `20,080` / `20,306 / 2,257` | `paris` (`5`) | `25.51 ms` (`196.02`) | `63` / `69.34` (`2.615`) | `4.31 / 29.75 / 0.76` |
| `chunk=512` (`bench_qwen4.py`) | `20,080` / `20,306 / 2,257` | `dijkstra` (`26`) | `70.87 ms` (`366.88`) | `191` / **`149.26`** (`5.306`) | `4.38 / 30.26 / 0.80` |
| `chunk=512` (`bench_qwen4.py`) | `20,080` / `20,306 / 2,257` | `math` (`45`) | `81.49 ms` (`552.19`) | `191` / `115.54` (`4.152`) | `4.39 / 30.65 / 0.79` |
| `chunk=512` (`bench_qwen4.py`) | `20,080` / `20,306 / 2,257` | `general` (`35`) | `77.19 ms` (`453.42`) | `191` / `57.16` (`2.054`) | `4.41 / 30.64 / 0.76` |
| `chunk=512` (`bench_qwen4.py`) | `20,080` / `20,306 / 2,257` | `pp512_tg128` | `276.51 ms` (**`1,851.66`**, `+22.4%` vs M3B) | `127` / **`216.02`** (`8.000`) | `4.60 / 31.20 / 0.84` |
| `chunk=512` (`bench_qwen4.py`) | `20,080` / `20,306 / 2,257` | `pp2048_tg64` | `1,151.42 ms` (**`1,778.67`**, `+22.5%` vs M3B) | `63` / `177.44` (`7.444`) | `5.21 / 33.30 / 0.84` |
| `chunk=512` flat (spill parity ref) | `20,080` / `20,306 / 2,257` | `pp2560_tg64` | `1,486.52 ms` (`1,722.14`) | `63` / `164.81` (`6.889`) | `5.23 / 34.19 / 0.84` |
| `chunk=512` 2-tier (`hot=2048`) | `20,056` / `20,270 / 2,293` | `pp2560_tg64` | `1,582.30 ms` (`1,617.90`) | `63` / `155.21` (`6.400`) | `4.50 / 34.42 / 0.91` |
| **`chunk=1024`** (`scratch=222.38`) | `20,182` / `20,408 / 2,155` | `pp512_tg64` | `264.82 ms` (**`1,933.38`**) | `63` / `209.61` (`8.000`) | `4.58 / 32.02 / 0.85` |
| **`chunk=1024`** (`scratch=222.38`) | `20,182` / `20,408 / 2,155` | `pp1024_tg64` | `524.81 ms` (**`1,951.19`**) | `63` / `207.82` (`8.000`) | `4.84 / 32.09 / 0.85` |
| **`chunk=1024`** (`scratch=222.38`) | `20,182` / `20,408 / 2,155` | `pp2048_tg64` | `1,098.17 ms` (**`1,864.91`**, `+28.5%` vs M3B) | `63` / `176.54` (`7.444`) | `5.22 / 33.48 / 0.84` |

- **Spill Parity (`bench_qwen4.py`):** `[SPILL PARITY] flat vs 2tier(hot=2048) pp2560 exact=64/64`.

### M3C-D: Live Python `0.3.1` Wheel — `T > 0` DFlash2 Rejection Sampling & Hardened SSE (`task-1586`)

Zero-disk load: `91.50s (447 MB/s)` Qwen4 + `8.53s` DFlash2 (`0 B` disk); VRAM `20,306 / 2,257 MiB` free.

| Check / Endpoint | Config | Result / Throughput | Avg Accept Len | Notes |
| :--- | :--- | ---: | ---: | :--- |
| Overlong prompt (`8193 > 8192`) | `Qwen4Engine.generate_ids` | Raised `ValueError` | — | Process survives cleanly (no `std::exit(1)`) |
| `Qwen4Engine.chat` (`dijkstra`, 192 tok) | DFlash2, `T=0.7, K=20, P=0.95, seed=42` | **`119.84 tok/s`** (`1.90×` vs `M=1` `63.16`) | `4.432` | `pp=532.0 tok/s`, valid typed Python |
| `Qwen4Engine.chat` (`math`, 128 tok) | DFlash2, `T=0.7, K=20, P=0.95, seed=7` | **`157.09 tok/s`** (`2.49×` vs `M=1` `63.16`) | `5.955` | `pp=577.3 tok/s`, valid derivation |
| `GET /v1/models` (no auth) | `api_key` configured | **`401 Unauthorized`** | — | Bearer `hmac.compare_digest` enforced |
| `POST /v1/chat/completions` (`temp=-1.0`) | `api_key` configured | **`400 Bad Request`** | — | Strict sampling parameter validation |
| `POST /v1/chat/completions` (`stream=true`) | Auth + `T=0.7`, Fibonacci | **`229.79 tok/s`** (`200 OK`) | `8.000` | `prefill_ms=72.46`, `decode_ms=139.25`, exact output |

---

## Milestones 4A–4C: Safety Hardening, Dynamic L2 Shortlist, Adaptive Verify, Dual-Stream Commit, Prefix Caching & `sm_89` Kernels (`2026-12-21`, Live Colab L4 `sm_89`)

Base commits: `1f4256f` + `f9f35b8` (`tokenizers>=0.20,<1.0` required for `0.x` `Tokenizer.encode`/`decode` API; `1.0.0` moved them to `CompiledTokenizer`). Built cleanly on Colab L4 (`nvcc 13.0.88`, `g++ 13.3.0`, driver `580.82.07`, `-arch=sm_89 -march=cascadelake`, **0 warnings**). Also added in-process runtime A/B toggles (`set_dflash2_enabled`, `set_dflash2_adaptive_verify`, `set_dflash2_shortlist`, `set_use_cuda_graph`, `has_shortlist_buffers`) so multi-variant sweeps keep weights resident in VRAM.

### M4-A: Parity, Safety & Packaging Verification

- **Python P0 Suite (`python3 tests/test_python_p0.py`):** **9/9 PASS** (`2.061s` on Colab L4, `2.239s` locally) — added `test_rolling_stop_holdback_no_prefix_leak` and `test_reasoning_effort_null_defaults_off`.
- **Kernel Parity Suite (`./build/test_kernels`):** **56/56 (`16/16` suites) PASS** (added 11 M4 checks, all `cos = 0.9999986`–`1.00000000`):
  - `bf16_small_n_prefill (64,4,2048)` / `(64,32,2048)`: `max_abs=2.3842e-07` / `4.7684e-07`, `cos=1.00000000`
  - `fp8_swapped_tc_m{3,5,8} (256x512)`: `max_abs=4.4505e-04`–`4.8248e-04`, `cos=0.99999859`–`0.99999864`
  - `lm_head_swapped_tc_shortlist (7,128)`: `max_abs=1.4901e-08`, `cos=1.00000000`
  - `hc_inject_add_and_norm (M=4,8192)`: `max_abs=0.0000e+00`, `cos=1.00000000`
  - `gdn_conv1d_prefill_par (M=64)` / `gdn_conv1d_state_par (M=64)`: `max_abs=0.0000e+00`, `cos=1.00000000`
  - `gdn_chunk16_wy_out (M=64)` / `gdn_chunk16_wy_state (M=64)`: `max_abs=3.0518e-05` / `2.6077e-08`, `cos=1.00000000`
  - `qsa_p0_1_wraparound (reject->M=1)`: **`max_abs=0.0000e+00`, `cos=1.00000000`** (Group 0 overwritten in Tier-1 `hot_ring[0]` by rejected `M=8` verify; monotonic `high_water_g` triggers cold spill from `host_kv`)
  - `dflash2_selector_conf_7`: `conf_g0=0.1442 conf_s0=0.0427`
- **HTTP Range Fault-Injection (`./build/test_http_stream`):** **PASS** (all 5 `StreamTargetKind`s, gap skip, 302 auth strip, mid-stream TCP-drop resume, spoofed `Content-Range` rejection).
- **Wheel (`l4_engine-0.3.1-cp312-abi3-linux_x86_64.whl`):** **`1,502,682 B` (`1.5 MiB`)**, zero `torch`/`transformers`, `22,369.125 MiB` clean free VRAM.

### M4-B: Cold-L2 Shootouts & "Verify -> Measure -> Keep" Rejections

**1. Prefill Cold-L2 Profiler (`probes/profile_pp512.cu`, `PP512` / `PP1024`):**

| Op (Cold L2) | M3C `PP512` | **M4 `PP512`** | M4 `PP1024` | Speedup / Verdict |
| :--- | ---: | ---: | ---: | :--- |
| `moe_gate_up` (`×40`) | `68.88 ms` | **`62.78 ms`** | `71.58 ms` | **`1.10×` (`-6.10 ms`) — KEEP** |
| `moe_down` (`×40`) | `36.61 ms` | **`27.31 ms`** | `35.85 ms` | **`1.34×` (`-9.30 ms`) — KEEP** |
| `moe_act` / `reduce` / `build_tasks` (`×40`) | `5.81 ms` | `5.97 ms` | `10.86 ms` | Neutral |
| `gdn_conv1d` (`×30`) | `8.16 ms` | **`2.60 ms`** | **`3.98 ms`** | **`3.14×` (`-5.56 ms`) — KEEP** |
| `gdn_recur` (`×30`, scalar `chunk=16` WY) | `24.45 ms` | `136.95 ms` | `273.71 ms` | **`0.18×` (REVERTED — local-mem spill + extra scalar FLOPs)** |
| `gdn_recur` (`×30`, seq restored) | `24.45 ms` | **`25.24 ms`** | **`54.02 ms`** | Restored (`-111.7 ms` vs `chunk=16`) |
| `fp8 8kx2k` (`×40`) | `23.95 ms` | **`12.17 ms`** | `23.77 ms` | **`1.97×` (`-11.78 ms`) — KEEP** |
| `fp8 2kx4k` (`×40`) | `13.38 ms` | **`7.18 ms`** | `12.46 ms` | **`1.86×` (`-6.20 ms`) — KEEP** |
| `fp8 mhc256` (`×80`) | `45.35 ms` | **`6.60 ms`** | `12.77 ms` | **`6.87×` (`-38.75 ms`) — KEEP** |
| `bf16` small-N (`inj4x8k`+`ab32x2k`+`shg1x2k`) | `~30–35 ms` | **`6.50 ms`** | `13.18 ms` | **`~5×` — KEEP** |
| `hc_norm 8k` (`×81`) | (unprofiled) | **`2.98 ms`** | `5.50 ms` | Accounted |
| **Accounted Total (w/ seq GDN)** | `226.59 ms` | **`159.34 ms` (`3,213 tok/s` ceiling)** | **`243.98 ms` (`4,197 tok/s` ceiling)** | **`-67.25 ms` accounted vs M3C!** |

**2. `M=8` FP8 & `lm_head` Cold-L2 / L2-Pinned Shootout (`probe_m8.cu`):**

| Shape (`M=8` / `M=7`) | `swapped_tc` (`ms`, `GB/s`) | Previous Best (`ms`, `GB/s`) | Delta | Final Dispatch Decision |
| :--- | ---: | ---: | ---: | :--- |
| `qkv/q_proj [8192×2048]` (`×40`) | `0.1041` (`×=4.17`, `161`) | **`smem_ev=0.0774`** (`×=3.10`, `217`) | `+1.07 ms` | `smem_evict` |
| `in_proj_z [4096×2048]` (`×30`) | `0.0580` (`×=1.74`, `145`) | **`smem_ev=0.0449`** (`×=1.35`, `187`) | `+0.39 ms` | `smem_evict` |
| `out/o_proj [2048×4096]` (`×40`) | `0.0734` (`×=2.94`, `114`) | **`coop4=0.0493`** (`×=1.97`, `170`) | `+0.97 ms` | `coop_row` |
| `mhc_down [256×8192]` (`×81`) | `0.1127` (`×=9.13`, `19`) | **`coop4=0.0245`** (`×=1.98`, `86`) | `+7.15 ms` | `coop_row` (4-CTA starvation avoided) |
| **`mhc_up [8192×256]` (`×81`)** | **`0.0152`** (`×=1.23`, `138`) | `k256=0.0185` (`×=1.50`, `113`) | **`-0.27 ms`** | **`swapped_tc` (`K<=512 && N>=2048`)** |
| `sh_gu [512×2048]` (`×80`) | `0.0319` (`×=2.56`, `33`) | **`coop4=0.0130`** (`×=1.04`, `81`) | `+1.52 ms` | `coop_row` |
| **`sh_dn [2048×512]` (`×40`)** | **`0.0119`** (`×=0.48`, `88`) | `smem_ev=0.0126` (`×=0.50`, `83`) | **`-0.03 ms`** | **`swapped_tc` (`K<=512 && N>=2048`)** |
| `df2_gu [6144×2048]` (`×10`) | `0.0834` (`×=0.83`, `151`) | **`smem_ev=0.0617`** (`×=0.62`, `204`) | `+0.22 ms` | `smem_evict` |
| `df2_dn [2048×6144]` (`×5`) | `0.1119` (`×=0.56`, `112`) | **`coop4=0.0742`** (`×=0.37`, `169`) | `+0.19 ms` | `coop_row` |
| Full 248K `lm_head` (`M=8`, cold) | `2.2095` (`230`) | **`batch_ev=2.0420`** (`249`) | `+0.17 ms` | `batch_kernel<8, true>` |
| **16K L2 Shortlist (`M=7`, L2)** | **`0.0424`** (`791 GB/s`) | `batch_no=0.0997` (`337 GB/s`) | **`-0.0572 ms` (`2.35×`)** | **`swapped_tc<false>`** |

### M4-C: End-to-End Live Colab L4 Benchmarks (After Optimal Dispatch Fix, `max_seq=8192`, `nvfp4-kv`)

Zero-disk load best: `30.60s (1,335 MB/s)` Qwen4 + `2.81s` DFlash2 = `33.41s` total (`+0.0 MiB` disk).

| Variant (`chunk=512`, `VRAM Used/Free`) | `paris` (`AL`, `d/v/c ms`) | `dijkstra` (`AL`, `d/v/c ms`) | `math` (`AL`, `d/v/c ms`) | `general` (`AL`, `d/v/c ms`) | `pp512_tg128` (`pp` / `tg`, `AL`) | `pp2048_tg64` (`pp` / `tg`, `AL`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M=1` Non-Spec (`20,014 / 2,549`) | `64.84` | `65.11` | `65.01` | `64.93` | `2,329.41` / `64.27` | `2,171.62` / `60.95` |
| Fixed `M=8`, Full 248K (`20,306 / 2,257`) | `112.06` (`3.88`, `4.99/28.90/0.52`) | `153.00` (`5.47`, `5.10/29.44/0.53`) | `126.46` (`4.44`, `5.11/29.88/0.52`) | `64.56` (`2.26`, `5.11/29.78/0.51`) | **`2,401.78`** / `219.57` (`8.00`) | `2,188.36` / `179.65` (`7.44`) |
| **Adaptive `M*`, Full 248K (`20,326 / 2,237`)** | **`124.40`** (`3.44`, `4.83/22.21/0.49`) | **`156.82`** (`4.62`, `5.00/23.87/0.50`) | `136.13` (`3.84`, `5.00/22.93/0.49`) | `88.65` (`2.25`, `4.93/20.30/0.48`) | `2,362.08` / `211.32` (`7.65`) | `2,196.77` / `184.54` (`7.67`) |
| **Adaptive `M*` + 16K L2 Shortlist (`20,358 / 2,205`)** | `120.81` (`2.95`, `2.53/21.34/0.60`) | `142.06` (`3.57`, `2.62/22.15/0.60`) | **`138.21`** (`3.43`, `2.62/21.92/0.60`) | **`92.06`** (`2.09`, `2.59/19.91/0.59`) | `2,308.02` / `229.75` (`7.65`) | `2,164.88` / `188.68` (`6.70`) |
| **Fixed `M=8` + 16K L2 Shortlist (`20,338 / 2,225`)** | `102.86` (`3.26`, `2.64/28.53/0.61`) | `132.35` (`4.29`, `2.73/29.20/0.61`) | `127.91` (`4.15`, `2.74/29.59/0.61`) | `69.13` (`2.24`, `2.74/29.43/0.60`) | `2,325.39` / **`236.26`** (`8.00`) | `2,176.27` / **`203.93`** (`7.75`) |

- **`chunk=1024` Prefill (Fixed/Adaptive Full, `20,418–20,428 / 2,135–2,145 MiB` free):** `pp512 = 2,385.70 tok/s` (`214.61 ms`), **`pp1024 = 2,487.07 tok/s`** (`411.73 ms`, `+27.5%` vs M3C), **`pp2048 = 2,316.25 tok/s`** (`884.19 ms`, `+24.2%` vs M3C).
- **2-Tier Cold Spill Parity (`pp2560`, `hot=2048`):** **`[SPILL PARITY] flat vs 2tier(hot=2048) pp2560 exact=64/64`** (`pp=1,951.56`, `tg=170.95 tok/s`).
- **vs `llama-server b13492` (`M2-E`):** `paris` **`124.40`** = **`1.36×` MTP (`91.77`)**; `dijkstra` **`156.82`** = **`1.68×` MTP (`93.52`)** / **`1.89×` DFlash (`83.18`)**; `math` **`138.21`** = **`1.37×` MTP (`100.84`)**; `pp512_tg128` **`236.26`** = **`1.90×` DFlash (`124.11`)**; `pp512` prefill **`2,401.78`** = **`1.47×` DFlash (`1,637.78`)**.

### M4-D: Single-Load Wheel Verification — In-Process Toggles, Prefix Reuse, Host Checkpoint & `T=0.7` Sampling

One zero-disk cold boot (`31.71s @ 1,289 MB/s` Qwen4 + `3.12s` DFlash2, `20,312 / 2,251 MiB` free, zero `torch`/`transformers`):

| Check | Result | Notes |
| :--- | :--- | :--- |
| Toggle `DF2_full_fixed` (`489→32`) | `pp=2,572.9 tok/s`, `tg=146.38 tok/s` (`AL=5.500`) | Resident VRAM toggle, 0 re-download |
| Toggle `DF2_full_adaptive` (`489→32`) | `pp=2,471.1 tok/s`, `tg=143.79 tok/s` (`AL=4.714`) | Resident VRAM toggle |
| Toggle `DF2_sl_adaptive` (`489→32`) | `pp=2,402.0 tok/s`, **`tg=166.45 tok/s`** (`AL=4.714`) | `+15.8%` vs `DF2_full_adaptive` |
| Toggle `DF2_sl_fixed` (`489→32`) | `pp=2,408.8 tok/s`, **`tg=161.85 tok/s`** (`AL=5.500`) | `+10.6%` vs `DF2_full_fixed` |
| Toggle `M1_non_spec` (`489→32`) | `pp=2,489.6 tok/s`, `tg=64.10 tok/s` | Resident VRAM toggle |
| **Zero-VRAM Prefix Reuse** (`485+4` tok) | `full_pp=196.53 ms` → **`inc_pp=21.43 ms` (`9.2×`)**, **`exact=32/32`** | Strict prefix match skips prefill |
| **1-Slot Host-RAM Checkpoint** (`~72 MiB`) | `save=50.61 ms`, **`restore=17.33 ms`**, `ck_pp=22.17 ms`, **`exact=32/32`** | Bit-exact snapshot restore |
| **`T=0.7` DFlash2 Rejection Sampling** (`dijkstra`, 128 tok) | **`tg=159.98 tok/s` (`AL=5.000`, `2.50×` `M=1`)**, `pp=481.8 tok/s` | `top_p=0.95, top_k=20, seed=42` |

---

## Milestones 4C.1, 4C.2 & 4D-P1 (`MoE-Spec`) — Verified on Live Colab L4 (`sm_89`)

**Date:** 2026-12-21 | **Base:** `39c7841` (working tree: merged Track A 4C.1/4C.2 + Track B 4D-P1 `MoE-Spec`) | **Toolchain:** CUDA `13.0.88`, `g++ 13.3.0`, `-arch=sm_89 -march=cascadelake` (**0 warnings**) | **Wheel:** `l4_engine-0.3.1-cp312-abi3-linux_x86_64.whl` (`1,629,771 B` / `1.55 MiB`, zero `torch`/`transformers`, `22,369.125 MiB` clean free VRAM).

### 1. Deterministic Unit Parity (`task-673`)
- **`python3 tests/test_python_p0.py`:** **`10/10` PASS** (`2.062s` on Colab L4, `2.204s` on Windows) — includes `test_thinking_special_tokens_stripped_by_detokenizer` and HTTP `413` small-body drain + `Connection: close` fix.
- **`./build/test_kernels`:** **`ALL 18 KERNEL PARITY SUITES PASSED!`** (86 individual FP32 checks, 0 spills on all new kernels):

| New 4C.1 / 4C.2 / 4D-P1 Kernel Check | Register / SMEM Footprint | Parity Result |
| :--- | :--- | :--- |
| `gdn_chunk32_tc_{out,state}` (`M=64, 128, 75`) | `80` regs, `48,384 B` SMEM, `0` spills | `max_abs=6.10e-05..6.10e-04`, `cos=0.99999218..0.99999612` |
| `lm_head_nvfp4_shortlist (7, 256)` | `61` regs, `2,048 B` SMEM, `0` spills | `cos=0.995501`, `max_abs=5.35e-02`, `top16_recall=0.929` |
| `df2_split_qkv_norm_rope_{q,k,v}` | `35` regs, `528 B` SMEM, `0` spills | `max_abs=0..7.81e-03`, `cos=1.00000000` |
| `df2_swiglu_packed (8, 6144)` | `24` regs, `0 B` SMEM, `0` spills | `max_abs=1.95e-03`, `cos=0.99999862` |
| `df2_conv_s1_rmsnorm_{res_out,res_in,m_start1}` | `40` regs, `32 B` SMEM, `0` spills | `max_abs=0..1.56e-02`, `cos=0.99999981..1.00000000` |
| `qsa_m8_dedup_{bf16,nvfp4,paged}` (dense & sparse) | `184–186` regs, `8,192 B` SMEM, `0` spills | `max_abs=7.45e-09..6.10e-05`, `cos=1.00000000` |
| `qsa_fa2_tc_{bf16,nvfp4,paged}` (dense & sparse, `M=64`) | `64–72` regs, `30,976 B` SMEM, `0` spills | `max_abs=1.95e-03`, `cos=0.99999829..0.99999871` |
| `moe_spec` (`B=0`, `B=24` Token0/cap/eff/FP32-ref, `B=32 exact=3`, `B=64`) | `33` regs, `5,264 B` SMEM, `0` spills | Token0/exact: `0.0000e+00`, `cos=1.00000000`; `B=24` full-layer ref: `7.51e-07`, `cos=0.99999726`, `nan=0` |

### 2. Cold-L2 Kernel Shootouts (`task-678`, `profile_pp512` + `probe_4cd`) — "Verify → Measure → Keep" Verdicts

| Shootout (`sm_89` Cold L2) | Baseline | Candidate | Speedup / Verdict |
| :--- | ---: | ---: | :--- |
| **`qsa_fa2_bf` vs `qsa_base_bf` (`×10` layers, `PP512`)** | `9.73 ms` | **`2.63 ms`** (`fp4: 2.70 ms`) | **`3.70×` — KEEP (`use_qsa_fa2=true`)** |
| **`qsa_fa2_bf` vs `qsa_base_bf` (`×10` layers, `PP1024`)** | `37.00 ms` | **`8.54 ms`** (`fp4: 8.62 ms`) | **`4.33×` — KEEP** |
| **`qsa_fa2_bf` vs `qsa_base_bf` (`×10` layers, `PP2048`)** | `149.09 ms` | **`31.44 ms`** (`fp4: 31.07 ms`) | **`4.74×` (`-117.65 ms`) — KEEP** |
| `gdn_tc32` vs `gdn_seq` (`×30` layers, `PP512/1024/2048`) | `23.94 / 47.67 / 111.46 ms` | `35.90 / 71.53 / 148.10 ms` | `0.67× / 0.67× / 0.75×` — **DISABLE DEFAULT (`use_gdn_tc=false`)** *(48 KiB SMEM -> 1 CTA/SM)* |
| **NVFP4-28K vs FP8-16K L2 Shortlist (`M=7, H=2048`)** | `0.0422 ms` (`32.00 MiB`, `759 GB/s`) | **`0.0566 ms`** (`31.50 MiB`, `557 GB/s`; **`0.0579 ms`** post-64MB thrash) | **KEEP (`dflash2_shortlist_nvfp4=true`)** *(`+14 µs` for `1.75×` vocab, 98% L2 retention)* |
| `QSA M=8 dedup` vs baseline (`×10`, `pos=512 / 2048`) | `0.70 / 2.23 ms` | `0.77 / 3.21–3.68 ms` | `0.90× / 0.61–0.69×` — **REVERTED DISPATCH** *(185 regs -> 1 CTA/SM; 1.18 MiB NVFP4 KV already L2-resident)* |

**Expanded Cold-L2 Prefill Breakdown (All Ops Accounted, `gdn_seq` + `qsa_fa2`):**
- **`PP512` (`169.49 ms` accounted -> `3,021 tok/s` ceiling):** MoE `96.18 ms` (`gate_up 62.85`, `down 27.33`, `reduce 3.14`, `act 1.52`, `build 1.34`), `gdn_seq 23.94 ms`, FP8 dense `25.03 ms` (`8kx2k 11.49`, `2kx4k 7.02`, `mhc256 6.52`), `mHC` elem `12.86 ms` (`mix_mean 5.73`, `inj_norm 4.12`, `hc_norm 3.01`), BF16 small `6.45 ms`, `qsa_fa2 2.63 ms`, `gdn_conv1d 2.43 ms`, `lm_head 2.01 ms`, `df2_mat_kv 0.97 ms`, `qsa_idx16 0.09 ms`.
- **`PP1024` (`258.57 ms` accounted -> `3,960 tok/s` ceiling):** MoE `116.59 ms` (`366` tasks = `1.43×` of 256 experts), `gdn_seq 47.67 ms`, FP8 dense `45.61 ms`, `mHC` elem `25.43 ms`, BF16 small `13.07 ms`, `qsa_fa2 8.54 ms`, `gdn_conv1d 3.50 ms`, `lm_head 2.01 ms`, `df2_mat_kv 1.67 ms`.
- **`PP2048` (`507.57 ms` accounted -> `4,035 tok/s` ceiling):** MoE `193.31 ms` (`631` tasks = `2.46×`), `gdn_seq 111.46 ms`, FP8 dense `84.58 ms`, `mHC` elem `61.99 ms`, `qsa_fa2 31.44 ms` *(down from `149.09 ms`!)*, BF16 small `24.88 ms`, `gdn_conv1d 7.71 ms`, `df2_mat_kv 3.24 ms`, `lm_head 2.01 ms`.

### 3. Single-Load Live End-to-End A/B Sweep (`task-704`, Zero-Disk Wheel, 0 Re-Downloads)

**One zero-disk cold boot (`chunk=2048`, `ctx=8192`, NVFP4 KV, FP8 idx, NVFP4-28K L2 shortlist):** `31.44s @ 1,300 MB/s` Qwen4 (`39.90 GiB`, `93,300/93,300`, `0 B` disk) + `2.75s` DFlash2 (`0.74 GiB`) = **`36.28s` total**; slab `20,422.00 MiB` (`weights=19,807.68`, `states=119.13`, `scratch=461.44`), live peak **`20,676 / 22,563 MiB` (`1,887 MiB` free)**.

- **Live Qwen4 `<think>`/`</think>` Split Verification (`reasoning_effort='low'`):** `think_start_id=248068, think_end_id=248069`; both non-stream and SSE stream cleanly separated `reasoning_content='17 * 23 = 391.'` (`len=14`) and `content='391'` (`len=3`, `finish=stop`) → **PASS**.

#### 3A. Prefill A/B (`--max-chunk 2048`, All `EXACT` First Token)

| Prefill Configuration | `pp512` (`ms`) | `pp1024` (`ms`) | `pp2048` (`ms`) | Verdict |
| :--- | ---: | ---: | ---: | :--- |
| Base (seq GDN + scalar QSA) | `2,407.0` (`212.7`) | `2,564.1` (`399.4`) | `2,350.4` (`871.4`) | Baseline |
| **`+ QSA FA2-TC (seq GDN)` [NEW DEFAULT]** | **`2,520.2` (`203.2`)** | **`2,846.5` (`359.7`)** | **`2,832.3` (`723.1`)** | **`+20.5%` on `pp2048`, `+51.9%` vs M3C — KEEP** |
| `+ GDN TC-32 + QSA FA2-TC` | `2,402.2` (`213.1`) | `2,736.1` (`374.2`) | `2,692.3` (`760.7`) | Confirms `use_gdn_tc=false` |

#### 3B. Exact 4C.1 / 4C.2 Decode A/B (`B=0`, Resident VRAM Toggles, `exp` = Real Unique Experts/Layer)

| Exact Decode Variant | `paris` | `dijkstra` | `math` | `general` | `pp512` | `pp2048` | Avg `d/v/c` (`ms`) & `exp` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `M=1 Non-Spec (side=OFF)` | `65.92` | `66.19` | `66.15` | `66.10` | `65.50` | `62.10` | `M=1` CUDA Graph (`side=ON: 66.16–66.45`) |
| `Fixed M=8 Full (side=OFF, ov_full=OFF)` | `110.58` | **`150.92`** | `109.80` | `70.59` | `220.42` | `191.57` | `5.0–5.5 / 29.4–33.1 / 0.62`, **`exp=29.1–33.8`** |
| `Fixed M=8 Full (side=ON, ov_full=OFF)` | `108.84` | `148.54` | `107.92` | `69.32` | `216.54` | `188.47` | `v=+0.55–0.64 ms/step` → **`use_side_stream=false`!** |
| `Fixed M=8 Full (side=ON, ov_full=ON)` | `109.55` | `147.28` | `107.52` | `69.00` | `215.59` | `188.56` | Confirms `overlap_commit_full_head=false` |
| `Adaptive M* Full (EMA, side=ON)` | `116.67` | `133.92` | `111.62` | `88.25` | `205.06` | `179.92` | `4.9–5.5 / 21.6–33.2 / 0.61`, `exp=19.6–32.8` |
| **`Adaptive M* + NVFP4-28K SL (side=ON)`** | **`135.96`** | `142.44` | **`120.16`** | **`90.99`** | `220.90` | `192.97` | `2.54–3.14 / 21.2–32.9 / 0.60`, `exp=19.1–33.0` |
| **`Fixed M=8 + NVFP4-28K SL (side=ON)`** | **`125.76`** | `143.51` | `117.94` | `72.24` | **`231.92`** | **`199.15`** | `+22.3%` `paris` / `+8.4%` `dijkstra` vs FP8-16K! |

*(Note: Live `side=OFF` default saves an additional `~0.55–0.64 ms/step` / `+1.5–2%` over the `side=ON` rows above. NVFP4-28K outperforms FP8-16K significantly on Fixed `M=8` — `paris 125.76 vs 102.86`, `dijkstra 143.51 vs 132.35` — and lifts `Adaptive paris` to `135.96 tok/s`, `+9.3%` over M4B/C `124.4`.)*

#### 3C. Milestone 4D-P1: Opt-In `MoE-Spec` Ablation (`--moe-spec-budget`, NVFP4-28K SL, `side=ON`, vs `B=0` Exact Ref)

> **Key Hardware Finding — Real Qwen4 Temporal Expert Locality (`29–34` unique experts at `M=8`, NOT `56`):**
> Live GPU counters (`d_moe_spec_stats_`) proved 8 consecutive speculative tokens activate only **`29.1–33.9` unique experts/layer** (`19.1–24.8` under Adaptive `M*`). At `M=8`, NVFP4 MoE reads are only `~8.8–9.5 ms` (~30% of verify), while **`~20 ms` (67%) of verify is dense FP8 + `lm_head` + `mHC` + GDN + QSA + launch overhead**. Thus `B=32` only prunes ~1–3 experts/layer (`-0.3 to -0.6 ms/step`), whereas `B=24` delivers **`-1.51 to -2.40 ms/step`** real verify latency savings.

| `MoE-Spec` Variant (`NVFP4-28K SL`) | `paris` (`pfx`) | `dijkstra` (`pfx`) | `math` (`pfx`) | `general` (`pfx`) | `pp512` (`pfx`) | `pp2048` (`pfx`) | `verify ms` (`dijkstra`/`pp2048`) | `exp` (`act/tot`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `B=0` Exact (Fixed M=8) | `125.76` (ref) | `143.51` (ref) | `117.94` (ref) | `72.24` (ref) | `231.92` (ref) | `199.15` (ref) | `30.06 / 33.90` | `29.3–33.9` |
| `B=0` Exact (Adaptive M*) | `135.96` (ref) | `142.44` (ref) | `120.16` (ref) | `90.99` (ref) | `220.90` (ref) | `192.97` (ref) | `23.58 / 32.94` | `19.1–33.0` |
| `B=40 exact=1` (Fixed) | `126.09` (`64/64`) | **`170.57`** (`148/192`) | `117.02` (`22/192`) | `66.52` (`31/192`) | `231.22` (`128/128`) | `198.71` (`64/64`) | `30.13 / 33.93` | `29.0–32.7 / 33.2` |
| `B=40 exact=1` (Adaptive) | `135.41` (`64/64`) | `163.12` (`63/192`) | `125.74` (`159/192`) | **`98.66`** (`120/192`) | `218.70` (`128/128`) | `192.27` (`64/64`) | `25.11 / 33.03` | `19.3–32.0 / 32.5` |
| `B=32 exact=1` (Fixed) | `133.38` (`64/64`) | `143.87` (`42/192`) | `131.38` (`15/192`) | `64.91` (`31/192`) | `232.82` (`128/128`) | `202.17` (`64/64`) | `29.95 / 33.26` | `27.6–30.3 / 33.4` |
| `B=32 exact=1` (Adaptive) | **`147.58`** (`64/64`) | `158.01` (`158/192`) | `129.96` (`106/192`) | `92.95` (`139/192`) | `221.29` (`128/128`) | `193.17` (`64/64`) | `24.70 / 32.86` | `19.2–30.2 / 33.3` |
| `B=24 exact=1` (Fixed) | `86.88` (`5/64`) | `148.51` (`63/192`) | **`149.80`** (`15/192`) | `69.19` (`12/192`) | `231.79` (`33/128`) | `200.66` (`64/64`) | **`28.55 / 31.50`** | `23.4–24.0 / 34.1` |
| `B=24 exact=1` (Adaptive) | `146.14` (`64/64`) | **`166.17`** (`63/192`) | `136.58` (`26/192`) | `91.75` (`36/192`) | **`233.34`** (`33/128`) | `203.13` (`64/64`) | **`25.25 / 31.08`** | `18.4–24.0 / 33.8` |
| `B=32 Conf-Gated` (Adaptive) | `137.52` (`33/64`) | **`170.40`** (`63/192`) | `132.93` (`106/192`) | `92.40` (`139/192`) | `221.42` (`128/128`) | `184.31` (`30/64`) | `25.53 / 32.56` | `19.1–31.3 / 32.6` |
| `B=32 Conf-Gated` (Fixed) | `133.82` (`64/64`) | `155.43` (`63/192`) | `131.67` (`15/192`) | `66.02` (`31/192`) | `231.31` (`128/128`) | **`204.52`** (`64/64`) | `29.93 / 32.86` | `27.6–32.2 / 33.7` |

- **`T=0.7` Stochastic Rejection Sampling (`Adaptive + SL`):** `B=0` (`dijkstra 146.56`, `AL=3.969`, `exp=22.2/22.2`; `math 105.72`, `AL=2.826`) vs `B=32` (`dijkstra 137.15`, `AL=3.882`, `exp=22.2/22.7`; `math 102.33`, `AL=2.681`). Because Adaptive `M*` already caps `exp ≈ 21–23 < 32`, `MoE-Spec` remains **strictly opt-in (`--moe-spec-budget 0` default = 100% exact)**; `B=32` Adaptive is the cleanest quality/speed opt-in point (valid typed Python + algebra, `64/64` `paris`, `128/128` `pp512`, `158/192` `dijkstra`), while `B=24` Adaptive delivers the largest real verify-latency drop (`-1.5 to -2.4 ms/step`).
