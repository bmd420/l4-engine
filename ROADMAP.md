# ROADMAP.md — `l4-engine` Technical Audit & L4 Speed-of-Light Plan

> **Audit Baseline:** Commit `ea1598e` (Milestones 1–3C complete)  
> **Implementation Status:** **Milestones 4A, 4B, 4C, 4C.1, 4C.2, and 4D Priority 1 (`MoE-Spec`) implemented & live-verified on Google Colab L4 (`sm_89`)** — `0` warnings, **`18/18` CUDA kernel parity suites** (86 checks), **`10/10` Python P0 tests**, live Qwen4 `<think>`/`</think>` splitting verified, single-load zero-disk A/B sweep logged in `BENCHMARKS.md`.  
> **Key Empirical Paradigm Shift (Live 4C.1/4C.2/4D-P1 Run):** Live GPU expert counters proved Qwen4-35B-A3B only activates **`29.1–33.9` unique experts/layer at `M=8`** (`19.1–24.8` under Adaptive `M*`) — NOT `~56`. At `M=8`, NVFP4 MoE reads are only `~9 ms` (~30% of verify), while **`~20 ms` (67%) of verify is dense FP8 + `lm_head` + `mHC` + GDN + QSA + launch overhead**. Future exact decode gains lie primarily in squeezing FP8 dense/mHC/draft overhead rather than deeper MoE pruning.  
> **Target Silicon:** Google Colab NVIDIA L4 (`AD104`, `sm_89`, 58 SMs, `22,563 MiB` total / `22,369 MiB` clean free VRAM, `48 MiB` L2 / `33 MiB` persisting max, `264 GB/s` sustained GDDR6, `1.89 TB/s` L2, `120 TFLOPS` FP16/BF16→FP32, `240 TFLOPS` FP8→FP32, 72W TDP, 6-core Cascade Lake host / 52 GiB RAM, PCIe Gen3 `6.21 GB/s` HtoD / `13.18 GB/s` DtoH).  
> **Priority Order:** **4A → 4B → 4C (100% Exactness First)** → **4D (Opt-In `MoE-Spec` & Next Models)**.  
> **Operating Contract:** Every change MUST obey `AGENTS.md` ("Verify → Measure → Keep"): deterministic FP32 unit parity first, live Colab L4 cold-L2 & end-to-end measurement logged to `BENCHMARKS.md`, zero PyTorch in runtime, revert anything without a clear measured win.

---

## 1. Executive Evaluation of Milestones 1–3C (`ea1598e`)

### What Was Done Right
- **Zero-PyTorch bare-metal discipline:** Single `cuMemCreate`/`cuMemMap` static VRAM slab (`22,369 MiB` clean free VRAM inside Python), zero runtime JIT, `1.12 MiB` precompiled `-arch=sm_89 -march=cascadelake` `cp312-abi3` wheel.
- **Verification rigor:** `43/43` deterministic FP32 kernel unit parity checks (`tests/test_kernels.cu`), `cos=0.9974` 40-layer real-checkpoint PyTorch oracle parity (`tests/verify_qwen4_parity.py`), `100%` bit-exact CUDA-Graph vs non-graph and Flat vs 2-Tier-Spill parity.
- **Zero-disk streaming cold boot:** Multi-stream `dlopen("libcurl.so.4")` HTTP Range loader with header-first gap coalescing (`2.43 GiB` unused `visual`/`mtp` skipped over the wire), streaming strip FP8 quantization, `MADV_HUGEPAGE` host tables, and adaptive tail-straggler retry (`32.46s @ 1,377 MB/s` best, `+0.0 MiB` disk).
- **Speculative decoding milestones:** Empirically caught the DFlash2 `attn_in_next` tap (`[20,24,28,32,36]`, `AL=5.23` vs `2.79`) and landed mathematically exact `T > 0` Leviathan/Chen rejection sampling (`120–157 tok/s` at `T=0.7`).
- **Head-to-head leads vs `llama.cpp` (`b13492`):** Already `1.64×–1.85×` faster than `llama-server` on coding decode (`dijkstra` `153.6` vs `93.5` MTP / `83.2` DFlash) and `1.13×–1.19×` faster on `pp512` (`1,852–1,951` vs `1,638 tok/s`).

### Critical Gaps Identified by Line-by-Line Audit
1. **7 confirmed bugs & safety holes** (Section 2), led by a silent Tier-1 paged KV hot-ring corruption bug after rejected speculative verify, missing `dtype`/`nbytes` validation causing silent VRAM slab overflow on `nvidia/Qwen4-35B-A3B-NVFP4`, uncaught worker-thread exceptions (`std::terminate`), a process-global mutable GPU scratch singleton, an `L2::evict_first` bug sabotaging L2 shortlist pinning, and an `11,520`-launch `bf16` prefill bottleneck.
2. **Large unharvested L4 decode speed headroom** (Section 3 & 4):
   - `M=1` sits **`4.03 ms` (+34.6%) above L4's GDDR6 byte roof** (`15.66` vs `11.63 ms/tok`) due to `~1,430` serial kernel launches/token and un-evicted/un-vectorized GEMVs.
   - `M=8` DFlash2 verify sits **`6.03 ms` above roof** (`30.26` vs `24.23 ms`), **all `33 MiB` of L4 persisting L2 sits idle**, and fixed `M=8` verification actually **regresses `-10.5%` below `M=1` on `general` prompts** (`57.2` vs `63.8 tok/s`) because MoE burns `~17 ms` verifying ~56 unique experts for low-confidence tail slots.
3. **Large unharvested L4 prefill speed headroom** (Section 3 & 4):
   - `PP512` (`276.5 ms`, `1,852 tok/s`) has `~86 ms` (31%) completely unprofiled in `probes/profile_pp512.cu`, hiding a `~35 ms` `11,520`-launch `bf16` small-N bug, scalar SIMT QSA attention, sequential 2,048-barrier GDN recurrence (`24.5 ms`), `4.3×`-slow 32-CTA `gdn_conv1d` (`8.16 ms`), and `16.7%`-occupancy NVFP4 MoE prefill (`106 ms`).

---

## 2. Confirmed Bugs & Correctness / Safety Defects

### P0-1: Silent Tier-1 Paged NVFP4 KV Hot-Ring Corruption After Rejected Speculative Verify
- **Locations:** [qsa_sparse_attn.cuh](csrc/kernels/qsa_sparse_attn.cuh#L134-L155), [qsa_sparse_attn.cuh](csrc/kernels/qsa_sparse_attn.cuh#L916-L966), [qwen4_runner.cu](csrc/runtime/qwen4_runner.cu#L1165-L1258)
- **Failure mechanism:**
  - During `verify_readonly`, `store_qsa_kv_paged_kernel` writes all 8 speculative tokens (`pos_ .. pos_ + 7`) straight into `hot_ring[(dst_pos >> 2) % hot_groups]` before acceptance is determined.
  - At the wrap boundary (e.g., `hot_groups = 512` = `2,048` tokens, `pos_ = 2044`), verifying `2044..2051` writes Group `512` into `hot_ring[0]`, **overwriting Group 0 (tokens `0..3`, the BOS / attention sink)**.
  - If only `accepted = 1` token is accepted (`pos_ -> 2045`) and a subsequent step runs `M = 1` (e.g., final token of `max_new_tokens` at [qwen4_runner.cu](csrc/runtime/qwen4_runner.cu#L1096) or `forward_tokens(..., 1)`), `max_written_g = 2045 >> 2 = 511 < hot_groups (512)` -> `need_cold_spill` evaluates to **`false`**. Similarly, past wraparound (`pos_ = 2563`), `hot_start = max_written_g + 1 - hot_groups` evaluates to `129`, treating clobbered slots `129..130` as valid Tier-1 hot data.
  - Attention then **silently reads rejected speculative garbage from `hot_ring`** instead of committed KV from `host_backing`.
- **Required fix (Milestone 4A):**
  - Track `int qsa_high_water_g_ = -1;` per runner (reset to `-1` in `reset()`, monotonically updated to `std::max(qsa_high_water_g_, (pos + M - 1) >> 2)` on every paged KV write including `verify_readonly`).
  - Drive `need_cold_spill = (high_water_g >= kv.hot_groups)`, `hot_start = std::max(0, high_water_g + 1 - kv.hot_groups)`, and `can_graph_m1` / `can_graph_ver` (`high_water_g < qsa_hot_groups_`) from `qsa_high_water_g_` (alternatively, stage speculative verify KV for groups beyond committed `pos_` in a tiny 3-group scratch tail outside `hot_ring` and copy only accepted groups on commit).
  - Add a deterministic regression test in `tests/test_kernels.cu`: write `2,044` tokens (`hot_groups = 512`), run rejected `M = 8` `verify_readonly` (`accept = 1`), then run `M = 1` attending to Group 0 and verify bit-exact match vs flat KV.

### P0-2: Missing `dtype`/`nbytes` Validation (Silent VRAM Slab Overflow) + Uncaught Thread Throw + Pinned Leaks
- **Locations:** [safetensors_loader.cpp](csrc/core/safetensors_loader.cpp#L308-L482), [safetensors_loader.cpp](csrc/core/safetensors_loader.cpp#L513-L529), [safetensors_loader.cpp](csrc/core/safetensors_loader.cpp#L653-L1050), [dflash2_loader.cpp](csrc/core/dflash2_loader.cpp#L204-L306)
- **Failure mechanisms:**
  1. `resolve_qwen4_stream_target` and the local `mmap` loader do not verify `e.dtype` or `e.nbytes()` against destination slab sizes, nor bounds-check `sh_idx` (`0..127`) or `exp_id` (`0..255`). Pointing `l4-engine` at the official `nvidia/Qwen4-35B-A3B-NVFP4` repo (where dense projections are `BF16`, `2×` wider than `F8_E4M3`) silently overflows `StaticVramSlab` across adjacent weight tensors.
  2. The parallel header-fetch thread pool ([safetensors_loader.cpp](csrc/core/safetensors_loader.cpp#L518-L529)) does not catch exceptions inside worker threads; any transient HTTP failure calls `std::terminate()` and crashes the Python/Colab process.
  3. `pinned_stage` (`safetensors_loader.cpp:653`) and `pinned` (`dflash2_loader.cpp:205`) are raw pointers that leak if any `throw` occurs mid-load.
- **Required fix (Milestone 4A):**
  - Validate exact `e.dtype` and `e.nbytes()` on every tensor target; throw `std::runtime_error` with tensor name/expected/got on mismatch; bounds-check `sh_idx`, `exp_id`, and `layer_idx`.
  - When a dense projection (`in_proj_qkv`, `in_proj_z`, `out_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `shared_expert.*`) arrives as `BF16` instead of `F8_E4M3`, route it automatically through the existing `GPU_FP8_B128` streaming strip quantizer (and ignore missing `.weight_scale_inv` for those tensors in `expected_gpu` accounting) — unlocking native zero-disk support for **`nvidia/Qwen4-35B-A3B-NVFP4`**!
  - Capture worker exceptions in header fetch via `std::exception_ptr` + mutex and rethrow after `join()`.
  - Wrap `cudaHostAlloc` / `cudaFreeHost` in an RAII `PinnedHostGuard`.

### P0-3: Process-Global Mutable `fp8_prefill_scratch()` Singleton
- **Locations:** [gemm_fp8_b128.cuh](csrc/kernels/gemm_fp8_b128.cuh#L780-L803), [qwen4_runner.cu](csrc/runtime/qwen4_runner.cu#L388), [qwen4_runner.cu](csrc/runtime/qwen4_runner.cu#L538)
- **Failure mechanism:** `detail::fp8_prefill_scratch()` stores raw device pointers into `StaticVramSlab` in a function-local `static`. Instantiating or releasing a second `Qwen4Runner` corrupts or zeroes the live runner's scratch pointers (dangling pointer UAF or silent slow-path fallback).
- **Required fix (Milestone 4A):** Replace the global singleton with an explicit `const FP8PrefillScratch* scratch = nullptr` parameter owned by `Qwen4Runner` and threaded cleanly through `launch_gemm_fp8_b128` (and layer launchers).

### P1-1: `lm_head_fp8_batch_kernel` Uses `L2::evict_first` Even on the L2-Pinned Shortlist
- **Locations:** [lm_head.cuh](csrc/kernels/lm_head.cuh#L37-L51), [lm_head.cuh](csrc/kernels/lm_head.cuh#L72-L89)
- **Failure mechanism:** `lm_head_fp8_batch_kernel` unconditionally loads `W_fp8` with `createpolicy.fractional.L2::evict_first`, fighting the stream's `cudaAccessPropertyPersisting` L2 residency window whenever reading `d_shortlist_w_`!
- **Required fix (Milestone 4B):** Template `lm_head_fp8_batch_kernel<int MAX_M, bool EVICT_FIRST>` (`EVICT_FIRST=true` for full 248K `lm_head`, `EVICT_FIRST=false` — plain `uint4` or `L2::evict_last` — for the 32 MiB L2-pinned shortlist).

### P1-2: `DFlash2.fc_fp8` (`K=10240`) Overflows `s_fp8_xq_` (`MC*8192`) + Dead Prefill Compute Before `total_p - 2048`
- **Locations:** [qwen4_runner.cu](csrc/runtime/qwen4_runner.cu#L385-L388), [qwen4_runner.cu](csrc/runtime/qwen4_runner.cu#L1045-L1056), [gemm_fp8_b128.cuh](csrc/kernels/gemm_fp8_b128.cuh#L846-L868)
- **Failure mechanisms:**
  1. `s_fp8_xq_` is allocated for `MC * 8192` bytes while `DFlash2.fc_fp8` has `K = 10240`, so at `M = MC` (`512` or `1024`), `need_xq > xq_cap` silently falls back to the un-prequantized `fp8_b128_mma_e4m3_gemm_kernel` (`~2.5×` slower).
  2. During long-context prefill (`pp4096`–`pp1M`), `generate_greedy_dflash2` captures `aux_hidden` and runs `launch_dflash2_materialize_ctx_kv` on **every** prompt chunk, even though `df_k_rings_` / `df_v_rings_` only hold `sliding_window = 2048` tokens — all work on tokens `[0 .. total_p - 2049]` is immediately overwritten and discarded.
- **Required fix (Milestone 4A):** Resize `s_fp8_xq_` to `MC * 10240` (`s_fp8_sx_` to `MC * 80`, `+1.25 MiB` @ `MC=512`), and only set `capture_aux = true` / materialize DFlash2 KV for prompt chunks intersecting `[max(0, total_p - df_cfg_.sliding_window), total_p)`.

### P1-3: `gemm_bf16.cuh` Fires `11,520` Serial Tiny Kernels Per `PP512` Chunk (`23,040` at `PP1024`)
- **Locations:** [gemm_bf16.cuh](csrc/kernels/gemm_bf16.cuh#L301-L313), [gemm_bf16.cuh](csrc/kernels/gemm_bf16.cuh#L346-L358)
- **Failure mechanism:** When `M > 8` and `N < 64`, `launch_gemm_bf16` / `launch_gemm_bf16_f32out` loops `for (int m0 = 0; m0 < M; m0 += 8)` launching 64 sequential `bf16_gemv_coop_row_kernel<8>` kernels per matrix:
  - `block_inject [4×8192]` × 80 layers = `5,120` launches (4 CTAs each)
  - `GDN in_proj_a [32×2048]` × 30 layers = `1,920` launches
  - `GDN in_proj_b [32×2048]` × 30 layers = `1,920` launches
  - `MoE shared_gate_w [1×2048]` × 40 layers = `2,560` launches (1 CTA each)
  - Total: **`11,520` serial launches + 64× redundant weight reads (`~30–35 ms` wasted on `PP512` alone!)**.
- **Required fix (Milestone 4A):** Add a single-launch `bf16_small_n_prefill_kernel` (`dim3((M + 15) / 16, N)`, 256 threads loading `W[row]` once per 16-token tile and reducing via warp shuffles/SMEM, or route `N >= 16` to `bf16_mma_gemm_kernel` which already bounds-checks `c < N`). Instant `-30 to -35 ms` on `PP512`!

### P1-4: Python/Server & Subtle Host Edge Cases
- **SSE stop-string partial leak** ([engine.py](python/l4_engine/engine.py#L419-L428)): When a multi-char `stop` string straddles two token deltas (`cut <= 0`), its prefix was already emitted over SSE. Fix in **4A** by holding back `max_stop_len - 1` chars in a pending buffer (mirroring `think_buf` at line 442).
- **`reasoning_effort: null` accidentally enables `high` thinking** ([server.py](python/l4_engine/server.py#L268), [tokenizer.py](python/l4_engine/tokenizer.py#L261)): OpenAI SDK clients sending `"reasoning_effort": null` bypass `body.get("reasoning_effort", "off")`. Fix in **4A** (`body.get("reasoning_effort") or "off"` unless `enable_thinking is True`).
- **Signed `int64_t` modulo in Engram hashing** ([host_tables.cpp](csrc/host/host_tables.cpp#L72-L81)): Safe on Qwen4 (`248,319 × 2.37e13 = 5.88e18 < INT64_MAX`), but only `1.56×` headroom before signed-overflow UB + negative `%` indexing on future models. Harden in **4A** using `uint64_t` arithmetic.
- **`top_k = 0` silently clamps to Top-64** ([qwen4_runner.cu](csrc/runtime/qwen4_runner.cu#L918)): Document explicitly or add a full-vocab softmax fallback when `top_k == 0 && top_p < 1.0`.
- **Minor `StaticVramSlab` partial-failure cleanup** ([vram_slab.cuh](csrc/core/vram_slab.cuh#L70-L76)): Release `handle` on `cuMemMap` failure and unmap only mapped ranges in `release()`.

---

## 3. Architectural Critique — Bad Ideas, Blind Spots & Strategic Calls

### 1. Premature Abandonment of the 32 MiB Persisting-L2 Vocab Shortlist
- In Milestone 2, [qwen4_runner.cu](csrc/runtime/qwen4_runner.cu#L472-L480) evaluated `--dflash2-shortlist` using a naive `0..16383` ID range (`build_shortlist_identity_map_kernel`) AND accidentally hit it with `L2::evict_first` ([lm_head.cuh](csrc/kernels/lm_head.cuh#L73)). Even crippled, it cut draft latency in half (**`4.69 -> 2.31 ms`**, saving **`2.38 ms/step`**), but dropped `AL` because special tokens (`<|im_end|> = 248046`, `<think>`, `</think>`), domain identifiers (`dijkstra`, `heapq`), and non-ASCII tokens have IDs `> 16383`.
- Leaving all `33 MiB` of L4's persisting L2 idle forfeits **`1.89 TB/s` (7.3× GDDR6)** on every draft step.
- **Direction:** Build a **Frequency + Prompt-Dynamic 16K L2-Pinned Shortlist** (`12K` static frequency/BPE + control-token base + `4K` dynamic prompt/session ring gathered in `< 0.05 ms` at prefill and incrementally updated on out-of-shortlist verified tokens) with `EVICT_FIRST=false`. Verification remains **100% exact** over all 248,320 tokens.

### 2. Fixed `M=8` Verification Regresses Below `M=1` on Uncertain Prompts
- On L4's `264 GB/s` GDDR6, `M=8` MoE activates **`~45–56` unique experts (`~17 ms`, >55% of verify!)** — adding **`~2.2 ms` per extra draft token**.
- When `AL = 2.05` (`general`), fixed `M=8` spends `35.8 ms/step` -> **`57.2 tok/s` (`-10.5%` slower than `M=1` `63.8 tok/s`!)**, and `paris` (`69.3 tok/s`) loses to `llama-server` built-in MTP (`91.8 tok/s`).
- **Direction:** **Confidence-Guided Adaptive Verify Prefix Truncation ($M^* \in \{3, 5, 8\}$)** — 100% mathematically exact (both `T=0` and `T>0`!). DFlash2 already produces exact selector probabilities $c_1 \dots c_7$ on CPU before verify starts; choosing $M^*$ to maximize expected `tok/s` against calibrated L4 cost $T_{\text{verify}}(M)$ keeps `M=8` on `dijkstra`/`pp512` while slashing `general`/`paris` verify to `M=3..4` (`~18 ms` total step -> **`95–130 tok/s`**), beating `llama-server` MTP everywhere without spending `480 MiB` VRAM on MTP weights.

### 3. Why `M=8` FP8 Tensor Cores Lost in `task-1178` — Swapped `W(m16) × X(n8)` Is the Right Formulation
- `task-1178` rejected FP8 Tensor Cores at `M=8` because standard `X(m16) × W(n8)` pads half of `m=16` with zeros and stages `W` through SMEM, leaving `out_proj/o_proj [2048×4096]` and `df2 down [2048×6144]` ALU-bound at **`168–169 GB/s` (64% of GDDR6 roof)** in `fp8_b128_gemv_coop_row_kernel` (~80 conversions + 128 scalar FMAs + 16 global `X` loads per 16 B of `W`).
- **Direction:** **Swapped Register-Direct Tensor Core GEMM (`Y^T = W @ X^T`)**: put **16 rows of `W`** into operand `A` (`m=16`, loaded directly from GDDR6 with `L2::evict_first` into registers — zero SMEM for `W`!) and **exact `M=8` tokens of `X`** into operand `B` (`n=8`, 100% utilized, cached in SMEM: FP8 `X[8, 4096]` is only `32 KiB`, `X[8, 6144]` is `48 KiB`!). Evaluate both `mma.sync.m16n8k32.f32.e4m3.e4m3.f32` and `mma.sync.m16n8k16.f32.f16.f16.f32` (1-op `fp8x2->half2`, zero activation quant error) via cold-L2 shootout.

### 4. Unmeasured Execution Overhead Across `M=1`, `M=8`, and `PP512`
- **Kernel launch explosion (`~1,430` serial launches/token):** `81` `mHC` blocks × `8` launches = `640` launches alone (including `80×` 4-float `hc_inject_act_f32_kernel` and `81×` 256-elem `silu_inplace_bf16_kernel`), adding `~2.5 ms` of serial pipeline-drain bubbles even inside CUDA Graphs.
- **No CUDA Graph fork-join parallelism:** `shared_expert || router`, `block_inject || mix_down->mix_up`, `in_proj_ab || in_proj_qkvz`, and `indexer || QKV` are independent yet serialized on a single stream.
- **Disjoint-hierarchy commit/draft serialization (`0.80 ms`):** `gdn_commit_batch` (`120 MiB` GDDR6) runs serially before `draft_graph` even though DFlash2 has **zero dependency** on GDN/PLE/QSA commit (only on `0.15 ms` `dflash2_materialize_ctx_kv`). Overlapping `commit_stream_` (GDDR6) with L2-pinned shortlist `lm_head` + CPU `selector_walk` + `gather_and_upload` hides `~0.65 ms` for free.
- **`8×` redundant KV reads at `M=8`:** Both `dflash2_block_gqa_flash_stage1_kernel` (`0.72 ms` at `ctx=2048`) and `qsa_flash_decode_stage1_kernel` (`+3.04 ms` verify jump from `dijkstra` to `pp2048`) launch `blockIdx.z = m`, re-reading the same KV cache 8×. Sharing KV loads across all `M <= 8` query tokens per CTA cuts KV bandwidth `8×`.
- **Redundant `smem_x` reloads & slow `M_e > 1` path in `nvfp4_moe_gate_up_silu_coal_kernel`:** [nvfp4_moe.cuh](csrc/kernels/nvfp4_moe.cuh#L351-L370) already allocates `smem_x[8 * 2048]` (`32 KiB`, all 8 tokens!), yet reloads `smem_x` with 2 `__syncthreads()` on every task transition (`~31×/CTA × 40 layers`) and drops back to `u64`/`u8` loads for `M_e >= 2`.
- **`profile_pp512.cu` blind spots (`~86 ms` unaccounted):** Expand `profile_pp512.cu` to cover 100% of `PP512` (adding QSA attn, BF16 small-N, `mHC`, `rmsnorm`, `DFlash2 ctx_kv`).

### 5. Decision on Colab UX Priorities (Item 3)
- **Multi-turn prefix caching → Milestone 4B (High ROI, 0 VRAM):** Never wipe state when Turn `N+1` extends Turn `N`! Zero-VRAM incremental continuation (`committed_tokens_` prefix match) + a 1-slot `72 MiB` Host-RAM state checkpoint (GDN `60 MiB` + conv `1.4 MiB` + PLE `0.14 MiB` + DFlash2 ring `10 MiB`, `< 5 ms` async restore) delivers **`5×–50×` multi-turn TTFT speedup** for real Colab chat/agent workflows without touching VRAM headroom.
- **Native `nvidia/Qwen4-35B-A3B-NVFP4` support → Milestone 4A (Free alongside P0-2):** Once strict `dtype`/`nbytes` validation is added in `safetensors_loader.cpp`, routing BF16 dense projections to the existing `GPU_FP8_B128` streaming strip quantizer takes ~15 lines and unlocks the official NVIDIA checkpoint automatically.
- **Defer `Inkling 2 Mini` & `MoE-Spec` until exact Qwen4 (`4A–4C`) hits L4 speed-of-light:** All `4A–4C` kernels transfer directly to `Inkling 2 Mini` + `DSpark`, and Qwen4 MTP is unnecessary once DFlash2 has Dynamic L2 Shortlist + Adaptive `M*`.

---

## 4. L4 Silicon Roofline Budgets & Target Envelope

### Active-Byte Roofline Accounting (Qwen4-35B-A3B `willyb23` + FP8 `mHC` + FP8 `lm_head`)
- **`M=1` Decode Active Bytes (`3,070 MB` -> `11.63 ms` / `86.0 tok/s` hardware roof @ `264 GB/s`):**
  - FP8 dense: GDN `960 MiB` + QSA `260 MiB` + Shared `120 MiB` + mHC `324 MiB` = `1,664 MiB` (`1,745 MB`, `6.61 ms`)
  - NVFP4 routed experts (8 exp × 40 layers): `540 MiB` (`566 MB`, `2.14 ms`)
  - FP8 `lm_head`: `486 MiB` (`510 MB`, `1.93 ms`)
  - GDN FP32 state R+W: `120 MiB` (`126 MB`, `0.48 ms`)
  - BF16 small (`routers` 40 + `PLE` 40 + `QSA idx` 25 + `GDN a/b` 7.5 + `block_inject` 5.2): `118 MiB` (`123 MB`, `0.47 ms`)
- **`M=8` Verify Active Bytes (`6,400 MB` @ 56 unique experts -> `24.23 ms` hardware roof):**
  - Same dense + `lm_head` + small (`2,490 MB`, `9.43 ms`) + GDN read-only (`63 MB`, `0.24 ms`) + NVFP4 MoE (`3,965 MB`, `15.0 ms` @ 56 exp; `~12.1 ms` @ 45 exp).
- **`M=4` Adaptive Verify Active Bytes (`4,400 MB` @ 26 unique experts -> `16.67 ms` hardware roof):**
  - Cuts MoE reads by `~8 ms` vs `M=8`!

```mermaid
flowchart LR
    subgraph Current["Current M=8 Step: 35.44 ms (dijkstra: 149 tok/s, general: 57 tok/s)"]
        C1["Draft: 4.38 ms<br/>(2.25 backbone + 2.13 248K head)"] --> C2["Verify M=8: 30.26 ms<br/>(13.0 dense + 17.3 MoE)"] --> C3["Commit: 0.80 ms<br/>(serial before next draft)"]
    end
    subgraph ExactOpt["Target Exact (4A-4C): ~25.5 ms M=8 / ~18.8 ms M=3-4"]
        E1["Draft: ~1.55 ms<br/>(1.35 fused + 0.10 L2 16K shortlist)"] --> E2["Verify M*: ~17-23.8 ms<br/>(swapped TC + fused mHC/GDN/QSA + 1-load MoE)"]
        E3["commit_stream_: GDN/PLE/QSA Commit<br/>(0.55 ms overlapped w/ L2 shortlist + CPU walk)"]
        E2 -. "0.15 ms df2 ctx_kv" .-> E1
        E2 -. "async" .-> E3
    end
```

### Target Performance Envelope *(Roofline-Grounded Targets — NOT Yet Measured; Must Be Verified Live on Colab L4)*

| Workload / Metric | Measured (`ea1598e`) | Target After 4A+4B (Exact) | Target After 4C (Exact) | Target 4D (Opt-In `MoE-Spec B=32`) | L4 Roof (`264 GB/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`M=1` Decode** (`ctx=512`) | `63.8 tok/s` (`15.66 ms`) | `~73–76 tok/s` | **`~78–81 tok/s`** (`12.5 ms`) | — | `86.0 tok/s` (`11.63 ms`) |
| **`general` (`AL≈2.1`)** | `57.2 tok/s` *(loss vs M=1)* | **`~90–100 tok/s`** *(Adaptive `M=3`)* | **`~105–115 tok/s`** | `~120 tok/s` | `~130 tok/s` (`M=3`) |
| **`paris` (`AL≈2.6`)** | `69.3 tok/s` | **`~110–120 tok/s`** *(Adaptive `M=3–4`)* | **`~125–135 tok/s`** | `~145 tok/s` | `~155 tok/s` (`M=4`) |
| **`math` (`AL≈4.3`)** | `115.5 tok/s` | `~140–150 tok/s` | **`~165–180 tok/s`** | `~210 tok/s` | `~205 tok/s` (`M=5`) |
| **`dijkstra` (`AL≈5.4`)** | `149.3–153.6 tok/s` | `~175–185 tok/s` | **`~205–220 tok/s`** | **`~265–285 tok/s`** | `~230 tok/s` (`M=8`) |
| **`pp512_tg128` (`AL=8.0`)** | `216.0 tok/s` | `~255–270 tok/s` | **`~300–315 tok/s`** | **`~385–405 tok/s`** | `~330 tok/s` (`M=8`) |
| **`pp512` Prefill** (`chunk=512`) | `1,852 tok/s` (`276.5 ms`) | `~2,150 tok/s` (`238 ms`) | **`~3,300–3,700 tok/s`** (`140–155 ms`) | — | `~5,000+ tok/s` |
| **`pp1024/2048` Prefill** | `1,865–1,951 tok/s` | `~2,250 tok/s` | **`~3,800–4,200 tok/s`** | — | `~6,000+ tok/s` |

---

## 5. Staged Implementation Plan

### Milestone 4A — P0 Correctness, Loader Safety & Instant `-35 ms` Prefill Fix
**Goal:** Eliminate all 7 confirmed bugs, unlock native `nvidia/Qwen4-35B-A3B-NVFP4` streaming, and capture the zero-risk `-35 ms` `PP512` win.

| Task | Target Files | Key Changes |
| :--- | :--- | :--- |
| **4A-1: Paged KV High-Water Fix** | `csrc/kernels/qsa_sparse_attn.cuh`, `csrc/runtime/qwen4_runner.{hpp,cu}` | Track `qsa_high_water_g_` across all paged writes (including `verify_readonly`); gate `need_cold_spill`, `hot_start`, and `can_graph_*` on `qsa_high_water_g_`. |
| **4A-2: Loader Hardening + NVIDIA Repo** | `csrc/core/safetensors_loader.cpp`, `csrc/core/dflash2_loader.cpp`, `csrc/core/vram_slab.cuh` | Strict `dtype`/`nbytes` + `sh_idx`/`exp_id` bounds checks; auto-route `BF16` dense weights to `GPU_FP8_B128` (`nvidia/Qwen4-35B-A3B-NVFP4`); `std::exception_ptr` in parallel header pool; RAII `PinnedHostGuard`; clean slab failure unwind. |
| **4A-3: Remove Global FP8 Scratch** | `csrc/kernels/gemm_fp8_b128.cuh`, `csrc/runtime/qwen4_runner.{hpp,cu}` | Pass runner-owned `const FP8PrefillScratch*` explicitly instead of global `static`. |
| **4A-4: `DFlash2` Prefill Cap & Window** | `csrc/runtime/qwen4_runner.cu` | Resize `s_fp8_xq_` to `MC * 10240` (`s_fp8_sx_` to `MC * 80`); skip `capture_aux` and `materialize_ctx_kv` for prompt tokens `< total_p - 2048`. |
| **4A-5: Fix `11,520`-Launch BF16 Prefill** | `csrc/kernels/gemm_bf16.cuh` | Replace `for (m0 = 0; m0 < M; m0 += 8)` with single-launch `bf16_small_n_prefill_kernel` for `M > 8 && N < 64` (expected **`-30 to -35 ms`** on `PP512`). |
| **4A-6: Host & Python Edge Fixes** | `csrc/host/host_tables.cpp`, `python/l4_engine/{engine,server,tokenizer}.py` | `uint64_t` Engram hash arithmetic; SSE `max_stop_len - 1` holdback buffer; `reasoning_effort: null -> "off"` normalization. |
| **4A-7: Full `PP512` Profiler** | `probes/profile_pp512.cu` | Add QSA attn, BF16 small-N, `mHC` elementwise, `rmsnorm`, and `DFlash2 ctx_kv` so 100% of `PP512` latency is accounted for. |

**4A Exit Gates:**
- `./build/test_kernels` passes all existing + new regression tests (paged hot-ring wraparound after rejected `M=8` verify + `M=1` Group-0 read; `bf16_small_n_prefill_kernel` parity `cos > 0.99998`).
- `./build/test_http_stream` verifies wrong-dtype/oversized rejection, OOB shard/expert rejection, and clean header-fetch exception propagation (no `std::terminate`).
- `python tests/test_python_p0.py` verifies straddling SSE stop-string holdback and `reasoning_effort=None`.
- Live Colab L4 `bench_qwen4.py` confirms `PP512` jump (`1,852 -> ~2,100+ tok/s`) with `64/64` spill parity and logged entry in `BENCHMARKS.md`.

---

### Milestone 4B — Exact Decode Speed Architecture & Multi-Turn Prefix Caching
**Goal:** Eliminate the `general` DFlash2 regression, reactivate L4's `33 MiB` persisting L2 cache at `1.89 TB/s`, hide commit latency across disjoint memory hierarchies, and slash multi-turn chat TTFT.

| Task | Target Files | Key Changes | Expected L4 Win |
| :--- | :--- | :--- | :--- |
| **4B-1: Non-Evicting Dynamic+Freq 16K L2 Shortlist** | `csrc/kernels/lm_head.cuh`, `csrc/runtime/qwen4_runner.{hpp,cu}` | Template `EVICT_FIRST=false` on shortlist reads; pack 12K frequency/BPE + control-token base + 4K dynamic prompt/session ring (`< 0.05 ms` gather at prefill + 2 KB update on out-of-shortlist verified token); pin 32 MiB in L4 persisting L2. | **`-2.1 to -2.3 ms/step`** (`draft: 4.38 -> ~2.1 ms`, `< 2%` `AL` delta) |
| **4B-2: Confidence-Guided Adaptive Verify `M* ∈ {3, 5, 8}`** | `csrc/runtime/qwen4_runner.{hpp,cu}`, `csrc/kernels/dflash2_drafter.cuh` | Capture 3 verify CUDA graphs (`M = 3, 5, 8`, `+56 MiB` VRAM); compute expected `tok/s` from DFlash2 selector probs `c_1..c_7` + acceptance EMA on CPU (`< 1 µs`); verify exact prefix length `M*` (100% exact for `T=0` & `T>0`). | **`+60–85%`** on `general` (`57 -> ~95–105`) & `paris` (`69 -> ~115–125`) |
| **4B-3: Dual-Stream Commit / Draft Overlap** | `csrc/runtime/qwen4_runner.{hpp,cu}` | Run `dflash2_materialize_ctx_kv` (`0.15 ms`) -> `draft_graph` (L2-pinned shortlist + CPU walk + `gather_and_upload`) on `stream_`, while running `gdn_commit_batch` + `ple_conv_commit` + `qsa_idx_tail_commit` + `mirror_all_paged_kv` on `commit_stream_` (GDDR6); join via `cudaStreamWaitEvent` before `verify_graph`. | **`-0.5 to -0.65 ms/step`** |
| **4B-4: Zero-VRAM Multi-Turn Prefix Reuse + Host Checkpoint** | `csrc/runtime/qwen4_runner.{hpp,cu}`, `python/l4_engine/engine.py` | Track `committed_tokens_`; skip prefix prefill whenever `prompt_ids` strictly extends `committed_tokens_`; add optional 1-slot `72 MiB` Host-RAM state snapshot (`save_prefix_checkpoint` / `restore_prefix_checkpoint`, `< 5 ms` restore) for system prompts & tool schemas. | **`5×–50×` multi-turn TTFT**, `+0 MiB` VRAM |

**4B Exit Gates:**
- Deterministic unit tests for non-evicting shortlist `lm_head`, dynamic shortlist update, adaptive `M ∈ {3, 5, 8}` greedy & `T > 0` exactness, dual-stream commit race-freedom, and bit-exact incremental multi-turn continuation (`full prefill == turn-1 + turn-2 incremental`).
- Live Colab L4 A/B in `BENCHMARKS.md` proving: (a) Dynamic+Freq 16K shortlist beats Full 248K head on **every** prompt (reversing M2-D's naive-ID failure); (b) Adaptive `M*` beats both `M=1` and fixed `M=8` on `general`, `paris`, and `math` without hurting `dijkstra`/`pp512`.

---

### Milestone 4C — `sm_89` Silicon Speed-of-Light Kernels (Decode, Verify & Prefill)
**Goal:** Close the remaining hardware gap to ~90%+ of L4's `264 GB/s` GDDR6 decode roof and push prefill past `3,300–4,200 tok/s` while keeping **100% exact math**.

| Task | Target Files | Key Changes | Expected L4 Win |
| :--- | :--- | :--- | :--- |
| **4C-1: Swapped Register-Direct TC (`W(m16)×X(n8)`)** | `csrc/kernels/gemm_fp8_b128.cuh`, `csrc/kernels/lm_head.cuh` | Register-direct `W(m16)` (`L2::evict_first`) × SMEM `X(n8)` via `mma.sync.m16n8k32.e4m3` / `m16n8k16.f16` (shootout both cold-L2 on L4!); also add `L2::evict_first` + SMEM `X` to `M=1` `fp8_b128_gemv_kernel` & `k256`. | **`-2.0 to -2.5 ms/step`** (`M=8` verify); **`-0.8 ms/tok`** (`M=1`) |
| **4C-2: Kernel Fusion & CUDA Graph Fork-Join** | `csrc/kernels/{mhc,gdn_linear_attn,qsa_sparse_attn,dflash2_drafter,nvfp4_moe}.cuh`, `csrc/core/safetensors_loader.cpp`, `csrc/runtime/qwen4_runner.cu` | Cut serial launches `~1,430 -> ~450`: fuse `hc_inject + next_hc_norm`, `mix_down+SiLU`, `mix_up+sigmoid+mean`, `block_inject+2*sigmoid`; pack contiguous `QKVZ`, `AB`, `QSA QKV`, `shared_gate_up+SiLU`, `df2 QKV/gate_up+SwiGLU`; fuse QSA/DF2 `split+qknorm+rope+store_kv`; remove DF2 DtoD copy; fork-join `shared_expert \|\| router`, `block_inject \|\| mhc`, `indexer \|\| QKV` inside CUDA Graphs. | **`-1.8 to -2.5 ms/tok`** (`M=1`); **`-1.8 to -2.2 ms/step`** (`M=8` verify); **`-0.5 ms`** (`draft`) |
| **4C-3: NVFP4 MoE Upgrades (`M=1`, `M=2..8`, Prefill)** | `csrc/kernels/nvfp4_moe.cuh` | `M=1`: upgrade `u64`/`u8` -> `uint4`/`u16`. `M=2..8`: load `X[0..M-1]` into `smem_x` **ONCE** per CTA (kills 62 barriers + 31 reloads/CTA/layer), upgrade `M_e >= 2` to `uint4` + FP16/swapped MMA. Prefill: raise occupancy (`232–348` CTAs), 3-`prmt` FP16 unpack + `L2::evict_first`, zero-pad `smem_x` to remove inner-loop branches, fuse `gate_up + SiLU`. | **`-1.2 to -1.8 ms/step`** (`M=8` verify); **`-28 to -35 ms`** (`PP512`) |
| **4C-4: `8×`-Deduplicated Multi-Query GQA (`M=2..8`)** | `csrc/kernels/dflash2_drafter.cuh`, `csrc/kernels/qsa_sparse_attn.cuh` | Load each KV vector once across all `M <= 8` query tokens × 8 GQA heads per CTA. | **`-0.6 ms`** (`df2` @ `ctx=2048`); **`-2.5 ms`** (`QSA` verify @ `ctx>=2048`) |
| **4C-5: Prefill Powerhouse (Chunked GDN + Parallel Conv1d + FA2 QSA)** | `csrc/kernels/gdn_linear_attn.cuh`, `csrc/kernels/qsa_sparse_attn.cuh`, `csrc/kernels/rmsnorm.cuh` | Chunkwise parallel `chunk=64` WY-representation GDN on BF16 Tensor Cores (`24.5 -> ~3.5 ms` @ `PP512`, `53.0 -> ~6.5 ms` @ `PP1024`); parallel-in-time vectorized `gdn_conv1d` (`8.16 -> ~2.1 ms`); FlashAttention-2 TC QSA prefill (`M > 8`); `uint4`-vectorized `rmsnorm`/`mhc`/`moe_reduce`. | **`-50 to -65 ms`** (`PP512` -> **`3,300–3,700 tok/s`**, `PP1024` -> **`~4,000+ tok/s`**) |

**4C Exit Gates:**
- Every new kernel passes standalone cold-L2 shootout AND deterministic FP32 unit parity (`cos >= 0.9999` for BF16/FP16 ops, `cos >= 0.9996` for FP8 TC ops, `cos >= 0.99995` for chunkwise GDN vs sequential FP32) before wiring into `qwen4_runner.cu`.
- Full 40-layer parity check (`tests/verify_qwen4_parity.py`) confirms `cos > 0.996` and top-4 exact logits match.
- Live Colab L4 `bench_qwen4.py` logged to `BENCHMARKS.md` with VRAM headroom preserved (`>= 2,000 MiB` free @ 8K, `>= 500 MiB` free @ 1M 2-tier).

---

### Milestone 4D — Opt-In Approximate Speed Breakers & Next Model Track *(Strictly After 4A–4C Exact Stack)*
1. **Opt-In `MoE-Spec` Tail-Budgeting (`--moe-spec-budget <B>`, default `0` = OFF/exact):** Keep Token 0's 8 experts 100% exact; rank experts for draft slots `1..M-1` by cumulative router probability and cap total unique experts/layer at `B` (e.g., `B = 32`, `-6.5 ms/step`, targeting `265–285 tok/s` on `dijkstra` and `~390 tok/s` on `pp512`). Must publish side-by-side exactness/acceptance/quality benchmarks before recommending any default `B`.
2. **Experimental FP4 Dense (`mHC` / `GDN` / `QSA`) Probe (OFF by default):** Only if chasing past the `264 GB/s` FP8-dense wall (`~95 tok/s` `M=1` / `~245 tok/s` exact `dijkstra`); gate strictly on real-checkpoint perplexity & coding/math parity.
3. **`Inkling 2 Mini` + `DSpark` (`thinkingmachines/Inkling-2-Mini`):** Implement Block-32 `MXFP8` L20–23 + `AttnRes` + `DSpark` drafter directly atop the hardened Milestone 4C `sm_89` speed stack.

---

## 6. Post-4C Empirical Evaluation & Updated Priorities (`fee2e11` + Thinking Fix)

### What the Live M4A–M4C Run Proved
- **Strong exact speedups with 0 regressions:**
  - `paris`: `69.3 → 124.4 tok/s` (**`+79.4%`**, `1.36×` `llama-server` MTP)
  - `general`: `57.2 → 92.1 tok/s` (**`+61.1%`**, eliminated the `-10.5%` regression below `M=1`)
  - `math`: `115.5 → 138.2 tok/s` (**`+19.6%`**, `1.37×` MTP)
  - `dijkstra`: `149.3 → 156.8 tok/s` (`1.68×` MTP / `1.89×` DFlash; `T=0.7`: `160.0 tok/s`)
  - `pp512_tg128`: `216.0 → 236.3 tok/s` (**`1.90×` DFlash**, `AL=8.000`)
  - Prefill: `pp512 1,852 → 2,402 tok/s` (`+29.7%`), `pp1024 1,951 → 2,487 tok/s` (`+27.5%`), `pp2048 1,865 → 2,316 tok/s` (`+24.2%`)
  - Multi-turn prefix reuse: `9.2×` TTFT (`196.5 → 21.4 ms`, `32/32` exact); Host checkpoint restore: `17.3 ms` (`32/32` exact)
  - `tokenizers>=0.20,<1.0` (`f9f35b8`) confirmed mandatory (`tokenizers 1.0` moved `.encode()`/`.decode()` to `CompiledTokenizer`).
- **Two hypotheses falsified cleanly on silicon (Verify → Measure → Keep):**
  1. Scalar FP32 `gdn_chunk16_prefill_kernel` spilled dynamically indexed arrays (`136.95 ms` vs `25.24 ms` sequential); reverted cleanly.
  2. Blanket `swapped_tc` (`W(m16)×X(n8)`) starved SMs on small-N/large-K shapes (`mhc_down 9.13 vs 1.98 ms`); scoped strictly to `K<=512 && N>=2048` and the L2-pinned 16K shortlist (`0.0424 ms @ 791 GB/s`, `2.35×` faster).

### New Bottlenecks Uncovered by M4 Telemetry (Do These Before 4D!)
1. **Stale hardcoded costs in `choose_adaptive_verify_m` (`qwen4_runner.cu:1446-1447`):**
   - Hardcoded `t_draft = 2.1 / 4.3 ms` and `t_ver = {16.0, 21.5, 29.0} ms` vs actual measured `t_draft = 2.62 / 5.00 ms` and `t_ver = {19.91, 22.93–23.87, 29.44–29.88} ms`.
   - Underestimating `M=3` by `~3.9 ms` and `M=5` by `~1.4–2.4 ms` prematurely truncates `dijkstra` (`AL 5.47 → 4.62`) and `pp512` (`8.00 → 7.65`). **Fix:** Replace constants with an online per-bucket EMA of measured `t_draft` and `t_ver[ci]`.
2. **Shortlist base IDs are still raw `0..12223` (`qwen4_runner.cu:578-593`):**
   - Explains why `dijkstra` dropped `AL 5.47 → 4.29` under the 16K L2 shortlist despite `0.0424 ms` head latency.
   - **Fix (0 VRAM):** Bake a real offline frequency-ranked Qwen4 12K base table (`English + Python/C++/code + math + control tokens`), keeping the 4K dynamic prompt ring.
   - **New architectural idea — 4-bit L2-pinned shortlist (`~30K` rows in `32 MiB` persisting L2):** Packing NVFP4/INT4 shortlist weights fits **`~2×` vocab coverage** in the same `33 MiB` persisting L2 window at similar `~40–60 µs` latency while keeping verify 100% exact FP8 over all 248,320 tokens.
3. **DFlash2 draft backbone is `2.66×` over its GDDR6 roof (`2.58 ms` vs `0.97 ms`):**
   - `lm_head` is only `0.042 ms`, leaving `~2.58 ms` for a `256 MiB` FP8 backbone (`~90` unfused launches/step, `DF_GQA_SPLITS=16` = 32 CTAs leaving 45% of 58 SMs idle).
   - **Fix:** Pack `QKV` + `gate_up+SwiGLU`, fuse `grouped_conv`, bump `DF_GQA_SPLITS=29` (58 CTAs) → targets `draft: 2.62 → ~1.35 ms` (`+10–15%` end-to-end tok/s across every prompt!).
4. **`commit_stream_` GDDR6 contention on Full 248K:**
   - On **Full 248K**, overlapping `gdn_commit_batch` (`120 MiB` GDDR6) with Full 248K `lm_head` (`486 MiB` GDDR6) pushed `draft` up `4.38 → 5.10 ms` while trimming `commit` `0.80 → 0.53 ms` (roughly net neutral).
   - On **16K L2 shortlist**, `lm_head` reads from L2 instead of GDDR6, so overlap stays beneficial — **gate `commit_stream_` overlap strictly on `dflash2_shortlist` (or run `draft` backbone before launching commit)**.
5. **`PP512` accounted gap (`159.34 ms` vs `213.18 ms` = `53.8 ms` unaccounted) + MoE weight-read floor:**
   - `PP512` MoE reads nearly all 256 experts (`~18.1 GB / 264 GB/s = 68.2 ms` floor); measured `90.1 ms` is already **`76%` of roof**, whereas `PP1024` MoE is only `107.4 ms` (`+17.3 ms` for `2×` tokens!).
   - **Free win:** Add `--max-chunk 2048` option (scratch `~444 MiB`, fits comfortably in `2,237 MiB` free VRAM @ 8K) to amortize the `68.2 ms` MoE read over 4× tokens on long prompts, add BF16/FP16 TC chunkwise GDN (`25.2 → ~4 ms` @ `PP512`, `54 → ~7 ms` @ `PP1024`), and profile the missing `53.8 ms` (QSA prefill, DFlash2 `ctx_kv`, Engram DDR4 gathers, `mHC`/norms).
6. **Bug fixed post-`fee2e11`: Qwen4 `<think>`/`</think>` special-token stripping (`tokenizer.py`, `engine.py`):**
   - `skip_special_tokens=True` stripped Qwen4's `"special": true` `</think>` token before `split_thinking()` / `think_buf.find("</think>")` could detect it, trapping clients in `reasoning_content` mode even after the model completed its answer. Also fixed `rendered.rstrip().endswith("<think>")`, added `<think>` open-tag detection in streaming when `started_in_thinking=False`, and added `Connection: close` on HTTP `413` responses (`server.py`).

### Updated Milestone Sequence & Completion Status
1. **Milestone 4C.1 (Quick Exact Wins) — DONE & LIVE-VERIFIED:**
   - Online EMA calibration for `choose_adaptive_verify_m` (`t_draft_ema_*`, `t_ver_ema_[3]`).
   - **NVFP4-28K L2-Pinned Shortlist** (`28,672` rows = `31.50 MiB <= 33 MiB` persisting L2, `0.0566 ms @ 557 GB/s`, `0.0579 ms` post-thrash; `paris +22.3%`, `dijkstra +8.4%` vs FP8-16K, `Adaptive paris 135.96 tok/s`).
   - DFlash2 zero-duplicate packed FP8 `QKV` & `gate_up` + `dflash2_split_qkv_norm_rope` + `dflash2_swiglu_packed` + `dflash2_grouped_conv_side1_rmsnorm_res` + `DF_GQA_SPLITS=29` (58 CTAs) + gated `commit_stream_` overlap (`overlap_commit_full_head=false` default).
   - Full `profile_pp512.cu` accounting (`M=512, 1024, 2048`) + `--max-chunk 2048` sweep.
2. **Milestone 4C.2 (Exact Heavy Kernels) — DONE & LIVE-VERIFIED:**
   - **BF16 TC FlashAttention-2 QSA prefill (`qsa_fa2_tc_prefill_kernel`, `use_qsa_fa2=true` default):** **`3.70×–4.74×`** speedup (`-117.65 ms` on `PP2048`), lifting live prefill to **`pp512 = 2,520.2`**, **`pp1024 = 2,846.5`**, **`pp2048 = 2,832.3 tok/s`** (`chunk=2048`, exact).
   - **Clean Empirical Rejections (Verify → Measure → Keep):** `gdn_chunk32_tc_prefill_kernel` (`0.67–0.75×` vs sequential FP32 due to 48 KiB SMEM 1-CTA/SM limit -> `use_gdn_tc=false`); `qsa_flash_m8_dedup_stage1_kernel` (`0.61–0.92×` due to 185-reg 1-CTA/SM vs L2-resident 1.18 MiB NVFP4 KV -> dispatch reverted); CUDA Graph `side_stream_` fork-join (`+0.55–0.64 ms/step` sync overhead at `M=8` -> `use_side_stream=false`).
3. **Milestone 4D Priority 1 (Opt-In `MoE-Spec`) — DONE & LIVE-VERIFIED:**
   - CUDA-Graph-safe `csrc/kernels/moe_spec.cuh` (`--moe-spec-budget 0` default = OFF/exact; `0` graph recapture; Token 0 & `exact_slots` strictly exact; optional confidence-gated `exact_slots=0`; live GPU expert telemetry).
   - **Major Finding:** Qwen4 activates only **`29.1–33.9` unique experts/layer at `M=8`** (`19.1–24.8` Adaptive), so `B=24` saves **`-1.51 to -2.40 ms/step`** (`dijkstra 166.17`, `pp512 233.34`, `pp2048 203.13 tok/s` Adaptive) while `B=32` Adaptive preserves high quality (`paris 147.58` `64/64`, `dijkstra 158.01` `158/192`). Default remains `B=0` (100% exact).
   - **Deferred (Excluded by User Scope):** Priority 2 (`Inkling 2 Mini` + `DSpark`) and Priority 3 (Experimental FP4 Dense).
4. **Next High-ROI Exact Targets (If Continuing Qwen4 L4 Optimization):**
   - **Exact `M=8` Dense FP8 + `mHC` Compression (`~20 ms` = 67% of verify!):** Profile the exact 20 ms non-MoE verify breakdown; fuse contiguous Qwen4 `in_proj_qkvz` / `QSA QKV` / `shared_gate_up` + reduce `mHC` launch/bandwidth overhead (`M=1` is `66.2` vs `86.0 tok/s` roof; `M=8` non-MoE is `~20 ms` vs `~10 ms` roof!).
   - **DFlash2 Draft Backbone (`2.54 ms` vs `0.97 ms` roof):** Profile remaining `~1.5 ms` gap inside `draft_graph` (FP8 `M=8` GEMV efficiency + host `selector_walk` / `gather_and_upload` latency).
   - **Register-Tiled Chunk-16 BF16 TC GDN (`<=24 KiB` SMEM for 2+ CTAs/SM):** Only pursue if it beats `gdn_seq` (`23.9 / 47.7 / 111.5 ms`) in cold-L2 shootout.
   - **Calibration of Adaptive `M*` Thresholds on `dijkstra`:** Tune expected-`AL` model (or `M=8` bias when `c_1..c_3` are high) so Adaptive matches Fixed `M=8` on coding (`150+` exact) without sacrificing `paris` (`136.0`) / `general` (`91.0`).
