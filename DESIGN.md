# DESIGN.md — `l4-engine` Living Architecture Specification

> Strictly targeted at **Google Colab NVIDIA L4** (`AD104`, `sm_89`, `22,563 MiB` `cuMemGetInfo` total / `22,369 MiB` free clean C++ ctx, 58 SMs, 48 MiB L2 / `33 MiB` persisting max, `264 GB/s` sustained GDDR6, 72W TDP w/ full-rate 120 TFLOPS FP16->FP32 & 240 TFLOPS FP8->FP32, GCP `g2-standard-12` Cascade Lake PCIe Gen3 [`6.21 GB/s` HtoD / `13.18 GB/s` DtoH], 6 physical cores, 52 GiB RAM).

## 1. Core Architectural Pillars

1. **Zero-PyTorch Bare-Metal Static Slab (`cuMemCreate` / `cuMemMap`)**
   - Single upfront virtual-memory arena on L4 (`23,034 MiB` ceiling) with compile/load-time tensor liveness aliasing.
   - Reclaims ~2–3 GiB of PyTorch/allocator overhead.
2. **Dual-Path `sm_89` Block-Exact Precision Engine**
   - **Path A (`NVFP4 -> FP16`, `mma.sync.m16n8k16`):** Block-16 NVFP4 scales align 1-to-1 with `K = 16`. Lossless register bit-unpacking (`E2M1 -> FP16` + `E4M3 scale -> FP16`) inside a **58-SM persistent coalesced MoE kernel**, saturating L4's 300 GB/s GDDR6 roof across `M = 1..32`.
   - **Path B (`MXFP8 / FP8 -> FP8`, `mma.sync.m16n8k32`):** Block-32 MXFP8 (Inkling L20–23), FP8 QSA Indexer, FP8 `lm_head`, and FP8 prefill align 1-to-1 with `K = 32`, maximizing TFLOPS/Watt under the 72W TDP cap.
3. **Asymmetric Host RAM Offload (Defeating PCIe Gen3)**
   - Pin lookup-heavy/dormant weights in Colab's ~53 GiB host RAM:
     - Qwen4 `engram_ngram` (`19.11 GiB`, F8_E4M3, only **2 KiB/token** read across 16 hashed rows).
     - Untied `embed_tokens` (`0.95 GiB` Qwen4 / `0.86 GiB` Inkling, only **4 KiB/token** read).
     - Vision tower (`0.83 GiB` Qwen4 / `0.59 GiB` Inkling, paged to prefill scratchpad only on multimodal input).
   - **Two-Tier 1M-Token QSA KV Paging (Qwen4):** Keep 100% of compact FP8 QSA Indexer Keys (`320 MiB` for 1M tokens!) + ~300K–350K hot NVFP4 KV pages in L4 VRAM; spill cold NVFP4 KV pages to ~33 GiB spare host RAM and fetch only top-512 sparse blocks (<=11.8 MB = <1 ms async over PCIe Gen3).
4. **Unified Speculator (Shortlist MTP + Block-Diffusion DSpark/DFlash 2)**
   - **Qwen4:** Quantize `lm_head` to FP8 (`474 MiB`) for exact batched verification, and pin a **32 MB FP8 Top-16K Vocabulary Shortlist** in L4's persisting L2 cache during sequential MTP draft steps (slashing draft `lm_head` cost by ~16x while keeping verification 100% exact). Quantize MTP's 256 experts to NVFP4 on-the-fly (`1.60 GiB -> 0.48 GiB`).
   - **Inkling 2 Mini / Qwen4 DFlash:** Support parallel block-diffusion drafting (`DSpark` / `DFlash 2`, 7 tokens/pass) feeding the same 58-SM expert-coalesced verifier (Exact default + optional `MoE-Spec` tail-budgeting mode).
5. **Zero-Disk, Zero-JIT Streaming Colab Wheel (Milestone 3A Verified)**
   - Precompiled `-arch=sm_89` `cp312-abi3` Python wheel (`0.90 MiB`, installs in `0.61s`, zero PyTorch / zero runtime JIT, `22,369.1 MiB` clean free VRAM inside Python).
   - Multi-stream `dlopen("libcurl.so.4")` HTTP Range Safetensors loader (`12` parallel streams, header-first gap coalescing skipping `2.43 GiB` unused `visual`/`mtp` over the wire, per-worker double-buffered pinned async HtoD DMA, streaming strip FP8 quantization, automatic mid-stream Range resume) streams `39.90 GiB` Qwen4 + `0.74 GiB` DFlash2 directly into `MADV_HUGEPAGE` Host RAM + L4 `StaticVramSlab` in **`40.79s` (`1,169 MB/s` sustained, `+0.0 MiB` disk)**.
   - Thin zero-PyTorch Python package (`python/l4_engine/`: Rust `tokenizers` + `jinja2` Qwen4 ChatML/thinking renderer + `ThreadingHTTPServer` OpenAI-compatible `/v1/chat/completions` SSE server).

## 2. Target Model Static VRAM Slab Maps (`21.845 GiB` = `22,369 MiB` Clean Free Budget)

### Qwen4-35B-A3B (`willyb23` FP8-Dense + On-the-Fly FP8 `lm_head`)
- **Milestone 1 Verified Static Slab (`20,143.7 MiB` allocated, `20,631 MiB` peak `cuMemGetInfo`, `1,932 MiB` free):**
  - **Weights (`19,875.3 MiB` / `19.41 GiB`):** `17,280.1 MiB` contiguous `[256, ...]` NVFP4 routed experts (separate `gate`/`up` `weight_scale_2[256][2]`) + `1,340.3 MiB` FP8 block-128 dense (`GDN` 960 + `QSA` 260 + shared 120) + `769.0 MiB` BF16 (`81x mHC` 654.3 + routers 40 + PLE device 40.1 + QSA indexer 25 + GDN small 9.4) + `486.0 MiB` on-the-fly per-row FP8 `lm_head`.
  - **States & 8K KV (`226.6 MiB`):** `60.0 MiB` FP32 GDN recurrent state (`30 x [32, 128, 128]`) + `1.41 MiB` GDN conv1d state (`30 x [3, 8192]`) + `0.14 MiB` PLE dilated conv1d state (`[9, 8192]`) + `160.0 MiB` BF16 QSA KV (`8192` tokens) + `5.0 MiB` QSA compressed indexer keys.
  - **Static Activation Scratchpad (`41.8 MiB`):** Supports `256`-token prefill chunks with 4 aliased `[256, 8192]` scratch banks + zero-sync GPU MoE task sorter.
- **Milestone 2 Verified Static Slab (`willyb23` + FP8 mHC + FlashDecoding + Radix Top-K + optional NVFP4 KV & DFlash2):**
  - **`M=1` FP8 mHC (`ctx=8192`, `chunk=256`):** `19,823.95 MiB` slab (`weights=19,551.41`, `states=226.56`, `scratch=45.98`), peak **`20,062 / 22,563 MiB` (`2,501 MiB` free)**. With `--max-chunk 512`: `19,865.33 MiB` slab, **`20,104 / 22,563 MiB` (`2,459 MiB` free)** (`pp512 = 1,346.45 tok/s`, `tg = 63.84 tok/s`).
  - **`M=1` + NVFP4 block-16 QSA KV (`ctx=8192`):** `19,708.95 MiB` slab (`states=111.56 MiB`: QSA KV `160 -> 45 MiB`, `3.56×` smaller = `576 B/tok/layer`), peak **`19,948 / 22,563 MiB` (`2,615 MiB` free)**.
  - **`DFlash2` FP8 + Full 248K Draft Head (`ctx=8192`, `chunk=256`):** `20,110.23 MiB` slab (`weights=19,807.68`, `states=236.56`, `scratch=65.99`), peak **`20,340 / 22,563 MiB` (`2,223 MiB` free)** — `36 MiB` leaner than `llama-server` DFlash `Q8_0` (`20,376 MiB`). Uses `attn_in_next` taps (`[20,24,28,32,36]`, `avg AL=5.231`), `DF_GQA_SPLITS=3` (48 CTAs) FlashDecoding draft GQA, 2-stage `dim3(32, 7)` Top-16 logits extractor, and exact read-only rollback buffers for GDN/PLE/QSA indexer.
  - **`DFlash2` FP8 + NVFP4 KV (`max_seq=32,768`):** `20,151.23 MiB` slab (`states=271.56 MiB`, `scratch=71.99 MiB`), peak **`20,380 / 22,563 MiB` (`2,183 MiB` free)** — `4×` context window for `+40 MiB` VRAM!
  - **Key `M=8` Verify Kernels (M3B Verified):** `bf16_gemv_coop_row_kernel` (threshold `N<=640`, covering `a`/`b`/router/indexer), `fp8_b128_gemv_smem_evict_kernel` (116 persistent CTAs, `M>1 && K<=2048`, `L2::evict_first`, up to `216 GB/s`), `fp8_b128_gemv_coop_row_kernel` (persistent grid-stride `L2::evict_first`, `(N<=512 && K>=2048) || (M>1 && K>=4096)`, `168–169 GB/s`), `fp8_b128_gemv_k256_kernel` (`mHC up`), `L2::evict_first` `lm_head_fp8_batch_kernel`, direct-to-save `gdn_causal_conv1d_silu_kernel` (eliminating 3 DtoD copies/layer), and hybrid `MoE M=8` (zero-spill `gate_up` v2 `242.6 GB/s` + 174-CTA half-warp `uint4` `nvfp4_moe_down_coal_kernel` `233.6 GB/s`).
  - **Milestone 3B Verified Static Slabs (`--max-chunk 512` default, FP8 Indexer Keys, `M=8` Draft/Verify CUDA Graphs + Async Commit):**
    - **Flat `8K` (`NVFP4` KV, `fp8_idx_k=true`):** `20,068.00 MiB` slab (`weights=19,807.68`, `states=119.13`, `scratch=108.76`), peak **`20,294 / 22,563 MiB` (`2,269 MiB` free)**; `m2_dijkstra = 153.56 tok/s`, `m2_pp512 = 1,513.31` / `214.63 tok/s`, `m2_pp2048 = 1,451.83` / `197.55 tok/s`, `32.46s` zero-disk cold boot (`29.67s @ 1,377 MB/s` + `2.79s`).
    - **Two-Tier `1M` Context (`max_seq=1,048,576`, auto-sized):** `NVFP4KVGroup` (`2,304 B` exact 4-token group) with Tier-1 VRAM hot ring (**`253,952 tok`**, `63,488` groups) + Tier-2 `MADV_HUGEPAGE` Host RAM (**`5.62 GiB`**) + compact FP8 per-group scaled QSA indexer keys (`33 B/tok/layer` = `330 MiB` @ 1M) + tiled indexer score scratch (`QSA_IDX_SCORE_TILE=16` -> `<=16 MiB` @ 1M) + shared `9.0 MiB` cold-gather window (`4,096` deduplicated groups). `21,770.00 MiB` slab (`states=1,796.56`, `scratch=133.65`), peak **`21,996 / 22,563 MiB` (`567 MiB` free)**; `pp512 = 1,477.70` / `213.72 tok/s`.
    - **Graph Capture:** `M=1` decode, `M=8` DFlash2 draft (incl. `lm_head`, top-16, selector GEMM, DtoH), and `M=8` read-only verify are captured with `cudaStreamCaptureModeThreadLocal` + `d_pos_`, pipelined behind async event-timed commit (`+2.0%–3.0%`, 100% bit-exact, auto-falls back when `pos` spills past Tier-1 hot ring).
  - **Draft Head Finding:** After 2-stage `topk_logits` (`22.2×`) + FlashDecoding draft GQA (`8.5×`), Full 248K FP8 draft head (`4.58–5.53 ms`) outperformed the naive `0..16383` 32 MiB persisting-L2 shortlist everywhere while saving `32 MiB` VRAM (`--dflash2-shortlist` remains available for future frequency-ordered vocab tables).
- **Host RAM (`51 GiB` available, `MADV_HUGEPAGE` zero-prefill `HostBuffer<T>`):** `19.11 GiB` FP8 Engram (128 shards, precomputed 256-entry FP8→BF16 LUT) + `0.95 GiB` `embed_tokens` + `242.50 MiB` DFlash2 selector codebooks + optional `5.62 GiB` Tier-2 `NVFP4KVGroup` backing at 1M context (zero-disk HTTP streaming writes directly into hugepage host buffers; local disk mode uses `posix_fadvise(DONTNEED)`).

### Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini` + Bundled DSpark)
- **Weights (L4 VRAM):** `~17.32 GiB` (`14.594` NVFP4/MXFP8 routed experts + `1.350` BF16 attention + `0.862` BF16 `lm_head` + `0.606` DSpark `mtp.safetensors` + `0.110` routers/AttnRes/cross-pass; Vision `0.593` & `embed` `0.862` in Host RAM).
- **States & KV (L4 VRAM):** `~4.52 GiB` free for FP8 `last_loop` / shared KV cache + AttnRes buffers + activations.
