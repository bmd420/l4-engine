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
5. **Zero-Disk, Zero-JIT Streaming Colab Wheel**
   - Precompiled `-arch=sm_89` `.cubin` inside a `<10 MB` Python wheel.
   - Multi-stream HTTP Safetensors loader repacks fragmented expert tensors (e.g., 124,267 tensors in Qwen4) into contiguous `[256, ...]` GPU buffers on-the-fly on 6 Cascade Lake cores → pinned DMA straight to L4 VRAM, bypassing slow virtualized disk.

## 2. Target Model Static VRAM Slab Maps (`21.845 GiB` = `22,369 MiB` Clean Free Budget)

### Qwen4-35B-A3B (`willyb23` FP8-Dense + On-the-Fly FP8 `lm_head`)
- **Milestone 1 Verified Static Slab (`20,143.7 MiB` allocated, `20,631 MiB` peak `cuMemGetInfo`, `1,932 MiB` free):**
  - **Weights (`19,875.3 MiB` / `19.41 GiB`):** `17,280.1 MiB` contiguous `[256, ...]` NVFP4 routed experts (separate `gate`/`up` `weight_scale_2[256][2]`) + `1,340.3 MiB` FP8 block-128 dense (`GDN` 960 + `QSA` 260 + shared 120) + `769.0 MiB` BF16 (`81x mHC` 654.3 + routers 40 + PLE device 40.1 + QSA indexer 25 + GDN small 9.4) + `486.0 MiB` on-the-fly per-row FP8 `lm_head`.
  - **States & 8K KV (`226.6 MiB`):** `60.0 MiB` FP32 GDN recurrent state (`30 x [32, 128, 128]`) + `1.41 MiB` GDN conv1d state (`30 x [3, 8192]`) + `0.14 MiB` PLE dilated conv1d state (`[9, 8192]`) + `160.0 MiB` BF16 QSA KV (`8192` tokens) + `5.0 MiB` QSA compressed indexer keys.
  - **Static Activation Scratchpad (`41.8 MiB`):** Supports `256`-token prefill chunks with 4 aliased `[256, 8192]` scratch banks + zero-sync GPU MoE task sorter.
- **Milestone 2 Target Upgrades:** On-the-fly FP8 mHC (`-327 MiB` VRAM, `-1.24 ms/tok`) + NVFP4 QSA KV (`~260K` VRAM / `1M` w/ host RAM spillover) + `~0.43 GiB` DFlash 2 (or `~0.48 GiB` NVFP4 MTP + `32 MiB` L2-pinned Shortlist) fits comfortably inside the `1,932 + 327 = 2,259 MiB` free headroom.
- **Host RAM (`51 GiB` available):** `19.11 GiB` FP8 Engram (128 shards, precomputed 256-entry FP8→BF16 LUT) + `0.95 GiB` `embed_tokens` (`posix_fadvise(DONTNEED)` drops shard page cache on load -> ~20.5 GiB resident RAM).

### Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini` + Bundled DSpark)
- **Weights (L4 VRAM):** `~17.32 GiB` (`14.594` NVFP4/MXFP8 routed experts + `1.350` BF16 attention + `0.862` BF16 `lm_head` + `0.606` DSpark `mtp.safetensors` + `0.110` routers/AttnRes/cross-pass; Vision `0.593` & `embed` `0.862` in Host RAM).
- **States & KV (L4 VRAM):** `~4.52 GiB` free for FP8 `last_loop` / shared KV cache + AttnRes buffers + activations.
