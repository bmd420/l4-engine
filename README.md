# l4-engine

Bare-metal **C++20 / CUDA (`sm_89`)** inference engine built strictly for **Google Colab NVIDIA L4** (`22,563 MiB` `cuMemGetInfo`, `264 GB/s` GDDR6, `33 MiB` persisting L2, `120 / 240 TFLOPS` FP16/FP8→FP32, 72W TDP).

Runs **Qwen4-35B-A3B** (`NVFP4` routed experts + `FP8` dense + `19.11 GiB` host-RAM Engram + **DFlash2** block-diffusion speculation) with **zero PyTorch at runtime**, **zero disk footprint** (parallel HTTP Range streaming straight into `MADV_HUGEPAGE` RAM + L4 VRAM), and a **1.5 MiB** precompiled `cp312-abi3` wheel exposing an OpenAI-compatible HTTP/SSE server.

## Measured Performance (Live Colab L4, Zero Disk)

Compared against `llama-server b13492` (`UD-IQ4_XS` on the same L4 VM, `ctx=8192`):

| Benchmark | `llama-server` MTP / DFlash | `l4-engine` (Exact, `B=0`) | `l4-engine` (Opt-In `MoE-Spec`) | Speedup vs `llama-server` |
| :--- | ---: | ---: | ---: | ---: |
| `paris` (decode) | `91.8` / `90.7 tok/s` | **`136.0 tok/s`** | `147.6 tok/s` (`B=32`, `64/64`) | **`1.48×`** (exact) |
| `dijkstra` (coding decode) | `93.5` / `83.2 tok/s` | **`156.8 tok/s`** (`160.0` @ `T=0.7`) | `166.2–170.6 tok/s` (`B=24/40`) | **`1.68×` / `1.89×`** (exact) |
| `math` (decode) | `100.8` / `83.3 tok/s` | **`138.2 tok/s`** | `149.8 tok/s` (`B=24`) | **`1.37×`** (exact) |
| `general` (decode) | — | **`92.1 tok/s`** (`+39%` vs `M=1` `66.2`) | `98.7 tok/s` (`B=40`) | Adaptive `M*` |
| `pp512_tg128` | `120.1` / `124.1 tok/s` | **`236.3 tok/s`** (`AL=8.000`) | `233.3 tok/s` (`B=24`) | **`1.90×`** (exact) |
| `pp512` / `pp1024` / `pp2048` | `1,605` / `1,638` / — | **`2,520` / `2,847` / `2,832 tok/s`** | — | **`1.57×` / `1.74×`** |
| Zero-disk cold boot (`40.6 GiB`) | `~106s` (disk dl + load) | **`33.4–36.3s`** (`+0.0 MiB` disk) | — | **`~3.0×`** |

- **Peak VRAM:** `20.3 GiB / 22.6 GiB` (`~2.2 GiB` free @ `8K` ctx, `chunk=512`; `20.7 GiB` / `1.89 GiB` free @ `chunk=2048`); auto 2-tier paged `NVFP4` KV scales up to **`1M` tokens** (`254K` hot VRAM + `5.62 GiB` host RAM, `567 MiB` free).
- **Multi-turn prefix reuse:** `9.2×` TTFT speedup (`196.5 → 21.4 ms`, `32/32` exact); 1-slot host checkpoint restore: `17.3 ms`.
- **Verification:** **`18/18` CUDA kernel FP32 parity suites** (86 checks), **`10/10` Python P0 tests**, live Qwen4 `<think>`/`</think>` splitting verified, `test_http_stream` fault-injection pass, `64/64` 2-tier spill parity.

See [BENCHMARKS.md](BENCHMARKS.md) for the full empirical ledger.

## Key Features

- **Static `cuMemCreate`/`cuMemMap` VRAM Slab:** `194 MiB` clean C++ CUDA context (`libcuda` + `libcudart` only, zero PyTorch, zero `cuBLASLt`).
- **Zero-Disk HTTP Range Streaming:** 12 parallel `libcurl` streams with header-first gap coalescing (skips `2.43 GiB` unused `visual`/`mtp` tensors over the wire), strict `Content-Range` validation, adaptive tail retry, and streaming `BF16 → FP8` quantization.
- **Exact Speculative Decoding & Opt-In `MoE-Spec`:** DFlash2 FP8 block-diffusion drafter (packed `QKV`/`gate_up`, `DF_GQA_SPLITS=29`) with **Dynamic+Frequency NVFP4-28K L2-pinned shortlist** (`31.50 MiB <= 33 MiB` persisting L2, `57 µs @ 557 GB/s`), **online-EMA confidence-guided adaptive verify** `M* ∈ {3, 5, 8}`, **BF16 TC FlashAttention-2 QSA prefill** (`3.7×–4.7×`), CUDA Graphs, exact `T > 0` Leviathan/Chen rejection sampling, and optional CUDA-Graph-safe `--moe-spec-budget <B>` tail-budgeting (default `0` = OFF/exact).
- **Zero-PyTorch OpenAI API (`l4-serve`):** Rust `tokenizers` (`>=0.20,<1.0`), Jinja2 ChatML/thinking renderer, token-ID-level `<think>`/`</think>` splitting (handles `"special": true` tags cleanly), O(n) UTF-8 streaming detokenizer, optional Bearer auth, CORS opt-in, and queue/validation limits.

## Quickstart (Colab L4)

Requires Python `>=3.12` and CUDA 13 (`sm_89`). Build the wheel or install a prebuilt `l4_engine-*-cp312-abi3-linux_x86_64.whl`:

```bash
pip install .
```

Start the OpenAI-compatible SSE server (streams directly from Hugging Face, `0 B` disk):

```bash
l4-serve --host 127.0.0.1 --port 8000 --max-seq 8192 --nvfp4-kv
# Optional: set HF_TOKEN for gated repos and L4_API_KEY for Bearer auth
```

Or call directly from Python:

```python
from l4_engine import EngineConfig, Qwen4Engine

with Qwen4Engine(config=EngineConfig(max_seq_len=8192, nvfp4_kv=True)) as eng:
    res = eng.chat([{"role": "user", "content": "Explain FlashDecoding briefly."}])
    print(res.text, f"({res.decode_tok_s:.1f} tok/s, AL={res.avg_accept_len:.2f})")
```

## Documentation

- [BENCHMARKS.md](BENCHMARKS.md) — Append-only verified Colab L4 hardware & kernel ledger.
- [DESIGN.md](DESIGN.md) — Living architecture spec, static VRAM slab maps, and execution graph contracts.
- [ROADMAP.md](ROADMAP.md) — Technical audit, post-4C.1/4C.2/4D-P1 evaluation, and next exact L4 targets.
- [AGENTS.md](AGENTS.md) — Hardware contract, verification discipline, and Colab CLI hygiene rules.
