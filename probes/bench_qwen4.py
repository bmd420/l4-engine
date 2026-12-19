"""Reproducible one-command Qwen4-35B-A3B benchmark & parity suite for Google Colab L4.

Usage (on Colab L4 after building `l4_qwen4_cli` or installing the `l4_engine` wheel):
    python probes/bench_qwen4.py [--cli ./build/l4_qwen4_cli] [--skip-spill] [--skip-sampling]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import urllib.request


MODEL_REPO = "willyb23/Qwen4-35B-A3B-NVFP4-FP8-Dense"
DFLASH2_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"

PARIS_IDS = "760,6511,314,9338,369"
DIJKSTRA_PROMPT = (
    "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, "
    "with type annotations and complexity analysis.\n\n```python\n"
)
MATH_PROMPT = (
    "Solve step by step: A store sells apples for $2 each and oranges for $3 each. "
    "Maria buys 14 fruits total and spends $35. How many apples and how many oranges did she buy?"
)
GENERAL_PROMPT = (
    "Explain clearly how L2 cache residency controls and persistent CUDA kernels reduce memory "
    "bottlenecks in sparse Mixture-of-Experts inference on GPUs with limited GDDR6 bandwidth."
)
FILL_TEXT = (
    "The quick brown fox jumps over the lazy dog while computing sparse matrix multiplication "
    "on NVIDIA L4 GPUs. "
)


def _fetch_tokenizer_json(dest: pathlib.Path) -> pathlib.Path:
    if dest.exists():
        return dest
    url = f"https://huggingface.co/{MODEL_REPO}/resolve/main/tokenizer-compat/tokenizer.json"
    req = urllib.request.Request(url, headers={"User-Agent": "l4-engine/0.3.1"})
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=30) as r:
        dest.write_bytes(r.read())
    return dest


def _run(cmd: list[str]) -> str:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines: list[str] = []
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = p.wait()
    if rc != 0:
        raise SystemExit(rc)
    return "".join(lines)


def _parse_toks(txt: str) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for line in txt.splitlines():
        if line.startswith("[toks ] "):
            k, v = line[8:].split(":", 1)
            out[k.strip()] = [int(x) for x in v.strip().split()]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default="./build/l4_qwen4_cli")
    ap.add_argument("--model", default=MODEL_REPO)
    ap.add_argument("--dflash2", default=DFLASH2_REPO)
    ap.add_argument("--max-chunk", type=int, default=512)
    ap.add_argument("--skip-spill", action="store_true")
    args = ap.parse_args()

    from tokenizers import Tokenizer

    tok_path = _fetch_tokenizer_json(pathlib.Path("/tmp/qwen4_tok.json"))
    tok = Tokenizer.from_file(str(tok_path))
    enc = lambda s: ",".join(str(x) for x in tok.encode(s).ids)
    base_ids = tok.encode(FILL_TEXT).ids
    rep = lambda n: ",".join(str(base_ids[i % len(base_ids)]) for i in range(n))

    suite_path = pathlib.Path("/tmp/l4_bench_suite.txt")
    suite_path.write_text(
        f"paris|64|{PARIS_IDS}\n"
        f"dijkstra|192|{enc(DIJKSTRA_PROMPT)}\n"
        f"math|192|{enc(MATH_PROMPT)}\n"
        f"general|192|{enc(GENERAL_PROMPT)}\n"
        f"pp512_tg128|128|{rep(512)}\n"
        f"pp2048_tg64|64|{rep(2048)}\n",
        encoding="utf-8",
    )

    out_flat = _run([
        args.cli,
        "--model-dir", args.model,
        "--dflash2-dir", args.dflash2,
        "--max-seq", "8192",
        "--max-chunk", str(args.max_chunk),
        "--nvfp4-kv",
        "--suite-file", str(suite_path),
    ])

    if not args.skip_spill:
        spill_path = pathlib.Path("/tmp/l4_spill_suite.txt")
        spill_path.write_text(f"general|64|{rep(2560)}\n", encoding="utf-8")
        flat_cmp_path = pathlib.Path("/tmp/l4_flat2560_suite.txt")
        flat_cmp_path.write_text(f"general|64|{rep(2560)}\n", encoding="utf-8")
        out_f2560 = _run([
            args.cli, "--model-dir", args.model, "--dflash2-dir", args.dflash2,
            "--max-seq", "8192", "--max-chunk", str(args.max_chunk), "--nvfp4-kv",
            "--suite-file", str(flat_cmp_path),
        ])
        out_sp2560 = _run([
            args.cli, "--model-dir", args.model, "--dflash2-dir", args.dflash2,
            "--max-seq", "8192", "--max-chunk", str(args.max_chunk),
            "--kv-vram-tokens", "2048", "--nvfp4-kv",
            "--suite-file", str(spill_path),
        ])
        tf = _parse_toks(out_f2560).get("general", [])
        ts = _parse_toks(out_sp2560).get("general", [])
        exact = sum(1 for a, b in zip(tf, ts) if a == b)
        print(f"\n[SPILL PARITY] flat vs 2tier(hot=2048) pp2560 exact={exact}/{min(len(tf), len(ts))}", flush=True)
        if tf != ts:
            sys.exit(1)

    _ = out_flat
    print("\n[bench_qwen4] DONE", flush=True)


if __name__ == "__main__":
    main()
