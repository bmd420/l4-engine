"""tests/verify_qwen4_parity.py
Colab L4 Milestone 1 Parity & Benchmark Harness for l4-engine (Qwen4-35B-A3B).
PyTorch/safetensors are used ONLY here in tests/ as an exact 1-layer-at-a-time reference oracle
(strictly matching upstream HuggingFace modeling_qwen4_moe.py) to validate our zero-PyTorch C++/CUDA runtime.
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


# ============================================================================
# Exact Dequantizers (verified against Qwen/Qwen4-35B-A3B BF16 in Step 1.0)
# ============================================================================

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_nvfp4(w_u8: torch.Tensor, s_fp8: torch.Tensor, s2_f32: torch.Tensor, device="cuda") -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 [N, K/2] U8 + [N, K/16] F8_E4M3 + scalar F32 -> BF16 [N, K]."""
    w_u8 = w_u8.to(device)
    lut = E2M1_LUT.to(device)
    lo = lut[(w_u8 & 0xF).to(torch.long)]
    hi = lut[(w_u8 >> 4).to(torch.long)]
    # Interleave even (lo) and odd (hi) columns -> [N, K]
    N, half_K = w_u8.shape
    w = torch.stack([lo, hi], dim=-1).reshape(N, half_K * 2)
    s1 = s_fp8.to(device).to(torch.float32).repeat_interleave(16, dim=-1)
    s2 = s2_f32.to(device).float()
    return (w * s1 * s2).to(torch.bfloat16)


def dequant_fp8_b128(w_fp8: torch.Tensor, s_inv: torch.Tensor, device="cuda") -> torch.Tensor:
    """Dequantize willyb23 block-128 FP8 [N, K] + [N/128, K/128] F32 -> BF16 [N, K]."""
    w = w_fp8.to(device).to(torch.float32)
    s = s_inv.to(device).to(torch.float32).repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    return (w * s).to(torch.bfloat16)


class LazySafetensors:
    """Memory-efficient lazy tensor reader across all model-*.safetensors shards."""

    def __init__(self, model_dir: str):
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(idx_path, "r") as f:
            self.weight_map = json.load(f)["weight_map"]
        self.model_dir = model_dir
        self._handles = {}

    def _get_handle(self, shard: str):
        if shard not in self._handles:
            self._handles[shard] = safe_open(os.path.join(self.model_dir, shard), framework="pt", device="cpu")
        return self._handles[shard]

    def get(self, key: str) -> torch.Tensor:
        return self._get_handle(self.weight_map[key]).get_tensor(key)

    def get_slice(self, key: str):
        return self._get_handle(self.weight_map[key]).get_slice(key)


# ============================================================================
# Exact Reference Forward Matching modeling_qwen4_moe.py (1 layer at a time)
# ============================================================================

def rms_norm_1plus(x: torch.Tensor, w: torch.Tensor, group_size: int | None = None, eps: float = 1e-6) -> torch.Tensor:
    dtype = x.dtype
    gs = group_size if group_size is not None else x.shape[-1]
    xf = x.float().unflatten(-1, (-1, gs))
    var = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return (xf.flatten(-2) * (1.0 + w.float())).to(dtype)


def rms_norm_gated(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    xn = (xf * torch.rsqrt(var + eps)).to(dtype)
    scaled = w * xn
    return (scaled * torch.sigmoid(z.float())).to(dtype)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [S, H, D], cos/sin: [S, 1, 64]
    rd = cos.shape[-1]
    xr, xn = x[..., :rd], x[..., rd:]
    half = rd // 2
    rot = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1)
    xr = xr * cos + rot * sin
    return torch.cat([xr, xn], dim=-1)


def hc_mix_ref(hyper_in: torch.Tensor, st: LazySafetensors, prefix: str, use_combine: bool, device="cuda"):
    hc_norm = st.get(f"{prefix}.hc_norm.weight").to(device)
    w_down = st.get(f"{prefix}.input_mix_weight_down.weight").to(device)
    w_up = st.get(f"{prefix}.input_mix_weight_up.weight").to(device)
    normed = rms_norm_1plus(hyper_in, hc_norm, group_size=2048)
    mix = F.silu(F.linear(normed, w_down) / 4.0)
    mix = torch.sigmoid(F.linear(mix, w_up)).unflatten(-1, (4, 2048))
    mixed = (mix * normed.unflatten(-1, (4, 2048))).mean(dim=-2)
    if not use_combine:
        return mixed, None
    w_inj = st.get(f"{prefix}.block_inject_weight.weight").to(device)
    inj = 2.0 * torch.sigmoid(F.linear(normed, w_inj) / 4.0)
    return mixed, inj


def ple_ref(hyper_in: torch.Tensor, token_ids: list[int], st: LazySafetensors, device="cuda") -> torch.Tensor:
    eos = 248044
    m = st.get("model.language_model.layers.1.ple.ple_embedding.layer_multipliers").tolist()
    offs = st.get("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets").tolist()
    vsizes = st.get("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes").tolist()
    w_scale = float(st.get("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale").item())
    rps = 1250028

    prev2, prev1 = eos, eos
    rows = []
    for tok in token_ids:
        s0, s1 = tok, prev1
        s2 = eos if prev1 == eos else prev2
        mix2 = (s0 * m[0]) ^ (s1 * m[1])
        mix3 = mix2 ^ (s2 * m[2])
        parts = []
        for h in range(16):
            mx = mix2 if h < 8 else mix3
            gid = (mx % vsizes[h]) + offs[h]
            sh = gid // rps
            lr = gid % rps
            sl = st.get_slice(f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{sh}.weight")
            raw = sl[lr : lr + 1, :].to(torch.float32) * w_scale
            parts.append(raw.to(torch.bfloat16))
        rows.append(torch.cat(parts, dim=-1))
        prev2, prev1 = prev1, tok
    emb = torch.cat(rows, dim=0).to(device)  # [S, 2048]

    pref = "model.language_model.layers.1.ple"
    key = F.linear(emb, st.get(f"{pref}.key_proj.weight").to(device))
    key_normed = rms_norm_1plus(key, st.get(f"{pref}.norm_key.weight").to(device), group_size=2048).unflatten(-1, (4, 2048))
    val = F.linear(emb, st.get(f"{pref}.value_proj.weight").to(device))
    q_normed = rms_norm_1plus(hyper_in, st.get(f"{pref}.norm_query.weight").to(device), group_size=2048).unflatten(-1, (4, 2048))
    gate = (key_normed * q_normed).sum(dim=-1, keepdim=True) / math.sqrt(2048.0)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
    gv_norm = rms_norm_1plus(gv, st.get(f"{pref}.norm_conv.weight").to(device), group_size=2048)

    # Dilated causal conv1d (k=4, d=3, silu)
    cw = st.get(f"{pref}.conv1d.weight").to(device)  # [8192, 1, 4]
    x_c = gv_norm.transpose(0, 1).unsqueeze(0)  # [1, 8192, S]
    out_c = F.conv1d(x_c, cw, bias=None, padding=9, groups=8192, dilation=3)[:, :, : x_c.shape[-1]]
    out_c = F.silu(out_c).squeeze(0).transpose(0, 1)
    return (gv + out_c).to(hyper_in.dtype)


def gdn_ref(x: torch.Tensor, st: LazySafetensors, l: int, device="cuda") -> torch.Tensor:
    pref = f"model.language_model.layers.{l}.linear_attn"
    S = x.shape[0]
    w_qkv = dequant_fp8_b128(st.get(f"{pref}.in_proj_qkv.weight"), st.get(f"{pref}.in_proj_qkv.weight_scale_inv"), device)
    w_z = dequant_fp8_b128(st.get(f"{pref}.in_proj_z.weight"), st.get(f"{pref}.in_proj_z.weight_scale_inv"), device)
    w_o = dequant_fp8_b128(st.get(f"{pref}.out_proj.weight"), st.get(f"{pref}.out_proj.weight_scale_inv"), device)
    w_a = st.get(f"{pref}.in_proj_a.weight").to(device)
    w_b = st.get(f"{pref}.in_proj_b.weight").to(device)
    cw = st.get(f"{pref}.conv1d.weight").to(device)
    A_log = st.get(f"{pref}.A_log").to(device).float()
    dt_bias = st.get(f"{pref}.dt_bias").to(device).float()
    norm_w = st.get(f"{pref}.norm.weight").to(device)

    qkv = F.linear(x, w_qkv)  # [S, 8192]
    z = F.linear(x, w_z).reshape(S * 32, 128)
    a = F.linear(x, w_a).float()
    b = F.linear(x, w_b).float()

    qkv_c = F.conv1d(qkv.transpose(0, 1).unsqueeze(0), cw, padding=3, groups=8192)[:, :, :S]
    qkv = F.silu(qkv_c).squeeze(0).transpose(0, 1)
    q, k, v = torch.split(qkv, [2048, 2048, 4096], dim=-1)
    q = q.reshape(S, 16, 128).repeat_interleave(2, dim=1).float()
    k = k.reshape(S, 16, 128).repeat_interleave(2, dim=1).float()
    v = v.reshape(S, 32, 128).float()
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)

    beta = torch.sigmoid(b)
    g = -A_log.exp() * F.softplus(a + dt_bias)

    state = torch.zeros(32, 128, 128, dtype=torch.float32, device=device)
    outs = []
    for t in range(S):
        state = state * g[t].exp()[:, None, None]
        kv_mem = (state * k[t][:, :, None]).sum(dim=1)
        delta = (v[t] - kv_mem) * beta[t][:, None]
        state = state + k[t][:, :, None] * delta[:, None, :]
        outs.append((state * q[t][:, :, None]).sum(dim=1))
    core = torch.stack(outs, dim=0).to(torch.bfloat16).reshape(S * 32, 128)
    normed = rms_norm_gated(core, z, norm_w).reshape(S, 4096)
    return F.linear(normed, w_o)


def qsa_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, st: LazySafetensors, l: int, device="cuda") -> torch.Tensor:
    pref = f"model.language_model.layers.{l}.self_attn"
    S = x.shape[0]
    wq = dequant_fp8_b128(st.get(f"{pref}.q_proj.weight"), st.get(f"{pref}.q_proj.weight_scale_inv"), device)
    wk = dequant_fp8_b128(st.get(f"{pref}.k_proj.weight"), st.get(f"{pref}.k_proj.weight_scale_inv"), device)
    wv = dequant_fp8_b128(st.get(f"{pref}.v_proj.weight"), st.get(f"{pref}.v_proj.weight_scale_inv"), device)
    wo = dequant_fp8_b128(st.get(f"{pref}.o_proj.weight"), st.get(f"{pref}.o_proj.weight_scale_inv"), device)
    qn = st.get(f"{pref}.q_norm.weight").to(device)
    kn = st.get(f"{pref}.k_norm.weight").to(device)

    qg = F.linear(x, wq).reshape(S, 16, 512)
    q, gate = qg.chunk(2, dim=-1)
    q = rms_norm_1plus(q, qn)
    k = rms_norm_1plus(F.linear(x, wk).reshape(S, 2, 256), kn)
    v = F.linear(x, wv).reshape(S, 2, 256)
    q = apply_partial_rope(q, cos, sin)
    k = apply_partial_rope(k, cos, sin)

    # For S <= 2048, QSA indexer selects all causal tokens exactly!
    k_rep = k.repeat_interleave(8, dim=1).transpose(0, 1)  # [16, S, 256]
    v_rep = v.repeat_interleave(8, dim=1).transpose(0, 1)
    q_t = q.transpose(0, 1)
    scores = torch.matmul(q_t.float(), k_rep.float().transpose(-1, -2)) / 16.0
    mask = torch.triu(torch.full((S, S), float("-inf"), device=device), diagonal=1)
    probs = F.softmax(scores + mask, dim=-1).to(torch.bfloat16)
    attn = torch.matmul(probs, v_rep).transpose(0, 1).reshape(S, 4096)
    attn = attn * torch.sigmoid(gate.reshape(S, 4096))
    return F.linear(attn, wo)


def moe_ref(x: torch.Tensor, st: LazySafetensors, l: int, device="cuda") -> torch.Tensor:
    pref = f"model.language_model.layers.{l}.mlp"
    S = x.shape[0]
    w_gate = st.get(f"{pref}.gate.weight").to(device)
    r_logits = F.linear(x, w_gate)
    r_probs = F.softmax(r_logits.float(), dim=-1)
    top_w, top_i = torch.topk(r_probs, 8, dim=-1)
    top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(x.dtype)

    out = torch.zeros_like(x)
    active_exps = sorted(set(top_i.reshape(-1).tolist()))
    for e in active_exps:
        ep = f"{pref}.experts.{e}"
        wg = dequant_nvfp4(st.get(f"{ep}.gate_proj.weight"), st.get(f"{ep}.gate_proj.weight_scale"), st.get(f"{ep}.gate_proj.weight_scale_2"), device)
        wu = dequant_nvfp4(st.get(f"{ep}.up_proj.weight"), st.get(f"{ep}.up_proj.weight_scale"), st.get(f"{ep}.up_proj.weight_scale_2"), device)
        wd = dequant_nvfp4(st.get(f"{ep}.down_proj.weight"), st.get(f"{ep}.down_proj.weight_scale"), st.get(f"{ep}.down_proj.weight_scale_2"), device)
        toks, slots = torch.where(top_i == e)
        xm = x[toks]
        h = F.silu(F.linear(xm, wg)) * F.linear(xm, wu)
        y = F.linear(h, wd) * top_w[toks, slots, None]
        out.index_add_(0, toks, y.to(out.dtype))

    # Shared expert
    sg_w = st.get(f"{pref}.shared_expert_gate.weight").to(device)
    w_sg = dequant_fp8_b128(st.get(f"{pref}.shared_expert.gate_proj.weight"), st.get(f"{pref}.shared_expert.gate_proj.weight_scale_inv"), device)
    w_su = dequant_fp8_b128(st.get(f"{pref}.shared_expert.up_proj.weight"), st.get(f"{pref}.shared_expert.up_proj.weight_scale_inv"), device)
    w_sd = dequant_fp8_b128(st.get(f"{pref}.shared_expert.down_proj.weight"), st.get(f"{pref}.shared_expert.down_proj.weight_scale_inv"), device)
    sh = F.linear(F.silu(F.linear(x, w_sg)) * F.linear(x, w_su), w_sd)
    sh = torch.sigmoid(F.linear(x, sg_w)) * sh
    return out + sh


@torch.no_grad()
def run_pytorch_oracle(model_dir: str, token_ids: list[int], num_layers: int = 40):
    t0 = time.time()
    st = LazySafetensors(model_dir)
    device = "cuda"
    S = len(token_ids)

    # Embed tokens
    emb_sl = st.get_slice("model.language_model.embed_tokens.weight")
    emb = torch.cat([emb_sl[tid : tid + 1, :] for tid in token_ids], dim=0).to(device)
    hyper = emb.repeat(1, 4)  # [S, 8192]

    # Precompute partial RoPE cos/sin [S, 1, 64]
    inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
    pos = torch.arange(S, dtype=torch.float32, device=device)[:, None]
    freqs = pos * inv_freq[None, :]
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).to(torch.bfloat16)[:, None, :]
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).to(torch.bfloat16)[:, None, :]

    saved = {}
    for l in range(num_layers):
        if l == 1:
            hyper = hyper + ple_ref(hyper, token_ids, st, device)
        mixed, inj = hc_mix_ref(hyper, st, f"model.language_model.layers.{l}.attn_hyper_connection", True, device)
        if (l + 1) % 4 == 0:
            blk = qsa_ref(mixed, cos, sin, st, l, device)
        else:
            blk = gdn_ref(mixed, st, l, device)
        hyper = hyper + (blk.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        mixed, inj = hc_mix_ref(hyper, st, f"model.language_model.layers.{l}.mlp_hyper_connection", True, device)
        blk = moe_ref(mixed, st, l, device)
        hyper = hyper + (blk.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        if l in (0, 1, 3, num_layers - 1):
            saved[l] = hyper.float().cpu().numpy()
        if (l + 1) % 10 == 0 or l in (0, 1, 3):
            print(f"[oracle] Layer {l:2d} done ({time.time() - t0:.1f}s) | norm={hyper.float().norm().item():.3f}", flush=True)

    logits = None
    if num_layers == 40:
        final_h, _ = hc_mix_ref(hyper, st, "model.language_model.hyper_connection_mixer", False, device)
        saved[40] = final_h.float().cpu().numpy()
        lm_w = st.get("lm_head.weight").to(device)
        logits = F.linear(final_h[-1:].float(), lm_w.float()).squeeze(0).cpu().numpy()
        del lm_w
    torch.cuda.empty_cache()
    return saved, logits


def compare_arrays(name: str, ref: np.ndarray, got: np.ndarray):
    ref = ref.reshape(-1).astype(np.float64)
    got = got.reshape(-1).astype(np.float64)
    diff = np.abs(ref - got)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    print(f"  [PARITY {name:18s}] cos={cos:.6f} | max_abs={max_abs:.4e} | mean_abs={mean_abs:.4e}", flush=True)
    return cos, max_abs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cli-bin", required=True)
    ap.add_argument("--stage", choices=["layers4", "full40", "all"], default="all")
    args = ap.parse_args()

    compat_dir = os.path.join(args.model_dir, "tokenizer-compat")
    compat_tok = os.path.join(compat_dir, "tokenizer.json")
    if os.path.exists(compat_tok):
        from tokenizers import Tokenizer
        _tk = Tokenizer.from_file(compat_tok)
        class _WrapTok:
            def encode(self, s, add_special_tokens=False): return _tk.encode(s, add_special_tokens=add_special_tokens).ids
            def decode(self, ids): return _tk.decode(ids, skip_special_tokens=False)
        tok = _WrapTok()
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(compat_dir if os.path.isdir(compat_dir) else args.model_dir)
    prompt = "The capital of France is"
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    tok_csv = ",".join(str(x) for x in prompt_ids)
    print(f"[verify] Prompt: {prompt!r} -> ids={prompt_ids}", flush=True)

    if args.stage in ("layers4", "all"):
        print("\n=== STAGE A: 4-Layer Oracle vs l4-engine (L0 GDN, L1 PLE/Engram, L3 QSA) ===", flush=True)
        oracle_layers, _ = run_pytorch_oracle(args.model_dir, prompt_ids, num_layers=4)
        for L in (0, 1, 3):
            dump_p = f"/content/dump_l{L}.bin"
            cmd = [args.cli_bin, "--model-dir", args.model_dir, "--tokens", tok_csv,
                   "--max-new", "0", "--max-layers", "4", "--dump-layer", f"{L}:{dump_p}", "--quiet"]
            subprocess.run(cmd, check=True)
            got = np.fromfile(dump_p, dtype=np.float32)
            cos, _ = compare_arrays(f"Layer {L}", oracle_layers[L], got)
            assert cos > 0.999, f"Layer {L} parity FAILED (cos={cos:.6f})!"

    if args.stage in ("full40", "all"):
        print("\n=== STAGE B: Full 40-Layer Oracle vs Bare-Metal l4-engine ===", flush=True)
        oracle_layers, oracle_logits = run_pytorch_oracle(args.model_dir, prompt_ids, num_layers=40)
        top10_ref = np.argsort(oracle_logits)[::-1][:10]
        print("[oracle] Top-5 prompt logits:", [(int(i), round(float(oracle_logits[i]), 3), tok.decode([int(i)])) for i in top10_ref[:5]], flush=True)

        for mode_name, extra_flags in [("FP8 lm_head (default)", []), ("BF16 lm_head (exact)", ["--bf16-lm-head"])]:
            print(f"\n--- Running l4_qwen4_cli ({mode_name}) ---", flush=True)
            dump_h = "/content/dump_l40.bin"
            dump_l = "/content/dump_logits.bin"
            cmd = [args.cli_bin, "--model-dir", args.model_dir, "--tokens", tok_csv,
                   "--max-new", "64", "--dump-layer", f"40:{dump_h}", "--dump-logits", dump_l] + extra_flags
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
            print(res.stdout, flush=True)

            got_h = np.fromfile(dump_h, dtype=np.float32)
            got_l = np.fromfile(dump_l, dtype=np.float32)
            cos_h, _ = compare_arrays("Final Hidden L40", oracle_layers[40], got_h)
            cos_l, _ = compare_arrays("Logits 248K", oracle_logits, got_l)
            top1_ref, top1_got = int(top10_ref[0]), int(np.argmax(got_l))
            print(f"  [TOP-1 MATCH] oracle={top1_ref} ({tok.decode([top1_ref])!r}) vs l4-engine={top1_got} ({tok.decode([top1_got])!r}) -> {'MATCH' if top1_ref == top1_got else 'DIFF'}", flush=True)

            # Decode generated tokens from stdout
            for line in res.stdout.splitlines():
                if line.startswith("[cli] Generated"):
                    ids_str = line.split(":", 1)[1].strip()
                    gen_ids = [int(x) for x in ids_str.split() if x.strip()]
                    print(f"  [DECODED TEXT] {prompt}{tok.decode(gen_ids)}", flush=True)

        # Stage C: Long-prefill (512 tok) + 128-tok decode benchmark (apples-to-apples with llama-bench!)
        print("\n=== STAGE C: Milestone 1 Apples-to-Apples Benchmark (pp512 + tg128, FP8 lm_head) ===", flush=True)
        long_prompt = (prompt_ids * 120)[:512]
        long_csv = ",".join(str(x) for x in long_prompt)
        cmd = [args.cli_bin, "--model-dir", args.model_dir, "--tokens", long_csv,
               "--max-new", "128", "--ignore-eos", "--max-seq", "8192"]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
        print(res.stdout, flush=True)


if __name__ == "__main__":
    main()
