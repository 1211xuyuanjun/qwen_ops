#!/usr/bin/env python3
"""Benchmark TileLang flash-attention vs PyTorch ``F.scaled_dot_product_attention``.

Compares precision (via ``validate_tensor_match``) and latency (TFLOPS)
across multiple (B, S, H) shapes with GQA.

Usage::

    python bench_attention.py
"""

import argparse
import os
import sys
import time
import warnings

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", ".*cuBLAS.*context.*")

sys.path.insert(0, os.path.dirname(__file__))

# Path to the shared validation util (validate_tensor_match)
_UTIL_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "../../../../../kernel"))
if _UTIL_DIR not in sys.path:
    sys.path.insert(0, _UTIL_DIR)

from util import validate_tensor_match
from tilelang.profiler import do_bench

from ops import gqa_attention_op

# ── Helpers ────────────────────────────────────────────────────────────────


def _sdpa_ref(q, k, v, is_causal, groups, scale):
    """PyTorch SDPA reference.

    Args:
        q: (B, S, HQ, D) in TileLang layout
        k: (B, S, HK, D)
        v: (B, S, HK, D)
    Returns:
        (B, S, HQ, D)
    """
    B, S, HQ, D = q.shape
    HK = k.shape[2]

    # Transpose to (B, H, S, D) for SDPA
    q_t = q.transpose(1, 2).contiguous()   # (B, HQ, S, D)
    k_t = k.transpose(1, 2).contiguous()   # (B, HK, S, D)
    v_t = v.transpose(1, 2).contiguous()   # (B, HK, S, D)

    if groups > 1:
        # Manual GKA expansion: repeat K/V heads
        k_t = k_t.repeat_interleave(groups, dim=1)  # (B, HQ, S, D)
        v_t = v_t.repeat_interleave(groups, dim=1)  # (B, HQ, S, D)

    out = F.scaled_dot_product_attention(
        q_t, k_t, v_t,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=is_causal,
        scale=scale,
    )
    # Transpose back to (B, S, HQ, D)
    return out.transpose(1, 2).contiguous()


def _tile_attn(q, k, v, is_causal, groups, scale):
    return gqa_attention_op(q, k, v, is_causal=is_causal, groups=groups, scaling=scale)


def _compute_flops(B, S, HQ, is_causal):
    """Approximate FLOPs for flash attention (Q@K^T + P@V)."""
    flops_per_matmul = 2.0 * B * HQ * S * S
    total = 2 * flops_per_matmul
    if is_causal:
        total *= 0.5
    return total


# ── Benchmark configs ─────────────────────────────────────────────────────

SCENARIOS = [
    # (label, batch, seq_len, num_heads, num_kv_heads, head_dim, is_causal)
    ("small-noncausal",  1,  512,  4,  2, 128, False),
    ("small-causal",     1,  512,  4,  2, 128, True),
    ("medium-noncausal", 1, 1024,  8,  4, 128, False),
    ("medium-causal",    1, 1024,  8,  4, 128, True),
    ("large-causal",     1, 4096, 32,  8, 128, True),
]

_WARMUP = 25
_REP = 100


def bench_one(label, B, S, HQ, HK, D, is_causal):
    print(f"\n{'=' * 80}")
    print(f"  {label}:  B={B}  S={S}  HQ={HQ}  HK={HK}  D={D}  causal={is_causal}")
    print(f"{'=' * 80}")

    groups = HQ // HK
    scale = D ** -0.5
    total_flops = _compute_flops(B, S, HQ, is_causal)

    # Random inputs (bfloat16)
    q = torch.randn(B, S, HQ, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, S, HK, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, S, HK, D, device="cuda", dtype=torch.bfloat16)

    # ── Precision via validate_tensor_match ──────────────────────────────
    with torch.inference_mode():
        ref_out = _sdpa_ref(q, k, v, is_causal, groups, scale)
        tile_out = _tile_attn(q, k, v, is_causal, groups, scale)

    diff_score = validate_tensor_match(
        ref_out, tile_out,
        tolerance=0.05,
        tensor_name=f"attn_{label}",
        should_raise=False,
    )

    # Also keep max-diff / cos-sim for reference
    r_f = ref_out.float().flatten()
    t_f = tile_out.float().flatten()
    max_diff = (r_f - t_f).abs().max().item()

    print(f"  Precision:")
    print(f"    validate_tensor_match diff: {diff_score:.6e}")
    print(f"    MaxDiff (abs):              {max_diff:.3e}")

    # ── Timing ───────────────────────────────────────────────────────────
    # SDPA timing (manual CUDA events)
    def time_sdpa():
        q_t = q.transpose(1, 2).contiguous()
        k_t = k.transpose(1, 2).contiguous()
        v_t = v.transpose(1, 2).contiguous()
        if groups > 1:
            k_t = k_t.repeat_interleave(groups, dim=1)
            v_t = v_t.repeat_interleave(groups, dim=1)
        for _ in range(_WARMUP):
            F.scaled_dot_product_attention(
                q_t, k_t, v_t, attn_mask=None, dropout_p=0.0,
                is_causal=is_causal, scale=scale,
            )
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(_REP):
            F.scaled_dot_product_attention(
                q_t, k_t, v_t, attn_mask=None, dropout_p=0.0,
                is_causal=is_causal, scale=scale,
            )
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / _REP

    # TileLang timing (do_bench)
    def time_tile():
        try:
            return do_bench(
                lambda: gqa_attention_op(q, k, v, is_causal=is_causal, groups=groups, scaling=scale),
                warmup=_WARMUP, rep=_REP,
            )
        except Exception:
            return float("nan")

    t_sdpa = time_sdpa()
    t_tile = time_tile()

    # TFLOPS
    sdpa_tflops = total_flops / t_sdpa * 1e-9 if t_sdpa > 0 else 0
    tile_tflops = total_flops / t_tile * 1e-9 if t_tile > 0 else 0
    speedup = t_sdpa / t_tile if t_tile > 0 else float("inf")

    print(f"  Timing:")
    print(f"    SDPA:           {t_sdpa:.3f} ms  ({sdpa_tflops:.2f} TFLOPS)")
    print(f"    TileLang flash: {t_tile:.3f} ms  ({tile_tflops:.2f} TFLOPS)")
    print(f"    Speedup:        {speedup:.2f}x")

    return {
        "label": label,
        "B": B, "S": S, "HQ": HQ, "HK": HK, "D": D,
        "causal": is_causal,
        "validate_diff": diff_score,
        "max_diff": max_diff,
        "total_flops": total_flops,
        "sdpa_ms": t_sdpa,
        "tile_ms": t_tile,
        "sdpa_tflops": sdpa_tflops,
        "tile_tflops": tile_tflops,
        "speedup": speedup,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rep", type=int, default=100)
    args = parser.parse_args()
    global _WARMUP, _REP
    _WARMUP = args.warmup
    _REP = args.rep

    if not torch.cuda.is_available():
        print("CUDA required.")
        return

    results = []
    for label, B, S, HQ, HK, D, causal in SCENARIOS:
        r = bench_one(label, B, S, HQ, HK, D, causal)
        results.append(r)

    # ── Summary table ──────────────────────────────────────────────────
    print("\n\n")
    print("=" * 140)
    print("  SUMMARY")
    print("=" * 140)
    header = (
        f"  {'Scenario':<22} {'Shape':<20} {'ValDiff':<10} {'MaxDiff':<10} "
        f"{'SDPA(ms)':<10} {'Tile(ms)':<10} {'SDPA TFLOPS':<12} {'Tile TFLOPS':<12} {'Speedup':<8}"
    )
    print(header)
    print("  " + "-" * 118)
    for r in results:
        shape = f"{r['B']}x{r['S']}x{r['HQ']}x{r['D']}"
        print(
            f"  {r['label']:<22} {shape:<20} "
            f"{r['validate_diff']:<10.3e} {r['max_diff']:<10.3e} "
            f"{r['sdpa_ms']:<10.3f} {r['tile_ms']:<10.3f} "
            f"{r['sdpa_tflops']:<12.2f} {r['tile_tflops']:<12.2f} "
            f"{r['speedup']:<8.2f}x"
        )
    print("  " + "-" * 118)


if __name__ == "__main__":
    main()
