#!/usr/bin/env python3
"""Benchmark gqa.py flash-attention fwd+bwd:
  1. atomic vs split backward — time comparison
  2. vs F.scaled_dot_product_attention — precision + time

Uses the model's actual shapes: B=64, S=352, HQ=4, HK=2, D=128 (causal).
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn.functional as F
from tilelang.profiler import do_bench

from gqa import attention, flashattn_fwd, ref_program

# ─── Config ───────────────────────────────────────────────────────────────
SHAPES = [
    # (label, B, S, HQ, HK, D, causal)
    ("model-shape",   64, 352, 4, 2, 128, True),
    ("small",          4, 352, 4, 2, 128, True),
    ("medium",         8, 512, 8, 4, 128, True),
    ("large",          2, 1024, 16, 4, 128, True),
]

DTYPE = torch.float16


def compute_correlation(a, b):
    """1 - 2(a·b)/(|a|²+|b|²), lower is better."""
    a, b = a.double().flatten(), b.double().flatten()
    norm_sum = (a * a + b * b).sum()
    if norm_sum == 0:
        return 0.0
    return (1.0 - 2 * (a * b).sum() / norm_sum).item()


def sdpa_fwd_bwd(q, k, v, causal, groups, scale):
    """SDPA forward+backward reference."""
    B, S, HQ, D = q.shape
    q_t = q.transpose(1, 2).contiguous()
    k_t = k.transpose(1, 2).contiguous()
    v_t = v.transpose(1, 2).contiguous()
    if groups > 1:
        k_t = k_t.repeat_interleave(groups, dim=1)
        v_t = v_t.repeat_interleave(groups, dim=1)
    out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=causal, scale=scale)
    return out.transpose(1, 2).contiguous()


def bench_one(label, B, S, HQ, HK, D, causal):
    groups = HQ // HK
    scale = D ** -0.5
    print(f"\n{'='*80}")
    print(f"  {label}: B={B} S={S} HQ={HQ} HK={HK} D={D} groups={groups} causal={causal}")
    print(f"{'='*80}")

    q = torch.randn(B, S, HQ, D, device="cuda", dtype=DTYPE, requires_grad=True)
    k = torch.randn(B, S, HK, D, device="cuda", dtype=DTYPE, requires_grad=True)
    v = torch.randn(B, S, HK, D, device="cuda", dtype=DTYPE, requires_grad=True)
    dO = torch.randn(B, S, HQ, D, device="cuda", dtype=DTYPE)

    # ─── 1. Correctness: atomic vs split vs SDPA ─────────────────────────
    print("\n  [Precision]")

    # SDPA reference (fwd+bwd)
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    o_ref = sdpa_fwd_bwd(q_ref, k_ref, v_ref, causal, groups, scale)
    o_ref.backward(dO)
    dQ_ref, dK_ref, dV_ref = q_ref.grad.clone(), k_ref.grad.clone(), v_ref.grad.clone()

    # TileLang atomic
    q_a = q.detach().clone().requires_grad_(True)
    k_a = k.detach().clone().requires_grad_(True)
    v_a = v.detach().clone().requires_grad_(True)
    o_atomic = attention(q_a, k_a, v_a, causal, groups, True)  # use_atomic=True
    o_atomic.backward(dO)
    dQ_a, dK_a, dV_a = q_a.grad.clone(), k_a.grad.clone(), v_a.grad.clone()

    # TileLang split
    q_s = q.detach().clone().requires_grad_(True)
    k_s = k.detach().clone().requires_grad_(True)
    v_s = v.detach().clone().requires_grad_(True)
    o_split = attention(q_s, k_s, v_s, causal, groups, False)  # use_atomic=False (split)
    o_split.backward(dO)
    dQ_s, dK_s, dV_s = q_s.grad.clone(), k_s.grad.clone(), v_s.grad.clone()

    # Precision metrics
    def report(name, tile_o, tile_dq, tile_dk, tile_dv):
        corr_o = compute_correlation(o_ref, tile_o)
        corr_dq = compute_correlation(dQ_ref, tile_dq)
        corr_dk = compute_correlation(dK_ref, tile_dk)
        corr_dv = compute_correlation(dV_ref, tile_dv)
        max_o = (o_ref.float() - tile_o.float()).abs().max().item()
        max_dq = (dQ_ref.float() - tile_dq.float()).abs().max().item()
        max_dk = (dK_ref.float() - tile_dk.float()).abs().max().item()
        max_dv = (dV_ref.float() - tile_dv.float()).abs().max().item()
        print(f"    {name}:")
        print(f"      O:  1-corr={corr_o:.2e}  max_diff={max_o:.2e}")
        print(f"      dQ: 1-corr={corr_dq:.2e}  max_diff={max_dq:.2e}")
        print(f"      dK: 1-corr={corr_dk:.2e}  max_diff={max_dk:.2e}")
        print(f"      dV: 1-corr={corr_dv:.2e}  max_diff={max_dv:.2e}")
        return corr_o, corr_dq, corr_dk, corr_dv

    report("atomic vs SDPA", o_atomic, dQ_a, dK_a, dV_a)
    report("split  vs SDPA", o_split, dQ_s, dK_s, dV_s)

    # ─── 2. Timing: atomic vs split vs SDPA ──────────────────────────────
    print("\n  [Timing]")

    # SDPA fwd+bwd
    def run_sdpa():
        q_t = q.detach().requires_grad_(True)
        k_t = k.detach().requires_grad_(True)
        v_t = v.detach().requires_grad_(True)
        o = sdpa_fwd_bwd(q_t, k_t, v_t, causal, groups, scale)
        o.backward(dO)

    # TileLang atomic fwd+bwd
    def run_atomic():
        q_t = q.detach().requires_grad_(True)
        k_t = k.detach().requires_grad_(True)
        v_t = v.detach().requires_grad_(True)
        o = attention(q_t, k_t, v_t, causal, groups, True)
        o.backward(dO)

    # TileLang split fwd+bwd
    def run_split():
        q_t = q.detach().requires_grad_(True)
        k_t = k.detach().requires_grad_(True)
        v_t = v.detach().requires_grad_(True)
        o = attention(q_t, k_t, v_t, causal, groups, False)
        o.backward(dO)

    t_sdpa = do_bench(run_sdpa, warmup=10, rep=50)
    t_atomic = do_bench(run_atomic, warmup=10, rep=50)
    t_split = do_bench(run_split, warmup=10, rep=50)

    # FLOPs: fwd+bwd ≈ 5x fwd (2 fwd + 3 bwd matmuls)
    flops_fwd = 2.0 * B * HQ * S * S * D * 2  # Q@K + P@V
    if causal:
        flops_fwd *= 0.5
    total_flops = flops_fwd * 3.5  # approximate fwd+bwd

    print(f"    SDPA (fwd+bwd):       {t_sdpa:.3f} ms  ({total_flops/t_sdpa*1e-9:.2f} TFLOPS)")
    print(f"    TileLang atomic:      {t_atomic:.3f} ms  ({total_flops/t_atomic*1e-9:.2f} TFLOPS)")
    print(f"    TileLang split:       {t_split:.3f} ms  ({total_flops/t_split*1e-9:.2f} TFLOPS)")
    print(f"    atomic/SDPA:          {t_atomic/t_sdpa:.2f}x")
    print(f"    split/SDPA:           {t_split/t_sdpa:.2f}x")
    print(f"    split/atomic:         {t_split/t_atomic:.2f}x")

    return {
        "label": label, "B": B, "S": S, "HQ": HQ,
        "t_sdpa": t_sdpa, "t_atomic": t_atomic, "t_split": t_split,
    }


def main():
    print("GPU:", torch.cuda.get_device_name())
    print(f"CC: {torch.cuda.get_device_capability()}")
    print(f"dtype: {DTYPE}")

    results = []
    for shape in SHAPES:
        try:
            r = bench_one(*shape)
            results.append(r)
        except Exception as e:
            print(f"\n  ERROR on {shape[0]}: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    if results:
        print(f"\n\n{'='*80}")
        print("  SUMMARY (fwd+bwd ms)")
        print(f"{'='*80}")
        print(f"  {'Label':<15} {'Shape':<20} {'SDPA':>8} {'Atomic':>8} {'Split':>8} {'A/SDPA':>8} {'S/SDPA':>8}")
        print(f"  {'-'*75}")
        for r in results:
            shape = f"{r['B']}x{r['S']}x{r['HQ']}"
            print(f"  {r['label']:<15} {shape:<20} {r['t_sdpa']:>7.2f}  {r['t_atomic']:>7.2f}  {r['t_split']:>7.2f}  "
                  f"{r['t_atomic']/r['t_sdpa']:>7.2f}x {r['t_split']/r['t_sdpa']:>7.2f}x")


if __name__ == "__main__":
    main()
