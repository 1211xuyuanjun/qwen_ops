#!/usr/bin/env python3
"""Sweep flashattn_bwd_atomic_add config at the training shape."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

import torch
from tilelang.profiler import do_bench

from gqa import (
    flashattn_fwd,
    flashattn_bwd_preprocess,
    flashattn_bwd_atomic_add,
)

B, S, HQ, HK, D = 32, 2048, 4, 2, 128
GROUPS = HQ // HK
CAUSAL = True
DT = "bfloat16"
dt = torch.bfloat16

q = torch.randn(B, S, HQ, D, device="cuda", dtype=dt)
k = torch.randn(B, S, HK, D, device="cuda", dtype=dt)
v = torch.randn(B, S, HK, D, device="cuda", dtype=dt)
dO = torch.randn(B, S, HQ, D, device="cuda", dtype=dt)

fwd = flashattn_fwd(B, HQ, S, D, D, CAUSAL, 128, 64, GROUPS, DT)
o, lse = fwd(q, k, v)
prep = flashattn_bwd_preprocess(B, HQ, S, D, DT)
delta = prep(o, dO)

CONFIGS = [
    (128, 32, 256, 1),   # current default
    (128, 32, 256, 2),
    (128, 64, 256, 1),
    (128, 64, 256, 2),
    (64, 32, 128, 1),
    (64, 64, 128, 2),
    (128, 32, 128, 2),
    (64, 64, 256, 2),
]

print(f"shape B={B} S={S} HQ={HQ} HK={HK} D={D} causal={CAUSAL} {DT}")
print(f"{'blkM':>5} {'blkN':>5} {'thr':>5} {'stg':>4} {'ms':>9}  note")
print("-" * 45)
best = None
for bm, bn, thr, ns in CONFIGS:
    try:
        kern = flashattn_bwd_atomic_add(
            B, HQ, S, D, D, CAUSAL, bm, bn, threads=thr, num_stages=ns,
            groups=GROUPS, dtype_name=DT,
        )

        def run():
            dq = torch.zeros(B, S, HQ, D, dtype=torch.float32, device="cuda")
            dk = torch.zeros(B, S, HK, D, dtype=torch.float32, device="cuda")
            dv = torch.zeros(B, S, HK, D, dtype=torch.float32, device="cuda")
            kern(q, k, v, dO, lse, delta, dq, dk, dv)

        ms = do_bench(run, warmup=15, rep=60)
        tag = "  <- default" if (bm, bn, thr, ns) == (128, 32, 256, 1) else ""
        if best is None or ms < best[0]:
            best = (ms, bm, bn, thr, ns)
        print(f"{bm:>5} {bn:>5} {thr:>5} {ns:>4} {ms:>9.3f}{tag}")
    except Exception as e:
        print(f"{bm:>5} {bn:>5} {thr:>5} {ns:>4}   FAIL: {str(e)[:40]}")

if best:
    print("-" * 45)
    print(f"BEST: blkM={best[1]} blkN={best[2]} thr={best[3]} stg={best[4]}  {best[0]:.3f} ms")
