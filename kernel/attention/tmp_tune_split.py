#!/usr/bin/env python3
"""Sweep split backward kernel config at training shape (does block_M=128 fit?)."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

import torch
from tilelang.profiler import do_bench
from gqa import flashattn_fwd, flashattn_bwd_preprocess, flashattn_bwd_split_novarlen

B, S, HQ, HK, D = 32, 2048, 4, 2, 128
GROUPS = HQ // HK
CAUSAL = True
DT = "bfloat16"
dt = torch.bfloat16

q = torch.randn(B, S, HQ, D, device="cuda", dtype=dt)
k = torch.randn(B, S, HK, D, device="cuda", dtype=dt)
v = torch.randn(B, S, HK, D, device="cuda", dtype=dt)
dO = torch.randn(B, S, HQ, D, device="cuda", dtype=dt)
o, lse = flashattn_fwd(B, HQ, S, D, D, CAUSAL, 128, 64, GROUPS, DT)(q, k, v)
delta = flashattn_bwd_preprocess(B, HQ, S, D, DT)(o, dO)

CONFIGS = [
    (64, 32, 128, 1),   # ops.py default for split
    (64, 32, 256, 1),
    (128, 32, 256, 1),
    (128, 32, 128, 1),
    (64, 64, 128, 1),
    (96, 32, 256, 1),
]

print(f"split bwd  B={B} S={S} HQ={HQ} HK={HK} D={D} causal {DT}")
print(f"{'blkM':>5} {'blkN':>5} {'thr':>5} {'stg':>4} {'kern_ms':>9} {'+reduce_ms':>11}")
print("-" * 48)
for bm, bn, thr, ns in CONFIGS:
    try:
        kern = flashattn_bwd_split_novarlen(
            B, HQ, S, D, D, CAUSAL, bm, bn, threads=thr, num_stages=ns,
            groups=GROUPS, dtype_name=DT)

        def run_kern():
            dq = torch.zeros(B, S, HQ, D, dtype=torch.float32, device="cuda")
            dk = torch.empty(GROUPS, B, S, HK, D, dtype=dt, device="cuda")
            dv = torch.empty(GROUPS, B, S, HK, D, dtype=dt, device="cuda")
            kern(q, k, v, dO, lse, delta, dq, dk, dv)

        def run_full():
            dq = torch.zeros(B, S, HQ, D, dtype=torch.float32, device="cuda")
            dk = torch.empty(GROUPS, B, S, HK, D, dtype=dt, device="cuda")
            dv = torch.empty(GROUPS, B, S, HK, D, dtype=dt, device="cuda")
            kern(q, k, v, dO, lse, delta, dq, dk, dv)
            _ = dq.to(dt); _ = dk.sum(0); _ = dv.sum(0)

        mk = do_bench(run_kern, warmup=15, rep=60)
        mf = do_bench(run_full, warmup=15, rep=60)
        print(f"{bm:>5} {bn:>5} {thr:>5} {ns:>4} {mk:>9.3f} {mf:>11.3f}")
    except Exception as e:
        print(f"{bm:>5} {bn:>5} {thr:>5} {ns:>4}   FAIL: {str(e)[:42]}")
