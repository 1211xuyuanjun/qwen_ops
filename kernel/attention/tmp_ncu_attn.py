#!/usr/bin/env python3
"""Isolated attention fwd+bwd repro at the training shape for ncu profiling.

Shape: B=32, S=2048, HQ=4, HK=2, D=128, causal, bf16.
Warms up (JIT compile + a few iters), then marks ONE fwd+bwd with the
cudaProfilerApi range so `ncu --profile-from-start off` captures only the
steady-state kernel launches (fwd, bwd_preprocess, bwd_atomic_add).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import torch

from ops import gqa_attention_op

B, S, HQ, HK, D = 32, 2048, 4, 2, 128
GROUPS = HQ // HK
CAUSAL = True
SCALE = D ** -0.5
DTYPE = torch.bfloat16


def make_inputs():
    q = torch.randn(B, S, HQ, D, device="cuda", dtype=DTYPE, requires_grad=True)
    k = torch.randn(B, S, HK, D, device="cuda", dtype=DTYPE, requires_grad=True)
    v = torch.randn(B, S, HK, D, device="cuda", dtype=DTYPE, requires_grad=True)
    dO = torch.randn(B, S, HQ, D, device="cuda", dtype=DTYPE)
    return q, k, v, dO


def step(q, k, v, dO):
    o = gqa_attention_op(q, k, v, is_causal=CAUSAL, groups=GROUPS, scaling=SCALE)
    o.backward(dO)
    q.grad = k.grad = v.grad = None


def main():
    q, k, v, dO = make_inputs()

    # Warmup: JIT compile + steady state
    for _ in range(8):
        step(q, k, v, dO)
    torch.cuda.synchronize()

    # Profiled region: single fwd+bwd
    torch.cuda.profiler.start()
    step(q, k, v, dO)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    print("done")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""Isolated attention fwd+bwd repro at the training shape for ncu profiling.

Shape: B=32, S=2048, HQ=4, HK=2, D=128, causal, bf16.
Warms up (JIT compile + a few iters), then marks ONE fwd+bwd with the
cudaProfilerApi range so `ncu --profile-from-start off` captures only the
steady-state kernel launches (fwd, bwd_preprocess, bwd_atomic_add).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import torch

from ops import gqa_attention_op

B, S, HQ, HK, D = 32, 2048, 4, 2, 128
GROUPS = HQ // HK
CAUSAL = True
SCALE = D ** -0.5
DTYPE = torch.bfloat16


def make_inputs():
    q = torch.randn(B, S, HQ, D, device="cuda", dtype=DTYPE, requires_grad=True)
    k = torch.randn(B, S, HK, D, device="cuda", dtype=DTYPE, requires_grad=True)
    v = torch.randn(B, S, HK, D, device="cuda", dtype=DTYPE, requires_grad=True)
    dO = torch.randn(B, S, HQ, D, device="cuda", dtype=DTYPE)
    return q, k, v, dO


def step(q, k, v, dO):
    o = gqa_attention_op(q, k, v, is_causal=CAUSAL, groups=GROUPS, scaling=SCALE)
    o.backward(dO)
    q.grad = k.grad = v.grad = None


def main():
    q, k, v, dO = make_inputs()

    # Warmup: JIT compile + steady state
    for _ in range(8):
        step(q, k, v, dO)
    torch.cuda.synchronize()

    # Profiled region: single fwd+bwd
    torch.cuda.profiler.start()
    step(q, k, v, dO)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    print("done")


if __name__ == "__main__":
    main()
