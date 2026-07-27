#!/usr/bin/env python3
"""Validate split backward (bf16) vs SDPA reference and vs atomic backward."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn.functional as F

import ops
from ops import GQAFunction

B, S, HQ, HK, D = 4, 1024, 4, 2, 128
GROUPS = HQ // HK
CAUSAL = True
SCALE = D ** -0.5
dt = torch.bfloat16


def corr(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    n = (a * a + b * b).sum()
    return 0.0 if n == 0 else (1.0 - 2 * (a * b).sum() / n).item()


def sdpa(q, k, v):
    qt = q.transpose(1, 2).contiguous()
    kt = k.transpose(1, 2).repeat_interleave(GROUPS, dim=1).contiguous()
    vt = v.transpose(1, 2).repeat_interleave(GROUPS, dim=1).contiguous()
    o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=CAUSAL, scale=SCALE)
    return o.transpose(1, 2).contiguous()


def run_gqa(q, k, v, dO):
    o = GQAFunction.apply(q, k, v, CAUSAL, GROUPS, SCALE)
    o.backward(dO)
    return o.detach(), q.grad.clone(), k.grad.clone(), v.grad.clone()


def fresh():
    torch.manual_seed(0)
    q = torch.randn(B, S, HQ, D, device="cuda", dtype=dt)
    k = torch.randn(B, S, HK, D, device="cuda", dtype=dt)
    v = torch.randn(B, S, HK, D, device="cuda", dtype=dt)
    dO = torch.randn(B, S, HQ, D, device="cuda", dtype=dt)
    return q, k, v, dO


def grad_inputs(q, k, v):
    return (q.detach().clone().requires_grad_(True),
            k.detach().clone().requires_grad_(True),
            v.detach().clone().requires_grad_(True))


q0, k0, v0, dO = fresh()

qs, ks, vs = grad_inputs(q0, k0, v0)
o_ref = sdpa(qs, ks, vs)
o_ref.backward(dO)
dq_ref, dk_ref, dv_ref = qs.grad.clone(), ks.grad.clone(), vs.grad.clone()

ops._USE_SPLIT = True
qa, ka, va = grad_inputs(q0, k0, v0)
o_sp, dq_sp, dk_sp, dv_sp = run_gqa(qa, ka, va, dO)

ops._USE_SPLIT = False
qb, kb, vb = grad_inputs(q0, k0, v0)
o_at, dq_at, dk_at, dv_at = run_gqa(qb, kb, vb, dO)
ops._USE_SPLIT = True

print(f"shape B={B} S={S} HQ={HQ} HK={HK} D={D} causal={CAUSAL} bf16\n")
print(f"{'tensor':<6} {'split vs SDPA':>16} {'atomic vs SDPA':>16} {'split vs atomic':>16}")
for name, sp, at, rf in [
    ("O",  o_sp, o_at, o_ref),
    ("dQ", dq_sp, dq_at, dq_ref),
    ("dK", dk_sp, dk_at, dk_ref),
    ("dV", dv_sp, dv_at, dv_ref),
]:
    print(f"{name:<6} {corr(sp, rf):>16.2e} {corr(at, rf):>16.2e} {corr(sp, at):>16.2e}")

Bt, St = 32, 2048
qt = torch.randn(Bt, St, HQ, D, device="cuda", dtype=dt, requires_grad=True)
kt = torch.randn(Bt, St, HK, D, device="cuda", dtype=dt, requires_grad=True)
vt = torch.randn(Bt, St, HK, D, device="cuda", dtype=dt, requires_grad=True)
dOt = torch.randn(Bt, St, HQ, D, device="cuda", dtype=dt)
ot = GQAFunction.apply(qt, kt, vt, CAUSAL, GROUPS, SCALE)
ot.backward(dOt)
print(f"\ntraining-shape split run OK: dQ{tuple(qt.grad.shape)} dK{tuple(kt.grad.shape)} dV{tuple(vt.grad.shape)}")
#!/usr/bin/env python3
"""Validate split backward (bf16) vs SDPA reference and vs atomic backward."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn.functional as F

import ops
from ops import GQAFunction

B, S, HQ, HK, D = 4, 1024, 4, 2, 128
GROUPS = HQ // HK
CAUSAL = True
SCALE = D ** -0.5
dt = torch.bfloat16


def corr(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    n = (a * a + b * b).sum()
    return 0.0 if n == 0 else (1.0 - 2 * (a * b).sum() / n).item()


def sdpa(q, k, v):
    qt = q.transpose(1, 2).contiguous()
    kt = k.transpose(1, 2).repeat_interleave(GROUPS, dim=1).contiguous()
    vt = v.transpose(1, 2).repeat_interleave(GROUPS, dim=1).contiguous()
    o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=CAUSAL, scale=SCALE)
    return o.transpose(1, 2).contiguous()


def run_gqa(q, k, v, dO):
    o = GQAFunction.apply(q, k, v, CAUSAL, GROUPS, SCALE)
    o.backward(dO)
    return o.detach(), q.grad.clone(), k.grad.clone(), v.grad.clone()


def fresh():
    torch.manual_seed(0)
    q = torch.randn(B, S, HQ, D, device="cuda", dtype=dt)
    k = torch.randn(B, S, HK, D, device="cuda", dtype=dt)
    v = torch.randn(B, S, HK, D, device="cuda", dtype=dt)
    dO = torch.randn(B, S, HQ, D, device="cuda", dtype=dt)
    return q, k, v, dO


def grad_inputs(q, k, v):
    return (q.detach().clone().requires_grad_(True),
            k.detach().clone().requires_grad_(True),
            v.detach().clone().requires_grad_(True))


q0, k0, v0, dO = fresh()

# SDPA reference (fp32-accurate grads)
qs, ks, vs = grad_inputs(q0, k0, v0)
o_ref = sdpa(qs, ks, vs)
o_ref.backward(dO)
dq_ref, dk_ref, dv_ref = qs.grad.clone(), ks.grad.clone(), vs.grad.clone()

# Split (default)
ops._USE_SPLIT = True
qa, ka, va = grad_inputs(q0, k0, v0)
o_sp, dq_sp, dk_sp, dv_sp = run_gqa(qa, ka, va, dO)

# Atomic
ops._USE_SPLIT = False
qb, kb, vb = grad_inputs(q0, k0, v0)
o_at, dq_at, dk_at, dv_at = run_gqa(qb, kb, vb, dO)
ops._USE_SPLIT = True

print(f"shape B={B} S={S} HQ={HQ} HK={HK} D={D} causal={CAUSAL} bf16\n")
print(f"{'tensor':<6} {'split vs SDPA':>16} {'atomic vs SDPA':>16} {'split vs atomic':>16}")
for name, sp, at, rf in [
    ("O",  o_sp, o_at, o_ref),
    ("dQ", dq_sp, dq_at, dq_ref),
    ("dK", dk_sp, dk_at, dk_ref),
    ("dV", dv_sp, dv_at, dv_ref),
]:
    print(f"{name:<6} {corr(sp, rf):>16.2e} {corr(at, rf):>16.2e} {corr(sp, at):>16.2e}")

# training-shape smoke run
Bt, St = 32, 2048
qt = torch.randn(Bt, St, HQ, D, device="cuda", dtype=dt, requires_grad=True)
kt = torch.randn(Bt, St, HK, D, device="cuda", dtype=dt, requires_grad=True)
vt = torch.randn(Bt, St, HK, D, device="cuda", dtype=dt, requires_grad=True)
dOt = torch.randn(Bt, St, HQ, D, device="cuda", dtype=dt)
ot = GQAFunction.apply(qt, kt, vt, CAUSAL, GROUPS, SCALE)
ot.backward(dOt)
print(f"\ntraining-shape split run OK: dQ{tuple(qt.grad.shape)} dK{tuple(kt.grad.shape)} dV{tuple(vt.grad.shape)}")
