"""Correctness + benefit bench: weight-fused residual RMSNorm vs current path.

Compares (fwd + bwd)::

    current: y, h = rms_norm_residual_op(x, res); out = weight * y
    fused:   out, h = rms_norm_w_residual_op(x, res, weight)

Usage::  python bench_rms_norm_w.py
"""

import sys

import torch
from triton.testing import do_bench

sys.path.insert(0, ".")

from ops import rms_norm_residual_op
from ops_w import rms_norm_w_residual_op
from rms_norm_w import ref_w_residual_forward, ref_w_residual_backward

torch.manual_seed(0)
DEV = "cuda"

# ── correctness ──────────────────────────────────────────────────────────
print("── correctness ──")
for dtype, tol in [(torch.float16, 5e-3), (torch.bfloat16, 3e-2)]:
    B, S, D = 2, 300, 1024  # non-multiple seq to test tail block
    x = torch.randn(B, S, D, device=DEV, dtype=dtype, requires_grad=True)
    res = torch.randn_like(x).requires_grad_(True)
    w = (1 + 0.1 * torch.randn(D, device=DEV, dtype=dtype)).requires_grad_(True)
    dy = torch.randn_like(x.detach())
    dh = torch.randn_like(x.detach())

    y, h = rms_norm_w_residual_op(x, res, w)
    y_ref, h_ref = ref_w_residual_forward(x.detach(), res.detach(), w.detach())
    torch.autograd.backward([y, h], [dy, dh])
    dx_ref, dw_ref = ref_w_residual_backward(
        x.detach(), res.detach(), w.detach(), dy, dh)

    err_y = (y.float() - y_ref.float()).abs().max().item()
    err_h = (h.float() - h_ref.float()).abs().max().item()
    err_dx = (x.grad.float() - dx_ref.float()).abs().max().item()
    err_dres = (res.grad.float() - dx_ref.float()).abs().max().item()
    # dweight accumulates over B*S rows — compare relatively
    rel_dw = ((w.grad.float() - dw_ref.float()).abs().max()
              / dw_ref.float().abs().max()).item()
    print(f"{dtype}: y={err_y:.4f} h={err_h:.4f} dx={err_dx:.4f} "
          f"dres={err_dres:.4f} dw(rel)={rel_dw:.4f}")
    assert torch.allclose(y.float(), y_ref.float(), atol=tol, rtol=tol)
    assert torch.allclose(h.float(), h_ref.float(), atol=tol, rtol=tol)
    assert torch.allclose(x.grad.float(), dx_ref.float(), atol=tol * 4, rtol=tol * 4)
    assert rel_dw < tol * 4
print("correctness OK\n")

# ── benefit bench (fwd only / fwd+bwd) ───────────────────────────────────
print("── benefit bench (bfloat16) ──")
dtype = torch.bfloat16
for B, S, D in [(8, 1024, 512), (32, 2048, 512), (8, 4096, 1024)]:
    x = torch.randn(B, S, D, device=DEV, dtype=dtype, requires_grad=True)
    res = torch.randn_like(x).requires_grad_(True)
    w = torch.ones(D, device=DEV, dtype=dtype, requires_grad=True)
    dy = torch.randn_like(x.detach())
    dh = torch.randn_like(x.detach())

    def cur_fwd():
        y, h = rms_norm_residual_op(x, res)
        return w * y, h

    def fus_fwd():
        return rms_norm_w_residual_op(x, res, w)

    def cur_step():
        for t in (x, res, w):
            t.grad = None
        y, h = rms_norm_residual_op(x, res)
        out = w * y
        torch.autograd.backward([out, h], [dy, dh])

    def fus_step():
        for t in (x, res, w):
            t.grad = None
        out, h = rms_norm_w_residual_op(x, res, w)
        torch.autograd.backward([out, h], [dy, dh])

    cur_fwd(); fus_fwd(); cur_step(); fus_step()
    torch.cuda.synchronize()

    f0 = do_bench(cur_fwd, warmup=25, rep=100)
    f1 = do_bench(fus_fwd, warmup=25, rep=100)
    s0 = do_bench(cur_step, warmup=25, rep=100)
    s1 = do_bench(fus_step, warmup=25, rep=100)
    print(f"({B},{S},{D}): fwd {f0:.3f}→{f1:.3f}ms ({f0/f1:.2f}x) | "
          f"fwd+bwd {s0:.3f}→{s1:.3f}ms ({s0/s1:.2f}x)")
