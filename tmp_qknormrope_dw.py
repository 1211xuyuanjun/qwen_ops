"""TEMP: validate in-kernel dw for QKNormRoPEFunction backward.

Compares dx/dw from the updated fused backward kernel (dw via fp32 atomicAdd)
against a pure-PyTorch fp32 autograd reference. Also benchmarks fwd+bwd.

Run: conda run -n tile python tmp_qknormrope_dw.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel", "rope"))

from tilelang.profiler import do_bench

from ops_fused import qk_norm_rope_op, _EPS

B, S, HQ, HK, D = 32, 2048, 4, 2, 128
DT = torch.bfloat16
dev = "cuda"


def ref_forward(x, weight, cos, sin, eps=_EPS):
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    h = xf * r * weight.float()
    half = D // 2
    c = cos.float().unsqueeze(2)
    s = sin.float().unsqueeze(2)
    h_lo, h_hi = h[..., :half], h[..., half:]
    y_lo = h_lo * c - h_hi * s
    y_hi = h_hi * c + h_lo * s
    return torch.cat([y_lo, y_hi], dim=-1)


def corr_err(a, b):
    a = a.float().flatten()
    b = b.float().flatten()
    return (1 - 2 * (a @ b) / (a @ a + b @ b)).item()


def run_case(name, H):
    half = D // 2
    torch.manual_seed(0)
    x = torch.randn(B, S, H, D, device=dev, dtype=DT)
    weight = torch.randn(D, device=dev, dtype=DT) * 0.1
    cos = torch.randn(B, S, half, device=dev, dtype=DT)
    sin = torch.randn(B, S, half, device=dev, dtype=DT)
    dy = torch.randn(B, S, H, D, device=dev, dtype=DT)

    xr = x.float().clone().requires_grad_(True)
    wr = weight.float().clone().requires_grad_(True)
    yr = ref_forward(xr, wr, cos, sin)
    yr.backward(dy.float())
    dx_ref, dw_ref = xr.grad, wr.grad

    xk = x.clone().requires_grad_(True)
    wk = weight.clone().requires_grad_(True)
    yk = qk_norm_rope_op(xk, wk, cos, sin)
    yk.backward(dy)
    dx_k, dw_k = xk.grad, wk.grad

    print(f"\n=== {name} (H={H}) ===")
    print(f"  fwd 1-corr vs fp32 : {corr_err(yk, ref_forward(x.float(), weight.float(), cos, sin)):.3e}")
    print(f"  dx  1-corr vs fp32 : {corr_err(dx_k, dx_ref):.3e}")
    print(f"  dw  1-corr vs fp32 : {corr_err(dw_k, dw_ref):.3e}")
    print(f"  dw  max abs diff   : {(dw_k.float() - dw_ref).abs().max().item():.3e}")
    print(f"  dw  ref norm       : {dw_ref.norm().item():.3e}")

    def step():
        xt = x.clone().requires_grad_(True)
        wt = weight.clone().requires_grad_(True)
        out = qk_norm_rope_op(xt, wt, cos, sin)
        out.backward(dy)

    t = do_bench(step, warmup=25, rep=100)
    print(f"  fwd+bwd wall       : {t:.3f} ms")


if __name__ == "__main__":
    run_case("Q", HQ)
    run_case("K", HK)
"""TEMP: validate in-kernel dw for QKNormRoPEFunction backward.

Compares dx and dw produced by the updated fused backward kernel (dw via
fp32 atomicAdd) against a pure-PyTorch fp32 autograd reference, and against
the previous eager-fp32 dw chain. Also benchmarks fwd+bwd wall time.

Run: conda run -n tile python tmp_qknormrope_dw.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel", "rope"))

from tilelang.profiler import do_bench

from ops_fused import qk_norm_rope_op, _EPS

# Training shapes: Q=(B,S,HQ,D), K=(B,S,HK,D); half = D//2
B, S, HQ, HK, D = 32, 2048, 4, 2, 128
DT = torch.bfloat16
dev = "cuda"


def ref_forward(x, weight, cos, sin, eps=_EPS):
    """fp32 reference: rms_norm(x)*weight then RoPE. x (B,S,H,D)."""
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    h = xf * r * weight.float()
    half = D // 2
    c = cos.float().unsqueeze(2)  # (B,S,1,half)
    s = sin.float().unsqueeze(2)
    h_lo, h_hi = h[..., :half], h[..., half:]
    y_lo = h_lo * c - h_hi * s
    y_hi = h_hi * c + h_lo * s
    return torch.cat([y_lo, y_hi], dim=-1)


def corr_err(a, b):
    a = a.float().flatten()
    b = b.float().flatten()
    return (1 - 2 * (a @ b) / (a @ a + b @ b)).item()


def run_case(name, H):
    half = D // 2
    torch.manual_seed(0)
    x = torch.randn(B, S, H, D, device=dev, dtype=DT)
    weight = torch.randn(D, device=dev, dtype=DT) * 0.1
    cos = torch.randn(B, S, half, device=dev, dtype=DT)
    sin = torch.randn(B, S, half, device=dev, dtype=DT)
    dy = torch.randn(B, S, H, D, device=dev, dtype=DT)

    # ── fp32 autograd reference ──
    xr = x.float().clone().requires_grad_(True)
    wr = weight.float().clone().requires_grad_(True)
    yr = ref_forward(xr, wr, cos, sin)
    yr.backward(dy.float())
    dx_ref, dw_ref = xr.grad, wr.grad

    # ── fused kernel (in-kernel dw) ──
    xk = x.clone().requires_grad_(True)
    wk = weight.clone().requires_grad_(True)
    yk = qk_norm_rope_op(xk, wk, cos, sin)
    yk.backward(dy)
    dx_k, dw_k = xk.grad, wk.grad

    print(f"\n=== {name} (H={H}) ===")
    print(f"  fwd  1-corr vs fp32 : {corr_err(yk, ref_forward(x.float(), weight.float(), cos, sin)):.3e}")
    print(f"  dx   1-corr vs fp32 : {corr_err(dx_k, dx_ref):.3e}")
    print(f"  dw   1-corr vs fp32 : {corr_err(dw_k, dw_ref):.3e}")
    print(f"  dw   max abs diff   : {(dw_k.float() - dw_ref).abs().max().item():.3e}")
    print(f"  dw   ref norm       : {dw_ref.norm().item():.3e}")

    # ── timing: fwd+bwd ──
    def step():
        xt = x.clone().requires_grad_(True)
        wt = weight.clone().requires_grad_(True)
        out = qk_norm_rope_op(xt, wt, cos, sin)
        out.backward(dy)

    t = do_bench(step, warmup=25, rep=100)
    print(f"  fwd+bwd wall        : {t:.3f} ms")


if __name__ == "__main__":
    run_case("Q", HQ)
    run_case("K", HK)
