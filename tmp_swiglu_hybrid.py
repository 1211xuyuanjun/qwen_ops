"""TEMP: validate SwiGLU hybrid redesign at the training shape.

Variants (M=65536, H=512, I=1280, bf16):
  A. current  : TileLang fused dual-GEMM fwd (gate/up/h 3 outputs)
  B. hybrid-tl: cuBLAS mm x2 + TileLang silu_mul elementwise kernel
  C. hybrid-eager: cuBLAS mm x2 + eager silu*mul

Measures fwd-only and fwd+bwd wall time; checks numerics vs fp32 reference.

Run: conda run -n tile python tmp_swiglu_hybrid.py
"""

import functools
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel", "mlp"))

import tilelang
import tilelang.language as T
from tilelang.profiler import do_bench

from ops import swiglu_op, _compile_bwd, _dtype_str  # current implementation

M, H, I = 32 * 2048, 512, 1280
DT = torch.bfloat16
_BLOCK_M, _BLOCK_N = 64, 64


# ── New elementwise kernel: h = silu(gate) * up ──────────────────────────

@tilelang.jit(out_idx=[2])
def silu_mul_fwd(M, inter_dim, block_m, block_n, dtype_name):
    scale = 1.44269504
    dtype = T.bfloat16 if dtype_name == "bfloat16" else T.float16

    @T.prim_func
    def kernel(
        gate: T.Tensor([M, inter_dim], dtype),
        up: T.Tensor([M, inter_dim], dtype),
        h: T.Tensor([M, inter_dim], dtype),
    ):
        with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(inter_dim, block_n)) as (bx, by):
            g_frag = T.alloc_fragment([block_m, block_n], T.float32)
            u_frag = T.alloc_fragment([block_m, block_n], T.float32)
            T.copy(gate[bx * block_m, by * block_n], g_frag)
            T.copy(up[bx * block_m, by * block_n], u_frag)
            for i, j in T.Parallel(block_m, block_n):
                g = g_frag[i, j]
                s = 1.0 / (1.0 + T.exp2(-g * scale))
                u_frag[i, j] = u_frag[i, j] * (g * s)
            T.copy(u_frag, h[bx * block_m, by * block_n])

    return kernel


@functools.lru_cache(maxsize=8)
def _compile_silu_mul(M, inter_dim, dtype_name):
    return silu_mul_fwd.compile(M=M, inter_dim=inter_dim,
                                block_m=_BLOCK_M, block_n=_BLOCK_N,
                                dtype_name=dtype_name)


class HybridSwiGLU(torch.autograd.Function):
    """cuBLAS gate/up GEMMs + TileLang silu*mul; backward same as current."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, x, w_gate, w_up):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        w_gate = w_gate.to(x2d.dtype)
        w_up = w_up.to(x2d.dtype)
        gate = x2d @ w_gate.t()          # cuBLAS
        up = x2d @ w_up.t()              # cuBLAS
        h = _compile_silu_mul(x2d.shape[0], gate.shape[1], _dtype_str(x2d.dtype))(gate, up)
        ctx.save_for_backward(x2d, w_gate, w_up, gate, up)
        ctx.orig_shape = orig_shape
        return h.reshape(orig_shape[:-1] + (gate.shape[1],))

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, dh):
        x2d, w_gate, w_up, gate, up = ctx.saved_tensors
        dh2d = dh.reshape(-1, gate.shape[1]).contiguous()
        d_gate, d_up = _compile_bwd(x2d.shape[0], gate.shape[1], _dtype_str(dh.dtype))(dh2d, gate, up)
        dx = torch.mm(d_gate, w_gate) + torch.mm(d_up, w_up)
        return dx.reshape(ctx.orig_shape), d_gate.t() @ x2d, d_up.t() @ x2d


def main():
    torch.manual_seed(0)
    dev = "cuda"
    x = torch.randn(M, H, device=dev, dtype=DT)
    w_gate = torch.randn(I, H, device=dev, dtype=DT) * 0.02
    w_up = torch.randn(I, H, device=dev, dtype=DT) * 0.02

    # ── Correctness vs fp32 reference ────────────────────────────────────
    with torch.no_grad():
        ref32 = F.silu(x.float() @ w_gate.float().t()) * (x.float() @ w_up.float().t())
        out_cur = swiglu_op(x, w_gate, w_up)
        out_hyb = HybridSwiGLU.apply(x, w_gate, w_up)
        out_egr = F.silu(x @ w_gate.t()) * (x @ w_up.t())

    def corr_err(a, b):
        a, b = a.float().flatten(), b.float().flatten()
        return (1 - 2 * (a * b).sum() / ((a * a).sum() + (b * b).sum())).item()

    print(f"1-corr vs fp32:  current={corr_err(out_cur, ref32):.3e}  "
          f"hybrid={corr_err(out_hyb, ref32):.3e}  eager={corr_err(out_egr, ref32):.3e}")

    # ── Backward correctness: hybrid vs current ──────────────────────────
    def grads(fn):
        xg = x.clone().requires_grad_(True)
        wg = w_gate.clone().requires_grad_(True)
        wu = w_up.clone().requires_grad_(True)
        out = fn(xg, wg, wu)
        out.backward(torch.ones_like(out))
        return xg.grad, wg.grad, wu.grad

    g_cur = grads(lambda a, b, c: swiglu_op(a, b, c))
    g_hyb = grads(lambda a, b, c: HybridSwiGLU.apply(a, b, c))
    for name, gc, gh in zip(("dx", "dw_gate", "dw_up"), g_cur, g_hyb):
        print(f"  bwd {name}: 1-corr(cur,hyb) = {corr_err(gc, gh):.3e}")

    # ── Forward speed ─────────────────────────────────────────────────────
    print("\n-- forward-only (ms) --")
    with torch.no_grad():
        t_cur = do_bench(lambda: swiglu_op(x, w_gate, w_up), warmup=25, rep=100)
        t_hyb = do_bench(lambda: HybridSwiGLU.apply(x, w_gate, w_up), warmup=25, rep=100)
        t_egr = do_bench(lambda: F.silu(x @ w_gate.t()) * (x @ w_up.t()), warmup=25, rep=100)
        t_mm2 = do_bench(lambda: (x @ w_gate.t(), x @ w_up.t()), warmup=25, rep=100)
    print(f"  current TileLang fused : {t_cur:8.3f}")
    print(f"  hybrid mm+tl silu_mul  : {t_hyb:8.3f}")
    print(f"  eager mm+silu*mul      : {t_egr:8.3f}")
    print(f"  (2x cuBLAS mm alone)   : {t_mm2:8.3f}")

    # ── Fwd+bwd speed ─────────────────────────────────────────────────────
    print("\n-- fwd+bwd (ms) --")

    def fwd_bwd(fn):
        xg = x.clone().requires_grad_(True)
        wg = w_gate.clone().requires_grad_(True)
        wu = w_up.clone().requires_grad_(True)
        go = torch.ones(M, I, device=dev, dtype=DT)

        def run():
            out = fn(xg, wg, wu)
            xg.grad = wg.grad = wu.grad = None
            out.backward(go)
        return do_bench(run, warmup=25, rep=100)

    t_cur_fb = fwd_bwd(lambda a, b, c: swiglu_op(a, b, c))
    t_hyb_fb = fwd_bwd(lambda a, b, c: HybridSwiGLU.apply(a, b, c))
    t_egr_fb = fwd_bwd(lambda a, b, c: F.silu(a @ b.t()) * (a @ c.t()))
    print(f"  current TileLang fused : {t_cur_fb:8.3f}")
    print(f"  hybrid mm+tl silu_mul  : {t_hyb_fb:8.3f}")
    print(f"  eager mm+silu*mul      : {t_egr_fb:8.3f}")

    print(f"\nfwd speedup hybrid vs current: {t_cur / t_hyb:.2f}x   "
          f"fwd+bwd: {t_cur_fb / t_hyb_fb:.2f}x")


if __name__ == "__main__":
    main()
