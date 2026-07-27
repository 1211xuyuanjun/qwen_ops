"""Benchmark: TileLang fused SwiGLU (fwd + bwd) vs PyTorch eager.

Precision via ``validate_tensor_match``, timing via ``tilelang.profiler.do_bench``.

Usage::

    python bench_mlp.py
"""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../.."))

from mlp import swiglu_fwd as _swiglu_fwd_kernel, swiglu_bwd as _swiglu_bwd_kernel
from kernel.util import validate_tensor_match
from tilelang.profiler import do_bench


# ── Reference (PyTorch eager) ────────────────────────────────────────────

def ref_forward(x, w_gate, w_up):
    gate = F.linear(x, w_gate)
    up = F.linear(x, w_up)
    return F.silu(gate) * up


def ref_backward(x, w_gate, w_up, dh):
    x_r = x.detach().clone().requires_grad_(True)
    wg_r = w_gate.detach().clone().requires_grad_(True)
    wu_r = w_up.detach().clone().requires_grad_(True)
    h = ref_forward(x_r, wg_r, wu_r)
    h.backward(dh)
    return x_r.grad, wg_r.grad, wu_r.grad


# ── TileLang helpers ─────────────────────────────────────────────────────

_BLOCK_M = 64
_BLOCK_N = 64
_BLOCK_K = 32
_NUM_STAGES = 2

_COMPILED_FWD = {}
_COMPILED_BWD = {}


def _dtype_name(t):
    return "bfloat16" if t.dtype == torch.bfloat16 else "float16"


def _compile_fwd(H, I, dn):
    key = (H, I, dn)
    if key not in _COMPILED_FWD:
        _COMPILED_FWD[key] = _swiglu_fwd_kernel(H, I, _BLOCK_M, _BLOCK_N, _BLOCK_K, dn, _NUM_STAGES)
    return _COMPILED_FWD[key]


def _compile_bwd(I, dn):
    key = (I, dn)
    if key not in _COMPILED_BWD:
        _COMPILED_BWD[key] = _swiglu_bwd_kernel(I, _BLOCK_M, _BLOCK_N, dn)
    return _COMPILED_BWD[key]


def tile_forward(x, w_gate, w_up):
    H, I = x.shape[-1], w_gate.shape[0]
    dn = _dtype_name(x)
    kernel = _compile_fwd(H, I, dn)
    x2d = x.reshape(-1, H).contiguous()
    gate, up, h = kernel(x2d, w_gate, w_up)
    return h, gate, up


def tile_backward(dh, gate, up, w_gate, w_up, x):
    I = w_gate.shape[0]
    dn = _dtype_name(dh)
    kernel = _compile_bwd(I, dn)
    dh2d = dh.reshape(-1, I).contiguous()
    d_gate, d_up = kernel(dh2d, gate, up)
    # dx via cuBLAS
    dx = torch.mm(d_gate, w_gate) + torch.mm(d_up, w_up)
    # weight grads via cuBLAS
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    dw_gate = d_gate.t() @ x2d
    dw_up = d_up.t() @ x2d
    return dx, dw_gate, dw_up


# ── Benchmark shapes ─────────────────────────────────────────────────────

SHAPES = [
    # (M, H, I) — tokens, hidden, intermediate
    (704, 512, 1280),      # small batch (B=4, S=176)
    (2816, 512, 1280),     # medium batch
    (11264, 512, 1280),    # large batch
    (22528, 512, 1280),    # training shape
    (4096, 896, 4864),     # Qwen3-0.5B config
    (8192, 896, 4864),     # Qwen3-0.5B large batch
]

_TOLERANCE = 2e-2


def bench_one(M, H, I, device="cuda", dtype=torch.bfloat16):
    x = torch.randn(M, H, device=device, dtype=dtype)
    w_gate = torch.randn(I, H, device=device, dtype=dtype)
    w_up = torch.randn(I, H, device=device, dtype=dtype)
    dh = torch.randn(M, I, device=device, dtype=dtype)

    # ── Precision ─────────────────────────────────────────────────────────
    h_ref = ref_forward(x, w_gate, w_up)
    h_tile, gate, up = tile_forward(x, w_gate, w_up)
    fwd_diff = validate_tensor_match(h_ref, h_tile, tolerance=_TOLERANCE,
                                     tensor_name=f"fwd_M{M}", should_raise=False)

    dx_ref, dwg_ref, dwu_ref = ref_backward(x, w_gate, w_up, dh)
    dx_tile, dwg_tile, dwu_tile = tile_backward(dh, gate, up, w_gate, w_up, x)
    dx_diff = validate_tensor_match(dx_ref, dx_tile.reshape_as(dx_ref), tolerance=_TOLERANCE,
                                    tensor_name=f"dx_M{M}", should_raise=False)
    dwg_diff = validate_tensor_match(dwg_ref, dwg_tile, tolerance=_TOLERANCE,
                                     tensor_name=f"dwg_M{M}", should_raise=False)
    dwu_diff = validate_tensor_match(dwu_ref, dwu_tile, tolerance=_TOLERANCE,
                                     tensor_name=f"dwu_M{M}", should_raise=False)

    # ── Speed ─────────────────────────────────────────────────────────────
    ref_fwd_ms = do_bench(lambda: ref_forward(x, w_gate, w_up), warmup=50, rep=200)
    tile_fwd_ms = do_bench(lambda: tile_forward(x, w_gate, w_up), warmup=50, rep=200)

    # bwd includes full backward pass (elementwise + dx + weight grads)
    # For ref, need to include fwd since autograd requires it
    def _ref_bwd():
        ref_backward(x, w_gate, w_up, dh)

    def _tile_bwd():
        tile_backward(dh, gate, up, w_gate, w_up, x)

    ref_bwd_ms = do_bench(_ref_bwd, warmup=50, rep=200)
    tile_bwd_ms = do_bench(_tile_bwd, warmup=50, rep=200)

    return {
        "shape": f"({M},{H},{I})",
        "fwd_diff": f"{fwd_diff:.2e}",
        "dx_diff": f"{dx_diff:.2e}",
        "ref_fwd_ms": f"{ref_fwd_ms:.3f}",
        "tile_fwd_ms": f"{tile_fwd_ms:.3f}",
        "fwd_speedup": f"{ref_fwd_ms / tile_fwd_ms:.2f}x",
        "ref_bwd_ms": f"{ref_bwd_ms:.3f}",
        "tile_bwd_ms": f"{tile_bwd_ms:.3f}",
        "bwd_speedup": f"{ref_bwd_ms / tile_bwd_ms:.2f}x",
    }


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA required. Exiting.")
        sys.exit(1)

    _res_file = open(os.path.join(os.path.dirname(__file__), "_bench_results.txt"), "w")

    def _p(*args, **kwargs):
        print(*args, **kwargs)
        kwargs.pop("file", None)
        print(*args, **kwargs, file=_res_file)

    _p(f"Device: {torch.cuda.get_device_name()}")
    _p(f"Dtype: bfloat16")
    _p(f"Precision tolerance (1 - correlation): {_TOLERANCE}")
    _p(f"Timing: do_bench(warmup=50, rep=200)\n")

    hdr = (
        f"{'Shape':<22} {'Fwd Diff':<10} {'dx Diff':<10} "
        f"{'Ref Fwd':<9} {'Tile Fwd':<9} {'Fwd Spd':<8} "
        f"{'Ref Bwd':<9} {'Tile Bwd':<9} {'Bwd Spd':<8}"
    )
    _p(hdr)
    _p("-" * len(hdr))

    for shape in SHAPES:
        result = bench_one(*shape)
        line = (
            f"{result['shape']:<22} {result['fwd_diff']:<10} {result['dx_diff']:<10} "
            f"{result['ref_fwd_ms']:<9} {result['tile_fwd_ms']:<9} {result['fwd_speedup']:<8} "
            f"{result['ref_bwd_ms']:<9} {result['tile_bwd_ms']:<9} {result['bwd_speedup']:<8}"
        )
        _p(line)

    _p("\nDone.")
    _res_file.close()
    print(f"\nFull results saved to _bench_results.txt")
