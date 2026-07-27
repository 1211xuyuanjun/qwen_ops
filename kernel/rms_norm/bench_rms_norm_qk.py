"""Benchmark: TileLang ``rms_norm_qk`` (no weight) vs PyTorch reference.

Precision via ``validate_tensor_match``, timing via ``tilelang.profiler.do_bench``.

Usage::

    python bench_rms_norm_qk.py

Output: a table with per-shape precision (1 - correlation) and speed results.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../.."))

import tilelang
from rms_norm_1 import rms_norm_qk, rms_norm_qk_bwd
from kernel.util import validate_tensor_match
from tilelang.profiler import do_bench

# ── Reference (PyTorch, no weight, matches Qwen3 q/k norm) ──────────────

# @torch.compile()
def ref_forward(x, eps=1e-6):
    input_dtype = x.dtype
    h = x.float()
    variance = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(variance + eps)
    return h.to(input_dtype)

# @torch.compile()
def ref_backward(x, dy, eps=1e-6):
    x_ref = x.detach().clone().requires_grad_(True)
    y = ref_forward(x_ref, eps)
    y.backward(dy)
    return x_ref.grad


# ── TileLang helpers ─────────────────────────────────────────────────────

_DEFAULT_BLOCK = 64
_DEFAULT_THREADS = 128
_DEFAULT_EPS = 1e-12


# ── Cache compiled kernels by (H, D) so each is compiled only once ──────

_COMPILED_FWD = {}
_COMPILED_BWD = {}


def _compile_fwd(H, D):
    key = (H, D)
    if key not in _COMPILED_FWD:
        _COMPILED_FWD[key] = rms_norm_qk.compile(
            num_head=H, head_dim=D, block=_DEFAULT_BLOCK, threads=_DEFAULT_THREADS,
            eps=_DEFAULT_EPS, dtype="float16",
        )
    return _COMPILED_FWD[key]


def _compile_bwd(H, D):
    key = (H, D)
    if key not in _COMPILED_BWD:
        _COMPILED_BWD[key] = rms_norm_qk_bwd.compile(
            num_head=H, head_dim=D, block=_DEFAULT_BLOCK, threads=_DEFAULT_THREADS,
            eps=_DEFAULT_EPS, dtype="float16",
        )
    return _COMPILED_BWD[key]


def tile_forward(x):
    kernel = _compile_fwd(x.shape[2], x.shape[3])
    return kernel(x.contiguous())


def tile_backward(x, dy):
    kernel = _compile_bwd(x.shape[2], x.shape[3])
    return kernel(x.contiguous(), dy.contiguous())


# ── Benchmark shapes ─────────────────────────────────────────────────────

SHAPES = [
    (1, 1024, 32, 128),
    (1, 2048, 32, 128),
    (1, 4096, 32, 128),
    (2, 1024, 32, 128),
    (2, 2048, 32, 128),
    (4, 1024, 32, 128),
    (1, 1024, 16, 128),
    (1, 2048, 16, 128),
    (4, 2048, 32, 128),
]

_TOLERANCE = 1e-4  # max acceptable 1 - correlation


def bench_one(B, S, H, D, device="cuda"):
    x = torch.randn(B, S, H, D, device=device, dtype=torch.float16)
    dy = torch.randn_like(x)

    # ── Precision via validate_tensor_match ──────────────────────────────
    y_ref = ref_forward(x)
    y_tile = tile_forward(x)
    fwd_diff = validate_tensor_match(y_ref, y_tile, tolerance=_TOLERANCE,
                                     tensor_name=f"fwd_{B}_{S}_{H}_{D}",
                                     should_raise=False)

    dx_ref = ref_backward(x, dy)
    dx_tile = tile_backward(x, dy)
    bwd_diff = validate_tensor_match(dx_ref, dx_tile, tolerance=_TOLERANCE,
                                      tensor_name=f"bwd_{B}_{S}_{H}_{D}",
                                      should_raise=False)

    # ── Speed via do_bench ───────────────────────────────────────────────
    tile_fwd_ms = do_bench(lambda: tile_forward(x), warmup=50, rep=200)
    ref_fwd_ms = do_bench(lambda: ref_forward(x), warmup=50, rep=200)
    tile_bwd_ms = do_bench(lambda: tile_backward(x, dy), warmup=50, rep=200)
    ref_bwd_ms = do_bench(lambda: ref_backward(x, dy), warmup=50, rep=200)

    return {
        "shape": f"({B},{S},{H},{D})",
        "fwd_diff": f"{fwd_diff:.3e}",
        "bwd_diff": f"{bwd_diff:.3e}",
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

    # Tee output to a result file (TileLang logs go to stdout alongside results)
    _res_file = open(os.path.join(os.path.dirname(__file__), "_bench_results.txt"), "w")

    def _p(*args, **kwargs):
        print(*args, **kwargs)
        kwargs.pop("file", None)
        print(*args, **kwargs, file=_res_file)

    _p(f"Device: {torch.cuda.get_device_name()}")
    _p(f"Precision tolerance (1 - correlation): {_TOLERANCE}")
    _p(f"Timing: do_bench(warmup=50, rep=200)\n")

    hdr = (
        f"{'Shape':<18} {'Fwd Diff':<10} {'Bwd Diff':<10} "
        f"{'Ref Fwd(ms)':<11} {'Tile Fwd(ms)':<12} {'Fwd Spd':<8} "
        f"{'Ref Bwd(ms)':<11} {'Tile Bwd(ms)':<12} {'Bwd Spd':<8}"
    )
    _p(hdr)
    _p("-" * len(hdr))

    for shape in SHAPES:
        result = bench_one(*shape)
        line = (
            f"{result['shape']:<18} {result['fwd_diff']:<10} {result['bwd_diff']:<10} "
            f"{result['ref_fwd_ms']:<11} {result['tile_fwd_ms']:<12} {result['fwd_speedup']:<8} "
            f"{result['ref_bwd_ms']:<11} {result['tile_bwd_ms']:<12} {result['bwd_speedup']:<8}"
        )
        _p(line)

    _p("\nDone.")
    _res_file.close()
    print(f"\nFull results saved to _bench_results.txt")
