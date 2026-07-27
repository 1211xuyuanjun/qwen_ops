"""Benchmark: TileLang ``rms_norm`` (3D, no weight) vs PyTorch reference.

Precision via ``validate_tensor_match``, timing via ``tilelang.profiler.do_bench``.

Usage::

    python bench_rms_norm.py

Output: a table with per-shape precision (1 - correlation) and speed results.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../.."))

from rms_norm import rms_norm_fwd, rms_norm_bwd
from kernel.util import validate_tensor_match
from tilelang.profiler import do_bench


# ── Reference (PyTorch, no weight) ────────────────────────────────────────

def ref_forward(x, eps=1e-6):
    input_dtype = x.dtype
    h = x.float()
    variance = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(variance + eps)
    return h.to(input_dtype)


def ref_backward(x, dy, eps=1e-6):
    x_ref = x.detach().clone().requires_grad_(True)
    y = ref_forward(x_ref, eps)
    y.backward(dy)
    return x_ref.grad


# ── TileLang helpers ─────────────────────────────────────────────────────

_DEFAULT_THREADS = 128
_DEFAULT_EPS = 1e-6


def _choose_block(D):
    """Pick block size to keep shared memory under 48 KB per buffer."""
    # Each shared buffer: block * D * 2 bytes (float16).
    # Forward has 1 buffer, backward has 2 (x_sh + dy_sh).
    max_block = 49152 // (D * 2)  # per-buffer limit
    return min(64, max(1, max_block))


_COMPILED_FWD = {}
_COMPILED_BWD = {}


def _compile_fwd(D):
    if D not in _COMPILED_FWD:
        _COMPILED_FWD[D] = rms_norm_fwd.compile(
            hidden_size=D, block=_choose_block(D), threads=_DEFAULT_THREADS,
            eps=_DEFAULT_EPS, dtype="float16",
        )
    return _COMPILED_FWD[D]


def _compile_bwd(D):
    if D not in _COMPILED_BWD:
        _COMPILED_BWD[D] = rms_norm_bwd.compile(
            hidden_size=D, block=_choose_block(D), threads=_DEFAULT_THREADS,
            eps=_DEFAULT_EPS, dtype="float16",
        )
    return _COMPILED_BWD[D]


def tile_forward(x):
    kernel = _compile_fwd(x.shape[-1])
    return kernel(x.contiguous())


def tile_backward(x, dy):
    kernel = _compile_bwd(x.shape[-1])
    return kernel(x.contiguous(), dy.contiguous())


# ── Benchmark shapes ─────────────────────────────────────────────────────

SHAPES = [
    # (B, S, D) — batch, seq_len, hidden_size
    (1, 1024, 896),    # Qwen3-0.5B
    (2, 1024, 896),
    (1, 2048, 896),
    (4, 1024, 2048),
    (1, 4096, 2048),
    (2, 2048, 4096),
    (1, 4096, 7168),   # Qwen3-7B+
    (2, 2048, 7168),
]

_TOLERANCE = 2e-2  # max acceptable 1 - correlation


def bench_one(B, S, D, device="cuda"):
    x = torch.randn(B, S, D, device=device, dtype=torch.float16)
    dy = torch.randn_like(x)

    # ── Precision via validate_tensor_match ──────────────────────────────
    y_ref = ref_forward(x)
    y_tile = tile_forward(x)
    fwd_diff = validate_tensor_match(y_ref, y_tile, tolerance=_TOLERANCE,
                                     tensor_name=f"fwd_{B}_{S}_{D}",
                                     should_raise=False)

    dx_ref = ref_backward(x, dy)
    dx_tile = tile_backward(x, dy)
    bwd_diff = validate_tensor_match(dx_ref, dx_tile, tolerance=_TOLERANCE,
                                      tensor_name=f"bwd_{B}_{S}_{D}",
                                      should_raise=False)

    # ── Speed via do_bench ───────────────────────────────────────────────
    tile_fwd_ms = do_bench(lambda: tile_forward(x), warmup=50, rep=200)
    ref_fwd_ms = do_bench(lambda: ref_forward(x), warmup=50, rep=200)
    tile_bwd_ms = do_bench(lambda: tile_backward(x, dy), warmup=50, rep=200)
    ref_bwd_ms = do_bench(lambda: ref_backward(x, dy), warmup=50, rep=200)

    return {
        "shape": f"({B},{S},{D})",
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

    # Tee output to a result file
    _res_file = open(os.path.join(os.path.dirname(__file__), "_bench_results.txt"), "w")

    def _p(*args, **kwargs):
        print(*args, **kwargs)
        kwargs.pop("file", None)
        print(*args, **kwargs, file=_res_file)

    _p(f"Device: {torch.cuda.get_device_name()}")
    _p(f"Dtype: float16")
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
