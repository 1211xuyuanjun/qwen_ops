"""Benchmark: TileLang RoPE kernels (4-D) vs PyTorch reference.

Precision via ``validate_tensor_match``, timing via ``tilelang.profiler.do_bench``.

Usage::

    python bench_rope.py

Output: a table with per-shape precision (1 - correlation) and speed results.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../.."))

from rope import rope, rope_bwd, ref_rope
from kernel.util import validate_tensor_match
from tilelang.profiler import do_bench


# ── Reference helpers ────────────────────────────────────────────────────


def ref_fwd(x, cos, sin):
    """PyTorch reference (f32). cos/sin are (B, S, D//2); expand to full head dim."""
    half = cos.shape[-1]
    cos_full = torch.cat([cos.float()] * 2, dim=-1).unsqueeze(2)  # (B, S, 1, D)
    sin_full = torch.cat([sin.float()] * 2, dim=-1).unsqueeze(2)  # (B, S, 1, D)
    return ref_rope(x.float(), cos_full, sin_full).to(x.dtype)


def ref_bwd(x, dy, cos, sin):
    """PyTorch autograd backward reference."""
    x_ref = x.detach().clone().requires_grad_(True)
    y = ref_fwd(x_ref, cos, sin)
    y.backward(dy)
    return x_ref.grad


_DEFAULT_BLOCK = 64
_DEFAULT_THREADS = 128

_COMPILED_FWD = {}
_COMPILED_BWD = {}


def _compile_fwd(H, D, dtype_str):
    key = (H, D, dtype_str)
    if key not in _COMPILED_FWD:
        _COMPILED_FWD[key] = rope.compile(
            num_head=H, head_dim=D, block=_DEFAULT_BLOCK, threads=_DEFAULT_THREADS,
            dtype=dtype_str,
        )
    return _COMPILED_FWD[key]


def _compile_bwd(H, D, dtype_str):
    key = (H, D, dtype_str)
    if key not in _COMPILED_BWD:
        _COMPILED_BWD[key] = rope_bwd.compile(
            num_head=H, head_dim=D, block=_DEFAULT_BLOCK, threads=_DEFAULT_THREADS,
            dtype=dtype_str,
        )
    return _COMPILED_BWD[key]


def tile_forward(x, cos, sin):
    # cos/sin are (B, S, D//2) — pass directly, no expand
    H, D = x.shape[2], x.shape[3]
    kernel = _compile_fwd(H, D, "float16")
    return kernel(x.contiguous(), cos.contiguous(), sin.contiguous())


def tile_backward(x, dy, cos, sin):
    B, S, H, D = x.shape
    kernel = _compile_bwd(H, D, "float16")
    return kernel(dy.contiguous(), cos.contiguous(), sin.contiguous())


# ── Benchmark shapes (B, S, H, D) ───────────────────────────────────────

SHAPES = [
    (1, 1024, 32, 128),   # Qwen3-0.5B
    (2, 1024, 32, 128),
    (1, 2048, 32, 128),
    (4, 1024, 32, 128),
    (1, 4096, 32, 128),
    (1, 1024, 16, 128),
    (2, 2048, 32, 128),
    (4, 2048, 32, 128),
]

_TOLERANCE = 2e-2


def bench_one(B, S, H, D, device="cuda"):
    torch.manual_seed(0)
    x = torch.randn(B, S, H, D, device=device, dtype=torch.float16)
    dy = torch.randn_like(x)
    # Cos/sin in (B, S, D//2) layout — shared across all heads
    ang = torch.randn(B, S, D // 2, device="cuda", dtype=torch.float16)
    cos = ang.cos()  # (B, S, D//2)
    sin = ang.sin()  # (B, S, D//2)

    # ── Precision via validate_tensor_match ──────────────────────────────
    y_ref = ref_fwd(x, cos, sin)
    y_tile = tile_forward(x, cos, sin)
    fwd_diff = validate_tensor_match(y_ref, y_tile, tolerance=_TOLERANCE,
                                     tensor_name=f"fwd_{B}_{S}_{H}_{D}",
                                     should_raise=False)

    dx_ref = ref_bwd(x, dy, cos, sin)
    dx_tile = tile_backward(x, dy, cos, sin)
    bwd_diff = validate_tensor_match(dx_ref, dx_tile, tolerance=_TOLERANCE,
                                      tensor_name=f"bwd_{B}_{S}_{H}_{D}",
                                      should_raise=False)

    # ── Speed via do_bench ───────────────────────────────────────────────
    tile_fwd_ms = do_bench(lambda: tile_forward(x, cos, sin), warmup=50, rep=200)
    ref_fwd_ms = do_bench(lambda: ref_fwd(x, cos, sin), warmup=50, rep=200)
    tile_bwd_ms = do_bench(lambda: tile_backward(x, dy, cos, sin), warmup=50, rep=200)
    ref_bwd_ms = do_bench(lambda: ref_bwd(x, dy, cos, sin), warmup=50, rep=200)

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
        f"{'Shape':<20} {'Fwd Diff':<10} {'Bwd Diff':<10} "
        f"{'Ref Fwd(ms)':<11} {'Tile Fwd(ms)':<12} {'Fwd Spd':<8} "
        f"{'Ref Bwd(ms)':<11} {'Tile Bwd(ms)':<12} {'Bwd Spd':<8}"
    )
    _p(hdr)
    _p("-" * len(hdr))

    for shape in SHAPES:
        result = bench_one(*shape)
        line = (
            f"{result['shape']:<20} {result['fwd_diff']:<10} {result['bwd_diff']:<10} "
            f"{result['ref_fwd_ms']:<11} {result['tile_fwd_ms']:<12} {result['fwd_speedup']:<8} "
            f"{result['ref_bwd_ms']:<11} {result['tile_bwd_ms']:<12} {result['bwd_speedup']:<8}"
        )
        _p(line)

    _p("\nDone.")
    _res_file.close()
    print(f"\nFull results saved to _bench_results.txt")
