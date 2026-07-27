"""Autograd op wrapper over the TileLang RMS norm kernels (no weight, 3-D).

Wraps ``rms_norm_fwd`` / ``rms_norm_bwd`` from :mod:`rms_norm` into a
:class:`torch.autograd.Function` and a free function for ``(B, S, D)``
tensors::

    y = x * rsqrt(mean(x^2, dim=-1) + eps)

The backward is a single-pass kernel (no weight gradient).  Intended for use
by :class:`model_tilelang.Qwen3RMSNorm` which applies the learned weight
``self.weight`` as a separate PyTorch multiply after the kernel call.
"""

import functools

import torch

from rms_norm import rms_norm_fwd, rms_norm_bwd

__all__ = ["RMSNormFunction", "TileRMSNorm", "rms_norm_op"]

_DEFAULT_BLOCK = 128
_DEFAULT_THREADS = 256
_DEFAULT_EPS = 1e-6
_SHARED_MEM_LIMIT = 45000  # safe margin below 48 KB


def _dtype_str(dtype: torch.dtype) -> str:
    return ("bfloat16" if dtype == torch.bfloat16
            else "float16" if dtype == torch.float16 else "float32")


def _choose_block(hidden_size: int, max_block: int = 64) -> int:
    """Pick the largest block that fits GPU shared memory.

    RTX 4060 has 48 KB per block; the kernel stores one
    ``(block, hidden_size)`` fp16 fragment.
    """
    dtype_bytes = 2  # fp16
    max_by_mem = _SHARED_MEM_LIMIT // (hidden_size * dtype_bytes)
    return min(max_block, max(1, max_by_mem))


@functools.lru_cache(maxsize=64)
def _compile_fwd(batch_size: int, seq_length: int, hidden_size: int,
                 block: int, threads: int, eps: float, dtype: str):
    return rms_norm_fwd.compile(
        batch_size=batch_size, seq_length=seq_length,
        hidden_size=hidden_size, block=block, threads=threads,
        eps=eps, dtype=dtype,
    )


@functools.lru_cache(maxsize=64)
def _compile_bwd(batch_size: int, seq_length: int, hidden_size: int,
                 block: int, threads: int, eps: float, dtype: str):
    return rms_norm_bwd.compile(
        batch_size=batch_size, seq_length=seq_length,
        hidden_size=hidden_size, block=block, threads=threads,
        eps=eps, dtype=dtype,
    )


class RMSNormFunction(torch.autograd.Function):
    """Autograd binding for the TileLang RMS norm fwd/bwd (no weight, 3-D).

    Operates on ``(B, S, D)`` tensors.  The learned weight multiply is left
    to the caller (e.g. :class:`~model_tilelang.Qwen3RMSNorm`).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor,
                block: int = _DEFAULT_BLOCK) -> torch.Tensor:
        B, S, D = x.shape
        # Auto-choose block if current one exceeds shared memory
        chosen = _choose_block(D)
        block = min(block, chosen)
        dtype_str = _dtype_str(x.dtype)

        kernel = _compile_fwd(
            batch_size=B, seq_length=S, hidden_size=D, block=block,
            threads=_DEFAULT_THREADS, eps=_DEFAULT_EPS, dtype=dtype_str,
        )
        y = kernel(x.contiguous())

        ctx.save_for_backward(x)
        ctx.B, ctx.S, ctx.D = B, S, D
        ctx.block = block
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        B, S, D = ctx.B, ctx.S, ctx.D
        dtype_str = _dtype_str(dy.dtype)

        kernel = _compile_bwd(
            batch_size=B, seq_length=S, hidden_size=D, block=ctx.block,
            threads=_DEFAULT_THREADS, eps=_DEFAULT_EPS, dtype=dtype_str,
        )
        dx = kernel(x.contiguous(), dy.contiguous())
        return dx, None


def rms_norm_op(x: torch.Tensor,
                block: int = _DEFAULT_BLOCK) -> torch.Tensor:
    """Apply RMS norm over the trailing dim of a 3-D tensor (no weight).

    Args:
        x: Input tensor of shape ``(B, S, D)`` on CUDA.
        block: Rows processed per program block.

    Returns:
        Normalised tensor with the same shape as *x*.
    """
    return RMSNormFunction.apply(x, block)


class TileRMSNorm(torch.nn.Module):
    """TileLang-backed RMS norm (no learned weight).

    Computes ``x * rsqrt(mean(x^2, dim=-1) + eps)`` on ``(B, S, D)`` input.
    Does **not** hold a ``weight`` parameter — the caller should multiply by
    a learned scale after this module if needed.

    Args:
        block: Rows processed per program block.
    """

    def __init__(self, block: int = _DEFAULT_BLOCK) -> None:
        super().__init__()
        self.block = block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_op(x, self.block)
