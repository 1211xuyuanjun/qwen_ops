"""Autograd op wrappers over the TileLang QK RMS norm kernels (no weight).

Wraps ``rms_norm_qk`` (forward) and ``rms_norm_qk_bwd`` (backward) from
:mod:`rms_norm_1` into a :class:`torch.autograd.Function` and an ``nn.Module``
for pure RMS normalisation (no learned weight scaling) of Q/K heads::

    y = x * rsqrt(mean(x ** 2, dim=-1) + eps)

The backward is a single-pass kernel (no weight gradient), so it is simpler
and faster than the weighted variant.
"""

import functools

import torch
import torch.nn as nn

from rms_norm_1 import rms_norm_qk, rms_norm_qk_bwd

__all__ = ["RMSNormQKFunction", "TileRMSNormQK", "rms_norm_qk_op"]

_DEFAULT_BLOCK = 128
_DEFAULT_THREADS = 256
_DEFAULT_EPS = 1e-12


@functools.lru_cache(maxsize=64)
def _compile_qk_fwd(num_head, head_dim, block, threads, eps, dtype):
    return rms_norm_qk.compile(
        num_head=num_head, head_dim=head_dim, block=block, threads=threads,
        eps=eps, dtype=dtype,
    )


@functools.lru_cache(maxsize=64)
def _compile_qk_bwd(num_head, head_dim, block, threads, eps, dtype):
    return rms_norm_qk_bwd.compile(
        num_head=num_head, head_dim=head_dim, block=block, threads=threads,
        eps=eps, dtype=dtype,
    )


class RMSNormQKFunction(torch.autograd.Function):
    """Autograd binding for the TileLang QK RMS norm fwd/bwd (no weight)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor,
                block: int = _DEFAULT_BLOCK,
                eps: float = _DEFAULT_EPS) -> torch.Tensor:
        B, S, H, D = x.shape
        dtype_str = "bfloat16" if x.dtype == torch.bfloat16 else "float16" if x.dtype == torch.float16 else "float32"

        kernel = _compile_qk_fwd(
            num_head=H, head_dim=D, block=block, threads=_DEFAULT_THREADS,
            eps=eps, dtype=dtype_str,
        )
        y = kernel(x.contiguous())

        ctx.save_for_backward(x)
        ctx.B, ctx.S, ctx.H, ctx.D = B, S, H, D
        ctx.block = block
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        H, D = ctx.H, ctx.D
        dtype_str = "bfloat16" if dy.dtype == torch.bfloat16 else "float16" if dy.dtype == torch.float16 else "float32"

        kernel = _compile_qk_bwd(
            num_head=H, head_dim=D, block=ctx.block, threads=_DEFAULT_THREADS,
            eps=ctx.eps, dtype=dtype_str,
        )
        dx = kernel(x.contiguous(), dy.contiguous())
        return dx, None, None


def rms_norm_qk_op(x: torch.Tensor,
                   block: int = _DEFAULT_BLOCK,
                   eps: float = _DEFAULT_EPS) -> torch.Tensor:
    """Apply RMS norm over the trailing dim of a 4-D tensor (no weight).

    Args:
        x: Input tensor of shape ``(B, S, H, D)`` on CUDA.
        block: Rows processed per program block.
        eps: Variance epsilon (default ``1e-12``).

    Returns:
        Normalised tensor with the same shape as *x*.
    """
    return RMSNormQKFunction.apply(x, block, eps)


class TileRMSNormQK(nn.Module):
    """TileLang-backed RMS norm for Q/K heads (no learned weight).

    Computes ``x * rsqrt(mean(x^2, dim=-1) + eps)`` on ``(B, S, H, D)`` input.

    Args:
        block: Rows processed per program block.
    """

    def __init__(self, block: int = _DEFAULT_BLOCK) -> None:
        super().__init__()
        self.block = block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_qk_op(x, self.block)
