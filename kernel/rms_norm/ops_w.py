"""Autograd wrapper for the weight-fused residual RMSNorm kernels (copy).

Experimental counterpart of :mod:`ops.py`'s ``rms_norm_residual_op`` that also
folds the learned ``weight`` into the kernel::

    y = weight * rms_norm(x + residual)

Backward computes ``dx`` (== ``dresidual``) and ``dweight`` in one kernel
(dweight via fp32 atomicAdd).
"""

import functools

import torch

from rms_norm_w import rms_norm_w_residual_fwd, rms_norm_w_residual_bwd

__all__ = ["RMSNormWResidualFunction", "rms_norm_w_residual_op"]

_DEFAULT_BLOCK = 128
_DEFAULT_THREADS = 256
_DEFAULT_EPS = 1e-6
_SHARED_MEM_LIMIT = 45000  # safe margin below 48 KB


def _choose_block(hidden_size: int, max_block: int = 64) -> int:
    dtype_bytes = 2  # fp16/bf16
    max_by_mem = _SHARED_MEM_LIMIT // (hidden_size * dtype_bytes)
    return min(max_block, max(1, max_by_mem))


def _dtype_str(dtype: torch.dtype) -> str:
    return ("bfloat16" if dtype == torch.bfloat16
            else "float16" if dtype == torch.float16 else "float32")


@functools.lru_cache(maxsize=64)
def _compile_fwd(batch_size: int, seq_length: int, hidden_size: int,
                 block: int, threads: int, eps: float, dtype: str):
    return rms_norm_w_residual_fwd.compile(
        batch_size=batch_size, seq_length=seq_length,
        hidden_size=hidden_size, block=block, threads=threads,
        eps=eps, dtype=dtype,
    )


@functools.lru_cache(maxsize=64)
def _compile_bwd(batch_size: int, seq_length: int, hidden_size: int,
                 block: int, threads: int, eps: float, dtype: str):
    return rms_norm_w_residual_bwd.compile(
        batch_size=batch_size, seq_length=seq_length,
        hidden_size=hidden_size, block=block, threads=threads,
        eps=eps, dtype=dtype,
    )


class RMSNormWResidualFunction(torch.autograd.Function):
    """Fused ``h = x + residual; y = weight * rms_norm(h)`` with full backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor,
                weight: torch.Tensor, block: int = _DEFAULT_BLOCK):
        B, S, D = x.shape
        block = min(block, _choose_block(D))

        kernel = _compile_fwd(
            batch_size=B, seq_length=S, hidden_size=D, block=block,
            threads=_DEFAULT_THREADS, eps=_DEFAULT_EPS, dtype=_dtype_str(x.dtype),
        )
        y, h = kernel(x.contiguous(), residual.contiguous(), weight.contiguous())

        ctx.save_for_backward(h, weight)
        ctx.block = block
        return y, h

    @staticmethod
    def backward(ctx, dy: torch.Tensor, dh: torch.Tensor):
        h, weight = ctx.saved_tensors
        B, S, D = h.shape

        kernel = _compile_bwd(
            batch_size=B, seq_length=S, hidden_size=D, block=ctx.block,
            threads=_DEFAULT_THREADS, eps=_DEFAULT_EPS, dtype=_dtype_str(dy.dtype),
        )
        if dh is None:
            dh = torch.zeros_like(dy)
        dw = torch.zeros(D, device=dy.device, dtype=torch.float32)
        dx = kernel(h.contiguous(), dy.contiguous(), dh.contiguous(),
                    weight.contiguous(), dw)
        return dx, dx, dw.to(weight.dtype), None


def rms_norm_w_residual_op(x: torch.Tensor, residual: torch.Tensor,
                           weight: torch.Tensor,
                           block: int = _DEFAULT_BLOCK):
    """Fused ``h = x + residual; y = weight * rms_norm(h)`` on (B, S, D).

    Returns:
        Tuple ``(y, h)`` — scaled normalised output and updated residual
        stream.
    """
    return RMSNormWResidualFunction.apply(x, residual, weight, block)
