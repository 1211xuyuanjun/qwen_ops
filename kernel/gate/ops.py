"""Autograd op wrapper over the TileLang sigmoid-gate kernels.

Fuses ``out * torch.sigmoid(gate)`` (fwd) and its backward into single
kernels.  Accepts any (..., N) tensors; internally flattened to 2-D.
"""

import functools

import torch

from gate import sigmoid_gate_fwd, sigmoid_gate_bwd

__all__ = ["SigmoidGateFunction", "sigmoid_gate_op"]

_DEFAULT_BLOCK = 128
_DEFAULT_THREADS = 256
_SHARED_MEM_LIMIT = 45000


def _choose_block(hidden_size: int, max_block: int = _DEFAULT_BLOCK) -> int:
    dtype_bytes = 2
    max_by_mem = _SHARED_MEM_LIMIT // (hidden_size * dtype_bytes)
    return min(max_block, max(1, max_by_mem))


def _dtype_str(dtype: torch.dtype) -> str:
    return ("bfloat16" if dtype == torch.bfloat16
            else "float16" if dtype == torch.float16 else "float32")


@functools.lru_cache(maxsize=64)
def _compile_fwd(rows: int, hidden_size: int, block: int, threads: int, dtype: str):
    return sigmoid_gate_fwd.compile(
        rows=rows, hidden_size=hidden_size, block=block, threads=threads, dtype=dtype)


@functools.lru_cache(maxsize=64)
def _compile_bwd(rows: int, hidden_size: int, block: int, threads: int, dtype: str):
    return sigmoid_gate_bwd.compile(
        rows=rows, hidden_size=hidden_size, block=block, threads=threads, dtype=dtype)


class SigmoidGateFunction(torch.autograd.Function):
    """Fused ``y = out * sigmoid(gate)`` with single-kernel backward."""

    @staticmethod
    def forward(ctx, out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        shape = out.shape
        N = shape[-1]
        out2 = out.contiguous().view(-1, N)
        gate2 = gate.contiguous().view(-1, N)
        block = _choose_block(N)

        kernel = _compile_fwd(out2.shape[0], N, block, _DEFAULT_THREADS, _dtype_str(out.dtype))
        y = kernel(out2, gate2)

        ctx.save_for_backward(out2, gate2)
        ctx.shape = shape
        ctx.block = block
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        out2, gate2 = ctx.saved_tensors
        N = out2.shape[-1]

        kernel = _compile_bwd(out2.shape[0], N, ctx.block, _DEFAULT_THREADS, _dtype_str(dy.dtype))
        d_out, d_gate = kernel(out2, gate2, dy.contiguous().view(-1, N))
        return d_out.view(ctx.shape), d_gate.view(ctx.shape)


def sigmoid_gate_op(out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused ``out * sigmoid(gate)`` on (..., N) CUDA tensors."""
    return SigmoidGateFunction.apply(out, gate)
