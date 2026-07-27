"""Autograd wrapper for fused QK RMS Norm + RoPE kernel.

Provides a single-call replacement for the sequence:
    normed = rms_norm_qk_op(x) * weight
    rotated = rope_fwd(normed, cos, sin)

Usage:
    q_rotated = qk_norm_rope_op(query_states, q_norm_weight, cos_half, sin_half)
    k_rotated = qk_norm_rope_op(key_states, k_norm_weight, cos_half, sin_half)
"""

import functools

import torch

from qk_norm_rope import qk_norm_rope_fwd, qk_norm_rope_bwd

__all__ = ["QKNormRoPEFunction", "qk_norm_rope_op"]

_BLOCK = 64
_THREADS = 128
_EPS = 1e-12


@functools.lru_cache(maxsize=32)
def _compile_fwd(batch_size: int, seq_length: int, num_head: int, head_dim: int, dtype_str: str):
    """Compile fused forward kernel (static shapes)."""
    return qk_norm_rope_fwd.compile(
        batch_size=batch_size, seq_length=seq_length,
        num_head=num_head, head_dim=head_dim, block=_BLOCK, threads=_THREADS,
        eps=_EPS, dtype=dtype_str,
    )


@functools.lru_cache(maxsize=32)
def _compile_bwd(batch_size: int, seq_length: int, num_head: int, head_dim: int, dtype_str: str):
    """Compile fused backward kernel (static shapes)."""
    return qk_norm_rope_bwd.compile(
        batch_size=batch_size, seq_length=seq_length,
        num_head=num_head, head_dim=head_dim, block=_BLOCK, threads=_THREADS,
        eps=_EPS, dtype=dtype_str,
    )


def _dtype_str(dt):
    if dt == torch.bfloat16:
        return "bfloat16"
    elif dt == torch.float16:
        return "float16"
    return "float32"


class QKNormRoPEFunction(torch.autograd.Function):
    """Autograd binding for fused QK Norm + RoPE."""

    @staticmethod
    def forward(ctx, x, weight, cos, sin):
        """
        Args:
            x: (B, S, H, D) input states
            weight: (D,) norm weight
            cos: (B, S, D//2) cosine table
            sin: (B, S, D//2) sine table
        Returns:
            y: (B, S, H, D) normalized + rotated output
        """
        B, S, H, D = x.shape
        dtype_str = _dtype_str(x.dtype)

        fwd = _compile_fwd(B, S, H, D, dtype_str)
        y = fwd(x.contiguous(), weight.contiguous(), cos.contiguous(), sin.contiguous())

        ctx.save_for_backward(x, weight, cos, sin)
        ctx.dtype_str = dtype_str
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, weight, cos, sin = ctx.saved_tensors
        B, S, H, D = x.shape
        dtype_str = ctx.dtype_str

        bwd = _compile_bwd(B, S, H, D, dtype_str)
        # dw accumulated inside the kernel via fp32 atomicAdd (zero-init buffer).
        dw = torch.zeros(D, device=x.device, dtype=torch.float32)
        dx = bwd(
            dy.contiguous(), x.contiguous(), weight.contiguous(),
            cos.contiguous(), sin.contiguous(), dw
        ).to(x.dtype)

        return dx, dw.to(weight.dtype), None, None


def qk_norm_rope_op(x, weight, cos, sin):
    """Fused QK RMS Norm + weight + RoPE (single kernel launch).

    Drop-in replacement for::

        normed = rms_norm_qk_op(x) * weight
        rotated = apply_rotary_pos_emb_op(normed, ..., cos, sin)

    Args:
        x: (B, S, H, D) input states
        weight: (D,) norm weight parameter
        cos: (B, S, D//2) cosine position embedding
        sin: (B, S, D//2) sine position embedding

    Returns:
        (B, S, H, D) normalized + rotated tensor
    """
    return QKNormRoPEFunction.apply(x, weight.to(x.dtype), cos.to(x.dtype), sin.to(x.dtype))
