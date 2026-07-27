"""Autograd op wrapper over the TileLang RoPE kernels (4-D).

Wraps the ``rope`` / ``rope_bwd`` kernels (which work on 4-D tensors with
``(B, S, H, D)`` layout) into a :class:`torch.autograd.Function` and a free
function mirroring :func:`qwen.model.apply_rotary_pos_emb`::

    q_embed = q * cos + rotate_half(q) * sin
    k_embed = k * cos + rotate_half(k) * sin

The wrapper expects Q/K in ``(B, S, H, D)`` layout and cos/sin in
``(B, S, D//2)`` layout (as produced by :class:`Qwen3VLRotaryEmbedding`).
Cos/sin are shared across all heads — no unsqueeze/expand needed.
"""

import functools

import torch

from rope import rope, rope_bwd

__all__ = ["RoPEFunction", "apply_rotary_pos_emb_op"]

_BLOCK = 64
_THREADS = 128


def _dtype_str(dtype: torch.dtype) -> str:
    return ("bfloat16" if dtype == torch.bfloat16
            else "float16" if dtype == torch.float16 else "float32")


@functools.lru_cache(maxsize=32)
def _compile_fwd(num_head: int, head_dim: int, dtype_str: str):
    """Compile the forward kernel for given num_head, head_dim and dtype.

    ``num_head`` is now a compile-time constant for optimal dispatch.
    """
    return rope.compile(
        num_head=num_head, head_dim=head_dim, block=_BLOCK, threads=_THREADS,
        dtype=dtype_str,
    )


@functools.lru_cache(maxsize=32)
def _compile_bwd(num_head: int, head_dim: int, dtype_str: str):
    """Compile the backward kernel for given num_head, head_dim and dtype."""
    return rope_bwd.compile(
        num_head=num_head, head_dim=head_dim, block=_BLOCK, threads=_THREADS,
        dtype=dtype_str,
    )


class RoPEFunction(torch.autograd.Function):
    """Autograd binding for the TileLang RoPE fwd/bwd kernels.

    Operates directly on ``(B, S, H, D)`` layout — no flatten/reshape needed.
    The kernel is compiled with the actual ``num_head`` for optimal grid
    parallelism.

    Cos/sin are expected in ``(B, S, 1, D//2)`` layout and passed directly
    (TileLang broadcasts along the head dimension).
    """

    @staticmethod
    def forward(ctx, q, k, cos, sin):
        B, S, H, D = q.shape
        HK = k.shape[2]
        dtype_str = _dtype_str(q.dtype)

        # Compile with num_head as compile-time constant (like qk_norm)
        fwd_q = _compile_fwd(H, D, dtype_str)
        q_embed = fwd_q(q.contiguous(), cos.contiguous(), sin.contiguous())

        fwd_k = _compile_fwd(HK, D, dtype_str)
        k_embed = fwd_k(k.contiguous(), cos.contiguous(), sin.contiguous())

        ctx.save_for_backward(cos, sin)
        ctx.q_dtype = q.dtype
        ctx.k_dtype = k.dtype
        ctx.head_dim = D
        return q_embed.to(q.dtype), k_embed.to(k.dtype)

    @staticmethod
    def backward(ctx, dq_embed, dk_embed):
        cos, sin = ctx.saved_tensors
        D = ctx.head_dim

        dtype_str = _dtype_str(ctx.q_dtype)
        bwd = _compile_bwd(dq_embed.shape[2], D, dtype_str)
        dq = bwd(dq_embed.contiguous(), cos.contiguous(), sin.contiguous()).to(ctx.q_dtype)

        bwd_k = _compile_bwd(dk_embed.shape[2], D, dtype_str)
        dk = bwd_k(dk_embed.contiguous(), cos.contiguous(), sin.contiguous()).to(ctx.k_dtype)

        return dq, dk, None, None


def apply_rotary_pos_emb_op(q, k, cos, sin):
    """Apply rotary position embedding to ``q`` and ``k`` (TileLang-backed).

    Drop-in for :func:`qwen.model.apply_rotary_pos_emb`.

    Args:
        q: Query tensor of shape ``(B, S, H, D)``.
        k: Key tensor of shape ``(B, S, HK, D)``.
        cos: Cosine table of shape ``(B, S, 1, D//2)`` (as produced by
            :class:`Qwen3VLRotaryEmbedding`).
        sin: Sine table, same shape as ``cos``.

    Returns:
        Tuple ``(q_embed, k_embed)`` with the same shapes/dtypes as ``q`` / ``k``.
    """
    return RoPEFunction.apply(q, k, cos, sin)
    