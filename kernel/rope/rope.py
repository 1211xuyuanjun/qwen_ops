"""TileLang RoPE kernels (forward + backward) with (B, S, H, D) layout.

Forward::

    y[d]     = x[d]   * cos[d]   - x[d+h] * sin[d]    (d < h)
    y[d+h]   = x[d+h] * cos[d+h] + x[d]   * sin[d+h]

Backward (adjoint)::

    dx[d]    = cos[d]   * dy[d]   + sin[d+h] * dy[d+h]    (d < h)
    dx[d+h]  = cos[d+h] * dy[d+h] - sin[d]   * dy[d]

``cos`` / ``sin`` have shape ``(B, S, half)`` — only the first half of the
head dimension (shared across all heads, no expand needed). The same
``cos[j]/sin[j]`` pair is used for both halves of ``y`` across all heads.
"""

import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[3])
def rope(
    num_head,
    head_dim,
    block,
    threads,
    dtype,
):
    """Tilelang Rotary Position Embedding forward kernel."""

    batch_size = T.symbolic("batch_size")
    seq_length = T.symbolic("seq_length")

    half = head_dim // 2

    @T.prim_func
    def kernel(
        x: T.Tensor([batch_size, seq_length, num_head, head_dim], dtype=dtype),
        cos: T.Tensor([batch_size, seq_length, half], dtype=dtype),
        sin: T.Tensor([batch_size, seq_length, half], dtype=dtype),
        y: T.Tensor([batch_size, seq_length, num_head, head_dim], dtype=dtype),
    ):
        with T.Kernel(batch_size, T.ceildiv(seq_length, block), num_head,
                      threads=threads) as (bx, by, bz):
            x_frag_0 = T.alloc_fragment((block, half), dtype=dtype)
            x_frag_1 = T.alloc_fragment((block, half), dtype=dtype)
            cos_frag = T.alloc_fragment((block, half), dtype=dtype)
            sin_frag = T.alloc_fragment((block, half), dtype=dtype)
            y_frag_0 = T.alloc_fragment((block, half), dtype=dtype)
            y_frag_1 = T.alloc_fragment((block, half), dtype=dtype)

            # Load input blocks (cos/sin shared across all heads)
            T.copy(x[bx, by * block:(by + 1) * block, bz, :half], x_frag_0)
            T.copy(x[bx, by * block:(by + 1) * block, bz, half:], x_frag_1)
            T.copy(cos[bx, by * block:(by + 1) * block, :], cos_frag)
            T.copy(sin[bx, by * block:(by + 1) * block, :], sin_frag)

            # Apply RoPE transformation
            for i, j in T.Parallel(block, half):
                y_frag_0[i, j] = x_frag_0[i, j] * cos_frag[i, j] - x_frag_1[i, j] * sin_frag[i, j]
                y_frag_1[i, j] = x_frag_1[i, j] * cos_frag[i, j] + x_frag_0[i, j] * sin_frag[i, j]

            # Store output
            T.copy(y_frag_0, y[bx, by * block:(by + 1) * block, bz, :half])
            T.copy(y_frag_1, y[bx, by * block:(by + 1) * block, bz, half:])

    return kernel


@tilelang.jit(out_idx=[3])
def rope_bwd(
    num_head,
    head_dim,
    block,
    threads,
    dtype,
):
    """Tilelang Rotary Position Embedding backward kernel.

    Implements the adjoint::

        dx[d]   = cos[d] * dy[d] + sin[d] * dy[d+h]   (d < h)
        dx[d+h] = cos[d] * dy[d+h] - sin[d] * dy[d]   (d < h)

    where ``h = head_dim // 2``.
    """

    batch_size = T.symbolic("batch_size")
    seq_length = T.symbolic("seq_length")
    half = head_dim // 2

    @T.prim_func
    def kernel(
        dy: T.Tensor([batch_size, seq_length, num_head, head_dim], dtype=dtype),
        cos: T.Tensor([batch_size, seq_length, half], dtype=dtype),
        sin: T.Tensor([batch_size, seq_length, half], dtype=dtype),
        dx: T.Tensor([batch_size, seq_length, num_head, head_dim], dtype=dtype),
    ):
        with T.Kernel(batch_size, T.ceildiv(seq_length, block), num_head,
                      threads=threads) as (bx, by, bz):
            dy_frag_0 = T.alloc_fragment((block, half), dtype=dtype)
            dy_frag_1 = T.alloc_fragment((block, half), dtype=dtype)
            cos_frag = T.alloc_fragment((block, half), dtype=dtype)
            sin_frag = T.alloc_fragment((block, half), dtype=dtype)
            dx_frag_0 = T.alloc_fragment((block, half), dtype=dtype)
            dx_frag_1 = T.alloc_fragment((block, half), dtype=dtype)

            # Load input blocks (cos/sin shared across all heads)
            T.copy(dy[bx, by * block:(by + 1) * block, bz, :half], dy_frag_0)
            T.copy(dy[bx, by * block:(by + 1) * block, bz, half:], dy_frag_1)
            T.copy(cos[bx, by * block:(by + 1) * block, :], cos_frag)
            T.copy(sin[bx, by * block:(by + 1) * block, :], sin_frag)

            # Apply RoPE backward (adjoint) transformation
            for i, j in T.Parallel(block, half):
                c = cos_frag[i, j]
                s = sin_frag[i, j]
                dy_lo = dy_frag_0[i, j]
                dy_hi = dy_frag_1[i, j]
                dx_frag_0[i, j] = c * dy_lo + s * dy_hi
                dx_frag_1[i, j] = c * dy_hi - s * dy_lo

            # Store output
            T.copy(dx_frag_0, dx[bx, by * block:(by + 1) * block, bz, :half])
            T.copy(dx_frag_1, dx[bx, by * block:(by + 1) * block, bz, half:])

    return kernel


# ── Reference (PyTorch) ──────────────────────────────────────────────────


def rotate_half(x):
    """Reference ``rotate_half``."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def ref_rope(x, cos, sin):
    """PyTorch reference: ``x * cos + rotate_half(x) * sin``.

    Args:
        x: (..., D) — any leading dims.
        cos: (..., D) — broadcastable to ``x``.
        sin: (..., D) — broadcastable to ``x``.
    """
    return x * cos + rotate_half(x) * sin
