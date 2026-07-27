"""TileLang RMS norm kernel for Q/K norms with (B, S, H, D) layout.

Forward (no weight)::

    y = x * rsqrt(mean(x^2, dim=-1) + eps)

Backward (analytic gradient)::

    r = rsqrt(mean(x^2) + eps)
    dx_i = r * dy_i - (r^3 / N) * x_i * sum(dy_j * x_j)

Both kernels work on ``(batch, seq_length, num_head, head_dim)`` tensors. The
backward is a single pass over the (B, S, H) grid — no second pass is needed
because there is no weight gradient.
"""

import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[1])
def rms_norm_qk(num_head, head_dim, block, threads, eps, dtype):
    """TileLang RMS norm forward for (B, S, H, D) layout (no weight)."""

    batch_size = T.symbolic("batch_size")
    seq_length = T.symbolic("seq_length")

    @T.prim_func
    def kernel(
        x: T.Tensor[(batch_size, seq_length, num_head, head_dim), dtype],
        y: T.Tensor[(batch_size, seq_length, num_head, head_dim), dtype],
    ):
        with T.Kernel(batch_size, T.ceildiv(seq_length, block), num_head,
                      threads=threads) as (bx, by, bz):
            shared = T.alloc_shared((block, head_dim), dtype)
            x_frag = T.alloc_fragment((block, head_dim), dtype)
            xx_frag = T.alloc_fragment((block, head_dim), "float32")
            x_sum = T.alloc_fragment((block,), "float32")
            x_mean = T.alloc_fragment((block,), "float32")

            # Load input block (4D -> 2D slice over head_dim)
            T.copy(x[bx, by * block:(by + 1) * block, bz, :], shared)
            T.copy(shared, x_frag)

            # x^2 → reduce sum over head_dim → rsqrt(mean + eps)
            for i, j in T.Parallel(block, head_dim):
                xx_frag[i, j] = T.cast(x_frag[i, j], "float32") * T.cast(
                    x_frag[i, j], "float32")
            T.reduce_sum(xx_frag, x_sum, dim=1)
            for i in T.Parallel(block):
                x_mean[i] = T.rsqrt(x_sum[i] / float(head_dim) + eps)

            # Normalise (no weight scaling)
            for i, j in T.Parallel(block, head_dim):
                x_frag[i, j] = T.cast(x_frag[i, j], "float32") * x_mean[i]

            T.copy(x_frag, shared)
            T.copy(shared, y[bx, by * block:(by + 1) * block, bz, :])

    return kernel


@tilelang.jit(out_idx=[2])
def rms_norm_qk_bwd(num_head, head_dim, block, threads, eps, dtype):
    """TileLang RMS norm backward for (B, S, H, D) layout (no weight).

    Single pass — grid over ``(batch, seq_blocks, head)``::

        1. load x, dy for the block
        2. compute per-row r = rsqrt(mean(x^2) + eps)
        3. compute dot = sum(dy * x, dim=head_dim)
        4. store dx = r * dy - (r^3 / N) * x * dot
    """

    batch_size = T.symbolic("batch_size")
    seq_length = T.symbolic("seq_length")

    @T.prim_func
    def kernel(
        x: T.Tensor[(batch_size, seq_length, num_head, head_dim), dtype],
        dy: T.Tensor[(batch_size, seq_length, num_head, head_dim), dtype],
        dx: T.Tensor[(batch_size, seq_length, num_head, head_dim), dtype],
    ):
        with T.Kernel(batch_size, T.ceildiv(seq_length, block), num_head,
                      threads=threads) as (bx, by, bz):
            x_shared = T.alloc_shared((block, head_dim), dtype)
            dy_shared = T.alloc_shared((block, head_dim), dtype)

            x_frag = T.alloc_fragment((block, head_dim), dtype)
            dy_frag = T.alloc_fragment((block, head_dim), dtype)
            xx_frag = T.alloc_fragment((block, head_dim), "float32")
            dot_frag = T.alloc_fragment((block, head_dim), "float32")

            x_sum = T.alloc_fragment((block,), "float32")
            dot_sum = T.alloc_fragment((block,), "float32")
            r_local = T.alloc_fragment((block,), "float32")

            T.copy(x[bx, by * block:(by + 1) * block, bz, :], x_shared)
            T.copy(dy[bx, by * block:(by + 1) * block, bz, :], dy_shared)
            T.copy(x_shared, x_frag)
            T.copy(dy_shared, dy_frag)

            # r = rsqrt(mean(x^2) + eps)
            for i, j in T.Parallel(block, head_dim):
                xx_frag[i, j] = T.cast(x_frag[i, j], "float32") * T.cast(
                    x_frag[i, j], "float32")
            T.reduce_sum(xx_frag, x_sum, dim=1)
            for i in T.Parallel(block):
                r_local[i] = T.rsqrt(x_sum[i] / float(head_dim) + eps)

            # dot = sum(dy * x)
            for i, j in T.Parallel(block, head_dim):
                dot_frag[i, j] = T.cast(dy_frag[i, j], "float32") * T.cast(
                    x_frag[i, j], "float32")
            T.reduce_sum(dot_frag, dot_sum, dim=1)

            # dx = r * dy - (r^3 / N) * x * dot
            inv_n = 1.0 / float(head_dim)
            for i, j in T.Parallel(block, head_dim):
                r3 = r_local[i] * r_local[i] * r_local[i]
                dx_val = (r_local[i] * T.cast(dy_frag[i, j], "float32")
                          - r3 * inv_n * T.cast(x_frag[i, j], "float32") * dot_sum[i])
                x_frag[i, j] = T.cast(dx_val, dtype)

            T.copy(x_frag, x_shared)
            T.copy(x_shared, dx[bx, by * block:(by + 1) * block, bz, :])

    return kernel
