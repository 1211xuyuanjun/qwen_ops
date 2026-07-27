"""TileLang RMS norm kernel for input/post norms with (B, S, D) layout (no weight).

Forward::

    y = x * rsqrt(mean(x^2, dim=-1) + eps)

Backward (analytic gradient)::

    r = rsqrt(mean(x^2) + eps)
    dx_i = r * dy_i - (r^3 / N) * x_i * sum_j(dy_j * x_j)

Both kernels follow the same ``@T.prim_func`` style as :mod:`rms_norm_1.py`
but without the ``num_head`` dimension (3-D layout instead of 4-D).
"""

import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[1])
def rms_norm_fwd(batch_size, seq_length, hidden_size, block, threads, eps, dtype):
    """TileLang RMS norm forward for (B, S, D) layout (no weight).

    batch_size/seq_length are compile-time constants (static shapes).
    """

    @T.prim_func
    def kernel(
        x: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
        y: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
    ):
        with T.Kernel(batch_size, T.ceildiv(seq_length, block),
                      threads=threads) as (bx, by):
            x_sh = T.alloc_shared((block, hidden_size), dtype)
            x_frag = T.alloc_fragment((block, hidden_size), dtype)
            xx_frag = T.alloc_fragment((block, hidden_size), "float32")
            x_sum = T.alloc_fragment((block,), "float32")
            r_local = T.alloc_fragment((block,), "float32")

            T.copy(x[bx, by * block:(by + 1) * block, :], x_sh)
            T.copy(x_sh, x_frag)

            # r = rsqrt(mean(x^2) + eps)
            for i, j in T.Parallel(block, hidden_size):
                xx_frag[i, j] = T.cast(x_frag[i, j], "float32") * T.cast(
                    x_frag[i, j], "float32")
            T.reduce_sum(xx_frag, x_sum, dim=1)
            for i in T.Parallel(block):
                r_local[i] = T.rsqrt(x_sum[i] / float(hidden_size) + eps)

            # y = r * x
            for i, j in T.Parallel(block, hidden_size):
                x_frag[i, j] = T.cast(x_frag[i, j], "float32") * r_local[i]

            T.copy(x_frag, x_sh)
            T.copy(x_sh, y[bx, by * block:(by + 1) * block, :])

    return kernel


@tilelang.jit(out_idx=[2])
def rms_norm_bwd(batch_size, seq_length, hidden_size, block, threads, eps, dtype):
    """TileLang RMS norm backward for (B, S, D) layout (no weight).

    Single pass — grid over ``(batch, seq_blocks)``::

        1. load x, dy for the block
        2. compute per-row r = rsqrt(mean(x^2) + eps)
        3. compute dot = sum(dy * x, dim=hidden_size)
        4. store dx = r * dy - (r^3 / N) * x * dot
    """
    @T.prim_func
    def kernel(
        x: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
        dy: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
        dx: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
    ):
        with T.Kernel(batch_size, T.ceildiv(seq_length, block),
                      threads=threads) as (bx, by):
            x_sh = T.alloc_shared((block, hidden_size), dtype)
            dy_sh = T.alloc_shared((block, hidden_size), dtype)
            x_frag = T.alloc_fragment((block, hidden_size), dtype)
            dy_frag = T.alloc_fragment((block, hidden_size), dtype)
            xx_frag = T.alloc_fragment((block, hidden_size), "float32")
            dot_frag = T.alloc_fragment((block, hidden_size), "float32")
            x_sum = T.alloc_fragment((block,), "float32")
            dot_sum = T.alloc_fragment((block,), "float32")
            r_local = T.alloc_fragment((block,), "float32")

            T.copy(x[bx, by * block:(by + 1) * block, :], x_sh)
            T.copy(dy[bx, by * block:(by + 1) * block, :], dy_sh)
            T.copy(x_sh, x_frag)
            T.copy(dy_sh, dy_frag)

            # r = rsqrt(mean(x^2) + eps)
            for i, j in T.Parallel(block, hidden_size):
                xx_frag[i, j] = T.cast(x_frag[i, j], "float32") * T.cast(
                    x_frag[i, j], "float32")
            T.reduce_sum(xx_frag, x_sum, dim=1)
            for i in T.Parallel(block):
                r_local[i] = T.rsqrt(x_sum[i] / float(hidden_size) + eps)

            # dot = sum(dy * x)
            for i, j in T.Parallel(block, hidden_size):
                dot_frag[i, j] = T.cast(dy_frag[i, j], "float32") * T.cast(
                    x_frag[i, j], "float32")
            T.reduce_sum(dot_frag, dot_sum, dim=1)

            # dx_i = r * dy_i - (r^3 / N) * x_i * dot
            inv_n = 1.0 / float(hidden_size)
            for i, j in T.Parallel(block, hidden_size):
                r3 = r_local[i] * r_local[i] * r_local[i]
                dx_val = (r_local[i] * T.cast(dy_frag[i, j], "float32")
                          - r3 * inv_n * T.cast(x_frag[i, j], "float32") * dot_sum[i])
                x_frag[i, j] = T.cast(dx_val, dtype)

            T.copy(x_frag, x_sh)
            T.copy(x_sh, dx[bx, by * block:(by + 1) * block, :])

    return kernel


# ── Reference implementations (PyTorch) ─────────────────────────────────────


def ref_forward(x, eps=1e-6):
    """PyTorch reference for RMS norm (no weight)."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def ref_backward(x, dy, eps=1e-6):
    """PyTorch reference backward for RMS norm (no weight)."""
    x_ref = x.detach().clone().requires_grad_(True)
    y = x_ref * torch.rsqrt(x_ref.pow(2).mean(-1, keepdim=True) + eps)
    y.backward(dy)
    return x_ref.grad
