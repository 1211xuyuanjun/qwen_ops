"""TileLang RMS norm + residual + WEIGHT fused kernel (copy of rms_norm.py).

Experimental copy that additionally folds the learned scale ``weight`` into
the fused residual kernels, eliminating the separate ``weight * normed``
elementwise mul (fwd) and its backward muls.

Forward::

    h = x + residual
    normed = h * rsqrt(mean(h^2, dim=-1) + eps)
    y = weight * normed

Backward (``wdy = weight * dy``)::

    r  = rsqrt(mean(h^2) + eps)
    dx_i = r * wdy_i - (r^3 / N) * h_i * sum_j(wdy_j * h_j) + dh_out_i
    dweight_j = sum_rows(dy_j * h_j * r)      (atomicAdd into fp32 buffer)
"""

import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[3, 4])
def rms_norm_w_residual_fwd(batch_size, seq_length, hidden_size, block, threads, eps, dtype):
    """Fused residual-add + RMS norm + weight scale forward, (B, S, D).

    batch_size/seq_length are compile-time constants (static shapes): this
    cuts FFI per-call shape binding (~29x CPU submit) and lets the compiler
    drop boundary predication (~3.7x GPU exec).
    """

    @T.prim_func
    def kernel(
        x: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
        residual: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
        weight: T.Tensor[(hidden_size,), dtype],
        y: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
        h: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
    ):
        with T.Kernel(batch_size, T.ceildiv(seq_length, block),
                      threads=threads) as (bx, by):
            x_sh = T.alloc_shared((block, hidden_size), dtype)
            res_sh = T.alloc_shared((block, hidden_size), dtype)
            w_sh = T.alloc_shared((hidden_size,), dtype)
            x_frag = T.alloc_fragment((block, hidden_size), dtype)
            res_frag = T.alloc_fragment((block, hidden_size), dtype)
            hh_frag = T.alloc_fragment((block, hidden_size), "float32")
            h_sum = T.alloc_fragment((block,), "float32")
            r_local = T.alloc_fragment((block,), "float32")

            T.copy(x[bx, by * block:(by + 1) * block, :], x_sh)
            T.copy(residual[bx, by * block:(by + 1) * block, :], res_sh)
            T.copy(weight, w_sh)
            T.copy(x_sh, x_frag)
            T.copy(res_sh, res_frag)

            # h = x + residual (fp32 add, stored back in dtype)
            for i, j in T.Parallel(block, hidden_size):
                x_frag[i, j] = T.cast(
                    T.cast(x_frag[i, j], "float32")
                    + T.cast(res_frag[i, j], "float32"), dtype)

            # write the updated residual stream (straight from registers)
            T.copy(x_frag, h[bx, by * block:(by + 1) * block, :])

            # r = rsqrt(mean(h^2) + eps)
            for i, j in T.Parallel(block, hidden_size):
                hh_frag[i, j] = T.cast(x_frag[i, j], "float32") * T.cast(
                    x_frag[i, j], "float32")
            T.reduce_sum(hh_frag, h_sum, dim=1)
            for i in T.Parallel(block):
                r_local[i] = T.rsqrt(h_sum[i] / float(hidden_size) + eps)

            # y = weight * r * h   (weight fused — no separate mul kernel)
            for i, j in T.Parallel(block, hidden_size):
                x_frag[i, j] = T.cast(
                    T.cast(x_frag[i, j], "float32") * r_local[i]
                    * T.cast(w_sh[j], "float32"), dtype)

            T.copy(x_frag, res_sh)
            T.copy(res_sh, y[bx, by * block:(by + 1) * block, :])

    return kernel


@tilelang.jit(out_idx=[4])
def rms_norm_w_residual_bwd(batch_size, seq_length, hidden_size, block, threads, eps, dtype):
    """Fused backward: dx (+ dh_out) and dweight (atomicAdd, fp32).

    ``dw`` must be a zero-initialised fp32 tensor of shape (hidden_size,).
    batch_size/seq_length are compile-time constants (static shapes).
    """

    @T.prim_func
    def kernel(
        h: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
        dy: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
        dh_out: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
        weight: T.Tensor[(hidden_size,), dtype],
        dx: T.Tensor[(batch_size, seq_length, hidden_size), dtype],
        dw: T.Tensor[(hidden_size,), "float32"],
    ):
        with T.Kernel(batch_size, T.ceildiv(seq_length, block),
                      threads=threads) as (bx, by):
            h_sh = T.alloc_shared((block, hidden_size), dtype)
            dy_sh = T.alloc_shared((block, hidden_size), dtype)
            w_sh = T.alloc_shared((hidden_size,), dtype)
            h_frag = T.alloc_fragment((block, hidden_size), dtype)
            dy_frag = T.alloc_fragment((block, hidden_size), dtype)
            dho_frag = T.alloc_fragment((block, hidden_size), dtype)
            wdy_frag = T.alloc_fragment((block, hidden_size), "float32")
            hh_frag = T.alloc_fragment((block, hidden_size), "float32")
            dot_frag = T.alloc_fragment((block, hidden_size), "float32")
            dw_frag = T.alloc_fragment((block, hidden_size), "float32")
            dw_col = T.alloc_fragment((hidden_size,), "float32")
            h_sum = T.alloc_fragment((block,), "float32")
            dot_sum = T.alloc_fragment((block,), "float32")
            r_local = T.alloc_fragment((block,), "float32")

            T.copy(h[bx, by * block:(by + 1) * block, :], h_sh)
            T.copy(dy[bx, by * block:(by + 1) * block, :], dy_sh)
            T.copy(weight, w_sh)
            # dh_out goes straight to registers to stay within shared memory
            T.copy(dh_out[bx, by * block:(by + 1) * block, :], dho_frag)
            T.copy(h_sh, h_frag)
            T.copy(dy_sh, dy_frag)

            # r = rsqrt(mean(h^2) + eps)
            for i, j in T.Parallel(block, hidden_size):
                hh_frag[i, j] = T.cast(h_frag[i, j], "float32") * T.cast(
                    h_frag[i, j], "float32")
            T.reduce_sum(hh_frag, h_sum, dim=1)
            for i in T.Parallel(block):
                r_local[i] = T.rsqrt(h_sum[i] / float(hidden_size) + eps)

            # wdy = weight * dy;  dot = sum(wdy * h)
            for i, j in T.Parallel(block, hidden_size):
                wdy_frag[i, j] = T.cast(w_sh[j], "float32") * T.cast(
                    dy_frag[i, j], "float32")
            for i, j in T.Parallel(block, hidden_size):
                dot_frag[i, j] = wdy_frag[i, j] * T.cast(h_frag[i, j], "float32")
            T.reduce_sum(dot_frag, dot_sum, dim=1)

            # dweight partial: sum over rows of dy * normed = dy * h * r
            for i, j in T.Parallel(block, hidden_size):
                dw_frag[i, j] = (T.cast(dy_frag[i, j], "float32")
                                 * T.cast(h_frag[i, j], "float32") * r_local[i])
            T.reduce_sum(dw_frag, dw_col, dim=0)
            for j in T.Parallel(hidden_size):
                T.atomic_add(dw[j], dw_col[j])

            # dx_i = r * wdy_i - (r^3 / N) * h_i * dot + dh_out_i
            inv_n = 1.0 / float(hidden_size)
            for i, j in T.Parallel(block, hidden_size):
                r3 = r_local[i] * r_local[i] * r_local[i]
                dx_val = (r_local[i] * wdy_frag[i, j]
                          - r3 * inv_n * T.cast(h_frag[i, j], "float32") * dot_sum[i]
                          + T.cast(dho_frag[i, j], "float32"))
                h_frag[i, j] = T.cast(dx_val, dtype)

            T.copy(h_frag, h_sh)
            T.copy(h_sh, dx[bx, by * block:(by + 1) * block, :])

    return kernel


# ── Reference implementations (PyTorch) ─────────────────────────────────────


def ref_w_residual_forward(x, residual, weight, eps=1e-6):
    """PyTorch reference for fused residual + RMS norm + weight."""
    h = x + residual
    y = weight * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps))
    return y, h


def ref_w_residual_backward(x, residual, weight, dy, dh_out=None, eps=1e-6):
    """Reference backward. Returns (dx, dweight); dx == dresidual."""
    x_ref = x.detach().clone().requires_grad_(True)
    res_ref = residual.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    h = x_ref + res_ref
    y = w_ref * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps))
    if dh_out is None:
        y.backward(dy)
    else:
        torch.autograd.backward([y, h], [dy, dh_out])
    return x_ref.grad, w_ref.grad
