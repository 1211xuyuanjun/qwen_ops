"""Fused QK RMS Norm + RoPE kernel (forward + backward).

Fuses the following into a single kernel launch:
    1. RMS normalisation over head_dim: n = x * rsqrt(mean(x^2) + eps)
    2. Weight scaling: h = n * weight
    3. Rotary position embedding:
        y[:half]  = h[:half] * cos - h[half:] * sin
        y[half:]  = h[half:] * cos + h[:half] * sin

Input layout: x (B, S, H, D), weight (D,), cos/sin (B, S, D//2)
Output: y (B, S, H, D)

The kernel loads x as two halves (avoiding TileLang's single-pattern-per-buffer
constraint), computes RMS norm over the full head_dim via two partial sums,
then applies weight + RoPE in one fused pass.
"""

import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[4])
def qk_norm_rope_fwd(batch_size, seq_length, num_head, head_dim, block, threads, eps, dtype):
    """Fused QK RMS Norm + weight + RoPE forward.

    batch_size/seq_length are compile-time constants (static shapes).
    """

    half = head_dim // 2

    @T.prim_func
    def kernel(
        x: T.Tensor[(batch_size, seq_length, num_head, head_dim), dtype],
        weight: T.Tensor[(head_dim,), dtype],
        cos: T.Tensor[(batch_size, seq_length, half), dtype],
        sin: T.Tensor[(batch_size, seq_length, half), dtype],
        y: T.Tensor[(batch_size, seq_length, num_head, head_dim), dtype],
    ):
        with T.Kernel(batch_size, T.ceildiv(seq_length, block), num_head,
                      threads=threads) as (bx, by, bz):
            # ── Fragment buffers (split into two halves) ──
            x_lo = T.alloc_fragment((block, half), dtype)
            x_hi = T.alloc_fragment((block, half), dtype)
            xf_lo = T.alloc_fragment((block, half), "float32")
            xf_hi = T.alloc_fragment((block, half), "float32")
            xx_lo = T.alloc_fragment((block, half), "float32")
            xx_hi = T.alloc_fragment((block, half), "float32")
            sum_lo = T.alloc_fragment((block,), "float32")
            sum_hi = T.alloc_fragment((block,), "float32")
            r_frag = T.alloc_fragment((block,), "float32")
            w_lo = T.alloc_fragment((half,), "float32")
            w_hi = T.alloc_fragment((half,), "float32")
            cos_frag = T.alloc_fragment((block, half), "float32")
            sin_frag = T.alloc_fragment((block, half), "float32")
            y_lo = T.alloc_fragment((block, half), dtype)
            y_hi = T.alloc_fragment((block, half), dtype)

            # ── Load x in two halves (global → fragment) ──
            T.copy(x[bx, by * block:(by + 1) * block, bz, :half], x_lo)
            T.copy(x[bx, by * block:(by + 1) * block, bz, half:], x_hi)

            # Cast to float32
            for i, j in T.Parallel(block, half):
                xf_lo[i, j] = T.cast(x_lo[i, j], "float32")
            for i, j in T.Parallel(block, half):
                xf_hi[i, j] = T.cast(x_hi[i, j], "float32")

            # ── Load weight halves ──
            for j in T.Parallel(half):
                w_lo[j] = T.cast(weight[j], "float32")
            for j in T.Parallel(half):
                w_hi[j] = T.cast(weight[j + half], "float32")

            # ── Load cos/sin ──
            for i, j in T.Parallel(block, half):
                cos_frag[i, j] = T.cast(cos[bx, by * block + i, j], "float32")
            for i, j in T.Parallel(block, half):
                sin_frag[i, j] = T.cast(sin[bx, by * block + i, j], "float32")

            # ── Step 1: RMS norm — x^2 partial sums → rsqrt ──
            for i, j in T.Parallel(block, half):
                xx_lo[i, j] = xf_lo[i, j] * xf_lo[i, j]
            for i, j in T.Parallel(block, half):
                xx_hi[i, j] = xf_hi[i, j] * xf_hi[i, j]
            T.reduce_sum(xx_lo, sum_lo, dim=1)
            T.reduce_sum(xx_hi, sum_hi, dim=1)
            for i in T.Parallel(block):
                r_frag[i] = T.rsqrt((sum_lo[i] + sum_hi[i]) / float(head_dim) + eps)

            # ── Step 2+3: Normalize + weight + RoPE (fused) ──
            for i, j in T.Parallel(block, half):
                h0 = xf_lo[i, j] * r_frag[i] * w_lo[j]
                h1 = xf_hi[i, j] * r_frag[i] * w_hi[j]
                c = cos_frag[i, j]
                s = sin_frag[i, j]
                y_lo[i, j] = T.cast(h0 * c - h1 * s, dtype)
                y_hi[i, j] = T.cast(h1 * c + h0 * s, dtype)

            # ── Store output ──
            T.copy(y_lo, y[bx, by * block:(by + 1) * block, bz, :half])
            T.copy(y_hi, y[bx, by * block:(by + 1) * block, bz, half:])

    return kernel


@tilelang.jit(out_idx=[5])
def qk_norm_rope_bwd(batch_size, seq_length, num_head, head_dim, block, threads, eps, dtype):
    """Fused backward: given dy, x, weight, cos, sin → dx (and dw via atomicAdd).

    Steps:
        1. Un-rotate dy → dh
        2. Remove weight: dn = dh * w
        3. RMS norm backward: dx = r*dn - (r^3/D)*x*dot(dn, x)
        4. dw partial: dw_j += sum_rows(dh_j * normed_j), normed = x * r
           (accumulated into a zero-initialised fp32 buffer via atomicAdd)

    ``dw`` must be a zero-initialised fp32 tensor of shape (head_dim,).
    batch_size/seq_length are compile-time constants (static shapes).
    """

    half = head_dim // 2

    @T.prim_func
    def kernel(
        dy: T.Tensor[(batch_size, seq_length, num_head, head_dim), dtype],
        x: T.Tensor[(batch_size, seq_length, num_head, head_dim), dtype],
        weight: T.Tensor[(head_dim,), dtype],
        cos: T.Tensor[(batch_size, seq_length, half), dtype],
        sin: T.Tensor[(batch_size, seq_length, half), dtype],
        dx: T.Tensor[(batch_size, seq_length, num_head, head_dim), dtype],
        dw: T.Tensor[(head_dim,), "float32"],
    ):
        with T.Kernel(batch_size, T.ceildiv(seq_length, block), num_head,
                      threads=threads) as (bx, by, bz):
            # Load buffers (two halves)
            dy_lo = T.alloc_fragment((block, half), dtype)
            dy_hi = T.alloc_fragment((block, half), dtype)
            x_lo = T.alloc_fragment((block, half), dtype)
            x_hi = T.alloc_fragment((block, half), dtype)
            dyf_lo = T.alloc_fragment((block, half), "float32")
            dyf_hi = T.alloc_fragment((block, half), "float32")
            xf_lo = T.alloc_fragment((block, half), "float32")
            xf_hi = T.alloc_fragment((block, half), "float32")
            dn_lo = T.alloc_fragment((block, half), "float32")
            dn_hi = T.alloc_fragment((block, half), "float32")
            dh_lo = T.alloc_fragment((block, half), "float32")
            dh_hi = T.alloc_fragment((block, half), "float32")
            dot_lo = T.alloc_fragment((block, half), "float32")
            dot_hi = T.alloc_fragment((block, half), "float32")
            xx_lo = T.alloc_fragment((block, half), "float32")
            xx_hi = T.alloc_fragment((block, half), "float32")
            w_lo = T.alloc_fragment((half,), "float32")
            w_hi = T.alloc_fragment((half,), "float32")
            cos_frag = T.alloc_fragment((block, half), "float32")
            sin_frag = T.alloc_fragment((block, half), "float32")
            sum_lo = T.alloc_fragment((block,), "float32")
            sum_hi = T.alloc_fragment((block,), "float32")
            dot_sum_lo = T.alloc_fragment((block,), "float32")
            dot_sum_hi = T.alloc_fragment((block,), "float32")
            r_frag = T.alloc_fragment((block,), "float32")
            dx_lo = T.alloc_fragment((block, half), dtype)
            dx_hi = T.alloc_fragment((block, half), dtype)
            dw_lo = T.alloc_fragment((block, half), "float32")
            dw_hi = T.alloc_fragment((block, half), "float32")
            dw_col_lo = T.alloc_fragment((half,), "float32")
            dw_col_hi = T.alloc_fragment((half,), "float32")

            # Load dy, x in two halves
            T.copy(dy[bx, by * block:(by + 1) * block, bz, :half], dy_lo)
            T.copy(dy[bx, by * block:(by + 1) * block, bz, half:], dy_hi)
            T.copy(x[bx, by * block:(by + 1) * block, bz, :half], x_lo)
            T.copy(x[bx, by * block:(by + 1) * block, bz, half:], x_hi)

            # Cast to float32
            for i, j in T.Parallel(block, half):
                dyf_lo[i, j] = T.cast(dy_lo[i, j], "float32")
            for i, j in T.Parallel(block, half):
                dyf_hi[i, j] = T.cast(dy_hi[i, j], "float32")
            for i, j in T.Parallel(block, half):
                xf_lo[i, j] = T.cast(x_lo[i, j], "float32")
            for i, j in T.Parallel(block, half):
                xf_hi[i, j] = T.cast(x_hi[i, j], "float32")

            # Load weight, cos, sin
            for j in T.Parallel(half):
                w_lo[j] = T.cast(weight[j], "float32")
            for j in T.Parallel(half):
                w_hi[j] = T.cast(weight[j + half], "float32")
            for i, j in T.Parallel(block, half):
                cos_frag[i, j] = T.cast(cos[bx, by * block + i, j], "float32")
            for i, j in T.Parallel(block, half):
                sin_frag[i, j] = T.cast(sin[bx, by * block + i, j], "float32")

            # Step 1: Rope backward — un-rotate dy to get dh, then remove weight
            # dh_lo = cos * dy_lo + sin * dy_hi; dh_hi = cos * dy_hi - sin * dy_lo
            # dn = dh * w
            for i, j in T.Parallel(block, half):
                c = cos_frag[i, j]
                s = sin_frag[i, j]
                dh_lo_val = c * dyf_lo[i, j] + s * dyf_hi[i, j]
                dh_hi_val = c * dyf_hi[i, j] - s * dyf_lo[i, j]
                dh_lo[i, j] = dh_lo_val
                dh_hi[i, j] = dh_hi_val
                dn_lo[i, j] = dh_lo_val * w_lo[j]
                dn_hi[i, j] = dh_hi_val * w_hi[j]

            # Step 2: RMS norm backward
            # r = rsqrt(mean(x^2) + eps)
            for i, j in T.Parallel(block, half):
                xx_lo[i, j] = xf_lo[i, j] * xf_lo[i, j]
            for i, j in T.Parallel(block, half):
                xx_hi[i, j] = xf_hi[i, j] * xf_hi[i, j]
            T.reduce_sum(xx_lo, sum_lo, dim=1)
            T.reduce_sum(xx_hi, sum_hi, dim=1)
            for i in T.Parallel(block):
                r_frag[i] = T.rsqrt((sum_lo[i] + sum_hi[i]) / float(head_dim) + eps)

            # dweight partial: dw_j += sum_rows(dh_j * normed_j), normed = x * r
            # (no weight in normed; dh is the un-rotated dy from step 1)
            for i, j in T.Parallel(block, half):
                dw_lo[i, j] = dh_lo[i, j] * xf_lo[i, j] * r_frag[i]
            for i, j in T.Parallel(block, half):
                dw_hi[i, j] = dh_hi[i, j] * xf_hi[i, j] * r_frag[i]
            T.reduce_sum(dw_lo, dw_col_lo, dim=0)
            T.reduce_sum(dw_hi, dw_col_hi, dim=0)
            for j in T.Parallel(half):
                T.atomic_add(dw[j], dw_col_lo[j])
            for j in T.Parallel(half):
                T.atomic_add(dw[j + half], dw_col_hi[j])

            # dot = sum(dn * x, dim=-1)
            for i, j in T.Parallel(block, half):
                dot_lo[i, j] = dn_lo[i, j] * xf_lo[i, j]
            for i, j in T.Parallel(block, half):
                dot_hi[i, j] = dn_hi[i, j] * xf_hi[i, j]
            T.reduce_sum(dot_lo, dot_sum_lo, dim=1)
            T.reduce_sum(dot_hi, dot_sum_hi, dim=1)

            # dx = r * dn - (r^3 / D) * x * dot
            inv_d = 1.0 / float(head_dim)
            for i, j in T.Parallel(block, half):
                r = r_frag[i]
                r3 = r * r * r
                dot_total = dot_sum_lo[i] + dot_sum_hi[i]
                dx_lo[i, j] = T.cast(
                    r * dn_lo[i, j] - r3 * inv_d * xf_lo[i, j] * dot_total, dtype)
            for i, j in T.Parallel(block, half):
                r = r_frag[i]
                r3 = r * r * r
                dot_total = dot_sum_lo[i] + dot_sum_hi[i]
                dx_hi[i, j] = T.cast(
                    r * dn_hi[i, j] - r3 * inv_d * xf_hi[i, j] * dot_total, dtype)

            # Store
            T.copy(dx_lo, dx[bx, by * block:(by + 1) * block, bz, :half])
            T.copy(dx_hi, dx[bx, by * block:(by + 1) * block, bz, half:])

    return kernel
