"""TileLang fused SwiGLU kernels (forward + backward).

Forward::

    gate = x @ w_gate^T          (M×H → M×I)
    up   = x @ w_up^T            (M×H → M×I)
    h    = silu(gate) * up        (elementwise)

Backward (given dh from downstream)::

    d_gate = dh * up * silu'(gate)   (elementwise kernel)
    d_up   = dh * silu(gate)          (elementwise kernel)
    dx     = d_gate @ w_gate + d_up @ w_up   (cuBLAS, done by caller)

The caller handles ``down_proj``, ``dx``, and weight gradients via cuBLAS.
"""

import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[3, 4, 5])
def swiglu_fwd(M, head_dim, inter_dim, block_m, block_n, block_k, dtype_name, num_stages):
    """Fused gate_proj + up_proj + SiLU gate (single kernel). M is static.

    Outputs::

        gate ─ pre-activation (M, I)         [saved for backward]
        up   ─ pre-multiply  (M, I)         [saved for backward]
        h    ─ silu(gate) * up (M, I)        [fed to down_proj]
    """
    scale = 1.44269504  # 1 / ln(2)
    dtype = T.bfloat16 if dtype_name == "bfloat16" else T.float16

    @T.prim_func
    def kernel(
        x: T.Tensor([M, head_dim], dtype),
        w_gate: T.Tensor([inter_dim, head_dim], dtype),
        w_up: T.Tensor([inter_dim, head_dim], dtype),
        gate_out: T.Tensor([M, inter_dim], dtype),
        up_out: T.Tensor([M, inter_dim], dtype),
        h: T.Tensor([M, inter_dim], dtype),
    ):
        with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(inter_dim, block_n)) as (bx, by):
            x_sh = T.alloc_shared([block_m, block_k], dtype)
            wg_sh = T.alloc_shared([block_n, block_k], dtype)
            wu_sh = T.alloc_shared([block_n, block_k], dtype)

            gate_loc = T.alloc_fragment([block_m, block_n], T.float32)
            up_loc = T.alloc_fragment([block_m, block_n], T.float32)

            T.clear(gate_loc)
            T.clear(up_loc)

            for i in T.Pipelined(T.ceildiv(head_dim, block_k), num_stages=num_stages):
                T.copy(x[bx * block_m, i * block_k], x_sh)
                T.copy(w_gate[by * block_n, i * block_k], wg_sh)
                T.copy(w_up[by * block_n, i * block_k], wu_sh)
                T.gemm(x_sh, wg_sh, gate_loc, transpose_B=True)
                T.gemm(x_sh, wu_sh, up_loc, transpose_B=True)

            # Save pre-activation values for backward
            T.copy(gate_loc, gate_out[bx * block_m, by * block_n])
            T.copy(up_loc, up_out[bx * block_m, by * block_n])

            # fused silu(gate) * up
            for i, j in T.Parallel(block_m, block_n):
                g = gate_loc[i, j]
                s = 1.0 / (1.0 + T.exp2(-g * scale))
                up_loc[i, j] = up_loc[i, j] * (g * s)

            T.copy(up_loc, h[bx * block_m, by * block_n])

    return kernel


@tilelang.jit(out_idx=[2])
def silu_mul_fwd(M, inter_dim, block_m, block_n, dtype_name):
    """Elementwise SwiGLU activation: ``h = silu(gate) * up``.

    Used by the hybrid forward path where ``gate``/``up`` are produced by
    cuBLAS GEMMs (``x @ w_gate^T`` / ``x @ w_up^T``); this kernel only fuses
    the SiLU-gate epilogue. M is static.
    """
    scale = 1.44269504  # 1 / ln(2)
    dtype = T.bfloat16 if dtype_name == "bfloat16" else T.float16

    @T.prim_func
    def kernel(
        gate: T.Tensor([M, inter_dim], dtype),
        up: T.Tensor([M, inter_dim], dtype),
        h: T.Tensor([M, inter_dim], dtype),
    ):
        with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(inter_dim, block_n)) as (bx, by):
            g_frag = T.alloc_fragment([block_m, block_n], T.float32)
            u_frag = T.alloc_fragment([block_m, block_n], T.float32)
            T.copy(gate[bx * block_m, by * block_n], g_frag)
            T.copy(up[bx * block_m, by * block_n], u_frag)
            for i, j in T.Parallel(block_m, block_n):
                g = g_frag[i, j]
                s = 1.0 / (1.0 + T.exp2(-g * scale))
                u_frag[i, j] = u_frag[i, j] * (g * s)
            T.copy(u_frag, h[bx * block_m, by * block_n])

    return kernel


@tilelang.jit(out_idx=[3, 4])
def swiglu_bwd(M, inter_dim, block_m, block_n, dtype_name):
    """Elementwise SwiGLU backward kernel. M is static.

    Given dh (gradient of h from downstream), computes::

        d_gate = dh * up * (sigma + gate * sigma * (1 - sigma))
        d_up   = dh * gate * sigma

    The caller computes ``dx = d_gate @ w_gate + d_up @ w_up`` via cuBLAS.
    """
    scale = 1.44269504  # 1 / ln(2)
    dtype = T.bfloat16 if dtype_name == "bfloat16" else T.float16

    @T.prim_func
    def kernel(
        dh: T.Tensor([M, inter_dim], dtype),
        gate: T.Tensor([M, inter_dim], dtype),
        up: T.Tensor([M, inter_dim], dtype),
        d_gate: T.Tensor([M, inter_dim], dtype),
        d_up: T.Tensor([M, inter_dim], dtype),
    ):
        with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(inter_dim, block_n)) as (bx, by):
            dh_frag = T.alloc_fragment([block_m, block_n], T.float32)
            g_frag = T.alloc_fragment([block_m, block_n], T.float32)
            u_frag = T.alloc_fragment([block_m, block_n], T.float32)

            T.copy(dh[bx * block_m, by * block_n], dh_frag)
            T.copy(gate[bx * block_m, by * block_n], g_frag)
            T.copy(up[bx * block_m, by * block_n], u_frag)

            for i, j in T.Parallel(block_m, block_n):
                g = g_frag[i, j]
                u = u_frag[i, j]
                dh_val = dh_frag[i, j]
                s = 1.0 / (1.0 + T.exp2(-g * scale))
                silu_g = g * s
                # d_gate = dh * up * (sigma + gate * sigma * (1 - sigma))
                g_frag[i, j] = dh_val * u * (s + silu_g * (1.0 - s))
                # d_up = dh * silu(gate)
                u_frag[i, j] = dh_val * silu_g

            T.copy(g_frag, d_gate[bx * block_m, by * block_n])
            T.copy(u_frag, d_up[bx * block_m, by * block_n])

    return kernel

