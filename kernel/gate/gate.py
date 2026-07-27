"""TileLang fused sigmoid-gate kernel: y = out * sigmoid(gate).

Used by the attention output gating in model_tilelang.py::

    attn_output = attn_output * torch.sigmoid(gate)

Forward (single pass, 3 tensor sweeps instead of 5)::

    y = out * sigmoid(gate)

Backward (single kernel, sigmoid recomputed in-register)::

    s = sigmoid(gate)
    d_out  = dy * s
    d_gate = dy * out * s * (1 - s)

Operates on flattened 2-D views ``(rows, hidden)`` of (B, S, N) tensors.
"""

import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[2])
def sigmoid_gate_fwd(rows, hidden_size, block, threads, dtype):
    """y = out * sigmoid(gate) on (rows, hidden) layout. rows is static."""

    @T.prim_func
    def kernel(
        out: T.Tensor[(rows, hidden_size), dtype],
        gate: T.Tensor[(rows, hidden_size), dtype],
        y: T.Tensor[(rows, hidden_size), dtype],
    ):
        with T.Kernel(T.ceildiv(rows, block), threads=threads) as bx:
            out_frag = T.alloc_fragment((block, hidden_size), dtype)
            gate_frag = T.alloc_fragment((block, hidden_size), dtype)

            T.copy(out[bx * block:(bx + 1) * block, :], out_frag)
            T.copy(gate[bx * block:(bx + 1) * block, :], gate_frag)

            for i, j in T.Parallel(block, hidden_size):
                s = T.sigmoid(T.cast(gate_frag[i, j], "float32"))
                out_frag[i, j] = T.cast(
                    T.cast(out_frag[i, j], "float32") * s, dtype)

            T.copy(out_frag, y[bx * block:(bx + 1) * block, :])

    return kernel


@tilelang.jit(out_idx=[3, 4])
def sigmoid_gate_bwd(rows, hidden_size, block, threads, dtype):
    """d_out = dy*s; d_gate = dy*out*s*(1-s) with s = sigmoid(gate). rows is static."""

    @T.prim_func
    def kernel(
        out: T.Tensor[(rows, hidden_size), dtype],
        gate: T.Tensor[(rows, hidden_size), dtype],
        dy: T.Tensor[(rows, hidden_size), dtype],
        d_out: T.Tensor[(rows, hidden_size), dtype],
        d_gate: T.Tensor[(rows, hidden_size), dtype],
    ):
        with T.Kernel(T.ceildiv(rows, block), threads=threads) as bx:
            out_frag = T.alloc_fragment((block, hidden_size), dtype)
            gate_frag = T.alloc_fragment((block, hidden_size), dtype)
            dy_frag = T.alloc_fragment((block, hidden_size), dtype)

            T.copy(out[bx * block:(bx + 1) * block, :], out_frag)
            T.copy(gate[bx * block:(bx + 1) * block, :], gate_frag)
            T.copy(dy[bx * block:(bx + 1) * block, :], dy_frag)

            for i, j in T.Parallel(block, hidden_size):
                s = T.sigmoid(T.cast(gate_frag[i, j], "float32"))
                dy_f = T.cast(dy_frag[i, j], "float32")
                out_f = T.cast(out_frag[i, j], "float32")
                # overwrite fragments with the two grads
                gate_frag[i, j] = T.cast(dy_f * out_f * s * (1.0 - s), dtype)
                out_frag[i, j] = T.cast(dy_f * s, dtype)

            T.copy(out_frag, d_out[bx * block:(bx + 1) * block, :])
            T.copy(gate_frag, d_gate[bx * block:(bx + 1) * block, :])

    return kernel


# ── Reference implementations (PyTorch) ─────────────────────────────────────


def ref_gate_forward(out, gate):
    return out * torch.sigmoid(gate)


def ref_gate_backward(out, gate, dy):
    o = out.detach().clone().requires_grad_(True)
    g = gate.detach().clone().requires_grad_(True)
    (o * torch.sigmoid(g)).backward(dy)
    return o.grad, g.grad
