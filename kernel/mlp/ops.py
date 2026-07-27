"""Autograd op wrapper: fused SwiGLU (gate_proj + up_proj + SiLU activation).

Computes only::

    h = silu(x @ w_gate^T) * (x @ w_up^T)

The caller handles ``down_proj`` externally via PyTorch.

TileLang kernels:
  - Forward: SiLU-gate epilogue (silu(gate) * up) after cuBLAS GEMMs
  - Backward: elementwise SiLU grad (single kernel)

cuBLAS (via torch.mm):
  - Forward gate = x @ w_gate^T, up = x @ w_up^T
  - Backward dx = d_gate @ w_gate + d_up @ w_up
  - Backward dw_gate = d_gate^T @ x, dw_up = d_up^T @ x
"""

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F

from mlp import (
    swiglu_fwd as _swiglu_fwd_kernel,
    swiglu_bwd as _swiglu_bwd_kernel,
    silu_mul_fwd as _silu_mul_fwd_kernel,
)

__all__ = ["SwiGLUFunction", "TileQwen3MLP", "swiglu_op"]

# ── Tunable kernel parameters ─────────────────────────────────────────────
_BLOCK_M = 64
_BLOCK_N = 64
_BLOCK_K = 32
_NUM_STAGES = 2


def _dtype_str(dtype: torch.dtype) -> str:
    return "bfloat16" if dtype == torch.bfloat16 else "float16"


@functools.lru_cache(maxsize=32)
def _compile_fwd(M: int, head_dim: int, inter_dim: int, dtype_name: str):
    return _swiglu_fwd_kernel.compile(
        M=M, head_dim=head_dim, inter_dim=inter_dim,
        block_m=_BLOCK_M, block_n=_BLOCK_N, block_k=_BLOCK_K,
        dtype_name=dtype_name, num_stages=_NUM_STAGES,
    )


@functools.lru_cache(maxsize=32)
def _compile_bwd(M: int, inter_dim: int, dtype_name: str):
    return _swiglu_bwd_kernel.compile(
        M=M, inter_dim=inter_dim, block_m=_BLOCK_M, block_n=_BLOCK_N,
        dtype_name=dtype_name,
    )


@functools.lru_cache(maxsize=32)
def _compile_silu_mul(M: int, inter_dim: int, dtype_name: str):
    return _silu_mul_fwd_kernel.compile(
        M=M, inter_dim=inter_dim, block_m=_BLOCK_M, block_n=_BLOCK_N,
        dtype_name=dtype_name,
    )


# ── Autograd Function ─────────────────────────────────────────────────────

class SwiGLUFunction(torch.autograd.Function):
    """Fused SwiGLU: h = silu(x @ w_gate^T) * (x @ w_up^T).

    Forward:  TileLang dual-GEMM kernel (gate+up+silu fused)
    Backward: TileLang elementwise kernel (d_gate, d_up) + cuBLAS (dx, dw)
    """

    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(ctx, x, w_gate, w_up):
        orig_shape = x.shape  # (..., H)
        h_dim = orig_shape[-1]
        x2d = x.reshape(-1, h_dim)

        # Under autocast, weights may be fp32 while x is bf16 — cast to match
        compute_dtype = x2d.dtype
        w_gate = w_gate.to(compute_dtype)
        w_up = w_up.to(compute_dtype)

        M, H = x2d.shape
        I = w_gate.shape[0]
        dn = _dtype_str(x2d.dtype)

        # Hybrid forward: cuBLAS GEMMs (gate/up) + TileLang SiLU-gate epilogue.
        # The fused dual-GEMM kernel is bandwidth-bound (writes gate/up/h = 3
        # full (M, I) tensors); cuBLAS is faster for the projections and we
        # only fuse the cheap elementwise activation.
        gate = x2d @ w_gate.t()          # cuBLAS (M, I)
        up = x2d @ w_up.t()              # cuBLAS (M, I)
        h = _compile_silu_mul(M, I, dn)(gate, up)

        ctx.save_for_backward(x2d, w_gate, w_up, gate, up)
        ctx.orig_shape = orig_shape
        # h shape: (M, I) → reshape to (..., I)
        out_shape = orig_shape[:-1] + (I,)
        return h.reshape(out_shape)

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, dh):
        x2d, w_gate, w_up, gate, up = ctx.saved_tensors
        M, H = x2d.shape
        I = w_gate.shape[0]
        dn = _dtype_str(dh.dtype)

        dh2d = dh.reshape(-1, I).contiguous()

        # Elementwise backward: (dh, gate, up) → (d_gate, d_up)
        bwd_kernel = _compile_bwd(M, I, dn)
        d_gate, d_up = bwd_kernel(dh2d, gate, up)

        # dx = d_gate @ w_gate + d_up @ w_up  (cuBLAS)
        dx = torch.mm(d_gate, w_gate) + torch.mm(d_up, w_up)

        # Weight gradients (cuBLAS)
        dw_gate = d_gate.t() @ x2d  # (I, H)
        dw_up = d_up.t() @ x2d      # (I, H)

        return dx.reshape(ctx.orig_shape), dw_gate, dw_up


# ── Public API ────────────────────────────────────────────────────────────

def swiglu_op(x, w_gate, w_up):
    """Fused SwiGLU: ``silu(x @ w_gate^T) * (x @ w_up^T)``.

    Args:
        x: Input tensor (..., H).
        w_gate: Gate weight (I, H).
        w_up: Up weight (I, H).

    Returns:
        h: Tensor (..., I).
    """
    return SwiGLUFunction.apply(x, w_gate, w_up)


class TileQwen3MLP(nn.Module):
    """TileLang-backed SwiGLU MLP.

    Fused kernel for gate+up+silu, PyTorch for down_proj.
    """

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = swiglu_op(x, self.gate_proj.weight, self.up_proj.weight)
        return self.down_proj(h)
