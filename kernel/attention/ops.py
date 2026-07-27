"""Autograd op wrapper over the TileLang GQA flash attention kernel.

Wraps ``flashattn_fwd`` + ``flashattn_bwd_atomic_add`` from :mod:`gqa` into a
:class:`torch.autograd.Function` so it can participate in training graphs::

    O = softmax(Q @ K^T / sqrt(D)) @ V

Both forward and backward use TileLang kernels for (B, S, H, D) layout.
"""

import functools

import torch

from gqa import (
    flashattn_fwd as _flashattn_fwd_kernel,
    flashattn_bwd_preprocess as _flashattn_bwd_prep_kernel,
    flashattn_bwd_atomic_add as _flashattn_bwd_kernel,
    flashattn_bwd_split_novarlen as _flashattn_bwd_split_kernel,
)

__all__ = ["GQAFunction", "gqa_attention_op"]

# ── Backward implementation selector ──────────────────────────────────────
# "split": per-group dK/dV (no cross-group atomics) + host reduction.
# "atomic": element-wise fp32 atomicAdd for dQ/dK/dV.
_USE_SPLIT = True

# ── Tunable kernel parameters ─────────────────────────────────────────────
_FWD_BLOCK_M = 128
_FWD_BLOCK_N = 64
_BWD_BLOCK_M = 128
_BWD_BLOCK_N = 32
_BWD_THREADS = 256
_BWD_NUM_STAGES = 1
# Split backward (fp16 shared dK/dV -> smaller smem -> deterministic reduction)
_BWD_SPLIT_BLOCK_M = 128
_BWD_SPLIT_BLOCK_N = 32
_BWD_SPLIT_THREADS = 256
_BWD_SPLIT_NUM_STAGES = 1


def _dtype_str(dtype: torch.dtype) -> str:
    return "bfloat16" if dtype == torch.bfloat16 else "float16"


@functools.lru_cache(maxsize=32)
def _compile_fwd(batch: int, heads: int, seq_len: int, dim: int,
                 is_causal: bool, groups: int, dtype_name: str):
    return _flashattn_fwd_kernel.compile(
        batch=batch, heads=heads, seq_len=seq_len, dim_qk=dim, dim_v=dim,
        is_causal=is_causal, block_M=_FWD_BLOCK_M, block_N=_FWD_BLOCK_N,
        groups=groups, dtype_name=dtype_name,
    )


@functools.lru_cache(maxsize=32)
def _compile_bwd_prep(batch: int, heads: int, seq_len: int, dim: int,
                      dtype_name: str):
    return _flashattn_bwd_prep_kernel.compile(
        batch=batch, heads=heads, seq_len=seq_len, dim_v=dim,
        dtype_name=dtype_name,
    )


@functools.lru_cache(maxsize=32)
def _compile_bwd(batch: int, heads: int, seq_len: int, dim: int,
                 is_causal: bool, groups: int, dtype_name: str):
    return _flashattn_bwd_kernel.compile(
        batch=batch, heads=heads, seq_len=seq_len, dim_qk=dim, dim_v=dim,
        is_causal=is_causal, block_M=_BWD_BLOCK_M, block_N=_BWD_BLOCK_N,
        threads=_BWD_THREADS, num_stages=_BWD_NUM_STAGES, groups=groups,
        dtype_name=dtype_name,
    )


@functools.lru_cache(maxsize=32)
def _compile_bwd_split(batch: int, heads: int, seq_len: int, dim: int,
                       is_causal: bool, groups: int, dtype_name: str):
    return _flashattn_bwd_split_kernel.compile(
        batch=batch, heads=heads, seq_len=seq_len, dim_qk=dim, dim_v=dim,
        is_causal=is_causal, block_M=_BWD_SPLIT_BLOCK_M, block_N=_BWD_SPLIT_BLOCK_N,
        threads=_BWD_SPLIT_THREADS, num_stages=_BWD_SPLIT_NUM_STAGES, groups=groups,
        dtype_name=dtype_name,
    )


class GQAFunction(torch.autograd.Function):
    """Autograd binding for TileLang GQA flash attention (fwd + bwd).

    Both forward and backward use fused TileLang kernels.
    Input tensors use ``(B, S, H, D)`` layout.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool,
        groups: int,
        scaling: float,
    ) -> torch.Tensor:
        # q: (B, S, HQ, D)  k, v: (B, S, HK, D)  HQ = HK * groups
        B, S, HQ, D = q.shape
        HK = k.shape[2]

        dtype_name = _dtype_str(q.dtype)

        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()

        # Forward kernel (returns O + lse for backward)
        fwd_mod = _compile_fwd(B, HQ, S, D, is_causal, groups, dtype_name)
        output, lse = fwd_mod(q_c, k_c, v_c)

        # Save for backward
        ctx.save_for_backward(q_c, k_c, v_c, output, lse)
        ctx.is_causal = is_causal
        ctx.groups = groups
        ctx.dtype_name = dtype_name

        return output

    @staticmethod
    def backward(ctx, dO: torch.Tensor):
        q, k, v, o, lse = ctx.saved_tensors
        B, S, HQ, D = q.shape
        HK = v.shape[2]
        groups = ctx.groups
        dtype_name = ctx.dtype_name

        dO = dO.contiguous()

        # 1. Preprocess: delta = rowsum(O * dO)
        prep_mod = _compile_bwd_prep(B, HQ, S, D, dtype_name)
        delta = prep_mod(o, dO)

        dt = q.dtype

        if _USE_SPLIT:
            # 2a. Split backward: dK/dV written per-group (no cross-group
            #     atomics) then reduced on host; dQ still fp32 atomic accum.
            bwd_kernel = _compile_bwd_split(B, HQ, S, D, ctx.is_causal, groups, dtype_name)
            dq = torch.zeros(B, S, HQ, D, dtype=torch.float32, device=q.device)
            dk = torch.empty(groups, B, S, HK, D, dtype=dt, device=q.device)
            dv = torch.empty(groups, B, S, HK, D, dtype=dt, device=q.device)
            bwd_kernel(q, k, v, dO, lse, delta, dq, dk, dv)
            return dq.to(dt), dk.sum(0), dv.sum(0), None, None, None

        # 2b. Backward kernel (element-wise atomics, CC 8.9 compatible)
        bwd_kernel = _compile_bwd(B, HQ, S, D, ctx.is_causal, groups, dtype_name)
        dq = torch.zeros(B, S, HQ, D, dtype=torch.float32, device=q.device)
        dk = torch.zeros(B, S, HK, D, dtype=torch.float32, device=q.device)
        dv = torch.zeros(B, S, HK, D, dtype=torch.float32, device=q.device)
        bwd_kernel(q, k, v, dO, lse, delta, dq, dk, dv)

        # Cast f32 accumulators back to input dtype
        return dq.to(dt), dk.to(dt), dv.to(dt), None, None, None


def gqa_attention_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = True,
    groups: int = 1,
    scaling: float = None,
) -> torch.Tensor:
    """GQA flash attention backed by the TileLang kernel.

    Args:
        q: Query tensor of shape ``(B, S, HQ, D)``.
        k: Key tensor of shape ``(B, S, HK, D)``.
        v: Value tensor of shape ``(B, S, HK, D)``.
        is_causal: Apply causal masking (upper-triangular).
        groups: Number of query heads per key/value head (``HQ // HK``).
        scaling: Scale factor for QK^T. Defaults to ``D ** -0.5``.

    Returns:
        Output tensor of shape ``(B, S, HQ, D)``.
    """
    if scaling is None:
        scaling = q.shape[-1] ** -0.5
    return GQAFunction.apply(q, k, v, is_causal, groups, scaling)
