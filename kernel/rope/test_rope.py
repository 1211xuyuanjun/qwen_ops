"""Tests for the TileLang RoPE kernels and op.

Covers the autograd binding :func:`ops.apply_rotary_pos_emb_op` against a
PyTorch reference.  Cos/sin are in ``(B, S, D//2)`` layout (shared across
all heads) and Q/K in ``(B, S, H, D)``.
Requires CUDA + a working TileLang toolchain; tests skip cleanly when CUDA
is unavailable.

Run (inside the ``eegtok`` conda env, from this directory)::

    conda run -n eegtok python -m pytest test_rope.py -v
"""

import pytest
import torch

from ops import apply_rotary_pos_emb_op

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="RoPE kernels require CUDA"
)

# (B, Hq, Hk, S, D): batch, query heads, key/value heads, seq, head_dim.
SHAPES = [
    (2, 4, 2, 16, 128),
    (1, 8, 8, 10, 64),
    (3, 2, 1, 7, 96),
]
RTOL, ATOL = 1e-4, 1e-4


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _ref_apply(q, k, cos, sin):
    """Reference matching ``rope`` kernel semantics.

    Cos/sin are ``(B, S, D//2)`` — unsqueezed to head dim for expand,
    then duplicated across both halves of the head dimension.
    """
    half = q.shape[-1] // 2
    # cos/sin: (B, S, D//2) → unsqueeze → expand to head count → duplicate to full D
    cos_u = cos[:, :, None, :]   # (B, S, 1, D//2)
    sin_u = sin[:, :, None, :]   # (B, S, 1, D//2)
    cos_q = torch.cat([cos_u.expand(-1, -1, q.shape[2], -1)] * 2, dim=-1)
    sin_q = torch.cat([sin_u.expand(-1, -1, q.shape[2], -1)] * 2, dim=-1)
    cos_k = torch.cat([cos_u.expand(-1, -1, k.shape[2], -1)] * 2, dim=-1)
    sin_k = torch.cat([sin_u.expand(-1, -1, k.shape[2], -1)] * 2, dim=-1)

    q_embed = (q * cos_q) + (_rotate_half(q) * sin_q)
    k_embed = (k * cos_k) + (_rotate_half(k) * sin_k)
    return q_embed, k_embed


def _rand_inputs(B, Hq, Hk, S, D, dtype=torch.float32, requires_grad=False):
    torch.manual_seed(0)
    q = torch.randn(B, S, Hq, D, device="cuda", dtype=dtype, requires_grad=requires_grad)
    k = torch.randn(B, S, Hk, D, device="cuda", dtype=dtype, requires_grad=requires_grad)
    # Cos/sin in (B, S, D//2) layout — shared across all heads
    ang = torch.randn(B, S, D // 2, device="cuda", dtype=dtype)
    cos = ang.cos()  # (B, S, D//2)
    sin = ang.sin()  # (B, S, D//2)
    return q, k, cos, sin


@pytest.mark.parametrize("B,Hq,Hk,S,D", SHAPES)
def test_op_forward_matches_reference(B, Hq, Hk, S, D):
    q, k, cos, sin = _rand_inputs(B, Hq, Hk, S, D)
    q_embed, k_embed = apply_rotary_pos_emb_op(q, k, cos, sin)
    rq, rk = _ref_apply(q, k, cos, sin)
    torch.testing.assert_close(q_embed, rq, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(k_embed, rk, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("B,Hq,Hk,S,D", SHAPES)
def test_op_backward_matches_autograd(B, Hq, Hk, S, D):
    q, k, cos, sin = _rand_inputs(B, Hq, Hk, S, D, requires_grad=True)
    dq_embed = torch.randn(B, S, Hq, D, device="cuda")
    dk_embed = torch.randn(B, S, Hk, D, device="cuda")

    q_embed, k_embed = apply_rotary_pos_emb_op(q, k, cos, sin)
    torch.autograd.backward((q_embed, k_embed), (dq_embed, dk_embed))

    qr = q.detach().clone().requires_grad_(True)
    kr = k.detach().clone().requires_grad_(True)
    rq, rk = _ref_apply(qr, kr, cos, sin)
    torch.autograd.backward((rq, rk), (dq_embed, dk_embed))

    torch.testing.assert_close(q.grad, qr.grad, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(k.grad, kr.grad, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_op_low_precision(dtype):
    """Op accepts fp16/bf16 I/O (compute promoted to fp32 internally)."""
    B, Hq, Hk, S, D = 2, 4, 2, 8, 64
    q, k, cos, sin = _rand_inputs(B, Hq, Hk, S, D, dtype=dtype)
    q_embed, k_embed = apply_rotary_pos_emb_op(q, k, cos, sin)

    assert q_embed.dtype == dtype
    assert k_embed.dtype == dtype
    rq, rk = _ref_apply(q.float(), k.float(), cos.float(), sin.float())
    torch.testing.assert_close(q_embed.float(), rq, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(k_embed.float(), rk, rtol=5e-2, atol=5e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
