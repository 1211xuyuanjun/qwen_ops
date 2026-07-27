"""Tests for the TileLang SwiGLU MLP kernels, op, and module.

Covers the reusable kernels (``mlp.gemm`` / ``swiglu_fwd`` / ``swiglu_bwd``), the
autograd binding :func:`ops.mlp_swiglu_op`, and the :class:`ops.TileQwen3MLP`
module against a PyTorch autograd reference. Forward is
``y = down(silu(x @ w_gate^T) * (x @ w_up^T)) `` matching
:class:`qwen.model.Qwen3MLP`. Requires CUDA + a working TileLang toolchain;
tests skip cleanly when CUDA is unavailable.

The GEMMs accumulate on the tensor cores (TF32), so gradient checks use a ~2e-2
relative tolerance.

Run (inside the ``eegtok`` conda env, from this directory)::

    conda run -n eegtok python -m pytest test_mlp.py -v
"""

import pytest
import torch

import mlp as mlp_mod
from ops import TileQwen3MLP, mlp_swiglu_op

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="MLP kernels require CUDA"
)

# (M, H, I): batch(*seq) x hidden x intermediate. Includes non-multiples of the
# 64/32 tiling to exercise the zero-padded boundaries.
SHAPES = [
    (64, 128, 256),
    (128, 256, 128),
    (96, 64, 192),
]
RTOL, ATOL = 2e-2, 2e-2


def _ref_forward(x, wg, wu, wd):
    gate = x @ wg.t()
    up = x @ wu.t()
    h = torch.nn.functional.silu(gate) * up
    return h @ wd.t()


def _rand_weights(hidden, inter, dtype=torch.float32):
    scale = hidden ** -0.5
    wg = (torch.randn(inter, hidden, device="cuda", dtype=dtype) * scale)
    wu = (torch.randn(inter, hidden, device="cuda", dtype=dtype) * scale)
    wd = (torch.randn(hidden, inter, device="cuda", dtype=dtype) * (inter ** -0.5))
    return wg, wu, wd


def test_gemm_kernel_all_transposes():
    """The raw tiled matmul matches torch for NN/NT/TN."""
    mlp_mod.test_gemm()


def test_swiglu_kernels():
    """The raw SwiGLU forward/backward kernels match torch autograd."""
    mlp_mod.test_swiglu()


@pytest.mark.parametrize("M,H,I", SHAPES)
def test_op_forward_matches_reference(M, H, I):
    torch.manual_seed(0)
    x = torch.randn(M, H, device="cuda")
    wg, wu, wd = _rand_weights(H, I)

    y = mlp_swiglu_op(x, wg, wu, wd)
    torch.testing.assert_close(y, _ref_forward(x, wg, wu, wd), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("M,H,I", SHAPES)
def test_op_backward_matches_autograd(M, H, I):
    torch.manual_seed(0)
    x = torch.randn(M, H, device="cuda", requires_grad=True)
    wg, wu, wd = _rand_weights(H, I)
    for w in (wg, wu, wd):
        w.requires_grad_(True)
    dy = torch.randn(M, H, device="cuda")

    y = mlp_swiglu_op(x, wg, wu, wd)
    y.backward(dy)

    xr = x.detach().clone().requires_grad_(True)
    wr = [w.detach().clone().requires_grad_(True) for w in (wg, wu, wd)]
    yr = _ref_forward(xr, *wr)
    yr.backward(dy)

    torch.testing.assert_close(x.grad, xr.grad, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(wg.grad, wr[0].grad, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(wu.grad, wr[1].grad, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(wd.grad, wr[2].grad, rtol=RTOL, atol=ATOL)


def test_op_multidim_input():
    """Leading dims are flattened; output/grad shapes are restored."""
    torch.manual_seed(0)
    x = torch.randn(4, 8, 128, device="cuda", requires_grad=True)
    wg, wu, wd = _rand_weights(128, 256)
    dy = torch.randn_like(x)

    y = mlp_swiglu_op(x, wg, wu, wd)
    y.backward(dy)

    assert y.shape == x.shape
    assert x.grad.shape == x.shape
    ref = _ref_forward(x.detach().reshape(-1, 128), wg, wu, wd).reshape(x.shape)
    torch.testing.assert_close(y.detach(), ref, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_op_low_precision(dtype):
    """Op accepts fp16/bf16 I/O (compute promoted to fp32 internally)."""
    torch.manual_seed(0)
    x = torch.randn(64, 128, device="cuda", dtype=dtype, requires_grad=True)
    wg, wu, wd = _rand_weights(128, 256, dtype=dtype)
    for w in (wg, wu, wd):
        w.requires_grad_(True)
    dy = torch.randn_like(x)

    y = mlp_swiglu_op(x, wg, wu, wd)
    y.backward(dy)

    assert y.dtype == dtype
    assert x.grad.dtype == dtype
    assert wg.grad.dtype == dtype
    ref = _ref_forward(x.detach().float(), wg.float(), wu.float(), wd.float())
    torch.testing.assert_close(y.detach().float(), ref, rtol=5e-2, atol=5e-2)


def test_module_matches_reference():
    """TileQwen3MLP forward + grads match a pure-torch SwiGLU reference."""
    torch.manual_seed(0)
    hidden, inter = 128, 256
    module = TileQwen3MLP(hidden, inter).cuda()

    x = torch.randn(96, hidden, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)

    y = module(x)
    y.backward(dy)

    wg = module.gate_proj.weight
    wu = module.up_proj.weight
    wd = module.down_proj.weight
    xr = x.detach().clone().requires_grad_(True)
    yr = _ref_forward(xr, wg.detach(), wu.detach(), wd.detach())
    yr.backward(dy)

    torch.testing.assert_close(y.detach(), yr.detach(), rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(x.grad, xr.grad, rtol=RTOL, atol=ATOL)
    assert module.gate_proj.weight.grad is not None
    assert module.down_proj.weight.grad is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
