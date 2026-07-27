"""TEMP: validate production hybrid swiglu_op + model_tilelang smoke test."""

import importlib.util
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "kernel"))
sys.path.insert(0, os.path.join(HERE, "kernel", "mlp"))

from ops import swiglu_op


def corr_err(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return (1 - 2 * (a * b).sum() / ((a * a).sum() + (b * b).sum())).item()


def _load_as(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_kernel():
    torch.manual_seed(0)
    M, H, I = 32 * 2048, 512, 1280
    dev, DT = "cuda", torch.bfloat16
    x = torch.randn(M, H, device=dev, dtype=DT)
    wg = torch.randn(I, H, device=dev, dtype=DT) * 0.02
    wu = torch.randn(I, H, device=dev, dtype=DT) * 0.02
    with torch.no_grad():
        ref32 = F.silu(x.float() @ wg.float().t()) * (x.float() @ wu.float().t())
        out = swiglu_op(x, wg, wu)
    print("[kernel] fwd 1-corr vs fp32: %.3e" % corr_err(out, ref32))

    xg = x.clone().requires_grad_(True)
    a = wg.clone().requires_grad_(True)
    b = wu.clone().requires_grad_(True)
    swiglu_op(xg, a, b).backward(torch.ones(M, I, device=dev, dtype=DT))
    xr = x.float().clone().requires_grad_(True)
    ar = wg.float().clone().requires_grad_(True)
    br = wu.float().clone().requires_grad_(True)
    (F.silu(xr @ ar.t()) * (xr @ br.t())).backward(torch.ones(M, I, device=dev))
    print("[kernel] dx 1-corr vs fp32: %.3e" % corr_err(xg.grad, xr.grad))
    print("[kernel] dw_gate 1-corr : %.3e" % corr_err(a.grad, ar.grad))
    print("[kernel] dw_up   1-corr : %.3e" % corr_err(b.grad, br.grad))


def make_config():
    cfg = SimpleNamespace()
    cfg.input_size = 128; cfg.hidden_size = 512; cfg.intermediate_size = 1280
    cfg.num_hidden_layers = 4; cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2; cfg.head_dim = 128; cfg.mlp_hidden_size = 768
    cfg.proj_size = 128; cfg.hidden_act = "silu"; cfg.rms_norm_eps = 1e-6
    cfg.max_position_embeddings = 32768; cfg.rope_theta = 10000.0
    cfg.rope_type = "default"; cfg.mrope_section = [16, 16, 16, 16]
    cfg.attention_bias = False; cfg.attention_dropout = 0.0
    cfg.sliding_window = None; cfg.initializer_range = 0.02
    cfg.pad_token_id = None; cfg.use_cache = False; cfg.n_class = 2
    cfg.proj_hidden_size = 2048
    return cfg


def test_model():
    ref_mod = _load_as("_qwen_model_ref", os.path.join(HERE, "model.py"))
    tile_mod = _load_as("_qwen_model_tile", os.path.join(HERE, "model_tilelang.py"))
    torch.manual_seed(0)
    cfg = make_config()
    dev, DT = "cuda", torch.bfloat16
    ref = ref_mod.Qwen3NextModelJepaAlex(cfg).to(dev).eval()
    tile = tile_mod.Qwen3NextModelJepaAlex(cfg).to(dev).eval()
    tile.load_state_dict(ref.state_dict(), strict=False)
    ref.to(DT); tile.to(DT)
    B, S = 2, 256
    x = torch.randn(B, S, cfg.input_size, device=dev, dtype=DT)
    pos = torch.randint(0, cfg.max_position_embeddings, (4, B, S), device=dev)
    with torch.inference_mode():
        r_logit, r_cls, r_proj = ref(inputs_embeds=x, position_ids=pos)
        t_logit, t_cls, t_proj = tile(inputs_embeds=x, position_ids=pos)
    print("[model] logit 1-corr ref vs tile: %.3e" % corr_err(r_logit, t_logit))
    print("[model] cls   1-corr ref vs tile: %.3e" % corr_err(r_cls, t_cls))


if __name__ == "__main__":
    test_kernel()
    test_model()
    print("OK")
