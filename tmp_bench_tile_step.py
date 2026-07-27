"""TEMP: fwd+bwd wall-time bench of the TileLang model at the training shape.

Measures a full forward + backward step (bf16 backbone, synthetic scalar loss)
so the qk_norm_rope in-kernel-dw change is exercised. Compare before/after by
git-stashing kernel/rope/{qk_norm_rope,ops_fused}.py.

Run: conda run -n tile python tmp_bench_tile_step.py
"""

import importlib.util
import os
import sys
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load_as(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_tile_mod = _load_as("_qwen_model_tile", os.path.join(HERE, "model_tilelang.py"))
TileModel = _tile_mod.Qwen3NextModelJepaAlex


def make_config():
    cfg = SimpleNamespace()
    cfg.input_size = 128
    cfg.hidden_size = 512
    cfg.intermediate_size = 1280
    cfg.num_hidden_layers = 4
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 128
    cfg.mlp_hidden_size = 768
    cfg.proj_size = 128
    cfg.hidden_act = "silu"
    cfg.rms_norm_eps = 1e-6
    cfg.max_position_embeddings = 32768
    cfg.rope_theta = 10000.0
    cfg.rope_type = "default"
    cfg.mrope_section = [16, 16, 16, 16]
    cfg.attention_bias = False
    cfg.attention_dropout = 0.0
    cfg.sliding_window = None
    cfg.initializer_range = 0.02
    cfg.pad_token_id = None
    cfg.use_cache = False
    cfg.n_class = 2
    cfg.proj_hidden_size = 2048
    return cfg


def main():
    B, S = 32, 2048
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(0)
    cfg = make_config()

    model = TileModel(cfg).to(dev).to(dt).train()
    x = torch.randn(B, S, cfg.input_size, device=dev, dtype=dt)
    pos = torch.randint(0, cfg.max_position_embeddings, (4, B, S), device=dev)

    def step():
        model.zero_grad(set_to_none=True)
        logit, cls, cls_proj = model(inputs_embeds=x, position_ids=pos)
        loss = cls_proj.float().pow(2).mean() + cls.float().pow(2).mean()
        loss.backward()

    from tilelang.profiler import do_bench
    ms = do_bench(step, warmup=15, rep=60)
    print("RESULT fwd+bwd @ (%d,%d): %.3f ms/step" % (B, S, ms))


if __name__ == "__main__":
    main()
"""TEMP: fwd+bwd wall-time bench of the TileLang model at the training shape.

Measures a full forward + backward step (bf16 backbone, synthetic scalar loss)
so the qk_norm_rope in-kernel-dw change is exercised. Compare before/after by
git-stashing kernel/rope/{qk_norm_rope,ops_fused}.py.

Run: conda run -n tile python tmp_bench_tile_step.py
"""

import importlib.util
import os
import sys
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load_as(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_tile_mod = _load_as("_qwen_model_tile", os.path.join(HERE, "model_tilelang.py"))
TileModel = _tile_mod.Qwen3NextModelJepaAlex


def make_config():
    cfg = SimpleNamespace()
    cfg.input_size = 128
    cfg.hidden_size = 512
    cfg.intermediate_size = 1280
    cfg.num_hidden_layers = 4
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 128
    cfg.mlp_hidden_size = 768
    cfg.proj_size = 128
    cfg.hidden_act = "silu"
    cfg.rms_norm_eps = 1e-6
    cfg.max_position_embeddings = 32768
    cfg.rope_theta = 10000.0
    cfg.rope_type = "default"
    cfg.mrope_section = [16, 16, 16, 16]
    cfg.attention_bias = False
    cfg.attention_dropout = 0.0
    cfg.sliding_window = None
    cfg.initializer_range = 0.02
    cfg.pad_token_id = None
    cfg.use_cache = False
    cfg.n_class = 2
    cfg.proj_hidden_size = 2048
    return cfg


def main():
    B, S = 32, 2048
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(0)
    cfg = make_config()

    model = TileModel(cfg).to(dev).to(dt).train()
    x = torch.randn(B, S, cfg.input_size, device=dev, dtype=dt)
    pos = torch.randint(0, cfg.max_position_embeddings, (4, B, S), device=dev)

    def step():
        model.zero_grad(set_to_none=True)
        logit, cls, cls_proj = model(inputs_embeds=x, position_ids=pos)
        loss = cls_proj.float().pow(2).mean() + cls.float().pow(2).mean()
        loss.backward()

    from tilelang.profiler import do_bench
    t = do_bench(step, warmup=15, rep=60)
    print(f"\nTileLang model fwd+bwd @ ({B},{S}): {t:.3f} ms/step\n")


if __name__ == "__main__":
    main()
