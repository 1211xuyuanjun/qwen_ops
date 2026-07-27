"""Nsight Systems profiling driver: PyTorch model vs TileLang model.

Profiles the full ``Qwen3NextModelJepaAlex`` forward (and optionally backward)
for either ``model.py`` (--model ref) or ``model_tilelang.py`` (--model tile).

Kernel compilation / warmup happens BEFORE the capture range, so the profiled
region only contains steady-state fwd/bwd kernels. NVTX ranges ``fwd`` / ``bwd``
mark each phase for per-phase attribution.

Data shape: inputs_embeds = (B, S, input_size=128) → hidden = (B, S, 512).

Usage (wrapped by nsys; see companion shell commands)::

    /usr/local/bin/nsys profile --capture-range=cudaProfilerApi \\
        --capture-range-end=stop -f true -o model_tile \\
        conda run -n tile python profile_model_nsys.py --model tile
"""

import argparse
import importlib.util
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(__file__))
_HERE = os.path.dirname(__file__)


def _load_as(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_config(hidden_size=512, num_layers=4, num_heads=4, num_kv_heads=2,
                head_dim=128, intermediate_size=1280, max_seq_len=32768,
                mrope_section=None, proj_hidden_size=2048):
    cfg = SimpleNamespace()
    cfg.input_size = 128
    cfg.hidden_size = hidden_size
    cfg.intermediate_size = intermediate_size
    cfg.num_hidden_layers = num_layers
    cfg.num_attention_heads = num_heads
    cfg.num_key_value_heads = num_kv_heads
    cfg.head_dim = head_dim
    cfg.mlp_hidden_size = 768
    cfg.proj_size = 128
    cfg.hidden_act = "silu"
    cfg.rms_norm_eps = 1e-6
    cfg.max_position_embeddings = max_seq_len
    cfg.rope_theta = 10000.0
    cfg.rope_type = "default"
    cfg.mrope_section = mrope_section or [16, 16, 16, 16]
    cfg.attention_bias = False
    cfg.attention_dropout = 0.0
    cfg.sliding_window = None
    cfg.initializer_range = 0.02
    cfg.pad_token_id = None
    cfg.use_cache = False
    cfg.n_class = 2
    cfg.proj_hidden_size = proj_hidden_size
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ref", "tile"], required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--no-backward", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA required.")
        sys.exit(1)

    path = "model.py" if args.model == "ref" else "model_tilelang.py"
    mod = _load_as(f"_qwen_{args.model}", os.path.join(_HERE, path))
    Model = mod.Qwen3NextModelJepaAlex

    device, dt = "cuda", torch.bfloat16
    torch.manual_seed(0)
    cfg = make_config(hidden_size=args.hidden, num_layers=args.layers)

    model = Model(cfg).to(device, dt)
    if args.no_backward:
        model.eval()
    else:
        model.train()

    B, S = args.batch, args.seq
    x = torch.randn(B, S, cfg.input_size, device=device, dtype=dt,
                    requires_grad=not args.no_backward)
    pos = torch.randint(0, cfg.max_position_embeddings, (4, B, S), device=device)

    do_bwd = not args.no_backward

    def step():
        torch.cuda.nvtx.range_push("fwd")
        logit, cls, cls_proj = model(inputs_embeds=x, position_ids=pos)
        torch.cuda.nvtx.range_pop()
        if do_bwd:
            loss = cls_proj.float().pow(2).mean() + logit.float().pow(2).mean()
            torch.cuda.nvtx.range_push("bwd")
            loss.backward()
            torch.cuda.nvtx.range_pop()
            model.zero_grad(set_to_none=True)
            if x.grad is not None:
                x.grad = None

    # ── Warmup OUTSIDE capture (triggers all kernel compilation) ──────────
    for _ in range(args.warmup):
        if do_bwd:
            step()
        else:
            with torch.no_grad():
                step()
    torch.cuda.synchronize()

    # ── Profiled region ───────────────────────────────────────────────────
    torch.cuda.profiler.start()
    for _ in range(args.iters):
        torch.cuda.nvtx.range_push(f"{args.model}_step")
        if do_bwd:
            step()
        else:
            with torch.no_grad():
                step()
        torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()

    print(f"[{args.model}] profiled {args.iters} steps "
          f"(backward={'off' if args.no_backward else 'on'}) "
          f"shape=(B={B}, S={S}, hidden={args.hidden}, layers={args.layers})")


if __name__ == "__main__":
    main()
