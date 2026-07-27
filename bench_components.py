"""Component-level benchmark: TileLang model vs PyTorch reference.

Compares per-component forward & backward speed (and forward numerical
agreement) between ``model_tilelang.py`` and ``model.py`` for the shared
building blocks:

  - Qwen3RMSNorm        (B, S, H)          → (B, S, H)
  - Qwen3MLP  (SwiGLU)  (B, S, H)          → (B, S, H)
  - Qwen3NextAttention  (B, S, H) + rope   → (B, S, H)
  - Qwen3DecoderLayer   (B, S, H) + rope   → (B, S, H)

Default data shape is ``(B, S, H) = (32, 2048, 512)`` with H = num_heads *
head_dim = 4 * 128.

Usage (inside conda env ``tile``)::

    conda run -n tile python bench_components.py
    conda run -n tile python bench_components.py --batch 32 --seq 2048
"""

import argparse
import importlib.util
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(__file__))


# ── Load both model modules under unique names ─────────────────────────────

def _load_as(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_HERE = os.path.dirname(__file__)
_ref = _load_as("_qwen_model_ref", os.path.join(_HERE, "model.py"))
_tile = _load_as("_qwen_model_tile", os.path.join(_HERE, "model_tilelang.py"))


# ── Config (matches bench_model.make_config defaults) ──────────────────────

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


# ── Helpers ────────────────────────────────────────────────────────────────

def _correlation(a, b):
    """1 - normalised correlation (0 == identical); robust to scale."""
    a, b = a.detach().double(), b.detach().double()
    denom = (a * a + b * b).sum()
    if denom == 0:
        return 0.0
    corr = 2 * (a * b).sum() / denom
    return (1.0 - corr).item()


def _do_bench(fn):
    from tilelang.profiler import do_bench
    return do_bench(fn, warmup=_WARMUP, rep=_REP)


def _bench_fwd(fwd):
    """Forward-only latency (no autograd graph)."""
    def run():
        with torch.no_grad():
            fwd()
    return _do_bench(run)


def _bench_bwd(fwd, pick=lambda o: o):
    """Pure backward latency: build graph once, re-run ``.backward`` repeatedly."""
    out = pick(fwd())
    grad = torch.randn_like(out)

    def run():
        out.backward(grad, retain_graph=True)
    return _do_bench(run)


def _sync_weights(ref_mod, tile_mod):
    tile_mod.load_state_dict(ref_mod.state_dict(), strict=False)


# ── Per-component benchmark ─────────────────────────────────────────────────

def bench_component(name, ref_mod, tile_mod, ref_fwd, tile_fwd,
                    pick=lambda o: o):
    """Run fwd/bwd bench + fwd correlation for one component."""
    # Precision: compare forward outputs
    with torch.no_grad():
        ref_out = pick(ref_fwd())
        tile_out = pick(tile_fwd())
    diff = _correlation(ref_out, tile_out)

    # Forward
    ref_fwd_ms = _bench_fwd(ref_fwd)
    tile_fwd_ms = _bench_fwd(tile_fwd)

    # Backward
    ref_bwd_ms = _bench_bwd(ref_fwd, pick)
    tile_bwd_ms = _bench_bwd(tile_fwd, pick)

    return {
        "name": name,
        "diff": diff,
        "ref_fwd": ref_fwd_ms,
        "tile_fwd": tile_fwd_ms,
        "fwd_speedup": ref_fwd_ms / tile_fwd_ms,
        "ref_bwd": ref_bwd_ms,
        "tile_bwd": tile_bwd_ms,
        "bwd_speedup": ref_bwd_ms / tile_bwd_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rep", type=int, default=100)
    args = parser.parse_args()

    global _WARMUP, _REP
    _WARMUP, _REP = args.warmup, args.rep

    if not torch.cuda.is_available():
        print("CUDA required. Exiting.")
        sys.exit(1)

    device = "cuda"
    dt = torch.bfloat16
    B, S, H = args.batch, args.seq, args.hidden
    cfg = make_config(hidden_size=H)
    assert cfg.num_attention_heads * cfg.head_dim == H, \
        f"hidden ({H}) must equal num_heads*head_dim ({cfg.num_attention_heads*cfg.head_dim})"

    torch.manual_seed(0)

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"Dtype : {dt}")
    print(f"Shape : (B, S, H) = ({B}, {S}, {H})  "
          f"heads={cfg.num_attention_heads} kv={cfg.num_key_value_heads} "
          f"head_dim={cfg.head_dim} inter={cfg.intermediate_size}")
    print(f"Timing: do_bench(warmup={_WARMUP}, rep={_REP})\n")

    results = []

    # ── 1. RMSNorm ──────────────────────────────────────────────────────
    x = torch.randn(B, S, H, device=device, dtype=dt, requires_grad=True)
    ref_rms = _ref.Qwen3RMSNorm(H, eps=cfg.rms_norm_eps).to(device, dt)
    tile_rms = _tile.Qwen3RMSNorm(H, eps=cfg.rms_norm_eps).to(device, dt)
    _sync_weights(ref_rms, tile_rms)
    results.append(bench_component(
        "RMSNorm", ref_rms, tile_rms,
        lambda: ref_rms(x), lambda: tile_rms(x)))

    # ── 2. MLP (SwiGLU) ─────────────────────────────────────────────────
    xm = torch.randn(B, S, H, device=device, dtype=dt, requires_grad=True)
    ref_mlp = _ref.Qwen3MLP(cfg).to(device, dt)
    tile_mlp = _tile.Qwen3MLP(cfg).to(device, dt)
    _sync_weights(ref_mlp, tile_mlp)
    results.append(bench_component(
        "MLP(SwiGLU)", ref_mlp, tile_mlp,
        lambda: ref_mlp(xm), lambda: tile_mlp(xm)))

    # ── 3. Attention (with each model's own RoPE cos/sin) ────────────────
    xa = torch.randn(B, S, H, device=device, dtype=dt, requires_grad=True)
    pos = torch.randint(0, cfg.max_position_embeddings, (4, B, S), device=device)

    ref_attn = _ref.Qwen3NextAttention(cfg, 0).to(device, dt)
    tile_attn = _tile.Qwen3NextAttention(cfg, 0).to(device, dt)
    _sync_weights(ref_attn, tile_attn)

    ref_rope = _ref.Qwen3VLRotaryEmbedding(cfg).to(device, dt)
    tile_rope = _tile.Qwen3VLRotaryEmbedding(cfg).to(device, dt)
    ref_pe = ref_rope(xa, pos)
    tile_pe = tile_rope(xa, pos)

    results.append(bench_component(
        "Attention", ref_attn, tile_attn,
        lambda: ref_attn(hidden_states=xa, position_embeddings=ref_pe,
                         attention_mask=None),
        lambda: tile_attn(hidden_states=xa, position_embeddings=tile_pe,
                          attention_mask=None),
        pick=lambda o: o[0]))

    # ── 4. DecoderLayer (full block) ─────────────────────────────────────
    xd = torch.randn(B, S, H, device=device, dtype=dt, requires_grad=True)
    ref_layer = _ref.Qwen3DecoderLayer(cfg, 0).to(device, dt)
    tile_layer = _tile.Qwen3DecoderLayer(cfg, 0).to(device, dt)
    _sync_weights(ref_layer, tile_layer)
    # tile layer returns (hidden, residual) with the final residual-add
    # deferred to the next layer; reconstruct full output as hidden+residual
    # so the correlation check is apples-to-apples with the ref layer.
    results.append(bench_component(
        "DecoderLayer", ref_layer, tile_layer,
        lambda: ref_layer(xd, position_embeddings=ref_pe),
        lambda: tile_layer(xd, residual=None, position_embeddings=tile_pe),
        pick=lambda o: (o[0] + o[1]) if isinstance(o, tuple) else o))

    # ── Report ───────────────────────────────────────────────────────────
    hdr = (f"{'Component':<14} {'1-corr':<11} "
           f"{'Ref-fwd':<9} {'Tile-fwd':<9} {'F-spd':<7} "
           f"{'Ref-bwd':<9} {'Tile-bwd':<9} {'B-spd':<7}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['name']:<14} {r['diff']:<11.2e} "
              f"{r['ref_fwd']:<9.3f} {r['tile_fwd']:<9.3f} {r['fwd_speedup']:<7.2f} "
              f"{r['ref_bwd']:<9.3f} {r['tile_bwd']:<9.3f} {r['bwd_speedup']:<7.2f}")
    print("\n(ms per call; F-spd/B-spd = ref/tile, >1 means TileLang faster)")


if __name__ == "__main__":
    main()
