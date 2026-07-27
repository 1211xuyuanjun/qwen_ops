"""Benchmark: TileLang model (model_tilelang.py) vs PyTorch reference (model.py).

Compares forward-pass speed and numerical agreement for the full
``Qwen3NextModelJepaAlex`` stack at various sequence lengths.

Usage::

    python bench_model.py

Output: a table with per-shape precision (1 - correlation) and speed results.
"""

import importlib.util
import os
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(__file__))

# ── Load both modules under unique names to avoid class-name collisions ──


def _load_as(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_base_mod = _load_as("_qwen_model_ref", os.path.join(os.path.dirname(__file__), "model.py"))
_tile_mod = _load_as("_qwen_model_tile", os.path.join(os.path.dirname(__file__), "model_tilelang.py"))

RefModel = _base_mod.Qwen3NextModelJepaAlex
TileModel = _tile_mod.Qwen3NextModelJepaAlex


# ── Helpers ──────────────────────────────────────────────────────────────


def _check_state_dict(ref, tile, name="model"):
    """Print missing / unexpected keys from ``tile.load_state_dict(ref)``."""
    missing, unexpected = tile.load_state_dict(ref.state_dict(), strict=False)
    if not missing and not unexpected:
        print(f"  [{name}] state_dict: all keys matched OK")
    else:
        if missing:
            print(f"  [{name}] missing keys ({len(missing)}): {missing}")
        if unexpected:
            print(f"  [{name}] unexpected keys ({len(unexpected)}): {unexpected}")


# ── Config ───────────────────────────────────────────────────────────────


def make_config(
    hidden_size=512,
    num_layers=4,
    num_heads=4,
    num_kv_heads=2,
    head_dim=128,
    intermediate_size=1280,
    max_seq_len=32768,
    mrope_section=None,
    proj_hidden_size=2048,
):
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


# ── Benchmark shapes (B, S) ─────────────────────────────────────────────

SHAPES = [
    (1, 256),
    (1, 512),
    (1, 1024),
    (2, 256),
    (2, 512),
    (4, 256),
    (8, 1024),
    (16, 1024),
    (32, 2048),
]

# Larger model for realistic speed comparison
LARGE_CONFIG = dict(
    hidden_size=1024,
    num_layers=8,
    num_heads=8,
    num_kv_heads=4,
    head_dim=128,
    intermediate_size=2816,
    proj_hidden_size=2048,
)

_TOLERANCE = 2e-2
_WARMUP, _REP = 50, 200


def bench_one(B, S, cfg_override=None, device="cuda"):
    torch.manual_seed(0)
    cfg = make_config(**(cfg_override or {}))

    ref = RefModel(cfg).to(device).eval()
    tile = TileModel(cfg).to(device).eval()

    # Copy weights (key match already checked separately in __main__)
    tile.load_state_dict(ref.state_dict(), strict=False)

    dt = torch.bfloat16
    ref.to(dtype=dt)
    tile.to(dtype=dt)

    x = torch.randn(B, S, cfg.input_size, device=device, dtype=dt)
    # position_ids: (4, B, S) for mrope
    pos = torch.randint(0, cfg.max_position_embeddings, (4, B, S), device=device)

    # ── Precision ────────────────────────────────────────────────────────
    with torch.inference_mode():
        ref_logit, ref_cls, ref_proj = ref(inputs_embeds=x, position_ids=pos)
        tile_logit, tile_cls, tile_proj = tile(inputs_embeds=x, position_ids=pos)

    # Compare logits (main output)
    diff = (ref_logit.float() - tile_logit.float()).abs().max().item()
    cos_sim = torch.nn.functional.cosine_similarity(
        ref_cls.float().flatten(), tile_cls.float().flatten(), dim=0
    ).item()

    # ── Speed ────────────────────────────────────────────────────────────
    try:
        from tilelang.profiler import do_bench

        tile_ms = do_bench(lambda: tile(inputs_embeds=x, position_ids=pos),
                           warmup=_WARMUP, rep=_REP)
        ref_ms = do_bench(lambda: ref(inputs_embeds=x, position_ids=pos),
                          warmup=_WARMUP, rep=_REP)
    except ImportError:
        # Fallback: manual timing
        for _ in range(_WARMUP):
            tile(inputs_embeds=x, position_ids=pos)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(_REP):
            tile(inputs_embeds=x, position_ids=pos)
        torch.cuda.synchronize()
        tile_ms = (time.perf_counter() - t0) / _REP * 1000

        for _ in range(_WARMUP):
            ref(inputs_embeds=x, position_ids=pos)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(_REP):
            ref(inputs_embeds=x, position_ids=pos)
        torch.cuda.synchronize()
        ref_ms = (time.perf_counter() - t0) / _REP * 1000

    return {
        "shape": f"({B},{S})",
        "max_diff": f"{diff:.3e}",
        "cos_sim": f"{cos_sim:.6f}",
        "ref_ms": f"{ref_ms:.3f}",
        "tile_ms": f"{tile_ms:.3f}",
        "speedup": f"{ref_ms / tile_ms:.2f}x",
    }


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA required. Exiting.")
        sys.exit(1)

    _res_file = open(os.path.join(os.path.dirname(__file__), "_bench_model_results.txt"), "w")

    def _p(*args, **kwargs):
        print(*args, **kwargs)
        kwargs.pop("file", None)
        print(*args, **kwargs, file=_res_file)

    # ── Step 1: check state_dict key match on the first (small) config ──
    _p("=== Step 1: state_dict key check (small config) ===\n")
    cfg_small = make_config()
    ref_small = RefModel(cfg_small).cuda().eval()
    tile_small = TileModel(cfg_small).cuda().eval()
    _check_state_dict(ref_small, tile_small)
    _p("")

    # ── Step 2: small-model speed bench ──────────────────────────────────
    _p(f"=== Step 2: small-model bench ===")
    _p(f"Device: {torch.cuda.get_device_name()}")
    _p(f"Dtype: bfloat16")
    _p(f"Layers: {make_config().num_hidden_layers}, hidden: {make_config().hidden_size}")
    _p(f"Timing: manual(warmup={_WARMUP}, rep={_REP})" if "do_bench" not in dir() else
       f"Timing: do_bench(warmup={_WARMUP}, rep={_REP})")
    _p(f"")

    hdr = (
        f"{'Shape':<12} {'MaxDiff':<10} {'CosSim':<10} "
        f"{'Ref(ms)':<9} {'Tile(ms)':<9} {'Speedup':<8}"
    )
    _p(hdr)
    _p("-" * len(hdr))

    for shape in SHAPES:
        result = bench_one(*shape)
        line = (
            f"{result['shape']:<12} {result['max_diff']:<10} {result['cos_sim']:<10} "
            f"{result['ref_ms']:<9} {result['tile_ms']:<9} {result['speedup']:<8}"
        )
        _p(line)

    # ── Step 3: large-model speed bench (single shape) ───────────────────
    _p(f"\n=== Step 3: large-model bench ===")
    _p(f"Config: {LARGE_CONFIG}")
    _p(f"")

    large_shapes = [(1, 512), (1, 1024), (2, 512)]
    for shape in large_shapes:
        result = bench_one(*shape, cfg_override=LARGE_CONFIG)
        line = (
            f"{result['shape']:<12} {result['max_diff']:<10} {result['cos_sim']:<10} "
            f"{result['ref_ms']:<9} {result['tile_ms']:<9} {result['speedup']:<8}"
        )
        _p(line)

    _p("\nDone.")
    _res_file.close()
    print(f"\nFull results saved to _bench_model_results.txt")
