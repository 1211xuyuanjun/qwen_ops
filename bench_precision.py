"""Per-stage numerical precision comparison: model.py vs model_tilelang.py.

Traces the data computation flow through both models and compares
intermediate outputs at every stage.

Usage::
    python bench_precision.py
"""

import importlib.util
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))

# ── Load both modules ────────────────────────────────────────────────────


def _load_as(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_base_mod = _load_as("_ref_mod", os.path.join(os.path.dirname(__file__), "model.py"))
_tile_mod = _load_as("_tile_mod", os.path.join(os.path.dirname(__file__), "model_tilelang.py"))

RefModel = _base_mod.Qwen3NextModelJepaAlex
TileModel = _tile_mod.Qwen3NextModelJepaAlex


# ── Config ───────────────────────────────────────────────────────────────


def make_config():
    cfg = SimpleNamespace()
    cfg.input_size = 128
    cfg.hidden_size = 512
    cfg.intermediate_size = 1280
    cfg.num_hidden_layers = 2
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


# ── Comparison utilities ─────────────────────────────────────────────────


def compute_correlation(a, b):
    """Correlation metric from util.py: 2*(a·b)/(|a|²+|b|²). Returns 1-corr."""
    a, b = a.double(), b.double()
    norm_sum = (a * a + b * b).sum()
    if norm_sum == 0:
        return 0.0
    correlation = 2 * (a * b).sum() / norm_sum
    return (1.0 - correlation).item()


def compare(name, ref_t, tile_t):
    """Print precision metrics between two tensors."""
    if ref_t.shape != tile_t.shape:
        print(f"  {name:<35} SHAPE MISMATCH: ref={ref_t.shape} tile={tile_t.shape}")
        return
    r = ref_t.float().flatten()
    t = tile_t.float().flatten()
    max_diff = (r - t).abs().max().item()
    cos_sim = F.cosine_similarity(r.unsqueeze(0), t.unsqueeze(0)).item()
    corr_diff = compute_correlation(r, t)
    print(f"  {name:<35} max_diff={max_diff:.3e}  cos_sim={cos_sim:.8f}  "
          f"1-corr={corr_diff:.3e}")


# ── Main comparison ──────────────────────────────────────────────────────


def run_comparison(B=2, S=256, device="cuda"):
    torch.manual_seed(42)
    cfg = make_config()

    ref = RefModel(cfg).to(device).eval().bfloat16()
    tile = TileModel(cfg).to(device).eval().bfloat16()
    tile.load_state_dict(ref.state_dict(), strict=False)

    x = torch.randn(B, S, cfg.input_size, device=device, dtype=torch.bfloat16)
    pos = torch.randint(0, cfg.max_position_embeddings, (4, B, S), device=device)

    HQ = cfg.num_attention_heads
    HK = cfg.num_key_value_heads
    D = cfg.head_dim

    print(f"\n{'='*80}")
    print(f"Precision Comparison: model.py vs model_tilelang.py")
    print(f"Shape: (B={B}, S={S}, H={cfg.hidden_size}), dtype=bfloat16")
    print(f"{'='*80}\n")

    with torch.inference_mode():
        # ── 0. input_proj ─────────────────────────────────────────────────
        print("── Stage 0: input_proj ──")
        ref_hidden = ref.input_proj(x)
        tile_hidden = tile.input_proj(x)
        compare("input_proj output", ref_hidden, tile_hidden)

        # ── 1. rotary_emb ─────────────────────────────────────────────────
        print("\n── Stage 1: rotary_emb ──")
        ref_cos, ref_sin = ref.rotary_emb(ref_hidden, pos)   # (B, S, head_dim)
        tile_cos, tile_sin = tile.rotary_emb(tile_hidden, pos)  # (B, S, half)
        half = D // 2
        # ref model returns full head_dim (duplicated), take first half for comparison
        compare("cos (first half)", ref_cos[:, :, :half], tile_cos)
        compare("sin (first half)", ref_sin[:, :, :half], tile_sin)

        # ── Per-layer comparison ──────────────────────────────────────────
        ref_hs = ref_hidden.clone()
        tile_hs = tile_hidden.clone()

        for layer_idx in range(cfg.num_hidden_layers):
            print(f"\n{'─'*40}")
            print(f"── Layer {layer_idx} ──")
            print(f"{'─'*40}")

            ref_layer = ref.layers[layer_idx]
            tile_layer = tile.layers[layer_idx]

            # 2a. input_layernorm
            print("\n  [2a] input_layernorm (RMS Norm)")
            ref_normed = ref_layer.input_layernorm(ref_hs)
            tile_normed = tile_layer.input_layernorm(tile_hs)
            compare("input_layernorm", ref_normed, tile_normed)

            # 2b. Q projection + gate split
            print("\n  [2b] Q/K/V projections")
            # --- Reference model ---
            input_shape = ref_normed.shape[:-1]
            hidden_shape = (*input_shape, -1, D)
            ref_qg = ref_layer.self_attn.q_proj(ref_normed)
            tile_qg = tile_layer.self_attn.q_proj(tile_normed)
            compare("q_proj (raw)", ref_qg, tile_qg)

            ref_query, ref_gate = torch.chunk(
                ref_qg.view(*input_shape, -1, D * 2), 2, dim=-1
            )
            ref_gate_flat = ref_gate.reshape(*input_shape, -1)

            tile_qg_view = tile_qg.view(B, S, HQ, D * 2)
            tile_query = tile_qg_view[..., :D]
            tile_gate = tile_qg_view[..., D:].reshape(B, S, -1)
            compare("query_states (pre-norm)", ref_query, tile_query)
            compare("gate", ref_gate_flat, tile_gate)

            # K, V
            ref_k = ref_layer.self_attn.k_proj(ref_normed).view(hidden_shape)
            tile_k = tile_layer.self_attn.k_proj(tile_normed).view(B, S, HK, D)
            compare("key_states (pre-norm)", ref_k, tile_k)

            ref_v = ref_layer.self_attn.v_proj(ref_normed).view(hidden_shape)
            tile_v = tile_layer.self_attn.v_proj(tile_normed).view(B, S, HK, D)
            compare("value_states", ref_v, tile_v)

            # 2c. QK Norm
            print("\n  [2c] QK Norm (RMS Norm on head dim)")
            ref_q_normed = ref_layer.self_attn.q_norm(ref_query.view(hidden_shape))
            ref_k_normed = ref_layer.self_attn.k_norm(ref_k)

            # TileLang: fused qk_norm + rope, so we compute qk_norm separately for comparison
            # Manually compute RMS norm on tile_query to compare with ref
            tile_q_f = tile_query.float()
            tile_q_rms = tile_q_f * torch.rsqrt(tile_q_f.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
            tile_q_normed_manual = (tile_q_rms * tile_layer.self_attn.q_norm.weight.float()).to(tile_query.dtype)

            tile_k_f = tile_k.float()
            tile_k_rms = tile_k_f * torch.rsqrt(tile_k_f.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
            tile_k_normed_manual = (tile_k_rms * tile_layer.self_attn.k_norm.weight.float()).to(tile_k.dtype)

            compare("q_norm (ref vs manual)", ref_q_normed, tile_q_normed_manual)
            compare("k_norm (ref vs manual)", ref_k_normed, tile_k_normed_manual)

            # 2d. RoPE
            print("\n  [2d] RoPE (apply rotary pos emb)")
            # Reference: transpose then apply_rotary_pos_emb with full cos/sin
            ref_q_t = ref_q_normed.transpose(1, 2)  # (B, H, S, D)
            ref_k_t = ref_k_normed.transpose(1, 2)  # (B, H, S, D)
            ref_q_rope, ref_k_rope = _base_mod.apply_rotary_pos_emb(
                ref_q_t, ref_k_t, ref_cos, ref_sin
            )
            # Result: (B, H, S, D)

            # TileLang: fused kernel output (B, S, H, D)
            tile_q_rope = _tile_mod.qk_norm_rope_op(
                tile_query, tile_layer.self_attn.q_norm.weight, tile_cos, tile_sin
            )
            tile_k_rope = _tile_mod.qk_norm_rope_op(
                tile_k, tile_layer.self_attn.k_norm.weight, tile_cos, tile_sin
            )
            # Compare: transpose tile result to (B, H, S, D) for fair comparison
            tile_q_rope_t = tile_q_rope.transpose(1, 2)
            tile_k_rope_t = tile_k_rope.transpose(1, 2)
            compare("q after norm+rope", ref_q_rope, tile_q_rope_t)
            compare("k after norm+rope", ref_k_rope, tile_k_rope_t)

            # 2e. Attention output
            print("\n  [2e] Attention")
            # Reference: sdpa (B, HQ, S, D) -> transpose -> (B, S, HQ, D) -> reshape
            ref_v_t = ref_v.transpose(1, 2)
            ref_attn_out, _ = _base_mod.sdpa_attention_forward(
                ref_layer.self_attn, ref_q_rope, ref_k_rope, ref_v_t,
                attention_mask=None, dropout=0.0, scaling=ref_layer.self_attn.scaling,
            )
            ref_attn_out = ref_attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()

            # TileLang: gqa_attention_op (B, S, H, D) layout -> reshape
            tile_attn_out = _tile_mod.gqa_attention_op(
                tile_q_rope, tile_k_rope, tile_v,
                is_causal=True,
                groups=tile_layer.self_attn.num_key_value_groups,
                scaling=tile_layer.self_attn.scaling,
            )
            tile_attn_out_flat = tile_attn_out.reshape(B, S, -1).contiguous()
            compare("attention output", ref_attn_out, tile_attn_out_flat)

            # 2f. Gate + O projection
            print("\n  [2f] Gate + O projection")
            ref_gated = ref_attn_out * torch.sigmoid(ref_gate_flat)
            tile_gated = tile_attn_out_flat * torch.sigmoid(tile_gate)
            compare("gated output", ref_gated, tile_gated)

            ref_o = ref_layer.self_attn.o_proj(ref_gated)
            tile_o = tile_layer.self_attn.o_proj(tile_gated)
            compare("o_proj output", ref_o, tile_o)

            # 2g. Residual 1
            print("\n  [2g] After attention residual")
            ref_hs = ref_hs + ref_o
            tile_hs = tile_hs + tile_o
            compare("hidden after attn+residual", ref_hs, tile_hs)

            # 2h. post_attention_layernorm
            print("\n  [2h] post_attention_layernorm")
            ref_post_norm = ref_layer.post_attention_layernorm(ref_hs)
            tile_post_norm = tile_layer.post_attention_layernorm(tile_hs)
            compare("post_attn_layernorm", ref_post_norm, tile_post_norm)

            # 2i. MLP
            print("\n  [2i] MLP (SwiGLU)")
            ref_mlp = ref_layer.mlp(ref_post_norm)
            tile_mlp = tile_layer.mlp(tile_post_norm)
            compare("mlp output", ref_mlp, tile_mlp)

            # 2j. Residual 2
            print("\n  [2j] After MLP residual")
            ref_hs = ref_hs + ref_mlp
            tile_hs = tile_hs + tile_mlp
            compare("hidden after mlp+residual", ref_hs, tile_hs)

        # ── Final stages ──────────────────────────────────────────────────
        print(f"\n{'─'*40}")
        print("── Final stages ──")
        print(f"{'─'*40}")

        print("\n  [3] Final norm")
        ref_final = ref.norm(ref_hs)
        tile_final = tile.norm(tile_hs)
        compare("final_norm", ref_final, tile_final)

        print("\n  [4] cls (mean pooling)")
        ref_cls = ref_final.mean(dim=1)
        tile_cls = tile_final.mean(dim=1)
        compare("cls", ref_cls, tile_cls)

        print("\n  [5] proj + classifier")
        ref_proj = ref.proj(ref_cls)
        tile_proj = tile.proj(tile_cls)
        compare("proj", ref_proj, tile_proj)

        ref_logit = ref.classifier(ref_cls.detach())
        tile_logit = tile.classifier(tile_cls.detach())
        compare("classifier logit", ref_logit, tile_logit)

        # ── End-to-end comparison ─────────────────────────────────────────
        print(f"\n{'='*80}")
        print("── End-to-end (full model forward) ──")
        ref_logit2, ref_cls2, ref_proj2 = ref(inputs_embeds=x, position_ids=pos)
        tile_logit2, tile_cls2, tile_proj2 = tile(inputs_embeds=x, position_ids=pos)
        compare("logit (e2e)", ref_logit2, tile_logit2)
        compare("cls (e2e)", ref_cls2, tile_cls2)
        compare("proj (e2e)", ref_proj2, tile_proj2)
        print()


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA required.")
        sys.exit(1)
    run_comparison(B=2, S=256)
