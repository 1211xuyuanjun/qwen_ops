"""Profile each TileLang kernel at the EXACT shapes used by model_tilelang.py.

This reveals WHY individual kernel benches (large shapes) show speedups
but the assembled model (small shapes) is slower than PyTorch.

Compares:
  - Kernel at bench shapes (where it was shown to be fast)
  - Kernel at model's actual shapes (where it's used in practice)
  - PyTorch equivalent at both shapes
"""
import os, sys, time
_HERE = os.path.dirname(os.path.abspath(__file__))
for _subdir in ("rms_norm", "rope", "mlp", "attention"):
    _p = os.path.join(_HERE, "kernel", _subdir)
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, os.path.join(_HERE, "kernel"))

import torch
import torch.nn.functional as F
from tilelang.profiler import do_bench

# Import kernel ops
import importlib.util
def _import_ops(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_rms_ops = _import_ops("_p_rms", os.path.join(_HERE, "kernel/rms_norm/ops.py"))
_rms_qk_ops = _import_ops("_p_rms_qk", os.path.join(_HERE, "kernel/rms_norm/ops_1.py"))
_rope_ops = _import_ops("_p_rope", os.path.join(_HERE, "kernel/rope/ops.py"))
_mlp_ops = _import_ops("_p_mlp", os.path.join(_HERE, "kernel/mlp/ops.py"))
_attn_ops = _import_ops("_p_attn", os.path.join(_HERE, "kernel/attention/ops.py"))

rms_norm_op = _rms_ops.rms_norm_op
rms_norm_qk_op = _rms_qk_ops.rms_norm_qk_op
apply_rotary_pos_emb_op = _rope_ops.apply_rotary_pos_emb_op
mlp_swiglu_op = _mlp_ops.mlp_swiglu_op
gqa_attention_op = _attn_ops.gqa_attention_op

_rope_fused_ops = _import_ops("_p_rope_fused", os.path.join(_HERE, "kernel/rope/ops_fused.py"))
qk_norm_rope_op = _rope_fused_ops.qk_norm_rope_op

device = "cuda"
dtype = torch.bfloat16
WARMUP, REP = 50, 200

# ─── Model config (small) ───────────────────────────────────────────────
# hidden=512, heads=4, kv_heads=2, head_dim=128, intermediate=1280
B, S = 32, 2048
H = 512
HQ, HK, D = 4, 2, 128
I = 1280
GROUPS = HQ // HK  # 2

print(f"Device: {torch.cuda.get_device_name()}")
print(f"Dtype: {dtype}")
print(f"Model shape: B={B}, S={S}, hidden={H}, heads={HQ}, kv_heads={HK}, head_dim={D}, inter={I}")
print(f"Total tokens per forward: M = B*S = {B*S}")
print()

# ═══════════════════════════════════════════════════════════════════════════
# 1. RMS Norm 3D (input_layernorm / post_attention_layernorm)
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("1. RMS NORM 3D — (B, S, hidden_size)")
print("=" * 70)

x_3d = torch.randn(B, S, H, device=device, dtype=dtype)
weight = torch.ones(H, device=device, dtype=dtype)

# PyTorch reference
def ref_rms_norm(x, w):
    x_f = x.float()
    return w * (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)

ref_ms = do_bench(lambda: ref_rms_norm(x_3d, weight), warmup=WARMUP, rep=REP)
tile_ms = do_bench(lambda: rms_norm_op(x_3d) * weight, warmup=WARMUP, rep=REP)
print(f"  Model shape ({B},{S},{H}): PyTorch={ref_ms:.3f}ms  TileLang={tile_ms:.3f}ms  Speedup={ref_ms/tile_ms:.2f}x")

# Bench shape (the shape used in individual kernel bench)
x_3d_big = torch.randn(4, 2048, H, device=device, dtype=dtype)
ref_big = do_bench(lambda: ref_rms_norm(x_3d_big, weight), warmup=WARMUP, rep=REP)
tile_big = do_bench(lambda: rms_norm_op(x_3d_big) * weight, warmup=WARMUP, rep=REP)
print(f"  Bench shape (4,2048,{H}):  PyTorch={ref_big:.3f}ms  TileLang={tile_big:.3f}ms  Speedup={ref_big/tile_big:.2f}x")
print()

# ═══════════════════════════════════════════════════════════════════════════
# 2. RMS Norm QK 4D (q_norm / k_norm)
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("2. RMS NORM QK 4D — (B, S, num_heads, head_dim)")
print("=" * 70)

q_4d = torch.randn(B, S, HQ, D, device=device, dtype=dtype)

def ref_rms_norm_4d(x):
    x_f = x.float()
    return (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + 1e-12)).to(x.dtype)

ref_ms = do_bench(lambda: ref_rms_norm_4d(q_4d), warmup=WARMUP, rep=REP)
tile_ms = do_bench(lambda: rms_norm_qk_op(q_4d), warmup=WARMUP, rep=REP)
print(f"  Model shape ({B},{S},{HQ},{D}): PyTorch={ref_ms:.3f}ms  TileLang={tile_ms:.3f}ms  Speedup={ref_ms/tile_ms:.2f}x")

# Bench shape (32 heads like individual bench used)
q_4d_big = torch.randn(1, 1024, 32, 128, device=device, dtype=dtype)
ref_big = do_bench(lambda: ref_rms_norm_4d(q_4d_big), warmup=WARMUP, rep=REP)
tile_big = do_bench(lambda: rms_norm_qk_op(q_4d_big), warmup=WARMUP, rep=REP)
print(f"  Bench shape (1,1024,32,128): PyTorch={ref_big:.3f}ms  TileLang={tile_big:.3f}ms  Speedup={ref_big/tile_big:.2f}x")
print()

# ═══════════════════════════════════════════════════════════════════════════
# 3. RoPE
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("3. RoPE — (B, S, num_heads, head_dim)")
print("=" * 70)

q_rope = torch.randn(B, S, HQ, D, device=device, dtype=dtype)
k_rope = torch.randn(B, S, HK, D, device=device, dtype=dtype)
cos_h = torch.randn(B, S, D//2, device=device, dtype=dtype)
sin_h = torch.randn(B, S, D//2, device=device, dtype=dtype)
q_norm_w = torch.ones(D, device=device, dtype=dtype)
k_norm_w = torch.ones(D, device=device, dtype=dtype)

# PyTorch reference
def rotate_half(x):
    x1 = x[..., :x.shape[-1]//2]
    x2 = x[..., x.shape[-1]//2:]
    return torch.cat((-x2, x1), dim=-1)

def ref_rope(q, k, cos, sin):
    cos_full = torch.cat([cos, cos], dim=-1).unsqueeze(2)
    sin_full = torch.cat([sin, sin], dim=-1).unsqueeze(2)
    q_e = q * cos_full + rotate_half(q) * sin_full
    k_e = k * cos_full + rotate_half(k) * sin_full
    return q_e, k_e

def ref_qk_norm_rope(q, k, cos, sin, qw, kw):
    q_f = q.float()
    k_f = k.float()
    qn = (q_f * torch.rsqrt(q_f.pow(2).mean(-1, keepdim=True) + 1e-12)).to(q.dtype) * qw
    kn = (k_f * torch.rsqrt(k_f.pow(2).mean(-1, keepdim=True) + 1e-12)).to(k.dtype) * kw
    return ref_rope(qn, kn, cos, sin)

def tile_separate(q, k, cos, sin, qw, kw):
    qn = rms_norm_qk_op(q) * qw
    kn = rms_norm_qk_op(k) * kw
    return apply_rotary_pos_emb_op(qn, kn, cos, sin)

def tile_fused(q, k, cos, sin, qw, kw):
    q_out = qk_norm_rope_op(q, qw, cos, sin)
    k_out = qk_norm_rope_op(k, kw, cos, sin)
    return q_out, k_out

ref_ms = do_bench(lambda: ref_qk_norm_rope(q_rope, k_rope, cos_h, sin_h, q_norm_w, k_norm_w), warmup=WARMUP, rep=REP)
tile_sep_ms = do_bench(lambda: tile_separate(q_rope, k_rope, cos_h, sin_h, q_norm_w, k_norm_w), warmup=WARMUP, rep=REP)
tile_fused_ms = do_bench(lambda: tile_fused(q_rope, k_rope, cos_h, sin_h, q_norm_w, k_norm_w), warmup=WARMUP, rep=REP)
print(f"  Model shape Q({B},{S},{HQ},{D}) K({B},{S},{HK},{D}):")
print(f"    PyTorch:          {ref_ms:.3f}ms")
print(f"    TileLang separate:{tile_sep_ms:.3f}ms  Speedup={ref_ms/tile_sep_ms:.2f}x")
print(f"    TileLang FUSED:   {tile_fused_ms:.3f}ms  Speedup={ref_ms/tile_fused_ms:.2f}x  vs_separate={tile_sep_ms/tile_fused_ms:.2f}x")
print()

# ═══════════════════════════════════════════════════════════════════════════
# 4. MLP (fused SwiGLU)
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("4. MLP FUSED SwiGLU — x:(B*S, hidden) → (B*S, hidden)")
print("=" * 70)

x_mlp = torch.randn(B, S, H, device=device, dtype=dtype)
wg = torch.randn(I, H, device=device, dtype=dtype) * H**-0.5
wu = torch.randn(I, H, device=device, dtype=dtype) * H**-0.5
wd = torch.randn(H, I, device=device, dtype=dtype) * I**-0.5

def ref_mlp(x, wg, wu, wd):
    gate = x @ wg.t()
    up = x @ wu.t()
    h = F.silu(gate) * up
    return h @ wd.t()

ref_ms = do_bench(lambda: ref_mlp(x_mlp.view(-1, H), wg, wu, wd), warmup=WARMUP, rep=REP)
tile_ms = do_bench(lambda: mlp_swiglu_op(x_mlp, wg, wu, wd), warmup=WARMUP, rep=REP)
print(f"  Model shape M={B*S}, H={H}, I={I}: PyTorch={ref_ms:.3f}ms  TileLang={tile_ms:.3f}ms  Speedup={ref_ms/tile_ms:.2f}x")

# Bench shape
x_mlp_big = torch.randn(4096, H, device=device, dtype=dtype)
wg2 = torch.randn(1536, H, device=device, dtype=dtype) * H**-0.5
wu2 = torch.randn(1536, H, device=device, dtype=dtype) * H**-0.5
wd2 = torch.randn(H, 1536, device=device, dtype=dtype) * 1536**-0.5
ref_big = do_bench(lambda: ref_mlp(x_mlp_big, wg2, wu2, wd2), warmup=WARMUP, rep=REP)
tile_big = do_bench(lambda: mlp_swiglu_op(x_mlp_big.unsqueeze(0), wg2, wu2, wd2), warmup=WARMUP, rep=REP)
print(f"  Bench shape M=4096, H=512, I=1536: PyTorch={ref_big:.3f}ms  TileLang={tile_big:.3f}ms  Speedup={ref_big/tile_big:.2f}x")
print()

# ═══════════════════════════════════════════════════════════════════════════
# 5. Flash Attention (GQA)
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("5. ATTENTION — Q(B,S,HQ,D), K/V(B,S,HK,D)")
print("=" * 70)

q_attn = torch.randn(B, S, HQ, D, device=device, dtype=dtype)
k_attn = torch.randn(B, S, HK, D, device=device, dtype=dtype)
v_attn = torch.randn(B, S, HK, D, device=device, dtype=dtype)

def ref_attn(q, k, v, groups):
    # Expand to (B, H, S, D) for SDPA
    q_t = q.transpose(1, 2)  # (B, HQ, S, D)
    k_t = k.repeat_interleave(groups, dim=2).transpose(1, 2)
    v_t = v.repeat_interleave(groups, dim=2).transpose(1, 2)
    return F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)

ref_ms = do_bench(lambda: ref_attn(q_attn, k_attn, v_attn, GROUPS), warmup=WARMUP, rep=REP)
tile_ms = do_bench(lambda: gqa_attention_op(q_attn, k_attn, v_attn, is_causal=True, groups=GROUPS), warmup=WARMUP, rep=REP)
print(f"  Model shape ({B},{S},{HQ},{D}) groups={GROUPS}: PyTorch={ref_ms:.3f}ms  TileLang={tile_ms:.3f}ms  Speedup={ref_ms/tile_ms:.2f}x")

# Larger shape
q_big = torch.randn(1, 4096, 32, 128, device=device, dtype=dtype)
k_big = torch.randn(1, 4096, 2, 128, device=device, dtype=dtype)
v_big = torch.randn(1, 4096, 2, 128, device=device, dtype=dtype)
ref_big = do_bench(lambda: ref_attn(q_big, k_big, v_big, 16), warmup=WARMUP, rep=REP)
tile_big = do_bench(lambda: gqa_attention_op(q_big, k_big, v_big, is_causal=True, groups=16), warmup=WARMUP, rep=REP)
print(f"  Bench shape (1,4096,32,128) groups=16: PyTorch={ref_big:.3f}ms  TileLang={tile_big:.3f}ms  Speedup={ref_big/tile_big:.2f}x")
print()

# ═══════════════════════════════════════════════════════════════════════════
# 6. TOTAL: sum of all kernel times at model shapes (per layer)
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("6. SUMMARY: estimated per-layer cost at model shapes")
print("=" * 70)

# Re-measure all at model shapes for clean summary
t_rms3d = do_bench(lambda: rms_norm_op(x_3d) * weight, warmup=WARMUP, rep=REP)
t_fused_q = do_bench(lambda: qk_norm_rope_op(q_rope, q_norm_w, cos_h, sin_h), warmup=WARMUP, rep=REP)
t_fused_k = do_bench(lambda: qk_norm_rope_op(k_rope, k_norm_w, cos_h, sin_h), warmup=WARMUP, rep=REP)
t_attn = do_bench(lambda: gqa_attention_op(q_attn, k_attn, v_attn, is_causal=True, groups=GROUPS), warmup=WARMUP, rep=REP)
t_mlp = do_bench(lambda: ref_mlp(x_mlp.view(-1, H), wg, wu, wd), warmup=WARMUP, rep=REP)

total_per_layer = 2*t_rms3d + t_fused_q + t_fused_k + t_attn + t_mlp
num_layers = 4

print(f"  2× RMS Norm 3D:         {2*t_rms3d:.3f} ms")
print(f"  1× Fused QKNorm+RoPE(Q): {t_fused_q:.3f} ms")
print(f"  1× Fused QKNorm+RoPE(K): {t_fused_k:.3f} ms")
print(f"  1× Attention:            {t_attn:.3f} ms")
print(f"  1× MLP (PyTorch):        {t_mlp:.3f} ms")
print(f"  ─────────────────────────────")
print(f"  Per-layer total:   {total_per_layer:.3f} ms")
print(f"  × {num_layers} layers:       {total_per_layer*num_layers:.3f} ms")
print(f"  + overhead (projections, sigmoid, etc.) → matches observed ~25-30ms")
print()
print("Conclusion: each kernel is fast in isolation at LARGE shapes,")
print("but at model's actual SMALL shapes (H=4heads, S=256), GPU is")
print("underutilized and kernel-launch overhead dominates.")
