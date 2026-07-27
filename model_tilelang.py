"""TileLang-backed Qwen3 model — drop-in replacement for model.py.

Replaces the following with fused TileLang kernels:
  - RMSNorm (3-D for layers, 4-D for QK heads)
  - SwiGLU MLP (fused gate+up+silu+down)
  - RoPE (rotary position embedding)
  - GQA Flash Attention

All modules share the same state_dict key layout as model.py for seamless
weight transfer.
"""

import importlib.util
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Kernel imports via importlib (avoid collisions from multiple ops.py) ────

_HERE = os.path.dirname(os.path.abspath(__file__))

# Add kernel subdirs so their internal imports (e.g. `from rms_norm import ...`) work
for _subdir in ("rms_norm", "rope", "mlp", "attention", "gate"):
    _p = os.path.join(_HERE, "kernel", _subdir)
    if _p not in sys.path:
        sys.path.insert(0, _p)
_kernel_p = os.path.join(_HERE, "kernel")
if _kernel_p not in sys.path:
    sys.path.insert(0, _kernel_p)


def _import_ops(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_rms_ops = _import_ops("_tile_rms_ops", os.path.join(_HERE, "kernel/rms_norm/ops.py"))
_rms_qk_ops = _import_ops("_tile_rms_qk_ops", os.path.join(_HERE, "kernel/rms_norm/ops_1.py"))
_rope_ops = _import_ops("_tile_rope_ops", os.path.join(_HERE, "kernel/rope/ops.py"))
_rope_fused_ops = _import_ops("_tile_rope_fused_ops", os.path.join(_HERE, "kernel/rope/ops_fused.py"))
_mlp_ops = _import_ops("_tile_mlp_ops", os.path.join(_HERE, "kernel/mlp/ops.py"))
_attn_ops = _import_ops("_tile_attn_ops", os.path.join(_HERE, "kernel/attention/ops.py"))
_rms_w_ops = _import_ops("_tile_rms_w_ops", os.path.join(_HERE, "kernel/rms_norm/ops_w.py"))
_gate_ops = _import_ops("_tile_gate_ops", os.path.join(_HERE, "kernel/gate/ops.py"))

rms_norm_op = _rms_ops.rms_norm_op
rms_norm_w_residual_op = _rms_w_ops.rms_norm_w_residual_op
sigmoid_gate_op = _gate_ops.sigmoid_gate_op
rms_norm_qk_op = _rms_qk_ops.rms_norm_qk_op
swiglu_op = _mlp_ops.swiglu_op
gqa_attention_op = _attn_ops.gqa_attention_op
apply_rotary_pos_emb_op = _rope_ops.apply_rotary_pos_emb_op
qk_norm_rope_op = _rope_fused_ops.qk_norm_rope_op


# ── Model components ────────────────────────────────────────────────────────


class Qwen3RMSNorm(nn.Module):
    """TileLang-backed RMSNorm (same API/state_dict as model.py version)."""

    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # TileLang kernel: (B, S, D) → normalised (B, S, D)
        normed = rms_norm_op(hidden_states)
        return self.weight.to(hidden_states.dtype) * normed

    def forward_residual(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused ``h = x + residual; y = weight * rms_norm(h)``.

        Returns ``(y, h)`` — ``h`` is the updated residual stream.
        """
        # weight folded inside the kernel (no separate `weight * normed` mul)
        y, h = rms_norm_w_residual_op(x, residual, self.weight.to(x.dtype))
        return y, h


class Qwen3MLP(nn.Module):
    """TileLang-backed SwiGLU MLP (fused gate+up+silu kernel + PyTorch down_proj)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x):
        h = swiglu_op(x, self.gate_proj.weight.to(x.dtype), self.up_proj.weight.to(x.dtype))
        return self.down_proj(h)


class Qwen3VLRotaryEmbedding(nn.Module):
    """Rotary embedding (identical to model.py — no kernel needed here)."""
    inv_freq: torch.Tensor

    def __init__(self, config, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config

        rope_init_fn = self.compute_default_rope_parameters
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = config.mrope_section

    @staticmethod
    def compute_default_rope_parameters(config=None, device=None, seq_len=None):
        base = 1e4
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        attention_factor = 1.0
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device, dtype=torch.float) / dim)
        )
        return inv_freq, attention_factor

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float()
            .expand(4, position_ids.shape[1], -1, 1)
            .to(x.device)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
            cos = freqs.cos() * self.attention_scaling
            sin = freqs.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def apply_interleaved_mrope(self, freqs, mrope_section):
        freqs_t = freqs[0]
        for dim, offset in enumerate((1, 2, 3), start=1):
            length = mrope_section[dim] * 4
            idx = slice(offset, length, 4)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t


class Qwen3NextAttention(nn.Module):
    """TileLang-backed GQA attention (same state_dict as model.py)."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim * 2,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, S, _ = hidden_states.shape
        HQ = self.config.num_attention_heads
        HK = self.config.num_key_value_heads
        D = self.head_dim

        # ── Q projection + gate split ─────────────────────────────────────
        qg = self.q_proj(hidden_states).view(B, S, HQ, D * 2)
        query_states, gate = qg[..., :D], qg[..., D:]
        gate = gate.reshape(B, S, -1)  # (B, S, HQ*D)

        # ── K, V projections ──────────────────────────────────────────────
        key_states = self.k_proj(hidden_states).view(B, S, HK, D)
        value_states = self.v_proj(hidden_states).view(B, S, HK, D)

        # ── QK RMS norm + RoPE (FUSED: single kernel) ──────────────────
        cos, sin = position_embeddings  # (B, S, half) — already half-dim from rotary_emb

        query_states = qk_norm_rope_op(query_states, self.q_norm.weight, cos, sin)
        key_states = qk_norm_rope_op(key_states, self.k_norm.weight, cos, sin)

        # ── Flash Attention (B, S, H, D layout) ──────────────────────────
        attn_output = gqa_attention_op(
            query_states, key_states, value_states,
            is_causal=self.is_causal,
            groups=self.num_key_value_groups,
            scaling=self.scaling,
        )

        # ── Gate + output projection ─────────────────────────────────────
        attn_output = attn_output.reshape(B, S, -1).contiguous()
        attn_output = sigmoid_gate_op(attn_output, gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, None


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3NextAttention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 融合残差：input norm 同时完成上一层未完成的 residual add
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm.forward_residual(
                hidden_states, residual)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_embeddings=position_embeddings,
        )

        # 融合残差：post norm 同时完成 attention 的 residual add
        hidden_states, residual = self.post_attention_layernorm.forward_residual(
            hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        # MLP 的 residual add 留给下一层 input norm（或最终 norm）融合
        return hidden_states, residual


class Qwen3NextModelJepaAlex(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3VLRotaryEmbedding(config=config)

        self.cls_token = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.input_proj = nn.Linear(config.input_size, config.hidden_size)

        self.proj = MLP(
            in_channels=config.hidden_size,
            norm_layer=nn.LayerNorm,
            hidden_channels=[config.proj_hidden_size, config.proj_hidden_size, config.proj_size],
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            nn.Linear(config.hidden_size, config.n_class),
        )

        self.config = config
        nn.init.normal_(self.cls_token, std=config.initializer_range)
        self.apply(self._init_weights)
        self.fix_init_weight()

    def forward(
        self,
        inputs_embeds: torch.FloatTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        mask: list[bool] | None = False,
    ):
        batch_size, seq_len, input_size = inputs_embeds.shape

        hidden_states = self.input_proj(inputs_embeds)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        residual = None
        for i, decoder_layer in enumerate(self.layers[:self.config.num_hidden_layers]):
            hidden_states, residual = decoder_layer(
                hidden_states,
                residual=residual,
                position_embeddings=position_embeddings,
            )

        # 最终 norm 融合最后一层 MLP 的 residual add
        hidden_states, _ = self.norm.forward_residual(hidden_states, residual)
        cls = hidden_states.mean(dim=1)
        cls_proj = self.proj(cls)
        logit = self.classifier(cls.detach())

        return logit, cls, cls_proj

    def _init_weights(self, model):
        std = getattr(self.config, "initializer_range", 0.02)
        if isinstance(model, nn.Linear):
            model.weight.data.normal_(mean=0.0, std=std)
            if model.bias is not None:
                model.bias.data.zero_()
        elif isinstance(model, nn.Embedding):
            model.weight.data.normal_(mean=0.0, std=std)
            if model.padding_idx is not None:
                model.weight.data[model.padding_idx].zero_()
        elif isinstance(model, Qwen3RMSNorm):
            model.weight.data.fill_(1.0)
        elif isinstance(model, nn.BatchNorm1d):
            model.weight.data.fill_(1.0)

    def fix_init_weight(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.layers):
            rescale(layer.self_attn.o_proj.weight.data, layer_id + 1)
            rescale(layer.mlp.down_proj.weight.data, layer_id + 1)


class MLP(nn.Module):
    """Projection head MLP (unchanged from model.py)."""

    def __init__(self, in_channels, norm_layer, hidden_channels):
        super().__init__()
        _layers = []
        for h_dim in hidden_channels:
            _layers.append(nn.Linear(in_channels, h_dim))
            if h_dim != hidden_channels[-1]:
                _layers.append(norm_layer(h_dim))
                _layers.append(nn.GELU())
            in_channels = h_dim
        self.net = nn.Sequential(*_layers)

    def forward(self, x):
        return self.net(x)
