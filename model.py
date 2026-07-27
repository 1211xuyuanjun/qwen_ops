import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        Qwen3RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states

class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class Qwen3VLRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor # fix linting for 'register_buffer'

    def __init__(self, config, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        rope_init_fn = self.compute_default_rope_parameters
        # if self.rope_type != "default":
        #     rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.mrope_section = config.mrope_section

    @staticmethod
    def compute_default_rope_parameters(
        config = None,
        device = None,
        seq_len: int | None = None,
    ) -> tuple["torch.Tensor", float]:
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
            self.inv_freq[None, None, :, None].float().expand(4, position_ids.shape[1], -1, 1).to(x.device)
        ) # (t,x,y,z)
        position_ids_expanded = position_ids[:, :, None, :].float() # shape=(4, batch_size, 1, positions)

        device_type = x.device.type if isinstance(x.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    
    def apply_interleaved_mrope(self, freqs, mrope_section):
        freqs_t = freqs[0]
        for dim, offset in enumerate((1,2,3), start=1):
            length = mrope_section[dim] * 4
            idx = slice(offset, length, 4)
            freqs_t[..., idx] = freqs[dim, ..., idx]

        return freqs_t

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def sdpa_attention_forward(module, query, key, value, attention_mask=None, dropout=0.0, scaling=1.0):
    """Scaled dot-product attention forward (ref, with GQA support)."""
    # GQA: repeat key/value heads to match query head count
    n_rep = getattr(module, 'num_key_value_groups', 1)
    if n_rep > 1:
        batch, num_kv_heads, slen, head_dim = key.shape
        key = key[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
        key = key.reshape(batch, num_kv_heads * n_rep, slen, head_dim)
        value = value[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
        value = value.reshape(batch, num_kv_heads * n_rep, slen, head_dim)

    attn_output = F.scaled_dot_product_attention(
        query, key, value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        is_causal=getattr(module, 'is_causal', False),
        scale=scaling,
    )
    return attn_output, None

class Qwen3NextAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim * 2, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # unlike olmo, only on the head dim!
        self.k_norm = Qwen3RMSNorm(
            self.head_dim, eps=config.rms_norm_eps
        )  # thus post q_norm does not need reshape

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        # attention_interface = eager_attention_forward # or sdpa
        attention_interface = sdpa_attention_forward

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
        )

        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)

        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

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
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_embeddings=position_embeddings,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states



class Qwen3NextModelJepaAlex(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3VLRotaryEmbedding(config=config)
        # Initialize weights and apply final processing

        self.cls_token = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.input_proj = nn.Linear(config.input_size, config.hidden_size)

        self.proj = MLP(
            in_channels=config.hidden_size,
            norm_layer=nn.LayerNorm,
            hidden_channels=[config.proj_hidden_size, config.proj_hidden_size, config.proj_size],
            # activation_layer
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            nn.Linear(config.hidden_size, config.n_class)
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

        # ------ ALL
        batch_size, seq_len, input_size = inputs_embeds.shape

        hidden_states = self.input_proj(inputs_embeds)  
        position_embeddings = self.rotary_emb(hidden_states, position_ids) # position_ids_length = vocab_size + 1

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):

            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
            )

        hidden_states = self.norm(hidden_states)
        # cls_proj = self.cls_proj(hidden_states[:, 0])#[:, 0] # detach   # self.linear(hidden_states)[:, 0]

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
            # self.linear.weight.copy_(self.embed_tokens.weight) 
        
        elif isinstance(model, Qwen3RMSNorm):
            model.weight.data.fill_(1.0)  # ✅ RMSNorm weight=1
        
        elif isinstance(model, nn.BatchNorm1d):
            model.weight.data.fill_(1.0)

    
    def fix_init_weight(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.layers):
            rescale(layer.self_attn.o_proj.weight.data, layer_id + 1)
            rescale(layer.mlp.down_proj.weight.data, layer_id + 1)


class MLP(nn.Module):
    """Simple feed-forward network with LayerNorm and GELU activations.

    Used by :class:`Qwen3NextModelJepaAlex` for the projection head.

    Args:
        in_channels: Input feature dimension.
        norm_layer: Normalisation layer class (e.g. ``nn.LayerNorm``).
        hidden_channels: List of hidden dimensions; the last element is the
            output dimension.
    """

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