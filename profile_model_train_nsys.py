"""Nsight Systems profiling driver: REAL training step, ref vs tile model.

Reproduces the training-step recipe of ``train.py`` (fp32 master weights +
autocast bf16 + GradScaler + SIGReg/inv/CE loss + AdamW + grad clip +
scheduler) on synthetic backbone inputs, so the measured ms/step is directly
comparable with the historical optimization-progression table.

Differences vs train.py: time/freq encoders and the dataloader are skipped —
``inputs_embeds`` / ``position_ids`` are synthesized once on GPU. Everything
from the backbone forward to ``scaler.update()`` is identical.

NVTX ranges per step: fwd / loss / bwd / optim.

Usage (wrapped by nsys)::

    /usr/local/bin/nsys profile --capture-range=cudaProfilerApi \\
        --capture-range-end=stop -f true -o train_tile \\
        conda run -n tile python profile_model_train_nsys.py --model tile
"""

import argparse
import importlib.util
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LinearLR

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


class SIGReg(torch.nn.Module):
    """Copy of train.py's SIGReg loss."""

    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), 256, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ref", "tile"], required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--lmab", type=float, default=0.02)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA required.")
        sys.exit(1)

    path = "model.py" if args.model == "ref" else "model_tilelang.py"
    mod = _load_as(f"_qwen_{args.model}", os.path.join(_HERE, path))
    Model = mod.Qwen3NextModelJepaAlex

    device = "cuda"
    torch.manual_seed(0)
    cfg = make_config(hidden_size=args.hidden, num_layers=args.layers)

    # fp32 master weights, exactly like train.py (autocast handles bf16 compute)
    model = Model(cfg).to(device)
    model.train()
    sigreg = SIGReg().to(device)

    # AdamW with train.py's param grouping (backbone vs classifier)
    backbone = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr": 1e-4, "weight_decay": 0.05},
            {"params": model.classifier.parameters(), "lr": 1e-3, "weight_decay": 1e-7},
        ],
        betas=(0.9, 0.95), eps=1e-8,
    )
    scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=10_000)
    scaler = GradScaler()

    B, S = args.batch, args.seq
    # (b, N=2, t, d) views like train.py: treat batch as B//2 samples x N=2 views
    N = 2
    assert B % N == 0, "batch must be divisible by 2 (two views)"
    x = torch.randn(B, S, cfg.input_size, device=device)
    pos = torch.randint(0, cfg.max_position_embeddings, (4, B, S), device=device)
    y = torch.randint(0, cfg.n_class, (B // N,), device=device)
    y_rep = y.repeat_interleave(N)

    def step():
        with autocast("cuda", dtype=torch.bfloat16):
            torch.cuda.nvtx.range_push("fwd")
            logit, cls, proj = model(inputs_embeds=x, position_ids=pos)
            torch.cuda.nvtx.range_pop()

            torch.cuda.nvtx.range_push("loss")
            proj_v = proj.reshape(B // N, N, -1).transpose(0, 1)
            inv_loss = (proj_v - proj_v.mean(dim=0, keepdim=True)).square().mean()
            sigreg_loss = sigreg(proj_v)
            logit_loss = F.cross_entropy(logit, y_rep)
            lejepa_loss = sigreg_loss * args.lmab + inv_loss * (1 - args.lmab)
            loss = logit_loss + lejepa_loss  # noqa: F841 (kept for parity)
            torch.cuda.nvtx.range_pop()

        optimizer.zero_grad()
        torch.cuda.nvtx.range_push("bwd")
        scaler.scale(lejepa_loss).backward()
        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push("optim")
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        torch.cuda.nvtx.range_pop()

    # ── Warmup OUTSIDE capture (kernel compilation + optimizer state init) ─
    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()

    # ── Profiled region ───────────────────────────────────────────────────
    torch.cuda.profiler.start()
    for _ in range(args.iters):
        torch.cuda.nvtx.range_push(f"{args.model}_step")
        step()
        torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()

    print(f"[{args.model}] profiled {args.iters} TRAIN steps "
          f"shape=(B={B}, S={S}, hidden={args.hidden}, layers={args.layers}) "
          f"recipe=autocast-bf16 + GradScaler + AdamW + clip")


if __name__ == "__main__":
    main()
