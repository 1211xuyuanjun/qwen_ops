"""Quick test for rms_norm.py (3D layout, no weight)."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../.."))

import torch
from rms_norm import rms_norm_fwd, rms_norm_bwd, ref_forward, ref_backward
from kernel.util import validate_tensor_match


def test(bsz, seq_len, hidden, block=64, threads=128, eps=1e-6):
    dtype = torch.float16
    x = torch.randn(bsz, seq_len, hidden, device="cuda", dtype=dtype)
    dy = torch.randn_like(x)

    # Forward
    fwd_kernel = rms_norm_fwd.compile(
        hidden_size=hidden, block=block, threads=threads, eps=eps, dtype="float16")
    y_tile = fwd_kernel(x)

    y_ref = ref_forward(x)
    fwd_diff = validate_tensor_match(y_ref, y_tile, tensor_name=f"fwd_{bsz}_{seq_len}_{hidden}", should_raise=False)
    print(f"  Fwd diff: {fwd_diff:.3e}")

    # Backward
    bwd_kernel = rms_norm_bwd.compile(
        hidden_size=hidden, block=block, threads=threads, eps=eps, dtype="float16")
    dx_tile = bwd_kernel(x, dy)

    dx_ref = ref_backward(x, dy)
    dx_diff = validate_tensor_match(dx_ref, dx_tile, tensor_name=f"dx_{bsz}_{seq_len}_{hidden}", should_raise=False)
    print(f"  Dx diff:  {dx_diff:.3e}")

    ok = fwd_diff < 0.02 and dx_diff < 0.02
    status = "OK" if ok else "FAIL"
    print(f"  -> {status}")
    return ok


if __name__ == "__main__":
    cases = [
        (2, 1024, 1024),
        (1, 2048, 2048),
        (4, 512, 4096),
        (1, 4096, 896),   # Qwen3 scale
        (2, 2048, 7168),
    ]
    for bsz, seq, hid in cases:
        print(f"\n({bsz}, {seq}, {hid}):")
        test(bsz, seq, hid)
    print("\nAll done.")
