"""Deep bottleneck analysis of the TileLang model training step.

Attributes every GPU kernel to its NVTX phase (fwd / loss / bwd / optim) via
correlationId -> cudaLaunchKernel -> enclosing NVTX range, then breaks the
opaque TileLang ``kernel_kernel`` instances apart by launch signature
(grid / block / shared memory) so each fused op can be identified.

Usage::

    conda run -n tile python prof_nsys/analyze_tile_deep.py [train_tile.sqlite]
"""
import sqlite3
import sys
from collections import defaultdict

DB = sys.argv[1] if len(sys.argv) > 1 else "prof_nsys/train_tile.sqlite"
STEPS = 10
PHASES = ("fwd", "loss", "bwd", "optim")

con = sqlite3.connect(DB)
cur = con.cursor()

# ── NVTX phase ranges (text may be inline or via textId) ─────────────────
ranges = cur.execute("""
    SELECT e.start, e.end, e.globalTid,
           COALESCE(e.text, s.value) AS name
    FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId = s.id
    WHERE e.eventType = 59 AND e.end IS NOT NULL
""").fetchall()
phase_ranges = [r for r in ranges if r[3] in PHASES]
phase_ranges.sort(key=lambda r: r[0])

# ── Kernels joined with their launch-side runtime record ─────────────────
kernels = cur.execute("""
    SELECT k.start, k.end, s.value,
           k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
           k.staticSharedMemory + k.dynamicSharedMemory,
           r.start, r.globalTid
    FROM CUPTI_ACTIVITY_KIND_KERNEL k
    JOIN StringIds s ON k.shortName = s.id
    JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId = r.correlationId
""").fetchall()
con.close()


def find_phase(t, tid):
    """Innermost phase range containing launch time t.

    Matched by time only: backward kernels are launched from autograd worker
    threads whose tid differs from the main-thread NVTX ranges, but the
    ``bwd`` range brackets the whole (blocking) backward() wall window.
    """
    best, best_len = "other", None
    for s, e, rtid, name in phase_ranges:
        if s <= t <= e:
            if best_len is None or (e - s) < best_len:
                best, best_len = name, e - s
    return best


def cat(name):
    n = name.lower()
    if "flash_bwd" in n:
        return "FlashAttn-bwd"
    if "flash_fwd" in n:
        return "FlashAttn-fwd"
    if name in ("kernel_kernel", "main_kernel") or "tilelang" in n:
        return "TileLang"
    if "gemm" in n or ("cutlass" in n and "flash" not in n):
        return "GEMM"
    if "adam" in n or "multi_tensor" in n:
        return "Optimizer"
    if "copy" in n or "cat" in n:
        return "Copy/Cast"
    if "elementwise" in n or "vectorized" in n or "reduce" in n or "unrolled" in n:
        return "Elementwise/Reduce"
    return "Other"


phase_tot = defaultdict(int)
phase_cat = defaultdict(lambda: defaultdict(int))
phase_kern = defaultdict(lambda: defaultdict(lambda: [0, 0]))   # phase -> name -> [t, n]
tile_sig = defaultdict(lambda: [0, 0])                          # (phase, grid, block, smem) -> [t, n]

for ks, ke, name, gx, gy, gz, bx, by, bz, smem, rs, rtid in kernels:
    dur = ke - ks
    ph = find_phase(rs, rtid)
    phase_tot[ph] += dur
    phase_cat[ph][cat(name)] += dur
    a = phase_kern[ph][name]
    a[0] += dur
    a[1] += 1
    if cat(name) == "TileLang":
        s = tile_sig[(ph, (gx, gy, gz), (bx, by, bz), smem)]
        s[0] += dur
        s[1] += 1

total = sum(phase_tot.values())
print(f"GPU kernel total: {total/1e6/STEPS:.1f} ms/step\n")

print("── Per-phase GPU time ──────────────────────────────────────────")
for ph in list(PHASES) + ["other"]:
    if ph in phase_tot:
        print(f"  {ph:<6} {phase_tot[ph]/1e6/STEPS:8.2f} ms/step ({100*phase_tot[ph]/total:5.1f}%)")

print("\n── Phase x category (ms/step) ──────────────────────────────────")
cats = sorted({c for d in phase_cat.values() for c in d},
              key=lambda c: -sum(d.get(c, 0) for d in phase_cat.values()))
hdr = f"  {'category':<20}" + "".join(f"{p:>9}" for p in PHASES)
print(hdr)
for c in cats:
    row = f"  {c:<20}"
    for p in PHASES:
        row += f"{phase_cat[p].get(c, 0)/1e6/STEPS:9.2f}"
    print(row)

for ph in ("fwd", "bwd", "loss"):
    print(f"\n── Top kernels in [{ph}] ────────────────────────────────────────")
    items = sorted(phase_kern[ph].items(), key=lambda x: -x[1][0])[:10]
    for name, (t, n) in items:
        print(f"  {t/1e6/STEPS:8.2f} ms/step  {n//STEPS:4d}/step  avg {t/n/1e3:7.1f} us  {name[:80]}")

print("\n── TileLang kernel_kernel signatures ───────────────────────────")
print(f"  {'phase':<6} {'grid':<16} {'block':<12} {'smem':>7}  {'ms/step':>8} {'n/step':>7} {'avg_us':>8}")
for (ph, g, b, smem), (t, n) in sorted(tile_sig.items(), key=lambda x: -x[1][0]):
    print(f"  {ph:<6} {str(g):<16} {str(b):<12} {smem:>7}  {t/1e6/STEPS:8.2f} {n//STEPS:7d} {t/n/1e3:8.1f}")
