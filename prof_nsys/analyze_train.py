"""Categorize GPU kernel time per training step from nsys sqlite exports."""
import sqlite3
import sys

STEPS = 10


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


def analyze(db):
    con = sqlite3.connect(db)
    cur = con.cursor()
    rows = cur.execute(
        "SELECT s.value, SUM(k.end-k.start), COUNT(*) "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id "
        "GROUP BY s.value").fetchall()
    total = sum(r[1] for r in rows)
    nk = sum(r[2] for r in rows)
    cats = {}
    for name, t, c in rows:
        a = cats.setdefault(cat(name), [0, 0])
        a[0] += t
        a[1] += c
    mc = cur.execute(
        "SELECT COALESCE(SUM(end-start),0) FROM CUPTI_ACTIVITY_KIND_MEMCPY"
    ).fetchone()[0]
    con.close()
    return total, nk, cats, mc


for m in sys.argv[1:] or ["ref", "tile"]:
    total, nk, cats, mc = analyze(f"prof_nsys/train_{m}.sqlite")
    print(f"\n===== {m}: GPU kernel {total/1e6/STEPS:.1f} ms/step, "
          f"{nk//STEPS} kernels/step, memcpy {mc/1e6/STEPS:.3f} ms/step =====")
    for k, (t, c) in sorted(cats.items(), key=lambda x: -x[1][0]):
        print(f"  {k:<20} {t/1e6/STEPS:8.2f} ms/step  ({100*t/total:5.1f}%)  "
              f"{c//STEPS:4d} kernels/step")
