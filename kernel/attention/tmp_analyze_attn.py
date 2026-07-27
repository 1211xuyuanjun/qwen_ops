#!/usr/bin/env python3
"""Analyze attention kernels from nsys sqlite + analytical roofline."""
import sqlite3
import sys

DB = sys.argv[1] if len(sys.argv) > 1 else "tmp_nsys_attn.sqlite"

B, S, HQ, HK, D = 32, 2048, 4, 2, 128
CAUSAL = True
BYTES = 2  # bf16

PEAK_TFLOPS = 165.0          # conservative Ada bf16 dense
PEAK_BW_GBS = 864.0          # Ada GDDR6 class


def load_kernels(db):
    con = sqlite3.connect(db)
    cur = con.cursor()
    rows = cur.execute(
        """
        SELECT s.value AS name,
               COUNT(*) AS launches,
               SUM(k.end - k.start) AS total_ns,
               AVG(k.end - k.start) AS avg_ns
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.demangledName = s.id
        GROUP BY s.value
        ORDER BY total_ns DESC
        """
    ).fetchall()
    con.close()
    return rows


def classify(name):
    n = name.lower()
    if "flash_fwd" in n or "flashattn_fwd" in n:
        return "fwd"
    if "prep" in n:
        return "bwd_prep"
    if "flash_bwd" in n or "atomic" in n:
        return "bwd"
    return "other"


def roofline():
    causal = 0.5 if CAUSAL else 1.0
    mm = 2.0 * B * HQ * S * S * D
    qo = B * S * HQ * D * BYTES
    kv = B * S * HK * D * BYTES
    lse = B * HQ * S * 4
    info = {}
    info["fwd"] = dict(flops=2 * mm * causal, bytes=qo + 2 * kv + qo + lse)
    info["bwd_prep"] = dict(flops=B * HQ * S * D * 2, bytes=qo + qo + lse)
    info["bwd"] = dict(
        flops=5 * mm * causal,
        bytes=(qo + 2 * kv + qo + 2 * lse)
              + (B * S * HQ * D * 4)
              + 2 * (B * S * HK * D * 4),
    )
    return info


def main():
    rows = load_kernels(DB)
    rf = roofline()
    agg = {}
    print(f"{'kernel (demangled)':<52} {'launch':>6} {'tot_us':>9} {'avg_us':>9}")
    print("-" * 82)
    for name, launches, tot, avg in rows:
        cat = classify(name)
        agg.setdefault(cat, [0.0, 0, []])
        agg[cat][0] += tot
        agg[cat][1] += launches
        agg[cat][2].append(name)
        short = name if len(name) <= 50 else name[:47] + "..."
        print(f"{short:<52} {launches:>6} {tot/1e3:>9.2f} {avg/1e3:>9.2f}")

    print("\n" + "=" * 82)
    print("ROOFLINE  (peak %.0f TF bf16 / %.0f GB/s, Ada CC8.9)" % (PEAK_TFLOPS, PEAK_BW_GBS))
    print("=" * 82)
    hdr = f"{'cat':<9} {'time_us':>9} {'GFLOP':>8} {'MB':>8} {'AI':>7} {'TFLOPS':>8} {'GB/s':>8} {'%cmp':>6} {'%bw':>6} bound"
    print(hdr)
    print("-" * len(hdr))
    ridge = PEAK_TFLOPS * 1e3 / PEAK_BW_GBS
    total_us = 0.0
    for cat in ["fwd", "bwd_prep", "bwd", "other"]:
        if cat not in agg:
            continue
        t_ns = agg[cat][0]
        t_us = t_ns / 1e3
        total_us += t_us
        if cat in rf:
            fl = rf[cat]["flops"]; by = rf[cat]["bytes"]
            ai = fl / by
            tflops = fl / t_ns / 1e3
            gbs = by / t_ns
            pc = 100 * tflops / PEAK_TFLOPS
            pb = 100 * gbs / PEAK_BW_GBS
            bound = "COMPUTE" if ai > ridge else "MEMORY"
            print(f"{cat:<9} {t_us:>9.2f} {fl/1e9:>8.2f} {by/1e6:>8.1f} {ai:>7.1f} "
                  f"{tflops:>8.1f} {gbs:>8.1f} {pc:>5.1f}% {pb:>5.1f}% {bound}")
        else:
            print(f"{cat:<9} {t_us:>9.2f}  (unclassified)")
    print("-" * len(hdr))
    print(f"{'TOTAL':<9} {total_us:>9.2f} us  (ridge AI = {ridge:.1f} FLOP/byte)")


if __name__ == "__main__":
    main()
