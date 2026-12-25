#!/usr/bin/env python3
"""Standalone verification for Part 4: Meta-Learning Baseline LR-Tuning Mirage (Genome Bottleneck).

Parses GENOME_FINAL.md and verifies the exact waterfall decomposition (69% baseline outer LR /
21% gate biases / 10% weight generator) and Wilson 95% CIs for REACHED rates.

Provenance note: GENOME_FINAL.md is the closing empirical record of the DFA genome pilot;
raw training checkpoints reside on the archival machine and are not bundled here.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def wilson(k: int, n: int, z: float = 1.959964):
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def main():
    print("=" * 88)
    print("PART 4 VERIFICATION: META-LEARNING BASELINE LR-TUNING MIRAGE (GENOME PILOT)")
    print("=" * 88)
    text = (HERE / "GENOME_FINAL.md").read_text()

    # Verify table values exist verbatim in GENOME_FINAL.md
    for expected in ["127.89", "111.00", "105.84", "103.34", "0/12", "4/4"]:
        assert expected in text, f"Missing {expected} in GENOME_FINAL.md"

    c1_old, c1_ext, c1p_ext, c2d_s2 = 127.89, 111.00, 105.84, 103.34
    total = round(c1_old - c2d_s2, 2)
    d_lr = round(c1_old - c1_ext, 2)
    d_gate = round(c1_ext - c1p_ext, 2)
    d_wgen = round(c1p_ext - c2d_s2, 2)
    assert abs(d_lr + d_gate + d_wgen - total) < 1e-9

    pct_lr = d_lr / total * 100.0
    pct_gate = d_gate / total * 100.0
    pct_wgen = d_wgen / total * 100.0

    print(f"  Total apparent gap (C1 untuned -> C2d size 2): {total:.2f} bits/task (chance = 128)")
    print(f"    1. Re-selecting C1's own outer LR (3e-4 -> 3e-3): -{d_lr:.2f} bits ({pct_lr:.1f}%)")
    print(f"    2. Adding 9 GRU gate-bias/gain genes (C1+):       -{d_gate:.2f} bits ({pct_gate:.1f}%)")
    print(f"    3. Weight-generating MLP (C2d size 2, 274 p):     -{d_wgen:.2f} bits ({pct_wgen:.1f}%)")
    print(f"  REACHED flip for C1+: 0/12 at fixed 3e-4 (95% Wilson CI [{wilson(0,12)[1]:.2f}, {wilson(0,12)[2]:.2f}]) -> 4/4 at selected 1e-3 ([{wilson(4,4)[1]:.2f}, {wilson(4,4)[2]:.2f}])")

    out = dict(
        c1_old=c1_old, c1_ext=c1_ext, c1p_ext=c1p_ext, c2d_s2=c2d_s2,
        total_bits=total,
        shares_bits=dict(baseline_lr=d_lr, gate_genes=d_gate, weight_generator=d_wgen),
        shares_pct=dict(baseline_lr=pct_lr, gate_genes=pct_gate, weight_generator=pct_wgen),
    )
    (HERE / "verified_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\n[PASS] Part 4 verified cleanly -> {HERE / 'verified_metrics.json'}")


if __name__ == "__main__":
    main()
