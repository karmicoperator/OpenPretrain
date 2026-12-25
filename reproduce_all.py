#!/usr/bin/env python3
"""Master one-command reproduction script for `ml-mirages`.

Runs all 3 independent verification suites against bundled raw JSON/CSV/sealed records
(including the exact-rational RSI L1-duality verifier), then regenerates all 3 figures.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Part 1: Pretraining Mirages & 2-Group OU-WSD", ROOT / "01_pretraining_mirages/verify_pretraining_mirages.py"),
    ("Part 2: Coding-Agent Verification Gaps & RSI Metric Critique", ROOT / "02_self_improving_agent_autopsy/verify_agent_autopsy.py"),
    ("Part 3: Test-Time Latent-Depth Looping Autopsy", ROOT / "03_latent_looping_autopsy/verify_latent_autopsy.py"),
    ("Figures: Generate all 3 publication figures", ROOT / "generate_figures.py"),
]


def main():
    for label, script in STEPS:
        print(f"\n>>> Running {label} ({script.relative_to(ROOT)})")
        subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)
    print("\n" + "=" * 88)
    print("ALL 3 VERIFICATION SUITES + 3 FIGURES REPRODUCED CLEANLY FROM BUNDLED RAW DATA.")
    print("=" * 88)


if __name__ == "__main__":
    main()
