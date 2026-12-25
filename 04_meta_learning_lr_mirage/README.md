# Part 4 — Bonus Vignette: Meta-Learning Baseline LR-Tuning Mirage

**Run standalone verification:**
```bash
python3 verify_genome_mirage.py
```

## Included Evidence & Provenance Note
- `GENOME_FINAL.md` — Unedited closing empirical record of the DFA genome-bottleneck meta-learning pilot (200 held-out 4–6 state DFA tasks, 64-unit GRU, 10k outer Adam steps, 4–12 seeds), decomposing the `24.55`-bit apparent gap into `68.8%` baseline outer-LR selection (`3e-4 → 3e-3`), `21.0%` GRU gate-bias/gain genes (`C1+`), and `10.2%` weight-generating MLP (`C2d`).
- **Provenance disclosure:** Original training checkpoints and raw per-seed run files reside on an archival workstation and are not included in this repository; `verify_genome_mirage.py` verifies the exact arithmetic decomposition and Wilson confidence intervals against `GENOME_FINAL.md`.
