# Part 1 — Pretraining Compute-Multiplier Mirages & 2-Group OU-WSD

**Run standalone verification:**
```bash
python3 verify_pretraining_mirages.py
```

## Included Evidence (`data/`)
- `track3_official_trajectories.json` — Parsed step-by-step multi-seed validation trajectories for all 9 official `124M` modded-NanoGPT Track-3 optimizer families (`AdamH`, `Shampoo`, `PSGD`, `MuonH`, `NorMuonH`, `TunedMuonH`, `SOAPH`, `SOAP-F1`, `WR #46`), benchmarked against both naive power laws and single-group Tissue et al. (2024).
- `m50_wr_jsons/` — Paired `124M` trajectories (`PR #408` A100 control, paired `phase_advance = 140` vs `160` cooldown-shift comparison).
- `m50_sweeps/`, `m50_norn20s/`, `m50_a100_bench124m/`, `m50_h100_v80_paradigm/`, `m50_h100_diag124m/` — Raw optimizer ablation and trajectory suites (`n = 59` pure-optimizer runs; `n = 118` pooled trajectories).
- `p2_deconvolved_M_opt_reference.json` — Reference deconvolved 124M & 6L ODE parameters and 124M flat-plateau (`step 125 → 250`) suite used by the $(E,\alpha)$-free log-multiplier decay exponent $\gamma$.
- `w2_runs.json` & `wall2_auxiliary/` — `161` `38M–124M` FineWeb-10B runs verifying the `1.70×` off-frontier allocation distortion and `2.2×–3.0×` sparse vs. dense LR-basin curvature $\kappa_{\text{LR}}$ (depth-curve fields in `w2_runs.json` are also read by Part 3).

## Scope Guardrail
Strictly observational analysis over `38M–124M` FineWeb-10B runs. Makes no claims about untested `>124M` scaling, optimizer world records, or unverified future cluster campaigns.
