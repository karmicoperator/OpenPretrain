# Part 4 — The Open-Access Pretraining Dead-End Atlas (23 Killed Ideas)

**Run standalone verification:**
```bash
python3 verify_dead_ends.py
```

Everyone open-sources winning pretraining checkpoints. Almost nobody open-sources the **controlled dead ends** where GPU budgets actually disappear. This module bundles **59 privacy-sanitized raw JSON logs** (plus reads the matched `w2_runs.json` and `m50_sweeps` controls in `01_pretraining_mirages/data/`) verifying **23 pretraining hypotheses that failed head-to-head on FineWeb-10B (`38M–124M`) and Track-3**.

## Included Evidence (`data/`)
- `track1_phase0_3seed.json`, `track1_p1_fineweb_3seed.json`, `track1_p2_fineweb_3seed.json`, `track1_p3b_fineweb_3seed.json` — Multi-seed FineWeb-10B ablations killing `JS`-BSR (`AUROC = 0.566`), `Sampled-K` (`+113.6 mN`), `LoopRMSNorm` (`+48.8 mN`), `Spherical-Euler` (`+59.7 mN`), `Anderson-1` secant backprop (`+487.7 mN` vs U12A), and `SD-Halt` confidence halting (`+14.4 mN`).
- `track1_p5_3k_s46.json`, `track1_p5_9k_hl_s45.json`, `track1_p6_9000_s45.json`, `track1_p7_ckv_9000_s45.json`, `track1_p8a_9k_s45.json`, `track1_p8c_9k_s45.json` — Dynamical-operator and KV-sharing dead ends (`Converged-KV +517.0 mN`, `Shallow-KV +68.5 mN`, `PS-GQA +18.0 mN`, `Helmholtz-Popov +6.1 mN`, `Spiral-Rotor +299.7 mN` `K=64` drift).
- `track1_confirm_n6_fresh.json` & `track1_horizon300m_s45..48.json` — Weight-tying sample-efficiency shrinkage (`-25.3 mN` at 98M tokens shrinking `3.84×` to `-6.6 mN` at 295M tokens at `1.91×` slower wall-clock).
- `lm_return/` (`12` JSONs, 3 seeds × 4 arms) — Discrete codebook snapping (`FCR +742.9 mN`), naive `DeepSup` (`+48.8 mN`), and `UnitNorm` (`+18.9 mN`) vs. matched `P4b-Base`.
- `fe_distill/` (`30` JSONs) — Functional-equivalence self-distillation failing `0/30` runs (`mean 0.59%`, `max 3.33%` vs `3.23%` chance) despite huge non-vanishing step-1 gradients (`up to 503.7`).
- `headroom_phase4_s42.json` — Token-level oracle hindsight selection noise (`G* = 0.318` nats).
- `waveH2_vocab_toy_audit.json` — Small-model `91%`-vocab toy trap (`97.4%` of gain inside embeddings; `BBOnly = -2.76 mN`, 4M wall-clock `M_W = 0.910×`).
- Cross-references `01_pretraining_mirages/data/w2_runs.json` (`Loop-muP +36.0 mN`, `UltraMemPKM +12.8 mN`, `SoftMTP+CausalJEPA +1.6 mN` null at `-34%` throughput, `SelfProg-DeltaLoRA +0.3 mN` null, `SparseEq +416.3 mN` `K=6` spike, `Wide8 +21.0 mN`, `RSPE-v1 3D-MoE ndim==2 bug +54.4 mN`) and `m50_sweeps` (`Embedding-SOAP +44.9 mN`, `Neg-Schatten +18.9 mN`, `DualScale +10.7 mN`).

## Honest Positive Balance
The same FineWeb-10B harness *did* verify genuine wins — including `CausalNullExpertMoE` (`-123 mN` at `<1×` FLOPs), `ExactZipfAdaptLM` (`-24%` to `-33%` FLOPs reinvested into `18L` in `16%` less wall-clock), `MultiGramEngram` (`-34 mN` at `+0.4%` FLOPs), `Prelude Anchor` (`-64 mN` at `0%` FLOPs), and `TwinRail` (`γ = 0.26`) — confirming the dead ends above failed on merit, not because the training harness was broken.
