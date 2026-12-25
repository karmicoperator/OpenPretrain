# Open-Access Pretraining Autopsies & ML Mirages

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Labs only open-source their winning runs. Almost nobody open-sources the controlled dead ends where GPU budgets actually disappear.**

In the spirit of **open-access pretraining**, this repository releases the raw JSON logs, exact-rational verifiers, and standalone reproduction scripts from **500+ controlled GPU cluster runs** (`38M–124M` FineWeb-10B, official `124M` modded-NanoGPT Track-3 trajectories, real-code RLVR benchmarks, and `1,728`-row looped-LLM replays)—documenting **23 killed pretraining ideas** alongside **3 deep structural ML mirages** so independent researchers and small labs stop re-burning compute on the exact same traps.

**100% of every number and figure reproduces locally on CPU in ~20 seconds (`python3 reproduce_all.py`).**

- **Full technical note (with 2024–2026 references):** [`RESEARCH_NOTE.md`](RESEARCH_NOTE.md)
- **Ready-to-post standard X thread (≤ 280 chars/post):** [`X_THREAD.md`](X_THREAD.md)
- **Complete 23-idea Pretraining Dead-End Atlas:** [`04_pretraining_dead_ends/`](04_pretraining_dead_ends/)

---

## Featured Visual: The Open-Access Pretraining Dead-End Atlas

![Figure 4 — Open-Access Pretraining Dead-End Atlas](figures/fig4_pretraining_dead_ends.png)

---

## Summary of All 4 Verified Modules

| # | Module | Scale & Raw Evidence Bundled | Headline Illusion / Dead Ends Audited | Verified Reality (Recomputed Locally) | Folder |
|---|---|---|---|---|---|
| **1** | **Pretraining Optimizer & Schedule Mirages** | 414 FineWeb-10B runs (`38M–124M`), 9 official `124M` Track-3 families, `161` architecture/LR-sweep runs | Early spatial-curvature / cooldown wins (`1.12×–1.25×` at steps 125–250; 20-step cooldown shift) | **2-Group OU-WSD** beats single-group Tissue et al. (2024) on **8/9** Track-3 families (`1.13×–2.53×`; loses on `SOAPH` `0.75×`) and naive power laws on **9/9** (`5.0×–28.3×`). Strictly leak-free `WR #46` OOS cliff ($\lambda_S=19$): **13.80 mN** (`1:1` prior, $R^2=0.846$) & **1.56 mN** (disjoint `SOAP-F1` ratio, $R^2=0.998$) vs Tissue `94.7 / 28.1 mN` & naive `110.0 mN`. Zero-refit proves **67.5%** of a raw gain was a 20-step cooldown shift (`0.437 mN` RMSE); tail tangents inflate $\ln M_C$ **5.69×**. Decay exponent $\gamma$ at steps `125→250` kills **8/9** curvature mirages ($\gamma \in [1.20, 2.85]$) while keeping sole survivor `TwinRail` ($\gamma=0.26$), cutting OOS $\log M$ RMSE **53.7%** ($R^2=0.956$). Sparse/MoE LR basins are **2.2×–3.0×** steeper. | [`01_pretraining_mirages/`](01_pretraining_mirages/) |
| **2** | **Coding-Agent Verification Gaps & RSI Critique** | 9 pre-registered real-code studies (`567` SWE-Smith + `110` repair-policy issues + behavioral probes), exact-rational L1-duality verifier (`3,456` sealed jobs), finite-grammar control (`12` seeds), live 35B RLVR appendix | Green-pytest repairs & "exponential self-improvement" curves | On `567` SWE-Smith issues, learned localization jumped **214 → 312** ($p=3.3\times 10^{-12}$) while verified repair stalled **15 → 18** ($p=0.453$). Extending prompts boosted green-pytest passes `2 → 9/110` yet clean-reference probes caught behavioral regressions in **6/7 (85.7%)** new passes (`astroid 33ff2d1` broke `3/5` invariants behind `446` green tests). Exact-rational L1-duality proves **15 straight rounds of $\ge 1.184\times$ acceleration** still tie fixed greedy (`0.7313` vs `0.7317`, $p=1.0$), while self-editing loses `-0.1145 pp`. *Positive contrast:* fixed 16-rule grammar peer reuse genuinely cuts verifier trials **21.2%–24.3%** (`12/12` seeds, $p=0.00049$). | [`02_self_improving_agent_autopsy/`](02_self_improving_agent_autopsy/) |
| **3** | **Post-Hoc & Uniform-Depth Latent Looping** | Balanced `1,728`-row Ouro-1.4B replay (`3 arms × 3 depths × 192 items`), `3,319`-item latent-CoT recount, TinyLlama `11/11` studies, `124M` looped MoE 3-seed + routing + geometric depth audit | Deep looping (`K=8/12`) & latent CoT beating matched-compute baselines | Ouro-1.4B (pretrained at `K=4`): native `K=4` (`104/192` strict EOS, `7.91 TF/q`, `22.7m`) strictly Pareto-dominates all 8 deeper cells; `K=4→8→12` degrades `104→98→91` (`p=0.035`) at **2.99× FLOPs**, **3.02× unshared KV**, and **7.74× 4090 wall-clock** (`0.4%` compression); gate isolation is null (`p ≥ 0.39`); permissive regex flips `K=8` from `+4` to `-4`. All 4 post-hoc latent-CoT arms lose to explicit CoT (`-3.34 pp` at `2.00×` passes). Pretrained 124M looped MoE wins iso-FLOP `val_B` (`3/3` seeds) but loses `1.84×` wall-clock, adds `+1/69,324` solves `K=4→8`, and post-hoc routing hits a **17.4:1** cliff (`+0.1035` nats worse). 3-point geometric contraction predicts `K=8/16/64` to `1.30–3.67 mN` OOS; uncounted pre-passes add `2.53×` wall-clock. | [`03_latent_looping_autopsy/`](03_latent_looping_autopsy/) |
| **4** | **Open-Access Pretraining Dead-End Atlas** | **59 privacy-sanitized raw JSON logs** (Phases 0–8, `horizon300m`, `lm_return`, `fe_distill`, `headroom`, `waveH2`) + `w2_runs.json` & `m50_sweeps` controls | **23 hyped pretraining ideas** tested head-to-head on FineWeb-10B (`38M–124M`) | Discrete VQ/FCR (`+742.9 mN`), Converged-KV (`+517.0 mN`, `3.5×` slower), Anderson-1 backprop (`+487.7 mN`), Periodic Phantom `K=6` spike (`+416.3 mN`), Sampled-K (`+113.6 mN`), DiffRouter (`+103.5 mN`), Shallow-KV (`+68.5 mN`), 3D-MoE `ndim==2` bug (`+54.4 mN`), Naive DeepSup (`+48.8 mN`), Embedding-SOAP (`+44.9 mN`), Loop-muP (`+36.0 mN`, `K1==K32`), Coarse Wide8 MoE (`+21.0 mN`), SD-Halt (`+14.4 mN`), UltraMemPKM (`+12.8 mN`), SoftMTP+CausalJEPA (`+1.6 mN` null at `-34%` throughput), SelfProg-DeltaLoRA (`+0.3 mN` null), FE-Distill (`0/30` learned despite `504` grad norm), Weight-tying (`3.84×` shrink `98M→295M`), and Small-model vocab mirage (`97.4%` of gain in embeddings, `M_W=0.91×`). | [`04_pretraining_dead_ends/`](04_pretraining_dead_ends/) |

---

## All Figures

| Pretraining Optimizer & Schedule Mirages | Coding-Agent Verification Gaps & RSI Critique |
|---|---|
| ![Figure 1](figures/fig1_pretraining_mirages.png) | ![Figure 2](figures/fig2_coding_agent_autopsy.png) |

| Test-Time Latent-Depth Looping Autopsy | Open-Access Pretraining Dead-End Atlas (23 Killed Ideas) |
|---|---|
| ![Figure 3](figures/fig3_latent_looping_autopsy.png) | ![Figure 4](figures/fig4_pretraining_dead_ends.png) |

---

## Reproduce Everything Locally (~20 seconds, CPU only)

```bash
pip install -r requirements.txt
python3 reproduce_all.py
```

`reproduce_all.py` runs all four standalone verification suites against the bundled raw JSON/CSV/sealed records (including the 23-idea Pretraining Dead-End Atlas and the pure-stdlib exact-rational RSI L1-duality verifier over `1,800` finite enumeration cases and `3,456` sealed jobs) and regenerates all four PNGs in `figures/`.

To run individual modules:
```bash
python3 01_pretraining_mirages/verify_pretraining_mirages.py
python3 02_self_improving_agent_autopsy/verify_agent_autopsy.py
python3 03_latent_looping_autopsy/verify_latent_autopsy.py
python3 04_pretraining_dead_ends/verify_dead_ends.py
```

## Honest Balance & Scope

- **Why you know the harness wasn't broken:** The exact same `38M–124M` FineWeb-10B harness verified real wins—including `CausalNullExpertMoE` (`-123 mN` at `<1×` FLOPs), `ExactZipfAdaptLM` (`-24%` to `-33%` FLOPs reinvested into `18L` in `16%` less wall-clock), `MultiGramEngram` (`-34 mN` at `+0.4%` FLOPs), `Prelude Anchor` (`-64 mN` at `0%` FLOPs), and `TwinRail` (`γ = 0.26`). The 23 dead ends failed on merit against strong, tuned baselines.
- **Explicit scale caveats:** Parts 1 & 4 are observational analyses scoped to `38M–124M` FineWeb-10B and official `124M` Track-3 logs; no untested `>124M` claims or optimizer world records are made. Part 2 does not claim RSI is impossible (our fixed 16-rule grammar control demonstrates genuine `-21–24%` trial savings). Part 3 evaluates post-training depth extrapolation on Ouro-1.4B (pretrained at `K=4`) and detached post-hoc routing; end-to-end multi-exit halting with shared KV remains open.
