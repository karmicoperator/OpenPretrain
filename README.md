# ML Mirages: Empirical Autopsies of Pretraining Speedups, Self-Improving Coding Agents, and Latent-Depth Looping

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Every week in ML, an early-step optimizer curve looks like a 1.3× speedup, a coding-agent loop passes unit tests while silently breaking behavior, or a looped reasoning model looks like it scales with test-time depth—until someone deconvolves the multi-group cooldown schedule, probes clean-reference invariants, or plots the strict matched-compute Pareto frontier.

This repository packages **three self-audited frontier-LLM scaling autopsies** from our own GPU cluster campaigns—with **100% of every reported number recomputed locally from bundled raw JSON/CSV/sealed records** in ~20 seconds on CPU.

- **Full technical note (with 2024–2026 references):** [`RESEARCH_NOTE.md`](RESEARCH_NOTE.md)
- **Ready-to-post X Research Note & Thread:** [`X_THREAD.md`](X_THREAD.md)

---

## Summary of Verified Findings

| # | Mirage Audited | Scale & Raw Evidence Bundled | Headline Illusion Caught | Verified Reality (Recomputed Locally) | Folder |
|---|---|---|---|---|---|
| **1** | **Pretraining Compute-Multiplier Mirages** | 414 FineWeb-10B runs (`38M–124M`), 9 official `124M` Track-3 optimizer families, `161` architecture/LR-sweep runs | Early spatial-curvature / cooldown wins (`1.12×–1.25×` at steps 125–250; 20-step cooldown shift) | **2-Group OU-WSD** beats single-group Tissue et al. (2024) on **8/9** Track-3 families (`1.13×–2.53×`, loses on `SOAPH` `0.75×`) and naive power laws on **9/9** (`5.0×–28.3×`). Strictly leak-free `WR #46` OOS cliff ($\lambda_S=19$): **13.80 mN** (`1:1` prior, $R^2=0.846$) & **1.56 mN** (disjoint `SOAP-F1` ratio, $R^2=0.998$) vs Tissue `94.7 / 28.1 mN` & naive `110.0 mN`. Zero-refit proves **67.5%** of a raw gain was a 20-step cooldown shift (`0.437 mN` RMSE); tail tangents inflate $\ln M_C$ **5.69×**. Scale-invariant decay exponent $\gamma$ at steps `125→250` kills **8/9** curvature mirages ($\gamma \in [1.20, 2.85]$) while keeping sole survivor `TwinRail` ($\gamma=0.26$), cutting OOS $\log M$ RMSE **53.7%** ($R^2=0.956$). Sparse/MoE LR basins are **2.2×–3.0×** steeper. | [`01_pretraining_mirages/`](01_pretraining_mirages/) |
| **2** | **Coding-Agent Verification Gaps & RSI Metric Critique** | 9 pre-registered real-code studies (`567` SWE-Smith + `110` repair-policy issues + behavioral probes), exact-rational L1-duality verifier (`3,456` sealed jobs), finite-grammar control (`12` seeds), plus live 35B RLVR appendix | Green-pytest repairs & "exponential self-improvement" curves | On `567` SWE-Smith issues, learned localization jumped **214 → 312** ($p=3.3\times 10^{-12}$) while verified repair stalled **15 → 18** ($p=0.453$). Extending prompts boosted green-pytest passes `2 → 9/110` yet clean-reference probes caught behavioral regressions in **6/7 (85.7%)** new passes (and `astroid 33ff2d1` broke `3/5` invariants behind `446` green tests). Exact-rational L1-duality proves **15 straight rounds of $\ge 1.184\times$ acceleration** (from $G_1=1.57\times 10^{-6}$) still tie fixed greedy (`0.7313` vs `0.7317`, $p=1.0$), while self-editing loses `-0.1145 pp` to a fixed writer. *Positive contrast:* inside a fixed 16-rule grammar, peer-ranked reuse genuinely cuts verifier trials **21.2%–24.3%** (`12/12` seeds, $p=0.00049$). | [`02_self_improving_agent_autopsy/`](02_self_improving_agent_autopsy/) |
| **3** | **Post-Hoc & Uniform-Depth Latent Looping** | Balanced `1,728`-row Ouro-1.4B replay (`3 arms × 3 depths × 192 items`), `3,319`-item latent-CoT recount, TinyLlama `11/11` studies, `124M` looped MoE 3-seed + routing + geometric depth audit | Deep looping (`K=8/12`) & latent CoT beating matched-compute baselines | Ouro-1.4B (pretrained at `K=4`): native `K=4` (`104/192` strict EOS, `7.91 TF/q`, `22.7m`) strictly Pareto-dominates all 8 other cells; `K=4→8→12` degrades `104→98→91` (`p=0.035`) at **2.99× FLOPs**, **3.02× unshared KV**, and **7.74× 4090 wall-clock** (`0.4%` compression); gate isolation is null (`p ≥ 0.39`); permissive regex flips `K=8` from `+4` to `-4`. All 4 post-hoc latent-CoT arms lose to explicit CoT (`-3.34 pp` at `2.00×` passes). Pretrained 124M looped MoE wins iso-FLOP `val_B` on `3/3` seeds (`3.7788` vs `3.8056`) but loses `1.84×` wall-clock, adds `+1/69,324` solves `K=4→8`, and post-hoc routing hits a **17.4:1** cliff (`+0.1035` nats worse). A 3-point geometric contraction fit predicts `K=8/16/64` loss to `1.30–3.67 mN` OOS; uncounted no-grad pre-passes add `2.53×` wall-clock. | [`03_latent_looping_autopsy/`](03_latent_looping_autopsy/) |

---

## Figures

| Pretraining Mirages & 2-Group OU-WSD | Coding-Agent Verification Gaps & RSI Critique |
|---|---|
| ![Figure 1](figures/fig1_pretraining_mirages.png) | ![Figure 2](figures/fig2_coding_agent_autopsy.png) |

**Test-Time Latent-Depth Looping Autopsy:**

![Figure 3](figures/fig3_latent_looping_autopsy.png)

---

## Reproduce Everything Locally (~20 seconds, CPU only)

```bash
pip install -r requirements.txt
python3 reproduce_all.py
```

`reproduce_all.py` runs all three standalone verification suites against the bundled raw JSON/CSV/sealed records (including the pure-stdlib exact-rational RSI L1-duality verifier over `1,800` finite enumeration cases and `3,456` sealed jobs, plus the appendix RLVR queue replay & unit tests) and regenerates all three PNGs in `figures/`.

To run individual modules:
```bash
python3 01_pretraining_mirages/verify_pretraining_mirages.py
python3 02_self_improving_agent_autopsy/verify_agent_autopsy.py
python3 03_latent_looping_autopsy/verify_latent_autopsy.py
```

## Explicit Scope & Limitations

- **Part 1** is an observational analysis strictly scoped to `38M–124M` FineWeb-10B trajectories and official `124M` Track-3 logs. Out-of-sample `WR #46` cooldown forecasts use strictly leak-free priors ($\lambda_S = 19$ from Muon momentum age, paired with either a zero-tuning `1:1` split or the disjoint `SOAP-F1` ratio `0.832`). No claims are made about untested $>124\text{M}$ scaling or optimizer world records.
- **Part 2** documents concrete failure modes in real-code repair harnesses and finite-horizon RSI gain-ratio metrics. It does not claim open-ended self-improvement is impossible; our finite-grammar control (`sprint_receipt_q.json`) demonstrates clean `-21.2%` to `-24.3%` verifier-trial savings (`12/12` seeds) when verified reuse is isolated from open-ended capability discovery. Pipeline-hygiene logs from our live 35B RLVR factory are included strictly as an appendix sanity checklist.
- **Part 3** evaluates post-training depth extrapolation on Ouro-1.4B (pretrained at `K=4`), post-hoc latent CoT, pretrained looped TinyLlama, and post-hoc depth routing on detached 124M checkpoints. From-scratch 124M looped MoE *does* achieve a verified 3-seed iso-FLOP FineWeb `val_B` win over head-matched `18L` (`3.7788` vs `3.8056`), while losing `1.84×` on wall-clock and failing to scale downstream from `K=4→8`. End-to-end multi-exit adaptive halting with shared KV remains an open direction.
