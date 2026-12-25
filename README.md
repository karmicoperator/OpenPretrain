# ML Mirages: Empirical Autopsies of Apparent Gains That Disappear Under Matched Compute, Cooldown Deconvolution, and Strict Verification

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Every week in ML, an early-step optimizer curve looks like a 1.3× speedup, an autonomous coding loop logs thousands of "passing" trajectories, or a looped reasoning model looks like it scales with test-time depth—until someone audits the cooldown schedule, the verifier contract, the regex grader, or the baseline learning rate.

This repository packages **four self-audited empirical autopsies** from our own GPU cluster experiments—with **all raw JSON/CSV logs, sealed exact-rational verification records, standalone checker scripts, and figure generators** included so every number can be reproduced locally in ~20 seconds.

- **Full technical note:** [`RESEARCH_NOTE.md`](RESEARCH_NOTE.md)
- **Ready-to-post X Research Note & Thread:** [`X_THREAD.md`](X_THREAD.md)

---

## Summary of Verified Findings

| # | Mirage Audited | Scale & Evidence Bundled | Headline Illusion Caught | Verified Reality (Recomputed Locally) | Folder |
|---|---|---|---|---|---|
| **1** | **Pretraining Compute-Multiplier Mirages** | 414 FineWeb-10B runs (`38M–124M`), 9 official `124M` Track-3 optimizer families, 161 Wall-2 runs | Early spatial-curvature / cooldown wins (`1.12×–1.25×` at step 125–250; `-2.5 mN` phase shift) | **2-Group Langevin WSD-ODE** beats naive power law **5.0×–28.3×** on 9/9 families (`WR #46`: `2.92 mN`, $\lambda_S=22.44 \approx \mu/(1-\mu)=19$; strict OOS cliff `1.11 mN`, `99.0×` better). Proves **67.5%** of `v13.1 − v13.0` was pure `PA=140→160` cooldown shift (`0.437 mN` zero-refit RMSE); tail tangents inflate $\ln M_C$ **5.69×**; excess-loss elasticity $\chi_{\text{opt}}$ at steps `125→250` kills **8/9** early curvature mirages (`χ ∈ [3.61, 7.20]`) while keeping the sole survivor (`V8D_twin_rail`, `χ=1.56`); sparse LR basins are **2.2×–3.0×** steeper. | [`01_pretraining_mirages/`](01_pretraining_mirages/) |
| **2** | **Self-Improving Coding Agents & RSI** | Live `Qwen4-35B` RLVR queue (`2,077` + `842` records, `18` trainer cycles), 9 pre-registered real-code studies (`567` SWE-Smith + `110` repair-policy issues), exact-rational RSI theorem (`3,456` sealed jobs) | Autonomous coding loops & "exponential self-improvement" | Live queue had **54.0%** (`1,121/2,077`) silent reference substitutions (**100%** `782/782` & `407/407` on C++/Rust/Go; `779`/`405` missing `main(`), **36/36** depth-3 compiled slots overflowing both 512-ans & 704-total caps, and **18/18** rollbacks (`130W/129L`). Across real code: **0/8** pre-registered studies accelerated, old lexical cutoff passed **538/567 (94.9%)** bug replays, and **6/7 (85.7%)** green-pytest patches failed targeted behavioral probes. Exact-rational L1-duality theorem proves **15 consecutive rounds of $\ge 1.184\times$ acceleration** still tie fixed greedy (`p=1.0`), while self-editing loses `-0.1145 pp` to a fixed teacher. *(Contrast: peer-ranked reuse in a finite grammar legitimately cut verifier trials 21–24%, `12/12` seeds.)* | [`02_self_improving_agent_autopsy/`](02_self_improving_agent_autopsy/) |
| **3** | **Post-Hoc & Uniform-Depth Latent Looping** | Balanced `1,728`-row Ouro-1.4B replay (`3 arms × 3 depths × 192 items`), `3,319`-item EqCoT-RLVR recount, TinyLlama `11/11` review, `EqIso-124M` 3-seed paired + halting logs | Deep looping (`K=8/12`) & latent CoT beating matched-compute baselines | **`EqOuro-C2D @ K=4`** (`104/192` strict EOS, `7.91 TF/q`, `22.7m`) strictly Pareto-dominates all 8 other operating points; `K=4→8→12` degrades `104→98→91` (`p=0.0351`) at **2.99× FLOPs**, **7.74× wall-clock**, and `0.4%` compression; unconstrained gate isolation is null (`p ≥ 0.39`); permissive regex flips `Eq_K8 − B1_K8` from `+4` to `-4`. All post-hoc latent-CoT arms lose to explicit CoT (`EqCoT-RLVR` `-3.34 pp` at `2.00×` passes). Even when pretrained `EqIso-124M` wins iso-PFLOP `val_B`, it loses `1.84×` wall-clock, adds `+1/69,324` downstream solves `K=4→8`, and post-hoc routing hits a **17.4:1** cliff (`+0.1035` nats worse). | [`03_latent_looping_autopsy/`](03_latent_looping_autopsy/) |
| **4** | **Meta-Learning Baseline LR Mirage** *(Bonus Vignette)* | Closing record of DFA genome pilot (`GENOME_FINAL.md`, 200 held-out tasks, 4–12 seeds) | "`20`-bit weight-generating genome advantage" & higher "reachability" | **68.8% (`16.89` of `24.55` bits)** came solely from tuning the baseline's own outer LR (`3e-4 → 3e-3`), **21.0% (`5.16` bits)** from 9 GRU gate-bias genes, and only **10.2% (`2.50` bits)** from the weight-generating MLP. Tuning LR flipped `C1+` reachability from **`0/12` → `4/4`**. | [`04_meta_learning_lr_mirage/`](04_meta_learning_lr_mirage/) |

---

## Figures

| Pretraining Mirages & WSD-ODE | Self-Improving Agent Autopsy & RSI Theorem |
|---|---|
| ![Figure 1](figures/fig1_pretraining_mirages.png) | ![Figure 2](figures/fig2_coding_agent_autopsy.png) |

| Latent-Depth Looping Autopsy | Bonus: Meta-Learning Baseline LR Mirage |
|---|---|
| ![Figure 3](figures/fig3_latent_looping_autopsy.png) | ![Figure 4](figures/fig4_genome_lr_mirage.png) |

---

## Reproduce Everything Locally (~20 seconds, CPU only)

```bash
pip install -r requirements.txt
python3 reproduce_all.py
```

`reproduce_all.py` runs all four standalone verification suites (including the pure-stdlib exact-rational RSI L1-duality verifier over `1,800` finite enumeration cases and `3,456` sealed jobs, plus the standalone RLVR queue replay & unit tests) and regenerates all four PNGs in `figures/`.

To run individual modules:
```bash
python3 01_pretraining_mirages/verify_pretraining_mirages.py
python3 02_self_improving_agent_autopsy/verify_agent_autopsy.py
python3 03_latent_looping_autopsy/verify_latent_autopsy.py
python3 04_meta_learning_lr_mirage/verify_genome_mirage.py
```

## Explicit Scope & Limitations

- **Part 1** is an observational analysis strictly scoped to `38M–124M` FineWeb-10B trajectories and official `124M` Track-3 logs. The `1.11 mN` strict OOS cooldown forecast on `WR #46` uses a 4-parameter fixed physical prior ($\lambda_S = 22$ from Muon momentum age, $c_a = 0.85\,c_m$); the unconstrained 6-parameter full-curve fit achieves `2.92 mN` and recovers $\lambda_S = 22.44$. No claims are made about untested $>124\text{M}$ scaling or optimizer world records.
- **Part 2** documents concrete failure modes in our specific RLVR stack and pre-registered single-file Python/SWE-Smith harnesses. It does not prove open-ended self-improvement is impossible; indeed, our finite-grammar control (`sprint_receipt_q.json`) demonstrates clean `-21.2%` to `-24.3%` verifier-trial savings (`12/12` seeds) when teaching efficiency is isolated from search capability.
- **Part 3** audits post-hoc latent CoT, uniform-depth looping on Ouro-1.4B and Recurrent-TinyLlama, and post-hoc depth routing on detached checkpoints (`k_base > 0`). Pretrained `EqIso-Phantom2-IsoPF-124M` *does* achieve a verified 3-seed iso-PFLOP `val_B` win over `18L-AdaptLM` (`3.7788` vs `3.8056`), while losing `1.84×` on wall-clock and failing to scale downstream from `K=4→8`. End-to-end multi-exit adaptive halting remains an open direction.
- **Part 4** bundles the closing pilot record (`GENOME_FINAL.md`) and verification script; the original training checkpoints remain on an archival machine and are not included in this repository.
