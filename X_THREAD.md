# Ready-to-Post X Research Note & Thread (`ml-mirages`)

Below are **two ready-to-post formats** using the exact verified numbers from `reproduce_all.py`:
- **Option A:** Single long-form **X Research Note / X Article** (recommended — crisp, high-density, attaches all 3 figures).
- **Option B:** Compact **6-post X Thread** (1 figure per major beat).

**Repository:** `https://github.com/karmicoperator/ml-mirages`

---

## Option A — Long-Form X Research Note (Recommended)

**Title:** Three Frontier-LLM Scaling Mirages We Caught in Our Own GPU Cluster Runs (With All Raw Logs & Verifiers)

Over the last few months we ran hundreds of cluster experiments across three frontier-LLM bets: **pretraining optimizer speedups**, **self-improving coding agents**, and **test-time latent-depth looping**.

In all three campaigns, our first dashboards showed dramatic apparent breakthroughs. In all three, cooldown deconvolution, targeted behavioral probes, or matched-compute Pareto auditing dissolved the headline.

Here is the quantitative autopsy of all three—situated against 2024–2026 work (Tissue et al., Luo et al., Wen et al., SWE-smith, UTBoost, Ouro, Huginn, COCONUT)—with every raw JSON, exact-rational verifier, and figure script public here: https://github.com/karmicoperator/ml-mirages (reproduces locally on CPU in ~20s).

---

### 1. Pretraining Speedups: Multi-Group Cooldowns, Transient Decay $\gamma$, and Steep Sparse LR Basins
`[Attach figures/fig1_pretraining_mirages.png]`

Across 414 FineWeb-10B runs (`38M–124M`) and 9 official `124M` modded-NanoGPT Track-3 optimizer families:

- **2-Group OU-WSD beats single-group Tissue et al. (2024) on 8/9 families (`1.13×–2.53×` lower RMSE; loses only on `SOAPH` `0.75×`) and naive power laws on 9/9 (`5.0×–28.3×`).** On 8-seed `WR #46`, unconstrained RMSE is `2.92 mN` (vs Tissue `6.36 mN`) and recovers relaxation constant $\lambda_S = 22.44$ (matching Muon's momentum age $\mu/(1-\mu)=19$).
- **Strict leak-free OOS cooldown forecast (train $\le 1625 \to$ test $\ge 1750$, $\lambda_S=19$):** Naive power law `110.0 mN`, single-group Tissue `94.7 mN` (fixed $\gamma$) / `28.1 mN` (fitted $\gamma$), **2-group OU-WSD zero-tuning equal split (`1:1`) `13.8 mN` ($R^2 = 0.846$)**, and **disjoint sibling `SOAP-F1` transfer `1.56 mN` ($R^2 = 0.998$)**.
- **Zero-refit counterfactual exposes a schedule-shift mirage:** A 20-step earlier cooldown predicts post-step-1400 loss divergence to `0.437 mN`, proving **67.5%** of an apparent optimizer win was pure cooldown timing. Tail tangents overestimate $\ln M_C$ by **5.69×**.
- **Scale-invariant decay exponent $\gamma = -\frac{d\ln|\ln M|}{d\ln S_1}$ ($\gamma=0$ persistent multiplier, $\gamma=1$ pure additive head-start, independent of $(E,\alpha)$):** On 124M plateau steps `125→250`, gating at $\gamma > 0.5$ retroactively kills **8/9** early curvature/EKFAC/TwinVocab winners ($\gamma \in [1.20, 2.85] \to 1.000\text{–}1.005\times$) while preserving sole survivor `TwinRail` ($\gamma=0.26 \to 1.071\times$, confirmed `1.087×–1.123×` at step 2,480). Cuts OOS $\log M$ RMSE **53.7%** ($R^2=0.956$) across `n=59` pure-optimizer runs.
- **Two more quiet biases:** Below Chinchilla parity ($D/N \approx 2.1$), off-frontier iso-token comparisons distort implied $M_C$ exponents by **1.70×**; and sparse/MoE LR basins have **2.2×–3.0× steeper curvature** ($\kappa_{\text{LR}} = 0.034\text{–}0.046$ vs dense `0.013–0.015`), injecting `±15–25%` bias into single-LR tests.

*(Scope: strictly observational on `38M–124M` FineWeb-10B; no untested `>124M` claims.)*

---

### 2. Coding Agents & RSI: Green-Test Regressions, an Exact L1-Duality Metric Critique, and a Positive Contrast
`[Attach figures/fig2_coding_agent_autopsy.png]`

Across 9 contamination-guarded, pre-registered real-code studies (`0/8` acceleration studies passed) plus an exact-rational metric audit:

- **Localization jumps while verified repair stalls:** On 567 SWE-Smith issues, learned localization jumped **214 → 312/567** ($p=3.28\times 10^{-12}$), while test-verified repairs moved just **15 → 18/567** ($p=0.453$) and slowed (`-0.95 pp`). Multi-repo completion slowed on `8/8` orderings (`2,270` funcs, `-5.84 pp`) and `20/20` projects (`-17.26 pp`).
- **Green pytest suites hide real behavioral regressions:** The sole new adaptive fix (`astroid 33ff2d1`, passing `446` project tests) broke `3/5` `is_subtype` invariants. Longer prompts raised green-pytest passes `2 → 9/110`, yet clean-reference behavioral probes found genuine regressions in **6/7 (85.7%)** newly passing patches.
- **Exact L1-duality metric critique (verified in exact rational arithmetic over 1,800 finite cases & 3,456 sealed jobs):** Starting from a tiny initial gain ($G_1 = 1.57\times 10^{-6}$), a self-composing learner logs **15 straight rounds of ≥1.184× accelerating expected gain** (worst-case certified through round 10) and still **ties fixed greedy** (`0.7313` vs `0.7317`, `59W/59L`, $p=1.0$). Self-editing lost `-0.1145 pp` to a fixed writer with identical memory.
- **Honest positive contrast:** Inside a fixed 16-rule grammar, peer-ranked verified reuse genuinely cut verifier attempts **21.2%–24.3%** (`1,576` / `1,514` vs `2,000` independent & `1,967`/`1,884` scrambled, winning **12/12 seeds** in both orders, $p=0.00049$). Validated reuse efficiency ≠ open-ended RSI.

*(Pipeline-hygiene note in appendix: before blaming the model, audit basic RLVR plumbing too—in our live 35B loop, `54%` of records were silent `0.75` reference fallbacks and `100%` of compiled tasks had a function-vs-`main(` contract mismatch; all replay scripts are bundled as a sanity checklist.)*

---

### 3. Test-Time Latent-Depth Looping: Collapse Rescue ≠ Matched-Compute Scaling
`[Attach figures/fig3_latent_looping_autopsy.png]`

Ouro-1.4B (Zhu et al., 2025) was pretrained at native depth `K=4`, so `K=8/12` tests depth extrapolation. A balanced **1,728-row replay** (`3 arms × 3 depths × 192 items`), `3,319`-item latent-CoT recount, `11/11` TinyLlama studies, and 124M looped MoE pretraining runs showed:

- **Zero deep operating points on the Pareto frontier:** Native `K=4` (`104/192` strict EOS, `7.91 TF/q`, `22.7 min`) strictly dominates all 8 other cells. Extrapolating `K=4→8→12` degrades strict accuracy (`104→98→91`, $p=0.035$) while burning **2.99× FLOPs**, **3.02× unshared per-loop KV** (`1,710` vs `565 MB/q`), and **7.74× RTX-4090 wall-clock** (unshared KV exhausts 24 GB VRAM batching headroom and makes 12 sequential loops bandwidth-bound) for `0.4%` compression. At equal FLOPs, two `K=4` runs union to `118/192` vs `98/192` for `K=8`.
- **Unconstrained gates add zero signal & permissive regex flips the winner:** Gate isolation (`Eq − NoEq`) is null (`+6, -4, +2`, $p\ge 0.39$); multi-depth LoRA alone rescued collapse (`K=4`-only crashed `96→25`). Last-number regex on truncated outputs added `13–24` bogus credits/cell, flipping `K=8` from **`+4` raw to `-4` strict EOS**.
- **Post-hoc latent CoT loses 4/4 times to explicit text CoT:** Looped RLVR `K=8` scored `-3.34 pp` ($p=1.28\times 10^{-4}$) at `2.00×` passes; Qwen-0.5B latent adapters scored `2.4%–9.9%`.
- **Pretrained 124M looped MoE honest balance & phantom-FLOP audit:** From-scratch 124M looped MoE *did* win iso-FLOP FineWeb `val_B` on `3/3` seeds (`3.7788` vs `3.8056`), **but** ran `1.84×` slower wall-clock (`92.2` vs `50.2 min`), gained `+1/69,324` downstream solves `K=4→8`, and hit a **17.4:1 post-hoc routing cliff** (`+0.1035` nats worse at iso-FLOP). A zero-param 3-point geometric contraction estimator predicts `K=8/16/64` loss to `1.30–3.67 mN` OOS—and metering uncounted no-grad equilibrium pre-passes (`2.53×` slower wall-clock) turns apparent nominal speedups into compute losses.

---

### Takeaway
Every major mirage we caught came down to three things: **un-deconvolved multi-group schedules, weak proxies/test suites masquerading as capability, and collapse-rescue baselines evaluated off the matched-compute Pareto frontier.**

All raw logs, exact-rational verifiers, and figure scripts: https://github.com/karmicoperator/ml-mirages

---

## Option B — Compact 6-Post X Thread

**1/6**
Over the past few months we ran hundreds of cluster experiments on 3 frontier-LLM bets: pretraining speedups, self-improving coding agents, and test-time latent-depth looping.

In all 3 campaigns, our first dashboards showed big breakthroughs. In all 3, cooldown deconvolution, behavioral probes, or matched-compute Pareto auditing dissolved the headline.

Here are the 3 autopsies—with all raw JSONs, exact-rational verifiers, and reproduction scripts on GitHub (~20s on CPU): https://github.com/karmicoperator/ml-mirages

**2/6**
**Mirage 1 — Pretraining speedups & multi-group cooldowns** `[Attach fig1_pretraining_mirages.png]`

Across 414 FineWeb-10B runs (`38M–124M`) & 9 official `124M` Track-3 optimizer families:
- Extending Tissue et al. (2024) to a 2-group OU-WSD ODE beats single-group Tissue on **8/9 families** (`1.13×–2.53×`; loses on `SOAPH`) and naive power laws on **9/9** (`5.0×–28.3×`).
- Leak-free OOS cooldown forecast (`WR #46`, $\lambda_S=19$): naive `110 mN`, fixed Tissue `94.7 mN`, fitted Tissue `28.1 mN`, **2-group OU 1:1 prior `13.8 mN` ($R^2=0.846$)**, disjoint `SOAP-F1` transfer **`1.56 mN` ($R^2=0.998$)**.
- Zero-refit proves **67.5%** of an apparent optimizer win was a 20-step cooldown shift (`0.437 mN` RMSE); tail tangents inflate $\ln M_C$ **5.69×**.

**3/6**
How to kill fake early optimizer wins before scaling:

Measure the $(E,\alpha)$-free log-multiplier decay exponent $\gamma = -\frac{d\ln|\ln M|}{d\ln S_1}$:
- $\gamma = 0$: scale-persistent compute multiplier
- $\gamma = 1$: pure additive step head-start

On 124M plateau steps `125→250`, gating at $\gamma > 0.5$ killed **8/9** flashy curvature/EKFAC/TwinVocab winners ($\gamma \in [1.20, 2.85] \to 1.005\times$) while preserving sole survivor `TwinRail` ($\gamma=0.26 \to 1.071\times$, confirmed `1.087×–1.123×` at step 2,480). Cuts OOS $\log M$ RMSE **53.7%** ($R^2=0.956$).
Also watch out: sparse/MoE LR basins are **2.2×–3.0× steeper** than dense (`±15–25%` single-LR bias).

**4/6**
**Mirage 2 — Coding-agent verification gaps & RSI metric critique** `[Attach fig2_coding_agent_autopsy.png]`

Across 9 pre-registered real-code studies (`0/8` accelerated):
- On 567 SWE-Smith issues, learned localization jumped **214 → 312/567** ($p=3.3\times 10^{-12}$), while verified repair stalled **15 → 18/567** ($p=0.453$).
- **6/7 (85.7%)** newly green pytest fixes from longer prompts failed clean-reference behavioral probes (and `astroid 33ff2d1` broke `3/5` invariants behind `446` green tests).
- Exact-rational L1-duality metric critique (`3,456` sealed jobs): from $G_1=1.57\times 10^{-6}$, **15 straight rounds of ≥1.184× acceleration** still **tie fixed greedy** (`0.7313` vs `0.7317`, $p=1.0$).
- Positive contrast: in a fixed 16-rule grammar, peer-ranked reuse genuinely cut verifier trials **21–24%** (`12/12` seeds, $p=0.00049$).

**5/6**
**Mirage 3 — Test-time latent looping** `[Attach fig3_latent_looping_autopsy.png]`

Balanced 1,728-row Ouro-1.4B replay (pretrained at `K=4`; `K=8/12` tests extrapolation):
- Native `K=4` (`104/192` strict EOS) strictly Pareto-dominates all 8 other cells. `K=4→8→12` degrades `104→98→91` (`p=0.035`) at **2.99× FLOPs**, **3.02× unshared KV**, and **7.74× 4090 wall-clock** (`0.4%` compression).
- Gate isolation (`Eq − NoEq`) is null (`p ≥ 0.39`); permissive regex on truncated outputs flipped `K=8` from **`+4` raw to `-4` strict EOS**.
- 4/4 post-hoc latent-CoT arms lost to explicit text CoT (`-3.34 pp` at `2×` passes).

**6/6**
Even when a from-scratch 124M looped MoE *did* win iso-FLOP FineWeb `val_B` on `3/3` seeds (`3.7788` vs `3.8056`), it lost `1.84×` wall-clock, gained `+1/69,324` downstream solves `K=4→8`, and post-hoc depth routing hit a **17.4:1** decode cliff (`+0.1035` nats worse than uniform `K=4`).

And metering uncounted no-grad equilibrium pre-passes (`2.53×` slower wall-clock) turns apparent nominal speedups into compute losses.

Full note, 2024–2026 citations, raw JSONs, exact-rational verifiers & figures: https://github.com/karmicoperator/ml-mirages
