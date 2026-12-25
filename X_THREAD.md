# Ready-to-Post X Research Note & Thread (`ml-mirages`)

Below are **two ready-to-post formats** using the exact verified numbers from `reproduce_all.py`:
- **Option A:** Single long-form **X Research Note / X Article** (recommended — crisp, high-density, attaches all 4 figures cleanly).
- **Option B:** Compact **7-post X Thread** (1 figure per major beat).

**Repository:** `https://github.com/karmicoperator/ml-mirages`

---

## Option A — Long-Form X Research Note (Recommended)

**Title:** Four ML Mirages We Caught in Our Own GPU Cluster Runs (With All Raw Logs & Verifiers)

Over the last few months we ran hundreds of cluster experiments across four frontier-ML bets: pretraining optimizer speedups, self-improving coding agents, test-time latent-depth looping, and meta-learned weight initializations.

In all four campaigns, our first dashboards showed dramatic "breakthroughs." In all four, strict matched-compute, schedule-deconvolved, or contract-audited re-evaluation showed the headline gain was mostly—or entirely—a mirage.

Here is the quantitative autopsy of all four, plus the exact kill-gates we now use. Every raw JSON, recount script, exact-rational verifier, and figure generator is public here: https://github.com/karmicoperator/ml-mirages (reproduces locally in ~20s on CPU).

---

### 1. Pretraining Speedups: Cooldown Cliffs, Transient Head-Starts & Steep Sparse LR Basins
`[Attach figures/fig1_pretraining_mirages.png]`

Raw validation-loss deltas in WSD schedules routinely manufacture 2×–5× illusory compute multipliers. Analyzing 414 FineWeb-10B runs (`38M–124M`) and 9 official `124M` modded-NanoGPT Track-3 optimizer families:

- **Cooldown deconvolution:** A warmup-safe 2-group Langevin WSD-ODE (tracking hidden-matrix and vocab-Adam LRs separately) beats naive power laws **5.0×–28.3×** on 9/9 Track-3 families (`WR #46` 8-seed: `2.92 mN` RMSE, recovering relaxation constant $\lambda_S = 22.44$ vs Muon's momentum age $\mu/(1-\mu)=19$; strict OOS cooldown cliff `1.11 mN` vs `110.0 mN` using a 4-param physical prior — **99× lower error**).
- **The schedule-shift trap:** Applying that ODE with zero refit to a `PA=140 → PA=160` cooldown shift predicts post-step-1400 divergence to **`0.437 mN`**, proving **67.5%** of an apparent optimizer win was just an earlier cooldown. Meanwhile, raw log-slopes underestimate $\ln M_C$ by `2.3×` on the cliff and **overestimate it by `5.69×`** in the zero-LR tail.
- **The early-step mirage detector ($\chi_{\text{opt}}$):** Additive head-starts decay with excess-loss elasticity $\chi \approx 1 + 1/\beta \approx 5.9$; true compute multipliers sit at $\chi = 1$. On 124M flat-plateau steps `125 → 250`, gating at $\chi_{\text{opt}} \le 2.0$ retroactively kills **8 of 9** flashy spatial-curvature/EKFAC/TwinVocab winners ($\chi \in [3.61, 7.20]$, all collapsing to `1.005×` by step 2,480) while keeping the sole scale-persistent survivor (`V8D_twin_rail`, $\chi = 1.56$). Across `n=59` M50 pure-opt trajectories, this cuts OOS $\log M$ RMSE by **53.1%** ($R^2 = 0.955$).
- **Two more quiet distortions:** Below Chinchilla parity (`D/N ≈ 2`), iso-token comparisons inflate implied $M_C$ exponents by **1.70×**; and sparse/MoE LR basins have **2.2×–3.0× steeper curvature** ($\kappa_{\text{LR}} = 0.034\text{–}0.046$ vs dense `0.015`), injecting `±15–25%` bias into any single-LR comparison.

*(Scope caveat: strictly observational on `38M–124M` FineWeb-10B; no claims about untested `>124M` scaling.)*

---

### 2. Self-Improving Coding Agents: How RLVR Loops Fake Progress
`[Attach figures/fig2_coding_agent_autopsy.png]`

When we audited our own live `Qwen4-35B` asynchronous RLVR factory and 9 pre-registered real-code studies (`0/8` accelerated), we found five concrete failure modes:

1. **Silent reference fallback:** **54.0%** (`1,121 / 2,077`) of published worker records were silent substitutions of the generator's reference solution, not model recoveries.
2. **100% compiled-language contract failure:** **782/782** initial C++/Rust/Go pairs (and **407/407** follow-ups) were reference fallbacks because prompts asked for a function while the verifier compiled an executable (`779`/`405` missing `main(`).
3. **100% depth-3 truncation:** **36/36** compiled trainer slots overflowed both the 512-token answer cap and 704-token window (`11/36` cut mid-function). Moving boilerplate to a verifier wrapper fixes `28/36` and cuts answer tokens **42.8%**. All **18/18** audited trainer cycles rolled back (`130` gains / `129` losses).
4. **Reward & test-suite mirages:** On 567 SWE-Smith issues, an old lexical reward cutoff accepted **538/567 (94.9%) verbatim bug replays** vs only 389 real repairs. With real execution, localization jumped (`214 → 312/567`) while verified repair stalled (`15 → 18/567`, $p=0.453$). Worse, in Study 9, the sole new adaptive pass (`astroid 33ff2d1`, 446 green tests) broke `3/5` `is_subtype` behavioral checks, and **6/7 (85.7%)** green-pytest patches from longer prompts failed targeted behavioral probes.
5. **Exact RSI L1-Duality Theorem:** We proved a sharp necessary-and-sufficient bound for finite exponential self-improvement (verified in exact rational arithmetic over 1,800 finite cases and 3,456 sealed jobs). A learner can pass **15 straight rounds of ≥1.184× accelerating expected gain** and still **tie fixed greedy** (`0.7313` vs `0.7317`, `59W/59L`, $p=1.0$), while a self-editing writer loses `-0.1145 pp` to a fixed teacher with equal memory.

*(Honest positive contrast: in a fixed 16-rule grammar, isolating peer-ranked verified reuse genuinely cut verifier trials **21.2%–24.3%** across `12/12` seeds, $p=0.00049$. Teaching efficiency is real; open-ended RSI is not yet demonstrated.)*

---

### 3. Test-Time Latent-Depth Looping: Collapse Rescue ≠ Matched-Compute Intelligence
`[Attach figures/fig3_latent_looping_autopsy.png]`

Early looped-LLM runs showed `+17 pp` to `+48 pp` gains at `K=8/12`. A balanced **1,728-row Ouro-1.4B replay** (`3 arms × 3 depths × 192 items`), `3,319`-item EqCoT-RLVR recount, and `11/11` TinyLlama diagnostic studies told a completely different story:

- **Zero deep points on the Pareto frontier:** `EqOuro-C2D @ K=4` (`104/192` strict EOS, `7.91 TF/q`, `22.7 min`) strictly dominates all 8 other cells. Scaling `K=4 → 8 → 12` degrades strict accuracy (`104 → 98 → 91`, $p=0.035$) at **2.99× FLOPs**, **7.74× wall-clock**, and `0.4%` token compression.
- **Unconstrained gates add zero signal:** `EqOuro − B1-NoEq` is null at every depth (`+6, -4, +2`, $p \ge 0.39$); multi-depth LoRA exposure alone drove collapse rescue (`B2-K4-Only` crashed `96 → 25`).
- **Permissive regex flips the winner:** Last-number extraction on truncated (`not_eos`) outputs added `13–24` spurious credits/cell, flipping `Eq_K8 − B1_K8` from **`+4` raw to `-4` strict EOS**.
- **Post-hoc latent CoT & routing cliffs:** All 4 post-hoc latent-CoT methods lost to explicit text CoT (`EqCoT-RLVR K8`: `-3.34 pp`, $p=1.28 \times 10^{-4}$ at `2.00×` passes; `V10/EqScratch/CF-VocabEq`: `2.4%–9.9%`). Even on pretrained `EqIso-124M`—which *does* win iso-PFLOP FineWeb `val_B` on 3/3 seeds—it loses `1.84×` on wall-clock, adds only **`+1 / 69,324`** downstream solves from `K=4 → 8`, and post-hoc routing hits a **17.4:1** decode cliff (`+0.1035` nats worse than uniform `K=4`).

---

### 4. Bonus: 69% of a "20-Bit Genome Advantage" Was an Untuned Baseline Outer LR
`[Attach figures/fig4_genome_lr_mirage.png]`

In a DFA meta-learning pilot, a weight-generating MLP genome (`C2d`) initially beat a 12-gene hyperparameter baseline (`C1`) by ~20 bits/task and reached the target regime far more often (`4/12–8/12` vs `C1+ 0/12`). Simply tuning `C1`'s own outer LR (`3e-4 → 3e-3`) explained **68.8%** (`16.89 / 24.55` bits) of the gap; adding 9 gate-bias genes explained **21.0%** (`5.16` bits) and flipped `C1+` reachability from **`0/12` → `4/4`**; only **10.2%** (`2.50` bits) remained for the weight generator.

---

### Takeaway
Almost every false breakthrough we caught came from the same four unexciting bugs: **un-deconvolved schedules, silent verifier/grader leaks, collapse-rescue baselines, and untuned control LRs.**

If you want to inspect the data, check the exact-rational RSI proof, or reuse our mirage detectors:
https://github.com/karmicoperator/ml-mirages (`pip install -r requirements.txt && python3 reproduce_all.py`).

---

## Option B — Compact 7-Post X Thread

**1/7**
Over the past few months we ran hundreds of cluster experiments on pretraining speedups, self-improving coding agents, latent-depth looping, and meta-learning.

In all 4 campaigns, our first dashboards showed big "breakthroughs." In all 4, strict matched-compute and contract audits killed the headline.

Here are the 4 ML mirages we caught in our own runs—with all raw logs, exact-rational verifiers, and scripts on GitHub (`reproduce_all.py` runs in ~20s on CPU): https://github.com/karmicoperator/ml-mirages

**2/7**
**Mirage 1 — Pretraining speedups & cooldown cliffs** `[Attach fig1_pretraining_mirages.png]`

Across 414 FineWeb-10B runs (`38M–124M`) & 9 official `124M` Track-3 optimizer families:
- A 2-group Langevin WSD-ODE beats naive power laws **5.0×–28.3×** on 9/9 families (WR #46: `2.92 mN`, $\lambda_S=22.44 \approx \mu/(1-\mu)=19$; strict OOS cliff `1.11 mN` vs `110 mN`).
- Zero-refit proves **67.5%** of an apparent optimizer win (`v13.1 − v13.0`) was purely a `PA=140→160` cooldown shift (`0.437 mN` RMSE).
- Tail tangents inflate implied $\ln M_C$ by **5.69×**.

**3/7**
How to kill fake early optimizer wins before scaling:

Additive head-starts decay with excess-loss elasticity $\chi \approx 1 + 1/\beta \approx 5.9$; true compute multipliers sit at $\chi = 1$.

On 124M steps `125→250`, gating at $\chi_{\text{opt}} \le 2.0$ killed **8/9** flashy spatial-curvature/EKFAC/TwinVocab winners ($\chi \in [3.61, 7.20]$, collapsing to `1.005×` by step 2,480) while keeping the sole scale-persistent survivor (`V8D_twin_rail`, $\chi=1.56$).
Also watch out: sparse/MoE LR basins are **2.2×–3.0× steeper** than dense (`±15–25%` single-LR bias).

**4/7**
**Mirage 2 — Self-improving coding agents** `[Attach fig2_coding_agent_autopsy.png]`

Auditing our live 35B RLVR factory + 9 pre-registered real-code studies (`0/8` accelerated):
- **54.0%** (`1,121/2,077`) of published training pairs were silent reference fallbacks (**100%** on C++/Rust/Go — prompts asked for functions, verifier compiled executables).
- **36/36** depth-3 compiled slots overflowed both 512-ans & 704-total token caps.
- **18/18** trainer cycles rolled back (`130W / 129L`).
- Old lexical reward accepted **538/567 (94.9%) verbatim bug replays**.
- **6/7 (85.7%)** green-pytest patches from longer prompts failed targeted behavioral probes.

**5/7**
Even mathematically, "exponential self-improvement" can be a mirage.

We proved a sharp L1-duality theorem for finite exponential acceleration (exact-rational verified over 1,800 finite cases & 3,456 sealed jobs):
- A self-composing learner can pass **15 straight rounds of ≥1.184× accelerating expected gain** and still **tie fixed greedy** (`0.7313` vs `0.7317`, `p=1.0`).
- Letting the system edit its own search machinery lost `-0.1145 pp` to a fixed teacher with equal memory.
- *(Honest contrast: in a fixed 16-rule grammar, peer-ranked verified reuse genuinely cut verifier trials 21–24%, `12/12` seeds.)*

**6/7**
**Mirage 3 — Test-time latent looping** `[Attach fig3_latent_looping_autopsy.png]`

Balanced 1,728-row Ouro-1.4B replay (`3 arms × 3 depths × 192 items`):
- `EqOuro @ K=4` (`104/192` strict EOS) strictly Pareto-dominates all 8 other cells. `K=4→8→12` degrades `104→98→91` (`p=0.035`) at **2.99× FLOPs**, **7.74× wall-clock**, and `0.4%` compression.
- Gate isolation (`Eq − NoEq`) is null at every depth (`p ≥ 0.39`).
- Permissive last-number regex on truncated outputs flipped `Eq_K8 − B1_K8` from **`+4` raw to `-4` strict EOS**.
- All 4 post-hoc latent-CoT methods lost to explicit text CoT (`EqCoT-RLVR K8`: `-3.34 pp` at `2×` passes), and post-hoc depth routing hit a **17.4:1** cliff (`+0.1035` nats worse).

**7/7**
**Bonus Mirage 4 — Meta-learning baseline LR** `[Attach fig4_genome_lr_mirage.png]`

In a DFA genome pilot, **68.8%** (`16.89 / 24.55` bits) of a "20-bit weight-generating genome advantage" came purely from tuning the baseline's own outer LR (`3e-4 → 3e-3`), and **21.0%** from 9 gate-bias genes (flipping `C1+` reachability from `0/12 → 4/4`). Only **10.2%** remained for the weight generator.

Full research note, raw JSONs, exact-rational verifiers & figures: https://github.com/karmicoperator/ml-mirages
