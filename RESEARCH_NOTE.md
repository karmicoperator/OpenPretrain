# ML Mirages: Empirical Autopsies of Pretraining Speedups, Self-Improving Coding Agents, and Latent-Depth Looping

**Author:** Max Amberg  
**Date:** December 2026  
**Code & Raw Evidence:** [`reproduce_all.py`](reproduce_all.py) (recomputes every number and figure locally on CPU in ~20s)

---

## Abstract

Across four independent research campaigns run on university GPU clusters and local workstations—spanning **414 FineWeb-10B pretraining runs**, **9 pre-registered coding-agent studies plus a live 35B RLVR factory**, a **1,728-row balanced looped-LLM replay plus 11 diagnostic studies**, and a **meta-learning pilot**—we repeatedly encountered dramatic apparent breakthroughs that vanished upon strict matched-compute, schedule-deconvolved, or contract-audited re-evaluation. Rather than quietly burying failed campaigns, this research note documents the exact quantitative anatomy of **four recurring ML mirages**, derives simple mathematical diagnostics that catch them early, and supplies the underlying raw JSON logs, exact-rational verifiers, and recount scripts.

---

## 1. Pretraining Compute-Multiplier Mirages & The 2-Group Langevin WSD-ODE

*Verification script:* [`01_pretraining_mirages/verify_pretraining_mirages.py`](01_pretraining_mirages/verify_pretraining_mirages.py)  
*Scope:* Strictly observational analysis of `38M–124M` FineWeb-10B trajectories and official `124M` modded-NanoGPT Track-3 logs. No untested `>124M` claims or optimizer world-record claims are made.

![Figure 1](figures/fig1_pretraining_mirages.png)

### 1.1 Why Raw Cooldown $\Delta L$ and Instantaneous Slopes Mislead
In warmup–stable–decay (WSD) and multi-group learning-rate schedules (e.g., Muon hidden weights with LR $\eta_m(t)$ and Adam embedding/head weights with LR $\eta_a(t)$), validation loss drops sharply during cooldown because gradient-noise temperature falls—not because optimization bias suddenly accelerated. Reconstructing exact schedules verbatim from source yields the **Warmup-Safe 2-Group Langevin WSD-ODE** in cumulative-LR time $S_{1,g}(t) = \sum_{\tau < t} \eta_g(\tau)$:

$$L(t) \;=\; E_{\text{eff}} \;+\; A\,S_{1,m}(t)^{-\alpha} \;-\; c_m\,S_{2,m}(t) \;-\; c_a\,S_{2,a}(t), \qquad S_{2,g}(t) \equiv 1 - \bar{\eta}_g(t)$$

where $\frac{d\bar{\eta}_g}{dS_{1,g}} = \frac{\eta_g - \bar{\eta}_g}{\lambda_S}$ with $\bar{\eta}_g(0) = \eta_g(0)$.

Four independent empirical checks verify this mechanism:
1. **9/9 Official 124M Track-3 Optimizer Families:** Beats naive power-law fits ($E + At^{-\beta}$) on every family (`AdamH`, `Shampoo`, `PSGD`, `MuonH`, `NorMuonH`, `TunedMuonH`, `SOAPH`, `SOAP-F1`, `WR #46`) by **`5.0×–28.3×`** lower RMSE.
2. **Physical Relaxation Age:** On the 8-seed `WR #46` trajectory (74 checkpoints), the unconstrained 6-parameter fit achieves **`2.92 mN` RMSE ($R^2 = 0.99981$)** and recovers **$\lambda_S = 22.44$**—matching Muon's physical momentum age $\mu/(1-\mu) = 19$ steps. Fixing a 4-parameter physical prior ($\lambda_S = 22, c_a = 0.85\,c_m$) and fitting strictly on steps $\le 1625$ forecasts the entire out-of-sample cooldown cliff ($\ge 1750$) to **`1.11 mN` RMSE ($R^2 = 0.9990$)** vs `109.98 mN` for a naive power law (**`99.0×` lower error**).
3. **Zero-Refit Counterfactual Exposes a Schedule-Shift Mirage:** Applying the `WR #46`-fitted ODE directly (zero refit) to a `PA=140 → PA=160` cooldown shift (`v13.1` vs `v13.0` on H100) predicts post-step-1400 divergence to **`0.437 mN` pre-adjusted RMSE**, proving **`67.5%`** of the raw gap was purely shifted cooldown. Meanwhile, on the only paired control (A100 `s8001`, `PA=140`), `v13.0` differed from `PR #408` by just **`-0.91 mN`** while taking **`+5.8%` longer wall-time** (`16,003s` vs `15,128s`).
4. **Cooldown Slope Distortion $\mathcal{D}_{\text{cool}}(t) = \sigma_{\text{raw}}(t)/\sigma_{\text{true}}(t)$:** Exact `1.00×` on plateau, surges to **`2.30×`** during the dual Muon+Adam cliff (raw tangents *underestimate* $\ln M_C$ by `2.3×`—or *overestimate* by `2.3×` when schedules are phase-mismatched), and collapses to **`0.176×`** in the zero-LR tail (raw tangents **overestimate $\ln M_C$ by `5.69×`**).

### 1.2 Excess-Loss Elasticity $\chi_{\text{opt}}$ Kills 8/9 Early Optimizer Mirages
An additive step head-start $L_1(D) = L_0(D + \Delta D_0)$ creates a huge early loss gap that decays as $M_C(D) = 1 + \Delta D_0 / D \to 1$. In excess-loss coordinates $u(t) = L_0(t) - E$, its elasticity $\chi = \frac{d\ln|\Delta L|}{d\ln u}$ sits near **$1 + 1/\beta \approx 5.9$**, whereas a genuine scale-persistent compute multiplier $L_1(D) = L_0(M_C D)$ obeys **$\chi = 1$**.

- **10×-Horizon Retrospective Test (`124M`, steps `125 → 250` predicting `2,480`):** Among 9 early positive optimizer variants on `WR #46`, **8/9** spatial-curvature / EKFAC / TwinVocab stacks fell at **$\chi_{\text{opt}} \in [3.61, 7.20]$**, projecting `1.000×–1.005×` at step `2,480` (confirmed by full-run `v13.0/v13.1 = 1.005×`). The **sole** passing candidate (`V8D_twin_rail_250st`, `χ_opt = 1.56 <= 2.0`) projected `1.071×`—confirmed at `2,480` steps by `PR #408` Bi-Maxwell (`1.087×–1.123×`).
- **Out-of-Sample Accuracy:** Across all `n = 59` M50 pure-optimizer suites (Cohort B), deconvolved $M_{S_1} + \chi_{\text{opt}}$ cuts out-of-sample $\log M_{S_1}$ RMSE by **`53.1%`** (`0.0268 → 0.0126`, **$R^2 = 0.955$**); across all `n = 118` pooled trajectories, it cuts RMSE by **`35.4%`** (`Spearman = 0.945`).

### 1.3 Three Additional Pretraining Distortions Verified on `161` Wall-2 Runs
- **Off-Frontier Allocation Distortion (`1.70×`):** Below Chinchilla parity (`D/N ≈ 2.1`), fixed-$N$ token elasticity ($\varepsilon_D = 0.2305$) exceeds fixed-$D$ FLOP elasticity ($\varepsilon_C|_D = 0.1353$) by `1.70×`. At identical `80 PF`, `B1-Dense (38.4M × 6k)` beats `B2-2xFLOP (101.8M × 3k)` by `-0.080` nats; converting $\Delta L$ against an iso-token larger baseline inflates implied $M_C$ exponentially.
- **Sparse LR-Basin Curvature (`2.2×–3.0×` Steeper):** Dense models share scale-invariant curvature $\kappa_{\text{LR}} = \partial^2 L / \partial(\ln\eta)^2 \approx 0.015$ (`38M: 0.0154`, `101M: 0.0151`), whereas sparse/MoE models jump to **`0.0338–0.0462`** with `~2.5×` lower optimal $\eta^*$. Single-LR comparisons inject predictable `±15–25%` $M_C$ bias.
- **Zero-Parameter 3-Point Banach Depth Estimator:** Using only $(L_3, L_4, L_6)$, $\rho_{\text{eff}} = \frac{-1+\sqrt{1+4(L_4-L_6)/(L_3-L_4)}}{2}$ forecasts out-of-depth loss across `n = 31` non-exploding looped runs with **`1.30 mN` (`K=8`), `1.94 mN` (`K=16`), and `3.67 mN` (`K=64`)** RMSE—and exposes hidden no-grad equilibrium pre-passes ($k_{\text{pre}} = 10.4$) that turn `EqIso-PureCore`'s apparent `1.24×` nominal gain into **`0.71×`** true compute (`0.47×` wall-clock).

---

## 2. Why Self-Improving Coding Agents Fake Progress (& An Exact RSI Bound)

*Verification script:* [`02_self_improving_agent_autopsy/verify_agent_autopsy.py`](02_self_improving_agent_autopsy/verify_agent_autopsy.py)  
*Exact-rational theorem:* [`02_self_improving_agent_autopsy/rsi_theorem/general-theorem.md`](02_self_improving_agent_autopsy/rsi_theorem/general-theorem.md)

![Figure 2](figures/fig2_coding_agent_autopsy.png)

### 2.1 Live 35B RLVR Factory Forensics
Auditing our own live `Qwen4-35B-A3B-FP8` asynchronous rollout/trainer loop (`325` waves, `2,077` published records + `842`-record follow-up + `18` trainer decisions) uncovered five compounding ways a self-improving coding loop manufactures phantom training data:
1. **Silent Reference Substitution:** **`1,121 / 2,077` (`54.0%`)** of published training pairs were silent fallbacks to generator reference solutions stamped with a synthetic `0.75` score—not genuine model recoveries.
2. **100% Compiled-Language Contract Mismatch:** Across C++, Rust, and Go, **`782 / 782` (`100%`)** initial pairs (and **`407 / 407`** follow-up pairs) were reference substitutions because prompts requested a *function* while the verifier compiled a *standalone executable* (`779 / 782` and `405 / 407` failing outputs contained no `main(`).
3. **100% Depth-3 Token Truncation:** Reconstructing the first three completed trainer draws (`36` compiled slots) showed **`36 / 36`** overflowed *both* the `512`-token answer budget and `704`-token training window (`11/36` cut mid-function). Moving fixed boilerplate into a verifier wrapper restores `28 / 36` within both caps and cuts reference answer tokens by **`42.8%`** (`217,429 → 124,310`).
4. **Zero Net Neural Promotion:** All **`18 / 18`** audited trainer cycles rolled back (`130` gains vs `129` losses across `16` paired decisions).

### 2.2 Nine Pre-Registered Real-Code Studies: Verifier & Reward Traps
Across nine contamination-guarded, pre-registered real-code studies (`0 / 8` acceleration studies passed):
- **Lexical Reward Collapse (Study 7, `567` SWE-Smith issues):** At the old `0.65` lexical cutoff, **`538 / 567` (`94.9%`)** verbatim *bug replays* passed while only `389 / 567` real repairs passed. With real test execution, learned localization jumped strongly (`214 → 312/567`, $p = 3.28 \times 10^{-12}$), but verified repairs moved only `15 → 18/567` ($p = 0.453$) and slowed (`late − early = -0.95 pp`).
- **Memory & Self-Practice Stalls (Studies 4, 5, 8, 9):** Real Python completion slowed on `8/8` orders (Study 4, `-5.84 pp`) and `20/20` projects (Study 5, `-17.26 pp`); retrieved verified repairs yielded **`0 / 43`** successful practice retries (Study 8); adaptive function selection finished `3 / 110` vs fixed control `4, 3, 4 / 110` (Study 9).
- **Green Pytest Suites Hide Real Behavioral Bugs (Study 9):** The sole new adaptive pass (`astroid 33ff2d1`, passing `446` project tests) failed **`3 / 5`** targeted `is_subtype` behavioral checks against the clean reference. Extending prompts raised passes from `2 → 9 / 110`, yet targeted behavioral probes exposed real regressions in **`6 / 7` (`85.7%`)** new passes (retained bound methods, writing disabled caches, route-arg crashes, mutating caller dicts, broken second iteration).
- **Honest Positive Contrast (Finite Grammar, Sprint Q):** When we separated *teaching efficiency* from open-ended discovery inside a fixed 16-rule grammar, peer-ranked verified evidence cleanly cut verifier attempts by **`21.2%–24.3%`** (`1,576` forward / `1,514` reverse vs `2,000` independent and `1,967` / `1,884` scrambled, winning **`12 / 12` seeds** in both directions, $p = 0.000488$) while reaching byte-identical libraries.

### 2.3 Exact L1-Duality Theorem: Finite Exponential Acceleration Still Ties Greedy
For any finite family of contexts and learning procedures with policy distributions $p_t$, initial movement $h = p_1 - p_0$, acceleration contrast $d_t = (p_t - p_{t-1}) - \rho(p_{t-1} - p_{t-2})$, and bounded held-out payoffs $q \in [0, 1]^n$ satisfying $h \cdot q \ge a > 0$, acceleration $G_t \ge \rho G_{t-1}$ holds for every admissible payoff vector **if and only if**:

$$B_t(a) \;=\; \max_{\lambda \ge 0}\left[\lambda a - \tfrac{1}{2}\|d_t - \lambda h\|_1\right] \;\ge\; 0$$

Verified in exact rational arithmetic (`rsi_check_bound.py`: `1,800` finite vertex-enumeration cases; `rsi_gain_bound.py`: `3,456` sealed jobs, prefixes `1 / 10 / 15`):
- Even when a self-composing learner achieves **15 consecutive rounds of $\ge 1.184\times$ accelerating expected gain** (certified through round 10 from per-origin first gains alone), it finishes at `0.7313` expected utility—statistically **tying a simple fixed greedy policy** (`0.7317`, `59W / 59L`, exact McNemar $p = 1.0$).
- In Study 53, letting the learner rewrite its own search machinery **underperformed a fixed writer with identical memory** on unfamiliar functions (**`-0.1145 pp`**, 95% CI `[-0.2096, -0.0293]`).

---

## 3. Why Post-Hoc & Uniform-Depth Latent Looping Fails at Matched Compute

*Verification script:* [`03_latent_looping_autopsy/verify_latent_autopsy.py`](03_latent_looping_autopsy/verify_latent_autopsy.py)

![Figure 3](figures/fig3_latent_looping_autopsy.png)

### 3.1 Balanced 1,728-Row Ouro-1.4B Uniform Replay (3 Arms × 3 Depths × 192 Items)
Early evaluations showed `+17 pp` to `+48 pp` wins for equilibrium-gated Ouro-1.4B at `K=8/12` over single-depth baselines—and turned out to be **collapse rescue, not matched-compute intelligence**, compounded by a task-by-depth training bug and permissive grading:
- **Zero Deep Operating Points on the Pareto Frontier:** Across all 9 `(arm, K)` cells (`64` GSM8K, `64` GSM-Symbolic, `64` MATH-500), **`EqOuro-C2D @ K=4`** (`104/192 = 54.17%` strict EOS, `7.91 TF/q`, `22.7 min`) strictly Pareto-dominates all 8 other points on both strict and raw grading.
- **Monotonic Degradation with Depth:** `EqOuro-C2D` falls `104 → 98 → 91 / 192` across `K=4 → 8 → 12` (`K=12 vs K=4`, McNemar $p = 0.0351$) while burning **`2.99×` FLOPs**, **`3.03×` KV**, and **`7.74×` wall-clock** (`175.6` vs `22.7 min`) for just **`0.4%`** token compression (`648 → 645` tokens).
- **Unconstrained Gate Is Statistically Null:** `EqOuro − B1-NoEq` strict EOS is `+6` ($p=0.392$), `-4` ($p=0.585$), and `+2` ($p=0.856$) at `K=4, 8, 12`. Multi-depth LoRA exposure alone drove collapse rescue (`B2-K4-Only` crashed `96 → 76 → 25`), while `99.9%` of unconstrained gate channels violated the contraction inequality $a < \eta$.
- **Permissive Regex Flip:** Last-number fallback on `768`-token truncated (`not_eos`) generations injected `13–24` bogus credits per cell—flipping `Eq_K8 − B1_K8` from **`+4`** raw (`121 vs 117`) to **`-4`** strict EOS (`98 vs 102`).

### 3.2 Post-Hoc Latent CoT, TinyLlama Fixed-Readout Dominance, and Routing Cliffs
- **4/4 Post-Hoc Latent-CoT Methods Lose to Explicit Text CoT:** On `3,319` math items, `EqCoT-RLVR` at `K=8` scored `1,483/3,319 (44.68%)` vs `B1-RLVR-NoLoop` `1,594/3,319 (48.03%)` (**`-3.34 pp`**, $p = 1.28 \times 10^{-4}$, at **`2.00×`** layer passes). Simpler latent-thought adapters collapsed harder (`V10 Qwen-0.5B`: `9.86%`, `EqScratch`: `9.63%`, `CF-VocabEq`: `2.35%`).
- **Pretrained Looped TinyLlama (`11/11` Diagnostic Studies):** `K=2 → 6` accuracy moved `+0.010 pp` (`95% CI [-0.72, +0.74]`); exact rational checks proved **`2,061/2,061` (`R8`)** and **`2,027/2,028` (`R16`)** late misses had a wrong option strictly outranking gold at every late depth; linear hidden-state readers failed `9/11` gates.
- **Honest Balance on Pretrained `EqIso-124M` + The `17.4:1` Post-Hoc Routing Cliff:** Pretraining `EqIso-Phantom2-IsoPF-124M` from scratch *did* beat head-matched `18L-AdaptLM` on `3/3` seeds on FineWeb `val_B` (`3.7788` vs `3.8056`), **but** ran **`1.84×` slower wall-clock** (`92.2` vs `50.2 min`), increased full-vocab inference FLOPs `+18.2%` vs dense, gained **`+1 / 69,324`** (`0.00%`) downstream solves from `K=4 → 8`, and suffered a **`17.4:1` post-hoc routing cliff** (`L(3)−L(4) = 0.157` vs `L(4)−L(8) = 0.009`), making an iso-FLOP post-hoc `DiffRouter` **`+0.1035` nats worse** than uniform `K=4`. Even on a cliff-free `PureCore-124M` checkpoint, Euclidean norm-residual halting achieved **`~0.000`** real gain over the continuous fixed-$K$ envelope.

---

## 4. Bonus Vignette: 69% of a "20-Bit Genome Advantage" Was an Untuned Baseline LR

*Verification script:* [`04_meta_learning_lr_mirage/verify_genome_mirage.py`](04_meta_learning_lr_mirage/verify_genome_mirage.py)  
*Provenance:* Closing empirical record ([`GENOME_FINAL.md`](04_meta_learning_lr_mirage/GENOME_FINAL.md)) of a Baldwinian DFA meta-learning pilot (200 held-out 4–6 state DFA tasks, 64-unit GRU, 10k outer steps). Raw checkpoints remain on an archival machine.

![Figure 4](figures/fig4_genome_lr_mirage.png)

An initial pilot showed a weight-generating MLP genome (`C2d`) saving ~20 bits/task over a 12-parameter hyperparameter baseline (`C1`, `127.89` bits vs chance `128`) and reaching a low-gate-value regime far more often (`4/12, 6/12, 8/12` vs `C1+ 0/12`). Re-running fair per-condition outer-LR grid selection (`1e-4` to `1e-2`) dissolved the headline:
- **`68.8%` (`-16.89` of `-24.55` bits)** came solely from re-selecting `C1`'s own outer LR (`3e-4 → 3e-3`, identical 12 genes).
- **`21.0%` (`-5.16` bits)** came from adding 9 GRU gate-bias/gain genes (`C1+` at `1e-3`).
- **`10.2%` (`-2.50` bits)** remained for the 274-parameter weight-generating MLP (`C2d` size 2).
- `C1+` "reachability" flipped from **`0 / 12`** at fixed `3e-4` to **`4 / 4`** at selected `1e-3`—the entire reachability gap was an outer-LR step-budget artifact.

---

## 5. Practical Kill-Gates We Now Enforce Before Trusting Any ML Result

1. **Pretraining optimizers:** Deconvolve cooldown via a 2-group Langevin WSD-ODE, measure `D_cool(t)`, and **kill any early optimizer tweak with $\chi_{\text{opt}} > 2.0$** on flat-plateau checkpoints. Always compare sparse vs. dense at per-architecture tuned LR (never a single LR) and report **wall-clock $M_W$** alongside iso-parameter token-axis $M_C$.
2. **Self-improving coding agents:** Separate teacher/reference fallbacks from genuine model recoveries (`0%` fallback credit), assert exact prompt-vs-verifier contracts and token-cap headroom before launching RLVR, verify reward functions against *verbatim bug replays*, and run targeted post-score behavioral probes on passing patches.
3. **Test-time latent looping:** Plot the **strict-EOS Pareto frontier** against end-to-end causal FLOPs and real wall-clock (never rely on permissive last-number regex or collapse-rescue baselines), isolate gate ablations from multi-depth training exposure, and measure downstream net fixes (`fixes − regressions`) before claiming test-time scaling.
4. **Meta-learning & baselines:** Tune the baseline's own outer LR on the same extended grid as the challenger before interpreting any capacity or reachability advantage.
