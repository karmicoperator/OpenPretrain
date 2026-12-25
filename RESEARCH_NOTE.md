# OpenPretrain — Empirical Studies of Pretraining Speedups, Self-Improving Coding Agents, and Latent-Depth Looping

**Author:** Max Amberg  
**Date:** December 2026  
**Code & Raw Evidence:** [`reproduce_all.py`](reproduce_all.py) (checks the archived comparisons and recreates four figures from saved records on CPU)

---

## Abstract

Across **500+ controlled GPU cluster runs** spanning four open-access empirical campaigns—**414 FineWeb-10B pretraining runs** (`38M–124M`) plus **9 official 124M modded-NanoGPT Track-3 optimizer families**, **9 pre-registered real-code agent studies** plus an **exact-rational recursive self-improvement (RSI) metric audit**, a **1,728-row balanced looped-LLM replay** plus **11 diagnostic studies**, and a **23-idea FineWeb-10B Pretraining Dead-End Atlas**—our initial dashboards repeatedly showed apparent breakthroughs that vanished under cooldown deconvolution, targeted behavioral probing, matched-compute Pareto evaluation, or longer token horizons. Rather than quietly burying failed campaigns, this research note documents the quantitative anatomy of **three structural ML mirages and 23 controlled pretraining dead ends**, situates them against the 2024–2026 literature, derives practical kill-gates, and releases every raw JSON log, exact-rational verifier, and reproduction script.

---

## 1. Pretraining Compute-Multiplier Mirages: Multi-Group Cooldowns, Early Decay $\gamma$, and Sparse LR Basins

*Verification script:* [`01_pretraining_mirages/verify_pretraining_mirages.py`](01_pretraining_mirages/verify_pretraining_mirages.py)  
*Scope:* Strictly observational analysis of `38M–124M` FineWeb-10B trajectories and official `124M` modded-NanoGPT Track-3 logs (Jordan, 2024). No untested `>124M` claims or optimizer world-record claims are made.

![Figure 1](figures/fig1_pretraining_mirages.png)

### 1.1 Extending Cooldown Scaling Laws to Decoupled Multi-Group Schedules
Building on learning-rate annealing scaling laws (Tissue, Wang, & Wang, 2024; Luo et al., 2025; Wen et al., 2024; Schaipp et al., 2025), raw validation-loss drops during warmup–stable–decay (WSD) cooldowns reflect falling gradient-noise temperature rather than accelerated optimization bias. Modern pretraining recipes such as modded-NanoGPT further decouple learning-rate schedules across parameter groups—annealing hidden matrix weights (e.g., Muon, $\eta_m(t)$) on a different timeline than embedding/head weights (Adam, $\eta_a(t)$). Extending Tissue et al. (2024) from a single step-time annealing integral to a **post-warmup 2-group Ornstein–Uhlenbeck (OU) cooldown ODE** in cumulative-LR time $S_{1,g}(t) = \sum_{\tau < t} \eta_g(\tau)$ gives:

$$L(t) \;=\; E_{\text{eff}} \;+\; A\,S_{1,m}(t)^{-\alpha} \;-\; c_m\,S_{2,m}(t) \;-\; c_a\,S_{2,a}(t), \qquad S_{2,g}(t) \equiv 1 - \bar{\eta}_g(t)$$

where $\frac{d\bar{\eta}_g}{dS_{1,g}} = \frac{\eta_g - \bar{\eta}_g}{\lambda_S}$ with $\bar{\eta}_g(0) = \eta_g(0)$, evaluated on post-warmup checkpoints ($t \ge t_{\text{wu}}$).

Four empirical tests against both naive power laws and single-group Tissue et al. (2024) isolate the multi-group effect:
1. **Official 124M Track-3 Optimizer Families (`9` families):** On full post-warmup trajectories, 2-group OU-WSD reduces RMSE by **`5.0×–28.3×`** over naive power laws ($E + At^{-\beta}$) on `9/9` families, and beats **single-group Tissue et al. (2024)** on **`8/9` families (`1.13×–2.53×` lower RMSE)**: `MuonH` (`3.98 → 1.57 mN`, `2.53×`), `AdamH` (`6.58 → 2.63 mN`, `2.50×`), `WR #46` (`6.36 → 2.92 mN`, `2.18×`), `NorMuonH` (`4.46 → 2.14 mN`, `2.08×`), `SOAP-F1` (`6.55 → 3.55 mN`, `1.84×`), `TunedMuonH` (`4.29 → 2.35 mN`, `1.82×`), `PSGD` (`8.97 → 7.12 mN`, `1.26×`), and `Shampoo` (`5.09 → 4.52 mN`, `1.13×`), losing only on `SOAPH` (`6.10 → 8.17 mN`, `0.75×`).
2. **Physical Relaxation Age & Strictly Leak-Free Cooldown Forecast (`8`-Seed `WR #46`):** On the 74-checkpoint 8-seed `WR #46` trajectory, the unconstrained 6-parameter fit achieves **`2.92 mN` RMSE** ($R^2 = 0.99981$, vs Tissue `6.36 mN`) and recovers $\lambda_S = 22.44$—close to Muon's physical momentum age $\mu/(1-\mu) = 19$ steps. To test true out-of-sample cliff forecasting **without parameter leakage**, we fit strictly on steps $\le 1625$ and predict the held-out cooldown cliff ($\ge 1750$) with $\lambda_S$ fixed a priori at `19`:
   - Naive power law: **`109.98 mN`** ($R^2 = -8.82$)
   - Single-group OU-WSD ($\lambda_S = 19$): **`104.47 mN`** ($R^2 = -7.86$)
   - Single-group Tissue et al. (2024): **`94.71 mN`** (fixed $\gamma = 0.99$, $R^2 = -6.28$) / **`28.11 mN`** (freely fitted $\gamma$, $R^2 = +0.358$)
   - **2-Group OU-WSD, zero-tuning symmetric prior** ($c_a = c_m$, zero information from `WR #46`'s cliff): **`13.80 mN`** ($R^2 = +0.846$ — **`6.9×` better than fixed-$\gamma$ Tissue, `2.0×` better than fitted Tissue, `8.0×` better than naive power law**)
   - **2-Group OU-WSD, out-of-family transfer prior** ($c_a/c_m = 0.832$ taken strictly from disjoint sibling family `SOAP-F1`): **`1.56 mN`** ($R^2 = +0.998$ — **`18.0×` better than fitted Tissue, `70.5×` better than naive power law**).
3. **Zero-Refit Counterfactual Exposes a Schedule-Shift Mirage:** Applying the `WR #46`-fitted ODE directly (zero refit) to a paired 20-step earlier cooldown shift after step `1,400` (`phase_advance = 140 → 160`, logs `m50_wr_v131` vs `m50_wr_v13`) predicts post-step-1400 divergence to **`0.437 mN`** pre-adjusted RMSE, proving **`67.5%`** of the raw gain was purely shifted cooldown. On the paired A100 control at matched schedule (`phase_advance = 140`), the candidate differed from the `PR #408` baseline by just **`-0.91 mN`** while taking **`+5.8%` longer wall-time** (`16,003s` vs `15,128s`).
4. **Cooldown Slope Distortion $\mathcal{D}_{\text{cool}}(t) = \sigma_{\text{raw}}(t)/\sigma_{\text{true}}(t)$:** Exact `1.00×` on the constant-LR plateau, surges to **`2.30×`** during the dual cliff, and collapses to **`0.176×`** in the zero-LR tail—meaning raw log-tangent extrapolations in the tail **overestimate implied $\ln M_C$ by `5.69×`**.

### 1.2 Scale-Invariant Log-Multiplier Decay $\gamma$ Kills 8/9 Early Optimizer Mirages
A common optimizer trap—consistent with recent critical evaluations of pretraining optimizers (Wen et al., 2025; Semenov et al., 2025)—is mistaking an additive step head-start $L_1(S_1) = L_0(S_1 + \Delta S_0)$ for a scale-persistent compute multiplier $L_1(S_1) = L_0(M_0 S_1)$. Defining the **$(E,\alpha)$-free log-multiplier decay exponent**:

$$\gamma \;\equiv\; -\frac{d \ln |\ln M_{S_1}|}{d \ln S_1}$$

gives an exact diagnostic that does not depend on fitted scaling exponents $(E, \alpha)$:
- **$\gamma = 0$:** Scale-persistent compute multiplier ($M_{S_1} = M_0 = \text{const}$).
- **$\gamma = 1$:** Pure additive step head-start ($M_{S_1} \approx 1 + \Delta S_0 / S_1 \implies \ln M_{S_1} \propto S_1^{-1}$).
- **$\gamma > 1$:** Faster-than-head-start transient burst (e.g., early curvature conditioning that dissipates rapidly). *(Algebraically, in excess-loss coordinates $u = L_0 - E$, $\gamma = \alpha(\chi_{\text{opt}} - 1)$.)*

- **10×-Horizon Retrospective Kill Test (`124M`, plateau steps `125 → 250` predicting `2,480`):** Among 9 early positive optimizer variants on `WR #46`, gating at **$\gamma > 0.5$** kills **`8 / 9`** spatial-curvature / EKFAC / TwinVocab / SOAPGrad variants, all of which measured **$\gamma \in [1.20, 2.85]$** ($\ge 1.0$) and projected `1.000×–1.005×` by step `2,480` (confirmed by full-run convergence to `1.005×`). The **sole survivor** (`TwinRail`, log `V8D_twin_rail_250st`) measured **$\gamma = 0.26$**, projecting `1.071×`—confirmed at `2,480` steps by the `PR #408` Bi-Maxwell run (`1.087×–1.123×`).
- **Out-of-Sample Accuracy (Unified Shrinkage `0.5` Across All Cohorts):** Across `n = 59` pure-optimizer ablation trajectories, deconvolved $M_{S_1}$ with $\gamma$-decay cuts out-of-sample $\log M_{S_1}$ RMSE by **`53.7%`** (`0.0268 → 0.0124`, **$R^2 = 0.956$**); across all `n = 118` pooled trajectories, it cuts RMSE by **`35.6%`** (`Spearman = 0.946`).

### 1.3 Off-Frontier Allocation (`1.70×`) & Sparse LR-Basin Curvature (`2.2×–3.0×`)
Across `161` additional `38M–124M` FineWeb-10B architecture and LR-sweep runs (`w2_runs.json`), two quiet evaluation biases routinely inflate architecture speedups:
- **Off-Frontier Token vs. Parameter Elasticity (`1.70×`):** Below Chinchilla parity ($D/N \approx 2.1$), fixed-$N$ token elasticity ($\varepsilon_D = 0.2305$) exceeds fixed-$D$ FLOP elasticity ($\varepsilon_C|_D = 0.1353$) by `1.70×`. At identical `80 PF`, a dense `38.4M × 6k` model beats a `101.8M × 3k` model by `-0.080` nats; converting $\Delta L$ against an iso-token larger baseline inflates implied $M_C$ exponentially.
- **Sparse/MoE LR Basins Are `2.2×–3.0×` Steeper:** Echoing MoE hyperparameter sensitivity (Krajewski et al., 2024; Ludziejewski et al., 2025), dense models share near-invariant curvature $\kappa_{\text{LR}} = \partial^2 L / \partial(\ln\eta)^2 \in [0.0127, 0.0154]$, whereas sparse/MoE architectures jump to **`0.0338–0.0462`** with `~2.5×` lower optimal $\eta^*$. Any single-LR comparison between dense and sparse models injects predictable `±15–25%` $M_C$ bias (`+8.1–11.1 mN` penalty for a `2×` LR mismatch vs `+3.1–3.7 mN` on dense).

---

## 2. Coding-Agent Verification Gaps, an Exact RSI Metric Critique, and a Validated Positive Contrast

*Verification script:* [`02_self_improving_agent_autopsy/verify_agent_autopsy.py`](02_self_improving_agent_autopsy/verify_agent_autopsy.py)  
*Exact-rational proof & sealed verifier:* [`02_self_improving_agent_autopsy/rsi_theorem/general-theorem.md`](02_self_improving_agent_autopsy/rsi_theorem/general-theorem.md)

![Figure 2](figures/fig2_coding_agent_autopsy.png)

### 2.1 Real-Code Repair Stalls & Behavioral Regressions Hidden Behind Green Pytest Suites
Recent benchmark audits have warned that weak unit tests and benchmark leakage inflate apparent coding-agent gains (Aleithan et al., 2024; Yang et al., 2025 *SWE-smith*; Yu et al., 2025 *UTBoost*; Baker et al., 2025). Across **nine contamination-guarded, pre-registered real-code studies** (`0 / 8` acceleration studies passed), we observed two sharp failure modes even under full test execution:
1. **Localization Jumps While Verified Repair Stalls (`567` SWE-Smith Issues):** Learned bug localization improved dramatically from **`214 → 312 / 567`** ($p = 3.28 \times 10^{-12}$), yet test-verified repairs moved only **`15 → 18 / 567`** ($p = 0.453$) and slowed over the episode (`late − early = -0.95 pp`). Multi-repo Python completion similarly slowed on `8 / 8` orderings (`2,270` functions across `26` repos, `-5.84 pp`) and `20 / 20` held-out projects (`-17.26 pp`); retrieved verified repairs yielded `0 / 43` successful practice retries, and adaptive function selection scored `3 / 110` vs fixed controls `4, 3, 4 / 110`.
2. **Green Test Suites Mask Behavioral Regressions (`85.7%` Probe Failure Rate):** In the `110`-issue repair-policy study, the sole new adaptive pass (`astroid 33ff2d1`, passing all `446` repository tests) failed **`3 / 5`** targeted `is_subtype` invariant checks against the clean reference. Extending prompts increased green-pytest passes from `2 → 9 / 110` (`+7` new passes), yet targeted behavioral probes against the clean reference exposed genuine regressions in **`6 / 7` (`85.7%`)** of those newly green patches—including retained bound methods, writes to disabled caches, route-argument crashes, caller-dict mutation, and broken second iteration.

### 2.2 Exact L1-Duality Metric Critique: 15 Rounds of Exponential Acceleration Still Tie Fixed Greedy
Recursive self-improvement claims (dating back to Gödel-machine framings; Schmidhuber, 2003) frequently treat consecutive rounds of super-linearly growing gain ($G_t \ge \rho G_{t-1}$, $\rho > 1$) as evidence of genuine compounding capability. We formalize a **metric critique** showing why finite-horizon exponential gain ratios can certify zero edge over a trivial static baseline.

For any finite set of contexts and learning procedures with policy distributions $p_t$, initial lift $h = p_1 - p_0$, acceleration contrast $d_t = (p_t - p_{t-1}) - \rho(p_{t-1} - p_{t-2})$, and bounded held-out payoffs $q \in [0, 1]^n$ satisfying $h \cdot q \ge a > 0$, worst-case acceleration $G_t \ge \rho G_{t-1}$ holds across all admissible payoffs **if and only if**:

$$B_t(a) \;=\; \max_{\lambda \ge 0}\left[\lambda a - \tfrac{1}{2}\|d_t - \lambda h\|_1\right] \;\ge\; 0$$

Verified in pure-stdlib exact rational arithmetic (`rsi_check_bound.py`: `1,800` finite vertex-enumeration cases; `rsi_gain_bound.py`: `3,456` sealed jobs, prefixes `1 / 10 / 15`):
- Starting from a tiny initial gain ($G_1 = 1.57 \times 10^{-6}$), a self-composing learner logs **15 consecutive rounds of $\ge 1.184\times$ accelerating expected gain** (worst-case certified through round `10` from per-origin first gains alone) and still finishes at `0.7313` expected utility—statistically **tying a simple fixed greedy policy** (`0.7317`, `59W / 59L`, exact McNemar $p = 1.0$).
- On unfamiliar functions (`transfer-results.json`), allowing the learner to rewrite its own search machinery **underperformed a fixed writer with identical memory** by **`-0.1145 pp`** (95% CI `[-0.2096, -0.0293]`).

### 2.3 Honest Positive Contrast: Validated Teaching Efficiency in a Fixed Grammar
To separate *search-efficiency reuse* from open-ended self-improvement, we ran a strictly controlled 16-rule finite-grammar test (`sprint_receipt_q.json`, `12` seeds in both forward and reverse task orders, with scrambled-order controls). Peer-ranked verified reuse genuinely reduced verifier attempts by **`21.2%–24.3%`**—from **`2,000`** (independent) and **`1,967` / `1,884`** (scrambled controls) down to **`1,576`** (forward) and **`1,514`** (reverse)—winning **`12 / 12` seeds** in both directions ($p = 0.000488$) while discovering byte-identical libraries. Verified reuse speeds up search inside a fixed grammar; it is not evidence of unbounded RSI.

> **Note on Pipeline Hygiene (Appendix Data Bundled in `data/v23_review/` & `data/v23_followup/`):** Before attributing RLVR stalls to model limits, check basic plumbing. In our own live 35B asynchronous coding RLVR loop (`2,077` published records), `54.0%` (`1,121`) turned out to be silent `0.75`-scored fallbacks to generator reference solutions—including `782/782` (`100%`) of C++/Rust/Go pairs where prompts asked for functions while the verifier compiled standalone executables (`779` missing `main(`)—while `36/36` depth-3 compiled slots overflowed both `512`-answer and `704`-total token caps (a verifier wrapper fixed `28/36` and cut answer tokens `42.8%`), all `18/18` trainer cycles rolled back (`130` gains / `129` losses), and an earlier `0.65` lexical reward cutoff had accepted `538/567` (`94.9%`) verbatim bug replays. These are engineering bugs rather than ML discoveries; we include the exact replay scripts and unit tests in the appendix purely as a sanity checklist.

---

## 3. Why Post-Hoc & Uniform-Depth Latent Looping Fails at Matched Compute

*Verification script:* [`03_latent_looping_autopsy/verify_latent_autopsy.py`](03_latent_looping_autopsy/verify_latent_autopsy.py)

![Figure 3](figures/fig3_latent_looping_autopsy.png)

Looped and recurrent-depth transformers have recently shown strong promise for parameter-efficient reasoning (Zhu et al., 2025 *Ouro*; Geiping et al., 2025 *Huginn*; Saunshi et al., 2025), alongside continuous latent chain-of-thought methods (Hao et al., 2024 *COCONUT*) and critical studies questioning adaptive depth and compositional extrapolation (Popescu et al., 2026; Chandradevan & Ghosh, 2026). Auditing our own looped-LLM campaigns under strict matched-compute accounting uncovered four failure modes.

### 3.1 Balanced 1,728-Row Ouro-1.4B Replay: Collapse Rescue ≠ Matched-Compute Scaling
Ouro-1.4B (Zhu et al., 2025) was pretrained at native loop depth **`K = 4`**, so evaluating at `K = 8, 12` tests **post-training depth extrapolation**. Our initial runs showed `+17 pp` to `+48 pp` gains for equilibrium-gated multi-depth LoRA over a `K=4`-only baseline—which collapsed upon a balanced `1,728`-row replay (`3` arms × `3` depths × `192` paired items: `64` GSM8K, `64` GSM-Symbolic across `13` templates, `64` MATH-500):
- **Zero Deep Operating Points on the Pareto Frontier:** Across all 9 `(arm, K)` cells, the native-depth multi-depth checkpoint **`K = 4`** (`104/192 = 54.17%` strict EOS, `7.91 TF/q`, `22.7 min`) strictly Pareto-dominates every `K=8` and `K=12` point on both strict and raw grading.
- **Monotonic Degradation & Unshared-KV Wall-Clock Tax:** Scaling `K = 4 → 8 → 12` degrades strict EOS accuracy (`104 → 98 → 91 / 192`, McNemar $p = 0.0351$) while burning **`2.99×` FLOPs** (`23.64` vs `7.91 TF/q`), **`3.02×` unshared per-loop KV cache** (`1,710` vs `565 MB/q`), and **`7.74×` wall-clock** (`175.6` vs `22.7 min` on RTX 4090) for just `0.4%` token compression (`648 → 645 → 654` tokens). The superlinear `7.74×` latency jump reflects an architectural systems tax—tripling unshared per-loop KV exhausts 24 GB VRAM decode-batching headroom and turns `12` sequential unshared loops per token severely memory-bandwidth bound—and even if shared KV eliminated that bandwidth multiplier, `K=12` would still burn `2.99×` FLOPs while *losing* `-13` solves. At equal FLOPs (`15.86` vs `15.62 TF/q`), the union of two `K=4` runs solves `118/192` strict vs `98/192` for `K=8`.
- **Gate Isolation Is Statistically Null; Collapse Rescue Was Multi-Depth Exposure:** Comparing gated vs. ungated multi-depth LoRA (`EqOuro-C2D − B1-NoEq`) yields `+6` ($p=0.392$), `-4` ($p=0.585$), and `+2` ($p=0.856$) at `K=4, 8, 12`, while `99.9%` of unconstrained gate channels violated the contraction condition $a < \eta$. Multi-depth exposure alone rescued extrapolation collapse (`K=4`-only control crashed `96 → 76 → 25`).
- **Permissive Regex Flips the Winner:** Extracting the last number from `768`-token truncated (`not_eos`) outputs injected `13–24` spurious credits per cell, flipping the `K=8` gated-vs-ungated delta from **`+4` raw (`121 vs 117`)** to **`-4` strict EOS (`98 vs 102`)**.

### 3.2 Post-Hoc Latent CoT & Pretrained Looped TinyLlama
- **4/4 Post-Hoc Latent-CoT Methods Lose to Explicit Text CoT:** Across `3,319` paired math items, looped RLVR at `K=8` scored `1,483/3,319 (44.68%)` vs explicit text-CoT RLVR `1,594/3,319 (48.03%)` (**`-3.34 pp`**, $p = 1.28 \times 10^{-4}$, at **`2.00×`** layer passes). Lightweight continuous latent-thought adapters on Qwen-0.5B collapsed further (`9.86%`, `9.63%`, `2.35%`).
- **Pretrained Looped TinyLlama (`11/11` Diagnostic Studies):** Scaling `K = 2 → 6` shifted accuracy by `+0.010 pp` (`95% CI [-0.72, +0.74]`); exact-rational checks showed **`2,061 / 2,061` (`R8`)** and **`2,027 / 2,028` (`R16`)** late misses had a wrong option strictly outranking gold at every late depth, and linear hidden-state probes failed `9 / 11` gates.

### 3.3 Honest Balance on From-Scratch 124M Looped MoE, Routing Cliffs, and Hidden Pre-Passes
- **From-Scratch 124M Looped MoE (`3` Paired Seeds):** Pretraining a 124M looped MoE (`EqIso-Phantom2-IsoPF-124M`, `154.1 PF`) from scratch *did* beat a head-matched `18L` untied transformer (`155.3 PF`) on `3/3` seeds on FineWeb `val_B` (`3.7788` vs `3.8056`), **but** ran **`1.84×` slower wall-clock** (`92.2` vs `50.2 min` on RTX 4090 due to sequential looped passes over 26 small `d_ff=384` MoE experts), added `+18.2%` full-vocab inference FLOPs over dense, gained only **`+1 / 69,324` (`0.00%`)** downstream solves from `K=4 → 8`, and suffered a **`17.4:1` post-hoc decode cliff** (`L(3)−L(4) = 0.157` vs `L(4)−L(8) = 0.009`), making an iso-FLOP post-hoc depth router **`+0.1035` nats worse** than uniform `K=4`. On a cliff-free 124M checkpoint (`EqIso-PureCore-124M`), Euclidean norm-residual halting achieved `-0.0041` nats (`~0`) over the continuous fixed-$K$ envelope.
- **3-Point Geometric Contraction Depth Estimator & Uncounted Pre-Pass ("Phantom-FLOP") Audit:** Across `n = 31` non-exploding looped checkpoints (`w2_runs.json`), a zero-parameter geometric contraction fit from $(L_3, L_4, L_6)$, $\rho_{\text{eff}} = \frac{-1+\sqrt{1+4(L_4-L_6)/(L_3-L_4)}}{2}$, predicts out-of-depth validation loss to **`1.30 mN` (`K=8`), `1.94 mN` (`K=16`), and `3.67 mN` (`K=64`)** RMSE—confirming rapidly saturating fixed-point tails. Equally critical: equilibrium pretraining with uncounted no-grad pre-passes (`EqIso-PureCore-124M`, `~10.4` pre-passes) burned **`151.5 min` (`2.53×` slower than `B1-Dense-124M`'s `59.8 min`)**, turning an apparent `1.24×` nominal speedup into `0.71×` true compute (`0.47×` wall-clock) once phantom iterations were metered.

---

## 4. The Open-Access Pretraining Dead-End Atlas (23 Killed Ideas on FineWeb-10B)

*Verification script:* [`04_pretraining_dead_ends/verify_dead_ends.py`](04_pretraining_dead_ends/verify_dead_ends.py)

![Figure 4](figures/fig4_pretraining_dead_ends.png)

Labs routinely publish winning architectures while keeping failed ablations private, causing independent researchers to repeatedly burn compute on the exact same traps. In the spirit of open-access pretraining, we bundle **59 privacy-sanitized raw JSON logs** (plus our matched `w2_runs.json` and `m50_sweeps` controls) documenting **23 controlled pretraining hypotheses that failed head-to-head on FineWeb-10B (`38M–124M`) and Track-3**:

| Category | Killed Idea | Verified Penalty (`ΔL` vs. Matched Control) | Root Cause / Takeaway |
|---|---|---:|---|
| **Architecture / KV** | Discrete codebook / VQ snapping in continuous LM (`FCR`, 3 seeds) | **`+742.9 mN`** | Works on symbolic toys; destroys continuous `bf16` LM bandwidth |
| **Architecture / KV** | Converged-KV single-pass reuse (`P7a`, 9k) | **`+517.0 mN`** (`3.5×` slower) | Single converged KV stalls autoregressive gradient flow |
| **Architecture / KV** | Shallow-KV frozen to Layer-0 (`P8c`, 9k) | **`+68.5 mN`** | Freezing all core KV to embeddings starves deep contextual keys |
| **Architecture / KV** | `Loop-muP` Sandwich Norm (`ConvergentLoopMoE`) | **`+36.0 mN`** | Collapsed to identity (`K=1` identical to `K=32`) |
| **Architecture / KV** | Coarse (`Wide8`) vs. fine-grained (`n_exp=26`) MoE (124M `val_B`) | **`+21.0 mN`** | Fine-grained experts dominate coarse at equal params & FLOPs |
| **Architecture / KV** | Velocity-routed attention QO bank (`PS-GQA`, 3k) | **`+18.0 mN`** (`+39.6` vs P4b, `2×` slower) | Dynamic Q/O routing hurts both NLL and throughput |
| **Architecture / KV** | `UltraMemPKM` product-key memory (`+51M` params) | **`+12.8 mN`** (`-9%` slower) | Strictly beaten by simple context-gated n-gram tables + NullMoE |
| **Recurrence / Halting** | Anderson-1 secant fixed-point acceleration (`P2`, 3 seeds) | **`+487.7 mN`** vs U12A (`+423.7` vs U12) | Backprop through nonlinear secant ratios destabilizes optimization |
| **Recurrence / Halting** | Sparse periodic phantom schedule (`SparseEq-124M`, `K=6`) | **`+416.3 mN` spike** | Period-2 limit-cycle aliasing when `deep_choices` divides `k_live` |
| **Recurrence / Halting** | Sampled-K alone (`C1`, 3 seeds) | **`+113.6 mN`** (`K=64` `+1.35` nats) | Uniform `K~Unif{1..7}` wastes capacity on shallow passes |
| **Recurrence / Halting** | Post-hoc depth router (`DiffRouter`, 124M iso-FLOP) | **`+103.5 mN`** | `17.4:1` decode cliff when exiting below training depth |
| **Recurrence / Halting** | Spherical-Euler clamping (`1C`, 3s) / `LoopRMSNorm` (`C2`, 3s) | **`+59.7 mN`** / **`+48.8 mN`** | Both explode at `K=64` (`7.36` / `6.14` nats) without prelude anchoring |
| **Recurrence / Halting** | Naive deep supervision (`DeepSup`, 3 seeds) | **`+48.8 mN`** | Forces pass 1 into premature LM-head readout |
| **Recurrence / Halting** | `SD-Halt` confidence exiting (`P3c`, 3 seeds) & `JS`-BSR | **`+14.4 mN`** (phase 0 `JS_4_1` AUROC `0.572`, mean over 3 seeds) | Token-level oracle gain (`G* = 0.318` nats) is hindsight selection noise |
| **Recurrence / Halting** | `Helmholtz-Popov` (`+6.1 mN`), `Spiral-Rotor` (`+300 mN` `K=64` drift), & `SelfProg-DeltaLoRA` fast weights | **`+0.3 mN` (NULL)** (3 seeds) | Fast weights cut MSE `-26%` on MLP toys, add `0.000` on real FineWeb LM |
| **Optimizer / Aux** | Silent 3D-MoE optimizer bug (`p.ndim==2` + `wd=0.05` embeds, 3s) | **`+54.4 mN`** | Silently skips NorMuon on 3D MoE tensors & decays sparse tables |
| **Optimizer / Aux** | Embedding-SOAP (`A3`) / Neg-Schatten (`F6`) / DualScale (`P5`) | **`+44.9` / `+18.9` / `+10.7 mN`** | Second-order Kronecker hurts sparse embeddings; negative Schatten amplifies noise |
| **Optimizer / Aux** | `SoftMTP + CausalJEPA` aux losses (38M–124M) | **`+1.6 mN` (NULL)** at **`-34%` throughput** | Extra `lm_head` pass destroys wall-clock for zero NLL gain |
| **Distillation / Horizon** | Functional-equivalence self-distillation (`FE-Distill`, `n=30`) | **`0 / 30` learned** (mean `0.59%`, max `3.33%`) | Chance `3.23%` despite step-1 grad norms up to `503.7` (composition saddle) |
| **Distillation / Horizon** | Weight-tying horizon shrinkage (`P4b`, `98M → 295M` tok) | **`3.84×` shrink** (`-25.3 → -6.6 mN`) | Nearly vanishes well before Chinchilla parity at `1.91×` slower wall-clock |
| **Scale Transfer** | Small-model `91%`-vocab toy mirage (`waveH2`) | **`97.4%` in vocab** (`BBOnly -2.76 mN`) | Small models dominated by embeddings invert wall-clock (`M_W = 0.910×`) |

*(Honest positive balance: the exact same FineWeb-10B harness confirmed genuine, reproducible wins from `CausalNullExpertMoE` `-123 mN`, `ExactZipfAdaptLM` `-24–33%` FLOPs, `MultiGramEngram` `-34 mN`, `Prelude Anchor` `-64 mN`, and `TwinRail` `γ=0.26`—confirming these 23 dead ends failed on merit against strong baselines.)*

---

## 5. Practical Kill-Gates We Now Enforce Before Trusting Any Result

1. **Pretraining optimizers:** Deconvolve multi-group cooldowns with a 2-group OU-WSD ODE (benchmarked against single-group Tissue et al., 2024), compute $\mathcal{D}_{\text{cool}}(t)$, and **kill any early plateau winner with $\gamma > 0.5$** before scaling. Always tune LR per architecture when comparing sparse vs. dense models, and report **wall-clock $M_W$** alongside token-axis $M_C$.
2. **Self-improving coding agents:** Audit localization vs. test-verified repair separately, run clean-reference behavioral probes on newly passing patches (do not trust green pytest suites alone), never equate finite-horizon accelerating gain ratios with beating a fixed baseline, and separate pipeline-hygiene checks (fallback rates, prompt/verifier contracts, token-cap headroom) from research claims.
3. **Test-time latent looping:** Plot the **strict-EOS Pareto frontier** against end-to-end causal FLOPs, KV memory, and real wall-clock (never rely on permissive last-number regex or collapse-rescue baselines), isolate architectural gates from multi-depth training exposure, meter all no-grad equilibrium pre-passes, and verify depth scaling on downstream accuracy rather than pretraining NLL alone.

---

## References

- Aleithan, R., Xue, H., Mohammadkhani, M. M., Nouri, E., Hemmati, H., & Wang, S. (2024). *SWE-bench+: Enhanced Coding Benchmark for LLMs.* arXiv:2410.06992.
- Baker, B., Huizinga, J., Gao, L., Dou, Z., Guan, M. Y., Madry, A., Zaremba, W., Pachocki, J., & Farhi, D. (2025). *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.* OpenAI / arXiv:2503.11926.
- Chandradevan, R., & Ghosh, S. (2026). *Depth Without Composition: Limits of Recurrent Depth Extrapolation in Looped Transformers.*
- Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). *Scaling Up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn).* arXiv:2502.05171.
- Hao, S., Sukhbaatar, S., Su, D., Li, X., Hu, Z., Weston, J., & Tian, Y. (2024). *Training Large Language Models to Reason in a Continuous Latent Space (COCONUT).* arXiv:2412.06769.
- Jordan, K. (2024). *Muon: An Optimizer for Hidden Layers in Neural Networks & modded-NanoGPT Track-3.*
- Krajewski, J., Ludziejewski, J., Adamczewski, K., Pióro, M., Krutul, M., Antoniak, S., Ciebiera, K., Król, K., Odrzygóźdź, J., Sankowski, P., Cygan, M., & Jaszczur, S. (2024). *Scaling Laws for Fine-Grained Mixture of Experts.* ICML 2024, arXiv:2402.07871.
- Ludziejewski, J., et al. (2025). *Joint MoE Scaling Laws: Mixture of Experts Can Be Memory Efficient.* arXiv:2502.05172.
- Luo, K., Wen, H., Hu, S., Sun, Z., Liu, Z., Sun, M., Lyu, K., & Chen, W. (2025). *A Multi-Power Law for Loss Curve Prediction Across Learning Rate Schedules.* ICLR 2025, arXiv:2503.12811.
- Popescu, M.-C., Sáez de Ocáriz Borde, H., & Liò, P. (2026). *Adaptive Depth in Looped Transformers: Calibration and Halting Bottlenecks.* TMLR 2026.
- Saunshi, N., Dikkala, N., Li, Z., Kumar, S., & Reddi, S. J. (2025). *Reasoning with Latent Thoughts: On the Power of Looped Transformers.* ICLR 2025, arXiv:2502.17416.
- Schaipp, F., Hägele, A., Taylor, A., Simsekli, U., & Bach, F. (2025). *The Surprising Agreement Between Convex Optimization Theory and Learning-Rate Scheduling for Large Model Training.* arXiv:2501.18965.
- Schmidhuber, J. (2003). *Gödel Machines: Self-Referential Universal Problem Solvers Making Provably Optimal Self-Improvements.*
- Semenov, A., et al. (2025). *Benchmarking Optimizers for Large Language Model Pretraining.* arXiv:2509.01440.
- Tissue, H., Wang, V., & Wang, L. (2024). *Scaling Law with Learning Rate Annealing.* arXiv:2408.11029.
- Wen, K., Li, Z., Wang, J., Hall, D., Liang, P., & Ma, T. (2024). *Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective.* arXiv:2410.05192.
- Wen, K., Hall, D., Ma, T., & Liang, P. (2025). *Fantastic Pretraining Optimizers and Where to Find Them.* arXiv:2509.02046.
- Yang, J., Leret, K., Jimenez, C. E., Wettig, A., Kabir, K., Shankar, V., Yang, R., Press, O., & Narasimhan, K. (2025). *SWE-smith: Scaling Data for Software Engineering Agents.* NeurIPS 2025, arXiv:2504.21798.
- Yu, B., Zhu, Y., He, P., & Kang, D. (2025). *UTBoost: Rigorous Evaluation of Coding Agents via Automated Test Augmentation.* ACL 2025, arXiv:2506.09289.
- Zhu, R.-J., Wang, Z., Hua, K., Zhang, T., Li, Z., Que, H., Wei, B., Wen, Z., Yin, F., Xing, H., Lu, L., Pan, J., Zhang, K., Bai, J., Liu, Q., & Eshraghian, J. K. (2025). *Scaling Latent Reasoning via Looped Language Models (Ouro).* arXiv:2510.25741.
