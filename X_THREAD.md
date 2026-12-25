# Ready-to-Post X Thread (`ml-mirages`) — High-Hook Edition

> **Posting tips for X:**
> - **Do NOT put the GitHub link in Post 1** (X throttles external links on root posts). Put the link in **Reply 10/10** (and optionally Reply 2/10).
> - Attach `figures/fig1_pretraining_mirages.png` to **Post 3/10**, `figures/fig2_coding_agent_autopsy.png` to **Post 6/10**, and `figures/fig3_latent_looping_autopsy.png` to **Post 8/10** (or attach `fig1` to Post 1 if you want a visual scroll-stopper right at the top).
> - Every single number below is recomputed verbatim by `python3 reproduce_all.py` (~20s on CPU).

---

## Pick Your Hook for Post 1/10

### Hook Option A — Confessional / Raw Truth (Recommended)
```text
We burned hundreds of GPU runs chasing 3 frontier-AI breakthroughs:

• "1.25× faster" pretraining optimizers
• "Self-improving" coding agents passing unit tests
• "+48 pp" test-time latent reasoning

All three looked real on our first dashboards.
All three collapsed under strict matched-compute audits.

Here are the 3 nastiest ML mirages we caught in our own runs — and the exact kill-gates we built to stop fooling ourselves 🧵👇
```

### Hook Option B — Maximum Number Shock
```text
• 8 of 9 "breakthrough" optimizers died by step 2,480
• 85.7% of newly green pytest patches still broke real behavior
• "Deep latent thinking" burned 7.74× wall-clock to score WORSE than K=4

Most labs quietly bury failed cluster runs. We audited ours and open-sourced every raw JSON log & verifier.

The 3 ML mirages wasting GPU budgets right now 🧵👇
```

### Hook Option C — Short & Spicy Contrarian
```text
Half of the "breakthroughs" on ML Twitter are actually one of 3 bugs:

1. Un-deconvolved LR cooldowns
2. Weak unit tests + accelerating-gain math tricks
3. Collapse-rescue baselines + leaky regex graders

We caught ALL THREE in our own 400+ GPU cluster runs. Here's the exact autopsy (with every raw log public) 🧵👇
```

---

## The Thread Replies (2/10 through 10/10)

### 2/10 — The Stakes
```text
Before anyone says "skill issue": these weren't toy runs.

We audited:
• 414 FineWeb-10B pretraining runs (38M–124M) + all 9 official 124M modded-NanoGPT Track-3 optimizer families
• 9 pre-registered real-code studies (567 SWE-Smith issues + exact-rational RSI proofs)
• 1,728 balanced Ouro-1.4B replays + 3,319 latent-CoT evals + 124M looped MoEs

Every number in this thread reproduces locally on CPU in ~20 seconds. Let's open the body bags. 👇
```

### 3/10 — MIRAGE #1 HOOK: Pretraining Optimizers
`[Attach figures/fig1_pretraining_mirages.png]`
```text
MIRAGE 1: We thought we had 8 new optimizer speedups. Every single one was dead by step 2,480.

In WSD schedules (Muon hidden weights + Adam embeddings on different decay clocks), raw loss drops during cooldown look like magic optimization speedups.

When we checked a paired 20-step cooldown shift with zero refitting:
→ 67.5% of the "optimizer win" was just shifted cooldown timing (0.437 mN RMSE).
→ Raw log-slopes in the zero-LR tail inflate implied compute multipliers by 5.69×.
```

### 4/10 — MIRAGE #1 DEEP DIVE: The 1-Line Kill-Gate
```text
How we fixed it (and built a detector that kills fake wins at step 250):

1/ Extending Tissue et al. (2024) to a 2-group OU-WSD cooldown ODE beats single-group Tissue on 8/9 official Track-3 families (1.13×–2.53×; loses only on SOAPH) and naive power laws on 9/9 (5×–28×).

On 8-seed WR #46 (leak-free OOS cooldown forecast, λ_S = 19 from Muon momentum):
• Naive power law: 110.0 mN
• Tissue (2024): 94.7 mN (fixed γ) / 28.1 mN (fitted γ)
• 2-Group OU (zero-tuning 1:1 prior): 13.8 mN (R² = 0.846)
• 2-Group OU (disjoint SOAP-F1 transfer): 1.56 mN (R² = 0.998)

2/ Even better: measure the scale-invariant decay exponent γ = −d ln|ln M| / d ln S₁.
• γ = 0 → real persistent speedup
• γ = 1 → pure additive step head-start (independent of E, α!)

Gating at γ > 0.5 on 124M steps 125→250 killed 8/9 flashy EKFAC/curvature mirages (γ = 1.20–2.85, all collapsing to 1.000×–1.005×) while keeping the ONE real survivor (TwinRail, γ = 0.26 → confirmed 1.09×–1.12× at step 2,480).
Cuts OOS log-M error 53.7% (R² = 0.956).
```

### 5/10 — MIRAGE #1 BONUS TRAP: Sparse vs. Dense LR Basins
```text
One more quiet pretraining mirage most papers miss:

Comparing a Sparse/MoE model against a Dense model at a SINGLE learning rate is basically rigging the benchmark.

Across 161 FineWeb runs, we measured LR-basin curvature κ_LR = ∂²L / ∂(ln η)²:
• Dense models (38M & 101M): κ_LR ≈ 0.013–0.015
• Sparse / MoE models: κ_LR ≈ 0.034–0.046 (2.2×–3.0× STEEPER, with ~2.5× lower η*)

A 2× LR mismatch costs +3.6 mN on dense — and +11.1 mN on MoE (±15–25% fake M_C bias).
And below Chinchilla parity (D/N ≈ 2.1), off-frontier iso-token comparisons distort M_C exponents by another 1.70×.
```

### 6/10 — MIRAGE #2 HOOK: Green Pytest Suites Lie
`[Attach figures/fig2_coding_agent_autopsy.png]`
```text
MIRAGE 2: Your coding agent passed all 446 pytest tests. It also silently broke the code.

Across 9 pre-registered real-code studies (0/8 accelerated):

• On 567 SWE-Smith issues, learned bug localization jumped massively: 214 → 312/567 (p = 3.3e-12).
• Actual test-verified repairs? Flat: 15 → 18/567 (p = 0.453).

Worse: when we extended prompts and green-pytest passes jumped 2 → 9/110, we wrote targeted behavioral probes against the clean reference:
→ 6 of 7 (85.7%) newly "passing" patches had real behavioral regressions.
→ The sole new adaptive fix (astroid 33ff2d1) passed all 446 repo tests while breaking 3/5 is_subtype invariants.
```

### 7/10 — MIRAGE #2 DEEP DIVE: The "Exponential RSI" Illusion (And What Actually Worked)
```text
Even mathematically, "exponential self-improvement" graphs can fool you.

We proved an exact L1-duality bound (verified in exact rational arithmetic over 1,800 finite cases & 3,456 sealed jobs):

Starting from a tiny first lift (G₁ = 1.6e-6), a self-composing learner logged 15 STRAIGHT ROUNDS of ≥1.184× accelerating expected gain (worst-case certified through round 10)...

...and finished statistically TIED with simple fixed greedy (0.7313 vs 0.7317, 59W/59L, p = 1.0).
Letting it rewrite its own search machinery actually LOST −0.11 pp to a fixed writer with identical memory.

Honest twist: when we isolated verified reuse inside a fixed 16-rule grammar, peer ranking GENUINELY cut verifier trials 21.2%–24.3% across 12/12 seeds (p = 0.00049).
Teaching efficiency is real. Open-ended RSI is not proven by gain-ratio curves.

(Also check your RLVR plumbing first — our live 35B loop had 54% silent reference fallbacks & 100% compiled `main(` mismatches. All replay scripts are in the appendix.)
```

### 8/10 — MIRAGE #3 HOOK: Latent-Depth Looping
`[Attach figures/fig3_latent_looping_autopsy.png]`
```text
MIRAGE 3: We thought "thinking deeper in latent space" gave us +48 pp on math.

Under strict matched compute, looping deeper was WORSE than staying at native depth.

Ouro-1.4B (Zhu et al., 2025) was pretrained at K=4, so K=8/12 tests depth extrapolation.
We ran a balanced 1,728-row replay (3 arms × 3 depths × 192 paired GSM8K / GSM-Symbolic / MATH-500 items):

• Native K=4 (104/192 strict EOS, 7.91 TF/q, 22.7 min) strictly Pareto-dominated ALL 8 other cells.
• Extrapolating K=4 → 8 → 12 DROPPED accuracy: 104 → 98 → 91/192 (p = 0.035).
• Cost of K=12 vs K=4: 2.99× FLOPs, 3.02× unshared KV (1.7 GB/q), 7.74× wall-clock on a 4090 (175.6 vs 22.7 min) — for just 0.4% token compression.

At equal FLOPs, simply unioning two K=4 runs solved 118/192 vs 98/192 for K=8.
```

### 9/10 — MIRAGE #3 DEEP DIVE: How the +48 pp Illusion Happened
```text
How did our first dashboard show "+48 pp"? Three sneaky traps:

1/ Collapse rescue ≠ scaling: Multi-depth LoRA stopped the K=4-only model from crashing (96 → 25), but the equilibrium gate itself added ZERO signal vs ungated multi-depth LoRA (p ≥ 0.39 at every depth).
2/ Regex grader flip: Last-number extraction on 768-token truncated outputs added 13–24 bogus credits per cell — flipping K=8 from +4 raw (121 vs 117) to −4 strict EOS (98 vs 102).
3/ Post-hoc latent CoT lost 4/4 times to explicit text CoT (looped RLVR K=8: −3.34 pp at 2× passes; Qwen-0.5B latent adapters: 2.4%–9.9%).

Even when we pretrained a 124M looped MoE from scratch and it WON iso-FLOP FineWeb val_B on 3/3 seeds (3.7788 vs 3.8056):
• It ran 1.84× slower wall-clock
• Gained +1 / 69,324 downstream solves from K=4→8
• Post-hoc depth routing hit a 17.4:1 cliff (+0.1035 nats WORSE than uniform K=4)
• Uncounted no-grad equilibrium pre-passes added 2.53× wall-clock ("phantom FLOPs").
```

### 10/10 — Steal Our Kill-Gates + Full Repo Link
```text
Steal the 3 kill-gates we now enforce before trusting ANY cluster run:

1. Pretraining: Deconvolve multi-group cooldowns (2-group OU-WSD), kill any early plateau winner with γ > 0.5, and tune LR per architecture when comparing dense vs MoE.
2. Coding agents: Never trust green pytest suites alone — run clean-reference behavioral probes, and never confuse finite accelerating gain ratios with beating a static greedy baseline.
3. Latent looping: Plot strict-EOS accuracy vs E2E FLOPs + KV + wall-clock, isolate gates from multi-depth exposure, and meter every no-grad pre-pass.

Every raw JSON log, exact-rational verifier, 2024–2026 citation, and figure script is MIT-licensed here (reproduces locally in ~20s on CPU):
https://github.com/karmicoperator/ml-mirages

What's the nastiest ML mirage you've caught in your own runs?
```
