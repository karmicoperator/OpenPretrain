# Ready-to-Post X Thread (`ml-mirages`) — Standard X (≤ 280 Chars / Post)

> **Verified character counts:** Every single post below is programmatically checked to be **≤ 278 characters** (using X's 23-char `t.co` URL rule and 2-char emoji rule) so it pastes cleanly into standard, non-Premium X with zero truncation.
>
> **Posting tips:**
> - Keep **Post 1 link-free** (X suppresses external links on root posts). The GitHub link sits cleanly in **14/14**.
> - Attach `figures/fig1_pretraining_mirages.png` on **3/14**, `figures/fig2_coding_agent_autopsy.png` on **7/14**, and `figures/fig3_latent_looping_autopsy.png` on **10/14**.

---

## Pick Your Hook for Post 1/14

### Hook Option A — Open-Access Pretraining (Recommended) (`270/280` chars)
```text
Labs only publish their winning runs.

In the spirit of open-access pretraining, we're open-sourcing the autopsies & raw logs of 400+ failed GPU runs — so you don't burn compute chasing the same 3 ML mirages.

All 3 looked like breakthroughs. All 3 died under audit 🧵👇
```

### Hook Option B — Open-Access + Number Shock (`276/280` chars)
```text
Everyone open-sources winning weights. Nobody open-sources the dead ends.

For open-access pretraining, we're releasing raw logs from 400+ GPU autopsies:
• 8/9 "fast" optimizers died
• 85.7% of green pytest fixes broke behavior
• "Deep latent thinking" lost at 7.74× cost 🧵👇
```

### Hook Option C — Short & Contrarian (`268/280` chars)
```text
Open-access pretraining shouldn't just mean releasing winners — it means publishing failed runs so small labs stop burning GPUs on the same illusions.

We audited 400+ of our runs across optimizers, coding agents & latent looping. Here are the 3 mirages we caught 🧵👇
```

---

## Thread Replies (2/14 through 14/14)

### 2/14 (`269/280` chars)
```text
What's inside this open-access autopsy release (reproduces on CPU in ~20s):

• 414 FineWeb-10B runs (38M–124M) + all 9 official 124M Track-3 optimizers
• 9 real-code studies (567 SWE-Smith issues) + exact-rational RSI proofs
• 1,728 Ouro-1.4B replays + 124M looped MoEs
```

### 3/14 (`275/280` chars) — **Attach `figures/fig1_pretraining_mirages.png`**
```text
MIRAGE 1: We thought we found 8 new 124M optimizer speedups. Every single one died by step 2,480.

In WSD schedules, cooldown drops look like magic speedups.
Zero-refit proved 67.5% of a raw win was a 20-step cooldown shift (0.44 mN RMSE).
Tail tangents inflate ln M_C 5.69×.
```

### 4/14 (`265/280` chars)
```text
Our 2-group OU-WSD ODE beats 1-group Tissue (2024) on 8/9 Track-3 families (1.13×–2.53×; loses on SOAPH) & naive power laws on 9/9 (5×–28×).

Leak-free WR #46 OOS cliff (λ_S=19):
• Naive: 110 mN
• Tissue: 94.7 / 28.1 mN
• 2-Grp OU: 13.8 mN (1:1) / 1.56 mN (SOAP-F1)
```

### 5/14 (`273/280` chars)
```text
How to kill fake early optimizer wins at step 250:

Measure γ = −d ln|ln M| / d ln S₁.
• γ=0 → real persistent speedup
• γ=1 → pure additive head-start (no E, α!)

Gating γ > 0.5 killed 8/9 EKFAC/curvature mirages (γ=1.2–2.9) & kept TwinRail (γ=0.26). Cuts OOS error 53.7%.
```

### 6/14 (`276/280` chars)
```text
Quiet pretraining trap: comparing Sparse/MoE vs Dense at ONE learning rate rigs the benchmark.

Across 161 runs, MoE LR basins are 2.2×–3.0× steeper (κ_LR = 0.034–0.046 vs 0.015 dense) with ~2.5× lower η*, adding ±15–25% fake M_C bias. Below Chinchilla parity adds 1.70× bias.
```

### 7/14 (`274/280` chars) — **Attach `figures/fig2_coding_agent_autopsy.png`**
```text
MIRAGE 2: Your coding agent passed all 446 pytest tests. It also silently broke the code.

On 567 SWE-Smith issues:
• Bug localization jumped 214 → 312 (p=3e-12)
• Verified repairs stalled 15 → 18 (p=0.453)

And 6/7 (85.7%) newly green pytest fixes failed behavioral probes.
```

### 8/14 (`276/280` chars)
```text
Even "exponential self-improvement" curves lie.

Exact-rational L1-duality proof (1,800 finite cases, 3,456 sealed jobs): from G₁ = 1.6e-6, a self-composing learner logged 15 STRAIGHT ROUNDS of ≥1.184× accelerating gain — and still TIED fixed greedy (0.7313 vs 0.7317, p=1.0).
```

### 9/14 (`277/280` chars)
```text
Self-editing lost −0.11 pp to a fixed writer with equal memory.

Honest twist: in a fixed 16-rule grammar, peer-ranked reuse DID cut verifier trials 21–24% on 12/12 seeds (p=0.00049). Reuse efficiency ≠ open-ended RSI.
(Check RLVR plumbing: our 35B loop had 54% ref fallbacks.)
```

### 10/14 (`277/280` chars) — **Attach `figures/fig3_latent_looping_autopsy.png`**
```text
MIRAGE 3: We thought "deep latent thinking" gave +48 pp on math. Under matched compute, looping deeper was WORSE.

Ouro-1.4B was pretrained at K=4 (K=8/12 tests extrapolation).
In a balanced 1,728-row replay, native K=4 (104/192 strict EOS) Pareto-dominated ALL 8 deeper cells.
```

### 11/14 (`266/280` chars)
```text
Pushing K=4→8→12 dropped solves 104→98→91 (p=0.035) at 2.99× FLOPs, 3.02× unshared KV & 7.74× 4090 wall-clock (0.4% compression).

The eq gate added ZERO signal (p≥0.39) — multi-depth LoRA alone rescued collapse. Regex on truncated outputs flipped K=8 from +4 to −4.
```

### 12/14 (`273/280` chars)
```text
4/4 post-hoc latent-CoT methods lost to explicit text CoT (−3.34 pp at 2× passes).

Even a from-scratch 124M looped MoE that WON iso-FLOP val_B (3/3 seeds) ran 1.84× slower, gained +1/69k solves K=4→8, hit a 17.4:1 routing cliff, & hidden pre-passes added 2.53× wall-clock.
```

### 13/14 (`269/280` chars)
```text
Steal the 3 kill-gates we now enforce before trusting ANY cluster run:

1. Pretraining: 2-group OU-WSD, kill γ > 0.5, tune LR per arch.
2. Agents: behavioral probes; don't confuse gain ratios with beating greedy.
3. Looping: strict-EOS Pareto vs FLOPs, KV & wall-clock.
```

### 14/14 (`265/280` chars)
```text
Open-access pretraining needs failure logs, not just SOTA tables.

Every raw JSON log, exact-rational verifier, 2024–2026 citation & 20s CPU reproduction script is MIT-licensed here:
https://github.com/karmicoperator/ml-mirages

What's the nastiest ML mirage you've caught in your runs?
```

