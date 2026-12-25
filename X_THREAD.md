# Ready-to-Post X Thread (`ml-mirages`) — Open-Access Pretraining Dead Ends (≤ 280 Chars / Post)

> **Verified character counts:** Every single post below is programmatically checked to be **≤ 278 characters** (using X's 23-char `t.co` URL rule and 2-char emoji rule) so it pastes cleanly into standard, non-Premium X with zero truncation.
>
> **Posting tips:**
> - Keep **Post 1 link-free** AND attach **`figures/fig4_pretraining_dead_ends.png`** right on Post 1 (X boosts native-image root posts with no external link!). Put the GitHub link cleanly in **14/14**.
> - Attach `figures/fig1_pretraining_mirages.png` on **6/14**, `figures/fig3_latent_looping_autopsy.png` on **10/14**, and `figures/fig2_coding_agent_autopsy.png` on **12/14**.

---

## Pick Your Hook for Post 1/14 (Attach `figures/fig4_pretraining_dead_ends.png`)

### Hook Option A — Open-Access Pretraining Graveyard (Recommended · Attach fig4!) (`253/280` chars)
```text
Labs only open-source their winning runs.

For open-access pretraining, we're open-sourcing the raw JSON logs from 500+ GPU runs & 23 hyped ideas we killed head-to-head on FineWeb-10B — so small labs stop burning compute on the exact same dead ends 🧵👇
```

### Hook Option B — Rapid-Fire Dead-End Shock (Attach fig4!) (`273/280` chars)
```text
Everyone publishes SOTA tables. Nobody publishes the graveyard.

We're open-sourcing 500+ raw FineWeb-10B & reasoning logs — 23 hyped ideas we killed head-to-head:
• Discrete VQ/FCR: +743 mN
• SoftMTP+JEPA: 0 gain, −34% speed
• 8/9 "fast" optimizers died by step 2,480 🧵👇
```

### Hook Option C — Contrarian Open-Access Manifesto (Attach fig4!) (`269/280` chars)
```text
Open-access pretraining shouldn't just mean releasing checkpoints — it means releasing failed runs so independent researchers stop re-burning GPUs on the same illusions.

Here are 23 pretraining dead ends & 3 ML mirages from 500+ of our runs (all raw JSONs public) 🧵👇
```

---

## Thread Replies (2/14 through 14/14)

### 2/14 (`267/280` chars)
```text
First, the rapid-fire Architecture & KV graveyard (all verified ΔL vs matched FineWeb-10B controls):

• Discrete VQ/FCR in continuous LM: +743 mN
• Converged-KV reuse: +517 mN (3.5× slower)
• Shallow-KV frozen to L0: +69 mN
• Loop-muP norm: +36 mN (collapsed K1==K32)
```

### 3/14 (`254/280` chars)
```text
More hyped pretraining ideas that died on FineWeb-10B:

• SoftMTP + CausalJEPA aux: ZERO gain (+1.6 mN) at −34% throughput
• SelfProg-DeltaLoRA: −26% on MLP toys → NULL on real LM
• UltraMemPKM (+51M params): +13 mN, −9% slower
• Coarse Wide8 MoE: +21 mN
```

### 4/14 (`272/280` chars)
```text
Recurrence, distillation & toy-scale dead ends we killed:

• Anderson-1 secant backprop: +488 mN
• Periodic phantom K=6 aliasing: +416 mN spike
• Naive DeepSup: +49 mN | SD-Halt: +14 mN
• FE-Distill: 0/30 learned (504 grad norm!)
• Weight-tying shrank 3.84× (98M→295M tok)
```

### 5/14 (`271/280` chars)
```text
Two silent traps that burned weeks of our compute before we caught them:

1/ Silent 3D-MoE optimizer bug (`p.ndim==2` + `wd` on embeds): +54 mN worse on 3/3 seeds.
2/ Small-model toy mirage (91% embed params): 97.4% of the gain sat in vocab (backbone −2.8 mN, M_W=0.91×).
```

### 6/14 (`260/280` chars) — **Attach `figures/fig1_pretraining_mirages.png`**
```text
Beyond individual dead ends, we hit 3 STRUCTURAL MIRAGES across 414 FineWeb & Track-3 runs.

MIRAGE 1 — Cooldown illusions:
Zero-refit proved 67.5% of an "optimizer win" was a 20-step cooldown shift (0.44 mN RMSE). Tail tangents inflate implied speedups 5.69×.
```

### 7/14 (`259/280` chars)
```text
Our 2-group OU-WSD ODE beats 1-group Tissue (2024) on 8/9 Track-3 families (1.13×–2.53×; loses on SOAPH) & power laws on 9/9 (5×–28×).

Leak-free WR #46 OOS cliff (λ_S=19):
• Naive: 110 mN
• Tissue: 94.7 / 28.1 mN
• 2-Grp OU: 13.8 mN (1:1) / 1.56 mN (SOAP-F1)
```

### 8/14 (`260/280` chars)
```text
Our 1-line pretraining kill-gate at step 250: γ = −d ln|ln M| / d ln S₁.
• γ=0 → real persistent speedup
• γ=1 → pure additive head-start (no E, α!)

Gating γ > 0.5 killed 8/9 EKFAC/SOAP/Polar mirages (γ=1.2–2.9) & kept TwinRail (γ=0.26). Cuts OOS error 53.7%.
```

### 9/14 (`271/280` chars)
```text
Bonus pretraining bias: comparing Sparse/MoE vs Dense at ONE learning rate rigs the benchmark.

Across 161 runs, MoE LR basins are 2.2×–3.0× steeper (κ_LR = 0.034–0.046 vs 0.015 dense) with ~2.5× lower η*, adding ±15–25% fake M_C bias. Below Chinchilla parity adds 1.70×.
```

### 10/14 (`255/280` chars) — **Attach `figures/fig3_latent_looping_autopsy.png`**
```text
MIRAGE 2 — Test-time latent looping:
We thought "deep latent thinking" gave +48 pp on math. Under matched compute, looping deeper was WORSE.

1,728-row Ouro-1.4B replay (pretrained K=4): native K=4 (104/192 strict EOS) Pareto-dominated ALL 8 deeper cells.
```

### 11/14 (`260/280` chars)
```text
Pushing K=4→8→12 dropped solves 104→98→91 (p=0.035) at 2.99× FLOPs, 3.02× unshared KV & 7.74× 4090 wall-clock (0.4% compression).

Eq gate added ZERO signal (p≥0.39). Regex flipped K=8 (+4→−4). 4/4 latent CoTs lost to text CoT; 124M routing hit a 17.4:1 cliff.
```

### 12/14 (`270/280` chars) — **Attach `figures/fig2_coding_agent_autopsy.png`**
```text
MIRAGE 3 — Coding agents & "exponential RSI":
• 567 SWE-Smith: localization jumped 214→312 (p=3e-12), verified repair stalled 15→18 (p=0.453).
• 6/7 (85.7%) newly green pytest fixes failed behavioral probes.
• Exact L1-duality: 15 accel rounds still tied greedy (p=1.0).
```

### 13/14 (`277/280` chars)
```text
Honest balance — why you know our harness wasn't broken:

The same FineWeb-10B codebase verified real wins:
• CausalNullExpertMoE (−123 mN at <1× FLOPs)
• ExactZipfAdaptLM (−24–33% FLOPs, −16% wall-clock)
• MultiGramEngram (−34 mN) & Prelude Anchor (−64 mN)
• TwinRail (γ=0.26)
```

### 14/14 (`266/280` chars)
```text
Open-access pretraining needs failure logs, not just SOTA tables.

Every raw JSON log (23 dead ends + 3 mirages), exact-rational verifier, 2024–2026 citation & 20s CPU reproduction script is MIT-licensed here:
https://github.com/karmicoperator/ml-mirages

What dead end burned YOUR GPUs?
```

