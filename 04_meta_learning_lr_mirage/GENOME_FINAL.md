# GENOME_FINAL: closing report of the DFA genome study (P16-P26)

Written 2026-11-09 for P26.3; replaces GATE_REPORT.md (the Tier 1 draft of 2026-11-08 in the repo root is superseded
and kept unchanged). Sources: GENOME_001-003, P19C_ENV, P20_LR_AUDIT, P20_STEPSIZE, OOD_001, PLANNER_DECISIONS 14-26,
DEVIATIONS 74-91. All numbers EXPLORATORY (pilot, no gate value); DFA only, except one physics check (section 4).
P26.1 cancelled P23 (fair C3 / C5 lr selection, C3 quantisation) and the 12 vision jobs.

## Definitions
- Cell: DFA n256 m128, 10000 outer steps, warmup 500, cosine to 0.1x. Code: held-out ID-test code, bits per task
  (128 binary labels, so 128 = chance), 200 tasks, float genome, mean over seeds. Saved = floor code minus code.
  Brackets: 95% CIs (bootstrap over tasks; Wilson for proportions). * = difference of means (105.84 minus code), no CI.
- REACHED (P19.1, fixed in advance): code < 115 AND mean update-gate z at init < 0.25. A pilot device: C1 cannot meet
  z < 0.25 by construction (P20.6).
- C1: 12 hyper genes (per-tensor log gain, log lr), 194.6 bits. C1+: C1 plus 9 gate genes (bias offsets, gate gains)
  starting at 0, so it nests C1; 338.6 bits. C2d: g-net output u added to a fixed random w0 per seed; sizes 0 / 1 / 2
  have 58 / 122 / 274 g-net parameters.
- Fair lr: peak outer lr selected per seed pair (1-2, 3-4) on the extended grid by the mean final ancestral objective,
  with bracketing, midpoint and step-back (depth 1); a candidate with an aborted seed is not viable.

## 1. What was found

### 1.1 Fair floors: C1 ext and C1+ ext (P19.2a, P19.3; seeds 1-4)
| Genome | Selected lr | REACHED | Code | Mean z | Saved vs C1 ext | Saved vs C1+ ext |
|---|---|---|---|---|---|---|
| C1 old (untuned) | 3e-4 (grid {1e-4, 3e-4}) | 0/4 | 127.89 | 0.505 | -16.89 [-20.06, -13.82] | -22.05 [-25.71, -18.44] |
| C1 ext | 3e-3 | 0/4 [0.00, 0.49] | 111.00 | 0.518 | 0 | -5.16 [-6.07, -4.23] |
| C1+ ext | 1e-3 | 4/4 [0.51, 1.00] | 105.84 | 0.137 | 5.16 [4.23, 6.07] | 0 |
- Grid 1e-4 to 1e-2 plus the 0.0055 midpoint; 1e-2 aborted a seed in every selection. Step-back moved C1 seeds 1-2
  from 0.0055 to 3e-3, C1+ seeds 3-4 from 3e-3 to 1e-3. C1 ext misses REACHED on z alone (all codes < 115).
- C1 ext has C1 old's 194.6-bit genome, so the selected lr alone is worth 16.89 bits per task.

### 1.2 C2d after the fair lr selection (P20.2; sizes 0-2, seed pairs 1-2 and 3-4)
Same rules as 1.1 on {1e-4, 3e-4, 1e-3, 3e-3}, 1e-2 only by bracketing, 0.0055 only by the midpoint rule; only the
selected lr was evaluated. Brackets here: range over the four seeds (no task bootstrap); Wilson CI for REACHED.
| C2d | Selected lr | REACHED | Code | Mean z | Saved vs C1 ext | Saved vs C1+ ext |
|---|---|---|---|---|---|---|
| size 0 | 1e-3 (both pairs) | 3/4 [0.30, 0.95] | 104.72 | 0.180 | +6.28 (+3.79..+8.22) | +1.12 (-1.37..+3.06) |
| size 1 | 1e-3 (both pairs) | 4/4 [0.51, 1.00] | 104.72 | 0.069 | +6.28 (+1.23..+8.69) | +1.12 (-3.93..+3.53) |
| size 2 | 1e-3 (both pairs) | 4/4 [0.51, 1.00] | 103.34 | 0.084 | +7.66 (+5.30..+9.07) | +2.50 (+0.14..+3.91) |
| size 0, same seeds, 3e-4 | - | 2/4 | 112.90 | 0.260 | -1.90 (-9.43..+4.37) | -7.06 (-14.59..-0.79) |
| size 1, same seeds, 3e-4 | - | 4/4 | 107.79 | 0.096 | +3.21 (+2.07..+5.53) | -1.95 (-3.09..+0.37) |
| size 2, same seeds, 3e-4 | - | 4/4 | 106.20 | 0.077 | +4.80 (+2.21..+6.32) | -0.36 (-2.95..+1.16) |
- All six pairs selected 1e-3. In five, the lowest viable candidate (3e-3 or 1.7e-3) sat next to an aborted one and
  step-back chose 1e-3; every pair had an abort at 3e-3 or above (analysis/p20_final.py).
- The mean code beats both floors at every size, by 1.12-2.50 bits vs C1+ ext; per seed, only size 2 beats C1+ ext on
  all four. Sizes 0 and 1 share a mean (104.723 / 104.722) by coincidence, from different per-seed codes. The fair lr
  improves C2d by 8.18 / 3.07 / 2.86 bits over 3e-4 on the same seeds; it improves C1 by 16.89 (1.1).
- With C1 ext and C1+ ext, these are the only DFA conditions whose lr was selected on the extended grid: the one C2d
  comparison fair to both sides on the lr (GENOME_003 reading 4). Every other number below is lr-untuned (P19 at a
  fixed 3e-4) or "lr top-edge, unverified" (P24.3; section 3).

### 1.3 Reach at a fixed, untuned lr 3e-4 (P19.1, seeds 1-12)
| Condition | REACHED | P(reached) | Code | Code if REACHED / not | Saved vs C1 ext | Saved vs C1+ ext* |
|---|---|---|---|---|---|---|
| C2d size 0 | 4/12 | 0.33 [0.14, 0.61] | 113.60 | 108.72 / 116.04 | -2.60 [-3.47, -1.78] | -7.76 |
| C2d size 1 | 6/12 | 0.50 [0.25, 0.75] | 111.67 | 108.08 / 115.26 | -0.67 [-1.49, 0.08] | -5.83 |
| C2d size 2 | 8/12 | 0.67 [0.39, 0.86] | 109.09 | 106.53 / 114.22 | 1.91 [0.94, 2.86] | -3.25 |
| C1+ from zero | 0/12 | 0.00 [0.00, 0.24] | 125.51 | - / 125.51 | -14.51 [-17.07, -11.99] | -19.67 |
- By outcome: REACHED runs save 2.28 / 2.92 / 4.47 bits vs C1 ext (sizes 0 / 1 / 2) and -2.88 / -2.24 / -0.69* vs C1+
  ext; NOT REACHED runs -5.04 / -4.26 / -3.22 vs C1 ext and -10.20 / -9.42 / -8.38* vs C1+ ext.
- The lr is the main lever in this cell: C1+ from zero reaches 0/12 at 3e-4 (mean z 0.42; it never drops below 120
  bits in training) and 4/4 at its selected 1e-3.
- 20000 steps (P19c.4; C2d size 1, seeds 7-10, warmup and cosine stretched): 3/4 [0.30, 0.95] reach, code 106.34,
  saved 4.66 [3.31, 6.06] vs C1 ext and -0.50* vs C1+ ext; none of the four had reached at 10000. More steps and a
  slower lr decay are not separated (at step 5000: ~0.90 vs ~0.59 of peak lr).
- C1+ random restarts (P19.2b; 16 seeds, gate genes drawn at random, lr 3e-4): 2/16 REACHED, 0.125 [0.035, 0.36];
  code 122.47, saved -11.47 [-13.59, -9.44] vs C1 ext, -16.63* vs C1+ ext. OpenAI-ES (P19.2c) has no result.

### 1.4 What the C2d genome encodes (GENOME_001-002; Tier 1 runs at 3e-4, lr top-edge, unverified)
Saved here is vs C1 old (untuned): C2d size 1 seeds 1 / 2 (codes 108.40 / 108.36) save 19.5 / 19.5 bits vs C1 old,
2.6 / 2.6 vs C1 ext and -2.6 / -2.5* vs C1+ ext.
- The init sets the update gate to overwrite (mean z 0.13 / 0.04; C1 0.51): the state is a sliding window of the last
  3-4 symbols (probe mem_k4 0.96-1.00). The saving arises in the 10-step lifetime, through the GRU body (head frozen:
  19.1 / 19.8 bits kept); C5 saves as much through its head.
- u is a correction to its own seed's w0 (fresh w0 draws: -38.2 / -1.1 bits). Per task the saving tracks how well the
  last 2-3 symbols predict the label (Spearman +0.83 to +0.92); C5 and C3 show the same dependence.
- C1+w (C1+ started at C2d seed 2's genes) matches C2d size 1 (-0.19 [-0.77, 0.40] bits), but its start already held
  about three quarters of its lead: 21 genes can hold the solution; that meta-learning finds it is not shown.
- At one common lifetime lr (C0's, tuned per K; 64 tasks), C2d saves 6.6 / 8.5 / 9.5 bits vs C1 old at K = 10 / 30 /
  100 lifetime steps: the gap does not shrink with a stronger lifetime.

### 1.5 Out of distribution (OOD_001; C2d size 1 and C1 old, seeds 1-2, 64 tasks)
- Vs C1 old, C2d saves +10.2 [+6.0, +14.6] bits on OOD-1 (8-9 states), +22.0 [+16.2, +28.4] on OOD-2 (lengths 17-32)
  and +20.9 [+15.4, +26.9] on ID. No OOD runs of C1 ext or C1+ ext exist (P23.3): the role of capacity is undetermined.

## 2. Hypotheses and readings refuted, withdrawn or not supported
- "C2d saves about 19-20 bits per task over C1" (P16 premise; GENOME_001): not supported against a fair floor. At the
  fair lr (1.2) C2d saves +6.28 / +6.28 / +7.66 vs C1 ext and +1.12 / +1.12 / +2.50 vs C1+ ext (sizes 0 / 1 / 2). The
  GENOME_001 runs save 2.6 / 2.6 vs C1 ext (-2.6 / -2.5* vs C1+ ext), the 3e-4 sweep -2.60 to +1.91 vs C1 ext (-7.76
  to -3.25* vs C1+ ext); C1 ext, with C1 old's genome, closes most of the gap (OOD_001).
- P16's candidate explanations, ruled out in GENOME_001: generic structure surviving a fresh w0 (3g: mean -38.2 / -1.1
  bits over 5 draws); a keep-state gate trick like the LSTM forget-gate bias (4.3: the gate overwrites, z 0.13 / 0.04
  vs 0.51); C2d nearer the edge of stability (4.4: Lyapunov -0.83 / -0.44 vs -0.20, further); the z-bias trick alone
  rescuing C1 (7.2: 0.5 / 1.1 bits).
- "C2d stores no innate knowledge" (GENOME_001): not supported by its test. DFA block-0 and innate codes are at chance
  by construction (complement-symmetric generator, P(y = 1 | x) = 0.5; P22.4), so they cannot show innate knowledge.
- "C1+ fails because of the basin, not capacity" (GENOME_002): refuted by P19.3. From zero at lr 1e-3, C1+ reaches
  4/4 (105.84); it failed in the sweep because of the fixed lr 3e-4 (report 2026-11-09 06:00; P20.1).
- "A larger C2d genome reaches more often" (P19.1): not supported at this n. At lr 3e-4, 4 / 6 / 8 of 12 in the
  predicted direction, Cochran-Armitage p = 0.10 (EXPLORATORY); at the fair lr, 3 / 4 / 4 of 4 (seeds 1-4).
- "Something besides seed and config decides REACHED" (P19c.1: low seed, run order, gaming, shared card; pooled
  Fisher p 0.018-0.041): not supported. The factors are confounded with seed and run order, none has p < 0.05 within
  the 30 new runs, and repeats at the current code without a game reproduce all four seeds tested (P19d.2).
- P20.3 planner hypothesis (a), lr genes of C1 and C1+ near the Adam bound at 3e-4 (ratio > 0.8): not supported
  (P23.5); median 0.21 and 0.41, max 0.49 and 0.75. (c), C2d's induced quantities beyond the single-gene bound: not
  supported by its criterion (median run-max 0.65 / 0.70 / 0.85), though the end ratio exceeds 1 in 1 / 5 / 6 of 12
  runs. (b) holds by its criterion (0.32, 0.23 at 1e-3), but its contrast is absent (C1 W_hh lr gene 0.74 vs 0.48).
- P23.5 reading (displacement similar at 1e-4 and 3e-4, about 0.35; the genes settle on a plateau): withdrawn by P25.1,
  as it compared the largest gene at 1e-4 with the median at 3e-4. Corrected: displacement "grows roughly in proportion
  to the outer lr (0.35 at 1e-4, 0.8-1.2 at 3e-4, 4-5.6 at 1e-3), at about 20-65% of the Adam bound": a step-budget limit.
- Withdrawn criteria (planner errors): the P19a.2b / P19b.2 budget rule had no noise threshold (replaced by the
  P19c.3 bootstrap slope rule); the P13.3 stability threshold was degenerate for C1 and small deltas (P14.3).

## 3. The lr-tuning lesson (P20.4)
- Why Tier 1 never tried 3e-3 for DFA C1: the family lr 3e-4 came from a constant-lr meta-val stage scored on C2-middle
  plus C3. C2-middle aborted at 1e-3 and 3e-3, so neither was viable, though C3 alone was best at 3e-3 (109.57 vs
  111.56 bits). C1's grid was then fixed at {1e-4, 3e-4} (DEVIATIONS 52, P7.1), and bracketing (P8.2) counted the
  meta-val 1e-3, a C2 + C3 constant-lr result, as C1's tested upper neighbour. Neither the midpoint rule (no aborted
  own candidate above) nor step-back (the top candidate was eligible) reopened the choice.
- The signal was small: 3e-4 beat 1e-4 by 0.7% of C1's ancestral objective (32890 vs 33136, seeds 1-2), no sign that
  a better lr lay 10x higher (P19.3: 29519 at 1e-3, 28582 at 3e-3).
- The same mechanism (top edge, bracketed only by the meta-val grid) covers all 39 DFA Tier 1 selections, all at
  3e-4. Physics leans the other way: all 31 selections stepped back (depth 2), a median 5.5x (3-10x) below the best
  viable candidate, so its floors may sit below their best lr by rule. Vision had one lr for all and no selection.
- Status (P24.3): only C1 ext, C1+ ext and C2d sizes 0-2 after P20.2 have a re-selected lr. Every other DFA Tier 1 row
  (C2, C3, C4, C4st, C5, C2d size 3, the n64 and n1024 cells), and GENOME_001-002 and OOD_001, which use those runs,
  are "lr top-edge, unverified"; P23's C3 / C5 re-selection was cancelled (P26.1).
- Mechanism (P20.3, read as P25.1 corrects it): at 3e-4 the lr genes move consistently but too little in 10000 steps.
  The W_hh lr gene, the largest mover, moves +0.35 nats at 1e-4, +0.79 (C1) / +1.18 (C1+) at 3e-4 and +4.0 to +5.6
  at 1e-3 and above. C2d passes the single-gene bound in 12 of 36 runs at 3e-4.

## 4. Reproducibility checks
| Check | What was repeated | Result |
|---|---|---|
| P14.1 floor repeats | DFA n256 C1 and C2d sizes 1-3, 2 repeats each, same config and seed | float run-to-run spread <= 0.04 bits per task (quantised <= 0.2), vs seed-to-seed spreads of 0.05 (size 1) to 2.5 (sizes 2-3); C1 identical; each seed's u reproduced to corr >= 0.99999 |
| P14.1, C2 size 2 | DFA C2 size 2 n256, rep1 and rep2 | both failed the end-of-training compile check on both attempts (rep1 1.99e-4 > 1.09e-4, rep2 2.11e-4 > 1.41e-4) after passing at step 0; the original passed at 1.02e-5. Left failed, not rerun (P24.1) |
| P19b, P19d.2 | C2d size 1, seeds 1-2 (REACHED) and 7-8 (not), current code, no game | all 4 reproduce: same REACHED label, codes within 0.03 bits per task (rule: within 0.1) |
| GENOME_001 2.1, GENOME_002 3 | stored vs recomputed codes; C1+ vs C1 at init; GPU vs CPU probe | run means within 0.0082 bits per task (single C2d tasks up to 0.15 float, 0.92 quantised, traced to the stored TF32 evaluation); C1+ equals C1 bitwise; GPU vs CPU <= 3.9e-5 bits |
| P19c.1-2, P19d.3 | environment of 82 DFA C2d / C1+ runs; Windows event log | REACHED associations confounded with seed and run order; one nvlddmkm event (2026-11-07 06:50:47), inside no sweep run, affecting no result |
| P14.4c (physics) | C2 n64 size 5, lr 3e-3, two deterministic eager reruns | the two reruns are identical (seed 1: 1783.298 bits per task); the original and two default-kernel repeats span 1801.8-1953.7 |
- Retries (P24.2): a retry's compile-check tolerance is never looser than attempt 1's. Vision C3 lr 3e-4, which had
  passed only on a looser retry, passed a recheck at attempt 1's tolerance (1.20e-4 < 2.155e-4).
- Noise floor (P25.2; a hardware finding, P26.2): that vision state's eager floor varies 35.9x over 10 repeats and
  passes attempt 1's tolerance 2 of 10 times, so it is not diagnostic there; DFA floors repeat exactly within a process.

## 5. Not run; notes for v0.5 from the record
- Not run: ES (stall guard; P20.1); P23 and the 12 vision jobs (P26.1; one P23 candidate, C3 lr 1e-3 seeds 1-2, ran
  and is unused); the OOD evaluations (P23.3). Kept failed: the two DFA C2 size-2 floor repeats and ES.
- For v0.5: held-out code as the primary metric, not REACHED (P20.6); C2d's lr selected on the same grid as the
  controls (GENOME_003); a 2x-steps robustness check (P25.1); a pre-registered random job order (P19d.4).