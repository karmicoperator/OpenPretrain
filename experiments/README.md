# Pretraining experiment index

[Archive home](../README.md) · [Methods and calculations](../04_pretraining_dead_ends/verify_dead_ends.py) · [Machine-readable results](../04_pretraining_dead_ends/verified_metrics.json) · [Submit a result](../CONTRIBUTING.md)

## Loss comparisons

Each row compares a variant with its own control. A positive difference means higher validation loss in millinats per token. Near-zero differences may reflect noise. The comparisons cover different budgets, seeds and tasks, so the rows do not form a leaderboard.

| ID | Variant | Control | Difference | Records |
| --- | --- | --- | ---: | --- |
| 01 | Discrete Codebook / VQ (FCR) | P4b base | +742.88 | [Log](../04_pretraining_dead_ends/data/lm_return/) |
| 02 | Converged-KV Reuse (P7a) | Anchored 12-layer model, seed 45 | +517.03 | [Log](../04_pretraining_dead_ends/data/track1_p7_ckv_9000_s45.json) · [Control](../04_pretraining_dead_ends/data/track1_horizon300m_s45.json) |
| 03 | Anderson-1 Secant Backprop | Anchored 12-layer model | +487.67 | [Log](../04_pretraining_dead_ends/data/track1_p2_fineweb_3seed.json) |
| 04 | Periodic Phantom Aliasing (K=6) | Same checkpoint at depth 4 | +416.27 | [Log](../01_pretraining_mirages/data/w2_runs.json) |
| 05 | Sampled-K Alone (Unif 1..7) | 12-layer model | +113.59 | [Log](../04_pretraining_dead_ends/data/track1_p1_fineweb_3seed.json) · [Control](../04_pretraining_dead_ends/data/track1_phase0_3seed.json) |
| 06 | Post-Hoc Depth Router (124M) | Fixed depth 4 | +103.53 | [Log](../03_latent_looping_autopsy/data/diff_router_ph2_s71.json) |
| 07 | Shallow-KV Frozen to Layer-0 | SpiralLevy with full KV | +68.50 | [Log](../04_pretraining_dead_ends/data/track1_p8c_9k_s45.json) · [Control](../04_pretraining_dead_ends/data/track1_p8a_9k_s45.json) |
| 08 | Spherical-Euler Clamping | 12-layer model | +59.72 | [Log](../04_pretraining_dead_ends/data/track1_p1_fineweb_3seed.json) · [Control](../04_pretraining_dead_ends/data/track1_phase0_3seed.json) |
| 09 | Silent 3D-MoE ndim==2 Opt Bug | Dense 12-layer model, multiple differences | +54.36 | [Log](../01_pretraining_mirages/data/w2_runs.json) |
| 10 | Naive DeepSup on Looped LM | P4b base | +48.78 | [Log](../04_pretraining_dead_ends/data/lm_return/) |
| 11 | LoopRMSNorm Alone | 12-layer model | +48.80 | [Log](../04_pretraining_dead_ends/data/track1_p1_fineweb_3seed.json) · [Control](../04_pretraining_dead_ends/data/track1_phase0_3seed.json) |
| 12 | Embedding-SOAP Precond. | B3 WR46 | +44.94 | [Log](../01_pretraining_mirages/data/m50_sweeps/m50_ablation_sweep1.json) |
| 13 | Loop-muP Sandwich Norm | B1 modern, learning rate 0.003 | +35.99 | [Log](../01_pretraining_mirages/data/w2_runs.json) |
| 14 | Coarse Wide8 vs Fine-26 MoE | 26 experts, seed 71 | +20.96 | [Log](../01_pretraining_mirages/data/w2_runs.json) |
| 15 | Negative-Schatten Matrix Opt | Exact eigendecomposition | +18.94 | [Log](../01_pretraining_mirages/data/m50_sweeps/m50_sweep4_v4.json) |
| 16 | Velocity-Routed PS-GQA | U12A with DeltaLoRA | +17.98 | [Log](../04_pretraining_dead_ends/data/track1_p5_3k_s46.json) |
| 17 | SD-Halt Confidence Exiting | Same model at fixed depth 4 | +14.36 | [Log](../04_pretraining_dead_ends/data/track1_p3b_fineweb_3seed.json) |
| 18 | UltraMemPKM (+51M Params) | 18-layer X2Ultra | +12.76 | [Log](../01_pretraining_mirages/data/w2_runs.json) |
| 19 | SoftMTP + CausalJEPA Aux | Dense 12-layer model, seed 71 | +1.59 | [Log](../01_pretraining_mirages/data/w2_runs.json) |
| 20 | SelfProg-DeltaLoRA Fast Wts | Same depth without self-programming | +0.27 | [Log](../01_pretraining_mirages/data/w2_runs.json) |

## Other checks

| ID | Question | Observation | Records |
| --- | --- | --- | --- |
| 21 | Did weight sharing keep its early lead? | The advantage fell from 25.3 to 6.6 millinats. The longer runs took 1.91× the control time. | [98M tokens](../04_pretraining_dead_ends/data/track1_confirm_n6_fresh.json) · [295M tokens, seeds 45–48](../04_pretraining_dead_ends/data/) |
| 22 | Did functional-equivalence distillation improve accuracy? | Across 30 trials the mean was 0.59%, against a 3.23% chance baseline. The highest score was 3.33%. | [Trials](../04_pretraining_dead_ends/data/fe_distill/) |
| 23 | Did the small model improve its backbone? | Vocabulary parameters accounted for 97.4% of the observed gain in the toy comparison. | [Parameter breakdown](../04_pretraining_dead_ends/data/waveH2_vocab_toy_audit.json) |

## Community reports

[View submitted experiments](https://github.com/karmicoperator/OpenPretrain/issues?q=is%3Aissue+%22%5BExperiment%5D%22+in%3Atitle) or [add a record](../CONTRIBUTING.md). Cite the row ID when reporting a replication and describe which conditions changed.
