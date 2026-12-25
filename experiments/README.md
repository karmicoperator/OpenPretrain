# Experiment index

[OpenPretrain](../README.md) · [Search the CSV](results.csv) · [Metrics JSON](../04_pretraining_dead_ends/verified_metrics.json) · [Verification code](../04_pretraining_dead_ends/verify_dead_ends.py) · [Report a correction](https://github.com/karmicoperator/OpenPretrain/issues/new?template=correction.yml)

[Architecture and KV](#architecture-and-kv) · [Recurrence and halting](#recurrence-and-halting) · [Optimizers](#optimizer-and-auxiliary-losses) · [Scale and diagnostic checks](#scale-and-diagnostic-checks)

Each result compares an experiment with its own control. **+1 mN** means validation loss rose by 0.001 nats per token. Small differences may reflect noise. The models, budgets and evaluation splits differ across rows.

The numbers in the Logs column link to evidence files. For OP-21, the first file covers 98M tokens. The next four cover seeds 45–48 at 295M tokens.

<!-- begin catalog -->

## Architecture and KV

| ID | Experiment | Control | Result | Logs |
| --- | --- | --- | --- | --- |
| OP-01 | Discrete Codebook / VQ (FCR) | P4b base | +742.88 mN | [1](../04_pretraining_dead_ends/data/lm_return/) |
| OP-02 | Converged-KV Reuse (P7a) | Anchored 12-layer model, seed 45 | +517.03 mN | [1](../04_pretraining_dead_ends/data/track1_p7_ckv_9000_s45.json) · [2](../04_pretraining_dead_ends/data/track1_horizon300m_s45.json) |
| OP-07 | Shallow-KV Frozen to Layer-0 | SpiralLevy with full KV | +68.50 mN | [1](../04_pretraining_dead_ends/data/track1_p8c_9k_s45.json) · [2](../04_pretraining_dead_ends/data/track1_p8a_9k_s45.json) |
| OP-13 | Loop-muP Sandwich Norm | B1 modern, learning rate 0.003 | +35.99 mN | [1](../01_pretraining_mirages/data/w2_runs.json) |
| OP-14 | Coarse Wide8 vs Fine-26 MoE | 26 experts, seed 71 | +20.96 mN | [1](../01_pretraining_mirages/data/w2_runs.json) |
| OP-16 | Velocity-Routed PS-GQA | U12A with DeltaLoRA | +17.98 mN | [1](../04_pretraining_dead_ends/data/track1_p5_3k_s46.json) |
| OP-18 | UltraMemPKM (+51M Params) | 18-layer X2Ultra | +12.76 mN | [1](../01_pretraining_mirages/data/w2_runs.json) |

## Recurrence and halting

| ID | Experiment | Control | Result | Logs |
| --- | --- | --- | --- | --- |
| OP-03 | Anderson-1 Secant Backprop | Anchored 12-layer model | +487.67 mN | [1](../04_pretraining_dead_ends/data/track1_p2_fineweb_3seed.json) |
| OP-04 | Periodic Phantom Aliasing (K=6) | Same checkpoint at depth 4 | +416.27 mN | [1](../01_pretraining_mirages/data/w2_runs.json) |
| OP-05 | Sampled-K Alone (Unif 1..7) | 12-layer model | +113.59 mN | [1](../04_pretraining_dead_ends/data/track1_p1_fineweb_3seed.json) · [2](../04_pretraining_dead_ends/data/track1_phase0_3seed.json) |
| OP-06 | Post-Hoc Depth Router (124M) | Fixed depth 4 | +103.53 mN | [1](../03_latent_looping_autopsy/data/diff_router_ph2_s71.json) |
| OP-08 | Spherical-Euler Clamping | 12-layer model | +59.72 mN | [1](../04_pretraining_dead_ends/data/track1_p1_fineweb_3seed.json) · [2](../04_pretraining_dead_ends/data/track1_phase0_3seed.json) |
| OP-10 | Naive DeepSup on Looped LM | P4b base | +48.78 mN | [1](../04_pretraining_dead_ends/data/lm_return/) |
| OP-11 | LoopRMSNorm Alone | 12-layer model | +48.80 mN | [1](../04_pretraining_dead_ends/data/track1_p1_fineweb_3seed.json) · [2](../04_pretraining_dead_ends/data/track1_phase0_3seed.json) |
| OP-17 | SD-Halt Confidence Exiting | Same model at fixed depth 4 | +14.36 mN | [1](../04_pretraining_dead_ends/data/track1_p3b_fineweb_3seed.json) |
| OP-20 | SelfProg-DeltaLoRA Fast Wts | Same depth without self-programming | +0.27 mN | [1](../01_pretraining_mirages/data/w2_runs.json) |

## Optimizer and auxiliary losses

| ID | Experiment | Control | Result | Logs |
| --- | --- | --- | --- | --- |
| OP-09 | Silent 3D-MoE ndim==2 Opt Bug | Dense 12-layer model, multiple differences | +54.36 mN | [1](../01_pretraining_mirages/data/w2_runs.json) |
| OP-12 | Embedding-SOAP Precond. | B3 WR46 | +44.94 mN | [1](../01_pretraining_mirages/data/m50_sweeps/m50_ablation_sweep1.json) |
| OP-15 | Negative-Schatten Matrix Opt | Exact eigendecomposition | +18.94 mN | [1](../01_pretraining_mirages/data/m50_sweeps/m50_sweep4_v4.json) |
| OP-19 | SoftMTP + CausalJEPA Aux | Dense 12-layer model, seed 71 | +1.59 mN | [1](../01_pretraining_mirages/data/w2_runs.json) |

## Scale and diagnostic checks

| ID | Experiment | Control | Result | Logs |
| --- | --- | --- | --- | --- |
| OP-21 | Weight sharing at longer horizons | 12-layer anchored model at 98M and 295M tokens | Loss advantage fell from 25.3 to 6.6 millinats. Runtime was 1.91× the control. | [1](../04_pretraining_dead_ends/data/track1_confirm_n6_fresh.json) · [2](../04_pretraining_dead_ends/data/track1_horizon300m_s45.json) · [3](../04_pretraining_dead_ends/data/track1_horizon300m_s46.json) · [4](../04_pretraining_dead_ends/data/track1_horizon300m_s47.json) · [5](../04_pretraining_dead_ends/data/track1_horizon300m_s48.json) |
| OP-22 | Functional-equivalence self-distillation | Chance accuracy, 3.23% | Mean accuracy was 0.59% across 30 trials. Best accuracy was 3.33%. | [1](../04_pretraining_dead_ends/data/fe_distill/) |
| OP-23 | Vocabulary contribution to the toy model gain | Backbone-only ablation | Vocabulary parameters accounted for 97.4% of the gain. | [1](../04_pretraining_dead_ends/data/waveH2_vocab_toy_audit.json) |

<!-- end catalog -->

## Community reports

[Browse submissions](https://github.com/karmicoperator/OpenPretrain/issues?q=is%3Aissue+%22%5BExperiment%5D%22+in%3Atitle) or [contribute a record](../CONTRIBUTING.md). Include the experiment ID when reporting a replication and explain which conditions changed.
