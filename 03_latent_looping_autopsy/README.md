# Part 3 — Post-Hoc & Uniform-Depth Latent Looping Autopsy

**Run standalone verification:**
```bash
python3 verify_latent_autopsy.py
```

## Included Evidence (`data/`)
- `ouro_1728_p1_3arm_summary.json` — Complete balanced `1,728`-row (`3 arms × 3 depths × 192 paired items`) Ouro-1.4B replay summary (pretrained at `K=4`; `K=8/12` evaluates post-training depth extrapolation), including strict EOS vs. permissive regex counts, McNemar tests, GSM-Symbolic 13-template cluster CIs, E2E causal FLOPs, unshared KV footprint, RTX 4090 wall-clock timings, and Pareto frontier.
- `codex_wall2_counts.json` — Independent matched-compute recount covering looped RLVR (`n = 3,319`), Qwen-0.5B post-hoc latent-CoT collapses, Ouro, and 124M looped MoE.
- `tinyllama_11of11_summary.json` & `tinyllama_11of11_audit_results.json` — Diagnostic review across 11 looped-TinyLlama studies.
- `eqiso_124m_3seed_paired.json`, `diff_router_ph2_s71.json`, `adaptive_halt_purecore124m_s71.json` — Paired 3-seed 124M looped MoE vs. head-matched `18L` controls, the `17.4:1` post-hoc routing cliff, and Euclidean norm-residual halting logs.
- `stage_d2_v9_gpt2_s42.json`, `stage_d2_v10_qwen05b_v10_s42.json`, `stage_d2_v10_qwen05b_b1_text_s42.json` — Raw GPT-2 and Qwen-0.5B post-hoc latent-CoT failure logs.
- Reads depth-curve & pre-pass timing records from `../01_pretraining_mirages/data/w2_runs.json` for the 3-point geometric contraction depth estimator (`K=8/16/64` OOS) and uncounted phantom-pass wall-clock audit.
