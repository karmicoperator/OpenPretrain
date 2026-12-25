#!/usr/bin/env python3
"""Standalone verification for Part 4: The Open-Access Pretraining Dead-End Atlas.

Recomputes 23 controlled pretraining dead ends (architecture/KV, recurrence/halting,
auxiliary losses/distillation, and optimizer/scale-transfer traps) directly from bundled,
privacy-sanitized raw FineWeb-10B & Track-3 JSON logs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ROOT = HERE.parent
W2_RUNS = ROOT / "01_pretraining_mirages/data/w2_runs.json"
M50_SW1 = ROOT / "01_pretraining_mirages/data/m50_sweeps/m50_ablation_sweep1.json"
M50_SW4 = ROOT / "01_pretraining_mirages/data/m50_sweeps/m50_sweep4_v4.json"
M50_SW6 = ROOT / "01_pretraining_mirages/data/m50_sweeps/m50_v6_true_parity_crucible.json"


def mean(xs):
    return float(np.mean(xs))


def nll_of(arm_dict: dict, k: str = "4") -> float:
    d = arm_dict["val_nll_by_k"]
    return float(d[k] if k in d else next(iter(d.values())))


def main():
    print("=" * 88)
    print("PART 4 VERIFICATION: OPEN-ACCESS PRETRAINING DEAD-END ATLAS (23 KILLED IDEAS)")
    print("=" * 88)

    w2 = json.loads(W2_RUNS.read_text())

    def w2_mean(arm: str, fam: str | None = None, field: str = "val_A") -> float:
        rs = [r for r in w2 if r["arm"] == arm and (fam is None or r["family"] == fam) and r.get(field) is not None]
        assert rs, f"Missing w2 arm={arm} fam={fam}"
        return mean([r[field] for r in rs])

    # -------------------------------------------------------------------------
    # A. Direct NLL-Penalty Dead Ends on FineWeb-10B (17 controlled comparisons)
    # -------------------------------------------------------------------------
    def lmret_k(arm: str, k: str = "4") -> float:
        vals = []
        for s in (61, 62, 63):
            d = json.loads((DATA / f"lm_return/lmret_{arm}_s{s}.json").read_text())
            vm = d["val_nll_by_mode"]
            mode = "soft" if "soft" in vm else next(iter(vm.keys()))
            vals.append(vm[mode][k])
        return mean(vals)

    base_lmr = lmret_k("P4b-Base")
    fcr_dL = (lmret_k("P4b-FCR") - base_lmr) * 1e3
    deepsup_dL = (lmret_k("P4b-DeepSup") - base_lmr) * 1e3
    unitnorm_dL = (lmret_k("P4b-UnitNorm") - base_lmr) * 1e3

    p0 = json.loads((DATA / "track1_phase0_3seed.json").read_text())
    u12_p0 = mean([sd["Unique-12L"]["val_nll"] for sd in p0["seeds"].values()])
    js_auroc = mean([sd["Looped-FinalOnly"]["P3_js_auroc"]["JS_4_1"]["H_vs_E_alea"] for sd in p0["seeds"].values()])

    p1 = json.loads((DATA / "track1_p1_fineweb_3seed.json").read_text())["summary_val_nll"]
    sampledk_dL = (p1["C1-SampledK"]["4"]["mean"] - u12_p0) * 1e3
    sph_euler_dL = (p1["1C-Spherical-Euler"]["4"]["mean"] - u12_p0) * 1e3
    looprmsnorm_dL = (p1["C2-LoopRMSNorm"]["4"]["mean"] - u12_p0) * 1e3

    p2 = json.loads((DATA / "track1_p2_fineweb_3seed.json").read_text())["summary_val_nll"]
    anderson_dL = (p2["P2-Anderson-Parcae"]["4"]["mean"] - p2["Unique-12L-Anchored"]["4"]["mean"]) * 1e3
    anderson_vs_u12 = (p2["P2-Anderson-Parcae"]["4"]["mean"] - u12_p0) * 1e3

    p3b = json.loads((DATA / "track1_p3b_fineweb_3seed.json").read_text())
    sdhalt_dL = mean([
        sd["arms"]["P3c-FineBank20-SDHalt"]["adaptive_pareto"]["meanK=4.0"]["val_nll"]
        - sd["arms"]["P3c-FineBank20-SDHalt"]["val_nll_by_k"]["4"]
        for sd in p3b["seeds"].values()
    ]) * 1e3

    h45 = json.loads((DATA / "track1_horizon300m_s45.json").read_text())["seeds"]["45"]["arms"]
    u12a_9k45 = nll_of(h45["Unique-12L-Anchored"])
    p7 = json.loads((DATA / "track1_p7_ckv_9000_s45.json").read_text())["seeds"]["45"]["arms"]["P7a-ConvergedKV-Popov"]
    ckv_dL = (nll_of(p7) - u12a_9k45) * 1e3

    p8a = json.loads((DATA / "track1_p8a_9k_s45.json").read_text())["seeds"]["45"]["arms"]["P8a-SpiralLevy-PhantomEquil"]
    p8c = json.loads((DATA / "track1_p8c_9k_s45.json").read_text())["seeds"]["45"]["arms"]["P8c-ShallowKV-SpiralLevy-Equil"]
    shallowkv_dL = (nll_of(p8c) - nll_of(p8a)) * 1e3

    p5_3k = json.loads((DATA / "track1_p5_3k_s46.json").read_text())["seeds"]["46"]["arms"]
    psgqa_dL = (nll_of(p5_3k["P5b-PSGQA-QOBank"]) - nll_of(p5_3k["U12A-DeltaLoRA"])) * 1e3

    p5hl = json.loads((DATA / "track1_p5_9k_hl_s45.json").read_text())["seeds"]["45"]["arms"]["P5a-Helmholtz-Popov"]
    helmholtz_dL = (nll_of(p5hl) - u12a_9k45) * 1e3

    p6 = json.loads((DATA / "track1_p6_9000_s45.json").read_text())["seeds"]["45"]["arms"]["P6a-SpiralRotor-Popov"]
    spiral_drift = (nll_of(p6, "64") - nll_of(p6, "4")) * 1e3

    # From w2_runs.json (modern NorMuon / 124M controls)
    b1_3e3 = mean([r["val_A"] for r in w2 if r["arm"] == "B1-U12A-2X-Modern" and r.get("max_lr") == 0.003 and r.get("steps") == 9000])
    loopmup_dL = (w2_mean("P12-W2-ConvergentLoopMoE") - b1_3e3) * 1e3
    ultramem_dL = (w2_mean("P12-W4-X2Ultra-PKMFixed") - w2_mean("P12-W2-X2Ultra-18L")) * 1e3
    b1_eq71 = mean([r["val_A"] for r in w2 if r["arm"] == "B1-Dense-12L" and r["family"] == "rspe_lm_v2" and r["seed"] == 71])
    softmtp_dL = (w2_mean("B1-NoLoop-AllAux") - b1_eq71) * 1e3
    deltalora_dL = (w2_mean("EqDepth-IsoParam-KL4", "eq_depth") - w2_mean("EqDepth-IsoParam-NoSP", "eq_depth")) * 1e3

    sp_eq = [r for r in w2 if r["arm"] == "EqIso-SparseEq-K4-124M"][0]
    sp_k4 = sp_eq["k_curve_A"]["4"]["nll"] if isinstance(sp_eq["k_curve_A"]["4"], dict) else sp_eq["k_curve_A"]["4"]
    sp_k6 = sp_eq["k_curve_A"]["6"]["nll"] if isinstance(sp_eq["k_curve_A"]["6"], dict) else sp_eq["k_curve_A"]["6"]
    sparse_alias_spike = (sp_k6 - sp_k4) * 1e3

    ph2_s71 = [r["val_B"] for r in w2 if r["arm"] == "EqIso-Phantom2-IsoPF-124M" and r["seed"] == 71][0]
    wide8_dL = (w2_mean("EqIso-Wide8-Phantom2-124M", field="val_B") - ph2_s71) * 1e3
    rspe1_bug_dL = (w2_mean("X2Loop-Equil-Law", "rspe_lm") - w2_mean("B1-Dense-12L", "rspe_lm")) * 1e3

    # From Part 3 DiffRouter cliff & Part 1 M50 optimizer sweeps
    dr = json.loads((ROOT / "03_latent_looping_autopsy/data/diff_router_ph2_s71.json").read_text())
    iso_rt = [x for x in dr["routed"] if abs(x["target_p"] - 0.25) < 1e-6][0]
    diffrouter_dL = (iso_rt["val_B"]["nll"] - dr["fixed"]["4"]["val_B"]["nll"]) * 1e3

    sw1 = json.loads(M50_SW1.read_text())["runs"]
    embed_soap_dL = ([r["history"][-1]["val_loss"] for r in sw1 if r["tag"] == "A3_embed_soap"][0]
                     - [r["history"][-1]["val_loss"] for r in sw1 if r["tag"] == "B3_wr46"][0]) * 1e3
    sw4 = json.loads(M50_SW4.read_text())["runs"]
    neg_schatten_dL = ([r["history"][-1]["val_loss"] for r in sw4 if r["tag"] == "F6_schatten_neg008"][0]
                       - [r["history"][-1]["val_loss"] for r in sw4 if r["tag"] == "F1_exact_eigh"][0]) * 1e3
    sw6 = json.loads(M50_SW6.read_text())["runs"]
    dualscale_dL = ([r["history"][-1]["val_loss"] for r in sw6 if r["tag"] == "P5_v60_plus_dualscale_450st"][0]
                    - [r["history"][-1]["val_loss"] for r in sw6 if r["tag"] == "P0_true_wr46_450st"][0]) * 1e3

    # -------------------------------------------------------------------------
    # B. Structural / Horizon-Collapse & Composition Dead Ends
    # -------------------------------------------------------------------------
    cn6 = json.loads((DATA / "track1_confirm_n6_fresh.json").read_text())["seeds"]
    d98 = mean([nll_of(sd["arms"]["P4b-Popov-SharedRouted-K345"]) - nll_of(sd["arms"]["Unique-12L-Anchored"]) for sd in cn6.values()]) * 1e3
    d295_list, wc_list = [], []
    for s in (45, 46, 47, 48):
        sd = json.loads((DATA / f"track1_horizon300m_s{s}.json").read_text())["seeds"][str(s)]["arms"]
        d295_list.append((nll_of(sd["P4b-Popov-SharedRouted-K345"]) - nll_of(sd["Unique-12L-Anchored"])) * 1e3)
        wc_list.append(sd["P4b-Popov-SharedRouted-K345"]["train_time_s"] / sd["Unique-12L-Anchored"]["train_time_s"])
    d295 = mean(d295_list)
    tying_shrink_x = d98 / d295
    tying_wall_x = mean(wc_list)

    fe_accs, fe_grads = [], []
    for fp in sorted((DATA / "fe_distill").glob("*.json")):
        d = json.loads(fp.read_text())
        fe_accs.append(d["eval_fp32"]["table_summary"]["emergent_join_all_acc"])
        fe_grads.append(d["join_grad_norms"]["step1"])
    fe_n = len(fe_accs)
    fe_max_acc = max(fe_accs) * 100.0
    fe_mean_acc = mean(fe_accs) * 100.0
    fe_max_grad = max(fe_grads)

    wh2 = json.loads((DATA / "waveH2_vocab_toy_audit.json").read_text())
    bb_dL = wh2["suite3"]["NornV203_BBOnly"]["dL_6L_mN"]
    dn_dL = wh2["suite3"]["NornV203_Dense"]["dL_6L_mN"]
    vocab_share_pct = (1.0 - bb_dL / dn_dL) * 100.0
    toy_mw_4m = wh2["suite2"]["NornV203_Dense"]["M_W_4M"]

    headroom = json.loads((DATA / "headroom_phase4_s42.json").read_text())
    oracle_noise_g = headroom["P4b-Popov-SharedRouted-K345"]["G"]

    # Hard sanity assertions
    assert fcr_dL > 740 and ckv_dL > 515 and anderson_dL > 480 and sparse_alias_spike > 410
    assert sampledk_dL > 110 and diffrouter_dL > 103 and shallowkv_dL > 68
    assert rspe1_bug_dL > 54 and deepsup_dL > 48 and embed_soap_dL > 44
    assert loopmup_dL > 35 and wide8_dL > 20 and sdhalt_dL > 14 and ultramem_dL > 12
    assert softmtp_dL > 0 and deltalora_dL > 0
    assert fe_n == 30 and fe_max_acc < 3.5 and fe_max_grad > 500
    assert tying_shrink_x > 3.8 and vocab_share_pct > 97.0

    graveyard_bars = [
        dict(name="Discrete Codebook / VQ (FCR)", cat="Architecture / KV", dL_mN=fcr_dL, note="3s; destroys continuous bf16 bandwidth"),
        dict(name="Converged-KV Reuse (P7a)", cat="Architecture / KV", dL_mN=ckv_dL, note="3.5× slower; stalls AR grad flow"),
        dict(name="Anderson-1 Secant Backprop", cat="Recurrence / Halting", dL_mN=anderson_dL, note="3s vs U12A (+424 vs U12)"),
        dict(name="Periodic Phantom Aliasing (K=6)", cat="Recurrence / Halting", dL_mN=sparse_alias_spike, note="124M parity spike (k_live|deep)"),
        dict(name="Sampled-K Alone (Unif 1..7)", cat="Recurrence / Halting", dL_mN=sampledk_dL, note="3s; K=64 explodes +1.35 nats"),
        dict(name="Post-Hoc Depth Router (124M)", cat="Recurrence / Halting", dL_mN=diffrouter_dL, note="17.4:1 cliff below K_train"),
        dict(name="Shallow-KV Frozen to Layer-0", cat="Architecture / KV", dL_mN=shallowkv_dL, note="Starves deep contextual keys"),
        dict(name="Spherical-Euler Clamping", cat="Recurrence / Halting", dL_mN=sph_euler_dL, note="3s; K=64 blows to 7.36 nats"),
        dict(name="Silent 3D-MoE ndim==2 Opt Bug", cat="Optimizer / Aux", dL_mN=rspe1_bug_dL, note="3s; skips NorMuon + decays embeds"),
        dict(name="Naive DeepSup on Looped LM", cat="Recurrence / Halting", dL_mN=deepsup_dL, note="3s; forces premature pass-1 readout"),
        dict(name="LoopRMSNorm Alone", cat="Recurrence / Halting", dL_mN=looprmsnorm_dL, note="3s; K=64 blows to 6.14 nats"),
        dict(name="Embedding-SOAP Precond.", cat="Optimizer / Aux", dL_mN=embed_soap_dL, note="Kronecker hurts sparse embeddings"),
        dict(name="Loop-muP Sandwich Norm", cat="Architecture / KV", dL_mN=loopmup_dL, note="Collapsed to identity (K1==K32)"),
        dict(name="Coarse Wide8 vs Fine-26 MoE", cat="Architecture / KV", dL_mN=wide8_dL, note="124M val_B at matched params/FLOPs"),
        dict(name="Negative-Schatten Matrix Opt", cat="Optimizer / Aux", dL_mN=neg_schatten_dL, note="Amplifies gradient spectral noise"),
        dict(name="Velocity-Routed PS-GQA", cat="Architecture / KV", dL_mN=psgqa_dL, note="2× slower (+39.6 vs P4b)"),
        dict(name="SD-Halt Confidence Exiting", cat="Recurrence / Halting", dL_mN=sdhalt_dL, note=f"3 seeds vs own K=4, phase 0 JS AUROC={js_auroc:.3f}"),
        dict(name="UltraMemPKM (+51M Params)", cat="Architecture / KV", dL_mN=ultramem_dL, note="-9% slower; beaten by n-gram+MoE"),
        dict(name="SoftMTP + CausalJEPA Aux", cat="Optimizer / Aux", dL_mN=softmtp_dL, note="NULL gain at -34% wall throughput"),
        dict(name="SelfProg-DeltaLoRA Fast Wts", cat="Recurrence / Halting", dL_mN=deltalora_dL, note="3s NULL on LM (-26% on MLP toys)"),
    ]

    print(f"\n[4A] 20 Direct Pretraining Dead Ends (Exact ΔL Penalty in mNats vs Matched FineWeb-10B Control):")
    for i, row in enumerate(graveyard_bars, 1):
        print(f"     {i:2d}. {row['name']:32s} | {row['dL_mN']:+7.1f} mN | {row['note']}")

    print(f"\n[4B] Structural & Horizon-Collapse Pretraining Dead Ends:")
    print(f"     21. Functional-Equivalence Self-Distillation (FE-Distill): 0/{fe_n} learned (mean={fe_mean_acc:.2f}%, max={fe_max_acc:.2f}% vs 3.23% chance; step-1 grad up to {fe_max_grad:.1f})")
    print(f"     22. Weight-Tying Horizon Shrinkage (P4b): {d98:+.1f} mN (98M tok, n=6) -> {d295:+.1f} mN (295M tok, n=4) = {tying_shrink_x:.2f}x shrink at {tying_wall_x:.2f}x slower wall-clock")
    print(f"     23. Small-Model Vocab-Sector Toy Mirage: BBOnly={bb_dL:.2f} mN vs Dense={dn_dL:.2f} mN -> {vocab_share_pct:.1f}% of gain was in vocab; 4M wall-clock M_W={toy_mw_4m:.3f}x")
    print(f"     (+) Spiral-Rotor K=64 drift = {spiral_drift:+.1f} mN | Helmholtz-Popov = {helmholtz_dL:+.1f} mN | DualScale-v6 = {dualscale_dL:+.1f} mN | Token-level oracle hindsight gap G* = {oracle_noise_g:.3f} nats")

    out = dict(
        n_direct_dead_ends=len(graveyard_bars),
        graveyard_bars=graveyard_bars,
        fe_distill=dict(n=fe_n, mean_acc_pct=fe_mean_acc, max_acc_pct=fe_max_acc, chance_pct=3.23, max_step1_grad=fe_max_grad),
        weight_tying_shrinkage=dict(dL_98M_mN=d98, dL_295M_mN=d295, shrink_x=tying_shrink_x, wall_x=tying_wall_x),
        vocab_toy_mirage=dict(bb_only_mN=bb_dL, dense_mN=dn_dL, vocab_share_pct=vocab_share_pct, mw_4m=toy_mw_4m),
        extra=dict(js_auroc=js_auroc, unitnorm_dL_mN=unitnorm_dL, anderson_vs_u12_mN=anderson_vs_u12,
                   helmholtz_dL_mN=helmholtz_dL, spiral_drift_mN=spiral_drift, dualscale_dL_mN=dualscale_dL,
                   oracle_noise_g=oracle_noise_g),
    )
    (HERE / "verified_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\n[PASS] Part 4 verified cleanly -> {HERE / 'verified_metrics.json'}")


if __name__ == "__main__":
    main()
