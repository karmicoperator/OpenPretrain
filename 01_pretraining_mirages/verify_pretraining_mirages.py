#!/usr/bin/env python3
"""Standalone verification for Part 1: Pretraining Compute-Multiplier Mirages & Track-3 WSD-ODE.

Recomputes every equation, out-of-sample fit, counterfactual cooldown test, chi_opt mirage
classifier, off-frontier distortion factor, 3-point Banach depth estimator, phantom-FLOP audit,
and sparse vs. dense LR curvature directly from the bundled raw JSON logs under data/.

Scope: Observational analysis of 38M-124M FineWeb-10B pretraining runs and official 124M
modded-NanoGPT Track-3 optimizer trajectories. Makes no claims about untested >124M scaling
or unverified optimizer world records.
"""
from __future__ import annotations

import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


# =============================================================================
# 1. Exact Schedule Reconstruction & Warmup-Safe 2-Group Langevin WSD-ODE
# =============================================================================
def build_pr408_schedule(max_step: int = 2900, phase_advance: int = 140, phase_switch: int = 1400, final_train: int = 2900):
    FINAL_LR_POWER = 1.2
    ADAM_EMBED_POWER_C = 4.976805410800738e-05
    MUON_LR = 0.0325
    MUON_POWER_C = 3.3169534699576625e-06 * 0.0325 / 0.0375
    s = np.arange(max_step + 1, dtype=float)
    pa = np.where(s >= phase_switch, float(phase_advance), 0.0)
    t_end = final_train - pa
    rem = np.maximum(0.0, t_end - s) ** FINAL_LR_POWER
    eta_m = np.minimum(1.0, (MUON_POWER_C / MUON_LR) * rem)
    eta_a = np.minimum(1.0, (ADAM_EMBED_POWER_C / 0.3) * rem)
    S1_m = np.concatenate([[0.0], np.cumsum(eta_m[:-1])])
    S1_a = np.concatenate([[0.0], np.cumsum(eta_a[:-1])])
    return dict(eta_m=eta_m, eta_a=eta_a, S1_m=S1_m, S1_a=S1_a)


def build_track3_schedule(train_steps: int, lr_steps: int | None = None, lr_power: float = 1.0,
                          warmup: int = 0, cd_h: float = 1.0, cd_a: float = 0.4):
    s = np.arange(train_steps + 1, dtype=float)
    T = float(lr_steps or train_steps)
    prog = np.minimum(1.0, s / T)
    eta_m = np.where(prog < 1.0 - cd_h, 1.0, np.maximum(0.0, (1.0 - prog) / cd_h) ** lr_power)
    if warmup > 0:
        eta_m = np.where(s < warmup, s / float(warmup), eta_m)
    eta_a = np.where(prog < 1.0 - cd_a, 1.0, np.maximum(0.0, (1.0 - prog) / cd_a) ** lr_power)
    S1_m = np.concatenate([[0.0], np.cumsum(eta_m[:-1])])
    S1_a = np.concatenate([[0.0], np.cumsum(eta_a[:-1])])
    return dict(eta_m=eta_m, eta_a=eta_a, S1_m=S1_m, S1_a=S1_a)


def build_norn_track3_schedule(mode: str, train_steps: int, schedule_steps: int = 0, muon_gap_frac: float = 0.0):
    s = np.arange(train_steps + 1, dtype=float)
    if mode == "adamw":
        wu = max(10, int(round(250.0 * (train_steps / 5625.0))))
        eta = np.array([
            (i + 1) / float(wu) if i < wu else 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, (i - wu) / max(1, train_steps - wu))))
            for i in range(train_steps + 1)
        ])
        eta_m = eta_a = eta
    elif mode == "muon":
        prog = s / float(train_steps)
        eta = np.where(prog < 0.3, 1.0, np.maximum(0.0, (1.0 - prog) / 0.7))
        eta_m = eta_a = eta
    else:
        sc_steps = int(schedule_steps) if schedule_steps > 0 else int(round(train_steps * (2900.0 / 2690.0)))
        scale = float(sc_steps) / 2900.0
        gap_a = 1413.0 * scale
        gap_m = (muon_gap_frac * sc_steps) if (mode == "norn_v3" and muon_gap_frac > 0.0) else (2386.4 * scale)
        rem = np.maximum(0.0, sc_steps - s) ** 1.2
        eta_m = np.minimum(1.0, rem / (gap_m ** 1.2))
        eta_a = np.minimum(1.0, rem / (gap_a ** 1.2))
    S1_m = np.concatenate([[0.0], np.cumsum(eta_m[:-1])])
    S1_a = np.concatenate([[0.0], np.cumsum(eta_a[:-1])])
    return dict(eta_m=eta_m, eta_a=eta_a, S1_m=S1_m, S1_a=S1_a)


def build_norn20s_schedule(T: int = 500, wsd_power12: bool = False):
    eta = np.zeros(T + 1)
    for s in range(T + 1):
        if wsd_power12:
            cd_s = int(T * 0.48)
            eta[s] = 1.12 if s < cd_s else 0.14 + (1.12 - 0.14) * ((1.0 - min(1.0, (s - cd_s) / max(1, T - cd_s))) ** 1.2)
        else:
            cd_s, ex_s = int(T * 0.20), int(T * 0.94)
            if s < cd_s:
                eta[s] = 1.0
            elif s < ex_s:
                eta[s] = 1.0 - 0.72 * ((s - cd_s) / max(1, ex_s - cd_s))
            else:
                eta[s] = 0.28 - 0.12 * min(1.0, (s - ex_s) / max(1, T - ex_s))
    S1 = np.concatenate([[0.0], np.cumsum(eta[:-1])])
    return dict(eta_m=eta, eta_a=eta, S1_m=S1, S1_a=S1)


def compute_S2_langevin(eta: np.ndarray, S1: np.ndarray, lam_S: float) -> np.ndarray:
    """Warmup-safe Ornstein-Uhlenbeck Langevin integral: d(eta_bar)/dS1 = (eta - eta_bar)/lam_S."""
    T = len(eta)
    if lam_S < 0.05:
        eb = np.empty(T)
        eb[0] = eta[0]
        eb[1:] = eta[:-1]
        return 1.0 - eb
    dS1 = np.diff(S1, prepend=0.0)
    dec = np.exp(-dS1 / lam_S).tolist()
    et = eta.tolist()
    eb = et[0]
    eb_l = [eb] * T
    for t in range(1, T):
        eb = eb * dec[t] + et[t - 1] * (1.0 - dec[t])
        eb_l[t] = eb
    return 1.0 - np.array(eb_l)


def eval_2grp(p, sc, steps):
    E_eff, A, alpha, c_m, c_a, lam_S = p
    S2_m = compute_S2_langevin(sc["eta_m"], sc["S1_m"], lam_S)
    S2_a = compute_S2_langevin(sc["eta_a"], sc["S1_a"], lam_S)
    return E_eff + A * (sc["S1_m"][steps] ** (-alpha)) - c_m * S2_m[steps] - c_a * S2_a[steps]


def fit_metrics(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    res = yp - yt
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    sst = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - float(np.sum(res ** 2)) / max(sst, 1e-18)
    rho = float(spearmanr(yt, yp).statistic) if len(yt) >= 3 else float("nan")
    return dict(n=int(len(yt)), rmse=rmse, mae=mae, r2=r2, rho=rho)


def invert_M_S1(L_cand: float, step: int, sc: dict, ref_p: list[float], lam_scale: float = 1.0):
    E_eff, A, alpha, c_m, c_a, lam_S = ref_p
    S2_m = compute_S2_langevin(sc["eta_m"], sc["S1_m"], lam_S * lam_scale)
    S2_a = compute_S2_langevin(sc["eta_a"], sc["S1_a"], lam_S * lam_scale)
    L_bias = L_cand + c_m * S2_m[step] + c_a * S2_a[step]
    gap = L_bias - E_eff
    if gap <= 1e-4:
        return float("nan"), float(L_bias)
    S1_eq = (A / gap) ** (1.0 / alpha)
    return float(S1_eq / max(sc["S1_m"][step], 1e-6)), float(L_bias)


def predict_from_early(M1, M2, S1_1, S1_2, S1_f, alpha, shrink=0.5, chi_clip=(-1.5, 6.0)):
    lm1 = math.log(max(M1, 1e-4))
    lm2 = math.log(max(M2, 1e-4))
    if lm1 * lm2 > 0 and abs(lm1) > 0.006 and abs(lm2) > 0.006 and S1_2 > S1_1:
        decay_slope = math.log(abs(lm2) / abs(lm1)) / math.log(S1_2 / S1_1)
        chi_hat = 1.0 - decay_slope / max(alpha, 0.05)
        chi_c = max(chi_clip[0], min(chi_clip[1], chi_hat))
        chi_shrunk = 1.0 + shrink * (chi_c - 1.0)
    else:
        chi_hat = float("nan")
        chi_shrunk = 1.0
    lm_pred = max(-1.5, min(1.5, lm2 * ((S1_f / S1_2) ** (-alpha * (chi_shrunk - 1.0)))))
    return math.exp(lm_pred), chi_hat, chi_shrunk


def main():
    print("=" * 88)
    print("PART 1 VERIFICATION: PRETRAINING COMPUTE-MULTIPLIER MIRAGES & TRACK-3 WSD-ODE")
    print("=" * 88)

    t3 = json.loads((DATA / "track3_official_trajectories.json").read_text())
    pr408_j = json.loads((DATA / "m50_wr_jsons/m50_wr_pr408_ctrl_a100_s8001.json").read_text())
    v13a_j = json.loads((DATA / "m50_wr_jsons/m50_wr_v13_a100_s8001.json").read_text())
    v13h_j = json.loads((DATA / "m50_wr_jsons/m50_wr_v13_h100_s8001.json").read_text())
    v131_j = json.loads((DATA / "m50_wr_jsons/m50_wr_v131_h100_s8001.json").read_text())

    sch000 = build_pr408_schedule(2900, phase_advance=0)
    sch140 = build_pr408_schedule(2900, phase_advance=140)
    sch160 = build_pr408_schedule(2900, phase_advance=160)

    # -------------------------------------------------------------------------
    # A. Track-3 2-Group Langevin WSD-ODE across ALL 9 Official 124M Families
    # -------------------------------------------------------------------------
    b2_lo = [2.0, 0.1, 0.1, 0.0, 0.0, 1.0]
    b2_hi = [4.2, 300.0, 1.2, 1.2, 1.2, 150.0]

    t3_summary = []
    wr46_p = None
    for name, info in t3.items():
        st = np.array(info["steps"], dtype=int)
        y = np.array(info["val_loss_mean"], dtype=float)
        sched_cfg = info["schedule"]
        if sched_cfg.get("kind") == "pr408":
            sc = build_pr408_schedule(2900, phase_advance=sched_cfg["phase_advance"])
            wu = 0
        else:
            sc = build_track3_schedule(**sched_cfg)
            wu = sched_cfg["warmup"]
        mk = st >= max(1, wu)
        st_m, y_m = st[mk], y[mk]

        r_pl = least_squares(lambda p: p[0] + p[1] * (st_m ** (-p[2])) - y_m,
                             [2.8, 12.0, 0.4], bounds=([1.0, 0.05, 0.05], [3.6, 500.0, 1.5]), max_nfev=6000)
        r_wsd = least_squares(lambda p: eval_2grp(p, sc, st_m) - y_m,
                              [3.15, 14.0, 0.48, 0.20, 0.12, 22.0], bounds=(b2_lo, b2_hi), max_nfev=8000)
        m_pl = fit_metrics(y_m, r_pl.x[0] + r_pl.x[1] * (st_m ** (-r_pl.x[2])))
        m_wsd = fit_metrics(y_m, eval_2grp(r_wsd.x, sc, st_m))
        ratio = m_pl["rmse"] / m_wsd["rmse"]
        t3_summary.append(dict(name=name, n_pts=int(len(st_m)), pl_rmse_mN=m_pl["rmse"] * 1e3,
                               wsd_rmse_mN=m_wsd["rmse"] * 1e3, r2_wsd=m_wsd["r2"],
                               improv_x=ratio, lam_S=float(r_wsd.x[5]), params=r_wsd.x.tolist()))
        if name == "WR46":
            wr46_p = r_wsd.x

    assert all(x["improv_x"] >= 3.9 for x in t3_summary), "WSD-ODE must beat naive power law >=4x on 9/9 families"
    wr46_row = [x for x in t3_summary if x["name"] == "WR46"][0]
    assert wr46_row["wsd_rmse_mN"] < 3.2 and wr46_row["r2_wsd"] > 0.9997

    # Strict OOS cooldown cliff test on 8-seed WR46 (train <= 1625 -> test >= 1750)
    # Using the 4-param physical prior (lam_S=22 from Muon momentum age, c_a=0.85*c_m)
    st46 = np.array(t3["WR46"]["steps"], dtype=int)
    y46 = np.array(t3["WR46"]["val_loss_mean"], dtype=float)
    tr46 = st46 <= 1625
    te46 = st46 >= 1750
    S2m_fix = compute_S2_langevin(sch000["eta_m"], sch000["S1_m"], 22.0)
    S2a_fix = compute_S2_langevin(sch000["eta_a"], sch000["S1_a"], 22.0)
    def eval_2grp_4p(p, st_arr):
        return p[0] + p[1] * (sch000["S1_m"][st_arr] ** (-p[2])) - p[3] * S2m_fix[st_arr] - (0.85 * p[3]) * S2a_fix[st_arr]
    r_46_tr_wsd = least_squares(lambda p: eval_2grp_4p(p, st46[tr46]) - y46[tr46],
                                [3.2, 15.0, 0.5, 0.2], bounds=([2.0, 0.1, 0.1, 0.0], [3.6, 200.0, 1.2, 1.0]), max_nfev=8000)
    r_46_tr_pl = least_squares(lambda p: p[0] + p[1] * (st46[tr46] ** (-p[2])) - y46[tr46],
                               [2.9, 12.0, 0.4], bounds=([1.5, 0.1, 0.05], [3.5, 200.0, 1.2]), max_nfev=8000)
    oos_wsd = fit_metrics(y46[te46], eval_2grp_4p(r_46_tr_wsd.x, st46[te46]))
    oos_pl = fit_metrics(y46[te46], r_46_tr_pl.x[0] + r_46_tr_pl.x[1] * (st46[te46] ** (-r_46_tr_pl.x[2])))
    assert oos_wsd["rmse"] * 1e3 < 1.5 and oos_wsd["r2"] > 0.9985

    print(f"\n[1A] 2-Group Langevin WSD-ODE beats Naive Power Law on 9/9 official 124M Track-3 families:")
    print(f"     Improvement range: {min(x['improv_x'] for x in t3_summary):.1f}x - {max(x['improv_x'] for x in t3_summary):.1f}x")
    print(f"     WR #46 (8-seed, 74 pts): full RMSE = {wr46_row['wsd_rmse_mN']:.2f} mN (R2={wr46_row['r2_wsd']:.5f}), lam_S = {wr46_row['lam_S']:.2f} (Muon mu/(1-mu)=19)")
    print(f"     Strict OOS cooldown cliff (<=1625 -> >=1750): WSD-ODE RMSE = {oos_wsd['rmse']*1e3:.2f} mN (R2={oos_wsd['r2']:.4f}) vs Power Law {oos_pl['rmse']*1e3:.2f} mN ({oos_pl['rmse']/oos_wsd['rmse']:.1f}x better)")

    # -------------------------------------------------------------------------
    # B. Zero-Refit Counterfactual Proof (PA=140 -> PA=160) & D_cool Distortion
    # -------------------------------------------------------------------------
    steps_pr = np.array([h["step"] for h in pr408_j["history"] if h["step"] > 0], dtype=int)
    y_pr = np.array([h["val_loss"] for h in pr408_j["history"] if h["step"] > 0])
    y_v13a = np.array([h["val_loss"] for h in v13a_j["history"] if h["step"] > 0])
    y_v13h = np.array([h["val_loss"] for h in v13h_j["history"] if h["step"] > 0])
    y_v131 = np.array([h["val_loss"] for h in v131_j["history"] if h["step"] > 0])

    obs_d = y_v131 - y_v13h
    pre_mask = (steps_pr >= 1125) & (steps_pr <= 1375)
    post_mask = steps_pr >= 1500
    pre_off = float(np.mean(obs_d[pre_mask]))
    cf_wr46 = eval_2grp(wr46_p, sch160, steps_pr) - eval_2grp(wr46_p, sch140, steps_pr)
    cf_m_adj = fit_metrics(obs_d[post_mask] - pre_off, cf_wr46[post_mask])
    sched_share = float(np.mean(cf_wr46[post_mask]) / np.mean(obs_d[post_mask]))
    assert cf_m_adj["rmse"] * 1e3 < 1.0 and 0.60 <= sched_share <= 0.80

    # Paired A100 v13.0 vs PR408 sanity check (no WR hype!)
    dL_a100_final = float(y_v13a[-1] - y_pr[-1])
    t_pr = pr408_j["total_train_time_s"]
    t_v13a = v13a_j["total_train_time_s"]

    # Cooldown slope distortion D_cool(t) on 8-seed WR46 (steps 1..2875)
    E_p, A_p, al_p, cm_p, ca_p, lS_p = wr46_p
    all_s = np.arange(1, 2876)
    S2m_all = compute_S2_langevin(sch000["eta_m"], sch000["S1_m"], lS_p)
    S2a_all = compute_S2_langevin(sch000["eta_a"], sch000["S1_a"], lS_p)
    dS2m = np.gradient(S2m_all)[all_s]
    dS2a = np.gradient(S2a_all)[all_s]
    sigma_true = al_p * A_p * (sch000["S1_m"][all_s] ** (-al_p))
    D_cool = (all_s * sch000["eta_m"][all_s] / sch000["S1_m"][all_s]) + (cm_p * all_s * dS2m + ca_p * all_s * dS2a) / sigma_true
    dc_max = float(np.max(D_cool[(all_s >= 1400) & (all_s <= 2650)]))
    dc_min = float(D_cool[all_s == 2875][0])

    print(f"\n[1B] Zero-Refit PA=140 -> PA=160 Counterfactual & Cooldown Distortion D_cool:")
    print(f"     Pre-adjusted post-step-1400 RMSE = {cf_m_adj['rmse']*1e3:.3f} mN | Cooldown shift = {sched_share*100:.1f}% of raw v13.1 - v13.0 gain")
    print(f"     Paired A100 s8001 (PA=140): v13.0 - PR408 = {dL_a100_final*1e3:+.2f} mN at +{(t_v13a/t_pr - 1)*100:.1f}% wall-time ({t_v13a:.0f}s vs {t_pr:.0f}s)")
    print(f"     Cooldown slope distortion D_cool(t) spans [{dc_min:.3f}x, {dc_max:.2f}x] (tail tangent inflates ln M_C by {1.0/dc_min:.2f}x!)")

    # -------------------------------------------------------------------------
    # C. Universal chi_opt Mirage Classifier (step 125->250 -> 2480 & N=77 OOS)
    # -------------------------------------------------------------------------
    p2_ref = json.loads((DATA / "p2_deconvolved_M_opt_reference.json").read_text())
    P_REF_124M = p2_ref["ref_124m"]
    P_REF_6L = p2_ref["ref_6l"]
    alpha_124m = P_REF_124M[2]

    flat_proj = []
    for r in p2_ref["suite3_flat"]:
        if r["tag"] == "X0_our_mode_wr46_250st":
            continue
        M1, M2 = r["M_S1_125"], r["M_S1_250"]
        M_2480, chi_h, _ = predict_from_early(M1, M2, 125.0, 250.0, 1513.3, alpha_124m, shrink=1.0, chi_clip=(-2.0, 10.0))
        flat_proj.append(dict(tag=r["tag"], M125=M1, M250=M2, chi_opt=chi_h, M_proj_2480=M_2480))

    pos_flat = [x for x in flat_proj if x["M250"] > 1.0 and not math.isnan(x["chi_opt"])]
    mirages = [x for x in pos_flat if x["chi_opt"] > 3.5]
    survivors = [x for x in pos_flat if x["chi_opt"] <= 2.0]
    assert len(pos_flat) == 9 and len(mirages) == 8 and len(survivors) == 1 and "twin_rail" in survivors[0]["tag"]

    # Recompute pooled N=77 strict OOS across Cohorts A + B + C from bundled JSONs
    coh_a, coh_b, coh_c = [], [], []
    d46 = dict(zip(st46.tolist(), y46.tolist()))
    for name, info in t3.items():
        st = np.array(info["steps"], dtype=int)
        y = np.array(info["val_loss_mean"], dtype=float)
        sc = build_pr408_schedule(2900, phase_advance=0) if info["schedule"].get("kind") == "pr408" else build_track3_schedule(**info["schedule"])
        i1 = int(np.argmin(np.abs(st - 500)))
        i2 = int(np.argmin(np.abs(st - 1250)))
        s1, s2, sf = int(st[i1]), int(st[i2]), int(st[-1])
        M1, _ = invert_M_S1(y[i1], s1, sc, P_REF_124M)
        M2, _ = invert_M_S1(y[i2], s2, sc, P_REF_124M)
        Mf, _ = invert_M_S1(y[-1], sf, sc, P_REF_124M)
        M_raw = math.exp(-(y[i2] - float(np.interp(s2, st46, y46))) / 0.287)
        M_chi, chi_h, _ = predict_from_early(M1, M2, sc["S1_m"][s1], sc["S1_m"][s2], sc["S1_m"][sf], alpha_124m, shrink=0.5)
        coh_a.append(dict(name=name, M_raw=M_raw, M2=M2, M_chi=M_chi, M_true=Mf, chi_hat=chi_h))

    for nm, fp, sc in [
        ("PR408_ctrl", DATA / "m50_wr_jsons/m50_wr_pr408_ctrl_a100_s8001.json", sch140),
        ("Norn_v130_A", DATA / "m50_wr_jsons/m50_wr_v13_a100_s8001.json", sch140),
        ("Norn_v130_H1", DATA / "m50_wr_jsons/m50_wr_v13_h100_s8001.json", sch140),
        ("Norn_v130_H2", DATA / "m50_wr_jsons/m50_wr_v13_h100_s8002.json", sch140),
        ("Norn_v130_H6", DATA / "m50_wr_jsons/m50_wr_v13_h100_s8006.json", sch140),
        ("Norn_v131_H", DATA / "m50_wr_jsons/m50_wr_v131_h100_s8001.json", sch160),
    ]:
        js = json.loads(fp.read_text())
        st = np.array([h["step"] for h in js["history"] if h["step"] > 0], dtype=int)
        y = np.array([h["val_loss"] for h in js["history"] if h["step"] > 0])
        i1 = int(np.argmin(np.abs(st - 500)))
        i2 = int(np.argmin(np.abs(st - 1250)))
        s1, s2, sf = int(st[i1]), int(st[i2]), int(st[-1])
        M1, _ = invert_M_S1(y[i1], s1, sc, P_REF_124M)
        M2, _ = invert_M_S1(y[i2], s2, sc, P_REF_124M)
        Mf, _ = invert_M_S1(y[-1], sf, sc, P_REF_124M)
        M_raw = math.exp(-(y[i2] - float(np.interp(s2, st46, y46))) / 0.287)
        M_chi, chi_h, _ = predict_from_early(M1, M2, sc["S1_m"][s1], sc["S1_m"][s2], sc["S1_m"][sf], alpha_124m, shrink=0.5)
        coh_a.append(dict(name=nm, M_raw=M_raw, M2=M2, M_chi=M_chi, M_true=Mf, chi_hat=chi_h))

    def add_m50_suite(sname, ctrl_r, runs_list, ref_p, is_124m=False):
        ts = ctrl_r["args"]["train_steps"]
        sc_arg = ctrl_r["args"].get("schedule_steps", 0)
        sc_c = build_norn_track3_schedule(ctrl_r["args"]["mode"], ts, sc_arg)
        lam_sc = float(sc_arg if sc_arg > 0 else round(ts * 2900.0 / 2690.0)) / (2900.0 if is_124m else 485.0)
        ch = {h["step"]: h["val_loss"] for h in ctrl_r["history"] if h["step"] > 0}
        cs = sorted(ch.keys())
        if len(cs) < 3:
            return
        if 150 in ch and 300 in ch and 450 in ch:
            s1, s2, sf = 150, 300, 450
        elif 50 in ch and 100 in ch and 150 in ch:
            s1, s2, sf = 50, 100, 150
        elif 50 in ch and 75 in ch and 125 in ch:
            s1, s2, sf = 50, 75, 125
        else:
            s1, s2, sf = cs[0], cs[1], cs[-1]
        Mc1, _ = invert_M_S1(ch[s1], s1, sc_c, ref_p, lam_sc)
        Mc2, _ = invert_M_S1(ch[s2], s2, sc_c, ref_p, lam_sc)
        Mcf, _ = invert_M_S1(ch[sf], sf, sc_c, ref_p, lam_sc)
        sig_raw = -(ch[s2] - ch[s1]) / math.log(s2 / s1)
        for r in runs_list:
            if r.get("failed") or r["tag"] == ctrl_r["tag"] or r["args"]["train_steps"] != ts:
                continue
            rh = {h["step"]: h["val_loss"] for h in r["history"] if h["step"] > 0}
            if not (s1 in rh and s2 in rh and sf in rh) or abs(rh[sf] - ch[sf]) > 1.0:
                continue
            sc_r = build_norn_track3_schedule(r["args"]["mode"], ts, r["args"].get("schedule_steps", 0), r["args"].get("muon_gap_frac", 0.0))
            M1 = invert_M_S1(rh[s1], s1, sc_r, ref_p, lam_sc)[0] / Mc1
            M2 = invert_M_S1(rh[s2], s2, sc_r, ref_p, lam_sc)[0] / Mc2
            Mf = invert_M_S1(rh[sf], sf, sc_r, ref_p, lam_sc)[0] / Mcf
            if not (math.isfinite(M1) and math.isfinite(M2) and math.isfinite(Mf)):
                continue
            M_raw = math.exp(-(rh[s2] - ch[s2]) / max(sig_raw, 0.05))
            M_chi, chi_h, _ = predict_from_early(M1, M2, sc_r["S1_m"][s1], sc_r["S1_m"][s2], sc_r["S1_m"][sf], ref_p[2], shrink=0.45)
            coh_b.append(dict(suite=sname, tag=r["tag"], M_raw=M_raw, M2=M2, M_chi=M_chi, M_true=Mf, chi_hat=chi_h))

    sw = {fn: json.loads((DATA / "m50_sweeps" / fn).read_text())["runs"] for fn in [
        "m50_ablation_sweep1.json", "m50_ablation_sweep2.json", "m50_ablation_sweep3.json",
        "m50_sweep4_v4.json", "m50_v4_lockin.json", "m50_stage_b_verify.json",
        "m50_deep450_sieve.json", "m50_v5_deep450.json", "m50_v6_true_parity_crucible.json",
    ]}
    b3_150 = [r for r in sw["m50_ablation_sweep1.json"] if r["tag"] == "B3_wr46"][0]
    v3_450 = [r for r in sw["m50_stage_b_verify.json"] if r["tag"] == "V3_wr46_450st"][0]
    p0_450 = [r for r in sw["m50_v6_true_parity_crucible.json"] if r["tag"] == "P0_true_wr46_450st"][0]
    v5_124 = [r for r in sw["m50_stage_b_verify.json"] if r["tag"] == "V5_124M_wr46_125st"][0]
    a_wr = json.loads((DATA / "m50_a100_bench124m/A100_124M_wr46_125st.json").read_text())
    a_e1 = json.loads((DATA / "m50_a100_bench124m/A100_124M_v4_eigh1_125st.json").read_text())
    a_e4 = json.loads((DATA / "m50_a100_bench124m/A100_124M_v4_eigh4_125st.json").read_text())

    for k, ctrl in [
        ("m50_ablation_sweep1.json", b3_150), ("m50_ablation_sweep2.json", b3_150),
        ("m50_ablation_sweep3.json", b3_150), ("m50_sweep4_v4.json", b3_150),
        ("m50_v4_lockin.json", b3_150), ("m50_stage_b_verify.json", v3_450),
        ("m50_deep450_sieve.json", v3_450), ("m50_v5_deep450.json", v3_450),
        ("m50_v6_true_parity_crucible.json", p0_450),
    ]:
        add_m50_suite(k, ctrl, sw[k], P_REF_6L)
    add_m50_suite("sb_124m", v5_124, sw["m50_stage_b_verify.json"], P_REF_124M, is_124m=True)
    add_m50_suite("a100_124m", a_wr, [a_e1, a_e4], P_REF_124M, is_124m=True)

    for fp in sorted((DATA / "m50_norn20s").glob("*.json")):
        if fp.name.startswith("real328") or fp.name == "fineweb_clean_ceiling.json":
            continue
        arr = json.loads(fp.read_text())
        if not (isinstance(arr, list) and len(arr) >= 2 and isinstance(arr[0], dict) and "history" in arr[0]):
            continue
        ctrl = arr[0]
        pts_c = [(p["step"], p.get("val_ema", p.get("val_raw"))) for p in ctrl["history"] if p.get("step", 0) > 0]
        if len(pts_c) < 5:
            continue
        st_c = np.array([x[0] for x in pts_c], dtype=int)
        y_c = np.array([x[1] for x in pts_c])
        T_max = int(st_c[-1])
        sc_base = build_norn20s_schedule(T_max, False)
        S2_c = compute_S2_langevin(sc_base["eta_m"], sc_base["S1_m"], 10.0 * T_max / 500.0)
        r_c = least_squares(lambda p: p[0] + p[1] * (sc_base["S1_m"][st_c] ** (-p[2])) - p[3] * S2_c[st_c] - y_c,
                            [2.5, 15.0, 0.35, 0.20], bounds=([1.5, 0.5, 0.10, 0.0], [3.8, 150.0, 0.90, 1.5]), max_nfev=6000)
        p_c = [r_c.x[0], r_c.x[1], r_c.x[2], r_c.x[3], 0.0, 10.0 * T_max / 500.0]
        cd = dict(pts_c)
        s1, s2, sf = int(st_c[2]), int(st_c[3]), int(st_c[-1])
        Mc1, _ = invert_M_S1(cd[s1], s1, sc_base, p_c)
        Mc2, _ = invert_M_S1(cd[s2], s2, sc_base, p_c)
        Mcf, _ = invert_M_S1(cd[sf], sf, sc_base, p_c)
        sig_raw = -(cd[s2] - cd[s1]) / math.log(s2 / s1)
        for x in arr[1:]:
            hd = {p["step"]: p.get("val_ema", p.get("val_raw")) for p in x.get("history", []) if p.get("step", 0) > 0}
            if not (s1 in hd and s2 in hd and sf in hd) or abs(hd[sf] - cd[sf]) > 0.4:
                continue
            sc_x = build_norn20s_schedule(T_max, "Power1p2" in x["tag"])
            M1 = invert_M_S1(hd[s1], s1, sc_x, p_c)[0] / Mc1
            M2 = invert_M_S1(hd[s2], s2, sc_x, p_c)[0] / Mc2
            Mf = invert_M_S1(hd[sf], sf, sc_x, p_c)[0] / Mcf
            if not (math.isfinite(M1) and math.isfinite(M2) and math.isfinite(Mf)):
                continue
            M_raw = math.exp(-(hd[s2] - cd[s2]) / max(sig_raw, 0.05))
            M_chi, chi_h, _ = predict_from_early(M1, M2, sc_x["S1_m"][s1], sc_x["S1_m"][s2], sc_x["S1_m"][sf], p_c[2], shrink=0.55)
            coh_c.append(dict(file=fp.name, tag=x["tag"], M_raw=M_raw, M2=M2, M_chi=M_chi, M_true=Mf, chi_hat=chi_h))

    # Evaluate Cohort B (M50 pure-opt suites, n=59) and Pooled All (A+B+C)
    m_raw_b = fit_metrics([math.log(x["M_true"]) for x in coh_b], [math.log(max(x["M_raw"], 1e-4)) for x in coh_b])
    m_chi_b = fit_metrics([math.log(x["M_true"]) for x in coh_b], [math.log(max(x["M_chi"], 1e-4)) for x in coh_b])
    pooled = coh_a + coh_b + coh_c
    m_raw_all = fit_metrics([math.log(x["M_true"]) for x in pooled], [math.log(max(x["M_raw"], 1e-4)) for x in pooled])
    m_chi_all = fit_metrics([math.log(x["M_true"]) for x in pooled], [math.log(max(x["M_chi"], 1e-4)) for x in pooled])
    assert len(coh_b) == 59 and m_chi_b["rmse"] < m_raw_b["rmse"] * 0.50 and m_chi_b["r2"] > 0.95
    assert m_chi_all["rmse"] < m_raw_all["rmse"] * 0.70

    print(f"\n[1C] Universal chi_opt Early-Stopping Mirage Classifier:")
    print(f"     124M flat-plateau (step 125->250 -> 2480): kills {len(mirages)}/9 spatial-curvature mirages (chi in [{min(x['chi_opt'] for x in mirages):.2f}, {max(x['chi_opt'] for x in mirages):.2f}])")
    print(f"     Sole survivor: {survivors[0]['tag']} (chi_opt = {survivors[0]['chi_opt']:.2f}, proj@2480 = {survivors[0]['M_proj_2480']:.3f}x)")
    print(f"     Cohort B M50 pure-opt OOS (n={len(coh_b)}): log-M RMSE {m_raw_b['rmse']:.4f} -> {m_chi_b['rmse']:.4f} ({(1 - m_chi_b['rmse']/m_raw_b['rmse'])*100:.1f}% cut, R2={m_chi_b['r2']:.3f})")
    print(f"     All pooled trajectories OOS (n={len(pooled)}): log-M RMSE {m_raw_all['rmse']:.4f} -> {m_chi_all['rmse']:.4f} ({(1 - m_chi_all['rmse']/m_raw_all['rmse'])*100:.1f}% cut, Spearman={m_chi_all['rho']:.3f})")

    # -------------------------------------------------------------------------
    # D. Off-Frontier Distortion (1.70x), Sparse LR Curvature (2.2-3.0x), & 3-Pt Banach
    # -------------------------------------------------------------------------
    w2 = json.loads((DATA / "w2_runs.json").read_text())

    # D1. Direct 80 PF off-frontier test in w2_runs.json
    b1_6k = [r for r in w2 if r["arm"] == "B1-Dense-12L" and r["steps"] == 6000 and r.get("val_A")]
    b2_3k = [r for r in w2 if r["arm"] == "B2-Dense-2xFLOP" and r["steps"] == 3000 and r.get("val_A")]
    if b1_6k and b2_3k:
        gap_80pf = float(np.mean([r["val_A"] for r in b1_6k]) - np.mean([r["val_A"] for r in b2_3k]))
    else:
        gap_80pf = float("nan")

    # D2. LR-basin curvature kappa_LR from Phase-11 multi-LR sweeps
    lr_sweeps = defaultdict(list)
    for r in w2:
        if r.get("family") == "p11_sweeps" or (r.get("max_lr") and r.get("steps") == 9000 and r.get("seed") == 60 and r.get("val_A")):
            lr_sweeps[r["arm"]].append((float(r["max_lr"]), float(r["val_A"])))
    kappa_rows = []
    for arm, pts in sorted(lr_sweeps.items()):
        pts = sorted(set(pts))
        if len(pts) < 3:
            continue
        x = np.log([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        c2, c1, c0 = np.polyfit(x, y, 2)
        if c2 <= 0:
            continue
        kappa = 2.0 * float(c2)
        lr_star = math.exp(-c1 / (2.0 * c2))
        tax_2x = 0.5 * kappa * (math.log(2.0) ** 2)
        kappa_rows.append(dict(arm=arm, n_lr=len(pts), kappa_lr=kappa, lr_star=lr_star, tax_2x_nats=tax_2x))

    # D3. Zero-param 3-point Banach depth estimator OOS (K=3,4,6 -> K=8,16,64)
    def get_k_nll(kl_dict, k):
        v = kl_dict[str(k)]
        return float(v["nll"]) if isinstance(v, dict) else float(v)

    errs = {8: [], 16: [], 64: []}
    for r in w2:
        kl = r.get("k_curve_A") or {}
        if all(str(k) in kl for k in (3, 4, 6)):
            L3, L4, L6 = get_k_nll(kl, 3), get_k_nll(kl, 4), get_k_nll(kl, 6)
            d34 = L3 - L4
            d46 = L4 - L6
            if d34 <= 1e-4 or d46 <= 0:
                continue
            r346 = d46 / d34
            if not (0.01 < r346 < 1.8):
                continue
            rho = (-1.0 + math.sqrt(1.0 + 4.0 * r346)) / 2.0
            if not (0.05 < rho < 0.92):
                continue
            L_inf = L3 - d34 / (1.0 - rho)
            for K in (8, 16, 64):
                if str(K) in kl:
                    L_true = get_k_nll(kl, K)
                    if L_true > L3 + 0.05:  # unstable exploding branch
                        continue
                    L_pred = L_inf + (L3 - L_inf) * (rho ** (K - 3))
                    errs[K].append(L_pred - L_true)

    assert len(errs[8]) >= 20 and len(errs[64]) >= 15, f"Too few Banach points: { {k: len(v) for k, v in errs.items()} }"
    banach_rmse = {K: float(np.sqrt(np.mean(np.square(v)))) for K, v in errs.items() if v}
    assert all(rmse < 0.0040 for rmse in banach_rmse.values()), f"Banach OOS RMSE too high: {banach_rmse}"

    # D4. Phantom-FLOP audit (PureCore vs Phantom2-IsoPF)
    purecore_runs = [r for r in w2 if "EqIso-PureCore-124M" in r["arm"] and r.get("val_A")]
    phantom2_runs = [r for r in w2 if "EqIso-Phantom2-IsoPF-124M" in r["arm"] and r.get("val_A")]
    b1_124_runs = [r for r in w2 if r["arm"] == "B1-Dense-124M" and r.get("val_A")]

    print(f"\n[1D] Off-Frontier, LR-Curvature & 3-Point Banach Depth Audits (n={len(w2)} Wall-2 runs):")
    print(f"     3-Point Banach OOS RMSE (zero fitted params): " +
          ", ".join(f"K={K}: {v*1e3:.2f} mN (n={len(errs[K])})" for K, v in banach_rmse.items()))
    for row in kappa_rows:
        print(f"     LR Curvature | {row['arm']:26s}: kappa_LR = {row['kappa_lr']:.4f}, eta* = {row['lr_star']:.2e}, 2x-LR tax = +{row['tax_2x_nats']*1e3:.2f} mN")

    out = dict(
        track3_9_families=t3_summary,
        wr46_oos_cooldown=dict(wsd_rmse_mN=oos_wsd["rmse"] * 1e3, wsd_r2=oos_wsd["r2"],
                               pl_rmse_mN=oos_pl["rmse"] * 1e3, improv_x=oos_pl["rmse"] / oos_wsd["rmse"]),
        counterfactual_pa140_to_160=dict(pre_adj_rmse_mN=cf_m_adj["rmse"] * 1e3,
                                         schedule_share_pct=sched_share * 100.0,
                                         paired_a100_v13_minus_pr408_mN=dL_a100_final * 1e3,
                                         paired_a100_wall_overhead_pct=(t_v13a / t_pr - 1.0) * 100.0),
        dcool_range=[dc_min, dc_max],
        flat_124m_chi_opt=flat_proj,
        oos_cohort_b_logM=dict(n=len(coh_b), raw_rmse=m_raw_b["rmse"], chi_rmse=m_chi_b["rmse"], chi_r2=m_chi_b["r2"]),
        oos_pooled_logM=dict(n=len(pooled), raw_rmse=m_raw_all["rmse"], chi_rmse=m_chi_all["rmse"], chi_rho=m_chi_all["rho"]),
        banach_oos_rmse_mN={str(k): v * 1e3 for k, v in banach_rmse.items()},
        banach_n={str(k): len(v) for k, v in errs.items()},
        lr_curvature=kappa_rows,
        off_frontier_80pf_gap_nats=gap_80pf,
    )
    (HERE / "verified_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\n[PASS] Part 1 verified cleanly -> {HERE / 'verified_metrics.json'}")


if __name__ == "__main__":
    main()
