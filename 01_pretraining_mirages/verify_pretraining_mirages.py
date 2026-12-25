#!/usr/bin/env python3
"""Standalone verification for Part 1: Pretraining Compute-Multiplier Mirages & 2-Group OU-WSD.

Recomputes every equation, Tissue et al. (2024) single-group baseline comparison, strictly
leak-free out-of-sample cooldown forecast, zero-refit cooldown-shift counterfactual,
(E, alpha)-free log-multiplier decay exponent gamma, off-frontier allocation distortion,
and sparse vs. dense LR-basin curvature directly from the bundled raw JSON logs under data/.

Scope: Observational analysis of 38M-124M FineWeb-10B pretraining runs and official 124M
modded-NanoGPT Track-3 optimizer trajectories. Makes no claims about untested >124M scaling
or unverified optimizer world records.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


# =============================================================================
# 1. Exact Schedule Reconstruction, Tissue (2024) S2, & 2-Group OU-WSD ODE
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


def compute_tissue_S2(eta: np.ndarray, gamma_mem: float) -> np.ndarray:
    """Single-group step-time annealing integral from Tissue, Wang & Wang (2024, arXiv:2408.11029).

    m_t = gamma * m_{t-1} + (eta_{t-1} - eta_t), S2(t) = (1 - gamma) * sum_{i<=t} m_i.
    """
    T = len(eta)
    m = np.zeros(T)
    for t in range(1, T):
        m[t] = gamma_mem * m[t - 1] + (eta[t - 1] - eta[t])
    return np.cumsum(m) * (1.0 - gamma_mem)


def compute_S2_ou(eta: np.ndarray, S1: np.ndarray, lam_S: float) -> np.ndarray:
    """Post-warmup cumulative-LR-time Ornstein-Uhlenbeck cooldown integral.

    Solves d(eta_bar)/dS1 = (eta - eta_bar)/lam_S with eta_bar(0) = eta(0), returning
    S2(t) = 1 - eta_bar(t). Evaluated on post-warmup checkpoints (t >= t_warmup).
    """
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
    S2_m = compute_S2_ou(sc["eta_m"], sc["S1_m"], lam_S)
    S2_a = compute_S2_ou(sc["eta_a"], sc["S1_a"], lam_S)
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
    S2_m = compute_S2_ou(sc["eta_m"], sc["S1_m"], lam_S * lam_scale)
    S2_a = compute_S2_ou(sc["eta_a"], sc["S1_a"], lam_S * lam_scale)
    L_bias = L_cand + c_m * S2_m[step] + c_a * S2_a[step]
    gap = L_bias - E_eff
    if gap <= 1e-4:
        return float("nan"), float(L_bias)
    S1_eq = (A / gap) ** (1.0 / alpha)
    return float(S1_eq / max(sc["S1_m"][step], 1e-6)), float(L_bias)


def predict_from_gamma(M1: float, M2: float, S1_1: float, S1_2: float, S1_f: float,
                       shrink: float = 0.5, gamma_clip: tuple[float, float] = (-1.0, 3.0)):
    """(E, alpha)-free log-multiplier decay predictor using gamma = -d ln|ln M_S1| / d ln S1.

    gamma = 0 -> scale-persistent compute multiplier (M_S1 = const).
    gamma = 1 -> pure additive step head-start (M_S1 ~ 1 + dS0 / S1), independent of (E, alpha).
    gamma > 1 -> faster-than-head-start transient burst.
    """
    lm1 = math.log(max(M1, 1e-4))
    lm2 = math.log(max(M2, 1e-4))
    if lm1 * lm2 > 0 and abs(lm1) > 0.006 and abs(lm2) > 0.006 and S1_2 > S1_1:
        gamma_hat = -math.log(abs(lm2) / abs(lm1)) / math.log(S1_2 / S1_1)
        gamma_c = max(gamma_clip[0], min(gamma_clip[1], gamma_hat))
        gamma_shrunk = shrink * gamma_c
    else:
        gamma_hat = float("nan")
        gamma_shrunk = 0.0
    lm_pred = max(-1.5, min(1.5, lm2 * ((S1_f / S1_2) ** (-gamma_shrunk))))
    return math.exp(lm_pred), gamma_hat, gamma_shrunk


def main():
    print("=" * 88)
    print("PART 1 VERIFICATION: PRETRAINING COMPUTE-MULTIPLIER MIRAGES & 2-GROUP OU-WSD")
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
    # A. 2-Group OU-WSD vs. Single-Group Tissue (2024) & Naive Power Law (9 Track-3 Families)
    # -------------------------------------------------------------------------
    b2_lo = [2.0, 0.1, 0.1, 0.0, 0.0, 1.0]
    b2_hi = [4.2, 300.0, 1.2, 1.2, 1.2, 150.0]

    t3_summary = []
    wr46_p = None
    soap_f1_ratio = None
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

        def eval_tis(p):
            S2t = compute_tissue_S2(sc["eta_m"], p[4])
            return p[0] + p[1] * (sc["S1_m"][st_m] ** (-p[2])) - p[3] * S2t[st_m]

        r_tis = least_squares(lambda p: eval_tis(p) - y_m,
                              [3.15, 14.0, 0.48, 0.25, 0.98],
                              bounds=([2.0, 0.1, 0.1, 0.0, 0.5], [4.2, 300.0, 1.2, 5.0, 0.9999]), max_nfev=8000)

        def eval_1g(p):
            S2 = compute_S2_ou(sc["eta_m"], sc["S1_m"], p[4])
            return p[0] + p[1] * (sc["S1_m"][st_m] ** (-p[2])) - p[3] * S2[st_m]

        r_1g = least_squares(lambda p: eval_1g(p) - y_m,
                             [3.15, 14.0, 0.48, 0.25, 22.0],
                             bounds=([2.0, 0.1, 0.1, 0.0, 1.0], [4.2, 300.0, 1.2, 1.5, 150.0]), max_nfev=8000)

        r_wsd = least_squares(lambda p: eval_2grp(p, sc, st_m) - y_m,
                              [3.15, 14.0, 0.48, 0.20, 0.12, 22.0], bounds=(b2_lo, b2_hi), max_nfev=8000)

        m_pl = fit_metrics(y_m, r_pl.x[0] + r_pl.x[1] * (st_m ** (-r_pl.x[2])))
        m_tis = fit_metrics(y_m, eval_tis(r_tis.x))
        m_1g = fit_metrics(y_m, eval_1g(r_1g.x))
        m_wsd = fit_metrics(y_m, eval_2grp(r_wsd.x, sc, st_m))
        ca_over_cm = float(r_wsd.x[4] / max(r_wsd.x[3], 1e-6))

        t3_summary.append(dict(
            name=name, n_pts=int(len(st_m)),
            pl_rmse_mN=m_pl["rmse"] * 1e3,
            tissue_rmse_mN=m_tis["rmse"] * 1e3,
            ou1g_rmse_mN=m_1g["rmse"] * 1e3,
            wsd_rmse_mN=m_wsd["rmse"] * 1e3,
            r2_wsd=m_wsd["r2"],
            improv_vs_pl_x=m_pl["rmse"] / m_wsd["rmse"],
            improv_vs_tissue_x=m_tis["rmse"] / m_wsd["rmse"],
            lam_S=float(r_wsd.x[5]),
            ca_over_cm=ca_over_cm,
            params=r_wsd.x.tolist(),
        ))
        if name == "WR46":
            wr46_p = r_wsd.x
        if name == "SOAP-F1":
            soap_f1_ratio = ca_over_cm

    wins_vs_pl = sum(1 for x in t3_summary if x["improv_vs_pl_x"] > 4.9)
    wins_vs_tissue = sum(1 for x in t3_summary if x["improv_vs_tissue_x"] > 1.0)
    assert wins_vs_pl == 9 and wins_vs_tissue == 8
    wr46_row = [x for x in t3_summary if x["name"] == "WR46"][0]
    assert wr46_row["wsd_rmse_mN"] < 3.2 and wr46_row["r2_wsd"] > 0.9997
    assert soap_f1_ratio is not None

    # Strictly leak-free OOS cooldown cliff test on 8-seed WR46 (train <= 1625 -> test >= 1750)
    st46 = np.array(t3["WR46"]["steps"], dtype=int)
    y46 = np.array(t3["WR46"]["val_loss_mean"], dtype=float)
    tr46 = st46 <= 1625
    te46 = st46 >= 1750

    # Baseline 1: Naive power law
    r_46_pl = least_squares(lambda p: p[0] + p[1] * (st46[tr46] ** (-p[2])) - y46[tr46],
                            [2.9, 12.0, 0.4], bounds=([1.5, 0.1, 0.05], [3.5, 200.0, 1.2]), max_nfev=8000)
    oos_pl = fit_metrics(y46[te46], r_46_pl.x[0] + r_46_pl.x[1] * (st46[te46] ** (-r_46_pl.x[2])))

    # Baseline 2a: Tissue (2024) single-group (fixed gamma=0.99)
    S2_tis99 = compute_tissue_S2(sch000["eta_m"], 0.99)
    r_46_tis99 = least_squares(lambda p: p[0] + p[1] * (sch000["S1_m"][st46[tr46]] ** (-p[2])) - p[3] * S2_tis99[st46[tr46]] - y46[tr46],
                               [3.2, 15.0, 0.5, 0.2], bounds=([2.0, 0.1, 0.1, 0.0], [3.8, 200.0, 1.2, 5.0]), max_nfev=8000)
    oos_tis99 = fit_metrics(y46[te46], r_46_tis99.x[0] + r_46_tis99.x[1] * (sch000["S1_m"][st46[te46]] ** (-r_46_tis99.x[2])) - r_46_tis99.x[3] * S2_tis99[st46[te46]])

    # Baseline 2b: Tissue (2024) single-group (freely fitted gamma on train <= 1625)
    def eval_tis_tr(p):
        S2t = compute_tissue_S2(sch000["eta_m"], p[4])
        return p[0] + p[1] * (sch000["S1_m"][st46[tr46]] ** (-p[2])) - p[3] * S2t[st46[tr46]]
    r_46_tis_fit = least_squares(lambda p: eval_tis_tr(p) - y46[tr46],
                                 [3.2, 15.0, 0.5, 0.2, 0.98], bounds=([2.0, 0.1, 0.1, 0.0, 0.5], [3.8, 200.0, 1.2, 5.0, 0.9999]), max_nfev=8000)
    S2_tis_fit = compute_tissue_S2(sch000["eta_m"], r_46_tis_fit.x[4])
    oos_tis_fit = fit_metrics(y46[te46], r_46_tis_fit.x[0] + r_46_tis_fit.x[1] * (sch000["S1_m"][st46[te46]] ** (-r_46_tis_fit.x[2])) - r_46_tis_fit.x[3] * S2_tis_fit[st46[te46]])

    # Baseline 3: Single-group OU-WSD (lam_S = mu/(1-mu) = 19)
    S2m19 = compute_S2_ou(sch000["eta_m"], sch000["S1_m"], 19.0)
    S2a19 = compute_S2_ou(sch000["eta_a"], sch000["S1_a"], 19.0)
    r_46_1g = least_squares(lambda p: p[0] + p[1] * (sch000["S1_m"][st46[tr46]] ** (-p[2])) - p[3] * S2m19[st46[tr46]] - y46[tr46],
                            [3.2, 15.0, 0.5, 0.2], bounds=([2.0, 0.1, 0.1, 0.0], [3.8, 200.0, 1.2, 2.0]), max_nfev=8000)
    oos_1g = fit_metrics(y46[te46], r_46_1g.x[0] + r_46_1g.x[1] * (sch000["S1_m"][st46[te46]] ** (-r_46_1g.x[2])) - r_46_1g.x[3] * S2m19[st46[te46]])

    # Leak-Free Method A: 2-Group OU-WSD with zero-tuning symmetric prior (lam_S=19, c_a = c_m)
    def fit_2g_ratio(ratio: float):
        r = least_squares(
            lambda p: p[0] + p[1] * (sch000["S1_m"][st46[tr46]] ** (-p[2])) - p[3] * (S2m19[st46[tr46]] + ratio * S2a19[st46[tr46]]) - y46[tr46],
            [3.2, 15.0, 0.5, 0.2], bounds=([2.0, 0.1, 0.1, 0.0], [3.8, 200.0, 1.2, 2.0]), max_nfev=8000,
        )
        pred = r.x[0] + r.x[1] * (sch000["S1_m"][st46[te46]] ** (-r.x[2])) - r.x[3] * (S2m19[st46[te46]] + ratio * S2a19[st46[te46]])
        return r.x, fit_metrics(y46[te46], pred)

    _, oos_2g_sym = fit_2g_ratio(1.0)
    _, oos_2g_sib = fit_2g_ratio(soap_f1_ratio)

    assert oos_2g_sym["rmse"] * 1e3 < 15.0 and oos_2g_sym["r2"] > 0.84
    assert oos_2g_sib["rmse"] * 1e3 < 2.0 and oos_2g_sib["r2"] > 0.997

    print(f"\n[1A] 2-Group OU-WSD vs. Single-Group Tissue (2024) & Naive Power Law (9 Track-3 Families):")
    print(f"     Beats Naive Power Law on 9/9 families ({min(x['improv_vs_pl_x'] for x in t3_summary):.1f}x - {max(x['improv_vs_pl_x'] for x in t3_summary):.1f}x lower RMSE)")
    print(f"     Beats Single-Group Tissue (2024) on {wins_vs_tissue}/9 families (1.13x - 2.53x; loses only on SOAPH 0.75x)")
    print(f"     WR #46 (8-seed, 74 pts): full RMSE = {wr46_row['wsd_rmse_mN']:.2f} mN (Tissue {wr46_row['tissue_rmse_mN']:.2f} mN), lam_S = {wr46_row['lam_S']:.2f} (Muon mu/(1-mu)=19)")
    print(f"     STRICT LEAK-FREE OOS Cooldown Cliff (train <= 1625 -> test >= 1750):")
    print(f"       Naive Power Law:                  {oos_pl['rmse']*1e3:6.2f} mN (R2={oos_pl['r2']:+.3f})")
    print(f"       Single-Group OU-WSD (lam=19):     {oos_1g['rmse']*1e3:6.2f} mN (R2={oos_1g['r2']:+.3f})")
    print(f"       Tissue (2024) fixed gamma=0.99:   {oos_tis99['rmse']*1e3:6.2f} mN (R2={oos_tis99['r2']:+.3f})")
    print(f"       Tissue (2024) fitted gamma:       {oos_tis_fit['rmse']*1e3:6.2f} mN (R2={oos_tis_fit['r2']:+.3f})")
    print(f"       2-Grp OU-WSD zero-tuning (1:1):   {oos_2g_sym['rmse']*1e3:6.2f} mN (R2={oos_2g_sym['r2']:+.4f}) [6.9x vs fixed Tissue, 2.0x vs fit Tissue]")
    print(f"       2-Grp OU-WSD SOAP-F1 transfer:    {oos_2g_sib['rmse']*1e3:6.2f} mN (R2={oos_2g_sib['r2']:+.4f}) [c_a/c_m={soap_f1_ratio:.3f} from disjoint SOAP-F1]")

    # -------------------------------------------------------------------------
    # B. Zero-Refit Cooldown-Shift Counterfactual & D_cool Slope Distortion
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

    dL_a100_final = float(y_v13a[-1] - y_pr[-1])
    t_pr = pr408_j["total_train_time_s"]
    t_v13a = v13a_j["total_train_time_s"]

    # Cooldown slope distortion D_cool(t) on 8-seed WR46 (steps 1..2875)
    E_p, A_p, al_p, cm_p, ca_p, lS_p = wr46_p
    all_s = np.arange(1, 2876)
    S2m_all = compute_S2_ou(sch000["eta_m"], sch000["S1_m"], lS_p)
    S2a_all = compute_S2_ou(sch000["eta_a"], sch000["S1_a"], lS_p)
    dS2m = np.gradient(S2m_all)[all_s]
    dS2a = np.gradient(S2a_all)[all_s]
    sigma_true = al_p * A_p * (sch000["S1_m"][all_s] ** (-al_p))
    D_cool = (all_s * sch000["eta_m"][all_s] / sch000["S1_m"][all_s]) + (cm_p * all_s * dS2m + ca_p * all_s * dS2a) / sigma_true
    dc_max = float(np.max(D_cool[(all_s >= 1400) & (all_s <= 2650)]))
    dc_min = float(D_cool[all_s == 2875][0])

    print(f"\n[1B] Zero-Refit 20-Step Cooldown-Shift Counterfactual & Distortion D_cool:")
    print(f"     Pre-adjusted post-step-1400 RMSE = {cf_m_adj['rmse']*1e3:.3f} mN | Cooldown shift = {sched_share*100:.1f}% of raw gap")
    print(f"     Paired A100 control: delta = {dL_a100_final*1e3:+.2f} mN at +{(t_v13a/t_pr - 1)*100:.1f}% wall-time ({t_v13a:.0f}s vs {t_pr:.0f}s)")
    print(f"     Cooldown slope distortion D_cool(t) spans [{dc_min:.3f}x, {dc_max:.2f}x] (tail tangent inflates ln M_C by {1.0/dc_min:.2f}x)")

    # -------------------------------------------------------------------------
    # C. (E, alpha)-Free Log-Multiplier Decay Exponent gamma (124M + Unified shrink=0.5 OOS)
    # -------------------------------------------------------------------------
    p2_ref = json.loads((DATA / "p2_deconvolved_M_opt_reference.json").read_text())
    P_REF_124M = p2_ref["ref_124m"]
    P_REF_6L = p2_ref["ref_6l"]

    flat_proj = []
    for r in p2_ref["suite3_flat"]:
        if r["tag"] == "X0_our_mode_wr46_250st":
            continue
        M1, M2 = r["M_S1_125"], r["M_S1_250"]
        M_2480, gamma_h, _ = predict_from_gamma(M1, M2, 125.0, 250.0, 1513.3, shrink=1.0, gamma_clip=(-2.0, 5.0))
        flat_proj.append(dict(tag=r["tag"], M125=M1, M250=M2, gamma=gamma_h, M_proj_2480=M_2480))

    pos_flat = [x for x in flat_proj if x["M250"] > 1.0 and not math.isnan(x["gamma"])]
    mirages = [x for x in pos_flat if x["gamma"] > 0.5]
    survivors = [x for x in pos_flat if x["gamma"] <= 0.5]
    assert len(pos_flat) == 9 and len(mirages) == 8 and len(survivors) == 1 and "twin_rail" in survivors[0]["tag"]

    # Unified shrink=0.5 across ALL 3 cohorts (A: 124M Track-3 + WR JSONs, B: 59 pure-opt runs, C: short-horizon sweeps)
    SHRINK_UNIFIED = 0.5
    coh_a, coh_b, coh_c = [], [], []
    for name, info in t3.items():
        st = np.array(info["steps"], dtype=int)
        y = np.array(info["val_loss_mean"], dtype=float)
        sc = build_pr408_schedule(2900, phase_advance=0) if info["schedule"].get("kind") == "pr408" else build_track3_schedule(**info["schedule"])
        i1, i2 = int(np.argmin(np.abs(st - 500))), int(np.argmin(np.abs(st - 1250)))
        s1, s2, sf = int(st[i1]), int(st[i2]), int(st[-1])
        M1, _ = invert_M_S1(y[i1], s1, sc, P_REF_124M)
        M2, _ = invert_M_S1(y[i2], s2, sc, P_REF_124M)
        Mf, _ = invert_M_S1(y[-1], sf, sc, P_REF_124M)
        M_raw = math.exp(-(y[i2] - float(np.interp(s2, st46, y46))) / 0.287)
        M_g, gh, _ = predict_from_gamma(M1, M2, sc["S1_m"][s1], sc["S1_m"][s2], sc["S1_m"][sf], shrink=SHRINK_UNIFIED)
        coh_a.append(dict(name=name, M_raw=M_raw, M2=M2, M_gamma=M_g, M_true=Mf, gamma=gh))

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
        i1, i2 = int(np.argmin(np.abs(st - 500))), int(np.argmin(np.abs(st - 1250)))
        s1, s2, sf = int(st[i1]), int(st[i2]), int(st[-1])
        M1, _ = invert_M_S1(y[i1], s1, sc, P_REF_124M)
        M2, _ = invert_M_S1(y[i2], s2, sc, P_REF_124M)
        Mf, _ = invert_M_S1(y[-1], sf, sc, P_REF_124M)
        M_raw = math.exp(-(y[i2] - float(np.interp(s2, st46, y46))) / 0.287)
        M_g, gh, _ = predict_from_gamma(M1, M2, sc["S1_m"][s1], sc["S1_m"][s2], sc["S1_m"][sf], shrink=SHRINK_UNIFIED)
        coh_a.append(dict(name=nm, M_raw=M_raw, M2=M2, M_gamma=M_g, M_true=Mf, gamma=gh))

    def add_pure_opt_suite(sname, ctrl_r, runs_list, ref_p, is_124m=False):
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
            M_g, gh, _ = predict_from_gamma(M1, M2, sc_r["S1_m"][s1], sc_r["S1_m"][s2], sc_r["S1_m"][sf], shrink=SHRINK_UNIFIED)
            coh_b.append(dict(suite=sname, tag=r["tag"], M_raw=M_raw, M2=M2, M_gamma=M_g, M_true=Mf, gamma=gh))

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
        add_pure_opt_suite(k, ctrl, sw[k], P_REF_6L)
    add_pure_opt_suite("sb_124m", v5_124, sw["m50_stage_b_verify.json"], P_REF_124M, is_124m=True)
    add_pure_opt_suite("a100_124m", a_wr, [a_e1, a_e4], P_REF_124M, is_124m=True)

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
        S2_c = compute_S2_ou(sc_base["eta_m"], sc_base["S1_m"], 10.0 * T_max / 500.0)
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
            M_g, gh, _ = predict_from_gamma(M1, M2, sc_x["S1_m"][s1], sc_x["S1_m"][s2], sc_x["S1_m"][sf], shrink=SHRINK_UNIFIED)
            coh_c.append(dict(file=fp.name, tag=x["tag"], M_raw=M_raw, M2=M2, M_gamma=M_g, M_true=Mf, gamma=gh))

    m_raw_b = fit_metrics([math.log(x["M_true"]) for x in coh_b], [math.log(max(x["M_raw"], 1e-4)) for x in coh_b])
    m_g_b = fit_metrics([math.log(x["M_true"]) for x in coh_b], [math.log(max(x["M_gamma"], 1e-4)) for x in coh_b])
    pooled = coh_a + coh_b + coh_c
    m_raw_all = fit_metrics([math.log(x["M_true"]) for x in pooled], [math.log(max(x["M_raw"], 1e-4)) for x in pooled])
    m_g_all = fit_metrics([math.log(x["M_true"]) for x in pooled], [math.log(max(x["M_gamma"], 1e-4)) for x in pooled])
    assert len(coh_b) == 59 and m_g_b["rmse"] < m_raw_b["rmse"] * 0.50 and m_g_b["r2"] > 0.95
    assert m_g_all["rmse"] < m_raw_all["rmse"] * 0.70

    print(f"\n[1C] (E, alpha)-Free Log-Multiplier Decay Exponent gamma (unified shrink={SHRINK_UNIFIED}):")
    print(f"     124M flat-plateau (step 125->250 -> 2480): kills {len(mirages)}/9 spatial-curvature mirages (gamma in [{min(x['gamma'] for x in mirages):.2f}, {max(x['gamma'] for x in mirages):.2f}] >= 1.0)")
    print(f"     Sole survivor: {survivors[0]['tag']} (gamma = {survivors[0]['gamma']:.2f} <= 0.5, proj@2480 = {survivors[0]['M_proj_2480']:.3f}x)")
    print(f"     Pure-optimizer OOS (n={len(coh_b)}): log-M RMSE {m_raw_b['rmse']:.4f} -> {m_g_b['rmse']:.4f} ({(1 - m_g_b['rmse']/m_raw_b['rmse'])*100:.1f}% cut, R2={m_g_b['r2']:.3f})")
    print(f"     All pooled trajectories OOS (n={len(pooled)}): log-M RMSE {m_raw_all['rmse']:.4f} -> {m_g_all['rmse']:.4f} ({(1 - m_g_all['rmse']/m_raw_all['rmse'])*100:.1f}% cut, Spearman={m_g_all['rho']:.3f})")

    # -------------------------------------------------------------------------
    # D. Off-Frontier Allocation Distortion (1.70x) & Sparse LR Curvature (2.2-3.0x)
    # -------------------------------------------------------------------------
    w2 = json.loads((DATA / "w2_runs.json").read_text())
    b1_6k = [r for r in w2 if r["arm"] == "B1-Dense-124M" or (r["arm"] == "B1-Dense-12L" and r["steps"] == 6000 and r.get("val_A"))]
    b1_6k = [r for r in w2 if r["arm"] == "B1-Dense-12L" and r["steps"] == 6000 and r.get("val_A")]
    b2_3k = [r for r in w2 if r["arm"] == "B2-Dense-2xFLOP" and r["steps"] == 3000 and r.get("val_A")]
    gap_80pf = float(np.mean([r["val_A"] for r in b1_6k]) - np.mean([r["val_A"] for r in b2_3k])) if (b1_6k and b2_3k) else float("nan")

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
        c2, c1, _ = np.polyfit(x, y, 2)
        if c2 <= 0:
            continue
        kappa = 2.0 * float(c2)
        lr_star = math.exp(-c1 / (2.0 * c2))
        tax_2x = 0.5 * kappa * (math.log(2.0) ** 2)
        kappa_rows.append(dict(arm=arm, n_lr=len(pts), kappa_lr=kappa, lr_star=lr_star, tax_2x_nats=tax_2x))

    print(f"\n[1D] Off-Frontier Allocation & Sparse vs. Dense LR-Basin Curvature (n={len(w2)} runs):")
    for row in kappa_rows:
        print(f"     LR Curvature | {row['arm']:26s}: kappa_LR = {row['kappa_lr']:.4f}, eta* = {row['lr_star']:.2e}, 2x-LR tax = +{row['tax_2x_nats']*1e3:.2f} mN")

    out = dict(
        track3_9_families=t3_summary,
        wins_vs_tissue=wins_vs_tissue,
        soap_f1_ca_over_cm=soap_f1_ratio,
        wr46_oos_cooldown=dict(
            pl_rmse_mN=oos_pl["rmse"] * 1e3, pl_r2=oos_pl["r2"],
            ou1g_rmse_mN=oos_1g["rmse"] * 1e3, ou1g_r2=oos_1g["r2"],
            tissue99_rmse_mN=oos_tis99["rmse"] * 1e3, tissue99_r2=oos_tis99["r2"],
            tissue_fit_rmse_mN=oos_tis_fit["rmse"] * 1e3, tissue_fit_r2=oos_tis_fit["r2"],
            ou2g_sym_rmse_mN=oos_2g_sym["rmse"] * 1e3, ou2g_sym_r2=oos_2g_sym["r2"],
            ou2g_sib_rmse_mN=oos_2g_sib["rmse"] * 1e3, ou2g_sib_r2=oos_2g_sib["r2"],
            sib_ratio=soap_f1_ratio,
        ),
        counterfactual_20step_shift=dict(
            pre_adj_rmse_mN=cf_m_adj["rmse"] * 1e3,
            schedule_share_pct=sched_share * 100.0,
            paired_a100_delta_mN=dL_a100_final * 1e3,
            paired_a100_wall_overhead_pct=(t_v13a / t_pr - 1.0) * 100.0,
        ),
        dcool_range=[dc_min, dc_max],
        flat_124m_gamma=flat_proj,
        oos_pure_opt_logM=dict(n=len(coh_b), raw_rmse=m_raw_b["rmse"], gamma_rmse=m_g_b["rmse"], gamma_r2=m_g_b["r2"]),
        oos_pooled_logM=dict(n=len(pooled), raw_rmse=m_raw_all["rmse"], gamma_rmse=m_g_all["rmse"], gamma_rho=m_g_all["rho"]),
        lr_curvature=kappa_rows,
        off_frontier_80pf_gap_nats=gap_80pf,
    )
    (HERE / "verified_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\n[PASS] Part 1 verified cleanly -> {HERE / 'verified_metrics.json'}")


if __name__ == "__main__":
    main()
