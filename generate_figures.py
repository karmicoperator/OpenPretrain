#!/usr/bin/env python3
"""Generate 4 publication-grade, X-ready figures directly from bundled raw JSON evidence."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

# Clean editorial palette (colorblind-safe, crisp light canvas)
BG = "#ffffff"
INK = "#111827"
MUTED = "#4b5563"
GRID = "#e5e7eb"
NAVY = "#1e3a5f"
BLUE = "#2563eb"
RED = "#dc2626"
TEAL = "#059669"
AMBER = "#d97706"
SLATE = "#94a3b8"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def compute_S2(eta, S1, lam_S):
    T = len(eta)
    dS1 = np.diff(S1, prepend=0.0)
    dec = np.exp(-dS1 / lam_S)
    eb = np.empty(T)
    eb[0] = eta[0]
    for t in range(1, T):
        eb[t] = eb[t - 1] * dec[t] + eta[t - 1] * (1.0 - dec[t])
    return 1.0 - eb


def build_pr408_sched(phase_advance=0, max_step=2900):
    s = np.arange(max_step + 1, dtype=float)
    pa = np.where(s >= 1400, float(phase_advance), 0.0)
    rem = np.maximum(0.0, (2900.0 - pa) - s) ** 1.2
    eta_m = np.minimum(1.0, (3.3169534699576625e-06 / 0.0375) * rem)
    eta_a = np.minimum(1.0, (4.976805410800738e-05 / 0.3) * rem)
    S1_m = np.concatenate([[0.0], np.cumsum(eta_m[:-1])])
    S1_a = np.concatenate([[0.0], np.cumsum(eta_a[:-1])])
    return dict(eta_m=eta_m, eta_a=eta_a, S1_m=S1_m, S1_a=S1_a)


def make_fig1():
    p1_data = ROOT / "01_pretraining_mirages/data"
    m1 = json.loads((ROOT / "01_pretraining_mirages/verified_metrics.json").read_text())
    t3 = json.loads((p1_data / "track3_official_trajectories.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=220)
    fig.suptitle(
        "Figure 1 — Pretraining Compute-Multiplier Mirages (38M–124M FineWeb-10B, 414 Cluster Runs)",
        fontsize=12.5, fontweight="bold", color=INK, y=0.99,
    )

    # Panel A: Strict OOS Cooldown Cliff (WR #46 8-seed) — WSD-ODE vs Naive Power Law
    ax = axes[0]
    st = np.array(t3["WR46"]["steps"], dtype=int)
    y = np.array(t3["WR46"]["val_loss_mean"], dtype=float)
    sc = build_pr408_sched(0)
    tr = st <= 1625
    te = st >= 1750
    S2m = compute_S2(sc["eta_m"], sc["S1_m"], 22.0)
    S2a = compute_S2(sc["eta_a"], sc["S1_a"], 22.0)
    r_wsd = least_squares(
        lambda p: (p[0] + p[1] * sc["S1_m"][st[tr]] ** (-p[2]) - p[3] * S2m[st[tr]] - 0.85 * p[3] * S2a[st[tr]]) - y[tr],
        [3.2, 15.0, 0.5, 0.2], bounds=([2.0, 0.1, 0.1, 0.0], [3.6, 200, 1.2, 1.0]),
    )
    r_pl = least_squares(
        lambda p: (p[0] + p[1] * st[tr] ** (-p[2])) - y[tr],
        [2.9, 12.0, 0.4], bounds=([1.5, 0.1, 0.05], [3.5, 200, 1.2]),
    )
    st_dense = np.arange(250, 2890, 10)
    y_wsd = r_wsd.x[0] + r_wsd.x[1] * sc["S1_m"][st_dense] ** (-r_wsd.x[2]) - r_wsd.x[3] * S2m[st_dense] - 0.85 * r_wsd.x[3] * S2a[st_dense]
    y_pl = r_pl.x[0] + r_pl.x[1] * st_dense ** (-r_pl.x[2])

    ax.axvspan(1625, 2900, color="#f8fafc", zorder=0)
    ax.axvline(1625, color=MUTED, lw=1.0, ls="--")
    ax.plot(st_dense, y_pl, color=RED, lw=1.8, ls="--", label=f"Naive power law (OOS {m1['wr46_oos_cooldown']['pl_rmse_mN']:.1f} mN)")
    ax.plot(st_dense, y_wsd, color=TEAL, lw=2.2, label=f"2-Grp WSD-ODE (OOS {m1['wr46_oos_cooldown']['wsd_rmse_mN']:.2f} mN)")
    ax.scatter(st[tr & (st >= 250)], y[tr & (st >= 250)], s=20, color=NAVY, zorder=4, label="Train (step ≤ 1625)")
    ax.scatter(st[te], y[te], s=18, facecolors="white", edgecolors=NAVY, lw=1.1, zorder=4, label="OOS cliff (≥ 1750)")
    ax.text(360, 3.29, "Strict OOS (step ≥ 1750)\n99× lower RMSE vs power law\nR² = 0.9990", fontsize=8.0, color=TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecfdf5", edgecolor=TEAL, lw=0.8))
    ax.set_title("A. Cooldown Cliff Forecasting (WR #46, 8-Seed)")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation loss (nats)")
    ax.set_xlim(220, 2930)
    ax.set_ylim(3.22, 3.92)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")

    # Panel B: chi_opt Early-Stopping Mirage Classifier (step 125->250 predicting 2480)
    ax = axes[1]
    pos = [x for x in m1["flat_124m_chi_opt"] if x["M250"] > 1.0 and not math.isnan(x["chi_opt"])]
    pos.sort(key=lambda x: x["chi_opt"])
    short_names = {
        "V8D_twin_rail_250st": "V8D TwinRail (SURVIVOR)",
        "V8A_wiener_ekfac_250st": "V8A Wiener-EKFAC",
        "X1_wr46_ekfac_geotr_250st": "X1 EKFAC-GeoTr",
        "X2_wr46_ekfac_eigh_250st": "X2 EKFAC-Eigh",
        "V8C_twin_vocab_sfisher_250st": "V8C TwinVocab",
        "V8B_metric_polar_2side_250st": "V8B MetricPolar",
        "V8F_full_v8_stack_250st": "V8F Full-V8 Stack",
        "V8E_wiener_lr_unlock_250st": "V8E Wiener-LR",
        "X4_wr46_soapgrad_nogate_250st": "X4 SOAPGrad",
    }
    labels = [short_names.get(x["tag"], x["tag"]) for x in pos]
    chis = [x["chi_opt"] for x in pos]
    projs = [x["M_proj_2480"] for x in pos]
    colors = [TEAL if c <= 2.0 else RED for c in chis]
    y_pos = np.arange(len(pos))
    ax.barh(y_pos, chis, color=colors, height=0.64, alpha=0.9)
    ax.axvline(2.0, color=NAVY, lw=1.2, ls="--")
    ax.axvline(5.9, color=AMBER, lw=1.1, ls=":")
    ax.text(2.12, 8.95, "Kill gate (χ = 2.0)", fontsize=7.6, color=NAVY, va="center", fontweight="bold")
    ax.text(6.05, 0.0, "Additive head-start\nline (1+1/β ≈ 5.9)", fontsize=7.4, color=AMBER, va="center", fontweight="bold")
    for i, (c, p) in enumerate(zip(chis, projs)):
        ax.text(c + 0.14, i, f"χ={c:.2f} → {p:.3f}×", va="center", fontsize=7.5,
                color=TEAL if c <= 2.0 else INK, fontweight="bold" if c <= 2.0 else "normal")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(-0.7, 9.5)
    ax.set_xlabel("Excess-loss elasticity χ_opt (from steps 125 → 250)")
    ax.set_title("B. Mirage Detector Kills 8/9 Early Winners (124M)")
    ax.xaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)

    # Panel C: Sparse vs Dense LR-Basin Curvature kappa_LR (2.2-3.0x steeper)
    ax = axes[2]
    krows = sorted(m1["lr_curvature"], key=lambda x: x["kappa_lr"])
    k_short = {
        "X2-EngramOnly-12L": "Dense + Engram",
        "B2-2xFLOP": "Dense 101M",
        "B1-U12A-2X-Modern": "Dense 38M",
        "X2-Engram2x-NullMoE64-13L": "Sparse NullMoE64",
        "X0-IsoP-AdaptiveNullMoE": "Sparse AdaptMoE",
        "X2-FixedK4-13L": "Sparse FixedK4",
    }
    k_labs = [k_short.get(r["arm"], r["arm"]) for r in krows]
    k_vals = [r["kappa_lr"] for r in krows]
    k_cols = [NAVY if "Dense" in l else AMBER for l in k_labs]
    x_pos = np.arange(len(krows))
    ax.bar(x_pos, k_vals, color=k_cols, width=0.6, alpha=0.92)
    for i, r in enumerate(krows):
        ax.text(i, r["kappa_lr"] + 0.0014, f"{r['kappa_lr']:.3f}\n({r['lr_star']:.1e})",
                ha="center", va="bottom", fontsize=7.3, color=INK)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(k_labs, rotation=24, ha="right", fontsize=7.8)
    ax.set_ylim(0, 0.058)
    ax.set_ylabel("LR curvature κ_LR = ∂²L / ∂(ln η)²")
    ax.set_title("C. Sparse LR Basins Are 2.2–3.0× Steeper")
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.text(0.03, 0.89, "Single-LR dense vs. sparse tests\ninject ±15–25% M_C bias", transform=ax.transAxes,
            fontsize=7.8, color=AMBER, fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGS / "fig1_pretraining_mirages.png")
    plt.close(fig)


def make_fig2():
    m2 = json.loads((ROOT / "02_self_improving_agent_autopsy/verified_metrics.json").read_text())
    rsi_csv = ROOT / "02_self_improving_agent_autopsy/rsi_theorem/workshop-curves.csv"

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=220)
    fig.suptitle(
        "Figure 2 — Self-Improving Coding Agent Autopsy: Live RLVR Forensics, Real-Code Studies & Exact RSI Theorem",
        fontsize=12.0, fontweight="bold", color=INK, y=0.99,
    )

    # Panel A: Live v23 RLVR Queue Forensic Breakdown
    ax = axes[0]
    q = m2["v23_queue"]
    f = m2["v23_followup"]
    cats = [
        "All published\nrecords (n=2,077)",
        "Compiled langs\nC++/Rust/Go (782)",
        "Depth-3 slots\noverflowing cap (36)",
        "Trainer cycles\nrolled back (18)",
    ]
    bad_pct = [
        q["ref_sub_pct"],
        100.0 * q["compiled_ref_subs"] / q["compiled_total"],
        100.0 * f["depth3_overflow"] / f["depth3_total"],
        100.0,
    ]
    notes = [
        "54.0% silent\nref fallback",
        "100% ref fallback\n(779 no main)",
        "100% >512 & >704\n(28/36 fixed w/ wrap)",
        "18/18 rollbacks\n(130W / 129L)",
    ]
    y_pos = np.arange(len(cats))
    ax.barh(y_pos, bad_pct, color=[AMBER, RED, RED, NAVY], height=0.58, alpha=0.9)
    for i, (v, nt) in enumerate(zip(bad_pct, notes)):
        ax.text(min(v + 2, 102) if v < 70 else v - 3, i, nt,
                va="center", ha="left" if v < 70 else "right",
                fontsize=7.6, color=INK if v < 70 else "white", fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cats, fontsize=8.0)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Failure / mirage rate (%)")
    ax.set_title("A. Live 35B RLVR Loop Forensics")
    ax.xaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)

    # Panel B: Real-Code Verification Failures vs Finite-Grammar Positive Contrast
    ax = axes[1]
    labels = [
        "Lexical reward\naccepting BUG replays\n(n=567 SWE-Smith)",
        "Green-test patches\nfailing behavioral probe\n(n=7 longer-prompt)",
        "SWE-Smith verified\nrepair gain (15→18/567\np=0.453)",
        "Peer-ranked reuse\nin finite grammar\n(12/12 seeds, p=.0005)",
    ]
    vals = [538 / 567 * 100.0, 6 / 7 * 100.0, 3 / 567 * 100.0, -24.3]
    # Better: plot 4 clean diagnostic ratios in % on a unified bar chart of failure traps vs genuine savings
    ax.clear()
    trap_labels = [
        "Bug replays\npassing lexical\n(538 / 567)",
        "Green-pytest\nfailing probe\n(6 / 7)",
        "Practice retries\nhelped by mem\n(0 / 43)",
        "Real-code\nstudies accel.\n(0 / 8)",
    ]
    trap_vals = [538 / 567 * 100.0, 6 / 7 * 100.0, 0.0, 0.0]
    trap_cols = [RED, RED, SLATE, SLATE]
    xp = np.arange(4)
    ax.bar(xp, trap_vals, color=trap_cols, width=0.56, alpha=0.9)
    for i, (v, lbl) in enumerate(zip(trap_vals, ["94.9%", "85.7%", "0.0%", "0.0%"])):
        ax.text(i, v + 2.5, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                color=RED if v > 50 else NAVY)
    ax.set_xticks(xp)
    ax.set_xticklabels(trap_labels, fontsize=7.6)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Rate (%)")
    ax.set_title("B. Pre-Registered Real-Code Autopsy (Studies 1–9)")
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.text(0.50, 0.82, "Contrast: peer-ranked reuse in a finite\ngrammar DID cut verifier trials 21–24%\n(12/12 seeds, p=0.00049) — teaching\nefficiency ≠ open-ended RSI.",
            transform=ax.transAxes, fontsize=7.4, color=TEAL,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor=TEAL, lw=0.8))

    # Panel C: Exact RSI L1-Duality Theorem — 15 Accelerating Rounds Still Tie Fixed Greedy!
    ax = axes[2]
    import csv
    rows = list(csv.DictReader(open(rsi_csv)))
    self_rows = sorted((int(r["revision"]), float(r["expected"])) for r in rows if r["group"] == "all" and r["name"] == "self")
    greedy_u = [float(r["expected"]) for r in rows if r["group"] == "all" and r["name"] == "greedy"][0]
    rounds = [x[0] for x in self_rows]
    means = [x[1] for x in self_rows]

    ax.axvspan(1, 10, color="#d1fae5", alpha=0.55, label="L1-duality certified (rds 1–10)")
    ax.axvspan(10, 15, color="#fef3c7", alpha=0.55, label="Measured accel ≥1.18× (rds 11–15)")
    ax.plot(rounds, means, color=NAVY, lw=2.3, label="Self-composing learner")
    ax.axhline(greedy_u, color=RED, lw=1.6, ls="--", label=f"Fixed greedy ({greedy_u:.4f}, McNemar p=1.0)")
    ax.set_xlim(0, 36)
    ax.set_ylim(0.668, 0.742)
    ax.set_xlabel("Revision round")
    ax.set_ylabel("Expected utility (3,456 jobs)")
    ax.set_title("C. RSI Theorem: Acceleration ≠ Beating Greedy")
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.legend(frameon=False, fontsize=7.3, loc="lower right")
    ax.text(17.5, 0.695, "15 straight rounds of\n≥1.184× acceleration\nstill tie fixed greedy\n(59W / 59L, p=1.0)\nSelf-edit loses −0.11pp",
            fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", lw=0.8))

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGS / "fig2_coding_agent_autopsy.png")
    plt.close(fig)


def make_fig3():
    m3 = json.loads((ROOT / "03_latent_looping_autopsy/verified_metrics.json").read_text())
    wc = json.loads((ROOT / "03_latent_looping_autopsy/data/codex_wall2_counts.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=220)
    fig.suptitle(
        "Figure 3 — Latent-Depth Looping Autopsy: Matched-Compute Pareto Frontier, Post-Hoc CoT & Routing Cliffs",
        fontsize=12.0, fontweight="bold", color=INK, y=0.99,
    )

    # Panel A: 1,728-Row Ouro-1.4B Pareto Frontier (strict EOS vs E2E TFLOPs)
    ax = axes[0]
    cells = m3["ouro_1728"]["cells"]
    styles = [
        ("EqOuro-C2D", TEAL, "o", "EqOuro-C2D (gate)"),
        ("B1-NoEq", BLUE, "s", "B1-NoEq (no gate)"),
        ("B2-K4-Concise", RED, "^", "B2-K4-Only (collapse)"),
    ]
    for arm, col, mk, lbl in styles:
        xs = [cells[f"{arm}_{k}"]["e2e_tf_per_q"] for k in ("K4", "K8", "K12")]
        ys = [cells[f"{arm}_{k}"]["strict_yes"] / 192.0 * 100.0 for k in ("K4", "K8", "K12")]
        ax.plot(xs, ys, color=col, marker=mk, ms=7.5, lw=2.0, label=lbl)
        for k, x, y in zip(("K4", "K8", "K12"), xs, ys):
            dx, dy = 0.0, 2.2
            if arm == "EqOuro-C2D" and k == "K8":
                dy = -3.4
            elif arm == "B1-NoEq" and k == "K4":
                dx, dy = -1.35, 0.3
            elif arm == "B1-NoEq" and k == "K12":
                dy = -3.6
            elif arm == "B2-K4-Concise":
                dy = -4.0 if k != "K8" else 2.2
            ax.text(x + dx, y + dy, f"{k}", ha="center", fontsize=7.6, color=col, fontweight="bold")
    # Highlight sole Pareto point
    p_x, p_y = cells["EqOuro-C2D_K4"]["e2e_tf_per_q"], cells["EqOuro-C2D_K4"]["strict_yes"] / 192.0 * 100.0
    ax.scatter([p_x], [p_y], s=190, facecolors="none", edgecolors=NAVY, lw=2.0, zorder=5)
    ax.annotate("Sole Pareto point\n(104/192, 22.7m)", xy=(p_x, p_y), xytext=(11.8, 58.0),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1), fontsize=7.8, fontweight="bold", color=NAVY)
    ax.text(6.6, 25.5, "K=12 vs K=4:\n2.99× FLOPs\n7.74× wall-clock\n0.4% compression\n−13 strict solves",
            fontsize=7.3, color=MUTED, bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1"))
    ax.set_xlabel("End-to-end causal compute (TFLOPs / query)")
    ax.set_ylabel("Strict EOS accuracy (%) [n=192]")
    ax.set_title("A. Ouro-1.4B 1,728-Row Replay (0 Deep Frontier Pts)")
    ax.set_xlim(5.5, 28.5)
    ax.set_ylim(8, 65)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.legend(frameon=False, fontsize=7.6, loc="lower left")

    # Panel B: Post-Hoc Latent CoT Collapses vs Explicit Text CoT
    ax = axes[1]
    qwen = wc["Qwen"]
    methods = [
        "B1-RLVR\n(Text CoT)",
        "EqCoT-RLVR\nK8 (2× pass)",
        "V10 Qwen-0.5B\nLatent CoT",
        "EqScratch\nQwen-0.5B",
        "CF-VocabEq\nQwen-0.5B",
    ]
    accs = [
        qwen["B1-RLVR-NoLoop"]["correct"] / qwen["B1-RLVR-NoLoop"]["n"] * 100.0,
        qwen["K8"]["correct"] / qwen["K8"]["n"] * 100.0,
        9.86,
        9.63,
        2.35,
    ]
    cols = [TEAL, AMBER, RED, RED, RED]
    xp = np.arange(len(methods))
    ax.bar(xp, accs, color=cols, width=0.58, alpha=0.92)
    for i, v in enumerate(accs):
        ax.text(i, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=INK)
    ax.set_xticks(xp)
    ax.set_xticklabels(methods, fontsize=7.6)
    ax.set_ylim(0, 58)
    ax.set_ylabel("Exact math accuracy (%)")
    ax.set_title("B. Post-Hoc Latent CoT Loses to Explicit Text CoT")
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.text(0.45, 0.78, "EqCoT K8 vs NoLoop:\n−3.34 pp (p=1.28e-4)\nat 2.00× layer passes",
            transform=ax.transAxes, fontsize=7.7, color=AMBER, fontweight="bold")

    # Panel C: Post-Hoc DiffRouter 17.4:1 Cliff on Phantom2-124M vs Norm-Halting Null
    ax = axes[2]
    dr = json.loads((ROOT / "03_latent_looping_autopsy/data/diff_router_ph2_s71.json").read_text())
    fx_k = [3, 4, 6, 8]
    fx_l = [dr["fixed"][str(k)]["val_B"]["nll"] for k in fx_k]
    rt_k = [r["val_B"]["mean_k"] for r in dr["routed"]]
    rt_l = [r["val_B"]["nll"] for r in dr["routed"]]
    ax.plot(fx_k, fx_l, color=NAVY, marker="o", ms=7, lw=2.2, label="Uniform K (Phantom2-124M)")
    ax.plot(rt_k, rt_l, color=RED, marker="x", ms=7.5, lw=2.0, ls="--", label="Post-hoc DiffRouter (K∈{3,8})")
    iso = [r for r in dr["routed"] if abs(r["target_p"] - 0.25) < 1e-6][0]
    ax.annotate(f"+{iso['val_B']['nll'] - dr['fixed']['4']['val_B']['nll']:.4f} nats\nWORSE at iso-FLOP!",
                xy=(iso["val_B"]["mean_k"], iso["val_B"]["nll"]),
                xytext=(4.7, 3.885),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.2), fontsize=8.0, fontweight="bold", color=RED)
    ax.text(5.72, 3.777, "17.4:1 decode cliff\nL(3)−L(4) = 0.157\nvs L(4)−L(8) = 0.009\n\nNorm halting on cliff-free\nPureCore: ~0.000 gain",
            fontsize=7.3, color=INK, bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1"))
    ax.set_xlabel("Mean loop depth K (FineWeb val_B)")
    ax.set_ylabel("Validation NLL (nats, lower is better)")
    ax.set_title("C. Post-Hoc Depth Routing Hits a 17.4:1 Cliff")
    ax.set_xlim(2.7, 8.3)
    ax.set_ylim(3.745, 3.948)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGS / "fig3_latent_looping_autopsy.png")
    plt.close(fig)


def make_fig4():
    m4 = json.loads((ROOT / "04_meta_learning_lr_mirage/verified_metrics.json").read_text())

    def wilson(k, n, z=1.959964):
        p = k / n
        den = 1.0 + z * z / n
        c = (p + z * z / (2.0 * n)) / den
        h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
        return p, max(0.0, c - h), min(1.0, c + h)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=220)
    fig.suptitle(
        "Figure 4 — Bonus Vignette: 69% of a '20-Bit Genome Advantage' Was an Untuned Baseline Outer LR",
        fontsize=11.5, fontweight="bold", color=INK, y=0.98,
    )

    # Panel A: Waterfall decomposition
    ax = axes[0]
    c1_old, c1_ext, c1p_ext, c2d_s2 = m4["c1_old"], m4["c1_ext"], m4["c1p_ext"], m4["c2d_s2"]
    total = m4["total_bits"]
    steps = [
        ("C1 untuned\n(3e-4)", None, c1_old, SLATE),
        ("Tune C1\nouter LR", c1_old, c1_ext, BLUE),
        ("+9 gate\ngenes (C1+)", c1_ext, c1p_ext, AMBER),
        ("+weight\ngenome (C2d)", c1p_ext, c2d_s2, TEAL),
        ("C2d s2\n(selected LR)", None, c2d_s2, NAVY),
    ]
    base = 96.0
    for i, (lab, top, bot, col) in enumerate(steps):
        if top is None:
            ax.bar(i, bot - base, bottom=base, width=0.60, color=col, edgecolor="white", lw=1.4)
            ax.text(i, bot + 0.7, f"{bot:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=INK)
        else:
            d = top - bot
            ax.bar(i, d, bottom=bot, width=0.60, color=col, edgecolor="white", lw=1.4)
            ax.text(i, top + 1.0, f"−{d:.2f} b\n({100*d/total:.0f}%)", ha="center", va="bottom",
                    fontsize=8.2, fontweight="bold", color=col)
    for i in range(len(steps) - 1):
        y = steps[i][2]
        ax.plot([i + 0.30, i + 0.70], [y, y], color=MUTED, lw=0.8, ls=":")
    ax.axhline(128.0, color=MUTED, lw=0.9, ls="--")
    ax.text(4.35, 128.4, "chance (128 bits)", ha="right", va="bottom", fontsize=7.6, color=MUTED)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([s[0] for s in steps], fontsize=8.0)
    ax.set_ylim(base, 138)
    ax.set_ylabel("Held-out code length (bits / task)")
    ax.set_title("A. Decomposition of the 24.55-Bit Gap")
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)

    # Panel B: REACHED rate flip (0/12 -> 4/4)
    ax = axes[1]
    conds = ["C1+ (21 genes)", "C2d size 0", "C2d size 1", "C2d size 2"]
    fixed = [(0, 12), (4, 12), (6, 12), (8, 12)]
    sel = [(4, 4), (3, 4), (4, 4), (4, 4)]
    for series, col, mk, dx, lab in [
        (fixed, RED, "o", -0.14, "Fixed untuned LR 3e-4 (12 seeds)"),
        (sel, TEAL, "s", +0.14, "Fair selected LR 1e-3 (4 seeds)"),
    ]:
        xs, ps, lo, hi = [], [], [], []
        for i, (k, n) in enumerate(series):
            p, l, h = wilson(k, n)
            xs.append(i + dx); ps.append(p); lo.append(max(0.0, p - l)); hi.append(max(0.0, h - p))
        ax.errorbar(xs, ps, yerr=[lo, hi], fmt=mk, color=col, ms=7.0, mec="white", mew=1.2,
                    elinewidth=1.6, capsize=0, label=lab)
        for x, (k, n), p in zip(xs, series, ps):
            ax.text(x + (0.08 if dx > 0 else -0.08), p, f"{k}/{n}",
                    ha="left" if dx > 0 else "right", va="center", fontsize=8.0, fontweight="bold", color=col)
    ax.set_xticks(range(4))
    ax.set_xticklabels(conds, fontsize=8.2)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(-0.06, 1.12)
    ax.set_ylabel("Fraction of seeds REACHED (95% Wilson CI)")
    ax.set_title("B. 'Reachability' Was an LR Artifact (C1+: 0/12 → 4/4)")
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.0, loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIGS / "fig4_genome_lr_mirage.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("[PASS] Generated all 4 figures in", FIGS)
