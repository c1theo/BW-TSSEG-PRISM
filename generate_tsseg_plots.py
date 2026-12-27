"""
Generate crisp 300-DPI 4-panel dashboard (results/tsseg_prism_dashboard.png)
strictly from persisted results/tsseg_prism_summary.json.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
SUMMARY_PATH = RESULTS_DIR / "tsseg_prism_summary.json"
OUT_PNG = RESULTS_DIR / "tsseg_prism_dashboard.png"


def main() -> None:
    s = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    lb = s["leaderboard"]
    arms = s["arm_order"]
    rows = s["per_dataset"]
    prism = lb["BW_TSSEG_PRISM"]
    c90 = s["conformal_boundary_loo"]["alpha_010"]
    c95 = s["conformal_boundary_loo"]["alpha_005"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.9,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(15.8, 10.8), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.25, left=0.11, right=0.97, top=0.86, bottom=0.07)

    fig.suptitle(
        f"BW-TSSEG-PRISM on Official 75-Dataset TSSB Time-Series Segmentation Archive ({s['total_points']:,} Points, {s['total_true_cps']} True CPs)\n"
        f"Mean Covering = {prism['mean_covering']*100:.2f}% | Median Covering = {prism['median_covering']*100:.2f}% | "
        f"F1@1% = {prism['mean_f1_official']*100:.2f}% | Friedman Rk = {prism['friedman_rank_cov']:.2f} | "
        f"LOO Conformal 90% Cov = {c90['empirical_coverage']*100:.1f}%",
        fontsize=11.1,
        fontweight="bold",
        y=0.96,
    )

    # Panel A: 10-Arm Covering & Official F1@1% Leaderboard
    ax_a = fig.add_subplot(gs[0, 0])
    disp = sorted(arms, key=lambda a: lb[a]["mean_covering"], reverse=True)
    y_pos = np.arange(len(disp))
    covs = [lb[a]["mean_covering"] * 100.0 for a in disp]
    f1s = [lb[a]["mean_f1_official"] * 100.0 for a in disp]
    h = 0.37
    b1 = ax_a.barh(y_pos - h / 2, covs, height=h, color=["#0B5394" if a == "BW_TSSEG_PRISM" else "#5B9BD5" for a in disp], label="Mean Covering (%)")
    b2 = ax_a.barh(y_pos + h / 2, f1s, height=h, color=["#1E8449" if a == "BW_TSSEG_PRISM" else "#A9DFBF" for a in disp], label="Official F1@1% (%)")

    for b in b1:
        w = b.get_width()
        ax_a.text(w + 0.6, b.get_y() + b.get_height() / 2, f"{w:.2f}%", va="center", ha="left", fontsize=7.2, fontweight="bold")
    for b in b2:
        w = b.get_width()
        ax_a.text(w + 0.6, b.get_y() + b.get_height() / 2, f"{w:.2f}%", va="center", ha="left", fontsize=7.0, color="#145A32")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([a.replace("_", " ") for a in disp], fontsize=8.0)
    ax_a.invert_yaxis()
    min_x = max(0.0, min(min(covs), min(f1s)) - 8.0)
    ax_a.set_xlim(min_x, min(108.0, max(covs) + 12.5))
    ax_a.set_xlabel("Official TSSB Score Across All 75 Benchmarks (%)")
    ax_a.set_title("A. 10-Arm Covering & F1@1% Leaderboard (75/75 Datasets)")
    ax_a.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.95)
    ax_a.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Friedman Rank & Change-Point Count MAE
    ax_b = fig.add_subplot(gs[0, 1])
    disp_b = sorted(arms, key=lambda a: lb[a]["friedman_rank_cov"])
    xb = np.arange(len(disp_b))
    rks = [lb[a]["friedman_rank_cov"] for a in disp_b]
    maes = [lb[a]["mae_cp_count"] for a in disp_b]
    wb = 0.38
    bb1 = ax_b.bar(xb - wb / 2, rks, width=wb, color=["#0B5394" if a == "BW_TSSEG_PRISM" else "#7F8C8D" for a in disp_b], label="Friedman Avg Rank (Covering, lower=better)")
    bb2 = ax_b.bar(xb + wb / 2, maes, width=wb, color=["#D35400" if a == "BW_TSSEG_PRISM" else "#F5B041" for a in disp_b], label="CP Count MAE |K_hat - K| (lower=better)")
    for b in bb1:
        v = b.get_height()
        ax_b.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([a.replace("BW_TSSEG_PRISM", "PRISM").replace("_", " ") for a in disp_b], rotation=28, ha="right", fontsize=7.6)
    ax_b.set_ylim(0.0, max(max(rks), max(maes)) * 1.18)
    ax_b.set_ylabel("Rank / Absolute Count Error (Lower is Better)")
    ax_b.set_title("B. Friedman Rank & Change-Point Count Calibration")
    ax_b.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.95)
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Per-Dataset Covering Gains vs Canonical ClaSP & PELT (75 Datasets)
    ax_c = fig.add_subplot(gs[1, 0])
    x_cl = np.array([r["ClaSP_cov"] * 100.0 for r in rows])
    x_pl = np.array([r["PELT_cov"] * 100.0 for r in rows])
    y_pr = np.array([r["BW_TSSEG_PRISM_cov"] * 100.0 for r in rows])

    ax_c.scatter(x_pl, y_pr, color="#95A5A6", alpha=0.55, s=34, marker="^", label="vs PELT")
    ax_c.scatter(x_cl, y_pr, color="#0B5394", edgecolors="#1B2631", linewidths=0.45, s=44, zorder=4, label="vs ClaSP")
    ax_c.plot([10, 102], [10, 102], "k--", linewidth=1.0, alpha=0.7)

    w_cl = lb["ClaSP"]["wilcoxon_cov_vs_prism"]
    w_fl = lb["FLOSS"]["wilcoxon_cov_vs_prism"]
    w_pl = lb["PELT"]["wilcoxon_cov_vs_prism"]
    ax_c.text(
        0.97, 0.05,
        f"vs ClaSP: {w_cl['wins']}W-{w_cl['ties']}T-{w_cl['losses']}L (p={w_cl['p_value']:.2e})\n"
        f"vs FLOSS: {w_fl['wins']}W-{w_fl['ties']}T-{w_fl['losses']}L (p={w_fl['p_value']:.2e})\n"
        f"vs PELT:  {w_pl['wins']}W-{w_pl['ties']}T-{w_pl['losses']}L (p={w_pl['p_value']:.2e})",
        transform=ax_c.transAxes,
        ha="right", va="bottom",
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EBF5FB", edgecolor="#0B5394", alpha=0.95),
    )
    ax_c.set_xlim(10, 103)
    ax_c.set_ylim(10, 103)
    ax_c.set_xlabel("Baseline Covering Score (%)")
    ax_c.set_ylabel("BW-TSSEG-PRISM Covering Score (%)")
    ax_c.set_title("C. Per-Dataset Covering Gains Across All 75 TSSB Series")
    ax_c.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax_c.grid(True, linestyle="--", alpha=0.35)

    # Panel D: Covering Breakdown by True CP Regime (0-CP, 1-CP, Multi-CP) + Conformal Coverage
    ax_d = fig.add_subplot(gs[1, 1])
    regimes = [
        ("0-CP\n(Negative Ctrl)", [r for r in rows if r["n_true_cps"] == 0]),
        ("1-CP\n(Single Split)", [r for r in rows if r["n_true_cps"] == 1]),
        ("2-3 CPs\n(Moderate)", [r for r in rows if 2 <= r["n_true_cps"] <= 3]),
        ("4+ CPs\n(Complex)", [r for r in rows if r["n_true_cps"] >= 4]),
    ]
    comp_arms = [
        ("BW_TSSEG_PRISM", "PRISM", "#0B5394"),
        ("ClaSP", "ClaSP", "#5B9BD5"),
        ("FLOSS", "FLOSS", "#1E8449"),
        ("PELT", "PELT", "#D35400"),
    ]
    xr = np.arange(len(regimes))
    width_r = 0.19
    for ci, (ak, albl, acol) in enumerate(comp_arms):
        vals = [100.0 * float(np.mean([r[f"{ak}_cov"] for r in grp])) if grp else 0.0 for _, grp in regimes]
        bars = ax_d.bar(xr + (ci - 1.5) * width_r, vals, width=width_r, color=acol, label=albl)
        if ak == "BW_TSSEG_PRISM":
            for b, v in zip(bars, vals):
                ax_d.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0B5394")

    ax_d.set_xticks(xr)
    ax_d.set_xticklabels([f"{lbl}\n(n={len(grp)})" for lbl, grp in regimes], fontsize=7.8)
    ax_d.set_ylim(0, 128)
    ax_d.set_ylabel("Mean Covering Score (%)")
    ax_d.set_title("D. Regime-Stratified Covering & LOO Conformal Calibration")
    ax_d.legend(loc="upper right", ncol=2, fontsize=7.4, frameon=True, framealpha=0.95)
    ax_d.text(
        0.02, 0.97,
        f"LOO Split-Conformal Boundary Bands:\n"
        f"90% target -> {c90['empirical_coverage']*100:.1f}% cov (med hw={c90['median_halfwidth_samples']:.0f} pts)\n"
        f"95% target -> {c95['empirical_coverage']*100:.1f}% cov (med hw={c95['median_halfwidth_samples']:.0f} pts)",
        transform=ax_d.transAxes,
        ha="left", va="top",
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF9E7", edgecolor="#D35400", alpha=0.95),
    )
    ax_d.grid(axis="y", linestyle="--", alpha=0.35)

    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[generate_tsseg_plots] Saved crisp 300-DPI dashboard to {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
