"""
Round 5 visualization generator (all labels in Polish, high DPI, zero overlap):
  1. r5_finite_T_and_1f_noise.png
  2. r5_full_cycle_eta_RT.png
  3. r5_pareto_crossover.png
"""

from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim_r5 import KB_OVER_H_MHZ_PER_MK

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_R5_DIR = os.path.join(PROJECT_DIR, "results_r5")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.titlesize": 13,
})

J_COLORS = {
    "0.15": "#d62728",
    "0.25": "#1f77b4",
    "0.40": "#2ca02c",
    "0.60": "#9467bd",
}
J_LABELS = {
    "0.15": r"$J_{\mathrm{gap}} = 0.15$",
    "0.25": r"$J_{\mathrm{gap}}^* = 0.25$ (opt. poniżej crossing)",
    "0.40": r"$J_{\mathrm{gap}} = 0.40$",
    "0.60": r"$J_{\mathrm{gap}} = 0.60$ (chłodzenie stanu podst.)",
}

REGIME_STYLE = {
    "af_dimer_50": {"label": r"AF-Dimer 50% (+$J_{\mathrm{gap}}^*$)", "color": "#1f77b4", "marker": "o", "ls": "-"},
    "dfs_passive_50": {"label": "DFS Pasywny 50% ($J=0$)", "color": "#ff7f0e", "marker": "s", "ls": "--"},
    "hybrid_65": {"label": "Hybryda ~65%", "color": "#2ca02c", "marker": "^", "ls": "-."},
    "hybrid_75": {"label": "Hybryda ~66%", "color": "#9467bd", "marker": "D", "ls": ":"},
    "bright_J0_100": {"label": "Bright $J=0$ (100%)", "color": "#d62728", "marker": "x", "ls": "-"},
}


def make_fig1_finite_T(s1: dict) -> None:
    T_grid = s1["T_grid"]
    T_keys = [f"{t:.2f}" for t in T_grid]
    J_keys = [f"{j:.2f}" for j in s1["J_grid"]]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))

    # (a) Ohmic spectrum Delta_W_net_cons
    ax = axes[0, 0]
    for jk in J_keys:
        ys = [s1["results"][tk]["ohmic"][jk]["Delta_W_net_cons_dfs"] for tk in T_keys]
        ax.plot(T_grid, ys, marker="o", lw=2.0, color=J_COLORS[jk], label=J_LABELS[jk])
    ax.axhline(0.0, color="black", lw=1.0, ls="--")
    ax.set_title("(a) Widmo omowe (Ohmic): zysk netto vs temperatura")
    ax.set_xlabel(r"$k_B T / \omega_0$")
    ax.set_ylabel(r"Konserwatywny zysk netto $\Delta W_{\mathrm{net,cons}}$")
    ax.set_ylim(-0.22, 0.78)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    # (b) 1/f + white floor spectrum with T_crit marker and hardware operating points
    ax = axes[0, 1]
    for jk in J_keys:
        ys = [s1["results"][tk]["one_over_f"][jk]["Delta_W_net_cons_dfs"] for tk in T_keys]
        ax.plot(T_grid, ys, marker="o", lw=2.0, color=J_COLORS[jk], label=J_LABELS[jk])
    ax.axhline(0.0, color="black", lw=1.0, ls="--")

    t_crit_015 = float(s1["summary"]["one_over_f"]["T_crit_vs_passive_dfs"]["0.15"])
    ax.scatter([t_crit_015], [0.0], color="#d62728", s=85, zorder=6, edgecolor="black")
    ax.annotate(
        f"$T_{{\\mathrm{{crit}}}} = {t_crit_015:.3f}$ ($J_{{\\mathrm{{gap}}}}=0.15$)",
        xy=(t_crit_015, 0.0),
        xytext=(0.45, -0.205),
        fontsize=8.3,
        color="#a50f15",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff5f5", ec="#d62728", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#a50f15", lw=1.2),
    )

    th_tr = KB_OVER_H_MHZ_PER_MK * 15.0 / 5000.0
    th_si50 = KB_OVER_H_MHZ_PER_MK * 50.0 / 15000.0
    th_si100 = KB_OVER_H_MHZ_PER_MK * 100.0 / 15000.0
    ax.axvline(th_tr, color="#555555", ls=":", lw=1.3)
    ax.axvline(th_si50, color="#1b7837", ls="-.", lw=1.3)
    ax.axvline(th_si100, color="#006837", ls="--", lw=1.3)

    ax.annotate(
        f"Transmon 15 mK / Si 50 mK\n($\\theta \\approx {th_tr:.3f}$–${th_si50:.3f}$)",
        xy=(th_si50, 0.30),
        xytext=(0.18, 0.16),
        fontsize=8.0,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
    )
    ax.annotate(
        f"Si/SiGe 100 mK ($\\theta={th_si100:.3f}$)",
        xy=(th_si100, 0.04),
        xytext=(0.17, -0.105),
        fontsize=8.0,
        color="#006837",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#a1d99b", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#006837", lw=1.0),
    )

    ax.set_title(r"(b) Szum $1/f$ + podłoga biała: próg $T_{\mathrm{crit}}$ i platformy")
    ax.set_xlabel(r"$k_B T / \omega_0$")
    ax.set_ylabel(r"Konserwatywny zysk netto $\Delta W_{\mathrm{net,cons}}$")
    ax.set_ylim(-0.25, 0.78)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    # (c) W_hold retention at 1/f
    ax = axes[1, 0]
    wh_afm = [s1["results"][tk]["one_over_f"]["0.25"]["W_hold_mean"] for tk in T_keys]
    wh_pas = [s1["results"][tk]["passive_dfs"]["W_hold_mean"] for tk in T_keys]
    wh_br = [s1["results"][tk]["passive_bright"]["W_hold_mean"] for tk in T_keys]
    ax.plot(T_grid, wh_afm, "o-", lw=2.2, color="#1f77b4", label=r"AF-Dimer ($J_{\mathrm{gap}}^*=0.25$, $1/f$)")
    ax.plot(T_grid, wh_pas, "s--", lw=2.0, color="#ff7f0e", label="DFS Pasywny ($J=0$)")
    ax.plot(T_grid, wh_br, "^:", lw=2.0, color="#d62728", label="Bright $J=0$ (lokalny ME)")
    ax.set_title(r"(c) Retencja ergotropii $W_{\mathrm{hold}}(T)$ przy $\tau_{\mathrm{hold}}=6.0$, $r=0.10$")
    ax.set_xlabel(r"$k_B T / \omega_0$")
    ax.set_ylabel(r"Ergotropia $W_{\mathrm{hold}}$")
    ax.set_ylim(0.85, 2.62)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    # (d) Spohn entropy production Sigma_total > 0 and optimal J_gap*
    ax = axes[1, 1]
    T_pos = [t for t in T_grid if t > 0.0]
    Tk_pos = [f"{t:.2f}" for t in T_pos]
    for jk in ("0.15", "0.25", "0.40"):
        sigs = [s1["results"][tk]["one_over_f"][jk]["Sigma_min"] for tk in Tk_pos]
        ax.plot(T_pos, sigs, marker="o", lw=1.9, color=J_COLORS[jk], label=rf"$\Sigma_{{\mathrm{{Spohn}}}}$ ($J={jk}$)")
    ax.set_yscale("log")
    ax.set_title(r"(d) II zasada Spohna ($\Sigma \geq 0$) i optymalna przerwa $J_{\mathrm{gap}}^*(T)$")
    ax.set_xlabel(r"$k_B T / \omega_0$")
    ax.set_ylabel(r"Min. produkcja entropii $\Sigma_{\mathrm{hold}}$ (skala log)")
    ax.grid(alpha=0.25, which="both")

    ax2 = ax.twinx()
    j_stars = [s1["summary"]["one_over_f"]["optimal_J_by_T"][tk]["best_J_below_crit"] for tk in Tk_pos]
    ax2.step(T_pos, j_stars, where="mid", color="black", lw=2.0, ls="--", label=r"$J_{\mathrm{gap}}^*(T)$ (poniżej $0.5\omega_0$)")
    ax2.set_ylabel(r"Optymalna przerwa $J_{\mathrm{gap}}^*(T)$")
    ax2.set_ylim(0.10, 0.50)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True)

    fig.suptitle(r"Etap 1: Odporność przerwy antyferromagnetycznej ($N=4$) na skończoną temperaturę $T>0$ i szum $1/f$", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = os.path.join(PROJECT_DIR, "r5_finite_T_and_1f_noise.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig2_full_cycle(s2: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))
    rng = np.random.default_rng(42)

    regimes = ["bright_J0_cycle", "dfs_passive_cycle", "af_dimer_full_cycle"]
    short_lbl = ["Bright\nJ=0", "DFS\nPasywny", "AF-Dimer\n+J_gap*"]
    colors = ["#d62728", "#ff7f0e", "#1f77b4"]

    # (a) Boxplot W_extracted (T=0 and T=0.15)
    ax = axes[0, 0]
    positions = [1.0, 2.0, 3.0, 4.4, 5.4, 6.4]
    data_w, col_w = [], []
    for tk in ("0.00", "0.15"):
        for r, c in zip(regimes, colors):
            data_w.append(s2["cycles"][tk][r]["W_extracted_arr"])
            col_w.append(c)

    bp = ax.boxplot(data_w, positions=positions, widths=0.55, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], col_w):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.5)
    for pos, arr, c in zip(positions, data_w, col_w):
        jit = rng.normal(0.0, 0.06, size=len(arr))
        ax.scatter(np.full_like(arr, pos) + jit, arr, color=c, s=11, alpha=0.65, zorder=3)

    ax.axvline(3.7, color="#888888", ls="--", lw=1.0)
    ax.text(2.0, 2.66, r"$T = 0$", ha="center", fontweight="bold", fontsize=10)
    ax.text(5.4, 2.66, r"$k_B T / \omega_0 = 0.15$ (szum $1/f$)", ha="center", fontweight="bold", fontsize=10)
    ax.set_xticks(positions)
    ax.set_xticklabels(short_lbl * 2, fontsize=8.5)
    ax.set_ylim(-0.12, 2.85)
    ax.set_ylabel(r"Faktycznie wyciągnięta praca $W_{\mathrm{extracted}}$")
    ax.set_title("(a) Praca wyjściowa (50 losowych realizacji sprzętu)")
    ax.grid(axis="y", alpha=0.25)

    # (b) Boxplot eta_RT [%]
    ax = axes[0, 1]
    data_eta = []
    for tk in ("0.00", "0.15"):
        for r in regimes:
            data_eta.append([100.0 * v for v in s2["cycles"][tk][r]["eta_RT_arr"]])
    bp2 = ax.boxplot(data_eta, positions=positions, widths=0.55, patch_artist=True, showfliers=False)
    for patch, c in zip(bp2["boxes"], col_w):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
    for med in bp2["medians"]:
        med.set_color("black")
        med.set_linewidth(1.5)
    for pos, arr, c in zip(positions, data_eta, col_w):
        jit = rng.normal(0.0, 0.06, size=len(arr))
        ax.scatter(np.full_like(arr, pos) + jit, arr, color=c, s=11, alpha=0.65, zorder=3)

    ax.axvline(3.7, color="#888888", ls="--", lw=1.0)
    ax.text(2.0, 72.5, r"$T = 0$", ha="center", fontweight="bold", fontsize=10)
    ax.text(5.4, 72.5, r"$k_B T / \omega_0 = 0.15$ (szum $1/f$)", ha="center", fontweight="bold", fontsize=10)
    ax.set_xticks(positions)
    ax.set_xticklabels(short_lbl * 2, fontsize=8.5)
    ax.set_ylim(-3.0, 77.5)
    ax.set_ylabel(r"Sprawność pełnego cyklu $\eta_{\mathrm{RT}}$ [%]")
    ax.set_title(r"(b) Sprawność Round-Trip $\eta_{\mathrm{RT}} = W_{\mathrm{ext,net}} / E_{\mathrm{in,total}}$")
    ax.grid(axis="y", alpha=0.25)

    # (c) Dispersion reduction sigma(W_end) vs sigma(W_extracted)
    ax = axes[1, 0]
    cats = [
        r"Po ładowaniu" + "\n" + r"$\sigma(W_{\mathrm{end}})$ DFS",
        r"DFS Pasywny" + "\n" + r"$\sigma(W_{\mathrm{ext}})$",
        r"AF-Dimer (+$J_{\mathrm{gap}}^*$)" + "\n" + r"$\sigma(W_{\mathrm{ext}})$",
    ]
    x = np.arange(len(cats))
    w = 0.34
    sigs_00 = [
        s2["cycles"]["0.00"]["dfs_passive_cycle"]["W_end_erg_std"],
        s2["cycles"]["0.00"]["dfs_passive_cycle"]["W_extracted_std"],
        s2["cycles"]["0.00"]["af_dimer_full_cycle"]["W_extracted_std"],
    ]
    sigs_15 = [
        s2["cycles"]["0.15"]["dfs_passive_cycle"]["W_end_erg_std"],
        s2["cycles"]["0.15"]["dfs_passive_cycle"]["W_extracted_std"],
        s2["cycles"]["0.15"]["af_dimer_full_cycle"]["W_extracted_std"],
    ]
    b1 = ax.bar(x - w / 2, sigs_00, width=w, color="#4c72b0", label=r"$T = 0$")
    b2 = ax.bar(x + w / 2, sigs_15, width=w, color="#55a868", label=r"$k_B T / \omega_0 = 0.15$")
    for bar, val in list(zip(b1, sigs_00)) + list(zip(b2, sigs_15)):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.002, f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    red00 = s2["cycles"]["0.00"]["af_dimer_full_cycle"]["sigma_reduction_extracted"]
    red15 = s2["cycles"]["0.15"]["af_dimer_full_cycle"]["sigma_reduction_extracted"]
    ax.annotate(
        f"Redukcja wariancji:\n{red00:.2f}x ($T=0$)\n{red15:.2f}x ($T=0.15$)",
        xy=(2.0, max(sigs_00[2], sigs_15[2]) + 0.006),
        xytext=(1.35, 0.088),
        fontsize=8.5,
        fontweight="bold",
        color="#0b3c5d",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eef6fc", ec="#1f77b4"),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylim(0.0, 0.122)
    ax.set_ylabel(r"Odchylenie standardowe $\sigma$")
    ax.set_title(r"(c) Redukcja rozrzutu $\sigma(W_{\mathrm{extracted}})$ na 50 realizacjach")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True)

    # (d) Energy budget decomposition at T=0.15
    ax = axes[1, 1]
    metrics_lbl = [r"$W_{\mathrm{charge,in}}$", r"$W_{\mathrm{end,erg}}$", r"$W_{\mathrm{hold,erg}}$", r"$W_{\mathrm{extracted}}$"]
    xm = np.arange(len(metrics_lbl))
    wb = 0.25
    for idx_r, (r, lbl, c) in enumerate(zip(regimes, ["Bright J=0", "DFS Pasywny", "AF-Dimer (+J_gap*)"], colors)):
        d = s2["cycles"]["0.15"][r]
        vals = [d["W_charge_mean"], d["W_end_erg_mean"], d["W_hold_erg_mean"], d["W_extracted_mean"]]
        bars = ax.bar(xm + (idx_r - 1) * wb, vals, width=wb, color=c, alpha=0.85, label=lbl)
        for bar, val in zip(bars, vals):
            lbl_v = f"{val:.3f}" if val < 0.05 else f"{val:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.10, lbl_v, ha="center", va="bottom", fontsize=7.5)
    ax.annotate(
        "Blokada korelacyjna:\n$W_{\\mathrm{erg}}=1.60 \\rightarrow W_{\\mathrm{ext}}=0.007$",
        xy=(3 - wb, 0.12),
        xytext=(1.78, 5.2),
        fontsize=8.2,
        color="#a50f15",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fff5f5", ec="#d62728"),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
    )
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics_lbl, fontsize=9)
    ax.set_ylim(0.0, 8.8)
    ax.set_ylabel("Energia / Praca")
    ax.set_title(r"(d) Bilans pełnego cyklu przy $k_B T / \omega_0 = 0.15$ ($1/f$)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    fig.suptitle(r"Etap 2: Pełny 5-etapowy cykl baterii kwantowej (Charge $\rightarrow$ Lock $\rightarrow$ Hold $\rightarrow$ Unlock $\rightarrow$ Discharge)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = os.path.join(PROJECT_DIR, "r5_full_cycle_eta_RT.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig3_pareto(s3: dict) -> None:
    taus = s3["tau_holds"]
    tau_keys = [f"{t:.1f}" for t in taus]
    regimes = ["af_dimer_50", "dfs_passive_50", "hybrid_65", "hybrid_75", "bright_J0_100"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))

    # (a) W_extracted vs tau_hold at T = 0.00
    ax = axes[0, 0]
    for r in regimes:
        st = REGIME_STYLE[r]
        ys = [s3["results"]["0.00"][r][tk]["W_extracted_mean"] for tk in tau_keys]
        ax.plot(taus, ys, marker=st["marker"], ls=st["ls"], lw=2.0, color=st["color"], label=st["label"])
    cx0 = s3["crossovers"]["0.00"]["af_dimer_50"]["tau_cross_W_extracted"]
    y_cx0 = np.interp(cx0, taus, [s3["results"]["0.00"]["af_dimer_50"][tk]["W_extracted_mean"] for tk in tau_keys])
    ax.scatter([cx0], [y_cx0], color="gold", edgecolor="black", s=110, zorder=6)
    ax.annotate(
        rf"$\tau_{{\mathrm{{cross}}}} = {cx0:.2f}$",
        xy=(cx0, y_cx0),
        xytext=(cx0 + 1.8, y_cx0 + 0.30),
        fontsize=9, fontweight="bold", color="#0b3c5d",
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
    )
    ax.set_title(r"(a) Absolutna wyciągnięta praca $W_{\mathrm{extracted}}(\tau_{\mathrm{hold}})$, $T=0$")
    ax.set_xlabel(r"Czas przechowywania $\tau_{\mathrm{hold}}$")
    ax.set_ylabel(r"$W_{\mathrm{extracted}}$")
    ax.set_ylim(-0.12, 3.15)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    # (b) W_extracted vs tau_hold at T = 0.15
    ax = axes[0, 1]
    for r in regimes:
        st = REGIME_STYLE[r]
        ys = [s3["results"]["0.15"][r][tk]["W_extracted_mean"] for tk in tau_keys]
        ax.plot(taus, ys, marker=st["marker"], ls=st["ls"], lw=2.0, color=st["color"], label=st["label"])
    cx15 = s3["crossovers"]["0.15"]["af_dimer_50"]["tau_cross_W_extracted"]
    cx15_erg = s3["crossovers"]["0.15"]["af_dimer_50"]["tau_cross_W_hold_erg"]
    y_cx15 = np.interp(cx15, taus, [s3["results"]["0.15"]["af_dimer_50"][tk]["W_extracted_mean"] for tk in tau_keys])
    ax.scatter([cx15], [y_cx15], color="gold", edgecolor="black", s=110, zorder=6)
    ax.annotate(
        rf"$\tau_{{\mathrm{{cross}}}}(W_{{\mathrm{{ext}}}}) = {cx15:.2f}$" + "\n" + rf"(teoret. $W_{{\mathrm{{erg}}}}: {cx15_erg:.2f}$)",
        xy=(cx15, y_cx15),
        xytext=(cx15 + 1.8, y_cx15 + 0.18),
        fontsize=8.6, fontweight="bold", color="#0b3c5d",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fffbe6", ec="#b58900"),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
    )
    ax.set_title(r"(b) Absolutna wyciągnięta praca $W_{\mathrm{extracted}}(\tau_{\mathrm{hold}})$, $T=0.15$ ($1/f$)")
    ax.set_xlabel(r"Czas przechowywania $\tau_{\mathrm{hold}}$")
    ax.set_ylabel(r"$W_{\mathrm{extracted}}$")
    ax.set_ylim(-0.12, 3.15)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    # (c) Pareto frontier W_extracted vs eta_RT [%] at T = 0.15
    ax = axes[1, 0]
    for r in regimes:
        st = REGIME_STYLE[r]
        w_vals = [s3["results"]["0.15"][r][tk]["W_extracted_mean"] for tk in tau_keys]
        eta_vals = [100.0 * s3["results"]["0.15"][r][tk]["eta_RT_mean"] for tk in tau_keys]
        ax.plot(w_vals, eta_vals, marker=st["marker"], ls=st["ls"], lw=2.0, color=st["color"], label=st["label"])
        if r == "af_dimer_50":
            ax.annotate(r"$\tau=1$", xy=(w_vals[0], eta_vals[0]), xytext=(w_vals[0] + 0.06, eta_vals[0] + 1.5), fontsize=8.0, color=st["color"])
        elif r == "hybrid_65":
            ax.annotate(r"$\tau=1$", xy=(w_vals[0], eta_vals[0]), xytext=(w_vals[0] + 0.05, eta_vals[0] - 4.0), fontsize=8.0, color=st["color"])
        elif r == "bright_J0_100":
            ax.annotate(r"$\tau=1$", xy=(w_vals[0], eta_vals[0]), xytext=(w_vals[0] + 0.05, eta_vals[0] + 1.0), fontsize=8.0, color=st["color"])
    ax.set_title(r"(c) Front Pareto: $W_{\mathrm{extracted}}$ vs sprawność $\eta_{\mathrm{RT}}$ ($T=0.15$)")
    ax.set_xlabel(r"Wyciągnięta praca $W_{\mathrm{extracted}}$")
    ax.set_ylabel(r"Sprawność pełnego cyklu $\eta_{\mathrm{RT}}$ [%]")
    ax.set_xlim(-0.10, 3.15)
    ax.set_ylim(-2.0, 82.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)

    # (d) eta_RT(tau_hold) at T = 0.15
    ax = axes[1, 1]
    for r in regimes:
        st = REGIME_STYLE[r]
        eta_vals = [100.0 * s3["results"]["0.15"][r][tk]["eta_RT_mean"] for tk in tau_keys]
        ax.plot(taus, eta_vals, marker=st["marker"], ls=st["ls"], lw=2.0, color=st["color"], label=st["label"])
    ax.set_title(r"(d) Sprawność cyklu $\eta_{\mathrm{RT}}(\tau_{\mathrm{hold}})$ przy $k_B T / \omega_0 = 0.15$")
    ax.set_xlabel(r"Czas przechowywania $\tau_{\mathrm{hold}}$")
    ax.set_ylabel(r"$\eta_{\mathrm{RT}}$ [%]")
    ax.set_ylim(-2.0, 82.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    fig.suptitle(r"Etap 3: Front Pareto (Pojemność vs Sprawność) i wyprzedzenie klasycznej baterii 100% ($\tau_{\mathrm{crossover}}$)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = os.path.join(PROJECT_DIR, "r5_pareto_crossover.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    with open(os.path.join(RESULTS_R5_DIR, "stage1_finite_T.json"), "r", encoding="utf-8") as f:
        s1 = json.load(f)
    with open(os.path.join(RESULTS_R5_DIR, "stage2_full_cycle.json"), "r", encoding="utf-8") as f:
        s2 = json.load(f)
    with open(os.path.join(RESULTS_R5_DIR, "stage3_pareto.json"), "r", encoding="utf-8") as f:
        s3 = json.load(f)

    make_fig1_finite_T(s1)
    make_fig2_full_cycle(s2)
    make_fig3_pareto(s3)


if __name__ == "__main__":
    main()
