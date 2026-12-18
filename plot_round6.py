"""
Round 6 visualization generator (Polish labels, high DPI, conservative scientific style):
  - r6_fair_discharge_and_rtn.png (2x2):
      (a) Fair vs local-only discharge W_extracted(tau_hold) at T_ratio=0.15 (50 realizations)
      (b) Round-trip efficiency eta_RT(tau_hold) [%] at T_ratio=0.15
      (c) High charge-noise exchange disorder delta_J in [5%..30%] (gap_only vs full_exchange)
      (d) Non-Markovian RTN hold test (50 trajectories, gamma_rtn in {0.1, 0.5, 2.0})
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_R6_DIR = os.path.join(PROJECT_DIR, "results_r6")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 10.8,
    "axes.labelsize": 9.8,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.titlesize": 12.6,
})


def main() -> None:
    with open(os.path.join(RESULTS_R6_DIR, "task1_fair_discharge.json"), "r", encoding="utf-8") as f:
        t1 = json.load(f)
    with open(os.path.join(RESULTS_R6_DIR, "task2_silicon_realism.json"), "r", encoding="utf-8") as f:
        t2 = json.load(f)

    taus = t1["tau_holds"]
    t_keys = [f"{t:.1f}" for t in taus]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.8))

    # --- (a) Fair vs Local-only W_extracted(tau_hold) at T = 0.15 ---
    ax = axes[0, 0]
    y_afm = [t1["results"]["0.15"]["af_dimer_50"][k]["W_extracted_mean"] for k in t_keys]
    s_afm = [t1["results"]["0.15"]["af_dimer_50"][k]["W_extracted_std"] for k in t_keys]
    y_2q = [t1["results"]["0.15"]["bright_J0_2q"][k]["W_extracted_mean"] for k in t_keys]
    s_2q = [t1["results"]["0.15"]["bright_J0_2q"][k]["W_extracted_std"] for k in t_keys]
    y_loc = [t1["results"]["0.15"]["bright_J0_local"][k]["W_extracted_mean"] for k in t_keys]

    ax.errorbar(taus, y_afm, yerr=s_afm, marker="o", lw=2.2, capsize=3, color="#1f77b4", label=r"AF-Dimer 50% (+$J_{\mathrm{gap}}^*$, 2q)")
    ax.errorbar(taus, y_2q, yerr=s_2q, marker="s", lw=2.0, capsize=3, color="#ff7f0e", ls="-", label="Bright $J=0$ (baza 2q, GRAPE)")
    ax.plot(taus, y_loc, marker="x", lw=1.9, color="#d62728", ls="--", label="Bright $J=0$ (tylko lokalne sxy)")

    pas6 = t1["results"]["0.15"]["dfs_passive_tau6_ref"]
    ax.scatter([6.0], [pas6["W_extracted_mean"]], color="#2ca02c", marker="D", s=65, zorder=5, label=r"DFS pasywny ($\tau=6$)")

    cx_loc = t1["crossovers"]["0.15"]["tau_crossover_local"]
    cx_fair = t1["crossovers"]["0.15"]["tau_crossover_fair"]
    y_cx_loc = float(np.interp(cx_loc, taus, y_afm))
    y_cx_fair = float(np.interp(cx_fair, taus, y_afm))

    ax.scatter([cx_loc], [y_cx_loc], color="#d62728", edgecolor="black", s=85, zorder=6)
    ax.scatter([cx_fair], [y_cx_fair], color="gold", edgecolor="black", s=95, zorder=6)
    ax.annotate(
        rf"$\tau_{{\mathrm{{cross}}}}^{{\mathrm{{lok}}}} = {cx_loc:.2f}$",
        xy=(cx_loc, y_cx_loc), xytext=(2.85, 2.15),
        fontsize=8.2, color="#a50f15",
        bbox=dict(boxstyle="round,pad=0.20", fc="#fff5f5", ec="#d62728", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#a50f15", lw=1.1),
    )
    ax.annotate(
        rf"$\tau_{{\mathrm{{cross}}}}^{{\mathrm{{fair}}}} = {cx_fair:.2f}$" + "\n" + rf"($T=0$: ${t1['crossovers']['0.00']['tau_crossover_fair']:.2f}$)",
        xy=(cx_fair, y_cx_fair), xytext=(cx_fair + 1.6, y_cx_fair + 0.30),
        fontsize=8.3, fontweight="bold", color="#0b3c5d",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fffbe6", ec="#b58900"),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
    )
    ax.set_title(r"(a) Uczciwe rozładowanie $W_{\mathrm{extracted}}(\tau_{\mathrm{hold}})$, $k_B T/\omega_0=0.15$ ($1/f$)")
    ax.set_xlabel(r"Czas przechowywania $\tau_{\mathrm{hold}}$")
    ax.set_ylabel(r"Wyciągnięta praca $W_{\mathrm{extracted}}$")
    ax.set_ylim(-0.15, 3.60)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    # --- (b) Round-trip efficiency eta_RT(tau_hold) at T = 0.15 ---
    ax = axes[0, 1]
    e_afm = [100.0 * t1["results"]["0.15"]["af_dimer_50"][k]["eta_RT_mean"] for k in t_keys]
    e_2q = [100.0 * t1["results"]["0.15"]["bright_J0_2q"][k]["eta_RT_mean"] for k in t_keys]
    e_loc = [100.0 * t1["results"]["0.15"]["bright_J0_local"][k]["eta_RT_mean"] for k in t_keys]

    ax.plot(taus, e_afm, "o-", lw=2.2, color="#1f77b4", label=r"AF-Dimer 50% (+$J_{\mathrm{gap}}^*$, 2q)")
    ax.plot(taus, e_2q, "s-", lw=2.0, color="#ff7f0e", label="Bright $J=0$ (baza 2q, GRAPE)")
    ax.plot(taus, e_loc, "x--", lw=1.9, color="#d62728", label="Bright $J=0$ (tylko lokalne sxy)")
    ax.scatter([6.0], [100.0 * pas6["eta_RT_mean"]], color="#2ca02c", marker="D", s=65, zorder=5, label=r"DFS pasywny ($\tau=6$)")

    ax.annotate(
        rf"$\tau=6$ ($T=0.15$):" + "\n"
        + rf"2q Bright: {e_2q[3]:.1f}% vs lok.: {e_loc[3]:.2f}%" + "\n"
        + rf"($T=0$: {100.0*t1['results']['0.00']['bright_J0_2q']['6.0']['eta_RT_mean']:.1f}% vs {100.0*t1['results']['0.00']['bright_J0_local']['6.0']['eta_RT_mean']:.2f}%)",
        xy=(6.0, e_2q[3]), xytext=(5.6, 20.0),
        fontsize=8.0, color="#333333",
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#cccccc", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
    )
    ax.set_title(r"(b) Sprawność cyklu $\eta_{\mathrm{RT}}(\tau_{\mathrm{hold}})$, $k_B T/\omega_0=0.15$ (50 realizacji)")
    ax.set_xlabel(r"Czas przechowywania $\tau_{\mathrm{hold}}$")
    ax.set_ylabel(r"$\eta_{\mathrm{RT}} = W_{\mathrm{ext,net}} / E_{\mathrm{in,total}}$ [%]")
    ax.set_ylim(-2.5, 81.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.48), frameon=True)

    # --- (c) High charge-noise exchange disorder delta_J sweep ---
    ax = axes[1, 0]
    djs_keys = sorted(t2["high_delta_J"]["gap_only"].keys(), key=float)
    dj_pct = [100.0 * float(k) for k in djs_keys]
    eta_gap = [100.0 * t2["high_delta_J"]["gap_only"][k]["eta_RT_mean"] for k in djs_keys]
    eta_full = [100.0 * t2["high_delta_J"]["full_exchange"][k]["eta_RT_mean"] for k in djs_keys]
    eta_pas = [100.0 * t2["high_delta_J"]["passive_split"][k]["eta_RT_mean"] for k in djs_keys]
    net_full = [t2["high_delta_J"]["full_exchange"][k]["Delta_W_net_cons"] for k in djs_keys]

    ax.plot(dj_pct, eta_gap, "o-", lw=2.2, color="#1f77b4", label=r"AF-Dimer: rozrzut tylko $H_{\mathrm{gap}}$")
    ax.plot(dj_pct, eta_full, "s-", lw=2.2, color="#9467bd", label=r"AF-Dimer: pełna wymiana ($H_{\mathrm{gap}}$ + bramki)")
    ax.plot(dj_pct, eta_pas, "D--", lw=1.9, color="#2ca02c", label="DFS pasywny (ta sama baza bramek)")

    ax2 = ax.twinx()
    ax2.plot(dj_pct, net_full, "^:", lw=1.8, color="#d62728", label=r"$\Delta W_{\mathrm{net,cons}}$ (pełna wymiana)")
    ax2.axhline(0.0, color="#d62728", lw=0.9, ls=":")
    ax2.set_ylabel(r"Zysk netto $\Delta W_{\mathrm{net,cons}}$ vs pasywny", color="#a50f15")
    ax2.tick_params(axis="y", labelcolor="#a50f15")
    ax2.set_ylim(-0.05, 0.58)

    ax.set_title(r"(c) Realizm Si/SiGe: wysoki szum ładunkowy $\delta J$ ($\tau=6$, $r=0.10$)")
    ax.set_xlabel(r"Rozrzut sprzężenia wymiennego $\delta J$ [%]")
    ax.set_ylabel(r"Sprawność pełnego cyklu $\eta_{\mathrm{RT}}$ [%]")
    ax.set_ylim(25.0, 76.0)
    ax.grid(alpha=0.25)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower left", bbox_to_anchor=(0.01, 0.14), frameon=True, fontsize=7.6)
    ax.text(
        29.6, 46.5,
        "Redukcja $\\sigma$ (pełna wymiana):\n5%: 2.97x  |  10%: 2.34x\n15%: 1.72x  |  20%: 1.32x  |  30%: 1.00x",
        ha="right", va="top", fontsize=7.6, color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8f5ff", ec="#9467bd", alpha=0.94),
    )

    # --- (d) Non-Markovian RTN Hold Test (50 trajectories) ---
    ax = axes[1, 1]
    g_keys = sorted(t2["rtn"].keys(), key=float)
    x = np.arange(len(g_keys))
    wb = 0.25
    w_pas = [t2["rtn"][gk]["passive_dfs"]["W_bar"] for gk in g_keys]
    w_dj10 = [t2["rtn"][gk]["af_dimer_dj10"]["W_bar"] for gk in g_keys]
    w_dj20 = [t2["rtn"][gk]["af_dimer_dj20"]["W_bar"] for gk in g_keys]

    b1 = ax.bar(x - wb, w_pas, width=wb, color="#2ca02c", alpha=0.85, label="DFS pasywny ($J=0$)")
    b2 = ax.bar(x, w_dj10, width=wb, color="#1f77b4", alpha=0.88, label=r"AF-Dimer ($\delta J_{\mathrm{RTN}}=10\%$)")
    b3 = ax.bar(x + wb, w_dj20, width=wb, color="#9467bd", alpha=0.88, label=r"AF-Dimer ($\delta J_{\mathrm{RTN}}=20\%$)")

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels([rf"$\gamma_{{\mathrm{{RTN}}}}={g}$" for g in g_keys], fontsize=9.2)
    ax.set_ylim(0.0, 3.42)
    ax.set_ylabel(r"Ergotropia stanu uśrednionego $W(\bar{\rho})$")
    ax.set_title(r"(d) Niemarkowowski RTN (50 trajektorii, $T=0.15$, $\tau=6$, $\gamma_\phi=0$)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.6)

    fig.suptitle(r"Runda 6: Audyt uczciwości rozładowania 2-kubitowego oraz test realizmu Si/SiGe ($\delta J$ i RTN)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = os.path.join(PROJECT_DIR, "r6_fair_discharge_and_rtn.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
