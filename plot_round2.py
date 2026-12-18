"""
Generate Round 2 publication figures:
1. scaling_quantum_advantage.png (2x3: local & collective N=2..5 scaling, entanglement, subradiance)
2. robustness_comparison.png (1x2: 50-realization W_hold distribution, survival curve, robust pulse)
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim import load_experiments_r2

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R2_PATH = os.path.join(PROJECT_DIR, "experiments_round2.csv")
RESULTS_R2_DIR = os.path.join(PROJECT_DIR, "results_r2")
OUT_SCALING = os.path.join(PROJECT_DIR, "scaling_quantum_advantage.png")
OUT_ROBUST = os.path.join(PROJECT_DIR, "robustness_comparison.png")


def plot_scaling_and_collective() -> None:
    with open(os.path.join(RESULTS_R2_DIR, "scaling_summary.json"), "r", encoding="utf-8") as f:
        sc = json.load(f)
    with open(os.path.join(RESULTS_R2_DIR, "collective_summary.json"), "r", encoding="utf-8") as f:
        col = json.load(f)
    long_npz = np.load(os.path.join(RESULTS_R2_DIR, "collective_long_hold_N4.npz"))
    rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}

    Ns = np.array([2, 3, 4, 5], dtype=int)
    Ns_str = [str(n) for n in Ns]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "figure.titlesize": 12.5,
    })

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=180)
    ax1, ax2, ax3 = axes[0, 0], axes[0, 1], axes[0, 2]
    ax4, ax5, ax6 = axes[1, 0], axes[1, 1], axes[1, 2]

    # --- Panel A: Local noise Gamma_P(N), Gamma_W(N) ---
    gp_lmg = [sc["scaling_local"]["lmg_zz"][n]["Gamma_P"] for n in Ns_str]
    gw_lmg = [sc["scaling_local"]["lmg_zz"][n]["Gamma_W"] for n in Ns_str]
    gp_pair = [sc["scaling_local"]["pair_xy"][n]["Gamma_P"] for n in Ns_str]
    gw_pair = [sc["scaling_local"]["pair_xy"][n]["Gamma_W"] for n in Ns_str]

    ax1.axhline(1.0, color="black", ls="--", lw=1.0, alpha=0.65, label="Baseline J=0 ($\\Gamma=1$)")
    ax1.plot(Ns, gp_pair, "o-", color="#c0392b", lw=2.0, label="pair_xy $\\Gamma_P$")
    ax1.plot(Ns, gw_pair, "o--", color="#e67e22", lw=1.8, label="pair_xy $\\Gamma_W$")
    ax1.plot(Ns, gp_lmg, "s-", color="#2980b9", lw=2.0, label="LMG ZZ $\\Gamma_P$")
    ax1.plot(Ns, gw_lmg, "s--", color="#16a085", lw=1.8, label="LMG ZZ $\\Gamma_W$")
    ax1.set_xticks(Ns)
    ax1.set_title("A. Szum lokalny: przewaga $\\Gamma_P, \\Gamma_W$ vs $N$")
    ax1.set_xlabel("Liczba kubitów $N$")
    ax1.set_ylabel("Stosunek do J=0")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="lower left", fontsize=7.4, framealpha=0.92)

    # --- Panel B: Log-log power scaling P_avg(N) & P_peak(N) ---
    fits = sc["fits_local"]
    for key, label, color, mk in [
        ("J0", "J=0", "#7f8c8d", "^"),
        ("lmg_zz", "LMG ZZ", "#2980b9", "s"),
        ("pair_xy", "pair_xy", "#c0392b", "o"),
    ]:
        pa = [sc["scaling_local"][key][n]["P_avg"] for n in Ns_str]
        pp = [sc["scaling_local"][key][n]["P_peak"] for n in Ns_str]
        aa = fits[key]["alpha_avg"]
        ap = fits[key]["alpha_peak"]
        ax2.loglog(Ns, pa, marker=mk, ls="-", color=color, lw=2.0, label=f"{label} $P_{{avg}} \\propto N^{{{aa:.2f}}}$")
        ax2.loglog(Ns, pp, marker=mk, ls=":", color=color, lw=1.6, alpha=0.85, label=f"{label} $P_{{peak}} \\propto N^{{{ap:.2f}}}$")
    ax2.set_xticks(Ns)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_title("B. Skalowanie potęgowe mocy (norma $||V||_{op} \\leq N$)")
    ax2.set_xlabel("Liczba kubitów $N$ (skala log)")
    ax2.set_ylabel("Moc ładowania (skala log)")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.5, framealpha=0.9)

    # --- Panel C: N=4 models W_incoh / W_coh & max_log_neg ---
    model_ids = [
        ("base_J0_local_N4", "J=0"),
        ("A1_ising_zz_chain", "Ising ZZ\nchain"),
        ("A2_xxz_aniso_dyn", "XXZ dyn\n(Δ=0.25)"),
        ("A3_lmg_zz_all2all", "LMG ZZ\nall2all"),
        ("A4_ising_xx_all2all", "Ising XX\nall2all"),
        ("A5_pair_xy_all2all", "pair_xy\nall2all"),
    ]
    present = [(eid, lbl) for eid, lbl in model_ids if eid in rows]
    x_c = np.arange(len(present))
    w_incoh = [float(rows[eid]["W_incoh_end"]) for eid, _ in present]
    w_coh = [float(rows[eid]["W_coh_end"]) for eid, _ in present]
    max_en = [float(rows[eid]["max_log_neg"]) for eid, _ in present]

    ax3.bar(x_c - 0.15, w_incoh, width=0.45, color="#3498db", label="$W_{incoh}$ (end)")
    ax3.bar(x_c - 0.15, w_coh, width=0.45, bottom=w_incoh, color="#f39c12", label="$W_{coh}$ (end)")
    ax3_r = ax3.twinx()
    ax3_r.plot(x_c + 0.18, max_en, "D-", color="#8e44ad", lw=1.8, ms=6, label="max $E_{\\mathcal{N}}$")
    ax3.set_xticks(x_c)
    ax3.set_xticklabels([lbl for _, lbl in present], fontsize=7.8)
    ax3.set_title("C. Dekompozycja Francicy ($N=4$) i splątanie")
    ax3.set_ylabel("Ergotropia końcowa $W_{end}$")
    ax3_r.set_ylabel("Log. negatywność $E_{\\mathcal{N}}$", color="#8e44ad")
    ax3.grid(True, axis="y", alpha=0.28)
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.6, framealpha=0.92)

    # --- Panel D: Collective noise Gamma_P, Gamma_W ---
    gp_cf = [col["pair_fast"][n]["Gamma_P"] for n in Ns_str]
    gw_cf = [col["pair_fast"][n]["Gamma_W"] for n in Ns_str]
    gp_cs = [col["subrad"][n]["Gamma_P"] for n in Ns_str]
    gw_cs = [col["subrad"][n]["Gamma_W"] for n in Ns_str]

    ax4.axhline(1.0, color="black", ls="--", lw=1.0, alpha=0.65, label="Baseline J=0 kol.")
    ax4.plot(Ns, gp_cf, "o-", color="#c0392b", lw=2.0, label="pair_fast $\\Gamma_P$")
    ax4.plot(Ns, gw_cf, "o--", color="#e67e22", lw=1.8, label="pair_fast $\\Gamma_W$")
    ax4.plot(Ns, gp_cs, "^-", color="#27ae60", lw=2.0, label="subrad DFS $\\Gamma_P$")
    ax4.plot(Ns, gw_cs, "^--", color="#2ecc71", lw=1.8, label="subrad DFS $\\Gamma_W$")
    ax4.set_xticks(Ns)
    ax4.set_title("D. Szum kolektywny ($J_-, J_z$): $\\Gamma_P, \\Gamma_W$ vs $N$")
    ax4.set_xlabel("Liczba kubitów $N$")
    ax4.set_ylabel("Stosunek do J=0 (szum kolektywny)")
    ax4.grid(True, alpha=0.28)
    ax4.legend(loc="best", framealpha=0.9)

    # --- Panel E: Collective N=4 long holding up to tau_hold = 6.0 ---
    ax5.plot(long_npz["t_b4"], long_npz["W_b4"], "--", color="#7f8c8d", lw=1.8, label="J=0 kol. (superradiant)")
    ax5.plot(long_npz["t_f4"], long_npz["W_f4"], "-", color="#c0392b", lw=1.8, label="pair_fast (symetryczny)")
    ax5.plot(long_npz["t_s4"], long_npz["W_s4"], "-", color="#27ae60", lw=1.8, label="subrad (cel tau=2.0)")
    if "t_d4" in long_npz.files:
        ax5.plot(long_npz["t_d4"], long_npz["W_d4"], "-", color="#8e44ad", lw=2.2, label="DFS long (cel tau=6.0)")
    ax5.axvline(float(long_npz["T_s4"]), color="#27ae60", ls=":", alpha=0.5)
    ax5.set_title("E. Szum kolektywny $N=4$: długie przechowywanie ($\\tau_{hold}=6.0$)")
    ax5.set_xlabel("Czas $t$")
    ax5.set_ylabel("Ergotropia $W(t)$")
    ax5.grid(True, alpha=0.28)
    ax5.legend(loc="upper right", framealpha=0.92)

    # --- Panel F: Dark-state indicator <J+J->/N & max_EN under collective noise ---
    dr_j0 = [float(rows[f"base_J0_col_N{n}"]["dark_rate_end"]) for n in Ns_str]
    dr_cf = [col["pair_fast"][n]["dark_rate_end"] for n in Ns_str]
    dr_cs = [col["subrad"][n]["dark_rate_end"] for n in Ns_str]
    en_cs = [col["subrad"][n]["max_log_neg"] for n in Ns_str]

    ax6.plot(Ns, dr_j0, "s--", color="#7f8c8d", lw=1.8, label="J=0 $\\langle J_+J_-\\rangle/N$")
    ax6.plot(Ns, dr_cf, "o-", color="#c0392b", lw=1.8, label="pair_fast $\\langle J_+J_-\\rangle/N$")
    ax6.plot(Ns, dr_cs, "^-", color="#27ae60", lw=2.0, label="subrad $\\langle J_+J_-\\rangle/N$")
    ax6_r = ax6.twinx()
    ax6_r.plot(Ns, en_cs, "D:", color="#8e44ad", lw=1.8, label="subrad max $E_{\\mathcal{N}}$")
    ax6.set_xticks(Ns)
    ax6.set_title("F. Wskaźnik ciemnego stanu $\\langle J_+J_-\\rangle/N$ i splątanie")
    ax6.set_xlabel("Liczba kubitów $N$")
    ax6.set_ylabel("$\\langle J_+J_-\\rangle / N$ (0 = stan ciemny)")
    ax6_r.set_ylabel("max $E_{\\mathcal{N}}$", color="#8e44ad")
    ax6.grid(True, alpha=0.28)
    h1, l1 = ax6.get_legend_handles_labels()
    h2, l2 = ax6_r.get_legend_handles_labels()
    ax6.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.4, framealpha=0.92)

    fig.suptitle(
        "Runda 2 — Ścieżka A: Skalowanie wielociałowe ($N=2..5$) i stany subradiantne przy ścisłej normie $||V(t)||_{op} \\leq N$",
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_SCALING, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT_SCALING}")


def plot_robustness() -> None:
    with open(os.path.join(RESULTS_R2_DIR, "robustness_50.json"), "r", encoding="utf-8") as f:
        r50 = json.load(f)

    order = [
        ("base_J0_local_N4", "Baseline\nJ=0 (sxy)", "#7f8c8d"),
        ("R1_11a_unprotected", "Runda 1\n11a (niezab.)", "#2980b9"),
        ("A5_pair_xy_unprotected", "Ścieżka A\npair_xy (niezab.)", "#e67e22"),
        ("B1_robust_J0_sxy", "B1 Robust\nJ=0 (sxy)", "#27ae60"),
        ("B2_robust_pair_xy", "B2 Robust\npair_xy", "#c0392b"),
    ]
    present = [(k, lbl, col) for k, lbl, col in order if k in r50]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=180)

    # Panel A: Boxplot + jittered points
    data = [r50[k]["W_hold_all"] for k, _, _ in present]
    bp = ax1.boxplot(
        data,
        patch_artist=True,
        widths=0.52,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 6},
    )
    rng = np.random.default_rng(7)
    for idx, (patch, (k, _, col)) in enumerate(zip(bp["boxes"], present), start=1):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.5)
        y_pts = np.asarray(r50[k]["W_hold_all"], dtype=float)
        x_pts = rng.normal(idx, 0.07, size=len(y_pts))
        ax1.scatter(x_pts, y_pts, color=col, s=18, alpha=0.75, zorder=4)
        st = r50[k]
        ax1.text(
            idx,
            st["W_hold_min"] - 0.11,
            f"μ={st['W_hold_mean']:.2f}\nσ={st['W_hold_std']:.2f}\nmin={st['W_hold_min']:.2f}",
            ha="center", va="top", fontsize=7.6, color="#2c3e50",
        )

    ax1.set_xticks(range(1, len(present) + 1))
    ax1.set_xticklabels([lbl for _, lbl, _ in present], fontsize=8.8)
    min_y = min(r50[k]["W_hold_min"] for k, _, _ in present)
    max_y = max(max(r50[k]["W_hold_all"]) for k, _, _ in present)
    ax1.set_ylim(min_y - 0.45, max_y + 0.25)
    ax1.set_title("A. Rozkład $W_{hold}$ na 50 losowych realizacjach zaburzonego sprzętu")
    ax1.set_ylabel("Ergotropia po przechowywaniu $W_{hold}$")
    ax1.grid(True, axis="y", alpha=0.28)

    # Panel B: Empirical Survival Curve P(W_hold >= w) + best robust pulse inset
    for k, lbl, col in present:
        vals = np.sort(np.asarray(r50[k]["W_hold_all"], dtype=float))
        surv = 1.0 - np.arange(len(vals)) / float(len(vals))
        lbl_clean = lbl.replace("\n", " ")
        ax2.step(vals, 100.0 * surv, where="post", color=col, lw=2.0, label=f"{lbl_clean} (min={vals[0]:.2f})")

    ax2.set_title("B. Krzywa przeżycia $P(W_{hold} \\geq w)$ na 50 testach sprzętu")
    ax2.set_xlabel("Próg ergotropii $w$")
    ax2.set_ylabel("Odsetek realizacji spełniających $W_{hold} \\geq w$ [%]")
    ax2.set_ylim(-3, 105)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="lower left", fontsize=8.2, framealpha=0.92)

    # Inset showing best robust protocol pulse
    best_rob_key = max(["B1_robust_J0_sxy", "B2_robust_pair_xy"], key=lambda k: r50[k]["robust_score"])
    npz_path = os.path.join(RESULTS_R2_DIR, f"{best_rob_key}.npz")
    if os.path.exists(npz_path):
        d_rob = np.load(npz_path)
        ax_in = ax2.inset_axes([0.60, 0.61, 0.37, 0.34])
        t_c = d_rob["t_charge"]
        for ch_name in [f for f in d_rob.files if f.startswith("ch_")]:
            ax_in.plot(t_c, d_rob[ch_name], lw=1.2, label=ch_name.replace("ch_", ""))
        ax_in.set_title(f"Impuls {best_rob_key}", fontsize=7.8)
        ax_in.tick_params(labelsize=7)
        ax_in.grid(True, alpha=0.25)
        ax_in.legend(loc="upper right", fontsize=6.5, ncol=2)

    fig.suptitle(
        "Runda 2 — Ścieżka B: Odporność na rozrzut sprzętu ($\\delta\\omega_i \\in \\pm 5\\%, \\delta A \\in \\pm 5\\%, \\delta J \\in \\pm 10\\%$)",
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_ROBUST, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT_ROBUST}")


if __name__ == "__main__":
    plot_scaling_and_collective()
    plot_robustness()
