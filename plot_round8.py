"""
Generate the three Round 8 figures (Polish labels, sober scientific style, 200 dpi):
  1. r8_analytic_purcell_resonance.png — Analytic Purcell & dressed 3L non-Hermitian theory vs QuTiP
  2. r8_battery_to_load_ergotropy.png  — Physical Battery -> Cavity -> Load (Scheme A vs Scheme B)
  3. r8_scaling_frequency_crowding.png — Multi-dimer scaling M=2,3,4 (N=4,6,8) & frequency crowding
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
R8_DIR = os.path.join(PROJECT_DIR, "results_r8")

plt.rcParams.update({
    "font.size": 9.3,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.3,
    "legend.fontsize": 7.9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
})

C_BLUE = "#1f6fb2"
C_RED = "#c0392b"
C_GRN = "#1b7837"
C_ORG = "#d95f02"
C_PUR = "#8e44ad"
C_GRY = "#5d6d7e"


def plot_stage1() -> None:
    with open(os.path.join(R8_DIR, "stage1_purcell_theory.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6), constrained_layout=True)

    # (a) Weak coupling (g0=0.10) vs Strong coupling (g0=0.30) at kappa=0.20, dg=10%
    ax = axes[0, 0]
    w = d["local_scans"]["weak_g010_k20_dg10"]
    s = d["local_scans"]["g030_k20_dg10"]
    ax.plot(s["dcs"], s["gam_asym"], "o", color=C_BLUE, markersize=4.0, label="QuTiP $g_0=0.30$ (asympt.)")
    ax.plot(s["dcs"], s["E3"], "-", color=C_BLUE, lw=1.9, label=f"3L nieherm. ($R^2={s['fit']['r2_e3']:.2f}$)")
    ax.plot(s["dcs"], s["P2"], "--", color=C_RED, lw=1.5, alpha=0.85, label="2L Purcell (baza $-4J_{\\mathrm{gap}}$)")
    ax.plot(w["dcs"], w["gam_asym"], "s", color=C_GRN, markersize=3.5, label="QuTiP $g_0=0.10$ (słabe)")
    ax.plot(w["dcs"], w["P2"], ":", color=C_GRN, lw=1.6, label=f"2L Purcell $g_0=0.10$ ($R^2={w['fit']['r2_p2']:.2f}$)")
    ax.axvline(-1.0, color=C_RED, ls=":", lw=1.0, alpha=0.7)
    ax.axvline(s["Delta_c_star_polariton"], color=C_BLUE, ls=":", lw=1.1, alpha=0.8)
    ax.annotate("Przesunięcie\npolaritonowe\n$-1.00 \\rightarrow -0.82$",
                xy=(-0.82, 0.048), xytext=(-0.45, 0.042),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
                fontsize=7.4, color=C_BLUE, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_BLUE, alpha=0.9))
    ax.set_title("(a) Tempo przecieku $|S,0\\rangle$ vs $\\Delta_c$ ($\\kappa=0.20, \\delta g=10\\%$)")
    ax.set_xlabel("Odstrojenie wnęki $\\Delta_c = \\omega_c - \\omega_0$")
    ax.set_ylabel("Tempo zaniku $\\Gamma(\\Delta_c)$")
    ax.set_xlim(-1.6, 0.4)
    ax.set_ylim(-0.002, 0.062)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.93)

    # (b) Strong coupling low-kappa (g0=0.30, kappa=0.05, dg=15%): Lorentzian breakdown vs 3L exact survival
    ax = axes[0, 1]
    sc = d["local_scans"]["g030_k05_dg15"]
    ax.plot(sc["dcs"], sc["pS_6"], "o", color=C_BLUE, markersize=4.0, label="QuTiP $P_S(\\tau=6.0)$")
    ax.plot(sc["dcs"], sc["pS_3L"], "-", color=C_ORG, lw=1.9, label=f"3L $H_{{\\mathrm{{eff}}}}^{{(3)}}$ (RMSE$={sc['fit']['rmse_pS3']:.1e}$)")
    pS_p2 = np.exp(-6.0 * np.asarray(sc["P2"]))
    pS_e2 = np.exp(-6.0 * np.asarray(sc["E2"]))
    ax.plot(sc["dcs"], pS_p2, "--", color=C_RED, lw=1.4, label="2L Purcell $\\exp(-\\Gamma_{\\mathrm{P2}}\\tau)$")
    ax.plot(sc["dcs"], pS_e2, ":", color=C_GRY, lw=1.5, label="2L nieherm. $\\exp(-\\Gamma_{\\mathrm{E2}}\\tau)$")
    ax.axhline(0.95, color="black", ls=":", lw=0.9, label="Próg 95% retencji")
    ax.set_title("(b) Przeżycie singletu $P_S(\\tau=6.0)$ ($g_0=0.30, \\kappa=0.05, \\delta g=15\\%$)")
    ax.set_xlabel("Odstrojenie wnęki $\\Delta_c$")
    ax.set_ylabel("Fidelność singletu $P_S(\\tau=6.0)$")
    ax.set_xlim(-1.6, 0.4)
    ax.set_ylim(0.10, 1.03)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.93)

    # (c) Global Full-Secular KMS vs Local ME across Delta_c at T=0.15, dg=10%
    ax = axes[1, 0]
    gk = d["global_kms_scan"]["0.15"]
    ax.plot(gk["dcs"], gk["W_glo"], "-o", color=C_GRN, lw=2.0, markersize=4.5, label="Global KMS ($T=0.15$)")
    ax.plot(gk["dcs"], gk["W_loc"], "--s", color=C_ORG, lw=1.7, markersize=4.0, label="Local ME ($T=0.15$)")
    ax.axvline(-0.82, color=C_RED, ls=":", lw=1.3)
    ax.axvspan(-1.15, -0.50, color=C_RED, alpha=0.08, label="Strefa unikania ($\\Delta_c^* = -0.82$)")
    ax.annotate("Minimum Global KMS:\n$\\Delta_c=-0.82$, $W=0.22$",
                xy=(-0.82, 0.222), xytext=(-0.25, 0.35),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
                fontsize=7.6, color=C_RED, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_RED, alpha=0.9))
    ax.set_title("(c) Global Full-Secular KMS vs Local ME ($g_0=0.30, \\kappa=0.20, \\delta g=10\\%$)")
    ax.set_xlabel("Odstrojenie wnęki $\\Delta_c$")
    ax.set_ylabel("Ergotropia $W_{\\mathrm{hold}}(\\tau=6.0)$")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(0.05, 2.15)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.93)

    # (d) Keep-out half-width Delta_safe vs delta_g
    ax = axes[1, 1]
    dgs = [2, 5, 10, 15]
    for kap, col, mk in [(0.20, C_BLUE, "o"), (0.05, C_ORG, "s")]:
        rows = [r for r in d["keepout_table"] if abs(r["kappa"] - kap) < 1e-6]
        rows.sort(key=lambda r: r["dg"])
        ax.plot(dgs, [r["Delta_safe_2L"] for r in rows], f"--{mk}", color=col, alpha=0.72, lw=1.5, label=f"2L Lorentz ($\\kappa={kap:.2f}$)")
        ax.plot(dgs, [r["Delta_safe_3L_halfwidth"] for r in rows], f"-{mk}", color=col, lw=2.0, label=f"3L dokładny ($\\kappa={kap:.2f}$)")
    ax.set_title("(d) Półszerokość strefy zakazanej $\\Delta_{\\mathrm{safe}}$ ($P_S(\\tau=6.0) \\geq 0.95$)")
    ax.set_xlabel("Asymetria sprzężenia $\\delta g$ [%]")
    ax.set_ylabel("Półszerokość okna $\\Delta_{\\mathrm{safe}}$")
    ax.set_xticks(dgs)
    ax.set_ylim(-0.02, 0.68)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.93)

    fig.suptitle("Runda 8, Etap 1: Analityczna teoria zakazanego rezonansu Purcella ($J_{\\mathrm{gap}}=0.25, \\Delta_{\\mathrm{gap}}=1.0$)", fontsize=11.3, fontweight="bold")
    out = os.path.join(PROJECT_DIR, "r8_analytic_purcell_resonance.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_stage2() -> None:
    with open(os.path.join(R8_DIR, "stage2_battery_to_load.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6), constrained_layout=True)

    # (a) N=2 time traces: Scheme A vs Scheme B
    ax = axes[0, 0]
    a02 = d["scheme_A_ideal_N2"]["0.02"]["trace"]
    a05 = d["scheme_A_ideal_N2"]["0.05"]["trace"]
    b30 = d["scheme_B_sweep_N2"]["3.0"]["trace"]
    ax.plot(a02["t"], a02["p_e"][0], "-", color=C_GRN, lw=2.1, label="Schemat A ($\\kappa=0.02$): max 0.974")
    ax.plot(a05["t"], a05["p_e"][0], "--", color=C_BLUE, lw=1.9, label="Schemat A ($\\kappa=0.05$): max 0.938")
    ax.plot(b30["t"], b30["p_e"][0], "-.", color=C_RED, lw=1.8, label="Schemat B ($\\kappa_B=0.20, \\kappa_L/\\kappa_B=3$): 0.405")
    ax.axhline(0.50, color="black", ls=":", lw=1.1, label="Próg pasywności ($p_e = 0.50$)")
    ax.set_title("(a) $N=2$: populacja stanu wzbudzonego odbiornika $p_e(t)$")
    ax.set_xlabel("Czas po spuście $t$ (jedn. $\\omega_0^{-1}$)")
    ax.set_ylabel("Populacja $p_e(L)$")
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right", fontsize=7.5, frameon=True, framealpha=0.93)

    # (b) Scheme B sweep: kappa_L / kappa_B (kB=0.20 vs overdamped kB=1.20)
    ax = axes[0, 1]
    rs = sorted(float(k) for k in d["scheme_B_sweep_N2"].keys())
    pe_20 = [d["scheme_B_sweep_N2"][f"{r:.1f}"]["p_e_max"] for r in rs]
    rs_od = sorted(float(k) for k in d["scheme_B_overdamped_N2"].keys())
    pe_od = [d["scheme_B_overdamped_N2"][f"{r:.1f}"]["p_e_max"] for r in rs_od]
    ax.plot(rs, pe_20, "-o", color=C_RED, lw=2.0, label="$\\kappa_B = 0.20$ (oscylacyjne: $W_L = 0$)")
    ax.plot(rs_od, pe_od, "-s", color=C_PUR, lw=2.0, label="$\\kappa_B = 1.20$ (przetłum.: max $0.691$)")
    ax.axhline(0.50, color="black", ls=":", lw=1.1, label="Próg pasywności ($p_e = 0.50$)")
    ax.axhline(4.0 * np.exp(-2.0), color=C_GRY, ls="--", lw=1.0, label="Limit wykładniczy $4e^{-2}=0.541$")
    ax.set_title("(b) Schemat B (kaskadowy): $p_{e,\\max}$ vs $\\kappa_L / \\kappa_B$")
    ax.set_xlabel("Stosunek sprzężeń wyjścia odbiornika $\\kappa_L / \\kappa_B$")
    ax.set_ylabel("Maksymalna populacja $p_{e,\\max}(L)$")
    ax.set_ylim(0.15, 0.78)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.93)

    # (c) N=4 ideal sequential Battery -> Load trace (Scheme A, kappa=0.02)
    ax = axes[1, 0]
    t4 = d["scheme_A_ideal_N4"]["0.02"]["trace"]
    ax.plot(t4["t"], t4["p_e"][0], "-", color=C_BLUE, lw=2.0, label="Odbiornik $L_1$ ($p_{e,1}$)")
    ax.plot(t4["t"], t4["p_e"][1], "-", color=C_GRN, lw=2.0, label="Odbiornik $L_2$ ($p_{e,2}$)")
    ax.plot(t4["t"], np.asarray(t4["W_load"]) / 4.0, "--", color=C_ORG, lw=1.8, label="$W_{\\mathrm{load}} / 4.0$ (max 94.9%)")
    ax.plot(t4["t"], np.asarray(t4["E_cav"]) / 2.0, ":", color=C_PUR, lw=1.5, label="$E_{\\mathrm{cav}} / 2.0$ (szyna)")
    ax.set_title("(c) $N=4$ idealnie: sekwencyjny transfer Schematu A ($\\kappa=0.02$)")
    ax.set_xlabel("Czas transferu $t$ (jedn. $\\omega_0^{-1}$)")
    ax.set_ylabel("Populacja / znormalizowana ergotropia")
    ax.set_ylim(-0.02, 1.06)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.94)

    # (d) Realistic N=4 post-hold end-to-end efficiency comparison
    ax = axes[1, 1]
    ra02 = d["scheme_A_real_N4"]["0.02"]
    ra05 = d["scheme_A_real_N4"]["0.05"]
    ref = d["references"]
    labels = [
        "Schemat A\n($\\kappa=0.02$,\nnetto)",
        "Schemat A\n($\\kappa=0.05$,\nnetto)",
        "Schemat B\n(kaskad.\nstat.)",
        "R7 emisja\n($W_{\\mathrm{cav}}\\approx 0$)",
        "R6 bezp.\n(2-kubit)",
    ]
    vals = [
        100.0 * ra02["eta_end2end_cons_mean"],
        100.0 * ra05["eta_end2end_cons_mean"],
        100.0 * (d["scheme_B_real_N4"]["W_load_peak_mean"] / 3.627),
        100.0 * ref["R7_emit_seq_eta"],
        100.0 * ref["R6_direct_2q_eta_RT"],
    ]
    errs = [100.0 * ra02["eta_end2end_cons_std"], 100.0 * ra05["eta_end2end_cons_std"], 0.0, 0.0, 0.0]
    cols = [C_GRN, C_BLUE, C_RED, C_ORG, C_GRY]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, yerr=errs, width=0.58, color=cols, alpha=0.88, capsize=4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_title("(d) $N=4$ post-hold ($T=0.15$): sprawność end-to-end $\\eta$ [%]")
    ax.set_ylabel("Sprawność $\\eta$ [%] (wzgl. $W_{\\mathrm{charge}}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 80)

    fig.suptitle("Runda 8, Etap 2: Transfer użytecznej ergotropii do fizycznego odbiornika (Battery $\\rightarrow$ Cavity $\\rightarrow$ Load)", fontsize=11.3, fontweight="bold")
    out = os.path.join(PROJECT_DIR, "r8_battery_to_load_ergotropy.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_stage3() -> None:
    with open(os.path.join(R8_DIR, "stage3_multidimer_scaling.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    Ms = d["M_list"]
    bws = d["bw_list"]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6), constrained_layout=True)

    # (a) Ideal extraction fraction vs M
    ax = axes[0, 0]
    y_sim = [100.0 * d["ideal"]["simultaneous"][str(m)]["eta_emit"] for m in Ms]
    y_th = [100.0 * (1.0 - d["ideal"]["simultaneous"][str(m)]["f_trapped_theory"]) for m in Ms]
    y_nd = [100.0 * d["ideal"]["sequential_nodetune"][str(m)]["eta_emit"] for m in Ms]
    y_sq = [100.0 * d["ideal"]["sequential_crowded"][str(m)]["25"]["eta_emit"] for m in Ms]
    ax.plot(Ms, y_sq, "-o", color=C_GRN, lw=2.1, label="Sekw. + odstr. ($\\Delta_{\\max}/g_0=25$)")
    ax.plot(Ms, y_nd, "--^", color=C_ORG, lw=1.9, label="Sekw. bez odstrojenia (reabsorpcja)")
    ax.plot(Ms, y_sim, "s", color=C_PUR, markersize=7.0, label="Jednocześnie (num.)")
    ax.plot(Ms, y_th, ":", color=C_PUR, lw=1.8, label="Teoria Clebscha-Gordana ($1 - f_{\\mathrm{trap}}$)")
    ax.set_title("(a) Skalowanie idealne: sprawność ekstrakcji vs liczba dimerów $M$")
    ax.set_xlabel("Liczba dimerów $M$ ($N = 2M$ kubitów)")
    ax.set_ylabel("Wyemitowana frakcja energii [%]")
    ax.set_xticks(Ms)
    ax.set_xticklabels([f"$M={m}$\n($N={2*m}$)" for m in Ms])
    ax.set_ylim(45, 98)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.93)

    # (b) Extraction efficiency vs bandwidth budget Delta_max / g0
    ax = axes[0, 1]
    for m, col, mk in [(2, C_BLUE, "o"), (3, C_GRN, "s"), (4, C_RED, "^")]:
        ys = [100.0 * d["ideal"]["sequential_crowded"][str(m)][f"{bw:.0f}"]["eta_emit"] for bw in bws]
        ax.plot(bws, ys, f"-{mk}", color=col, lw=2.0, label=f"$M={m}$ ($N={2*m}$)")
    ax.set_title("(b) Wpływ tłoku częstotliwościowego $\\Delta_{\\max}/g_0$ (idealnie)")
    ax.set_xlabel("Budżet pasma odstrojenia $\\Delta_{\\max} / g_0$")
    ax.set_ylabel("Wyemitowana frakcja energii [%]")
    ax.set_xticks(bws)
    ax.set_ylim(78, 94)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.93)

    # (c) 2D heatmap (M x Delta_max/g0)
    ax = axes[1, 0]
    mat = np.array([[100.0 * d["ideal"]["sequential_crowded"][str(m)][f"{bw:.0f}"]["eta_emit"] for bw in bws] for m in Ms])
    im = ax.imshow(mat, aspect="auto", cmap="YlGn", vmin=78, vmax=93)
    ax.grid(False)
    ax.set_xticks(range(len(bws)))
    ax.set_xticklabels([f"{int(b)}" for b in bws])
    ax.set_yticks(range(len(Ms)))
    ax.set_yticklabels([f"M={m} (N={2*m})" for m in Ms])
    ax.set_xlabel("Budżet pasma $\\Delta_{\\max} / g_0$")
    ax.set_title("(c) Mapa sprawności idealnej $\\eta_{\\mathrm{emit}}(M, \\Delta_{\\max}/g_0)$ [%]")
    for i in range(len(Ms)):
        for j in range(len(bws)):
            ax.text(j, i, f"{mat[i, j]:.1f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#111111")
    plt.colorbar(im, ax=ax, shrink=0.9, label="[%]")

    # (d) Realistic noisy scaling vs M with 60% threshold
    ax = axes[1, 1]
    bw_n = d["bw_noisy"]
    for bw, col, mk in zip(bw_n, [C_ORG, C_BLUE, C_GRN], ["^", "s", "o"]):
        bk = f"{bw:.0f}"
        ys = [100.0 * d["noisy"][str(m)][bk]["eta_emit_mean"] for m in Ms]
        es = [100.0 * d["noisy"][str(m)][bk]["eta_emit_std"] for m in Ms]
        yn = [100.0 * d["noisy"][str(m)][bk]["eta_net_mean"] for m in Ms]
        ax.errorbar(Ms, ys, yerr=es, fmt=f"-{mk}", color=col, lw=1.9, capsize=3.5, label=f"$\\eta_{{\\mathrm{{emit}}}}$, $\\Delta_{{\\max}}/g_0={int(bw)}$")
        if bw in (10.0, 25.0):
            ax.plot(Ms, yn, f"--{mk}", color=col, lw=1.4, alpha=0.80, markersize=4.5, label=f"$\\eta_{{\\mathrm{{net}}}}$, $\\Delta_{{\\max}}/g_0={int(bw)}$")
    ax.axhline(60.0, color=C_RED, ls="--", lw=1.3, label="Próg pojemności 60%")
    ax.set_title("(d) Ekstrakcja z szumem ($\\delta\\omega\\pm 3\\%, \\delta g\\pm 5\\%, T_1/T_2$)")
    ax.set_xlabel("Liczba dimerów $M$ ($N = 2M$)")
    ax.set_ylabel("Sprawność ekstrakcji [%]")
    ax.set_xticks(Ms)
    ax.set_xticklabels([f"$M={m}$\n($N={2*m}$)" for m in Ms])
    ax.set_ylim(44, 78)
    ax.legend(loc="lower left", ncol=2, fontsize=6.9, frameon=True, framealpha=0.94)

    fig.suptitle("Runda 8, Etap 3: Skalowanie wielodimerowe $M=2,3,4$ ($N=4,6,8$) i limit tłoku częstotliwościowego", fontsize=11.3, fontweight="bold")
    out = os.path.join(PROJECT_DIR, "r8_scaling_frequency_crowding.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_stage1()
    plot_stage2()
    plot_stage3()
