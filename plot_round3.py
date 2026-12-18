"""
Generate Round 3 publication figures:
1. phase_diagram_robustness.png (Exp 1: 2D Gamma_P_rob & Gamma_W_rob heatmaps with Gamma=1 contours)
2. leaky_dfs_stabilization.png (Exp 2: W_hold vs local leak ratio + thermodynamic cost-benefit audit)
3. dicke_battery_scaling.png (Exp 3: N=2..6 scaling alpha±err, Gamma_P vs sqrt(N), retention/entropy, Fock convergence)
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_R3_DIR = os.path.join(PROJECT_DIR, "results_r3")


def plot_exp1_phase_diagram() -> None:
    with open(os.path.join(RESULTS_R3_DIR, "exp1_phase_diagram.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    dj = np.array(d["delta_J_grid"], dtype=float) * 100.0
    g1 = np.array(d["gamma1_grid"], dtype=float)
    M_P = np.array(d["mat_Gamma_P_rob"], dtype=float)
    M_W = np.array(d["mat_Gamma_W_rob"], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=180)
    X, Y = np.meshgrid(np.arange(len(dj)), np.arange(len(g1)))

    for ax, M, title, cbar_lbl in [
        (ax1, M_P, "A. Przewaga odpornej mocy ładowania $\\Gamma_{P,rob}$ (pair_xy / J=0)", "$\\Gamma_{P,rob}$"),
        (ax2, M_W, "B. Przewaga odpornej retencji $\\Gamma_{W,rob}$ (pair_xy / J=0)", "$\\Gamma_{W,rob}$"),
    ]:
        vmin = min(0.75, float(np.min(M)) - 0.03)
        vmax = max(1.30, float(np.max(M)) + 0.03)
        norm = matplotlib.colors.TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
        im = ax.imshow(M, origin="lower", aspect="auto", cmap="RdBu_r", norm=norm)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_lbl)

        # Break-even contour Gamma = 1.0
        if float(np.min(M)) < 1.0 < float(np.max(M)):
            cs = ax.contour(X, Y, M, levels=[1.0], colors=["black"], linewidths=[2.4], linestyles=["--"])
            ax.clabel(cs, fmt="$\\Gamma=1.0$", inline=True, fontsize=9)

        for yi in range(len(g1)):
            for xi in range(len(dj)):
                val = M[yi, xi]
                txt_col = "white" if abs(val - 1.0) > 0.22 else "black"
                ax.text(xi, yi, f"{val:.3f}", ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")

        ax.set_xticks(np.arange(len(dj)))
        ax.set_xticklabels([f"{v:.0f}%" for v in dj])
        ax.set_yticks(np.arange(len(g1)))
        ax.set_yticklabels([f"{v:.2f}" for v in g1])
        ax.set_xlabel("Rozrzut sprzężeń $\\delta J$ [%] (przy $\\delta\\omega \\in \\pm 5\\%, \\delta A \\in \\pm 5\\%$)")
        ax.set_ylabel("Relaksacja $\\gamma_1$ ($\\gamma_\\phi = 3\\gamma_1$)")
        ax.set_title(title)

    fig.suptitle(
        "Runda 3 — Eksperyment 1: Mapa fazowa przetrwania przewagi kwantowej ($N=4$, ścisła norma $||V||_{op} \\leq 4$, 25 testów)",
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(PROJECT_DIR, "phase_diagram_robustness.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp2_leaky_dfs() -> None:
    with open(os.path.join(RESULTS_R3_DIR, "exp2_leaky_dfs.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    ratios = d["leak_ratios"]
    r_keys = [f"{r:.2f}" for r in ratios]
    res = d["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8), dpi=180)

    styles = [
        ("bright_J0_passive", "Bright J=0 (pasywny hold)", "#7f8c8d", "--", "s"),
        ("dfs_passive", "DFS pasywny (koszt = 0)", "#2c3e50", "-.", "o"),
        ("dfs_dd_cpmg2", "DFS + CPMG-2 ($|u|\\leq 1$)", "#2980b9", "-", "^"),
        ("dfs_dd_xy3", "DFS + XY3 ($|u|\\leq 1$)", "#16a085", "-", "v"),
        ("dfs_dd_xy4_hiamp", "DFS + XY4 ($|u|\\leq 2$, 2x amp)", "#8e44ad", ":", "D"),
        ("dfs_active_cont_sxy", "DFS + ciągły spin-lock ($|u|\\leq 1$)", "#c0392b", "-", "o"),
        ("dfs_active_heis_gap", "DFS + przerwa Heisenberga ($E_{inj}=0$)", "#e67e22", "-", "*"),
    ]
    for key, lbl, col, ls, mk in styles:
        y = [res[rk][key]["W_hold_mean"] for rk in r_keys]
        yerr = [res[rk][key]["W_hold_std"] for rk in r_keys]
        ax1.errorbar(ratios, y, yerr=yerr, label=lbl, color=col, ls=ls, marker=mk, lw=2.0, capsize=3, ms=6)

    ax1.set_title("A. Retencja $W_{hold}(\\tau=6.0)$ w funkcji lokalnego przecieku ($\\delta\\omega \\in \\pm 3\\%$)")
    ax1.set_xlabel("Stosunek szumu lokalnego do kolektywnego $r = \\gamma_{loc} / \\gamma_{col}$")
    ax1.set_ylabel("Średnia ergotropia $W_{hold}(\\tau=6.0)$")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # Panel B: Thermodynamic Cost-Benefit Audit at r = 0.00 and r = 0.10
    audit_keys = [
        ("dfs_dd_cpmg2", "CPMG-2\n($|u|\\leq 1$)"),
        ("dfs_dd_xy3", "XY3\n($|u|\\leq 1$)"),
        ("dfs_dd_xy4_hiamp", "XY4\n($|u|\\leq 2$)"),
        ("dfs_active_cont_sxy", "Spin-lock\n($|u|\\leq 1$)"),
        ("dfs_active_heis_gap", "Heisenberg\n($E_{inj}=0$)"),
    ]
    x = np.arange(len(audit_keys))
    dw_00 = [res["0.00"][k]["gain_vs_passive"] for k, _ in audit_keys]
    einj_00 = [res["0.00"][k]["E_injected_mean"] for k, _ in audit_keys]
    dw_10 = [res["0.10"][k]["gain_vs_passive"] for k, _ in audit_keys]
    einj_10 = [res["0.10"][k]["E_injected_mean"] for k, _ in audit_keys]
    flu_00 = [res["0.00"][k]["ctrl_fluence_mean"] for k, _ in audit_keys]

    w = 0.19
    ax2.bar(x - 1.5 * w, dw_00, width=w, color="#1e8449", label="$\\Delta W_{hold}$ ($r=0.0$)")
    ax2.bar(x - 0.5 * w, einj_00, width=w, color="#c0392b", label="$E_{inj}$ ($r=0.0$)")
    ax2.bar(x + 0.5 * w, dw_10, width=w, color="#58d68d", label="$\\Delta W_{hold}$ ($r=0.10$)")
    ax2.bar(x + 1.5 * w, einj_10, width=w, color="#f1948a", label="$E_{inj}$ ($r=0.10$)")
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_ylim(0.0, 1.08)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, flu_00, "D--", color="#34495e", lw=1.8, ms=6, label="Fluencja $\\int ||V_{hold}||_{op} dt$")
    ax2_r.set_ylabel("Fluencja sterowania $\\mathcal{A}_{hold}$", color="#34495e")
    ax2_r.set_ylim(10.0, 33.0)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in audit_keys], fontsize=8.3)
    ax2.set_ylabel("Zysk ergotropii $\\Delta W_{hold}$ / Energia $E_{inj}$")
    ax2.set_title("B. Bilans termodynamiczny: $\\Delta W_{hold}$ vs wstrzyknięte $E_{inj}$")
    ax2.grid(True, axis="y", alpha=0.28)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=7.5, framealpha=0.95)

    fig.suptitle(
        "Runda 3 — Eksperyment 2: Uszczelnianie przeciekającego DFS ($N=4, \\tau_{hold}=6.0$, szum hybrydowy + rozstrojenie $\\pm 3\\%$)",
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(PROJECT_DIR, "leaky_dfs_stabilization.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp3_dicke() -> None:
    with open(os.path.join(RESULTS_R3_DIR, "exp3_dicke.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    regs = d["regimes"]
    fits = d["fits"]
    Ns = [2, 3, 4, 5, 6]
    Ns_loc = [2, 3, 4]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0), dpi=180)
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: Log-log power scaling P_avg(N) with alpha ± err
    series = [
        ("parallel_jc", Ns, "Równoległy JC ($N \\times |g,1\\rangle$)", "#7f8c8d", "--", "^"),
        ("tc_kac_opt", Ns, "Kac TC ($g_0/\\sqrt{N}$, opt.)", "#2980b9", "-", "s"),
        ("tc_g0_static", Ns, "Kolektywny TC ($g_0$, statyczny)", "#e67e22", ":", "v"),
        ("tc_g0_opt", Ns, "Kolektywny TC ($g_0$, opt. $\\delta_c$)", "#c0392b", "-", "o"),
        ("dicke_g0_opt", Ns, "Pełny Dicke ($g_0$, opt. $\\delta_c$)", "#8e44ad", "-.", "D"),
        ("tc_g0_local", Ns_loc, "TC $g_0$ — szum lokalny ($2^N$)", "#27ae60", "--", "*"),
    ]
    for key, ns, lbl, col, ls, mk in series:
        pa = [regs[key][str(n)]["P_avg"] for n in ns]
        al = fits[key]["avg"]["alpha"]
        err = fits[key]["avg"]["alpha_err"]
        ax1.loglog(ns, pa, color=col, ls=ls, marker=mk, lw=2.0, ms=6, label=f"{lbl}: $\\alpha={al:.2f}\\pm{err:.2f}$")

    ax1.set_xticks(Ns)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_title("A. Skalowanie mocy $P_{avg}(N) \\propto N^\\alpha$ (1 foton/kubit, $\\kappa=0.05$)")
    ax1.set_xlabel("Liczba kubitów $N$ (skala log)")
    ax1.set_ylabel("Średnia moc ładowania $P_{avg}$ (skala log)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # Panel B: Gamma_P(N) vs sqrt(N) reference
    ax2.plot(Ns, [np.sqrt(n) for n in Ns], "k:", lw=1.4, label="Teoretyczne skalowanie $\\sqrt{N}$")
    ax2.axhline(1.0, color="black", ls="--", lw=1.0, alpha=0.6, label="Równoległy baseline ($\\Gamma_P=1$)")
    for key, ns, lbl, col, ls, mk in series[1:]:
        gp = [regs[key][str(n)]["Gamma_P"] for n in ns]
        ax2.plot(ns, gp, color=col, ls=ls, marker=mk, lw=2.0, ms=6, label=lbl)
    ax2.set_xticks(Ns)
    ax2.set_title("B. Przewaga kolektywna $\\Gamma_P(N) = P_{avg}(N) / P_{parallel}(N)$")
    ax2.set_xlabel("Liczba kubitów $N$")
    ax2.set_ylabel("Współczynnik przewagi $\\Gamma_P(N)$")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # Panel C: Retention after decoupling & Cavity-Battery entanglement S(rho_B)
    for key, lbl, col, mk in [
        ("tc_g0_opt", "TC $g_0$ retencja", "#c0392b", "o"),
        ("dicke_g0_opt", "Dicke $g_0$ retencja", "#8e44ad", "D"),
        ("tc_kac_opt", "Kac TC retencja", "#2980b9", "s"),
    ]:
        ret = [regs[key][str(n)]["retention"] for n in Ns]
        ax3.plot(Ns, ret, color=col, marker=mk, lw=2.0, label=lbl)
    ax3.axhline(regs["parallel_jc"]["2"]["retention"], color="#7f8c8d", ls="--", lw=1.3, label="Równoległy JC retencja")

    ax3_r = ax3.twinx()
    s_tc = [regs["tc_g0_opt"][str(n)]["ent_cav_bat"] for n in Ns]
    s_dk = [regs["dicke_g0_opt"][str(n)]["ent_cav_bat"] for n in Ns]
    ax3_r.plot(Ns, s_tc, "o:", color="#e67e22", lw=1.6, label="TC $S(\\rho_B)$ [bity]")
    ax3_r.plot(Ns, s_dk, "D:", color="#16a085", lw=1.6, label="Dicke $S(\\rho_B)$ [bity]")
    ax3_r.set_ylabel("Entropia splątania $S(\\rho_B)$ przy rozsprzęgnięciu [bity]", color="#16a085")

    ax3.set_xticks(Ns)
    ax3.set_ylim(0.425, 0.695)
    ax3_r.set_ylim(0.88, 2.75)
    ax3.set_title("C. Retencja po rozsprzęgnięciu ($\\tau_{hold}=2$) i splątanie z wnęką")
    ax3.set_xlabel("Liczba kubitów $N$")
    ax3.set_ylabel("Retencja $W_{hold} / W_{end}$")
    ax3.grid(True, alpha=0.28)
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="lower center", ncol=2, fontsize=7.4, framealpha=0.95)

    # Panel D: Fock convergence curve at N=6 Full Dicke
    fs = d["fock_sweep_N6"]
    nfs = [p["n_fock"] for p in fs]
    errs = [max(p["rel_err"], 1e-8) for p in fs]
    tails = [max(p["tail_pop"], 1e-12) for p in fs]
    ax4.semilogy(nfs, errs, "o-", color="#c0392b", lw=2.0, label="Błąd względny $W_{end}$ vs $N_{fock}^{ref}$")
    ax4.semilogy(nfs, tails, "s--", color="#2980b9", lw=2.0, label="Populacja ogona $\\mathrm{Tr}(|N_{fock}-1\\rangle\\langle N_{fock}-1|\\rho)$")
    ax4.axhline(0.005, color="#c0392b", ls=":", lw=1.2, label="Próg zbieżności 0.5%")
    ax4.axhline(1e-4, color="#2980b9", ls=":", lw=1.2, label="Próg ogona $10^{-4}$")
    ax4.set_title("D. Walidacja obcięcia przestrzeni Focka (Pełny Dicke, $N=6, g_0=0.5$)")
    ax4.set_xlabel("Wymiar obciętej przestrzeni Focka $N_{fock}$")
    ax4.set_ylabel("Błąd względny / Populacja ogona (skala log)")
    ax4.grid(True, which="both", alpha=0.25)
    ax4.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "Runda 3 — Eksperyment 3: Otwarta Bateria Dickego / Tavis-Cummingsa ($N=2..6, \\kappa=0.05, \\gamma_1=0.06, \\gamma_\\phi=0.18$)",
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(PROJECT_DIR, "dicke_battery_scaling.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_exp1_phase_diagram()
    plot_exp2_leaky_dfs()
    plot_exp3_dicke()
