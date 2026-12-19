"""
Generate the three Round 7 figures (Polish labels, sober scientific style, 200 dpi):
  1. r7_cavity_qed_asymmetry.png   — Explicit Cavity-Dimer QED, delta_g asymmetry, Delta_c resonance & N=4 verification
  2. r7_jointly_robust_control.png  — R6 vs R7 jointly-robust full_exchange control across delta_J = 5%..30%
  3. r7_cavity_extraction.png       — Zero-work phase trigger & cavity-mediated extraction (N=2, N=4 ideal & realistic)
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
R7_DIR = os.path.join(PROJECT_DIR, "results_r7")

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
})

C_PAS = "#6c757d"
C_AFM = "#1f6fb2"
C_LOC = "#d95f02"
C_GLO = "#1b7837"
C_R6 = "#c0392b"
C_R7 = "#1f6fb2"
C_R7P = "#7b8a8b"
C_SEQ = "#1b7837"
C_NOD = "#e67e22"
C_SIM = "#8e44ad"


def plot_stage1() -> None:
    with open(os.path.join(R7_DIR, "stage1_cavity_qed.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), constrained_layout=True)
    dgs = [0, 2, 5, 10, 15]
    dks = ["0.00", "0.02", "0.05", "0.10", "0.15"]

    # (a) N=2 W_hold vs delta_g at T=0.15
    ax = axes[0, 0]
    p_loc = [d["part1a_N2_dg"]["local"]["0.15"][k]["passive"]["W_hold_mean"] for k in dks]
    a_loc = [d["part1a_N2_dg"]["local"]["0.15"][k]["af_dimer"]["W_hold_mean"] for k in dks]
    p_glo = [d["part1a_N2_dg"]["global_full_secular"]["0.15"][k]["passive"]["W_hold_mean"] for k in dks]
    a_glo = [d["part1a_N2_dg"]["global_full_secular"]["0.15"][k]["af_dimer"]["W_hold_mean"] for k in dks]
    p_glo_s = [d["part1a_N2_dg"]["global_full_secular"]["0.15"][k]["passive"]["W_hold_std"] for k in dks]
    a_glo_s = [d["part1a_N2_dg"]["global_full_secular"]["0.15"][k]["af_dimer"]["W_hold_std"] for k in dks]

    ax.errorbar(dgs, a_glo, yerr=a_glo_s, fmt="-o", color=C_GLO, lw=2.0, capsize=3, label="Global KMS: $+J_{\\mathrm{gap}}$")
    ax.errorbar(dgs, p_glo, yerr=p_glo_s, fmt="--s", color=C_GLO, alpha=0.65, lw=1.6, capsize=3, label="Global KMS: pasywny ($J=0$)")
    ax.plot(dgs, a_loc, "-^", color=C_LOC, lw=1.8, label="Local ME: $+J_{\\mathrm{gap}}$")
    ax.plot(dgs, p_loc, "--v", color=C_LOC, alpha=0.65, lw=1.5, label="Local ME: pasywny ($J=0$)")
    ax.set_title("(a) $N=2$ + wnęka: $W_{\\mathrm{hold}}$ vs asymetria $\\delta g$ ($k_B T/\\omega_0 = 0.15$)")
    ax.set_xlabel("Asymetria sprzężenia kubit-wnęka $\\delta g$ [%]")
    ax.set_ylabel("Ergotropia po przechowaniu $W_{\\mathrm{hold}}$")
    ax.set_xticks(dgs)
    ax.set_ylim(0.95, 2.02)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.38), frameon=True, framealpha=0.94)

    # (b) Delta_W_net,cons vs delta_g (T=0 vs T=0.15)
    ax = axes[0, 1]
    n_g0 = [d["part1a_N2_dg"]["global_full_secular"]["0.00"][k]["af_dimer"]["Delta_W_net_cons"] for k in dks]
    n_g15 = [d["part1a_N2_dg"]["global_full_secular"]["0.15"][k]["af_dimer"]["Delta_W_net_cons"] for k in dks]
    n_l0 = [d["part1a_N2_dg"]["local"]["0.00"][k]["af_dimer"]["Delta_W_net_cons"] for k in dks]
    n_l15 = [d["part1a_N2_dg"]["local"]["0.15"][k]["af_dimer"]["Delta_W_net_cons"] for k in dks]

    ax.plot(dgs, n_g15, "-o", color=C_GLO, lw=2.1, label="Global KMS, $T=0.15$")
    ax.plot(dgs, n_g0, "--s", color=C_GLO, alpha=0.75, lw=1.8, label="Global KMS, $T=0.00$")
    ax.plot(dgs, n_l15, "-^", color=C_LOC, lw=1.8, label="Local ME, $T=0.15$")
    ax.plot(dgs, n_l0, "--v", color=C_LOC, alpha=0.65, lw=1.4, label="Local ME, $T=0.00$")
    ax.axhline(0.0, color="black", lw=0.9, ls=":")
    ax.set_title("(b) Konserwatywny zysk netto $\\Delta W_{\\mathrm{net,cons}}$ vs $\\delta g$ ($\\Delta_c = 0$)")
    ax.set_xlabel("Asymetria sprzężenia $\\delta g$ [%]")
    ax.set_ylabel("$\\Delta W_{\\mathrm{net,cons}}$")
    ax.set_xticks(dgs)
    ax.set_ylim(-0.04, 0.80)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.38), frameon=True, framealpha=0.94)

    # (c) Cavity detuning sweep Delta_c at dg=10%
    ax = axes[1, 0]
    dcs = [-1.0, -0.5, 0.0, 0.5, 1.0]
    dcks = ["-1.0", "-0.5", "+0.0", "+0.5", "+1.0"]
    nl_10 = [d["part1b_N2_detuning"]["local"]["0.10"][k]["af_dimer"]["Delta_W_net_cons"] for k in dcks]
    nl_15 = [d["part1b_N2_detuning"]["local"]["0.15"][k]["af_dimer"]["Delta_W_net_cons"] for k in dcks]
    ng_10 = [d["part1b_N2_detuning"]["global_full_secular"]["0.10"][k]["af_dimer"]["Delta_W_net_cons"] for k in dcks]
    ng_15 = [d["part1b_N2_detuning"]["global_full_secular"]["0.15"][k]["af_dimer"]["Delta_W_net_cons"] for k in dcks]

    ax.axvline(-1.0, color=C_R6, ls=":", lw=1.5, alpha=0.85)
    ax.annotate("Rezonans Purcella\n$\\Delta_c = -4J_{\\mathrm{gap}} = -1.0$",
                xy=(-1.0, 0.355), xytext=(-0.82, 0.80),
                arrowprops=dict(arrowstyle="->", color=C_R6, lw=1.1),
                fontsize=7.8, color=C_R6,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_R6, alpha=0.85))
    ax.plot(dcs, ng_10, "-o", color=C_GLO, lw=2.0, label="Global KMS ($\\delta g = 10\\%$)")
    ax.plot(dcs, ng_15, "--s", color=C_GLO, alpha=0.72, lw=1.7, label="Global KMS ($\\delta g = 15\\%$)")
    ax.plot(dcs, nl_10, "-^", color=C_LOC, lw=1.8, label="Local ME ($\\delta g = 10\\%$)")
    ax.plot(dcs, nl_15, "--v", color=C_LOC, alpha=0.72, lw=1.5, label="Local ME ($\\delta g = 15\\%$)")
    ax.axhline(0.0, color="black", lw=0.9, ls=":")
    ax.set_title("(c) Sweep odstrojenia wnęki $\\Delta_c = \\omega_c - \\omega_0$ ($T=0.15$)")
    ax.set_xlabel("Odstrojenie wnęki $\\Delta_c$")
    ax.set_ylabel("$\\Delta W_{\\mathrm{net,cons}}$")
    ax.set_xticks(dcs)
    ax.set_ylim(-0.12, 1.28)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # (d) N=4 + cavity verification
    ax = axes[1, 1]
    dgs4 = [0, 5, 10, 15]
    dks4 = ["0.00", "0.05", "0.10", "0.15"]
    x4 = np.arange(len(dgs4))
    w = 0.28
    g4_net = [d["part1c_N4_verify"]["global_unified"][k]["af_dimer"]["Delta_W_net_cons"] for k in dks4]
    l4_net = [d["part1c_N4_verify"]["local"][k]["af_dimer"]["Delta_W_net_cons"] for k in dks4]
    g4_sig = [d["part1c_N4_verify"]["global_unified"][k]["af_dimer"]["sigma_reduction"] for k in dks4]
    l4_sig = [d["part1c_N4_verify"]["local"][k]["af_dimer"]["sigma_reduction"] for k in dks4]

    b1 = ax.bar(x4 - w / 2, g4_net, width=w, color=C_GLO, alpha=0.88, label="Global unified ($N_f=4$, $n=3$)")
    b2 = ax.bar(x4 + w / 2, l4_net, width=w, color=C_LOC, alpha=0.88, label="Local ME ($N_f=5$, $n=10$)")
    ax.set_title("(d) Weryfikacja $N=4$ + wnęka ($T=0.15$, $\\Delta_c=0$, $J_{\\mathrm{gap}}=0.25$)")
    ax.set_xlabel("Asymetria sprzężenia $\\delta g$ [%]")
    ax.set_ylabel("$\\Delta W_{\\mathrm{net,cons}}$")
    ax.set_xticks(x4)
    ax.set_xticklabels([f"{v}%" for v in dgs4])
    ax.set_ylim(0.0, 0.36)
    for rect, s in zip(b1, g4_sig):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.008, f"{s:.1f}x", ha="center", va="bottom", fontsize=7.3, color=C_GLO)
    for rect, s in zip(b2, l4_sig):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.008, f"{s:.1f}x", ha="center", va="bottom", fontsize=7.3, color=C_LOC)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle("Runda 7, Etap 1: Jawny model Cavity-Dimer QED i asymetria sprzężeń $\\delta g$ ($g_0=0.30, \\kappa=0.20, \\tau_{\\mathrm{hold}}=6.0$)", fontsize=11.5, fontweight="bold")
    out_path = os.path.join(PROJECT_DIR, "r7_cavity_qed_asymmetry.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_stage2() -> None:
    with open(os.path.join(R7_DIR, "stage2_jointly_robust.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    djs = [int(round(100 * v)) for v in d["dj_grid"]]
    dks = [f"{v:.2f}" for v in d["dj_grid"]]
    res = d["results"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.5), constrained_layout=True)

    # (a) eta_RT vs delta_J
    ax = axes[0, 0]
    for key, lbl, col, ls, mk in [
        ("r6_afm", "R6 AF-Dimer (tylko $\\delta\\omega$)", C_R6, "--", "s"),
        ("r7_afm", "R7 AF-Dimer (podwójnie odp.)", C_R7, "-", "o"),
        ("r6_pas", "R6 Passive DFS", "#95a5a6", ":", "^"),
        ("r7_pas", "R7 Passive DFS (podwójnie odp.)", "#566573", "-.", "v"),
    ]:
        ys = [100.0 * res[key][k]["eta_RT_mean"] for k in dks]
        ax.plot(djs, ys, ls=ls, marker=mk, color=col, lw=1.9, markersize=5.5, label=lbl)
    ax.set_title("(a) Sprawność cyklu $\\eta_{\\mathrm{RT}}$ w funkcji szumu wymiany $\\delta J$")
    ax.set_xlabel("Rozrzut sprzężeń $\\delta J$ [%] (50 realizacji, $\\delta\\omega \\pm 3\\%$)")
    ax.set_ylabel("Sprawność cyklu $\\eta_{\\mathrm{RT}}$ [%]")
    ax.set_xticks(djs)
    ax.set_ylim(34, 72)
    ax.legend(loc="lower left", ncol=2, fontsize=7.4, frameon=True, framealpha=0.94)

    # (b) std(W_extracted) vs delta_J
    ax = axes[0, 1]
    for key, lbl, col, ls, mk in [
        ("r6_afm", "R6 AF-Dimer", C_R6, "--", "s"),
        ("r7_afm", "R7 AF-Dimer (podwójnie odp.)", C_R7, "-", "o"),
        ("r6_pas", "R6 Passive DFS", "#95a5a6", ":", "^"),
        ("r7_pas", "R7 Passive DFS (spadek $\\eta_{\\mathrm{RT}}$)", "#566573", "-.", "v"),
    ]:
        ys = [res[key][k]["W_extracted_std"] for k in dks]
        ax.plot(djs, ys, ls=ls, marker=mk, color=col, lw=1.9, markersize=5.5, label=lbl)
    ax.set_title("(b) Rozrzut pracy wyjściowej $\\sigma(W_{\\mathrm{ext}})$ vs $\\delta J$")
    ax.set_xlabel("Rozrzut sprzężeń $\\delta J$ [%]")
    ax.set_ylabel("Odchylenie standardowe $\\sigma(W_{\\mathrm{ext}})$")
    ax.set_xticks(djs)
    ax.set_ylim(0.01, 0.215)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # (c) sigma_reduction vs delta_J with 2.0x line and delta_J_crit markers
    ax = axes[1, 0]
    s_r6 = [res["r6_afm"][k]["sigma_reduction"] for k in dks]
    s_r7_m = [res["r7_afm"][k]["sigma_reduction"] for k in dks]
    s_r7_p = [res["r7_afm"][k]["sigma_reduction_vs_r6_pas"] for k in dks]
    ax.plot(djs, s_r6, "--s", color=C_R6, lw=1.9, label="R6 AF / R6 Passive")
    ax.plot(djs, s_r7_p, "-o", color=C_R7, lw=2.1, label="R7 AF / R6 Passive")
    ax.plot(djs, s_r7_m, "-.^", color="#566573", lw=1.7, label="R7 AF / R7 Passive")
    ax.axhline(2.0, color="black", ls=":", lw=1.2, label="Próg $2.0\\times$")
    c6 = d["delta_J_crit_2x"]["r6"]
    c7 = d["delta_J_crit_2x"]["r7_vs_r6_pas"]
    if c6 is not None:
        ax.axvline(c6, color=C_R6, ls=":", lw=1.2, alpha=0.8)
        ax.text(c6 - 0.3, 2.75, f"R6:\n{c6:.1f}%", ha="right", fontsize=7.8, color=C_R6)
    if c7 is not None:
        ax.axvline(c7, color=C_R7, ls=":", lw=1.2, alpha=0.8)
        ax.text(c7 + 0.35, 2.75, f"R7 vs R6p:\n{c7:.1f}%", ha="left", fontsize=7.8, color=C_R7)
    ax.set_title("(c) Redukcja wariancji $\\sigma_{\\mathrm{red}}$ i granica $\\delta J_{\\mathrm{crit}}(2.0\\times)$")
    ax.set_xlabel("Rozrzut sprzężeń $\\delta J$ [%]")
    ax.set_ylabel("Redukcja rozrzutu $\\sigma_{\\mathrm{pas}} / \\sigma_{\\mathrm{AF}}$")
    ax.set_xticks(djs)
    ax.set_ylim(0.5, 3.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    # (d) Gate-time & mean-work trade-off
    ax = axes[1, 1]
    meta = d["pulses_meta"]
    cats = ["Ładowanie\n$T_{\\mathrm{charge}}$", "Rozładowanie AF\n$T_{\\mathrm{dis}}$", "Łącznie\n$T_{\\mathrm{gates}}$"]
    t_r6 = [meta["R6_T_charge"], meta["R6_T_dis_afm"], meta["R6_T_charge"] + meta["R6_T_dis_afm"]]
    t_r7 = [meta["R7_charge"]["T"], meta["R7_dis_afm"]["T"], meta["R7_charge"]["T"] + meta["R7_dis_afm"]["T"]]
    x = np.arange(len(cats))
    w = 0.33
    br6 = ax.bar(x - w / 2, t_r6, width=w, color=C_R6, alpha=0.85, label="R6 (odp. na $\\delta\\omega$)")
    br7 = ax.bar(x + w / 2, t_r7, width=w, color=C_R7, alpha=0.88, label="R7 (podwójnie odp.)")
    for r in br6:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.12, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=8.0, color=C_R6)
    for r in br7:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.12, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=8.0, color=C_R7)
    ax.set_title("(d) Koszt czasowy bramek 2-kubitowych ($\\Vert V\\Vert_{\\mathrm{op}} \\leq 4.0$)")
    ax.set_ylabel("Czas trwania bramki (jedn. $\\omega_0^{-1}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 10.4)
    note = (
        "Kompromis przy $\\delta J = 30\\%$:\n"
        f"$W_{{\\mathrm{{ext}}}}$: {res['r6_afm']['0.30']['W_extracted_mean']:.3f} (R6) $\\rightarrow$ {res['r7_afm']['0.30']['W_extracted_mean']:.3f} (R7)\n"
        f"$\\sigma$: {res['r6_afm']['0.30']['W_extracted_std']:.3f} (R6) $\\rightarrow$ {res['r7_afm']['0.30']['W_extracted_std']:.3f} (R7, $-39\\%$)"
    )
    ax.text(0.03, 0.59, note, transform=ax.transAxes, fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.33", fc="white", ec="#cccccc", alpha=0.94))
    ax.legend(loc="upper left", frameon=True, framealpha=0.94)

    fig.suptitle("Runda 7, Etap 2: Podwójnie odporne sterowanie (full_exchange, $N=4$, $k_BT/\\omega_0=0.15$, szum $1/f$)", fontsize=11.5, fontweight="bold")
    out_path = os.path.join(PROJECT_DIR, "r7_jointly_robust_control.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_stage3() -> None:
    with open(os.path.join(R7_DIR, "stage3_cavity_extraction.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.5), constrained_layout=True)

    # (a) N=2 vacuum Rabi swap time trace (kappa=0.05 & 0.20)
    ax = axes[0, 0]
    tr05 = d["part3a_N2_ideal"]["0.05"]
    tr20 = d["part3a_N2_ideal"]["0.20"]
    ax.plot(tr20["trace_t"], tr20["trace_E_B"], "-", color=C_PAS, lw=1.7, label="$E_B(t)$ ($\\kappa=0.20$)")
    ax.plot(tr20["trace_t"], tr20["trace_emit_cum"], "-", color=C_SEQ, lw=2.0, label="$E_{\\mathrm{emit}}(t)$ ($\\kappa=0.20$: 89.8%)")
    ax.plot(tr05["trace_t"], tr05["trace_W_cav"], "--", color=C_AFM, lw=1.9, label="$W_{\\mathrm{cav}}(t)$ ($\\kappa=0.05$: max 1.65)")
    ax.plot(tr05["trace_t"], tr05["trace_E_cav"], ":", color=C_SIM, lw=1.6, label="$E_{\\mathrm{cav}}(t)$ ($\\kappa=0.05$: max 1.83)")
    ax.set_title("(a) $N=2$: spust fazowy ($W_{\\mathrm{trig}}=0$) i wymiana Rabiego ($g_0=0.30$)")
    ax.set_xlabel("Czas po spuście $t$ (jedn. $\\omega_0^{-1}$)")
    ax.set_ylabel("Energia / Ergotropia")
    ax.set_xlim(0, 30)
    ax.set_ylim(-0.05, 2.38)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=7.3)

    # (b) N=4 ideal Simultaneous vs Sequential-nodetune vs Sequential
    ax = axes[0, 1]
    p3b = d["part3b_N4_ideal"]
    for key, lbl, col, ls in [
        ("sequential", "Sekwencyjnie + odstrojenie D1 (94.4%)", C_SEQ, "-"),
        ("sequential_nodetune", "Sekwencyjnie bez odstrojenia (72.1%)", C_NOD, "--"),
        ("simultaneous", "Jednocześnie $|T_0\\rangle|T_0\\rangle$ (62.0%)", C_SIM, "-."),
    ]:
        ax.plot(p3b[key]["trace_t"], p3b[key]["trace_emit_cum"], ls=ls, color=col, lw=2.1, label=lbl)
    ax.axhline(4.0, color="black", ls=":", lw=0.9, label="Energia początkowa $E_B(0)=4.0$")
    ax.axhline(8.0 / 3.0, color=C_SIM, ls=":", lw=0.9, alpha=0.65)
    ax.text(1.4, 2.77, "$2/3$ limit (pułapka $J=0$)", fontsize=7.8, color=C_SIM)
    ax.set_title("(b) $N=4$ idealnie ($\\kappa=0.20$): skumulowana emisja $E_{\\mathrm{emit}}(t)$")
    ax.set_xlabel("Czas $t$ (jedn. $\\omega_0^{-1}$)")
    ax.set_ylabel("Wyemitowana energia $E_{\\mathrm{emit}}(t)$")
    ax.set_xlim(0, 52)
    ax.set_ylim(0, 4.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)

    # (c) N=4 realistic post-hold E_emit vs R6 direct 2-qubit discharge
    ax = axes[1, 0]
    p3c = d["part3c_N4_realistic"]
    r6ref = d["r6_direct_2q_ref"]
    labels = ["Jednocz.\n(wnęka)", "Sekw.\n(bez odstr.)", "Sekw.\n(+ odstr.)", "R6 bezp.\n(2-kubit)"]
    vals = [
        p3c["simultaneous"]["E_emit_mean"],
        p3c["sequential_nodetune"]["E_emit_mean"],
        p3c["sequential"]["E_emit_mean"],
        r6ref["W_extracted"],
    ]
    errs = [
        p3c["simultaneous"]["E_emit_std"],
        p3c["sequential_nodetune"]["E_emit_std"],
        p3c["sequential"]["E_emit_std"],
        0.0,
    ]
    cols = [C_SIM, C_NOD, C_SEQ, C_R6]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, yerr=errs, width=0.58, color=cols, alpha=0.88, capsize=4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_title("(c) $N=4$ post-hold ($T=0.15$, 15 real., $\\delta\\omega\\pm 3\\%,\\delta g\\pm 5\\%$)")
    ax.set_ylabel("Wyemitowana energia $E_{\\mathrm{emit}}$ / praca $W_{\\mathrm{ext}}$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 2.90)
    ax.text(0.03, 0.87, "Uwaga: $E_{\\mathrm{emit,coh}} \\leq 3\\times 10^{-4}$ (emisja Focka)", transform=ax.transAxes,
            fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))

    # (d) eta_RT comparison (%)
    ax = axes[1, 1]
    etas = [
        100.0 * p3c["simultaneous"]["eta_RT_emit_mean"],
        100.0 * p3c["sequential_nodetune"]["eta_RT_emit_mean"],
        100.0 * p3c["sequential"]["eta_RT_emit_mean"],
        100.0 * r6ref["eta_RT"],
    ]
    eta_errs = [
        100.0 * p3c["simultaneous"]["eta_RT_emit_std"],
        100.0 * p3c["sequential_nodetune"]["eta_RT_emit_std"],
        100.0 * p3c["sequential"]["eta_RT_emit_std"],
        0.0,
    ]
    bars = ax.bar(x, etas, yerr=eta_errs, width=0.58, color=cols, alpha=0.88, capsize=4)
    for b, v in zip(bars, etas):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_title("(d) Porównanie sprawności $\\eta_{\\mathrm{RT}}$ (emisja vs R6 2-kubit)")
    ax.set_ylabel("Sprawność $\\eta_{\\mathrm{RT}}$ [%]")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 80)

    fig.suptitle("Runda 7, Etap 3: Bezpracowy spust fazowy i ekstrakcja energii przez rezonator", fontsize=11.5, fontweight="bold")
    out_path = os.path.join(PROJECT_DIR, "r7_cavity_extraction.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_stage1()
    plot_stage2()
    plot_stage3()
