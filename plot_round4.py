"""
Generate Round 4 publication figures (all Polish labels/titles, strict \\leq / \\geq mathtext):
  1. r4_switching_and_me_audit.png (Audits 1 & 2: switching work, ramps, Local vs Global ME, 2nd Law)
  2. r4_gap_imperfections.png (Audit 3: XXZ anisotropy, bond disorder, cross-talk, combined stress test)
  3. r4_scaling_topologies.png (Audit 4: N=2,4,6 scaling of Delta_W_net/N and sigma reduction across topologies)
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_R4_DIR = os.path.join(PROJECT_DIR, "results_r4")


def plot_audits_1_and_2() -> None:
    with open(os.path.join(RESULTS_R4_DIR, "audit1_switching.json"), "r", encoding="utf-8") as f:
        d1 = json.load(f)
    with open(os.path.join(RESULTS_R4_DIR, "audit2_me.json"), "r", encoding="utf-8") as f:
        d2 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=180)
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: Audit 1 — Autopsy of Round 3 (-J) vs AFM (+J) net gain with W_ext
    ratios = d1["leak_ratios"]
    r_keys = [f"{r:.2f}" for r in ratios]

    y_r3 = [d1["r3_autopsy"][rk]["Delta_W_net"] for rk in r_keys]
    ax1.plot(ratios, y_r3, "X--", color="#c0392b", lw=2.2, ms=7, label="Autopsja R3 (ferro $J\\approx -0.66$, z $W_{ext}$)")

    styles_j = [
        ("0.10", "#2980b9", "^", "AFM $J_{gap}=0.10$ ($\\Delta W_{net,cons}$)"),
        ("0.25", "#27ae60", "o", "AFM $J_{gap}=0.25$ ($\\Delta W_{net,cons}$)"),
        ("0.50", "#8e44ad", "s", "AFM $J_{gap}=0.50$ ($\\Delta W_{net,cons}$)"),
    ]
    for jk, col, mk, lbl in styles_j:
        y_cons = [d1["afm_quench_grid"][rk][jk]["Delta_W_net_cons"] for rk in r_keys]
        ax1.plot(ratios, y_cons, marker=mk, ls="-", color=col, lw=2.1, ms=6, label=lbl)

    y_rev_025 = [d1["afm_quench_grid"][rk]["0.25"]["Delta_W_net"] for rk in r_keys]
    ax1.plot(ratios, y_rev_025, "o:", color="#27ae60", lw=1.7, ms=5, alpha=0.8, label="AFM $J_{gap}=0.25$ (odwracalny $\\Delta W_{net}$)")
    ax1.axhline(0.0, color="black", lw=1.0, ls="-")
    ax1.set_title("A. Audyt 1: Bilans netto z pracą przełączania (autopsja R3 vs $+J_{gap}$)")
    ax1.set_xlabel("Przeciek lokalny $r = \\gamma_{loc}/\\gamma_{col}$")
    ax1.set_ylabel("Zysk netto $\\Delta W_{net}$ lub $\\Delta W_{net,cons}$")
    ax1.set_ylim(-1.60, 0.80)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="lower left", fontsize=7.8, framealpha=0.95)

    # Panel B: Audit 1 — Ramp smoothness vs Quench at J_gap=0.25
    ramps = [0.0] + d1["ramp_grid"]
    r_sel = [("0.00", "#2c3e50", "o", "$r=0.00$"), ("0.05", "#2980b9", "^", "$r=0.05$"),
             ("0.10", "#27ae60", "s", "$r=0.10$"), ("0.20", "#e67e22", "D", "$r=0.20$"),
             ("0.50", "#c0392b", "v", "$r=0.50$")]
    for rk, col, mk, lbl in r_sel:
        y_cons = [d1["afm_quench_grid"][rk]["0.25"]["Delta_W_net_cons"]] + [
            d1["ramp_sweep_J025"][rk][f"{tr:.2f}"]["Delta_W_net_cons"] for tr in d1["ramp_grid"]
        ]
        y_rev = [d1["afm_quench_grid"][rk]["0.25"]["Delta_W_net"]] + [
            d1["ramp_sweep_J025"][rk][f"{tr:.2f}"]["Delta_W_net"] for tr in d1["ramp_grid"]
        ]
        ax2.plot(ramps, y_cons, marker=mk, ls="-", color=col, lw=2.0, ms=6, label=f"{lbl}: $\\Delta W_{{net,cons}}$")
        if rk in ("0.10", "0.50"):
            ax2.plot(ramps, y_rev, marker=mk, ls="--", color=col, lw=1.4, ms=4.5, alpha=0.75, label=f"{lbl}: $\\Delta W_{{net}}$ (z $W_{{ext}}<0$)")

    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_title("B. Audyt 1: Gładkie rampy $\\tau_{ramp}$ vs skok ($J_{gap}=0.25$, I zasada $<3\\cdot 10^{-9}$)")
    ax2.set_xlabel("Czas narastania/opadania rampy $\\tau_{ramp}$ ($0 =$ quench)")
    ax2.set_ylabel("Zysk netto ($\\Delta W_{net,cons}$ linia ciągła, $\\Delta W_{net}$ przerywana)")
    ax2.set_ylim(-0.02, 0.72)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.4, framealpha=0.95)

    # Panel C: Audit 2 — Local vs Global Unified vs Global Full-Secular ME (Delta_W_net_cons)
    js = d2["J_list"]
    j_keys = [f"{j:.2f}" for j in js]
    for rk, col, lmk, rlbl in [("0.10", "#2980b9", "o", "$r=0.10$"), ("0.50", "#c0392b", "s", "$r=0.50$")]:
        y_loc = [d2["results"][rk]["local"][jk]["Delta_W_net_cons"] for jk in j_keys]
        y_uni = [d2["results"][rk]["global_unified"][jk]["Delta_W_net_cons"] for jk in j_keys]
        y_sec = [d2["results"][rk]["global_full_secular"][jk]["Delta_W_net_cons"] for jk in j_keys]
        ax3.plot(js, y_loc, marker=lmk, ls="--", color=col, lw=1.8, alpha=0.8, label=f"Local ME ({rlbl})")
        ax3.plot(js, y_uni, marker=lmk, ls="-", color=col, lw=2.2, label=f"Global Unified ({rlbl})")
        ax3.plot(js, y_sec, marker="^", ls=":", color=col, lw=1.8, label=f"Global Secular ({rlbl})")

    ax3.axvline(0.50, color="#7f8c8d", ls="-.", lw=1.5, label="$J_{crit} = \\omega_0/4 = 0.50$ (przecięcie poziomów)")
    ax3.axhline(0.0, color="black", lw=0.9)
    ax3.set_title("C. Audyt 2: Local ME vs Global ME — konserwatywny zysk netto $\\Delta W_{net,cons}$")
    ax3.set_xlabel("Siła przerwy $J_{gap}$")
    ax3.set_ylabel("Konserwatywny zysk netto $\\Delta W_{net,cons}$")
    ax3.grid(True, alpha=0.28)
    ax3.legend(loc="upper left", fontsize=7.4, framealpha=0.95)

    # Panel D: Audit 2 — Second Law test: Q_total and spurious Q_deph
    for rk, col, rlbl in [("0.10", "#2980b9", "$r=0.10$"), ("0.50", "#c0392b", "$r=0.50$")]:
        q_loc = [d2["results"][rk]["local"][jk]["Q_total_mean"] for jk in j_keys]
        qd_loc = [d2["results"][rk]["local"][jk]["Q_deph_mean"] for jk in j_keys]
        q_sec = [d2["results"][rk]["global_full_secular"][jk]["Q_total_mean"] for jk in j_keys]
        ax4.plot(js, q_loc, "o-", color=col, lw=2.1, label=f"Local ME $Q_{{total}}$ ({rlbl})")
        ax4.plot(js, qd_loc, "x--", color=col, lw=1.7, label=f"Local ME sztuczne $Q_{{deph}}$ ({rlbl})")
        ax4.plot(js, q_sec, "s:", color=col, lw=2.0, alpha=0.85, label=f"Global Secular $Q_{{total}}$ ($Q_{{deph}}\\equiv 0$, {rlbl})")

    ax4.axhline(0.0, color="black", lw=1.2)
    ax4.axhspan(0.0, 2.0, color="#e74c3c", alpha=0.07, label="Strefa łamania II zasady ($Q > 0$, grzanie w $T=0$)")
    ax4.set_title("D. Audyt 2: Test II zasady termodynamiki — ciepło $Q_{total}$ i $Q_{deph}$ przy $T=0$")
    ax4.set_xlabel("Siła przerwy $J_{gap}$")
    ax4.set_ylabel("Ciepło wymienione z otoczeniem $Q$ ($\\leq 0$ wymagane)")
    ax4.set_ylim(-1.05, 1.85)
    ax4.grid(True, alpha=0.28)
    ax4.legend(loc="upper left", fontsize=7.3, framealpha=0.95)

    fig.suptitle(
        "Runda 4 — Audyty 1 i 2: Pełny bilans pracy przełączania oraz pułapka Local vs Global ME ($N=4, \\tau_{hold}=6.0$)",
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(PROJECT_DIR, "r4_switching_and_me_audit.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_audit_3_imperfections() -> None:
    with open(os.path.join(RESULTS_R4_DIR, "audit3_imperfections.json"), "r", encoding="utf-8") as f:
        d3 = json.load(f)

    fig, axes = plt.subplots(2, 3, figsize=(15.8, 9.2), dpi=180)
    r0 = d3["results"]["0.00"]
    r10 = d3["results"]["0.10"]
    g10 = d3["global_crosscheck_r10"]

    deltas = d3["delta_grid"]
    dkeys = [f"{d:.2f}" for d in deltas]

    # Column 1: XXZ anisotropy + pure ZZ / pure XX
    ax_t, ax_b = axes[0, 0], axes[1, 0]
    ax_t.plot(deltas, [r0["xxz"][dk]["Delta_W_net_cons"] for dk in dkeys], "o-", color="#2c3e50", lw=2.1, label="XXZ Local ($r=0.0$)")
    ax_t.plot(deltas, [r10["xxz"][dk]["Delta_W_net_cons"] for dk in dkeys], "s-", color="#2980b9", lw=2.1, label="XXZ Local ($r=0.10$)")
    ax_t.scatter([0.70, 1.00, 1.30], [g10["D0.70"]["Delta_W_net_cons"]/10, g10["D1.00"]["Delta_W_net_cons"]/10, g10["D1.30"]["Delta_W_net_cons"]/10],
                 alpha=0.0)  # placeholder avoided below; show pure ZZ & XX markers!
    ax_t.scatter([1.34], [r10["controls"]["pure_zz"]["Delta_W_net_cons"]], marker="X", s=90, color="#c0392b", zorder=5, label="Kontrola pure_zz ($r=0.10$)")
    ax_t.scatter([0.66], [r10["controls"]["pure_xx"]["Delta_W_net_cons"]], marker="D", s=65, color="#16a085", zorder=5, label="Kontrola pure_xx ($J=0.25, r=0.10$)")
    ax_t.axhline(0.0, color="black", lw=1.0)
    ax_t.set_title("A1. Anizotropia XXZ $\\Delta_{gap} = J_z / J_{xy}$ (zysk netto)")
    ax_t.set_ylabel("Konserwatywny zysk netto $\\Delta W_{net,cons}$")
    ax_t.set_ylim(-0.015, 0.062)
    ax_t.grid(True, alpha=0.28)
    ax_t.legend(loc="lower left", fontsize=7.5, framealpha=0.95)

    ax_b.plot(deltas, [r0["xxz"][dk]["sigma_reduction"] for dk in dkeys], "o-", color="#2c3e50", lw=2.1, label="XXZ Local ($r=0.0$)")
    ax_b.plot(deltas, [r10["xxz"][dk]["sigma_reduction"] for dk in dkeys], "s-", color="#2980b9", lw=2.1, label="XXZ Local ($r=0.10$)")
    ax_b.plot([0.70, 1.00, 1.30], [g10["D0.70"]["sigma_reduction"], g10["D1.00"]["sigma_reduction"], g10["D1.30"]["sigma_reduction"]],
              "^-", color="#8e44ad", lw=1.8, label="XXZ Global ME ($r=0.10$, 10 real.)")
    ax_b.scatter([1.34], [r10["controls"]["pure_zz"]["sigma_reduction"]], marker="X", s=90, color="#c0392b", zorder=5, label="pure_zz ($0.99\\times$)")
    ax_b.scatter([0.66], [r10["controls"]["pure_xx"]["sigma_reduction"]], marker="D", s=65, color="#16a085", zorder=5, label="pure_xx ($1.37\\times$)")
    ax_b.axhline(2.0, color="#e67e22", ls="--", lw=1.4, label="Próg $2\\times$ redukcji $\\sigma$")
    ax_b.axhline(1.0, color="black", ls=":", lw=1.0)
    ax_b.set_xlabel("Anizotropia $\\Delta_{gap}$ (oraz punkty graniczne XX / ZZ)")
    ax_b.set_ylabel("Redukcja rozrzutu $\\sigma_{passive} / \\sigma_{gap}$")
    ax_b.set_ylim(0.85, 2.18)
    ax_b.grid(True, alpha=0.28)
    ax_b.legend(loc="lower center", ncol=2, fontsize=7.2, framealpha=0.95)

    # Column 2: Bond calibration disorder delta_J_gap + Combined Worst-Case
    ax_t, ax_b = axes[0, 1], axes[1, 1]
    djs = [d * 100.0 for d in d3["dJ_grid"]]
    djkeys = [f"{d:.2f}" for d in d3["dJ_grid"]]
    labels_c2 = [f"$\\delta J={v:.0f}\\%$" for v in djs] + ["Stres łączny\n(Local)", "Stres łączny\n(Global ME)"]
    x2 = np.arange(len(labels_c2))
    vals_r0_net = [r0["bond_disorder"][k]["Delta_W_net_cons"] for k in djkeys] + [r0["combined"]["Delta_W_net_cons"], np.nan]
    vals_r10_net = [r10["bond_disorder"][k]["Delta_W_net_cons"] for k in djkeys] + [r10["combined"]["Delta_W_net_cons"], np.nan]
    vals_r0_sig = [r0["bond_disorder"][k]["sigma_reduction"] for k in djkeys] + [r0["combined"]["sigma_reduction"], np.nan]
    vals_r10_sig = [r10["bond_disorder"][k]["sigma_reduction"] for k in djkeys] + [r10["combined"]["sigma_reduction"], g10["combined"]["sigma_reduction"]]

    w = 0.34
    ax_t.bar(x2[:4] - w/2, vals_r0_net[:4], width=w, color="#2c3e50", label="Local ($r=0.0$)")
    ax_t.bar(x2[:4] + w/2, vals_r10_net[:4], width=w, color="#2980b9", label="Local ($r=0.10$)")
    ax_t.axhline(0.0, color="black", lw=1.0)
    ax_t.text(4.0, 0.025, f"Global ME\nstres łączny:\n$\\Delta W_{{net,c}}={g10['combined']['Delta_W_net_cons']:+.3f}$",
              ha="center", va="center", fontsize=7.8, bbox=dict(boxstyle="round", fc="#f4ecf7", ec="#8e44ad"))
    ax_t.set_xticks(x2)
    ax_t.set_xticklabels(labels_c2, fontsize=7.6)
    ax_t.set_ylim(0.0, 0.056)
    ax_t.set_title("B1. Rozrzut kalibracji $\\delta J_{gap}$ i stres łączny")
    ax_t.grid(True, axis="y", alpha=0.28)
    ax_t.legend(loc="upper right", fontsize=7.8, framealpha=0.95)

    ax_b.bar(x2[:4] - w/2, vals_r0_sig[:4], width=w, color="#2c3e50", label="Local ($r=0.0$)")
    ax_b.bar(x2[:4] + w/2, vals_r10_sig[:4], width=w, color="#2980b9", label="Local ($r=0.10$)")
    ax_b.bar([4.0], [vals_r10_sig[4]], width=w, color="#8e44ad", label="Global Unified ($r=0.10$)")
    ax_b.axhline(2.0, color="#e67e22", ls="--", lw=1.4, label="Próg $2\\times$")
    ax_b.axhline(1.0, color="black", ls=":", lw=1.0)
    ax_b.set_xticks(x2)
    ax_b.set_xticklabels(labels_c2, fontsize=7.6)
    ax_b.set_ylim(0.85, 2.38)
    ax_b.grid(True, axis="y", alpha=0.28)
    ax_b.legend(loc="upper left", ncol=2, fontsize=7.2, framealpha=0.95)

    # Column 3: Inter-dimer cross-talk J_cross / J_gap
    ax_t, ax_b = axes[0, 2], axes[1, 2]
    crs = [c * 100.0 for c in d3["cross_grid"]]
    crkeys = [f"{c:.2f}" for c in d3["cross_grid"]]
    ax_t.plot(crs, [r0["cross_D100"][ck]["Delta_W_net_cons"] for ck in crkeys], "o-", color="#2c3e50", lw=2.0, label="$\\Delta=1.00$ ($r=0.0$)")
    ax_t.plot(crs, [r0["cross_D085"][ck]["Delta_W_net_cons"] for ck in crkeys], "o--", color="#7f8c8d", lw=1.8, label="$\\Delta=0.85$ ($r=0.0$)")
    ax_t.plot(crs, [r10["cross_D100"][ck]["Delta_W_net_cons"] for ck in crkeys], "s-", color="#2980b9", lw=2.0, label="$\\Delta=1.00$ ($r=0.10$)")
    ax_t.plot(crs, [r10["cross_D085"][ck]["Delta_W_net_cons"] for ck in crkeys], "s--", color="#16a085", lw=1.8, label="$\\Delta=0.85$ ($r=0.10$)")
    ax_t.axhline(0.0, color="black", lw=1.0)
    ax_t.set_title("C1. Przesłuch między dimerami $J_{cross} / J_{gap}$ [%]")
    ax_t.set_ylim(0.0, 0.056)
    ax_t.grid(True, alpha=0.28)
    ax_t.legend(loc="center right", fontsize=7.6, framealpha=0.95)

    ax_b.plot(crs, [r0["cross_D100"][ck]["sigma_reduction"] for ck in crkeys], "o-", color="#2c3e50", lw=2.0, label="$\\Delta=1.00$ ($r=0.0$)")
    ax_b.plot(crs, [r10["cross_D100"][ck]["sigma_reduction"] for ck in crkeys], "s-", color="#2980b9", lw=2.0, label="$\\Delta=0.85/1.00$ ($r=0.10$)")
    ax_b.scatter([20.0], [g10["cross_020"]["sigma_reduction"]], marker="^", s=80, color="#8e44ad", zorder=5, label="Global ME ($20\\%, r=0.10$)")
    ax_b.axhline(2.0, color="#e67e22", ls="--", lw=1.4, label="Próg $2\\times$")
    ax_b.axhline(1.0, color="black", ls=":", lw=1.0)
    ax_b.set_xlabel("Przesłuch $J_{cross} / J_{gap}$ [%]")
    ax_b.set_ylim(0.85, 2.15)
    ax_b.grid(True, alpha=0.28)
    ax_b.legend(loc="lower center", fontsize=7.5, framealpha=0.95)

    fig.suptitle(
        "Runda 4 — Audyt 3: Wady sprzętowe przerwy $H_{gap}$ ($N=4, J_{gap}=0.25$, 50 realizacji $\\delta\\omega \\in \\pm 3\\%$)",
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(PROJECT_DIR, "r4_gap_imperfections.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_audit_4_scaling() -> None:
    with open(os.path.join(RESULTS_R4_DIR, "audit4_scaling.json"), "r", encoding="utf-8") as f:
        d4 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.0), dpi=180)
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    Ns = d4["N_list"]
    n_keys = [str(n) for n in Ns]
    top_styles = [
        ("dimers", "Dimery", "#27ae60", "o"),
        ("chain", "Łańcuch 1D", "#e67e22", "s"),
        ("ring", "Pierścień", "#c0392b", "^"),
        ("all_to_all", "All-to-all", "#2980b9", "D"),
    ]

    # Panel A: Equal-norm Delta_W_net_cons / N for r=0.0 and r=0.10
    for top, lbl, col, mk in top_styles:
        y0 = [d4["equal_norm"]["0.00"][nk][top]["Delta_W_net_cons_per_N"] for nk in n_keys]
        y10 = [d4["equal_norm"]["0.10"][nk][top]["Delta_W_net_cons_per_N"] for nk in n_keys]
        ax1.plot(Ns, y0, marker=mk, ls="--", color=col, lw=1.7, alpha=0.8, label=f"{lbl} ($r=0.0$)")
        ax1.plot(Ns, y10, marker=mk, ls="-", color=col, lw=2.2, label=f"{lbl} ($r=0.10$)")
    ax1.axhline(0.0, color="black", lw=1.0)
    ax1.set_xticks(Ns)
    ax1.set_title("A. Równa norma ($||H_{gap}||_{op}=1.5 N\\cdot 0.25$): $\\Delta W_{net,cons}/N$")
    ax1.set_xlabel("Liczba kubitów $N$")
    ax1.set_ylabel("Konserwatywny zysk netto na kubit $\\Delta W_{net,cons}/N$")
    ax1.set_ylim(-0.036, 0.022)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="lower left", ncol=2, fontsize=7.4, framealpha=0.95)

    # Panel B: Fixed-bond J=0.15 + Global Unified comparison at N=2,4
    for top, lbl, col, mk in top_styles:
        y_fb = [d4["fixed_bond"]["0.10"][nk][top]["Delta_W_net_cons_per_N"] for nk in n_keys]
        ax2.plot(Ns, y_fb, marker=mk, ls="-", color=col, lw=2.1, label=f"Stałe $J=0.15$ ({lbl}, $r=0.10$)")
    ax2.axhline(0.0, color="black", lw=1.0)
    ax2.set_xticks(Ns)
    ax2.set_title("B. Stałe sprzężenie na wiązanie ($J_{gap}=0.15, r=0.10$): $\\Delta W_{net,cons}/N$")
    ax2.set_xlabel("Liczba kubitów $N$")
    ax2.set_ylabel("$\\Delta W_{net,cons} / N$ (Local ME)")
    ax2.set_ylim(-0.036, 0.022)
    ax2.grid(True, alpha=0.28)
    ax2.text(
        4.05, 0.0155,
        "Global Unified ME ($r=0.10$, równa norma):\n"
        f"$N=2$: dimery {d4['global_topo_r10']['2']['dimers']['Delta_W_net_cons_per_N']:+.3f}/kubit | "
        f"$N=4$: dimery {d4['global_topo_r10']['4']['dimers']['Delta_W_net_cons_per_N']:+.3f}, "
        f"łańcuch {d4['global_topo_r10']['4']['chain']['Delta_W_net_cons_per_N']:+.3f}, "
        f"all2all {d4['global_topo_r10']['4']['all_to_all']['Delta_W_net_cons_per_N']:+.3f}",
        ha="center", va="center", fontsize=7.4,
        bbox=dict(boxstyle="round", fc="#eef6fc", ec="#2980b9"),
    )
    ax2.legend(loc="lower left", fontsize=7.7, framealpha=0.95)

    # Panel C: Sigma reduction vs N
    for top, lbl, col, mk in top_styles:
        s10 = [d4["equal_norm"]["0.10"][nk][top]["sigma_reduction"] for nk in n_keys]
        ax3.plot(Ns, s10, marker=mk, ls="-", color=col, lw=2.1, label=f"{lbl} (ładowanie DFS, $r=0.10$)")
    s_id = [d4["ideal_init"]["0.10"][nk]["dimers"]["sigma_reduction"] for nk in n_keys]
    ax3.plot(Ns, s_id, "o:", color="#27ae60", lw=1.8, label="Dimery (idealny $|S\\rangle^{N/2}$, $r=0.10$)")
    ax3.axhline(2.0, color="#e67e22", ls="--", lw=1.4, label="Próg $2\\times$")
    ax3.set_xticks(Ns)
    ax3.set_title("C. Redukcja wariancji $\\sigma_{passive}/\\sigma_{gap}$ w funkcji $N$")
    ax3.set_xlabel("Liczba kubitów $N$")
    ax3.set_ylabel("$\\sigma_{passive} / \\sigma_{gap}$")
    ax3.set_ylim(1.0, 2.15)
    ax3.grid(True, alpha=0.28)
    ax3.legend(loc="upper left", fontsize=7.6, framealpha=0.95)

    # Panel D: Raw std(W_hold) passive vs gap topologies at r=0.10
    sp_arr = [d4["equal_norm"]["0.10"][nk]["passive"]["W_hold_std"] for nk in n_keys]
    ax4.plot(Ns, sp_arr, "x--", color="#7f8c8d", lw=2.1, ms=7, label="Pasywny hold DFS ($\\sigma_{passive}$)")
    for top, lbl, col, mk in top_styles:
        sg_arr = [d4["equal_norm"]["0.10"][nk][top]["W_hold_std"] for nk in n_keys]
        ax4.plot(Ns, sg_arr, marker=mk, ls="-", color=col, lw=2.0, label=f"{lbl} ($\\sigma_{{gap}}$)")
    ax4.set_xticks(Ns)
    ax4.set_title("D. Odchylenie standardowe $\\sigma(W_{hold})$ przy $r=0.10$ (20 realizacji)")
    ax4.set_xlabel("Liczba kubitów $N$")
    ax4.set_ylabel("$\\sigma(W_{hold})$")
    ax4.grid(True, alpha=0.28)
    ax4.legend(loc="upper left", fontsize=7.7, framealpha=0.95)

    fig.suptitle(
        "Runda 4 — Audyt 4: Skalowanie $N=2, 4, 6$ i porównanie topologii przerwy ($\\tau_{hold}=6.0$, 20 realizacji $\\delta\\omega \\in \\pm 3\\%$)",
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(PROJECT_DIR, "r4_scaling_topologies.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_audits_1_and_2()
    plot_audit_3_imperfections()
    plot_audit_4_scaling()
