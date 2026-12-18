"""
Generate comparison plots (best_vs_baseline.png) from validated experiments and .npz trajectories.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim import OMEGA_MAX, W_MAX_TH, load_experiments

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(PROJECT_DIR, "experiments.csv")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
OUT_PNG = os.path.join(PROJECT_DIR, "best_vs_baseline.png")


def _load_npz(name: str) -> dict[str, np.ndarray]:
    path = os.path.join(RESULTS_DIR, f"{name}.npz")
    return dict(np.load(path, allow_pickle=False))


def generate_plots() -> None:
    rows = load_experiments(CSV_PATH)
    if not rows:
        raise RuntimeError("experiments.csv is empty.")

    fair_rows = [r for r in rows if r["track"] == "single_axis_fair"]
    best_fair_row = max(fair_rows, key=lambda r: float(r["score"])) if fair_rows else rows[0]
    best_all_row = max(rows, key=lambda r: float(r["score"]))

    d_const = _load_npz("0_constant")
    d_res = _load_npz("0c_resonant_pi")
    d_fair = _load_npz(best_fair_row["name"])
    d_all = _load_npz(best_all_row["name"])

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=180)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # ------------------------------------------------------------------
    # Panel A: Ergotropy W(t) over time (charging + holding)
    # ------------------------------------------------------------------
    curves = [
        ("Baseline #0 (stały)", d_const, "#7f8c8d", "--"),
        ("Baseline #0c (rezonans $\\pi$)", d_res, "#2980b9", "-."),
        (f"Najlepszy single-axis ({best_fair_row['name']})", d_fair, "#27ae60", "-"),
        (f"Najlepszy ogółem ({best_all_row['name']})", d_all, "#c0392b", "-"),
    ]
    for label, d, col, ls in curves:
        t_full = d["t_full"]
        W_full = d["W_full"]
        T_ch = float(d["t_charge"][-1])
        ax_a.plot(t_full, W_full, label=label, color=col, linestyle=ls, lw=2.0)
        ax_a.axvline(T_ch, color=col, linestyle=":", alpha=0.55, lw=1.1)
        ax_a.scatter([T_ch, t_full[-1]], [d["W_charge"][-1], W_full[-1]], color=col, s=26, zorder=5)

    ax_a.axhline(W_MAX_TH, color="black", linestyle="--", lw=1.0, alpha=0.65, label=f"Limit teoretyczny $W_{{max}}={W_MAX_TH:.1f}$")
    ax_a.set_title("A. Ergotropia $W(t)$ w fazie ładowania i przechowywania ($\\tau_{{hold}}=2.0$)")
    ax_a.set_xlabel("Czas $t$ (linie przerywane pionowe = koniec ładowania $T_{charge}$)")
    ax_a.set_ylabel("Ergotropia $W(t)$")
    ax_a.set_ylim(-0.2, W_MAX_TH + 0.6)
    ax_a.grid(True, alpha=0.28)
    ax_a.legend(loc="upper right", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Energy E(t) vs Ergotropy W(t) & Passive Energy Gap
    # ------------------------------------------------------------------
    ax_b.plot(d_res["t_full"], d_res["E_full"], color="#2980b9", ls="--", lw=1.6, label="#0c Energia $E(t)$")
    ax_b.plot(d_res["t_full"], d_res["W_full"], color="#2980b9", ls="-", lw=1.8, label="#0c Ergotropia $W(t)$")
    ax_b.fill_between(
        d_res["t_full"], d_res["W_full"], d_res["E_full"],
        color="#2980b9", alpha=0.14, label="#0c Energia pasywna $E_{passive}$"
    )

    ax_b.plot(d_all["t_full"], d_all["E_full"], color="#c0392b", ls="--", lw=1.6, label=f"{best_all_row['name']} $E(t)$")
    ax_b.plot(d_all["t_full"], d_all["W_full"], color="#c0392b", ls="-", lw=2.0, label=f"{best_all_row['name']} $W(t)$")
    ax_b.fill_between(
        d_all["t_full"], d_all["W_full"], d_all["E_full"],
        color="#c0392b", alpha=0.16, label=f"{best_all_row['name']} $E_{{passive}}$"
    )
    ax_b.set_title("B. Energia całkowita $E(t)$ vs Ergotropia $W(t)$ (luka pasywna)")
    ax_b.set_xlabel("Czas $t$")
    ax_b.set_ylabel("Energia / Ergotropia")
    ax_b.set_ylim(-0.2, W_MAX_TH + 0.6)
    ax_b.grid(True, alpha=0.28)
    ax_b.legend(loc="upper right", ncol=2, fontsize=7.8, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Pulse shapes u(t)
    # ------------------------------------------------------------------
    t_f = d_fair["t_charge"]
    u_f = d_fair["u_charge"]
    if u_f.ndim == 1:
        ax_c.plot(t_f, u_f, color="#27ae60", lw=1.8, alpha=0.88, label=f"{best_fair_row['name']} $u_x(t)$")

    t_o = d_all["t_charge"]
    u_o = d_all["u_charge"]
    if u_o.ndim == 2 and u_o.shape[0] == 2:
        ax_c.plot(t_o, u_o[0], color="#c0392b", lw=1.8, label=f"{best_all_row['name']} $u_x(t)$")
        ax_c.plot(t_o, u_o[1], color="#e67e22", lw=1.6, ls="--", label=f"{best_all_row['name']} $u_y(t)$")
        env_o = np.sqrt(u_o[0] ** 2 + u_o[1] ** 2)
        ax_c.plot(t_o, env_o, color="#8e44ad", lw=1.5, ls=":", label="Obwiednia $\\sqrt{u_x^2+u_y^2}$")
    elif u_o.ndim == 1:
        ax_c.plot(t_o, u_o, color="#c0392b", lw=1.8, label=f"{best_all_row['name']} $u_x(t)$")

    ax_c.axhline(OMEGA_MAX, color="black", ls="--", lw=1.0, alpha=0.7, label=f"Limit $\\pm\\Omega_{{max}}=\\pm{OMEGA_MAX}$")
    ax_c.axhline(-OMEGA_MAX, color="black", ls="--", lw=1.0, alpha=0.7)
    ax_c.set_title("C. Kształt najlepszych impulsów sterujących $u(t)$")
    ax_c.set_xlabel("Czas ładowania $t$")
    ax_c.set_ylabel("Amplituda $u(t)$")
    ax_c.set_ylim(-1.18 * OMEGA_MAX, 1.18 * OMEGA_MAX)
    ax_c.grid(True, alpha=0.28)
    ax_c.legend(loc="lower right", ncol=2, fontsize=8.0, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Progression across validated experiments
    # ------------------------------------------------------------------
    track_colors = {
        "baseline": "#7f8c8d",
        "single_axis_fair": "#27ae60",
        "topology": "#2980b9",
        "dual_quadrature": "#c0392b",
        "local_control": "#8e44ad",
        "state_protection": "#e67e22",
    }
    x_idx = np.arange(len(rows))
    scores = [float(r["score"]) for r in rows]
    w_holds = [float(r["W_hold"]) / W_MAX_TH for r in rows]

    for i, r in enumerate(rows):
        tr = r["track"]
        c = track_colors.get(tr, "#34495e")
        ax_d.scatter(i, scores[i], color=c, s=55, zorder=4, edgecolors="black", linewidths=0.5)
        ax_d.scatter(i, w_holds[i], color=c, s=36, marker="^", alpha=0.75, zorder=3)

    ax_d.plot(x_idx, scores, color="#2c3e50", lw=1.0, alpha=0.45, label="Trend score")
    ax_d.plot(x_idx, w_holds, color="#7f8c8d", lw=1.0, ls="--", alpha=0.45, label="Trend $W_{hold}/W_{max}$")

    # Legend for tracks
    for tr, col in track_colors.items():
        if any(r["track"] == tr for r in rows):
            ax_d.scatter([], [], color=col, s=50, label=f"track: {tr}", edgecolors="black", linewidths=0.5)

    ax_d.set_xticks(x_idx)
    ax_d.set_xticklabels([r["exp_id"] for r in rows], rotation=45, ha="right", fontsize=8)
    ax_d.set_title("D. Postęp iteracyjnej optymalizacji (kółka = score, trójkąty = $W_{hold}/W_{max}$)")
    ax_d.set_xlabel("ID eksperymentu (experiments.csv)")
    ax_d.set_ylabel("Znormalizowany wynik")
    ax_d.set_ylim(0.0, 1.05)
    ax_d.grid(True, alpha=0.28)
    ax_d.legend(loc="lower right", ncol=2, fontsize=7.5, framealpha=0.92)

    fig.suptitle(
        "Otwarta Bateria Kwantowa (N=4 kubity, $\\gamma_1=0.06, \\gamma_\\phi=0.18$): Najlepsze protokoły vs Baseline",
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"Saved plot to {OUT_PNG}")


if __name__ == "__main__":
    generate_plots()
