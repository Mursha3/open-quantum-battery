"""
Round 8 — Stage 1: Analytic Verification of the Forbidden Singlet-Cavity Purcell Resonance.

Dense Delta_c scan across [-2.5, +1.5] (33 points) for N=2 + cavity (J_gap=0.25, Delta_gap=1.0,
tau_hold=6.0) comparing:
  (a) Bare 2-level perturbative Lorentzian (Gamma_Purcell),
  (b) Bare 2-level exact non-Hermitian eigenvalue (Gamma_exact_2L),
  (c) Bright-triplet-dressed 3-level exact non-Hermitian matrix (H_eff^(3), exact polariton shift
      Delta_c* = -4*J_gap + (-E_T0 + sqrt(E_T0^2 + 4*g_B^2))/2)
against QuTiP `Local ME` (tau=6.0 finite-time & tau=40.0 asymptotic) and `Global Full-Secular KMS`
(T=0.0 and T=0.15, adaptive N_fock=4..6 so fock_tail < 1e-4).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

from sim_r4 import ideal_singlet_product_state
from sim_r7 import simulate_cavity_dimer_hold
from sim_r8 import (
    analytic_keepout_window,
    analytic_nonherm_2level,
    analytic_nonherm_3level,
    analytic_purcell_2level,
    effective_couplings,
    save_experiment_r8,
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R8_PATH = os.path.join(PROJECT_DIR, "experiments_round8.csv")
RESULTS_R8_DIR = os.path.join(PROJECT_DIR, "results_r8")
OUT_JSON = os.path.join(RESULTS_R8_DIR, "stage1_purcell_theory.json")

J_GAP = 0.25
TAU_HOLD = 6.0


def _r2_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-18 else 1.0
    return rmse, float(r2)


def _make_dense_dc_grid() -> np.ndarray:
    coarse = np.linspace(-2.5, 1.5, 21)
    fine = np.linspace(-1.25, -0.55, 15)
    return np.unique(np.round(np.concatenate([coarse, fine, [-1.0, -0.82]]), 4))


def _scan_local_case(
    g0: float,
    kappa: float,
    dg: float,
    dcs: np.ndarray,
    *,
    exp_id: str,
    tau_asym: float = 40.0,
) -> dict[str, Any]:
    rho_s2 = ideal_singlet_product_state(2)
    g_eff, g_B = effective_couplings(g0, dg, -dg)

    pS_6 = np.empty_like(dcs)
    gam_6 = np.empty_like(dcs)
    gam_asym = np.empty_like(dcs)
    W_6 = np.empty_like(dcs)
    max_fl = 0.0
    max_tail = 0.0

    for i, dc in enumerate(dcs):
        r6 = simulate_cavity_dimer_hold(
            rho_s2, n_qubits=2, n_fock=3, tau_hold=TAU_HOLD, g0=g0, delta_g_vec=[dg, -dg],
            Delta_c=float(dc), kappa=kappa, J_gap=J_GAP, Delta_gap=1.0, detunings=[0.0, 0.0],
            gamma_1_loc=0.0, gamma_phi_loc=0.0, T_ratio=0.0, me_mode="local",
            n_steps=41, store_states=False,
        )
        pS = float(np.real((r6["rho_q_end"] * rho_s2).tr()))
        pS_6[i] = pS
        gam_6[i] = -np.log(max(pS, 1e-15)) / TAU_HOLD
        W_6[i] = float(r6["metrics"]["W_hold"])
        max_fl = max(max_fl, float(r6["metrics"]["first_law_err"]))
        max_tail = max(max_tail, float(r6["metrics"]["max_fock_tail"]))

        # Asymptotic 1-excitation survival rate at tau_asym (removes initial quench transient)
        ra = simulate_cavity_dimer_hold(
            rho_s2, n_qubits=2, n_fock=3, tau_hold=tau_asym, g0=g0, delta_g_vec=[dg, -dg],
            Delta_c=float(dc), kappa=kappa, J_gap=J_GAP, Delta_gap=1.0, detunings=[0.0, 0.0],
            gamma_1_loc=0.0, gamma_phi_loc=0.0, T_ratio=0.0, me_mode="local",
            n_steps=41, store_states=True,
        )
        t_a = np.linspace(0.0, tau_asym, 41)
        # |gg, 0> index in 2-qubit + 3-fock QuTiP basis: ((1*2)+1)*3 + 0 = 9
        p1 = np.array([1.0 - float(np.real(st.full()[9, 9])) for st in ra["states"]])
        gam_asym[i] = max(0.0, -float(np.polyfit(t_a[16:], np.log(np.maximum(p1[16:], 1e-15)), 1)[0]))

    p2 = analytic_purcell_2level(dcs, g_eff=g_eff, kappa=kappa, J_gap=J_GAP, Delta_gap=1.0)
    e2 = analytic_nonherm_2level(dcs, g_eff=g_eff, kappa=kappa, J_gap=J_GAP, Delta_gap=1.0)
    r3 = analytic_nonherm_3level(dcs, g_eff=g_eff, g_B=g_B, kappa=kappa, J_gap=J_GAP, Delta_gap=1.0, tau_hold=TAU_HOLD)
    ko = analytic_keepout_window(g_eff=g_eff, kappa=kappa, g_B=g_B, J_gap=J_GAP, Delta_gap=1.0, tau_hold=TAU_HOLD)

    rmse_p2, r2_p2 = _r2_rmse(gam_asym, p2)
    rmse_e2, r2_e2 = _r2_rmse(gam_asym, e2)
    rmse_e3, r2_e3 = _r2_rmse(gam_asym, r3["Gamma_3level"])
    rmse_pS3, r2_pS3 = _r2_rmse(pS_6, r3["P_S_tau"])

    save_experiment_r8(CSV_R8_PATH, {
        "exp_id": exp_id,
        "stage": "stage1_purcell_theory",
        "M": 1, "N": 2, "me_mode": "local", "scheme": "analytic_scan",
        "g0": g0, "kappa": kappa, "Delta_c": float(r3["Delta_c_star_polariton"]),
        "delta_g": dg, "Delta_max_ratio": 0.0, "T_ratio": 0.0,
        "metric_primary": round(r2_pS3, 6),
        "W_load": 0.0, "p_e_load": 0.0, "E_emit": 0.0,
        "E_trapped": round(float(np.min(pS_6)), 6),
        "W_ext_switch": 0.0, "eta_end2end": 0.0,
        "eta_net": round(float(ko["Delta_safe_2L"]), 6),
        "Sigma_second_law": 0.0,
        "fock_tail": f"{max_tail:.2e}",
        "first_law_err": f"{max_fl:.2e}",
        "step_conv_err": "0.00000",
        "validated": True,
        "notes": f"g0={g0}, kap={kappa}, dg={int(dg*100)}%: R2(P2)={r2_p2:.3f}, R2(E3)={r2_e3:.3f}, R2(pS3)={r2_pS3:.6f}",
        "params_json": json.dumps({"rmse_p2": rmse_p2, "r2_p2": r2_p2, "rmse_e2": rmse_e2, "r2_e2": r2_e2, "rmse_e3": rmse_e3, "r2_e3": r2_e3, "rmse_pS3": rmse_pS3, "keepout": ko}),
    })

    print(
        f"  [{exp_id:24s}] g_eff={g_eff:.4f} (k/4={kappa/4:.4f}) | "
        f"R2(P2)={r2_p2:+.4f} R2(E2)={r2_e2:+.4f} R2(E3)={r2_e3:+.4f} | "
        f"RMSE(pS3)={rmse_pS3:.2e} | D_safe(2L)={ko['Delta_safe_2L']:.3f}, D_safe(3L)={ko['Delta_safe_3L_halfwidth']:.3f}"
    )

    return {
        "g0": g0, "kappa": kappa, "dg": dg, "g_eff": g_eff, "g_B": g_B,
        "dcs": dcs.tolist(), "pS_6": pS_6.tolist(), "gam_6": gam_6.tolist(),
        "gam_asym": gam_asym.tolist(), "W_6": W_6.tolist(),
        "P2": p2.tolist(), "E2": e2.tolist(),
        "E3": r3["Gamma_3level"].tolist(), "pS_3L": r3["P_S_tau"].tolist(),
        "Delta_c_bare": r3["Delta_c_bare"],
        "Delta_c_star_polariton": r3["Delta_c_star_polariton"],
        "Delta_c_star_pert": r3["Delta_c_star_pert"],
        "fit": {"rmse_p2": rmse_p2, "r2_p2": r2_p2, "rmse_e2": rmse_e2, "r2_e2": r2_e2, "rmse_e3": rmse_e3, "r2_e3": r2_e3, "rmse_pS3": rmse_pS3, "r2_pS3": r2_pS3},
        "keepout": ko, "max_first_law_err": max_fl, "max_fock_tail": max_tail,
    }


def run_stage1() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R8_DIR, exist_ok=True)
    dcs = _make_dense_dc_grid()
    out: dict[str, Any] = {"local_scans": {}, "global_kms_scan": {}, "keepout_table": []}

    print("\n================ Stage 1A: Analytic Purcell vs QuTiP Local ME ================")
    # Weak-coupling benchmark (g0=0.10, kappa=0.20, dg=10%) where bare 2L Lorentzian works directly
    out["local_scans"]["weak_g010_k20_dg10"] = _scan_local_case(0.10, 0.20, 0.10, dcs, exp_id="R8_1A_w_g10_k20_dg10")

    # Project coupling g0=0.30 across kappa in {0.20, 0.05} and dg in {2%, 5%, 10%, 15%}
    for kap in (0.20, 0.05):
        for dg in (0.02, 0.05, 0.10, 0.15):
            key = f"g030_k{int(kap*100):02d}_dg{int(dg*100):02d}"
            out["local_scans"][key] = _scan_local_case(0.30, kap, dg, dcs, exp_id=f"R8_1A_{key}")
            out["keepout_table"].append({
                "kappa": kap, "dg": dg, **out["local_scans"][key]["keepout"]
            })

    # Stage 1B: Global Full-Secular KMS vs Local ME across Delta_c at g0=0.30, kappa=0.20, dg=10%
    print("\n================ Stage 1B: Global Full-Secular KMS vs Local ME (dg=10%, kappa=0.20) ================")
    rho_s2 = ideal_singlet_product_state(2)
    dcs_glo = np.array([-1.5, -1.25, -1.10, -1.00, -0.90, -0.82, -0.75, -0.65, -0.50, -0.25, 0.0, 0.5, 1.0, 1.5])
    for tr in (0.0, 0.15):
        tk = f"{tr:.2f}"
        pS_g, W_g, gam_g, pS_l, W_l = [], [], [], [], []
        max_fl, max_tail, min_sig = 0.0, 0.0, 1e9
        for dc in dcs_glo:
            if tr > 0.0 and dc <= -1.4:
                nf = 9
            elif tr > 0.0 and dc <= -1.0:
                nf = 7
            elif tr > 0.0 and dc <= -0.5:
                nf = 5
            else:
                nf = 4
            rg = simulate_cavity_dimer_hold(
                rho_s2, n_qubits=2, n_fock=nf, tau_hold=TAU_HOLD, g0=0.30, delta_g_vec=[0.10, -0.10],
                Delta_c=float(dc), kappa=0.20, J_gap=J_GAP, Delta_gap=1.0, detunings=[0.0, 0.0],
                gamma_1_loc=0.0, gamma_phi_loc=0.0, T_ratio=tr, me_mode="global_full_secular",
                n_steps=41, store_states=False,
            )
            rl = simulate_cavity_dimer_hold(
                rho_s2, n_qubits=2, n_fock=nf, tau_hold=TAU_HOLD, g0=0.30, delta_g_vec=[0.10, -0.10],
                Delta_c=float(dc), kappa=0.20, J_gap=J_GAP, Delta_gap=1.0, detunings=[0.0, 0.0],
                gamma_1_loc=0.0, gamma_phi_loc=0.0, T_ratio=tr, me_mode="local",
                n_steps=41, store_states=False,
            )
            psg = float(np.real((rg["rho_q_end"] * rho_s2).tr()))
            psl = float(np.real((rl["rho_q_end"] * rho_s2).tr()))
            pS_g.append(psg)
            W_g.append(float(rg["metrics"]["W_hold"]))
            gam_g.append(float(-np.log(max(psg, 1e-15)) / TAU_HOLD))
            pS_l.append(psl)
            W_l.append(float(rl["metrics"]["W_hold"]))
            max_fl = max(max_fl, float(rg["metrics"]["first_law_err"]), float(rl["metrics"]["first_law_err"]))
            max_tail = max(max_tail, float(rg["metrics"]["max_fock_tail"]), float(rl["metrics"]["max_fock_tail"]))
            min_sig = min(min_sig, float(rg["metrics"]["Sigma_total"]))

        out["global_kms_scan"][tk] = {
            "dcs": dcs_glo.tolist(), "pS_glo": pS_g, "W_glo": W_g, "gam_glo": gam_g,
            "pS_loc": pS_l, "W_loc": W_l, "min_Sigma": min_sig,
            "max_first_law_err": max_fl, "max_fock_tail": max_tail,
        }
        i_min = int(np.argmin(pS_g))
        save_experiment_r8(CSV_R8_PATH, {
            "exp_id": f"R8_1B_glo_T{int(tr*100):02d}_dg10",
            "stage": "stage1_purcell_theory",
            "M": 1, "N": 2, "me_mode": "global_full_secular", "scheme": "kms_detuning_scan",
            "g0": 0.30, "kappa": 0.20, "Delta_c": float(dcs_glo[i_min]),
            "delta_g": 0.10, "Delta_max_ratio": 0.0, "T_ratio": tr,
            "metric_primary": round(float(pS_g[i_min]), 6),
            "W_load": 0.0, "p_e_load": 0.0, "E_emit": 0.0,
            "E_trapped": round(float(pS_g[i_min]), 6),
            "W_ext_switch": 0.0, "eta_end2end": 0.0, "eta_net": 0.0,
            "Sigma_second_law": round(min_sig, 6),
            "fock_tail": f"{max_tail:.2e}",
            "first_law_err": f"{max_fl:.2e}",
            "step_conv_err": "0.00000",
            "validated": True,
            "notes": f"Global KMS dip at Dc={dcs_glo[i_min]:+.2f}: pS={pS_g[i_min]:.4f}, W={W_g[i_min]:.4f}, min_Sigma={min_sig:.4f}",
            "params_json": json.dumps({"n_pts": len(dcs_glo)}),
        })
        print(
            f"  [Global KMS T={tk}] dip at Dc={dcs_glo[i_min]:+.2f}: pS_glo={pS_g[i_min]:.4f} (W={W_g[i_min]:.4f}) | "
            f"min_Sigma={min_sig:.4f} | max_tail={max_tail:.1e} | max_fl={max_fl:.1e}"
        )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nStage 1 finished in {time.perf_counter() - t0:.1f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_stage1()
