"""
Round 5 — Stage 1: Finite-Temperature KMS Global ME & Colored Noise (Ohmic vs 1/f).

Sweeps T_ratio = k_B T / omega_0 in [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]
for N=4, dimers, r_leak=0.10, tau_hold=6.0, 5-member detuning ensemble (seed=3200):
  - Passive DFS (J_gap=0) and Bright J=0 (dynamically charged from thermal Gibbs state at T_ratio)
  - Ohmic spectrum: J_gap in [0.15, 0.25, 0.40, 0.60]
  - 1/f + white floor spectrum: J_gap in [0.15, 0.25, 0.40, 0.60]
  - Full-Secular (cluster_tol=1e-6) cross-check at J_gap in [0.25, 0.40], T_ratio in [0.10, 0.35, 0.75]

Extracts exact interpolated T_crit (vs Passive DFS and vs Bright J=0) and optimal J_gap*(T).
Validates member 0 via validate_round5_kms and writes to experiments_round5.csv & results_r5/stage1_finite_T.json.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np
import qutip as qt

from exp2_leaky_dfs import make_detuning_ensemble
from r2_utils import CSV_R2_PATH, load_baselines_r2, make_sxy_crab_channels
from sim import DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, OMEGA_0, _build_battery_hamiltonian_with_disorder, load_experiments_r2
from sim_r4 import build_gap_hamiltonian
from sim_r5 import (
    _resolve_drive_ops,
    _run_spline_drive_stage,
    get_thermal_hybrid_c_ops,
    make_dimer_dfs_channel_fn,
    save_experiment_r5,
    simulate_hold_kms,
    thermal_gibbs_state,
)
from validator import validate_round5_kms

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R5_PATH = os.path.join(PROJECT_DIR, "experiments_round5.csv")
RESULTS_R5_DIR = os.path.join(PROJECT_DIR, "results_r5")
OUT_JSON = os.path.join(RESULTS_R5_DIR, "stage1_finite_T.json")

T_GRID = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]
J_GRID = [0.15, 0.25, 0.40, 0.60]
TAU_HOLD = 6.0
LEAK_RATIO = 0.10


def _interp_zero_crossing(ts: list[float], ys: list[float]) -> float | None:
    """Linearly interpolate first crossing from > 0 to <= 0."""
    for i in range(len(ts) - 1):
        if ys[i] > 0.0 and ys[i + 1] <= 0.0:
            frac = ys[i] / (ys[i] - ys[i + 1])
            return float(ts[i] + frac * (ts[i + 1] - ts[i]))
    if all(y > 0.0 for y in ys):
        return float(ts[-1])  # exceeds entire sweep
    return None


def _eval_kms_ensemble(
    exp_id: str,
    preps: list[dict[str, Any]],
    J_gap: float,
    T_ratio: float,
    phi_spectrum: str,
    me_mode: str,
    w_pas_dfs: float | None,
    std_pas_dfs: float | None,
    w_bright: float | None,
    notes: str,
) -> dict[str, Any]:
    H_gap = build_gap_hamiltonian(4, topology="dimers", J_gap=J_gap, Delta_gap=1.0)
    whs, wexts, qs, sigs, fls = [], [], [], [], []
    step_conv_err = 0.0

    for idx, pr in enumerate(preps):
        sim = simulate_hold_kms(
            pr["rho_charged"],
            pr["H_B_real"],
            pr["H_B_mat"],
            pr["H_B_eigvals"],
            H_gap,
            tau_hold=TAU_HOLD,
            n_qubits=4,
            leak_ratio=LEAK_RATIO,
            T_ratio=T_ratio,
            phi_spectrum=phi_spectrum,
            me_mode=me_mode,
            cluster_tol=0.15,
            n_steps=121,
            store_states=(idx == 0),
        )
        if idx == 0:
            passed, rep = validate_round5_kms(sim, first_law_tol=1e-5, check_convergence=True, check_second_law=True)
            if not passed:
                raise RuntimeError(f"Stage 1 {exp_id} failed validation: {rep['failures']}")
            step_conv_err = float(rep["step_conv_err"])
        elif sim["metrics"]["first_law_err"] >= 1e-5:
            raise RuntimeError(f"Stage 1 {exp_id} member {idx} First Law {sim['metrics']['first_law_err']:.3e} >= 1e-5")

        m = sim["metrics"]
        whs.append(m["W_hold"])
        wexts.append(m["W_ext"])
        qs.append(m["Q_total"])
        sigs.append(m["Sigma_total"])
        fls.append(m["first_law_err"])

    wh_mean = float(np.mean(whs))
    wh_std = float(np.std(whs))
    wext_mean = float(np.mean(wexts))
    wp_ref = wh_mean if w_pas_dfs is None else float(w_pas_dfs)
    dw_dfs = wh_mean - wp_ref
    dw_net_dfs = dw_dfs - wext_mean
    dw_net_cons_dfs = dw_dfs - max(0.0, wext_mean)
    wb_ref = wh_mean if w_bright is None else float(w_bright)
    dw_net_cons_bright = (wh_mean - wb_ref) - max(0.0, wext_mean)
    sig_red = (float(std_pas_dfs) / wh_std) if (std_pas_dfs is not None and wh_std > 1e-9) else 1.0
    max_fl = float(np.max(fls))
    min_sig = float(np.min(sigs))

    row = {
        "exp_id": exp_id,
        "stage": "stage1_finite_T",
        "N": 4,
        "regime": "passive_dfs" if J_gap == 0.0 else f"af_dimer_J{J_gap:.2f}",
        "me_mode": me_mode,
        "phi_spectrum": phi_spectrum,
        "T_ratio": round(T_ratio, 4),
        "J_gap": round(J_gap, 4),
        "r_leak": LEAK_RATIO,
        "tau_hold": TAU_HOLD,
        "capacity_pct": 50.0,
        "W_charge_in": round(float(np.mean([p["W_charge"] for p in preps])), 6),
        "W_lock_unlock": round(wext_mean, 6),
        "W_hold_erg": round(wh_mean, 6),
        "W_extracted": 0.0,
        "W_extracted_net": 0.0,
        "E_in_total": 0.0,
        "eta_RT": 0.0,
        "eta_RT_rev": 0.0,
        "Delta_W_net_cons": round(dw_net_cons_dfs, 6),
        "W_hold_std": round(wh_std, 6),
        "W_extracted_std": 0.0,
        "sigma_reduction": round(sig_red, 4),
        "Q_total": round(float(np.mean(qs)), 6),
        "Sigma_second_law": round(min_sig, 6),
        "first_law_err": f"{max_fl:.3e}",
        "step_conv_err": f"{step_conv_err:.5f}",
        "validated": True,
        "notes": notes,
        "params_json": json.dumps({
            "T_ratio": T_ratio, "J_gap": J_gap, "spectrum": phi_spectrum, "me_mode": me_mode,
            "Delta_W_net_vs_bright_cons": dw_net_cons_bright,
        }),
    }
    save_experiment_r5(CSV_R5_PATH, row)

    return {
        "exp_id": exp_id,
        "T_ratio": float(T_ratio),
        "J_gap": float(J_gap),
        "phi_spectrum": phi_spectrum,
        "me_mode": me_mode,
        "W_hold_mean": wh_mean,
        "W_hold_std": wh_std,
        "W_ext_mean": wext_mean,
        "Delta_W_net_dfs": float(dw_net_dfs),
        "Delta_W_net_cons_dfs": float(dw_net_cons_dfs),
        "Delta_W_net_cons_bright": float(dw_net_cons_bright),
        "sigma_reduction": float(sig_red),
        "Q_total_mean": float(np.mean(qs)),
        "Sigma_min": min_sig,
        "max_first_law_err": max_fl,
        "step_conv_err": step_conv_err,
    }


def run_stage1() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R5_DIR, exist_ok=True)
    if os.path.exists(CSV_R5_PATH):
        os.remove(CSV_R5_PATH)

    r2_rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
    dfs_p = json.loads(r2_rows["A_col_dfs_long_N4"]["params_json"])
    T_dfs = float(dfs_p["T_charge"])
    fn_dfs = make_dimer_dfs_channel_fn(dfs_p, n_qubits=4)
    v_dfs = _resolve_drive_ops("dimer_dfs", n_qubits=4)

    b4_p = load_baselines_r2()["local"]["4"]["params"]
    T_bright = float(b4_p["T_charge"])
    fn_bright = make_sxy_crab_channels(
        b4_p["omega_d"], b4_p["phase"], b4_p["chirp"], b4_p["cx"], b4_p["cy"],
        b4_p["freqs"], b4_p["ax"], b4_p["bx"], b4_p["ay"], b4_p["by"], hard_cap=True,
    )
    v_bright = _resolve_drive_ops("sxy", n_qubits=4)

    det_ens = make_detuning_ensemble(seed=3200, n_members=5)
    opts = {"atol": 1e-9, "rtol": 1e-7, "nsteps": 25000, "store_states": True}

    results: dict[str, Any] = {}
    secular_checks: dict[str, Any] = {}

    for tr in T_GRID:
        tk = f"{tr:.2f}"
        t_tag = f"T{int(round(tr * 100)):03d}"
        print(f"\n=== Stage 1: T_ratio = k_B T / omega_0 = {tk} ===")

        c_amp, c_deph = get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, LEAK_RATIO, tr, n_qubits=4)
        c_hyb = c_amp + c_deph
        preps_dfs, preps_bright = [], []
        t_c_dfs = np.linspace(0.0, T_dfs, 121)
        u_dfs = fn_dfs(t_c_dfs, T_dfs)
        t_c_br = np.linspace(0.0, T_bright, 121)
        u_br = fn_bright(t_c_br, T_bright)

        for det in det_ens:
            H_B_real, H_B_mat, H_B_eig, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
            rho0_th = thermal_gibbs_state(H_B_real, tr, omega_0=OMEGA_0)

            sd = _run_spline_drive_stage(rho0_th, H_B_real, H_B_mat, v_dfs, u_dfs, t_c_dfs, c_hyb, opts)
            preps_dfs.append({
                "rho_charged": sd["rho_end"], "W_charge": sd["W_ext"],
                "H_B_real": H_B_real, "H_B_mat": H_B_mat, "H_B_eigvals": H_B_eig,
            })

            sb = _run_spline_drive_stage(rho0_th, H_B_real, H_B_mat, v_bright, u_br, t_c_br, c_hyb, opts)
            preps_bright.append({
                "rho_charged": sb["rho_end"], "W_charge": sb["W_ext"],
                "H_B_real": H_B_real, "H_B_mat": H_B_mat, "H_B_eigvals": H_B_eig,
            })

        # Baselines at temperature T_ratio
        pas_dfs = _eval_kms_ensemble(
            f"S1_pas_dfs_{t_tag}", preps_dfs, 0.0, tr, "flat", "global_unified", None, None, None,
            f"Passive DFS baseline at T_ratio={tk}",
        )
        pas_br = _eval_kms_ensemble(
            f"S1_pas_bright_{t_tag}", preps_bright, 0.0, tr, "flat", "local",
            pas_dfs["W_hold_mean"], pas_dfs["W_hold_std"], None,
            f"Bright J=0 passive hold baseline at T_ratio={tk}",
        )
        # Log Bright J=0 explicitly with its regime label fix
        wp, sp = pas_dfs["W_hold_mean"], pas_dfs["W_hold_std"]
        wb = pas_br["W_hold_mean"]
        print(f"  [baselines ] DFS_passive={wp:.4f}±{sp:.4f} | Bright_J0={wb:.4f}±{pas_br['W_hold_std']:.4f}")

        results[tk] = {
            "passive_dfs": pas_dfs,
            "passive_bright": pas_br,
            "ohmic": {},
            "one_over_f": {},
        }

        for spec in ("ohmic", "one_over_f"):
            s_tag = "ohm" if spec == "ohmic" else "1f"
            for jg in J_GRID:
                jk = f"{jg:.2f}"
                j_tag = f"J{int(round(jg * 100)):03d}"
                res = _eval_kms_ensemble(
                    f"S1_{s_tag}_{t_tag}_{j_tag}", preps_dfs, jg, tr, spec, "global_unified",
                    wp, sp, wb, f"{spec} KMS Unified J={jg:.2f}, T_ratio={tk}",
                )
                results[tk][spec][jk] = res
                print(
                    f"  [{spec:10s} J={jg:.2f}] W={res['W_hold_mean']:.4f} "
                    f"net_dfs={res['Delta_W_net_cons_dfs']:+.4f} net_br={res['Delta_W_net_cons_bright']:+.4f} "
                    f"sig={res['sigma_reduction']:.2f}x Sig={res['Sigma_min']:+.4f}"
                )

                if tr in (0.10, 0.35, 0.75) and jg in (0.25, 0.40):
                    rsec = _eval_kms_ensemble(
                        f"S1_sec_{s_tag}_{t_tag}_{j_tag}", preps_dfs, jg, tr, spec, "global_full_secular",
                        wp, sp, wb, f"{spec} KMS Full-Secular cross-check J={jg:.2f}, T={tk}",
                    )
                    secular_checks[f"{spec}_{tk}_{jk}"] = rsec

    # Compute T_crit (exact linear crossing) and J_gap*(T) for each spectrum & J_gap
    summary: dict[str, Any] = {"ohmic": {}, "one_over_f": {}}
    for spec in ("ohmic", "one_over_f"):
        t_crit_dfs_by_J = {}
        t_crit_br_by_J = {}
        best_J_by_T = {}
        for jg in J_GRID:
            jk = f"{jg:.2f}"
            ys_dfs = [results[f"{tr:.2f}"][spec][jk]["Delta_W_net_cons_dfs"] for tr in T_GRID]
            ys_br = [results[f"{tr:.2f}"][spec][jk]["Delta_W_net_cons_bright"] for tr in T_GRID]
            t_crit_dfs_by_J[jk] = _interp_zero_crossing(T_GRID, ys_dfs)
            t_crit_br_by_J[jk] = _interp_zero_crossing(T_GRID, ys_br)

        for tr in T_GRID:
            tk = f"{tr:.2f}"
            best_jk = max(J_GRID, key=lambda j: results[tk][spec][f"{j:.2f}"]["Delta_W_net_cons_dfs"])
            # Also track best strictly below crossing (J_gap < 0.50)
            best_below = max([j for j in J_GRID if j < 0.50], key=lambda j: results[tk][spec][f"{j:.2f}"]["Delta_W_net_cons_dfs"])
            best_J_by_T[tk] = {
                "best_J_all": best_jk,
                "best_net_dfs_all": results[tk][spec][f"{best_jk:.2f}"]["Delta_W_net_cons_dfs"],
                "best_J_below_crit": best_below,
                "best_net_dfs_below": results[tk][spec][f"{best_below:.2f}"]["Delta_W_net_cons_dfs"],
            }
        summary[spec] = {
            "T_crit_vs_passive_dfs": t_crit_dfs_by_J,
            "T_crit_vs_bright_J0": t_crit_br_by_J,
            "optimal_J_by_T": best_J_by_T,
        }
        print(f"\nSummary [{spec}]:")
        print("  T_crit vs passive DFS:", t_crit_dfs_by_J)
        print("  T_crit vs Bright J=0:", t_crit_br_by_J)

    out = {
        "T_grid": T_GRID,
        "J_grid": J_GRID,
        "tau_hold": TAU_HOLD,
        "leak_ratio": LEAK_RATIO,
        "results": results,
        "secular_checks": secular_checks,
        "summary": summary,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nStage 1 finished in {time.perf_counter() - t0:.2f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_stage1()
