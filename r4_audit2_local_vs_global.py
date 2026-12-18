"""
Round 4 — Audit 2: Local vs Global (Secular & Unified) Master Equation Thermodynamic Stress-Test.

Compares directly on N=4, tau_hold=6.0, 5-member detuning ensemble (seed=3200):
  - local_me (standard local Lindblad)
  - global_unified (cluster_tol=0.15, T=0 detailed-balance downhill relaxation + eigenbasis pure dephasing)
  - global_full_secular (cluster_tol=1e-6, strict Bohr separation guaranteeing Qdot(t) <= 0)
across J_gap in [0.0, 0.05, 0.10, 0.25, 0.50, 1.0] and r_leak in [0.0, 0.10, 0.20, 0.50].

Also runs diagnostic controls:
  - global_with_z_relax (include_z_relax=True, allowing |T0> -> |S> downhill transitions via z-bath)
    at r in [0.10, 0.50] across J_gap in [0.05, 0.10, 0.25, 0.50, 1.0],
  - ferromagnetic J_gap = -0.25 in Global ME vs Local ME at r in [0.0, 0.10].
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

from exp2_leaky_dfs import make_detuning_ensemble
from sim_r4 import (
    build_gap_hamiltonian,
    prepare_dfs_charged_state,
    save_experiment_r4,
    simulate_hold_thermo,
)
from validator import validate_round4_thermo

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R4_PATH = os.path.join(PROJECT_DIR, "experiments_round4.csv")
RESULTS_R4_DIR = os.path.join(PROJECT_DIR, "results_r4")
OUT_JSON = os.path.join(RESULTS_R4_DIR, "audit2_me.json")

TAU_HOLD = 6.0
R_LIST = [0.0, 0.10, 0.20, 0.50]
J_LIST = [0.0, 0.05, 0.10, 0.25, 0.50, 1.0]


def _eval_me_point(
    exp_id: str,
    preps: list[dict[str, Any]],
    J_gap: float,
    r_leak: float,
    me_mode: str,
    w_passive_mean: float | None,
    std_passive: float | None,
    notes: str,
    *,
    include_z_relax: bool = False,
    tag_group: str = "audit2_main",
) -> dict[str, Any]:
    H_gap = build_gap_hamiltonian(4, topology="dimers", J_gap=J_gap, Delta_gap=1.0)
    whs, wexts, wons, woffs, qs, qas, qds, fls, qps = [], [], [], [], [], [], [], [], []
    step_conv_err = 0.0

    for idx, pr in enumerate(preps):
        sim = simulate_hold_thermo(
            pr["rho_charged"],
            pr["H_B_real"],
            pr["H_B_mat"],
            pr["H_B_eigvals"],
            H_gap,
            tau_hold=TAU_HOLD,
            tau_ramp=0.0,
            n_qubits=4,
            leak_ratio=r_leak,
            me_mode=me_mode,
            global_cluster_tol=0.15,
            include_z_relax=include_z_relax,
            store_states=(idx == 0),
        )
        if idx == 0:
            check_2nd = (me_mode == "global_full_secular" and not include_z_relax)
            passed, rep = validate_round4_thermo(
                sim, first_law_tol=1e-5, check_convergence=True, check_second_law=check_2nd
            )
            if not passed:
                raise RuntimeError(f"Audit 2 {exp_id} failed validation: {rep['failures']}")
            step_conv_err = float(rep["step_conv_err"])
        elif sim["metrics"]["first_law_err"] >= 1e-5:
            raise RuntimeError(f"Audit 2 {exp_id} First-Law error {sim['metrics']['first_law_err']:.3e} >= 1e-5")

        m = sim["metrics"]
        whs.append(m["W_hold"])
        wexts.append(m["W_ext"])
        wons.append(m["W_on"])
        woffs.append(m["W_off"])
        qs.append(m["Q_total"])
        qas.append(m["Q_amp"])
        qds.append(m["Q_deph"])
        fls.append(m["first_law_err"])
        qps.append(m["max_Qdot_pos"])

    wh_mean = float(np.mean(whs))
    wh_std = float(np.std(whs))
    wext_mean = float(np.mean(wexts))
    wp_ref = wh_mean if w_passive_mean is None else float(w_passive_mean)
    dw = wh_mean - wp_ref
    dw_net = dw - wext_mean
    dw_net_cons = dw - max(0.0, wext_mean)
    sig_red = (float(std_passive) / wh_std) if (std_passive is not None and wh_std > 1e-9) else 1.0
    max_fl = float(np.max(fls))
    max_qp = float(np.max(qps))

    me_label = f"{me_mode}+zrel" if include_z_relax else me_mode
    row = {
        "exp_id": exp_id,
        "audit": "audit2_me",
        "N": 4,
        "me_mode": me_label,
        "topology": "dimers",
        "J_gap": round(J_gap, 6),
        "Delta_gap": 1.0,
        "tau_ramp": 0.0,
        "r_leak": round(r_leak, 4),
        "delta_J_gap": 0.0,
        "J_cross_ratio": 0.0,
        "W_hold_mean": round(wh_mean, 6),
        "W_hold_std": round(wh_std, 6),
        "W_hold_passive": round(wp_ref, 6),
        "W_ext_mean": round(wext_mean, 6),
        "W_on_mean": round(float(np.mean(wons)), 6),
        "W_off_mean": round(float(np.mean(woffs)), 6),
        "Q_total_mean": round(float(np.mean(qs)), 6),
        "Q_amp_mean": round(float(np.mean(qas)), 6),
        "Q_deph_mean": round(float(np.mean(qds)), 6),
        "Delta_W_net": round(dw_net, 6),
        "Delta_W_net_cons": round(dw_net_cons, 6),
        "sigma_reduction": round(sig_red, 4),
        "first_law_err": f"{max_fl:.3e}",
        "max_Qdot_pos": f"{max_qp:.3e}",
        "step_conv_err": f"{step_conv_err:.5f}",
        "validated": True,
        "notes": notes,
        "params_json": json.dumps({"group": tag_group, "me_mode": me_label, "J_gap": J_gap, "r_leak": r_leak}),
    }
    save_experiment_r4(CSV_R4_PATH, row)

    return {
        "exp_id": exp_id,
        "me_mode": me_label,
        "J_gap": float(J_gap),
        "r_leak": float(r_leak),
        "W_hold_mean": wh_mean,
        "W_hold_std": wh_std,
        "dW_raw": float(dw),
        "W_ext_mean": wext_mean,
        "Q_total_mean": float(np.mean(qs)),
        "Q_amp_mean": float(np.mean(qas)),
        "Q_deph_mean": float(np.mean(qds)),
        "Delta_W_net": float(dw_net),
        "Delta_W_net_cons": float(dw_net_cons),
        "sigma_reduction": float(sig_red),
        "max_first_law_err": max_fl,
        "max_Qdot_pos": max_qp,
        "step_conv_err": step_conv_err,
    }


def run_audit2() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R4_DIR, exist_ok=True)
    det_ens = make_detuning_ensemble(seed=3200, n_members=5)

    results: dict[str, dict[str, dict[str, Any]]] = {}
    zrel_diag: dict[str, dict[str, Any]] = {}
    ferro_diag: dict[str, Any] = {}

    for r_leak in R_LIST:
        rk = f"{r_leak:.2f}"
        r_tag = f"r{int(round(r_leak * 100)):02d}"
        print(f"\n=== Audit 2: r_leak = {rk} ===")
        preps = [prepare_dfs_charged_state(4, leak_ratio=r_leak, detunings=det) for det in det_ens]
        results[rk] = {"local": {}, "global_unified": {}, "global_full_secular": {}}

        # Compute J=0 passive baseline separately for Local and Full-Secular?
        # Wait: physically, at J=0 in detuning ensemble, the true Local/Unified baseline has passive W_hold(J=0) = wp_loc,
        # which should be used as the common reference for gap advantage over passive J=0 hold (and also track wp_mode).
        # Let's compute J=0 for each mode first, using Local/Unified J=0 as the physical passive DFS reference.
        p_loc = _eval_me_point(
            f"A2_local_{r_tag}_J000", preps, 0.0, r_leak, "local", None, None,
            f"Local ME J=0 baseline (r={rk})",
        )
        wp_ref = p_loc["W_hold_mean"]
        sp_ref = p_loc["W_hold_std"]
        results[rk]["local"]["0.00"] = p_loc

        for mode_key, me_name, short in [
            ("global_unified", "global_unified", "guni"),
            ("global_full_secular", "global_full_secular", "gsec"),
        ]:
            p_g = _eval_me_point(
                f"A2_{short}_{r_tag}_J000", preps, 0.0, r_leak, me_name, wp_ref, sp_ref,
                f"{me_name} J=0 reference (r={rk})",
            )
            results[rk][mode_key]["0.00"] = p_g

        for jg in J_LIST[1:]:
            jk = f"{jg:.2f}"
            j_tag = f"J{int(round(jg * 100)):03d}"
            for mode_key, me_name, short in [
                ("local", "local", "local"),
                ("global_unified", "global_unified", "guni"),
                ("global_full_secular", "global_full_secular", "gsec"),
            ]:
                res = _eval_me_point(
                    f"A2_{short}_{r_tag}_{j_tag}", preps, jg, r_leak, me_name, wp_ref, sp_ref,
                    f"{me_name} J_gap={jg:.2f}, r={rk}",
                )
                results[rk][mode_key][jk] = res
            rl = results[rk]["local"][jk]
            ru = results[rk]["global_unified"][jk]
            rs = results[rk]["global_full_secular"][jk]
            print(
                f"  J={jg:4.2f} | LOC: net_c={rl['Delta_W_net_cons']:+.4f} Q={rl['Q_total_mean']:+.3f} (Qd={rl['Q_deph_mean']:+.3f}) | "
                f"G_UNI: net_c={ru['Delta_W_net_cons']:+.4f} Q={ru['Q_total_mean']:+.3f} Qp={ru['max_Qdot_pos']:.1e} | "
                f"G_SEC: net_c={rs['Delta_W_net_cons']:+.4f} Q={rs['Q_total_mean']:+.3f} Qp={rs['max_Qdot_pos']:.1e}"
            )

        # Diagnostic: z-relaxation channel in Global Unified ME at r in [0.10, 0.50]
        if r_leak in (0.10, 0.50):
            zrel_diag[rk] = {}
            for jg in J_LIST[1:]:
                jk = f"{jg:.2f}"
                j_tag = f"J{int(round(jg * 100)):03d}"
                rz = _eval_me_point(
                    f"A2_gzrel_{r_tag}_{j_tag}", preps, jg, r_leak, "global_unified", wp_ref, sp_ref,
                    f"Global Unified + z-bath downhill relaxation J={jg:.2f}, r={rk}",
                    include_z_relax=True, tag_group="audit2_zrel",
                )
                zrel_diag[rk][jk] = rz

        # Diagnostic: ferromagnetic J=-0.25 in Global Unified ME at r in [0.0, 0.10]
        if r_leak in (0.0, 0.10):
            ferro_diag[rk] = {
                "local": _eval_me_point(
                    f"A2_ferro_local_{r_tag}_Jm025", preps, -0.25, r_leak, "local", wp_ref, sp_ref,
                    f"Ferro J=-0.25 Local ME (r={rk})", tag_group="audit2_ferro",
                ),
                "global_unified": _eval_me_point(
                    f"A2_ferro_guni_{r_tag}_Jm025", preps, -0.25, r_leak, "global_unified", wp_ref, sp_ref,
                    f"Ferro J=-0.25 Global Unified ME (r={rk})", tag_group="audit2_ferro",
                ),
            }

    out = {
        "r_list": R_LIST,
        "J_list": J_LIST,
        "results": results,
        "zrel_diag": zrel_diag,
        "ferro_diag": ferro_diag,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nAudit 2 finished in {time.perf_counter() - t0:.2f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_audit2()
