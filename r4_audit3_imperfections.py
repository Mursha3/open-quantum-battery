"""
Round 4 — Audit 3: Hardware Imperfections of the Gap Mechanism H_gap.

Evaluates 50 random qubit detuning realizations delta_omega_i in [-3%, +3%] omega_0 (seed=4300)
at N=4, tau_hold=6.0, J_gap=0.25, quench switching, for BOTH r_leak = 0.0 and r_leak = 0.10:
  1. XXZ anisotropy Delta_gap in [0.70, 0.85, 0.95, 1.00, 1.05, 1.15, 1.30]
     + pure_zz (J_gap=0.25) and pure_xx (J_gap=0.25 and 0.50) controls
  2. Bond calibration disorder delta_J_gap in [0.00, 0.05, 0.10]
  3. Inter-dimer cross-talk J_cross / J_gap in [0.00, 0.05, 0.10, 0.20] on bridge (1,2)
     at BOTH Delta_gap=1.00 and Delta_gap=0.85
  4. Combined worst-case stress test (Delta_gap=0.85, delta_J_gap=10%, J_cross/J_gap=0.20)
  5. Global Unified ME cross-check on key imperfection points at r_leak=0.10 (first 10 realizations).

Validates realization 0 of every point via validate_round4_thermo and saves to experiments_round4.csv.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

from sim import OMEGA_0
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
OUT_JSON = os.path.join(RESULTS_R4_DIR, "audit3_imperfections.json")

TAU_HOLD = 6.0
J_NOM = 0.25
N_REALIZATIONS = 50
DELTA_GRID = [0.70, 0.85, 0.95, 1.00, 1.05, 1.15, 1.30]
DJ_GRID = [0.0, 0.05, 0.10]
CROSS_GRID = [0.0, 0.05, 0.10, 0.20]


def make_imperfection_ensemble(seed: int = 4300, n_members: int = N_REALIZATIONS) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    detunings = rng.uniform(-0.03 * OMEGA_0, 0.03 * OMEGA_0, size=(n_members, 4)).tolist()
    # Normalized uniform perturbations in [-1, 1] per dimer bond (2 bonds for N=4 dimers)
    bond_u = rng.uniform(-1.0, 1.0, size=(n_members, 2)).tolist()
    return {"detunings": detunings, "bond_u": bond_u}


def _eval_imperfection(
    exp_id: str,
    preps: list[dict[str, Any]],
    bond_u: list[list[float]],
    r_leak: float,
    *,
    J_gap: float = J_NOM,
    Delta_gap: float = 1.0,
    mode: str = "xxz",
    delta_J_gap: float = 0.0,
    J_cross_ratio: float = 0.0,
    me_mode: str = "local",
    wp_ref: float | None = None,
    sp_ref: float | None = None,
    notes: str = "",
    tag_group: str = "audit3",
) -> dict[str, Any]:
    whs, wexts, wons, woffs, qs, qas, qds, fls, qps = [], [], [], [], [], [], [], [], []
    step_conv_err = 0.0
    j_cross = float(J_cross_ratio) * float(J_gap)

    for idx, pr in enumerate(preps):
        b_sc = None
        if delta_J_gap > 0.0:
            b_sc = [1.0 + float(delta_J_gap) * float(u) for u in bond_u[idx]]
        H_gap = build_gap_hamiltonian(
            4,
            topology="dimers",
            J_gap=J_gap,
            Delta_gap=Delta_gap,
            mode=mode,
            bond_scales=b_sc,
            J_cross=j_cross,
        )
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
            n_flat=161,
            store_states=(idx == 0),
        )
        if idx == 0:
            passed, rep = validate_round4_thermo(sim, first_law_tol=1e-5, check_convergence=True)
            if not passed:
                raise RuntimeError(f"Audit 3 {exp_id} failed validation: {rep['failures']}")
            step_conv_err = float(rep["step_conv_err"])
        elif sim["metrics"]["first_law_err"] >= 1e-5:
            raise RuntimeError(f"Audit 3 {exp_id} First-Law error {sim['metrics']['first_law_err']:.3e} >= 1e-5")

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
    wp = wh_mean if wp_ref is None else float(wp_ref)
    dw = wh_mean - wp
    dw_net = dw - wext_mean
    dw_net_cons = dw - max(0.0, wext_mean)
    sig_red = (float(sp_ref) / wh_std) if (sp_ref is not None and wh_std > 1e-9) else 1.0
    max_fl = float(np.max(fls))

    row = {
        "exp_id": exp_id,
        "audit": "audit3_imperfections",
        "N": 4,
        "me_mode": me_mode,
        "topology": f"dimers_{mode}",
        "J_gap": round(J_gap, 6),
        "Delta_gap": round(Delta_gap, 4),
        "tau_ramp": 0.0,
        "r_leak": round(r_leak, 4),
        "delta_J_gap": round(delta_J_gap, 4),
        "J_cross_ratio": round(J_cross_ratio, 4),
        "W_hold_mean": round(wh_mean, 6),
        "W_hold_std": round(wh_std, 6),
        "W_hold_passive": round(wp, 6),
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
        "max_Qdot_pos": f"{float(np.max(qps)):.3e}",
        "step_conv_err": f"{step_conv_err:.5f}",
        "validated": True,
        "notes": notes,
        "params_json": json.dumps({
            "group": tag_group, "mode": mode, "J_gap": J_gap, "Delta_gap": Delta_gap,
            "delta_J_gap": delta_J_gap, "J_cross_ratio": J_cross_ratio, "n_ens": len(preps),
        }),
    }
    save_experiment_r4(CSV_R4_PATH, row)

    return {
        "exp_id": exp_id,
        "mode": mode,
        "J_gap": float(J_gap),
        "Delta_gap": float(Delta_gap),
        "delta_J_gap": float(delta_J_gap),
        "J_cross_ratio": float(J_cross_ratio),
        "me_mode": me_mode,
        "n_ens": len(preps),
        "W_hold_mean": wh_mean,
        "W_hold_std": wh_std,
        "W_hold_min": float(np.min(whs)),
        "dW_raw": float(dw),
        "W_ext_mean": wext_mean,
        "Delta_W_net": float(dw_net),
        "Delta_W_net_cons": float(dw_net_cons),
        "sigma_reduction": float(sig_red),
        "max_first_law_err": max_fl,
        "step_conv_err": step_conv_err,
    }


def run_audit3() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R4_DIR, exist_ok=True)
    ens = make_imperfection_ensemble(seed=4300, n_members=N_REALIZATIONS)
    detunings = ens["detunings"]
    bond_u = ens["bond_u"]

    all_res: dict[str, dict[str, Any]] = {}
    global_checks: dict[str, Any] = {}

    for r_leak in (0.0, 0.10):
        rk = f"{r_leak:.2f}"
        r_tag = f"r{int(round(r_leak * 100)):02d}"
        print(f"\n=== Audit 3 (50 realizations): r_leak = {rk} ===")
        preps = [prepare_dfs_charged_state(4, leak_ratio=r_leak, detunings=det) for det in detunings]

        pas = _eval_imperfection(
            f"A3_passive_{r_tag}", preps, bond_u, r_leak, J_gap=0.0,
            notes=f"Passive 50-realization baseline (r={rk})", tag_group="passive",
        )
        wp, sp = pas["W_hold_mean"], pas["W_hold_std"]
        print(f"  [passive    ] W_hold={wp:.4f}±{sp:.4f}")

        xxz_res: dict[str, Any] = {}
        for dlt in DELTA_GRID:
            dk = f"{dlt:.2f}"
            res = _eval_imperfection(
                f"A3_xxz_{r_tag}_D{int(round(dlt * 100)):03d}", preps, bond_u, r_leak,
                Delta_gap=dlt, wp_ref=wp, sp_ref=sp,
                notes=f"XXZ anisotropy Delta_gap={dlt:.2f}, J_gap=0.25, r={rk}", tag_group="xxz",
            )
            xxz_res[dk] = res
            print(
                f"  [XXZ D={dlt:4.2f}] W={res['W_hold_mean']:.4f}±{res['W_hold_std']:.4f} "
                f"W_ext={res['W_ext_mean']:+.4f} net_c={res['Delta_W_net_cons']:+.4f} sig={res['sigma_reduction']:.2f}x"
            )

        ctrl_res = {}
        for cname, c_mod, c_j in [("pure_zz", "pure_zz", J_NOM), ("pure_xx", "pure_xx", J_NOM), ("pure_xx_2J", "pure_xx", 2 * J_NOM)]:
            res = _eval_imperfection(
                f"A3_{cname}_{r_tag}", preps, bond_u, r_leak, J_gap=c_j, Delta_gap=0.0, mode=c_mod,
                wp_ref=wp, sp_ref=sp, notes=f"Control {cname} (J={c_j:.2f}, r={rk})", tag_group="controls",
            )
            ctrl_res[cname] = res
            print(
                f"  [{cname:10s}] W={res['W_hold_mean']:.4f}±{res['W_hold_std']:.4f} "
                f"W_ext={res['W_ext_mean']:+.4f} net_c={res['Delta_W_net_cons']:+.4f} sig={res['sigma_reduction']:.2f}x"
            )

        dj_res: dict[str, Any] = {}
        for dj in DJ_GRID:
            djk = f"{dj:.2f}"
            res = _eval_imperfection(
                f"A3_bond_{r_tag}_dJ{int(round(dj * 100)):02d}", preps, bond_u, r_leak,
                delta_J_gap=dj, wp_ref=wp, sp_ref=sp,
                notes=f"Bond calibration disorder delta_J_gap={dj*100:.0f}%, J=0.25, r={rk}", tag_group="bond_disorder",
            )
            dj_res[djk] = res
            print(
                f"  [dJ={dj*100:4.0f}%   ] W={res['W_hold_mean']:.4f}±{res['W_hold_std']:.4f} "
                f"net_c={res['Delta_W_net_cons']:+.4f} sig={res['sigma_reduction']:.2f}x"
            )

        cross_d10: dict[str, Any] = {}
        cross_d085: dict[str, Any] = {}
        for cr in CROSS_GRID:
            ck = f"{cr:.2f}"
            r10 = _eval_imperfection(
                f"A3_cross_D100_{r_tag}_c{int(round(cr * 100)):02d}", preps, bond_u, r_leak,
                Delta_gap=1.00, J_cross_ratio=cr, wp_ref=wp, sp_ref=sp,
                notes=f"Cross-talk J_cross/J={cr:.2f} at Delta=1.00, r={rk}", tag_group="cross_D100",
            )
            r085 = _eval_imperfection(
                f"A3_cross_D085_{r_tag}_c{int(round(cr * 100)):02d}", preps, bond_u, r_leak,
                Delta_gap=0.85, J_cross_ratio=cr, wp_ref=wp, sp_ref=sp,
                notes=f"Cross-talk J_cross/J={cr:.2f} at Delta=0.85, r={rk}", tag_group="cross_D085",
            )
            cross_d10[ck] = r10
            cross_d085[ck] = r085
            print(
                f"  [cross={cr:4.2f}] D1.0: net_c={r10['Delta_W_net_cons']:+.4f} sig={r10['sigma_reduction']:.2f}x | "
                f"D0.85: net_c={r085['Delta_W_net_cons']:+.4f} sig={r085['sigma_reduction']:.2f}x"
            )

        comb = _eval_imperfection(
            f"A3_combined_{r_tag}", preps, bond_u, r_leak,
            Delta_gap=0.85, delta_J_gap=0.10, J_cross_ratio=0.20, wp_ref=wp, sp_ref=sp,
            notes=f"Combined hardware stress (Delta=0.85, dJ=10%, cross=20%, r={rk})", tag_group="combined",
        )
        print(
            f"  [COMBINED  ] W={comb['W_hold_mean']:.4f}±{comb['W_hold_std']:.4f} "
            f"net_c={comb['Delta_W_net_cons']:+.4f} sig={comb['sigma_reduction']:.2f}x"
        )

        all_res[rk] = {
            "passive": pas,
            "xxz": xxz_res,
            "controls": ctrl_res,
            "bond_disorder": dj_res,
            "cross_D100": cross_d10,
            "cross_D085": cross_d085,
            "combined": comb,
        }

        if r_leak == 0.10:
            print("\n=== Audit 3 Global Unified ME cross-check (r=0.10, 10 realizations) ===")
            preps_10 = preps[:10]
            pas_g = _eval_imperfection(
                "A3_glob_passive_r10", preps_10, bond_u[:10], 0.10, J_gap=0.0, me_mode="global_unified",
                notes="Global Unified passive baseline (10 real, r=0.10)", tag_group="global_check",
            )
            wp_g, sp_g = pas_g["W_hold_mean"], pas_g["W_hold_std"]
            g_cases = [
                ("D0.70", dict(Delta_gap=0.70, mode="xxz", delta_J_gap=0.0, J_cross_ratio=0.0)),
                ("D1.00", dict(Delta_gap=1.00, mode="xxz", delta_J_gap=0.0, J_cross_ratio=0.0)),
                ("D1.30", dict(Delta_gap=1.30, mode="xxz", delta_J_gap=0.0, J_cross_ratio=0.0)),
                ("pure_zz", dict(Delta_gap=0.0, mode="pure_zz", delta_J_gap=0.0, J_cross_ratio=0.0)),
                ("pure_xx", dict(Delta_gap=0.0, mode="pure_xx", delta_J_gap=0.0, J_cross_ratio=0.0)),
                ("cross_020", dict(Delta_gap=1.00, mode="xxz", delta_J_gap=0.0, J_cross_ratio=0.20)),
                ("combined", dict(Delta_gap=0.85, mode="xxz", delta_J_gap=0.10, J_cross_ratio=0.20)),
            ]
            global_checks["passive"] = pas_g
            for gk, kw in g_cases:
                rg = _eval_imperfection(
                    f"A3_glob_{gk.replace('.', '')}_r10", preps_10, bond_u[:10], 0.10,
                    me_mode="global_unified", wp_ref=wp_g, sp_ref=sp_g,
                    notes=f"Global Unified cross-check {gk} (10 real, r=0.10)", tag_group="global_check", **kw,
                )
                global_checks[gk] = rg
                print(
                    f"  [G_UNI {gk:9s}] W={rg['W_hold_mean']:.4f}±{rg['W_hold_std']:.4f} "
                    f"net_c={rg['Delta_W_net_cons']:+.4f} sig={rg['sigma_reduction']:.2f}x"
                )

    out = {
        "N": 4,
        "J_nom": J_NOM,
        "n_realizations": N_REALIZATIONS,
        "delta_grid": DELTA_GRID,
        "dJ_grid": DJ_GRID,
        "cross_grid": CROSS_GRID,
        "results": all_res,
        "global_crosscheck_r10": global_checks,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nAudit 3 finished in {time.perf_counter() - t0:.2f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_audit3()
