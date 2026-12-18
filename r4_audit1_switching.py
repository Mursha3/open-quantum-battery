"""
Round 4 — Audit 1: Full Switching Work & Ramp Thermodynamic Audit.

Tests N=4, tau_hold=6.0, 5-member detuning ensemble (seed=3200, [-3%, +3%] omega_0),
local leak ratios r in [0.0, 0.05, 0.10, 0.20, 0.50]:
  1. Passive baseline for all r
  2. Autopsy of Round 3's exact ferromagnetic protocol (J_eff ≈ -0.657, tau_ramp=0.50) +
     ferromagnetic quench controls (J_gap in [-0.10, -0.25, -0.50] at r in [0.0, 0.10, 0.50])
  3. Antiferromagnetic quench 2D grid: J_gap in [0.05, 0.10, 0.25, 0.50, 1.0] x r (25 points)
  4. Smooth C^1 ramp sweep: tau_ramp in [0.05, 0.20, 0.50, 1.0] x r at J_gap=0.25,
     plus J_gap in [0.10, 0.50] at r in [0.0, 0.10, 0.50].

Verifies First Law |Delta_E_total - (W_ext + Q_total)| < 1e-5 and 2x convergence on every point.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

from exp2_leaky_dfs import LEAK_RATIOS, make_detuning_ensemble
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
OUT_JSON = os.path.join(RESULTS_R4_DIR, "audit1_switching.json")
R3_EXP2_JSON = os.path.join(PROJECT_DIR, "results_r3", "exp2_leaky_dfs.json")

TAU_HOLD = 6.0
J_GRID = [0.05, 0.10, 0.25, 0.50, 1.0]
RAMP_GRID = [0.05, 0.20, 0.50, 1.0]


def _eval_ensemble(
    exp_id: str,
    preps: list[dict[str, Any]],
    J_gap: float,
    tau_ramp: float,
    r_leak: float,
    w_passive_mean: float | None,
    std_passive: float | None,
    notes: str,
    *,
    tag_group: str = "audit1",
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
            tau_ramp=tau_ramp,
            n_qubits=4,
            leak_ratio=r_leak,
            me_mode="local",
            store_states=(idx == 0),
        )
        if idx == 0:
            passed, rep = validate_round4_thermo(sim, first_law_tol=1e-5, check_convergence=True)
            if not passed:
                raise RuntimeError(f"Audit 1 {exp_id} failed validation: {rep['failures']}")
            step_conv_err = float(rep["step_conv_err"])
        elif sim["metrics"]["first_law_err"] >= 1e-5:
            raise RuntimeError(
                f"Audit 1 {exp_id} member {idx} First-Law error {sim['metrics']['first_law_err']:.3e} >= 1e-5"
            )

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

    row = {
        "exp_id": exp_id,
        "audit": "audit1_switching",
        "N": 4,
        "me_mode": "local",
        "topology": "dimers",
        "J_gap": round(J_gap, 6),
        "Delta_gap": 1.0,
        "tau_ramp": round(tau_ramp, 4),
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
        "max_Qdot_pos": f"{float(np.max(qps)):.3e}",
        "step_conv_err": f"{step_conv_err:.5f}",
        "validated": True,
        "notes": notes,
        "params_json": json.dumps({"group": tag_group, "J_gap": J_gap, "tau_ramp": tau_ramp, "r_leak": r_leak}),
    }
    save_experiment_r4(CSV_R4_PATH, row)

    return {
        "exp_id": exp_id,
        "J_gap": float(J_gap),
        "tau_ramp": float(tau_ramp),
        "r_leak": float(r_leak),
        "W_hold_mean": wh_mean,
        "W_hold_std": wh_std,
        "dW_raw": float(dw),
        "W_ext_mean": wext_mean,
        "W_on_mean": float(np.mean(wons)),
        "W_off_mean": float(np.mean(woffs)),
        "Q_total_mean": float(np.mean(qs)),
        "Q_amp_mean": float(np.mean(qas)),
        "Q_deph_mean": float(np.mean(qds)),
        "Delta_W_net": float(dw_net),
        "Delta_W_net_cons": float(dw_net_cons),
        "sigma_reduction": float(sig_red),
        "max_first_law_err": max_fl,
        "max_Qdot_pos": float(np.max(qps)),
        "step_conv_err": step_conv_err,
    }


def run_audit1() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R4_DIR, exist_ok=True)
    # Fresh Round 4 CSV at start of Audit 1
    if os.path.exists(CSV_R4_PATH):
        os.remove(CSV_R4_PATH)

    # Load exact Round 3 Heisenberg amplitudes for faithful autopsy
    r3_amps = {}
    if os.path.exists(R3_EXP2_JSON):
        with open(R3_EXP2_JSON, "r", encoding="utf-8") as f:
            r3_data = json.load(f)
        # Note: exp2_leaky_dfs JSON didn't dump amp, so load from experiments_round3.csv
    import csv as _csv
    with open(os.path.join(PROJECT_DIR, "experiments_round3.csv"), "r", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            if "heis_gap" in row["exp_id"]:
                r_str = f"{float(row['param_x']):.2f}"
                r3_amps[r_str] = float(json.loads(row["params_json"])["amp"])

    det_ens = make_detuning_ensemble(seed=3200, n_members=5)

    passive_by_r: dict[str, Any] = {}
    r3_autopsy: dict[str, Any] = {}
    ferro_quench: dict[str, Any] = {}
    afm_quench_grid: dict[str, dict[str, Any]] = {}
    ramp_sweep: dict[str, dict[str, Any]] = {}
    ramp_extra: dict[str, Any] = {}

    for r_leak in LEAK_RATIOS:
        rk = f"{r_leak:.2f}"
        r_tag = f"r{int(round(r_leak * 100)):02d}"
        print(f"\n=== Audit 1: r_leak = {rk} ===")
        preps = [prepare_dfs_charged_state(4, leak_ratio=r_leak, detunings=det) for det in det_ens]

        # 1. Passive baseline
        p_res = _eval_ensemble(
            f"A1_passive_{r_tag}", preps, 0.0, 0.0, r_leak, None, None,
            f"Passive DFS baseline (r={rk})", tag_group="passive",
        )
        passive_by_r[rk] = p_res
        wp = p_res["W_hold_mean"]
        sp = p_res["W_hold_std"]
        print(f"  [passive    ] W_hold={wp:.4f}±{sp:.4f} | 1stLaw={p_res['max_first_law_err']:.2e}")

        # 2. Autopsy of Round 3's exact ferromagnetic protocol (amp*(4/6), tau_ramp=0.50)
        amp_r3 = r3_amps.get(rk, -0.985)
        j_eff_r3 = amp_r3 * (4.0 / 6.0)
        aut = _eval_ensemble(
            f"A1_r3_autopsy_{r_tag}", preps, j_eff_r3, 0.50, r_leak, wp, sp,
            f"Autopsy of R3 ferro protocol (amp={amp_r3:.4f}, J={j_eff_r3:.4f}, tau_ramp=0.50)", tag_group="r3_autopsy",
        )
        r3_autopsy[rk] = aut
        print(
            f"  [R3_autopsy ] J={j_eff_r3:+.3f} dW={aut['dW_raw']:+.4f} W_ext={aut['W_ext_mean']:+.4f} "
            f"net={aut['Delta_W_net']:+.4f} (cons={aut['Delta_W_net_cons']:+.4f}) sig_red={aut['sigma_reduction']:.2f}x"
        )

        # Ferro quench controls at r in (0.0, 0.10, 0.50)
        if r_leak in (0.0, 0.10, 0.50):
            for jf in (-0.10, -0.25, -0.50):
                fk = f"{rk}_J{jf:+.2f}"
                fr = _eval_ensemble(
                    f"A1_ferro_{r_tag}_Jm{int(round(abs(jf) * 100)):03d}", preps, jf, 0.0, r_leak, wp, sp,
                    f"Ferromagnetic quench control J_gap={jf:+.2f}, r={rk}", tag_group="ferro_quench",
                )
                ferro_quench[fk] = fr

        # 3. Antiferromagnetic quench 2D grid
        afm_quench_grid[rk] = {}
        for jg in J_GRID:
            jk = f"{jg:.2f}"
            res_q = _eval_ensemble(
                f"A1_quench_{r_tag}_J{int(round(jg * 100)):03d}", preps, jg, 0.0, r_leak, wp, sp,
                f"AFM quench J_gap={jg:.2f}, r={rk}", tag_group="afm_quench",
            )
            afm_quench_grid[rk][jk] = res_q
            print(
                f"  [quench J={jg:.2f}] dW={res_q['dW_raw']:+.4f} W_ext={res_q['W_ext_mean']:+.4f} "
                f"net={res_q['Delta_W_net']:+.4f} cons={res_q['Delta_W_net_cons']:+.4f} "
                f"sig={res_q['sigma_reduction']:.2f}x 1stLaw={res_q['max_first_law_err']:.1e}"
            )

        # 4. Smooth ramp sweep at J_gap = 0.25
        ramp_sweep[rk] = {}
        for tr in RAMP_GRID:
            tk = f"{tr:.2f}"
            res_r = _eval_ensemble(
                f"A1_ramp_J025_{r_tag}_tr{int(round(tr * 100)):03d}", preps, 0.25, tr, r_leak, wp, sp,
                f"Smooth C^1 ramp J_gap=0.25, tau_ramp={tr:.2f}, r={rk}", tag_group="ramp_J025",
            )
            ramp_sweep[rk][tk] = res_r
            print(
                f"  [ramp  tr={tr:.2f}] dW={res_r['dW_raw']:+.4f} W_ext={res_r['W_ext_mean']:+.4f} "
                f"net={res_r['Delta_W_net']:+.4f} cons={res_r['Delta_W_net_cons']:+.4f} "
                f"sig={res_r['sigma_reduction']:.2f}x 1stLaw={res_r['max_first_law_err']:.1e}"
            )

        # Extra ramp checks at J_gap = 0.10 and 0.50 for r in [0.0, 0.10, 0.50]
        if r_leak in (0.0, 0.10, 0.50):
            for j_ex in (0.10, 0.50):
                for tr_ex in (0.05, 0.50):
                    ek = f"{rk}_J{j_ex:.2f}_tr{tr_ex:.2f}"
                    ramp_extra[ek] = _eval_ensemble(
                        f"A1_ramp_J{int(round(j_ex*100)):03d}_{r_tag}_tr{int(round(tr_ex*100)):03d}",
                        preps, j_ex, tr_ex, r_leak, wp, sp,
                        f"Extra ramp check J_gap={j_ex:.2f}, tau_ramp={tr_ex:.2f}, r={rk}",
                        tag_group="ramp_extra",
                    )

    out = {
        "leak_ratios": LEAK_RATIOS,
        "J_grid": J_GRID,
        "ramp_grid": RAMP_GRID,
        "detuning_ensemble": det_ens,
        "passive": passive_by_r,
        "r3_autopsy": r3_autopsy,
        "ferro_quench": ferro_quench,
        "afm_quench_grid": afm_quench_grid,
        "ramp_sweep_J025": ramp_sweep,
        "ramp_extra": ramp_extra,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nAudit 1 finished in {time.perf_counter() - t0:.2f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_audit1()
