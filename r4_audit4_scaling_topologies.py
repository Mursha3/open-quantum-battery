"""
Round 4 — Audit 4: Scaling (N = 2, 4, 6) and Gap Topologies (Dimers, Chain, Ring, All-to-All).

Evaluates 20 random detuning realizations delta_omega_i in [-3%, +3%] omega_0 (seed=4400)
for N in [2, 4, 6], tau_hold=6.0, r_leak in [0.0, 0.10], using 100% exact mesolve:
  1. Equal extensive spectral-norm budget ||H_gap||_op == 1.5 * N * 0.25 (matches dimers at J_gap=0.25)
     across topologies: passive, dimers, chain, ring, all_to_all.
  2. Fixed per-bond coupling J_gap = 0.15 across all topologies (safe below all crossings through N=6 all-to-all).
  3. Ideal singlet product state |S>^{otimes N/2} control at equal-norm budget for N=2, 4, 6
     (separating intrinsic hold scaling from N-dependent charging infidelity).
  4. Global Unified ME cross-check on N=2 and N=4 across all topologies at r_leak=0.10 (first 5 realizations).

Validates realization 0 of every (N, r, norm_mode, topology) point via validate_round4_thermo.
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
OUT_JSON = os.path.join(RESULTS_R4_DIR, "audit4_scaling.json")

TAU_HOLD = 6.0
N_LIST = [2, 4, 6]
TOPOLOGIES = ["dimers", "chain", "ring", "all_to_all"]
N_REAL = 20


def make_detuning_ens_N(n_qubits: int, n_members: int = N_REAL, seed_base: int = 4400) -> list[list[float]]:
    rng = np.random.default_rng(seed_base + n_qubits)
    return rng.uniform(-0.03 * OMEGA_0, 0.03 * OMEGA_0, size=(n_members, n_qubits)).tolist()


def _eval_topo_point(
    exp_id: str,
    preps: list[dict[str, Any]],
    n_qubits: int,
    topology: str,
    r_leak: float,
    *,
    J_gap: float = 0.25,
    norm_budget: float | None = None,
    me_mode: str = "local",
    wp_ref: float | None = None,
    sp_ref: float | None = None,
    notes: str = "",
    tag_group: str = "audit4",
) -> dict[str, Any]:
    H_gap = (
        build_gap_hamiltonian(n_qubits, topology="dimers", J_gap=0.0)
        if topology == "passive"
        else build_gap_hamiltonian(n_qubits, topology=topology, J_gap=J_gap, Delta_gap=1.0, norm_budget=norm_budget)
    )
    # Use slightly leaner grid for N=6 while still verifying 2x convergence < 0.5%
    n_flat = 121 if n_qubits == 6 else 161
    rtol = 1e-7 if n_qubits == 6 else 1e-8
    atol = 1e-9 if n_qubits == 6 else 1e-10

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
            n_qubits=n_qubits,
            leak_ratio=r_leak,
            me_mode=me_mode,
            n_flat=n_flat,
            rtol=rtol,
            atol=atol,
            store_states=(idx == 0),
        )
        if idx == 0:
            passed, rep = validate_round4_thermo(sim, first_law_tol=1e-5, check_convergence=True)
            if not passed:
                raise RuntimeError(f"Audit 4 {exp_id} failed validation: {rep['failures']}")
            step_conv_err = float(rep["step_conv_err"])
        elif sim["metrics"]["first_law_err"] >= 1e-5:
            raise RuntimeError(f"Audit 4 {exp_id} First-Law error {sim['metrics']['first_law_err']:.3e} >= 1e-5")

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

    gap_norm = float(np.max(np.abs(np.linalg.eigvalsh(H_gap.full())))) if H_gap.norm() > 0 else 0.0

    row = {
        "exp_id": exp_id,
        "audit": "audit4_scaling",
        "N": n_qubits,
        "me_mode": me_mode,
        "topology": topology,
        "J_gap": round(J_gap if topology != "passive" else 0.0, 6),
        "Delta_gap": 1.0,
        "tau_ramp": 0.0,
        "r_leak": round(r_leak, 4),
        "delta_J_gap": 0.0,
        "J_cross_ratio": 0.0,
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
            "group": tag_group, "topology": topology, "norm_budget": norm_budget,
            "H_gap_op_norm": gap_norm, "n_ens": len(preps),
        }),
    }
    save_experiment_r4(CSV_R4_PATH, row)

    return {
        "exp_id": exp_id,
        "N": int(n_qubits),
        "topology": topology,
        "me_mode": me_mode,
        "H_gap_op_norm": gap_norm,
        "W_hold_mean": wh_mean,
        "W_hold_std": wh_std,
        "dW_raw": float(dw),
        "W_ext_mean": wext_mean,
        "Delta_W_net": float(dw_net),
        "Delta_W_net_cons": float(dw_net_cons),
        "Delta_W_net_cons_per_N": float(dw_net_cons / n_qubits),
        "Delta_W_net_per_N": float(dw_net / n_qubits),
        "sigma_reduction": float(sig_red),
        "max_first_law_err": max_fl,
        "step_conv_err": step_conv_err,
    }


def run_audit4() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R4_DIR, exist_ok=True)

    equal_norm: dict[str, dict[str, Any]] = {}
    fixed_bond: dict[str, dict[str, Any]] = {}
    ideal_init: dict[str, dict[str, Any]] = {}
    global_topo: dict[str, dict[str, Any]] = {}

    for r_leak in (0.0, 0.10):
        rk = f"{r_leak:.2f}"
        r_tag = f"r{int(round(r_leak * 100)):02d}"
        equal_norm[rk] = {}
        fixed_bond[rk] = {}
        ideal_init[rk] = {}

        for nq in N_LIST:
            nk = str(nq)
            print(f"\n=== Audit 4: N={nq}, r_leak={rk} (20 detuning realizations) ===")
            dets = make_detuning_ens_N(nq, n_members=N_REAL)
            preps = [prepare_dfs_charged_state(nq, leak_ratio=r_leak, detunings=det) for det in dets]
            print(
                f"  Charged state (mean): W_end/N={np.mean([p['W_end'] for p in preps])/nq:.4f}, "
                f"singlet_fid={np.mean([p['singlet_fid_end'] for p in preps]):.4f}, "
                f"dark={np.mean([p['dark_rate_end'] for p in preps]):.4f}"
            )

            # Equal-norm baseline passive
            pas = _eval_topo_point(
                f"A4_eq_passive_N{nq}_{r_tag}", preps, nq, "passive", r_leak, J_gap=0.0,
                notes=f"Passive DFS N={nq}, r={rk}", tag_group="equal_norm",
            )
            wp, sp = pas["W_hold_mean"], pas["W_hold_std"]
            equal_norm[rk][nk] = {"passive": pas}
            fixed_bond[rk][nk] = {"passive": pas}
            print(f"  [passive    ] W={wp:.4f}±{sp:.4f}")

            norm_b = 1.5 * nq * 0.25  # matches exact dimers J_gap=0.25
            for top in TOPOLOGIES:
                res_eq = _eval_topo_point(
                    f"A4_eq_{top}_N{nq}_{r_tag}", preps, nq, top, r_leak,
                    J_gap=0.25, norm_budget=norm_b, wp_ref=wp, sp_ref=sp,
                    notes=f"Equal-norm (||H||_op={norm_b:.2f}) N={nq}, {top}, r={rk}",
                    tag_group="equal_norm",
                )
                equal_norm[rk][nk][top] = res_eq
                res_fb = _eval_topo_point(
                    f"A4_fb_{top}_N{nq}_{r_tag}", preps, nq, top, r_leak,
                    J_gap=0.15, norm_budget=None, wp_ref=wp, sp_ref=sp,
                    notes=f"Fixed-bond J=0.15 N={nq}, {top}, r={rk}",
                    tag_group="fixed_bond",
                )
                fixed_bond[rk][nk][top] = res_fb
                print(
                    f"  [{top:10s}] EQ(norm={res_eq['H_gap_op_norm']:4.2f}): net_c/N={res_eq['Delta_W_net_cons_per_N']:+.4f} sig={res_eq['sigma_reduction']:.2f}x | "
                    f"FB(J=0.15): net_c/N={res_fb['Delta_W_net_cons_per_N']:+.4f} sig={res_fb['sigma_reduction']:.2f}x"
                )

            # Ideal singlet initial-state control (first 10 realizations for speed)
            preps_id = [
                prepare_dfs_charged_state(nq, leak_ratio=r_leak, detunings=det, use_ideal_singlet=True)
                for det in dets[:10]
            ]
            pas_id = _eval_topo_point(
                f"A4_ideal_passive_N{nq}_{r_tag}", preps_id, nq, "passive", r_leak, J_gap=0.0,
                notes=f"Ideal |S>^{{N/2}} passive N={nq}, r={rk}", tag_group="ideal_init",
            )
            ideal_init[rk][nk] = {"passive": pas_id}
            for top in TOPOLOGIES:
                res_id = _eval_topo_point(
                    f"A4_ideal_{top}_N{nq}_{r_tag}", preps_id, nq, top, r_leak,
                    J_gap=0.25, norm_budget=norm_b, wp_ref=pas_id["W_hold_mean"], sp_ref=pas_id["W_hold_std"],
                    notes=f"Ideal |S>^{{N/2}} equal-norm N={nq}, {top}, r={rk}", tag_group="ideal_init",
                )
                ideal_init[rk][nk][top] = res_id

            # Global Unified ME cross-check on N=2 and N=4 at r=0.10 (first 5 realizations)
            if r_leak == 0.10 and nq in (2, 4):
                preps_g = preps[:5]
                pas_g = _eval_topo_point(
                    f"A4_glob_passive_N{nq}_r10", preps_g, nq, "passive", 0.10, J_gap=0.0,
                    me_mode="global_unified", notes=f"Global Unified passive N={nq}, r=0.10",
                    tag_group="global_topo",
                )
                global_topo[nk] = {"passive": pas_g}
                for top in TOPOLOGIES:
                    rg = _eval_topo_point(
                        f"A4_glob_{top}_N{nq}_r10", preps_g, nq, top, 0.10,
                        J_gap=0.25, norm_budget=norm_b, me_mode="global_unified",
                        wp_ref=pas_g["W_hold_mean"], sp_ref=pas_g["W_hold_std"],
                        notes=f"Global Unified equal-norm N={nq}, {top}, r=0.10", tag_group="global_topo",
                    )
                    global_topo[nk][top] = rg

    out = {
        "N_list": N_LIST,
        "topologies": TOPOLOGIES,
        "n_realizations": N_REAL,
        "equal_norm": equal_norm,
        "fixed_bond": fixed_bond,
        "ideal_init": ideal_init,
        "global_topo_r10": global_topo,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nAudit 4 finished in {time.perf_counter() - t0:.2f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_audit4()
