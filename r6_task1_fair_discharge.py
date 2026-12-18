"""
Round 6 — Task 1: Fair Equal-Footing 2-Qubit Discharge Audit (`bright_J0_2q` vs `bright_J0_local` vs `af_dimer_50`).

Evaluates ALL 50 hardware realizations (seed=5200: delta_omega in +/-3%, delta_J_gap in +/-5%,
Delta_gap=0.95, J_cross=0.05*J_gap*) at BOTH T_ratio = 0.00 and T_ratio = 0.15 (r_leak = 0.10,
one_over_f hold spectrum) for tau_hold in [1.0, 2.0, 4.0, 6.0, 10.0, 15.0].

Clearly separates:
  (a) local-only `sxy` discharge on `bright_J0_cycle` (exposing correlation lock-in),
  (b) equal-footing 2-qubit `dimer_dfs` discharge on `bright_J0_cycle` (exact same operator basis,
      spectral-norm budget ||V(t)||_op <= 4.0, and T_dis <= 3.4 bound as `af_dimer_50`),
yielding the fair crossover time `tau_crossover_fair`.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

from r2_utils import CSV_R2_PATH, make_sxy_crab_channels
from r5_stage2_full_cycle import (
    CROSS_RATIO_HW,
    DELTA_GAP_HW,
    DJ_GAP_HW,
    LEAK_RATIO,
    TAU_RAMP,
    _build_charge_fn,
    make_degen_dfs_pulse_fn,
    make_hardware_ensemble,
    make_simple_sxy_dis_fn,
)
from r5_stage3_pareto import _interp_crossover, _optimize_bright_dis_for_tau
from sim import DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, OMEGA_0, _build_battery_hamiltonian_with_disorder, load_experiments_r2
from sim_r4 import build_gap_hamiltonian
from sim_r5 import get_thermal_hybrid_c_ops, simulate_full_battery_cycle
from sim_r6 import optimize_open_grape_dimer_2q, save_experiment_r6
from validator import validate_round5_cycle

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R6_PATH = os.path.join(PROJECT_DIR, "experiments_round6.csv")
RESULTS_R6_DIR = os.path.join(PROJECT_DIR, "results_r6")
S2_JSON = os.path.join(PROJECT_DIR, "results_r5", "stage2_full_cycle.json")
OUT_JSON = os.path.join(RESULTS_R6_DIR, "task1_fair_discharge.json")

TAU_HOLDS = [1.0, 2.0, 4.0, 6.0, 10.0, 15.0]
N_TEST = 50


def run_task1() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R6_DIR, exist_ok=True)
    with open(S2_JSON, "r", encoding="utf-8") as f:
        s2 = json.load(f)
    J_STAR = float(s2["J_gap_star"])

    train_ens = make_hardware_ensemble(seed=5100, n_members=8)
    test_ens = make_hardware_ensemble(seed=5200, n_members=N_TEST)

    r2_rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
    b1_p = json.loads(r2_rows["B1_robust_J0_sxy"]["params_json"])
    T_bright_c = float(b1_p["T_charge"])
    fn_bright_c = make_sxy_crab_channels(
        b1_p["omega_d"], b1_p["phase"], b1_p["chirp"], b1_p["cx"], b1_p["cy"],
        b1_p["freqs"], b1_p["ax"], b1_p["bx"], b1_p["ay"], b1_p["by"], hard_cap=True,
    )
    dummy_sxy = lambda t, Td: {"sx": np.zeros_like(t), "sy": np.zeros_like(t)}

    out: dict[str, Any] = {
        "J_gap_star": J_STAR,
        "tau_holds": TAU_HOLDS,
        "n_test": N_TEST,
        "results": {},
        "crossovers": {},
        "grape_meta": {},
    }

    for tr in (0.0, 0.15):
        tk = f"{tr:.2f}"
        t_tag = f"T{int(round(tr * 100)):03d}"
        print(f"\n================ Round 6 Task 1: T_ratio = {tk} (50 test realizations) ================")
        c_ops = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, LEAK_RATIO, tr, 4), [])
        pls = s2["pulses"][tk]
        fn_dfs_c = _build_charge_fn(pls["dfs_charge"])
        T_dfs_c = float(pls["dfs_charge"]["T_charge"])
        fn_afm_d = make_degen_dfs_pulse_fn(pls["dfs_afm_dis"]["params"])
        T_afm_d = float(pls["dfs_afm_dis"]["T_dis"])

        out["results"][tk] = {"af_dimer_50": {}, "bright_J0_local": {}, "bright_J0_2q": {}}
        out["grape_meta"][tk] = {}

        # Reference 50-realization passive DFS at tau_hold = 6.0 from Round 5 Stage 2
        pas6_s2 = s2["cycles"][tk]["dfs_passive_cycle"]
        out["results"][tk]["dfs_passive_tau6_ref"] = {
            "W_charge_mean": float(pas6_s2["W_charge_mean"]),
            "W_hold_erg_mean": float(pas6_s2["W_hold_erg_mean"]),
            "W_extracted_mean": float(pas6_s2["W_extracted_mean"]),
            "W_extracted_std": float(pas6_s2["W_extracted_std"]),
            "eta_RT_mean": float(pas6_s2["eta_RT_mean"]),
        }

        for th in TAU_HOLDS:
            thk = f"{th:.1f}"
            th_tag = f"t{int(round(th)):02d}"
            print(f"\n  --- tau_hold = {th:.1f} ---")

            # Collect 4 training post-hold states for bright_J0
            unlocked_tr = []
            for det in train_ens["detunings"][:4]:
                cyc_tr = simulate_full_battery_cycle(
                    fn_bright_c, T_bright_c, dummy_sxy, 0.5,
                    charge_drive_mode="sxy", dis_drive_mode="sxy",
                    H_gap=None, tau_ramp=0.0, tau_hold=th, detunings=det,
                    leak_ratio=LEAK_RATIO, T_ratio=tr, phi_spectrum="one_over_f", hold_me_mode="local",
                    n_charge=81, n_ramp=11, n_hold=61, n_dis=15, rtol=1e-7, atol=1e-9, store_states=False,
                )
                HB, Hmat, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
                unlocked_tr.append((cyc_tr["rho_unlocked"], HB, Hmat))

            # (a) Local-only sxy discharge (reuse Stage 2 robust pulse at tau=6.0, else tune per tau)
            if abs(th - 6.0) < 1e-9:
                fn_br_loc = make_simple_sxy_dis_fn(pls["bright_dis"]["params"])
                T_br_loc = float(pls["bright_dis"]["T_dis"])
            else:
                fn_br_loc, T_br_loc = _optimize_bright_dis_for_tau(fn_bright_c, T_bright_c, train_ens["detunings"], th, tr)

            # (b) Fair equal-footing 2-qubit dimer_dfs discharge via open-system discrete-adjoint GRAPE
            fn_br_2q, T_br_2q, g_meta = optimize_open_grape_dimer_2q(
                unlocked_tr, c_ops,
                Td_candidates=(2.4, 3.2), n_harm=7, n_steps=42, n_restarts=2, maxiter=55,
                seed=6100 + int(round(tr * 100)) + int(round(th * 10)),
            )
            out["grape_meta"][tk][thk] = g_meta

            specs = [
                ("bright_J0_local", "sxy", "sxy", fn_bright_c, T_bright_c, fn_br_loc, T_br_loc, 0.0, 0.0, "local"),
                ("bright_J0_2q", "sxy", "dimer_dfs", fn_bright_c, T_bright_c, fn_br_2q, T_br_2q, 0.0, 0.0, "local"),
                ("af_dimer_50", "dimer_dfs", "dimer_dfs", fn_dfs_c, T_dfs_c, fn_afm_d, T_afm_d, J_STAR, TAU_RAMP, "global_unified"),
            ]

            for name, c_mode, d_mode, fc, Tc, fd, Td, jg, tramp, me_m in specs:
                acc: dict[str, list[float]] = {k: [] for k in (
                    "W_charge", "W_lock_unlock", "W_hold_erg", "W_extracted",
                    "W_extracted_net", "E_in_total", "eta_RT", "eta_RT_rev", "Sigma_hold", "first_law_err",
                )}
                step_conv = 0.0
                for idx, (det, bu) in enumerate(zip(test_ens["detunings"], test_ens["bond_u"])):
                    b_sc = [1.0 + DJ_GAP_HW * float(u) for u in bu]
                    Hg = build_gap_hamiltonian(
                        4, topology="dimers", J_gap=jg, Delta_gap=DELTA_GAP_HW,
                        bond_scales=b_sc, J_cross=CROSS_RATIO_HW * jg,
                    ) if jg > 0 else None
                    cyc = simulate_full_battery_cycle(
                        fc, Tc, fd, Td,
                        charge_drive_mode=c_mode, dis_drive_mode=d_mode,
                        H_gap=Hg, tau_ramp=tramp, tau_hold=th, detunings=det,
                        leak_ratio=LEAK_RATIO, T_ratio=tr, phi_spectrum="one_over_f", hold_me_mode=me_m,
                        store_states=(idx == 0),
                    )
                    if idx == 0:
                        ok, rep = validate_round5_cycle(cyc, first_law_tol=1e-5, check_convergence=True)
                        if not ok:
                            raise RuntimeError(f"Task 1 {name} T={tk} tau={th} failed validation: {rep['failures']}")
                        step_conv = float(rep["step_conv_err"])
                    elif cyc["metrics"]["first_law_err"] >= 1e-5:
                        raise RuntimeError(f"Task 1 {name} idx={idx} First Law {cyc['metrics']['first_law_err']:.3e} >= 1e-5")
                    m = cyc["metrics"]
                    for k in acc:
                        acc[k].append(float(m[k]))

                stat = {f"{k}_mean": float(np.mean(v)) for k, v in acc.items()}
                stat.update({f"{k}_std": float(np.std(v)) for k, v in acc.items()})
                stat["max_first_law_err"] = float(np.max(acc["first_law_err"]))
                stat["step_conv_err"] = step_conv
                stat["T_dis"] = float(Td)
                stat["ext_ratio_mean"] = float(np.mean(acc["W_extracted"]) / max(np.mean(acc["W_hold_erg"]), 1e-9))
                out["results"][tk][name][thk] = stat

                save_experiment_r6(CSV_R6_PATH, {
                    "exp_id": f"R6_T1_{name}_{t_tag}_{th_tag}",
                    "task": "task1_fair_discharge",
                    "N": 4,
                    "regime": name,
                    "disorder_mode": "gap_only" if jg > 0 else "none",
                    "T_ratio": round(tr, 4),
                    "tau_hold": th,
                    "J_gap": round(jg, 4),
                    "delta_J": DJ_GAP_HW if jg > 0 else 0.0,
                    "gamma_rtn": 0.0,
                    "W_charge_in": round(stat["W_charge_mean"], 6),
                    "W_hold_erg": round(stat["W_hold_erg_mean"], 6),
                    "W_extracted": round(stat["W_extracted_mean"], 6),
                    "W_extracted_std": round(stat["W_extracted_std"], 6),
                    "eta_RT": round(stat["eta_RT_mean"], 6),
                    "W_ext_switch": round(stat["W_lock_unlock_mean"], 6),
                    "W_fluct_J": 0.0,
                    "Delta_W_net_cons": 0.0,
                    "sigma_reduction": 1.0,
                    "Sigma_second_law": round(stat["Sigma_hold_mean"], 6),
                    "first_law_err": f"{stat['max_first_law_err']:.3e}",
                    "step_conv_err": f"{step_conv:.5f}",
                    "validated": True,
                    "notes": f"50-realization {d_mode} discharge (T_dis={Td:.2f})",
                    "params_json": json.dumps({"T_charge": Tc, "T_dis": Td, "c_mode": c_mode, "d_mode": d_mode, "ext_ratio": stat["ext_ratio_mean"]}),
                })
                print(
                    f"    [{name:16s}] W_erg={stat['W_hold_erg_mean']:.3f} | "
                    f"W_ext={stat['W_extracted_mean']:.3f}±{stat['W_extracted_std']:.3f} "
                    f"({100*stat['ext_ratio_mean']:.1f}%) | eta_RT={100*stat['eta_RT_mean']:.2f}% (Td={Td:.2f})"
                )

        # Compute exact interpolated crossovers
        t_keys = [f"{t:.1f}" for t in TAU_HOLDS]
        y_afm_ext = [out["results"][tk]["af_dimer_50"][k]["W_extracted_mean"] for k in t_keys]
        y_afm_erg = [out["results"][tk]["af_dimer_50"][k]["W_hold_erg_mean"] for k in t_keys]
        y_loc_ext = [out["results"][tk]["bright_J0_local"][k]["W_extracted_mean"] for k in t_keys]
        y_2q_ext = [out["results"][tk]["bright_J0_2q"][k]["W_extracted_mean"] for k in t_keys]
        y_br_erg = [out["results"][tk]["bright_J0_2q"][k]["W_hold_erg_mean"] for k in t_keys]

        cx = {
            "tau_crossover_local": _interp_crossover(TAU_HOLDS, y_afm_ext, y_loc_ext),
            "tau_crossover_fair": _interp_crossover(TAU_HOLDS, y_afm_ext, y_2q_ext),
            "tau_crossover_erg": _interp_crossover(TAU_HOLDS, y_afm_erg, y_br_erg),
        }
        out["crossovers"][tk] = cx
        print(
            f"  >> Crossovers T={tk}: local={cx['tau_crossover_local']:.3f} | "
            f"FAIR_2Q={cx['tau_crossover_fair']:.3f} | erg={cx['tau_crossover_erg']:.3f}"
        )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nTask 1 finished in {time.perf_counter() - t0:.1f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_task1()
