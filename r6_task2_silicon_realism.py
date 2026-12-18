"""
Round 6 — Task 2: Si/SiGe Realism Stress-Test (High Charge-Noise delta_J + Non-Markovian RTN).

Part A — High static exchange disorder delta_J in [5%, 10%, 15%, 20%, 30%] (50 realizations,
  N=4, tau_hold=6.0, r=0.10, k_B T/omega_0=0.15, one_over_f hold spectrum):
  (a) `gap_only`: disorder only on H_gap during Lock/Hold/Unlock
  (b) `full_exchange`: SAME bond_scales applied to H_gap AND to the 2-qubit zz_01/zz_23
      channels during Charge and Discharge (`dimer_dfs_split`), compared against matched
      `dfs_passive_split` at each delta_J.

Part B — Non-Markovian Random Telegraph Noise (RTN) hold test (50 stochastic trajectories,
  gamma_rtn in [0.1, 0.5, 2.0], delta_J_rtn in [10%, 20%], A_omega = 0.03*omega_0,
  static offset +/-1.5%*omega_0, weak collective+local T1 relaxation, gamma_col_phi=0):
  Uses ensemble-averaged density matrix rho_bar(tau_hold), exact trajectory-level First Law,
  and QuTiP `mesolve` cross-check via `validate_round6_rtn`.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

from r5_stage2_full_cycle import (
    CROSS_RATIO_HW,
    DELTA_GAP_HW,
    LEAK_RATIO,
    TAU_HOLD,
    TAU_RAMP,
    _build_charge_fn,
    make_degen_dfs_pulse_fn,
    make_hardware_ensemble,
)
from sim import DEFAULT_GAMMA_1, OMEGA_0
from sim_r4 import build_gap_hamiltonian
from sim_r5 import simulate_full_battery_cycle
from sim_r6 import (
    make_split_dimer_channel_fn,
    save_experiment_r6,
    simulate_hold_rtn_ensemble,
)
from validator import validate_round5_cycle, validate_round6_rtn

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R6_PATH = os.path.join(PROJECT_DIR, "experiments_round6.csv")
RESULTS_R6_DIR = os.path.join(PROJECT_DIR, "results_r6")
S2_JSON = os.path.join(PROJECT_DIR, "results_r5", "stage2_full_cycle.json")
OUT_JSON = os.path.join(RESULTS_R6_DIR, "task2_silicon_realism.json")

T_RATIO = 0.15
N_TEST = 50
DJ_GRID = [0.05, 0.10, 0.15, 0.20, 0.30]
RTN_RATES = [0.1, 0.5, 2.0]
RTN_DJ_GRID = [0.10, 0.20]


def run_task2() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R6_DIR, exist_ok=True)
    with open(S2_JSON, "r", encoding="utf-8") as f:
        s2 = json.load(f)
    J_STAR = float(s2["J_gap_star"])
    pls = s2["pulses"]["0.15"]
    fn_dfs_c = _build_charge_fn(pls["dfs_charge"])
    T_dfs_c = float(pls["dfs_charge"]["T_charge"])
    fn_afm_d = make_degen_dfs_pulse_fn(pls["dfs_afm_dis"]["params"])
    T_afm_d = float(pls["dfs_afm_dis"]["T_dis"])
    fn_pas_d = make_degen_dfs_pulse_fn(pls["dfs_pas_dis"]["params"])
    T_pas_d = float(pls["dfs_pas_dis"]["T_dis"])

    test_ens = make_hardware_ensemble(seed=5200, n_members=N_TEST)

    out: dict[str, Any] = {
        "J_gap_star": J_STAR,
        "T_ratio": T_RATIO,
        "tau_hold": TAU_HOLD,
        "leak_ratio": LEAK_RATIO,
        "high_delta_J": {"gap_only": {}, "full_exchange": {}, "passive_split": {}},
        "rtn": {},
    }

    # --- Part A: High Static Exchange Disorder ---
    print("\n================ Round 6 Task 2A: High Charge-Noise delta_J Sweep (50 realizations) ================")
    for dj in DJ_GRID:
        djk = f"{dj:.2f}"
        dj_tag = f"dJ{int(round(dj * 100)):02d}"

        for mode_label, use_split, is_gap in [
            ("passive_split", True, False),
            ("gap_only", False, True),
            ("full_exchange", True, True),
        ]:
            acc: dict[str, list[float]] = {k: [] for k in (
                "W_charge", "W_lock_unlock", "W_hold_erg", "W_extracted",
                "eta_RT", "Sigma_hold", "first_law_err",
            )}
            step_conv = 0.0
            for idx, (det, bu) in enumerate(zip(test_ens["detunings"], test_ens["bond_u"])):
                b_sc = [1.0 + dj * float(u) for u in bu]
                Hg = build_gap_hamiltonian(
                    4, topology="dimers", J_gap=J_STAR, Delta_gap=DELTA_GAP_HW,
                    bond_scales=b_sc, J_cross=CROSS_RATIO_HW * J_STAR,
                ) if is_gap else None

                if use_split:
                    fc = make_split_dimer_channel_fn(fn_dfs_c, b_sc)
                    fd = make_split_dimer_channel_fn(fn_afm_d if is_gap else fn_pas_d, b_sc)
                    c_mode, d_mode = "dimer_dfs_split", "dimer_dfs_split"
                else:
                    fc = fn_dfs_c
                    fd = fn_afm_d if is_gap else fn_pas_d
                    c_mode, d_mode = "dimer_dfs", "dimer_dfs"

                Td = T_afm_d if is_gap else T_pas_d
                cyc = simulate_full_battery_cycle(
                    fc, T_dfs_c, fd, Td,
                    charge_drive_mode=c_mode, dis_drive_mode=d_mode,
                    H_gap=Hg, tau_ramp=(TAU_RAMP if is_gap else 0.0), tau_hold=TAU_HOLD,
                    detunings=det, leak_ratio=LEAK_RATIO, T_ratio=T_RATIO,
                    phi_spectrum="one_over_f", hold_me_mode="global_unified",
                    store_states=(idx == 0),
                )
                if idx == 0:
                    ok, rep = validate_round5_cycle(cyc, first_law_tol=1e-5, check_convergence=True)
                    if not ok:
                        raise RuntimeError(f"Task 2A {mode_label} dj={dj} failed validation: {rep['failures']}")
                    step_conv = float(rep["step_conv_err"])
                elif cyc["metrics"]["first_law_err"] >= 1e-5:
                    raise RuntimeError(f"Task 2A {mode_label} idx={idx} First Law >= 1e-5")

                m = cyc["metrics"]
                for k in acc:
                    acc[k].append(float(m[k]))

            stat = {f"{k}_mean": float(np.mean(v)) for k, v in acc.items()}
            stat.update({f"{k}_std": float(np.std(v)) for k, v in acc.items()})
            stat["max_first_law_err"] = float(np.max(acc["first_law_err"]))
            stat["step_conv_err"] = step_conv

            if mode_label == "passive_split":
                stat["Delta_W_net_cons"] = 0.0
                stat["sigma_reduction"] = 1.0
            else:
                pas_ref = out["high_delta_J"]["passive_split"][djk]
                # Compare against matched passive DFS (same delta_J on gates for full_exchange, clean Stage 2 for gap_only)
                if mode_label == "full_exchange":
                    wp_ref, sp_ref = pas_ref["W_hold_erg_mean"], pas_ref["W_extracted_std"]
                else:
                    wp_ref = float(s2["cycles"]["0.15"]["dfs_passive_cycle"]["W_hold_erg_mean"])
                    sp_ref = float(s2["cycles"]["0.15"]["dfs_passive_cycle"]["W_extracted_std"])
                stat["Delta_W_net_cons"] = float((stat["W_hold_erg_mean"] - wp_ref) - max(0.0, stat["W_lock_unlock_mean"]))
                stat["sigma_reduction"] = float(sp_ref / max(stat["W_extracted_std"], 1e-9))

            out["high_delta_J"][mode_label][djk] = stat
            save_experiment_r6(CSV_R6_PATH, {
                "exp_id": f"R6_T2A_{mode_label[:7]}_{dj_tag}",
                "task": "task2a_high_delta_J",
                "N": 4,
                "regime": ("af_dimer" if is_gap else "dfs_passive"),
                "disorder_mode": mode_label,
                "T_ratio": T_RATIO,
                "tau_hold": TAU_HOLD,
                "J_gap": J_STAR if is_gap else 0.0,
                "delta_J": dj,
                "gamma_rtn": 0.0,
                "W_charge_in": round(stat["W_charge_mean"], 6),
                "W_hold_erg": round(stat["W_hold_erg_mean"], 6),
                "W_extracted": round(stat["W_extracted_mean"], 6),
                "W_extracted_std": round(stat["W_extracted_std"], 6),
                "eta_RT": round(stat["eta_RT_mean"], 6),
                "W_ext_switch": round(stat["W_lock_unlock_mean"], 6),
                "W_fluct_J": 0.0,
                "Delta_W_net_cons": round(stat["Delta_W_net_cons"], 6),
                "sigma_reduction": round(stat["sigma_reduction"], 4),
                "Sigma_second_law": round(stat["Sigma_hold_mean"], 6),
                "first_law_err": f"{stat['max_first_law_err']:.3e}",
                "step_conv_err": f"{step_conv:.5f}",
                "validated": True,
                "notes": f"50-realization {mode_label} delta_J={int(round(dj*100))}%",
                "params_json": json.dumps({"delta_J": dj, "mode": mode_label}),
            })
            print(
                f"  [dJ={int(round(dj*100)):2d}% | {mode_label:13s}] "
                f"W_hold={stat['W_hold_erg_mean']:.3f} | W_ext={stat['W_extracted_mean']:.3f}±{stat['W_extracted_std']:.3f} "
                f"| eta_RT={100*stat['eta_RT_mean']:.1f}% | net_c={stat['Delta_W_net_cons']:+.4f} | sig={stat['sigma_reduction']:.2f}x"
            )

    # --- Part B: Non-Markovian RTN Hold Test ---
    print("\n================ Round 6 Task 2B: Non-Markovian RTN Hold (50 trajectories) ================")
    dummy_d = lambda t, Td: {"sx_A": np.zeros_like(t), "sy_A": np.zeros_like(t), "sx_B": np.zeros_like(t), "sy_B": np.zeros_like(t), "int": np.zeros_like(t)}
    prep_cyc = simulate_full_battery_cycle(
        fn_dfs_c, T_dfs_c, dummy_d, 0.5,
        charge_drive_mode="dimer_dfs", dis_drive_mode="dimer_dfs",
        H_gap=None, tau_ramp=0.0, tau_hold=0.1, detunings=[0.0, 0.0, 0.0, 0.0],
        leak_ratio=LEAK_RATIO, T_ratio=T_RATIO, phi_spectrum="one_over_f", store_states=False,
    )
    rho_charged = prep_cyc["rho_charged"]

    for g_rtn in RTN_RATES:
        gk = f"{g_rtn:.1f}"
        g_tag = f"g{int(round(g_rtn * 10)):02d}"
        out["rtn"][gk] = {}

        # Passive DFS under the exact same detuning RTN & T1 bath (J_gap=0)
        res_pas = simulate_hold_rtn_ensemble(
            rho_charged, n_qubits=4, tau_hold=TAU_HOLD,
            J_gap=0.0, Delta_gap=DELTA_GAP_HW, J_cross_ratio=0.0,
            gamma_rtn=g_rtn, A_omega=0.03 * OMEGA_0, static_omega_amp=0.015 * OMEGA_0,
            delta_J_rtn=0.0, gamma_col_1=DEFAULT_GAMMA_1, leak_ratio=LEAK_RATIO,
            T_ratio=T_RATIO, n_traj=N_TEST, seed=6400 + int(round(g_rtn * 100)),
            keep_traj0_trace=True,
        )
        ok_p, rep_p = validate_round6_rtn(res_pas, first_law_tol=1e-5, check_mesolve_match=True)
        if not ok_p:
            raise RuntimeError(f"RTN passive g={gk} failed validation: {rep_p['failures']}")
        mp = res_pas["metrics"]
        out["rtn"][gk]["passive_dfs"] = {**mp, "mesolve_err": float(rep_p["mesolve_err"])}
        save_experiment_r6(CSV_R6_PATH, {
            "exp_id": f"R6_T2B_pas_{g_tag}",
            "task": "task2b_rtn",
            "N": 4,
            "regime": "dfs_passive_rtn",
            "disorder_mode": "rtn",
            "T_ratio": T_RATIO,
            "tau_hold": TAU_HOLD,
            "J_gap": 0.0,
            "delta_J": 0.0,
            "gamma_rtn": g_rtn,
            "W_charge_in": round(float(prep_cyc["metrics"]["W_charge"]), 6),
            "W_hold_erg": round(mp["W_bar"], 6),
            "W_extracted": 0.0,
            "W_extracted_std": round(mp["W_single_std"], 6),
            "eta_RT": 0.0,
            "W_ext_switch": 0.0,
            "W_fluct_J": 0.0,
            "Delta_W_net_cons": 0.0,
            "sigma_reduction": 1.0,
            "Sigma_second_law": 0.0,
            "first_law_err": f"{mp['max_first_law_err']:.3e}",
            "step_conv_err": f"{rep_p['mesolve_err']:.3e}",
            "validated": True,
            "notes": f"RTN passive DFS (50 traj, jumps/traj={mp['mean_jumps_per_traj']:.1f})",
            "params_json": json.dumps({"gamma_rtn": g_rtn, "W_single_mean": mp["W_single_mean"]}),
        })
        print(
            f"  [g_rtn={g_rtn:3.1f} | passive    ] W(rho_bar)={mp['W_bar']:.4f} | "
            f"W_single={mp['W_single_mean']:.4f}±{mp['W_single_std']:.4f} | jumps={mp['mean_jumps_per_traj']:.1f}"
        )

        for dj_r in RTN_DJ_GRID:
            dk = f"{dj_r:.2f}"
            d_tag = f"dJ{int(round(dj_r * 100)):02d}"
            # Same RNG seed per gamma_rtn so detuning trajectories are paired with passive DFS
            res_g = simulate_hold_rtn_ensemble(
                rho_charged, n_qubits=4, tau_hold=TAU_HOLD,
                J_gap=J_STAR, Delta_gap=DELTA_GAP_HW, J_cross_ratio=CROSS_RATIO_HW,
                gamma_rtn=g_rtn, A_omega=0.03 * OMEGA_0, static_omega_amp=0.015 * OMEGA_0,
                delta_J_rtn=dj_r, gamma_col_1=DEFAULT_GAMMA_1, leak_ratio=LEAK_RATIO,
                T_ratio=T_RATIO, n_traj=N_TEST, seed=6400 + int(round(g_rtn * 100)),
                keep_traj0_trace=True,
            )
            ok_g, rep_g = validate_round6_rtn(res_g, first_law_tol=1e-5, check_mesolve_match=True)
            if not ok_g:
                raise RuntimeError(f"RTN af_dimer g={gk} dj={dk} failed validation: {rep_g['failures']}")
            mg = res_g["metrics"]
            net_c = float((mg["W_bar"] - mp["W_bar"]) - max(0.0, mg["W_switch_mean"]))
            net_c_all = float((mg["W_bar"] - mp["W_bar"]) - max(0.0, mg["W_switch_mean"] + mg["W_J_fluct_mean"]))
            sig_r = float(mp["W_single_std"] / max(mg["W_single_std"], 1e-9))

            out["rtn"][gk][f"af_dimer_dj{int(round(dj_r * 100))}"] = {
                **mg,
                "Delta_W_net_cons": net_c,
                "Delta_W_net_cons_with_fluctJ": net_c_all,
                "sigma_reduction": sig_r,
                "mesolve_err": float(rep_g["mesolve_err"]),
            }
            save_experiment_r6(CSV_R6_PATH, {
                "exp_id": f"R6_T2B_afm_{g_tag}_{d_tag}",
                "task": "task2b_rtn",
                "N": 4,
                "regime": f"af_dimer_rtn_dj{int(round(dj_r * 100))}",
                "disorder_mode": "rtn",
                "T_ratio": T_RATIO,
                "tau_hold": TAU_HOLD,
                "J_gap": J_STAR,
                "delta_J": dj_r,
                "gamma_rtn": g_rtn,
                "W_charge_in": round(float(prep_cyc["metrics"]["W_charge"]), 6),
                "W_hold_erg": round(mg["W_bar"], 6),
                "W_extracted": 0.0,
                "W_extracted_std": round(mg["W_single_std"], 6),
                "eta_RT": 0.0,
                "W_ext_switch": round(mg["W_switch_mean"], 6),
                "W_fluct_J": round(mg["W_J_fluct_mean"], 6),
                "Delta_W_net_cons": round(net_c, 6),
                "sigma_reduction": round(sig_r, 4),
                "Sigma_second_law": 0.0,
                "first_law_err": f"{mg['max_first_law_err']:.3e}",
                "step_conv_err": f"{rep_g['mesolve_err']:.3e}",
                "validated": True,
                "notes": f"RTN AF-Dimer (50 traj, dJ_rtn={int(round(dj_r*100))}%, jumps={mg['mean_jumps_per_traj']:.1f})",
                "params_json": json.dumps({"gamma_rtn": g_rtn, "delta_J_rtn": dj_r, "net_with_fluctJ": net_c_all}),
            })
            print(
                f"  [g_rtn={g_rtn:3.1f} | dJ={int(round(dj_r*100)):2d}%     ] "
                f"W(rho_bar)={mg['W_bar']:.4f} | net_c={net_c:+.4f} (w/fluctJ={net_c_all:+.4f}) | "
                f"W_sw={mg['W_switch_mean']:+.4f} W_Jf={mg['W_J_fluct_mean']:+.4f} | sig={sig_r:.2f}x"
            )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nTask 2 finished in {time.perf_counter() - t0:.1f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_task2()
