"""
Round 7 — Stage 2: Jointly-Robust Control Breaking the 15-30% Charge-Noise Wall.

Designs jointly-robust 3-channel antisymmetric dimer Charge & Discharge pulses optimized
simultaneously across delta_omega in [-3%, +3%] AND delta_J in [-20%, +20%] under
strict ||V(t)||_op <= 4.0, SLEW_MAX <= 8.0, bw < 0.01.

Evaluates the full 5-stage `full_exchange` cycle (N=4, tau_hold=6.0, r=0.10, T_ratio=0.15,
one_over_f hold spectrum) on ALL 50 hardware realizations (seed=5200, matching Round 6!)
across delta_J in [5%, 10%, 15%, 20%, 25%, 30%], comparing directly against Round 6's
delta_omega-only pulses.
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
from sim import DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, OMEGA_0, _build_battery_hamiltonian_with_disorder
from sim_r4 import build_gap_hamiltonian
from sim_r5 import get_thermal_hybrid_c_ops, simulate_full_battery_cycle, thermal_gibbs_state
from sim_r6 import make_split_dimer_channel_fn
from sim_r7 import optimize_jointly_robust_pulse, save_experiment_r7
from validator import validate_round5_cycle

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R7_PATH = os.path.join(PROJECT_DIR, "experiments_round7.csv")
RESULTS_R7_DIR = os.path.join(PROJECT_DIR, "results_r7")
S2_R5_JSON = os.path.join(PROJECT_DIR, "results_r5", "stage2_full_cycle.json")
T2_R6_JSON = os.path.join(PROJECT_DIR, "results_r6", "task2_silicon_realism.json")
OUT_JSON = os.path.join(RESULTS_R7_DIR, "stage2_jointly_robust.json")

T_RATIO = 0.15
N_TEST = 50
DJ_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def _interp_dj_crit(djs: list[float], sigs: list[float], target: float = 2.0) -> float | None:
    if sigs[0] < target:
        return None
    if sigs[-1] >= target:
        return float(djs[-1])
    for i in range(len(djs) - 1):
        if sigs[i] >= target > sigs[i + 1]:
            frac = (sigs[i] - target) / max(sigs[i] - sigs[i + 1], 1e-12)
            return float(djs[i] + frac * (djs[i + 1] - djs[i]))
    return None


def _build_joint_training_grid() -> list[tuple[list[float], float, float]]:
    # 13 balanced points covering delta_omega in [-3%, +3%] and delta_J in [-20%, +20%]
    d = 0.03 * OMEGA_0
    return [
        ([0.0, 0.0, 0.0, 0.0], 1.00, 1.00),
        ([d, -d, d, -d], 1.20, 0.80),
        ([-d, d, -d, d], 0.80, 1.20),
        ([d, -d, -d, d], 1.20, 1.20),
        ([-d, d, d, -d], 0.80, 0.80),
        ([0.0, 0.0, 0.0, 0.0], 1.20, 1.20),
        ([0.0, 0.0, 0.0, 0.0], 0.80, 0.80),
        ([0.0, 0.0, 0.0, 0.0], 1.20, 0.80),
        ([0.0, 0.0, 0.0, 0.0], 0.80, 1.20),
        ([d, -d, 0.0, 0.0], 1.00, 1.00),
        ([0.0, 0.0, d, -d], 1.00, 1.00),
        ([d, d, -d, -d], 1.15, 0.85),
        ([-d, -d, d, d], 0.85, 1.15),
    ]


def run_stage2() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R7_DIR, exist_ok=True)
    with open(S2_R5_JSON, "r", encoding="utf-8") as f:
        s2_r5 = json.load(f)
    with open(T2_R6_JSON, "r", encoding="utf-8") as f:
        t2_r6 = json.load(f)

    J_STAR = float(s2_r5["J_gap_star"])
    pls_r5 = s2_r5["pulses"]["0.15"]
    fn_r6_c = _build_charge_fn(pls_r5["dfs_charge"])
    T_r6_c = float(pls_r5["dfs_charge"]["T_charge"])
    fn_r6_afm_d = make_degen_dfs_pulse_fn(pls_r5["dfs_afm_dis"]["params"])
    T_r6_afm_d = float(pls_r5["dfs_afm_dis"]["T_dis"])
    fn_r6_pas_d = make_degen_dfs_pulse_fn(pls_r5["dfs_pas_dis"]["params"])
    T_r6_pas_d = float(pls_r5["dfs_pas_dis"]["T_dis"])

    c_ops = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, LEAK_RATIO, T_RATIO, 4), [])
    tr_grid = _build_joint_training_grid()

    # 1) Optimize jointly-robust Charging pulse across 13 (delta_omega, delta_J) points
    print("\n================ Stage 2: Optimizing Jointly-Robust Charge Pulse (13 pts, dJ up to +/-20%) ================")
    tr_charge = []
    for det, s0, s1 in tr_grid:
        HB, Hmat, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
        r0 = thermal_gibbs_state(HB, T_RATIO, OMEGA_0).full()
        tr_charge.append((r0, Hmat, s0, s1))

    fn_r7_c, T_r7_c, meta_c = optimize_jointly_robust_pulse(
        "charge", tr_charge, c_ops,
        T_candidates=(3.6, 4.4), n_harm=8, n_steps=48, n_restarts=2, maxiter=70, lam_var=15.0, seed=7100,
    )
    print(f"  Charge R7 opt: T_charge={T_r7_c:.2f} (R6={T_r6_c:.2f}), obj={meta_c['train_obj']:.4f}, scale={meta_c['scale']:.3f}")

    # 2) Build post-hold training states for BOTH AF-Dimer and Passive DFS discharges
    dummy_d = lambda t, Td: {"sx_A": np.zeros_like(t), "sy_A": np.zeros_like(t), "sx_B": np.zeros_like(t), "sy_B": np.zeros_like(t), "zz_01": np.zeros_like(t), "zz_23": np.zeros_like(t)}
    tr_dis_afm = []
    tr_dis_pas = []
    for det, s0, s1 in tr_grid:
        b_sc = [s0, s1]
        fc_sp = make_split_dimer_channel_fn(fn_r7_c, b_sc)
        HB, Hmat, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
        Hg = build_gap_hamiltonian(4, topology="dimers", J_gap=J_STAR, Delta_gap=DELTA_GAP_HW, bond_scales=b_sc, J_cross=CROSS_RATIO_HW * J_STAR)
        cyc_a = simulate_full_battery_cycle(
            fc_sp, T_r7_c, dummy_d, 0.5, charge_drive_mode="dimer_dfs_split", dis_drive_mode="dimer_dfs_split",
            H_gap=Hg, tau_ramp=TAU_RAMP, tau_hold=TAU_HOLD, detunings=det, leak_ratio=LEAK_RATIO, T_ratio=T_RATIO,
            phi_spectrum="one_over_f", n_charge=81, n_ramp=21, n_hold=61, n_dis=15, rtol=1e-7, atol=1e-9, store_states=False,
        )
        cyc_p = simulate_full_battery_cycle(
            fc_sp, T_r7_c, dummy_d, 0.5, charge_drive_mode="dimer_dfs_split", dis_drive_mode="dimer_dfs_split",
            H_gap=None, tau_ramp=0.0, tau_hold=TAU_HOLD, detunings=det, leak_ratio=LEAK_RATIO, T_ratio=T_RATIO,
            phi_spectrum="one_over_f", n_charge=81, n_ramp=11, n_hold=61, n_dis=15, rtol=1e-7, atol=1e-9, store_states=False,
        )
        tr_dis_afm.append((cyc_a["rho_unlocked"].full(), Hmat, s0, s1))
        tr_dis_pas.append((cyc_p["rho_unlocked"].full(), Hmat, s0, s1))

    print("\n================ Stage 2: Optimizing Jointly-Robust Discharge Pulses (AF-Dimer & Passive) ================")
    fn_r7_afm_d, T_r7_afm_d, meta_da = optimize_jointly_robust_pulse(
        "discharge", tr_dis_afm, c_ops,
        T_candidates=(3.6, 4.4), n_harm=8, n_steps=48, n_restarts=2, maxiter=70, lam_var=8.0, seed=7200,
    )
    fn_r7_pas_d, T_r7_pas_d, meta_dp = optimize_jointly_robust_pulse(
        "discharge", tr_dis_pas, c_ops,
        T_candidates=(3.6, 4.4), n_harm=8, n_steps=48, n_restarts=2, maxiter=70, lam_var=8.0, seed=7300,
    )
    print(f"  Discharge AF R7 opt:  T_dis={T_r7_afm_d:.2f} (R6={T_r6_afm_d:.2f}), obj={meta_da['train_obj']:.4f}")
    print(f"  Discharge Pas R7 opt: T_dis={T_r7_pas_d:.2f} (R6={T_r6_pas_d:.2f}), obj={meta_dp['train_obj']:.4f}")

    # 3) Full 50-realization test evaluation across delta_J in [5%..30%]
    test_ens = make_hardware_ensemble(seed=5200, n_members=N_TEST)
    out: dict[str, Any] = {
        "J_gap_star": J_STAR,
        "T_ratio": T_RATIO,
        "dj_grid": DJ_GRID,
        "pulses_meta": {
            "R6_T_charge": T_r6_c, "R6_T_dis_afm": T_r6_afm_d,
            "R7_charge": meta_c, "R7_dis_afm": meta_da, "R7_dis_pas": meta_dp,
        },
        "results": {"r6_afm": {}, "r6_pas": {}, "r7_afm": {}, "r7_pas": {}},
    }

    print("\n================ Stage 2: 50-Realization Full-Exchange Evaluation (delta_J = 5%..30%) ================")
    for dj in DJ_GRID:
        djk = f"{dj:.2f}"
        dj_tag = f"dJ{int(round(dj * 100)):02d}"

        # Load R6 results for 5,10,15,20,30% or simulate 25% directly
        if djk in t2_r6["high_delta_J"]["full_exchange"]:
            r6_a = t2_r6["high_delta_J"]["full_exchange"][djk]
            r6_p = t2_r6["high_delta_J"]["passive_split"][djk]
            out["results"]["r6_afm"][djk] = r6_a
            out["results"]["r6_pas"][djk] = r6_p
        else:
            for lbl, fn_d, Td, is_gap in [("r6_pas", fn_r6_pas_d, T_r6_pas_d, False), ("r6_afm", fn_r6_afm_d, T_r6_afm_d, True)]:
                acc = {k: [] for k in ("W_charge", "W_lock_unlock", "W_hold_erg", "W_extracted", "eta_RT", "Sigma_hold", "first_law_err")}
                sc = 0.0
                for idx, (det, bu) in enumerate(zip(test_ens["detunings"], test_ens["bond_u"])):
                    b_sc = [1.0 + dj * float(u) for u in bu]
                    Hg = build_gap_hamiltonian(4, topology="dimers", J_gap=J_STAR, Delta_gap=DELTA_GAP_HW, bond_scales=b_sc, J_cross=CROSS_RATIO_HW * J_STAR) if is_gap else None
                    cyc = simulate_full_battery_cycle(
                        make_split_dimer_channel_fn(fn_r6_c, b_sc), T_r6_c,
                        make_split_dimer_channel_fn(fn_d, b_sc), Td,
                        charge_drive_mode="dimer_dfs_split", dis_drive_mode="dimer_dfs_split",
                        H_gap=Hg, tau_ramp=(TAU_RAMP if is_gap else 0.0), tau_hold=TAU_HOLD,
                        detunings=det, leak_ratio=LEAK_RATIO, T_ratio=T_RATIO, phi_spectrum="one_over_f", store_states=(idx == 0),
                    )
                    if idx == 0:
                        ok, rep = validate_round5_cycle(cyc, first_law_tol=1e-5, check_convergence=True)
                        if not ok:
                            raise RuntimeError(f"R6 {lbl} dj={dj} failed: {rep['failures']}")
                        sc = float(rep["step_conv_err"])
                    for k in acc:
                        acc[k].append(float(cyc["metrics"][k]))
                st = {f"{k}_mean": float(np.mean(v)) for k, v in acc.items()}
                st.update({f"{k}_std": float(np.std(v)) for k, v in acc.items()})
                st["max_first_law_err"] = float(np.max(acc["first_law_err"]))
                st["step_conv_err"] = sc
                if lbl == "r6_afm":
                    pr = out["results"]["r6_pas"][djk]
                    st["Delta_W_net_cons"] = float((st["W_hold_erg_mean"] - pr["W_hold_erg_mean"]) - max(0.0, st["W_lock_unlock_mean"]))
                    st["sigma_reduction"] = float(pr["W_extracted_std"] / max(st["W_extracted_std"], 1e-9))
                out["results"][lbl][djk] = st

        # Simulate R7 jointly-robust Passive & AF-Dimer
        for lbl, fn_d, Td, is_gap in [("r7_pas", fn_r7_pas_d, T_r7_pas_d, False), ("r7_afm", fn_r7_afm_d, T_r7_afm_d, True)]:
            acc = {k: [] for k in ("W_charge", "W_lock_unlock", "W_hold_erg", "W_extracted", "eta_RT", "Sigma_hold", "first_law_err")}
            sc = 0.0
            for idx, (det, bu) in enumerate(zip(test_ens["detunings"], test_ens["bond_u"])):
                b_sc = [1.0 + dj * float(u) for u in bu]
                Hg = build_gap_hamiltonian(4, topology="dimers", J_gap=J_STAR, Delta_gap=DELTA_GAP_HW, bond_scales=b_sc, J_cross=CROSS_RATIO_HW * J_STAR) if is_gap else None
                cyc = simulate_full_battery_cycle(
                    make_split_dimer_channel_fn(fn_r7_c, b_sc), T_r7_c,
                    make_split_dimer_channel_fn(fn_d, b_sc), Td,
                    charge_drive_mode="dimer_dfs_split", dis_drive_mode="dimer_dfs_split",
                    H_gap=Hg, tau_ramp=(TAU_RAMP if is_gap else 0.0), tau_hold=TAU_HOLD,
                    detunings=det, leak_ratio=LEAK_RATIO, T_ratio=T_RATIO, phi_spectrum="one_over_f", store_states=(idx == 0),
                )
                if idx == 0:
                    ok, rep = validate_round5_cycle(cyc, first_law_tol=1e-5, check_convergence=True)
                    if not ok:
                        raise RuntimeError(f"R7 {lbl} dj={dj} failed: {rep['failures']}")
                    sc = float(rep["step_conv_err"])
                elif cyc["metrics"]["first_law_err"] >= 1e-5:
                    raise RuntimeError(f"R7 {lbl} idx={idx} First Law >= 1e-5")
                for k in acc:
                    acc[k].append(float(cyc["metrics"][k]))
            st = {f"{k}_mean": float(np.mean(v)) for k, v in acc.items()}
            st.update({f"{k}_std": float(np.std(v)) for k, v in acc.items()})
            st["max_first_law_err"] = float(np.max(acc["first_law_err"]))
            st["step_conv_err"] = sc
            if lbl == "r7_pas":
                st["Delta_W_net_cons"] = 0.0
                st["sigma_reduction"] = 1.0
            else:
                pr7 = out["results"]["r7_pas"][djk]
                pr6 = out["results"]["r6_pas"][djk]
                st["Delta_W_net_cons"] = float((st["W_hold_erg_mean"] - pr7["W_hold_erg_mean"]) - max(0.0, st["W_lock_unlock_mean"]))
                st["sigma_reduction"] = float(pr7["W_extracted_std"] / max(st["W_extracted_std"], 1e-9))
                st["sigma_reduction_vs_r6_pas"] = float(pr6["W_extracted_std"] / max(st["W_extracted_std"], 1e-9))
            out["results"][lbl][djk] = st

            save_experiment_r7(CSV_R7_PATH, {
                "exp_id": f"R7_2_{lbl}_{dj_tag}",
                "stage": "stage2_jointly_robust",
                "N": 4,
                "N_fock": 0,
                "me_mode": "global_unified",
                "regime": lbl,
                "T_ratio": T_RATIO,
                "J_gap": J_STAR if is_gap else 0.0,
                "Delta_c": 0.0,
                "delta_g": 0.0,
                "delta_J": dj,
                "kappa": 0.0,
                "W_hold": round(st["W_hold_erg_mean"], 6),
                "W_ext_switch": round(st["W_lock_unlock_mean"], 6),
                "W_trig": 0.0,
                "W_cav_max": 0.0,
                "E_emit": 0.0,
                "E_emit_coh": 0.0,
                "E_emit_incoh": 0.0,
                "W_extracted": round(st["W_extracted_mean"], 6),
                "W_extracted_std": round(st["W_extracted_std"], 6),
                "eta_RT": round(st["eta_RT_mean"], 6),
                "Delta_W_net_cons": round(st["Delta_W_net_cons"], 6),
                "sigma_reduction": round(st["sigma_reduction"], 4),
                "Sigma_second_law": round(st["Sigma_hold_mean"], 6),
                "fock_tail": "",
                "first_law_err": f"{st['max_first_law_err']:.2e}",
                "step_conv_err": f"{sc:.5f}",
                "validated": True,
                "notes": f"Jointly-robust full_exchange dJ={int(round(dj*100))}% (Tc={T_r7_c:.2f}, Td={Td:.2f})",
                "params_json": json.dumps({"T_charge": T_r7_c, "T_dis": Td, "vs_r6_pas": st.get("sigma_reduction_vs_r6_pas", 1.0)}),
            })

        r6a = out["results"]["r6_afm"][djk]
        r7a = out["results"]["r7_afm"][djk]
        print(
            f"  [dJ={int(dj*100):2d}%] "
            f"R6: ext={r6a['W_extracted_mean']:.3f}±{r6a['W_extracted_std']:.3f} ({100*r6a['eta_RT_mean']:.1f}%) sig={r6a['sigma_reduction']:.2f}x | "
            f"R7: ext={r7a['W_extracted_mean']:.3f}±{r7a['W_extracted_std']:.3f} ({100*r7a['eta_RT_mean']:.1f}%) "
            f"sig={r7a['sigma_reduction']:.2f}x (vs R6p={r7a['sigma_reduction_vs_r6_pas']:.2f}x)"
        )

    dj_keys = [f"{d:.2f}" for d in DJ_GRID]
    sig_r6 = [out["results"]["r6_afm"][k]["sigma_reduction"] for k in dj_keys]
    sig_r7 = [out["results"]["r7_afm"][k]["sigma_reduction"] for k in dj_keys]
    sig_r7_vs_r6p = [out["results"]["r7_afm"][k]["sigma_reduction_vs_r6_pas"] for k in dj_keys]
    out["delta_J_crit_2x"] = {
        "r6": _interp_dj_crit([100 * d for d in DJ_GRID], sig_r6, 2.0),
        "r7_matched": _interp_dj_crit([100 * d for d in DJ_GRID], sig_r7, 2.0),
        "r7_vs_r6_pas": _interp_dj_crit([100 * d for d in DJ_GRID], sig_r7_vs_r6p, 2.0),
    }
    print(f"\n  >> delta_J_crit (sigma_red = 2.0x): R6={out['delta_J_crit_2x']['r6']}% | R7_matched={out['delta_J_crit_2x']['r7_matched']}% | R7_vs_R6_pas={out['delta_J_crit_2x']['r7_vs_r6_pas']}%")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Stage 2 finished in {time.perf_counter() - t0:.1f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_stage2()
