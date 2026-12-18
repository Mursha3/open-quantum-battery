"""
Round 5 — Stage 4: Physical Hardware Blueprint (Si/SiGe Spin Qubits vs Superconducting Transmons).

Maps Stage 1–3 dimensionless parameters (T_crit, J_gap*, tau_hold, tau_crossover, eta_RT)
into SI / frequency / time units for:
  1. Si/SiGe quantum-dot spin qubits (f0 ~ 15 GHz, T ~ 50 mK, T1 ~ 500 us, T2* ~ 10 us, J_gap/h ~ 1.5–3 GHz)
  2. Superconducting transmons with tunable couplers (f0 ~ 5 GHz, T ~ 15 mK, T1 ~ 100 us, T2* ~ 50 us, J_gap/h ~ 50–100 MHz)

Also runs explicit validated KMS Global ME diagnostics at the REALISTIC Transmon thermal & coupling
operating points (J_gap = 0.02 -> 50 MHz, J_gap = 0.04 -> 100 MHz, T_ratio = 0.0625 -> 15 mK at 5 GHz,
plus pure-XY coupler Delta_gap = 0.0) and Si/SiGe operating points, logging to experiments_round5.csv.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

from exp2_leaky_dfs import make_detuning_ensemble
from r5_stage2_full_cycle import make_degen_dfs_pulse_fn
from sim import OMEGA_0
from sim_r4 import build_gap_hamiltonian, prepare_dfs_charged_state
from sim_r5 import (
    KB_OVER_H_MHZ_PER_MK,
    make_dimer_dfs_channel_fn,
    map_to_hardware,
    save_experiment_r5,
    simulate_full_battery_cycle,
    simulate_hold_kms,
)
from validator import validate_round5_cycle, validate_round5_kms

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R5_PATH = os.path.join(PROJECT_DIR, "experiments_round5.csv")
RESULTS_R5_DIR = os.path.join(PROJECT_DIR, "results_r5")
S1_JSON = os.path.join(RESULTS_R5_DIR, "stage1_finite_T.json")
S2_JSON = os.path.join(RESULTS_R5_DIR, "stage2_full_cycle.json")
S3_JSON = os.path.join(RESULTS_R5_DIR, "stage3_pareto.json")
OUT_JSON = os.path.join(RESULTS_R5_DIR, "stage4_blueprint.json")

TAU_HOLD = 6.0
TAU_RAMP = 0.20
LEAK_RATIO = 0.10


def _build_charge_fn_from_cfg(cfg: dict[str, Any]):
    if cfg.get("kind") == "degen":
        return make_degen_dfs_pulse_fn(cfg["params"]), float(cfg["T_charge"])
    return make_dimer_dfs_channel_fn(cfg["params"]), float(cfg["T_charge"])


def _estimate_empirical_t_crit(
    preps: list[dict[str, Any]],
    *,
    J_gap: float,
    cluster_tol: float,
    t_grid: tuple[float, ...] = (0.0, 0.01, 0.02, 0.04, 0.0625, 0.10, 0.15, 0.25),
) -> tuple[float | None, list[dict[str, float]]]:
    """Scan KMS Global ME (1/f) across T_ratio to find exact Delta_W_net_cons = 0 crossing."""
    H0 = build_gap_hamiltonian(4, topology="dimers", J_gap=0.0)
    Hg = build_gap_hamiltonian(4, topology="dimers", J_gap=J_gap, Delta_gap=1.0)
    curve = []
    for th in t_grid:
        wh_p, wh_g, wex_g = [], [], []
        for pr in preps:
            sp = simulate_hold_kms(
                pr["rho_charged"], pr["H_B_real"], pr["H_B_mat"], pr["H_B_eigvals"], H0,
                tau_hold=TAU_HOLD, leak_ratio=LEAK_RATIO, T_ratio=th, phi_spectrum="one_over_f",
                cluster_tol=cluster_tol, n_steps=101, store_states=False,
            )
            sg = simulate_hold_kms(
                pr["rho_charged"], pr["H_B_real"], pr["H_B_mat"], pr["H_B_eigvals"], Hg,
                tau_hold=TAU_HOLD, leak_ratio=LEAK_RATIO, T_ratio=th, phi_spectrum="one_over_f",
                cluster_tol=cluster_tol, n_steps=101, store_states=False,
            )
            wh_p.append(sp["metrics"]["W_hold"])
            wh_g.append(sg["metrics"]["W_hold"])
            wex_g.append(sg["metrics"]["W_ext"])
        net_c = float(np.mean(wh_g) - np.mean(wh_p) - max(0.0, float(np.mean(wex_g))))
        curve.append({"T_ratio": float(th), "Delta_W_net_cons": net_c})

    t_crit = None
    for i in range(len(curve) - 1):
        y0, y1 = curve[i]["Delta_W_net_cons"], curve[i + 1]["Delta_W_net_cons"]
        if y0 >= 0.0 > y1:
            t0_v, t1_v = curve[i]["T_ratio"], curve[i + 1]["T_ratio"]
            t_crit = float(t0_v + (0.0 - y0) * (t1_v - t0_v) / (y1 - y0))
            break
    if t_crit is None and curve[0]["Delta_W_net_cons"] < 0.0:
        t_crit = 0.0
    return t_crit, curve


def run_stage4() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R5_DIR, exist_ok=True)

    with open(S1_JSON, "r", encoding="utf-8") as f:
        s1 = json.load(f)
    with open(S2_JSON, "r", encoding="utf-8") as f:
        s2 = json.load(f)
    with open(S3_JSON, "r", encoding="utf-8") as f:
        s3 = json.load(f)

    J_STAR = float(s2["J_gap_star"])
    # Conservative 1/f T_crit at J_gap* vs passive DFS (>1.0 if never crossed in Stage 1)
    t_crit_1f_jstar_raw = s1["summary"]["one_over_f"]["T_crit_vs_passive_dfs"].get(f"{J_STAR:.2f}")
    t_crit_1f = float(t_crit_1f_jstar_raw) if t_crit_1f_jstar_raw is not None else 1.0
    t_crit_ohm_raw = s1["summary"]["ohmic"]["T_crit_vs_passive_dfs"].get(f"{J_STAR:.2f}")
    t_crit_ohm = float(t_crit_ohm_raw) if t_crit_ohm_raw is not None else 1.0
    t_crit_1f_j015 = float(s1["summary"]["one_over_f"]["T_crit_vs_passive_dfs"].get("0.15"))

    # Crossover times from Stage 3 (use T_ratio=0.15 if available, else 0.0)
    cx_00 = s3["crossovers"]["0.00"]["af_dimer_50"]["tau_cross_W_extracted"] or 2.0
    cx_15 = s3["crossovers"]["0.15"]["af_dimer_50"]["tau_cross_W_extracted"] or cx_00
    cx_erg_00 = s3["crossovers"]["0.00"]["af_dimer_50"]["tau_cross_W_hold_erg"] or 6.0
    cx_erg_15 = s3["crossovers"]["0.15"]["af_dimer_50"]["tau_cross_W_hold_erg"] or 6.0

    # Stage 2 optimal robust DFS charge & discharge pulses (T_ratio=0.15, 1/f)
    charge_fn, T_charge = _build_charge_fn_from_cfg(s2["pulses"]["0.15"]["dfs_charge"])
    dis_cfg = s2["pulses"]["0.15"]["dfs_afm_dis"]
    dis_fn = make_degen_dfs_pulse_fn(dis_cfg["params"])
    T_dis = float(dis_cfg["T_dis"])
    pas_dis_cfg = s2["pulses"]["0.15"]["dfs_pas_dis"]
    pas_dis_fn = make_degen_dfs_pulse_fn(pas_dis_cfg["params"])
    T_pas_dis = float(pas_dis_cfg["T_dis"])

    # Prebuild detuning ensemble & prepared DFS states for KMS scans
    det_ens = make_detuning_ensemble(seed=3200, n_members=5)
    preps = [prepare_dfs_charged_state(4, leak_ratio=LEAK_RATIO, detunings=d) for d in det_ens]

    # Empirical T_crit scan for realistic Transmon couplings (100 MHz => J=0.040, 50 MHz => J=0.020)
    print("\n================ Stage 4: Empirical T_crit scan for Transmon couplings ================")
    t_crit_100MHz, curve_100 = _estimate_empirical_t_crit(preps, J_gap=0.040, cluster_tol=0.05)
    t_crit_50MHz, curve_50 = _estimate_empirical_t_crit(preps, J_gap=0.020, cluster_tol=0.03)
    t_crit_80MHz, curve_80 = _estimate_empirical_t_crit(preps, J_gap=0.032, cluster_tol=0.04)
    print(
        f"  Empirical T_ratio_crit (1/f): J=0.020 (50 MHz) -> {t_crit_50MHz} | "
        f"J=0.032 (80 MHz) -> {t_crit_80MHz} | J=0.040 (100 MHz) -> {t_crit_100MHz}"
    )

    # SI Hardware Mapping for Si/SiGe Spin Qubits & Superconducting Transmons
    si_nominal = map_to_hardware(
        f0_ghz=15.0, T_bath_mk=50.0, T1_us=500.0, T2_star_us=10.0,
        J_gap_dim=J_STAR, T_ratio_crit=t_crit_1f,
        tau_hold_dim=TAU_HOLD, tau_crossover_dim=cx_15,
    )
    si_100mk_j020 = map_to_hardware(
        f0_ghz=15.0, T_bath_mk=100.0, T1_us=500.0, T2_star_us=10.0,
        J_gap_dim=0.20, T_ratio_crit=t_crit_1f,  # J/h = 1.5 GHz
        tau_hold_dim=TAU_HOLD, tau_crossover_dim=cx_15,
    )
    si_j015_exact_tcrit = map_to_hardware(
        f0_ghz=15.0, T_bath_mk=50.0, T1_us=500.0, T2_star_us=10.0,
        J_gap_dim=0.15, T_ratio_crit=t_crit_1f_j015,  # J/h = 1.125 GHz -> T_crit = 296.8 mK
        tau_hold_dim=TAU_HOLD, tau_crossover_dim=cx_15,
    )
    tr_nominal_ideal_J = map_to_hardware(
        f0_ghz=5.0, T_bath_mk=15.0, T1_us=100.0, T2_star_us=50.0,
        J_gap_dim=J_STAR, T_ratio_crit=t_crit_1f,
        tau_hold_dim=TAU_HOLD, tau_crossover_dim=cx_15,
    )
    tr_realistic_100MHz = map_to_hardware(
        f0_ghz=5.0, T_bath_mk=15.0, T1_us=100.0, T2_star_us=50.0,
        J_gap_dim=0.040, T_ratio_crit=float(t_crit_100MHz or 0.0),
        tau_hold_dim=TAU_HOLD, tau_crossover_dim=cx_15,
    )
    tr_realistic_80MHz = map_to_hardware(
        f0_ghz=5.0, T_bath_mk=15.0, T1_us=100.0, T2_star_us=50.0,
        J_gap_dim=0.032, T_ratio_crit=float(t_crit_80MHz or 0.0),
        tau_hold_dim=TAU_HOLD, tau_crossover_dim=cx_15,
    )
    tr_realistic_50MHz = map_to_hardware(
        f0_ghz=5.0, T_bath_mk=15.0, T1_us=100.0, T2_star_us=50.0,
        J_gap_dim=0.020, T_ratio_crit=float(t_crit_50MHz or 0.0),
        tau_hold_dim=TAU_HOLD, tau_crossover_dim=cx_15,
    )

    # Explicit validated KMS Global ME + Real Full-Cycle simulations at the exact platform regimes
    print("\n================ Stage 4: Hardware Operating-Point KMS + Full-Cycle Diagnostics ================")
    j_star_ghz = 15.0 * J_STAR / OMEGA_0
    diag_cases = [
        ("S4_si_15GHz_50mK", "si_sige_15GHz_50mK", si_nominal["theta_bath"], J_STAR, 1.0, 0.15,
         f"Si/SiGe 15GHz, 50mK (theta={si_nominal['theta_bath']:.4f}), J*={J_STAR:.2f} ({j_star_ghz:.3f} GHz)"),
        ("S4_si_15GHz_100mK", "si_sige_15GHz_100mK", si_100mk_j020["theta_bath"], 0.20, 1.0, 0.15,
         f"Si/SiGe 15GHz, 100mK (theta={si_100mk_j020['theta_bath']:.4f}), J=0.20 (1.500 GHz)"),
        ("S4_tr_100MHz_15mK", "transmon_100MHz_15mK", tr_realistic_100MHz["theta_bath"], 0.040, 1.0, 0.05,
         f"Transmon 5GHz, 15mK (theta={tr_realistic_100MHz['theta_bath']:.4f}), J=0.040 (100 MHz => kBT/4J=0.78)"),
        ("S4_tr_50MHz_15mK", "transmon_50MHz_15mK", tr_realistic_50MHz["theta_bath"], 0.020, 1.0, 0.03,
         f"Transmon 5GHz, 15mK (theta={tr_realistic_50MHz['theta_bath']:.4f}), J=0.020 (50 MHz => kBT/4J=1.56)"),
        ("S4_tr_100MHz_XY_coupler", "transmon_100MHz_XY", tr_realistic_100MHz["theta_bath"], 0.040, 0.0, 0.05,
         f"Transmon pure-XY coupler (Delta_gap=0, J=100 MHz, 15 mK)"),
        ("S4_tr_strong_400MHz", "transmon_400MHz_15mK", tr_realistic_100MHz["theta_bath"], 0.160, 1.0, 0.15,
         f"Transmon ultrastrong coupler (J=0.160 => 400 MHz, 15 mK)"),
    ]

    diag_results: dict[str, Any] = {}
    for eid, name, th_b, jg, dlg, ctol, note in diag_cases:
        H0 = build_gap_hamiltonian(4, topology="dimers", J_gap=0.0)
        Hg = build_gap_hamiltonian(4, topology="dimers", J_gap=jg, Delta_gap=dlg)

        # 1) KMS Hold comparison (consistent with Stage 1 prepared DFS state)
        wh_p, wh_g, wex_g = [], [], []
        for idx, pr in enumerate(preps):
            sp = simulate_hold_kms(
                pr["rho_charged"], pr["H_B_real"], pr["H_B_mat"], pr["H_B_eigvals"], H0,
                tau_hold=TAU_HOLD, leak_ratio=LEAK_RATIO, T_ratio=th_b, phi_spectrum="one_over_f",
                cluster_tol=ctol, n_steps=121, store_states=False,
            )
            sg = simulate_hold_kms(
                pr["rho_charged"], pr["H_B_real"], pr["H_B_mat"], pr["H_B_eigvals"], Hg,
                tau_hold=TAU_HOLD, leak_ratio=LEAK_RATIO, T_ratio=th_b, phi_spectrum="one_over_f",
                cluster_tol=ctol, n_steps=121, store_states=(idx == 0),
            )
            if idx == 0:
                ok_k, rep_k = validate_round5_kms(sg, first_law_tol=1e-5, check_convergence=True, check_second_law=True)
                if not ok_k:
                    raise RuntimeError(f"Stage 4 KMS {eid} failed validation: {rep_k['failures']}")
            wh_p.append(sp["metrics"]["W_hold"])
            wh_g.append(sg["metrics"]["W_hold"])
            wex_g.append(sg["metrics"]["W_ext"])

        # 2) Real full 5-stage physical cycle at this hardware operating point (Gap vs Passive DFS)
        cyc_vals: dict[str, list[float]] = {k: [] for k in (
            "W_charge", "W_lock_unlock", "W_hold_erg", "W_extracted",
            "W_extracted_net", "E_in_total", "eta_RT", "eta_RT_rev",
            "Q_cycle", "Sigma_hold", "first_law_err",
        )}
        pas_cyc_hold, pas_cyc_ext = [], []
        step_err = 0.0
        for idx, det in enumerate(det_ens):
            cyc_pas = simulate_full_battery_cycle(
                charge_fn, T_charge, pas_dis_fn, T_pas_dis,
                charge_drive_mode="dimer_dfs", dis_drive_mode="dimer_dfs",
                H_gap=None, tau_ramp=0.0, tau_hold=TAU_HOLD, detunings=det,
                leak_ratio=LEAK_RATIO, T_ratio=th_b, phi_spectrum="one_over_f",
                hold_me_mode="global_unified", cluster_tol=ctol, store_states=False,
            )
            cyc_gap = simulate_full_battery_cycle(
                charge_fn, T_charge, dis_fn, T_dis,
                charge_drive_mode="dimer_dfs", dis_drive_mode="dimer_dfs",
                H_gap=Hg, tau_ramp=TAU_RAMP, tau_hold=TAU_HOLD, detunings=det,
                leak_ratio=LEAK_RATIO, T_ratio=th_b, phi_spectrum="one_over_f",
                hold_me_mode="global_unified", cluster_tol=ctol, store_states=(idx == 0),
            )
            if idx == 0:
                ok_c, rep_c = validate_round5_cycle(
                    cyc_gap, first_law_tol=1e-5, check_convergence=True
                )
                if not ok_c:
                    raise RuntimeError(f"Stage 4 Cycle {eid} failed validation: {rep_c['failures']}")
                step_err = float(rep_c["step_conv_err"])
            pas_cyc_hold.append(float(cyc_pas["metrics"]["W_hold_erg"]))
            pas_cyc_ext.append(float(cyc_pas["metrics"]["W_extracted"]))
            for k in cyc_vals:
                cyc_vals[k].append(float(cyc_gap["metrics"][k]))

        wp_m, wg_m, wex_m = float(np.mean(wh_p)), float(np.mean(wh_g)), float(np.mean(wex_g))
        net_c_kms = (wg_m - wp_m) - max(0.0, wex_m)
        sig_red_kms = float(np.std(wh_p) / max(np.std(wh_g), 1e-9))

        cyc_net_cons = (float(np.mean(cyc_vals["W_hold_erg"])) - float(np.mean(pas_cyc_hold))) - max(
            0.0, float(np.mean(cyc_vals["W_lock_unlock"]))
        )
        cyc_sig_red = float(np.std(pas_cyc_ext) / max(np.std(cyc_vals["W_extracted"]), 1e-9))

        diag_results[name] = {
            "T_ratio": float(th_b), "J_gap": float(jg), "Delta_gap": float(dlg),
            "W_hold_passive_kms": wp_m, "W_hold_gap_kms": wg_m, "W_ext_kms": wex_m,
            "Delta_W_net_cons": float(net_c_kms), "sigma_reduction_kms": sig_red_kms,
            "cycle_W_charge_in": float(np.mean(cyc_vals["W_charge"])),
            "cycle_W_lock_unlock": float(np.mean(cyc_vals["W_lock_unlock"])),
            "cycle_W_hold_erg": float(np.mean(cyc_vals["W_hold_erg"])),
            "cycle_W_extracted": float(np.mean(cyc_vals["W_extracted"])),
            "cycle_W_extracted_std": float(np.std(cyc_vals["W_extracted"])),
            "cycle_W_extracted_passive": float(np.mean(pas_cyc_ext)),
            "cycle_W_extracted_net": float(np.mean(cyc_vals["W_extracted_net"])),
            "cycle_E_in_total": float(np.mean(cyc_vals["E_in_total"])),
            "cycle_eta_RT": float(np.mean(cyc_vals["eta_RT"])),
            "cycle_eta_RT_rev": float(np.mean(cyc_vals["eta_RT_rev"])),
            "cycle_Delta_W_net_cons": float(cyc_net_cons),
            "cycle_sigma_reduction": cyc_sig_red,
            "cycle_Q_total": float(np.mean(cyc_vals["Q_cycle"])),
            "cycle_Sigma_min": float(np.min(cyc_vals["Sigma_hold"])),
            "kBT_over_4J": float((th_b * OMEGA_0) / max(4.0 * jg, 1e-9)),
            "first_law_err": float(np.max(cyc_vals["first_law_err"])),
            "step_conv_err": step_err,
        }
        save_experiment_r5(CSV_R5_PATH, {
            "exp_id": eid,
            "stage": "stage4_blueprint",
            "N": 4,
            "regime": name,
            "me_mode": "global_unified",
            "phi_spectrum": "one_over_f",
            "T_ratio": round(th_b, 5),
            "J_gap": round(jg, 4),
            "r_leak": LEAK_RATIO,
            "tau_hold": TAU_HOLD,
            "capacity_pct": 50.0,
            "W_charge_in": round(diag_results[name]["cycle_W_charge_in"], 6),
            "W_lock_unlock": round(diag_results[name]["cycle_W_lock_unlock"], 6),
            "W_hold_erg": round(diag_results[name]["cycle_W_hold_erg"], 6),
            "W_extracted": round(diag_results[name]["cycle_W_extracted"], 6),
            "W_extracted_net": round(diag_results[name]["cycle_W_extracted_net"], 6),
            "E_in_total": round(diag_results[name]["cycle_E_in_total"], 6),
            "eta_RT": round(diag_results[name]["cycle_eta_RT"], 6),
            "eta_RT_rev": round(diag_results[name]["cycle_eta_RT_rev"], 6),
            "Delta_W_net_cons": round(net_c_kms, 6),
            "W_hold_std": round(float(np.std(wh_g)), 6),
            "W_extracted_std": round(diag_results[name]["cycle_W_extracted_std"], 6),
            "sigma_reduction": round(cyc_sig_red, 4),
            "Q_total": round(diag_results[name]["cycle_Q_total"], 6),
            "Sigma_second_law": round(diag_results[name]["cycle_Sigma_min"], 6),
            "first_law_err": f"{diag_results[name]['first_law_err']:.3e}",
            "step_conv_err": f"{step_err:.5f}",
            "validated": True,
            "notes": note,
            "params_json": json.dumps(diag_results[name]),
        })
        print(
            f"  [{name:23s}] theta={th_b:.4f} J={jg:.3f} (kBT/4J={diag_results[name]['kBT_over_4J']:.2f}) | "
            f"kms_net={net_c_kms:+.4f} | W_ext={diag_results[name]['cycle_W_extracted']:.3f} "
            f"eta_RT={diag_results[name]['cycle_eta_RT']*100:.1f}% sig_cyc={cyc_sig_red:.2f}x"
        )

    out = {
        "T_crit_1f_Jstar_lb": t_crit_1f,
        "T_crit_ohm_Jstar_lb": t_crit_ohm,
        "T_crit_1f_J015": t_crit_1f_j015,
        "transmon_T_crit_scans": {
            "J0040_100MHz": {"T_ratio_crit": t_crit_100MHz, "curve": curve_100},
            "J0032_80MHz": {"T_ratio_crit": t_crit_80MHz, "curve": curve_80},
            "J0020_50MHz": {"T_ratio_crit": t_crit_50MHz, "curve": curve_50},
        },
        "crossover_dim": {
            "T0_Wext": cx_00, "T15_Wext": cx_15,
            "T0_Werg": cx_erg_00, "T15_Werg": cx_erg_15,
        },
        "platforms": {
            "si_sige_nominal": si_nominal,
            "si_sige_100mK_J020": si_100mk_j020,
            "si_sige_J015_exact_Tcrit": si_j015_exact_tcrit,
            "transmon_ideal_J": tr_nominal_ideal_J,
            "transmon_100MHz": tr_realistic_100MHz,
            "transmon_80MHz": tr_realistic_80MHz,
            "transmon_50MHz": tr_realistic_50MHz,
        },
        "diagnostics": diag_results,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nStage 4 finished in {time.perf_counter() - t0:.2f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_stage4()
