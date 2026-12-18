"""Unit tests for Round 5 KMS Global ME, Spohn Second Law, 5-stage physical cycle, and SI mapping."""

import json
import unittest

import numpy as np
import qutip as qt

from r2_utils import CSV_R2_PATH, load_baselines_r2, make_sxy_crab_channels
from sim import OMEGA_0, OMEGA_MAX, _build_battery_hamiltonian_with_disorder, crab_envelope, flat_top_envelope, load_experiments_r2
from sim_r4 import build_gap_hamiltonian, prepare_dfs_charged_state
from sim_r5 import (
    build_kms_global_c_ops,
    make_dimer_dfs_channel_fn,
    make_hybrid_asym_channel_fn,
    map_to_hardware,
    simulate_full_battery_cycle,
    simulate_hold_kms,
    thermal_gibbs_state,
)
from validator import validate_round5_cycle, validate_round5_kms

DET_REP = [0.06, -0.055, 0.05, -0.055]


class TestValidatorRound5(unittest.TestCase):
    def test_01_kms_gibbs_fixed_point(self) -> None:
        H_B_real, _, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, DET_REP)
        H_gap = build_gap_hamiltonian(4, topology="dimers", J_gap=0.25, Delta_gap=0.95)
        H_tot = H_B_real + H_gap
        T_ratio = 0.25
        rho_th = thermal_gibbs_state(H_tot, T_ratio, omega_0=OMEGA_0)

        for spec in ("ohmic", "one_over_f"):
            ck, cd0 = build_kms_global_c_ops(
                H_tot, n_qubits=4, leak_ratio=0.10, T_ratio=T_ratio, phi_spectrum=spec, cluster_tol=1e-9
            )
            liouv = qt.liouvillian(H_tot, ck + cd0)
            res = qt.vector_to_operator(liouv * qt.operator_to_vector(rho_th))
            norm_res = float(np.linalg.norm(res.full()))
            self.assertLess(norm_res, 1e-11, msg=f"Gibbs fixed-point residual {norm_res} >= 1e-11 for {spec}")

    def test_02_finite_T_first_and_second_law_spohn(self) -> None:
        H_gap = build_gap_hamiltonian(4, topology="dimers", J_gap=0.25, Delta_gap=1.0)
        for tr in (0.20, 0.50):
            prep = prepare_dfs_charged_state(4, leak_ratio=0.10, detunings=DET_REP)
            s = simulate_hold_kms(
                prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
                H_gap, tau_hold=6.0, n_qubits=4, leak_ratio=0.10, T_ratio=tr,
                phi_spectrum="one_over_f", me_mode="global_unified",
            )
            passed, rep = validate_round5_kms(s, first_law_tol=1e-5, check_convergence=True, check_second_law=True)
            self.assertTrue(passed, msg=f"KMS hold validation failed at T={tr}: {rep}")
            self.assertGreater(s["metrics"]["Sigma_total"], 0.0)

    def test_03_one_over_f_stronger_than_ohmic_at_small_gap(self) -> None:
        prep = prepare_dfs_charged_state(4, leak_ratio=0.10, detunings=DET_REP)
        H_gap = build_gap_hamiltonian(4, topology="dimers", J_gap=0.15, Delta_gap=1.0)
        s_ohm = simulate_hold_kms(
            prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
            H_gap, tau_hold=6.0, n_qubits=4, leak_ratio=0.10, T_ratio=0.35, phi_spectrum="ohmic",
        )
        s_1f = simulate_hold_kms(
            prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
            H_gap, tau_hold=6.0, n_qubits=4, leak_ratio=0.10, T_ratio=0.35, phi_spectrum="one_over_f",
        )
        self.assertLess(s_1f["metrics"]["W_hold"], s_ohm["metrics"]["W_hold"])

    def test_04_full_5stage_cycle_first_law_and_work_extraction(self) -> None:
        r2_rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
        dfs_p = json.loads(r2_rows["A_col_dfs_long_N4"]["params_json"])
        T_dfs = float(dfs_p["T_charge"])
        fn_dfs_c = make_dimer_dfs_channel_fn(dfs_p, n_qubits=4)
        T_dis_dfs = 2.8

        def fn_dfs_d(t: np.ndarray, T_d: float) -> dict[str, np.ndarray]:
            t_arr = np.asarray(t, dtype=float)
            env = crab_envelope(t_arr, T_d)
            ci = 0.50 * flat_top_envelope(t_arr, T_d, ramp=0.15 * T_d)
            return {"sx_A": 0.70 * env, "sy_A": 0.0 * env, "sx_B": -0.70 * env, "sy_B": 0.0 * env, "int": ci}

        H_gap = build_gap_hamiltonian(4, topology="dimers", J_gap=0.40, Delta_gap=0.95, J_cross=0.02)

        for tr in (0.0, 0.15):
            cyc = simulate_full_battery_cycle(
                fn_dfs_c, T_dfs, fn_dfs_d, T_dis_dfs,
                charge_drive_mode="dimer_dfs", dis_drive_mode="dimer_dfs",
                H_gap=H_gap, tau_ramp=0.20, tau_hold=6.0, detunings=DET_REP,
                leak_ratio=0.10, T_ratio=tr, phi_spectrum="one_over_f",
            )
            passed, rep = validate_round5_cycle(cyc, check_convergence=(tr == 0.15))
            self.assertTrue(passed, msg=f"AF-Dimer 5-stage cycle failed at T={tr}: {rep}")
            m = cyc["metrics"]
            self.assertGreater(m["W_extracted"], 1.5)
            self.assertGreater(m["eta_RT"], 0.30)

        b4_p = load_baselines_r2()["local"]["4"]["params"]
        T_b = float(b4_p["T_charge"])
        fn_b_c = make_sxy_crab_channels(
            b4_p["omega_d"], b4_p["phase"], b4_p["chirp"], b4_p["cx"], b4_p["cy"],
            b4_p["freqs"], b4_p["ax"], b4_p["bx"], b4_p["ay"], b4_p["by"], hard_cap=True,
        )
        T_dis_b = 1.6

        def fn_b_d(t: np.ndarray, T_d: float) -> dict[str, np.ndarray]:
            t_arr = np.asarray(t, dtype=float)
            env = OMEGA_MAX * crab_envelope(t_arr, T_d)
            return {"sx": env * np.cos(OMEGA_0 * t_arr + 0.5), "sy": env * np.sin(OMEGA_0 * t_arr + 0.5)}

        cyc_b = simulate_full_battery_cycle(
            fn_b_c, T_b, fn_b_d, T_dis_b,
            charge_drive_mode="sxy", dis_drive_mode="sxy",
            H_gap=None, tau_ramp=0.0, tau_hold=0.5, detunings=DET_REP,
            leak_ratio=0.10, T_ratio=0.15, phi_spectrum="one_over_f", hold_me_mode="local",
        )
        pb, rep_b = validate_round5_cycle(cyc_b, check_convergence=True)
        self.assertTrue(pb, msg=f"Bright J=0 5-stage cycle failed: {rep_b}")
        self.assertGreater(cyc_b["metrics"]["W_extracted"], 1.5)

    def test_05_hybrid_75_asymmetric_dimer_preparation(self) -> None:
        r2_rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
        dfs_p = json.loads(r2_rows["A_col_dfs_long_N4"]["params_json"])
        T_hyb = float(dfs_p["T_charge"])
        dfs2_p = dict(dfs_p)
        dfs2_p["c_int"] = 2.0 * float(dfs_p["c_int"])
        dfs2_p["a_int"] = [2.0 * float(v) for v in dfs_p["a_int"]]
        dfs2_p["b_int"] = [2.0 * float(v) for v in dfs_p["b_int"]]
        # Strong resonant pi-pulse on bright dimer (2,3) alongside DFS singlet prep on (0,1)
        bright2_p = {
            "omega_d": OMEGA_0,
            "phase": 0.0,
            "chirp": 0.0,
            "cx": 2.6,
            "cy": 2.6,
            "freqs": [1.0],
            "ax": [0.0],
            "bx": [0.0],
            "ay": [0.0],
            "by": [0.0],
        }
        fn_hyb_c = make_hybrid_asym_channel_fn(dfs2_p, bright2_p, n_qubits=4)

        def fn_hyb_d(t: np.ndarray, T_d: float) -> dict[str, np.ndarray]:
            t_arr = np.asarray(t, dtype=float)
            env = crab_envelope(t_arr, T_d)
            ci = 1.10 * flat_top_envelope(t_arr, T_d, ramp=0.15 * T_d)
            return {
                "sx_0": 0.85 * env, "sy_0": 0.0 * env,
                "sx_1": -0.85 * env, "sy_1": 0.0 * env,
                "zz_01": ci,
                "sx_23": 0.9 * env * np.cos(OMEGA_0 * t_arr),
                "sy_23": 0.9 * env * np.sin(OMEGA_0 * t_arr),
            }

        H_gap_01 = build_gap_hamiltonian(4, topology="dimers", J_gap=0.40, bond_scales=[1.0, 0.0])

        cyc_h = simulate_full_battery_cycle(
            fn_hyb_c, T_hyb, fn_hyb_d, 2.8,
            charge_drive_mode="hybrid_asym_dimer", dis_drive_mode="hybrid_asym_dimer",
            H_gap=H_gap_01, tau_ramp=0.20, tau_hold=2.0, detunings=DET_REP,
            leak_ratio=0.10, T_ratio=0.0,
        )
        ph, rh = validate_round5_cycle(cyc_h, check_convergence=False)
        self.assertTrue(ph, msg=f"Hybrid asymmetric dimer cycle failed: {rh}")
        self.assertGreater(cyc_h["metrics"]["E_end"], 4.8)  # > 60% capacity (~75% target)
        self.assertGreater(cyc_h["metrics"]["W_extracted"], 1.2)

    def test_06_hardware_unit_conversion_consistency(self) -> None:
        si = map_to_hardware(
            f0_ghz=15.0, T_bath_mk=50.0, T1_us=500.0, T2_star_us=10.0,
            J_gap_dim=0.40, T_ratio_crit=0.50, tau_hold_dim=6.0, tau_crossover_dim=6.5,
        )
        self.assertAlmostEqual(si["J_gap_MHz"], 3000.0, places=5)
        self.assertAlmostEqual(si["gap_4J_MHz"], 12000.0, places=5)
        self.assertAlmostEqual(si["tau_hold_us"], 180.0, places=5)
        self.assertAlmostEqual(si["T_crit_mK"], 0.50 * 15000.0 / 20.83661912, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
