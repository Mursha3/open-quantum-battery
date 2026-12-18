"""Unit tests for Round 6: open-system GRAPE adjoint, fair 2q discharge, split-bond disorder, and RTN."""

import json
import unittest

import numpy as np
import qutip as qt

from r2_utils import CSV_R2_PATH, make_sxy_crab_channels
from r5_stage2_full_cycle import make_degen_dfs_pulse_fn
from sim import (
    DEFAULT_GAMMA_1,
    DEFAULT_GAMMA_PHI,
    OMEGA_0,
    _build_battery_hamiltonian_with_disorder,
    crab_envelope,
    load_experiments_r2,
)
from sim_r4 import build_gap_hamiltonian, ideal_singlet_product_state
from sim_r5 import (
    _resolve_drive_ops,
    get_thermal_hybrid_c_ops,
    simulate_full_battery_cycle,
    thermal_gibbs_state,
)
from sim_r6 import (
    heun_open_grape_value_and_grad,
    make_split_dimer_channel_fn,
    optimize_open_grape_dimer_2q,
    simulate_hold_rtn_ensemble,
)
from validator import validate_round5_cycle, validate_round6_rtn


class TestValidatorRound6(unittest.TestCase):
    def test_01_open_grape_adjoint_gradient_matches_fd(self) -> None:
        HB, Hmat, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, [0.02, -0.02, 0.01, -0.01])
        rho0 = thermal_gibbs_state(HB, 0.5, OMEGA_0).full()
        vops = _resolve_drive_ops("dimer_dfs", 4)
        keys = ("sx_A", "sy_A", "sx_B", "sy_B", "int")
        vmats = [vops[k].full() for k in keys]
        c_ops = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, 0.10, 0.15, 4), [])
        c_mats = [c.full() for c in c_ops]
        cd_mats = [c.conj().T for c in c_mats]
        cdc_sum = sum(cd @ c for cd, c in zip(cd_mats, c_mats))

        Td = 1.6
        n_steps = 20
        n_harm = 3
        t_arr = np.linspace(0.0, Td, n_steps + 1)
        dt = Td / n_steps
        env = crab_envelope(t_arr, Td)
        B = np.array([env * np.sin(m * np.pi * t_arr / Td) for m in range(1, n_harm + 1)])
        dB = np.gradient(B, dt, axis=1)

        rng = np.random.default_rng(123)
        x = rng.normal(0.0, 0.35, size=len(keys) * n_harm)
        _, grad = heun_open_grape_value_and_grad(x, [(rho0, Hmat)], vmats, B, dB, dt, c_mats, cd_mats, cdc_sum)

        eps = 1e-6
        max_err = 0.0
        for idx in (0, 3, 7, 11, 14):
            xp, xm = x.copy(), x.copy()
            xp[idx] += eps
            xm[idx] -= eps
            fp, _ = heun_open_grape_value_and_grad(xp, [(rho0, Hmat)], vmats, B, dB, dt, c_mats, cd_mats, cdc_sum)
            fm, _ = heun_open_grape_value_and_grad(xm, [(rho0, Hmat)], vmats, B, dB, dt, c_mats, cd_mats, cdc_sum)
            fd = (fp - fm) / (2.0 * eps)
            max_err = max(max_err, abs(grad[idx] - fd))
        self.assertLess(max_err, 1e-5, msg=f"Adjoint vs FD max error {max_err:.3e} >= 1e-5")

    def test_02_bright_2q_fair_discharge_valid_and_beats_local(self) -> None:
        r2 = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
        b1 = json.loads(r2["B1_robust_J0_sxy"]["params_json"])
        Tc = float(b1["T_charge"])
        fn_c = make_sxy_crab_channels(
            b1["omega_d"], b1["phase"], b1["chirp"], b1["cx"], b1["cy"],
            b1["freqs"], b1["ax"], b1["bx"], b1["ay"], b1["by"], hard_cap=True,
        )
        dummy = lambda t, Td: {"sx": np.zeros_like(t), "sy": np.zeros_like(t)}
        det = [0.02, -0.02, 0.01, -0.01]
        cyc0 = simulate_full_battery_cycle(
            fn_c, Tc, dummy, 0.5, charge_drive_mode="sxy", dis_drive_mode="sxy",
            H_gap=None, tau_ramp=0.0, tau_hold=6.0, detunings=det,
            leak_ratio=0.10, T_ratio=0.15, phi_spectrum="one_over_f", hold_me_mode="local", store_states=False,
        )
        HB, Hmat, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
        c_ops = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, 0.10, 0.15, 4), [])
        fn_d, Td, _ = optimize_open_grape_dimer_2q(
            [(cyc0["rho_unlocked"], HB, Hmat)], c_ops,
            Td_candidates=(3.2,), n_harm=6, n_steps=40, n_restarts=2, maxiter=55, seed=6002,
        )
        cyc = simulate_full_battery_cycle(
            fn_c, Tc, fn_d, Td, charge_drive_mode="sxy", dis_drive_mode="dimer_dfs",
            H_gap=None, tau_ramp=0.0, tau_hold=6.0, detunings=det,
            leak_ratio=0.10, T_ratio=0.15, phi_spectrum="one_over_f", hold_me_mode="local", store_states=True,
        )
        ok, rep = validate_round5_cycle(cyc, first_law_tol=1e-5, check_convergence=True)
        self.assertTrue(ok, msg=f"Bright 2q fair discharge failed validation: {rep['failures']}")
        self.assertGreater(cyc["metrics"]["W_extracted"], 0.30)

    def test_03_dimer_dfs_split_matches_dimer_dfs_and_disorder(self) -> None:
        with open("results_r5/stage2_full_cycle.json", "r", encoding="utf-8") as f:
            s2 = json.load(f)
        p_c = s2["pulses"]["0.15"]["dfs_charge"]
        p_d = s2["pulses"]["0.15"]["dfs_afm_dis"]
        fn_c = make_degen_dfs_pulse_fn(p_c["params"])
        fn_d = make_degen_dfs_pulse_fn(p_d["params"])
        det = [0.02, -0.015, 0.01, -0.02]
        Hg = build_gap_hamiltonian(4, topology="dimers", J_gap=0.25, Delta_gap=0.95, J_cross=0.0125)

        cyc_ref = simulate_full_battery_cycle(
            fn_c, float(p_c["T_charge"]), fn_d, float(p_d["T_dis"]),
            charge_drive_mode="dimer_dfs", dis_drive_mode="dimer_dfs",
            H_gap=Hg, tau_ramp=0.20, tau_hold=2.0, detunings=det,
            leak_ratio=0.10, T_ratio=0.15, phi_spectrum="one_over_f", store_states=False,
        )
        cyc_sp1 = simulate_full_battery_cycle(
            make_split_dimer_channel_fn(fn_c, [1.0, 1.0]), float(p_c["T_charge"]),
            make_split_dimer_channel_fn(fn_d, [1.0, 1.0]), float(p_d["T_dis"]),
            charge_drive_mode="dimer_dfs_split", dis_drive_mode="dimer_dfs_split",
            H_gap=Hg, tau_ramp=0.20, tau_hold=2.0, detunings=det,
            leak_ratio=0.10, T_ratio=0.15, phi_spectrum="one_over_f", store_states=False,
        )
        self.assertLess(abs(cyc_ref["metrics"]["W_extracted"] - cyc_sp1["metrics"]["W_extracted"]), 1e-8)

        # High disorder delta_J = 20% must still pass full validation
        b_sc = [1.20, 0.80]
        Hg_d = build_gap_hamiltonian(4, topology="dimers", J_gap=0.25, Delta_gap=0.95, bond_scales=b_sc, J_cross=0.0125)
        cyc_dis = simulate_full_battery_cycle(
            make_split_dimer_channel_fn(fn_c, b_sc), float(p_c["T_charge"]),
            make_split_dimer_channel_fn(fn_d, b_sc), float(p_d["T_dis"]),
            charge_drive_mode="dimer_dfs_split", dis_drive_mode="dimer_dfs_split",
            H_gap=Hg_d, tau_ramp=0.20, tau_hold=2.0, detunings=det,
            leak_ratio=0.10, T_ratio=0.15, phi_spectrum="one_over_f", store_states=True,
        )
        ok, rep = validate_round5_cycle(cyc_dis, first_law_tol=1e-5, check_convergence=False)
        self.assertTrue(ok, msg=f"dimer_dfs_split 20% disorder failed: {rep['failures']}")

    def test_04_rtn_expm_matches_mesolve_first_law_and_convexity(self) -> None:
        rho_s = ideal_singlet_product_state(4)
        res = simulate_hold_rtn_ensemble(
            rho_s, n_qubits=4, tau_hold=6.0, J_gap=0.25, Delta_gap=0.95,
            J_cross_ratio=0.05, gamma_rtn=0.5, delta_J_rtn=0.10,
            n_traj=6, seed=6401, keep_traj0_trace=True,
        )
        ok, rep = validate_round6_rtn(res, first_law_tol=1e-5, mesolve_tol=1e-6, check_mesolve_match=True)
        self.assertTrue(ok, msg=f"RTN validation failed: {rep['failures']}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
