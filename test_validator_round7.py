"""Unit tests for Round 7: Cavity-Dimer QED, Fock convergence, jointly-robust GRAPE, trigger & extraction."""

import unittest

import numpy as np
import qutip as qt

from sim import DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, OMEGA_0, _build_battery_hamiltonian_with_disorder, crab_envelope
from sim_r4 import ideal_singlet_product_state
from sim_r5 import _resolve_drive_ops, get_thermal_hybrid_c_ops, thermal_gibbs_state
from sim_r7 import (
    heun_joint_charge_val_grad,
    heun_joint_discharge_val_grad,
    simulate_cavity_dimer_hold,
    simulate_cavity_extraction,
)
from validator import validate_round7_cavity


class TestValidatorRound7(unittest.TestCase):
    def test_01_cavity_qed_fock_convergence_and_first_second_law(self) -> None:
        rho_s = ideal_singlet_product_state(2)
        res = simulate_cavity_dimer_hold(
            rho_s, n_qubits=2, n_fock=5, tau_hold=6.0, g0=0.25,
            delta_g_vec=[0.10, -0.10], Delta_c=0.0, kappa=0.30,
            J_gap=0.25, detunings=[0.05, -0.05], T_ratio=0.15,
            me_mode="global_full_secular", n_steps=61, store_states=True,
        )
        ok, rep = validate_round7_cavity(res, check_fock_conv=True, check_step_conv=True, check_second_law=True)
        self.assertTrue(ok, msg=f"Cavity-Dimer QED Global ME failed: {rep['failures']}")
        self.assertGreater(res["metrics"]["Sigma_total"], 0.0)

        # Under-truncated N_fock=2 must fail Fock tail check when starting from |ee, 0> (2 excitations)
        rho_ee = qt.ket2dm(qt.tensor(qt.basis(2, 0), qt.basis(2, 0)))
        bad = simulate_cavity_dimer_hold(
            rho_ee, n_qubits=2, n_fock=2, tau_hold=3.0, g0=0.35,
            kappa=0.10, J_gap=0.0, T_ratio=0.15, me_mode="local", n_steps=41, store_states=True,
        )
        ok_bad, _ = validate_round7_cavity(bad, check_fock_conv=False, check_step_conv=False, check_second_law=False)
        self.assertFalse(ok_bad, msg="Validator failed to reject under-truncated N_fock=2!")

    def test_02_cavity_purcell_resonance_and_gap_suppression(self) -> None:
        rho_s = ideal_singlet_product_state(2)
        # At Delta_c = 0.0 and detuning [+0.06, -0.06], +J_gap=0.25 suppresses leakage vs J=0
        r_pas = simulate_cavity_dimer_hold(
            rho_s, n_qubits=2, n_fock=5, tau_hold=6.0, g0=0.25,
            delta_g_vec=[0.10, -0.10], Delta_c=0.0, kappa=0.30,
            J_gap=0.0, detunings=[0.06, -0.06], T_ratio=0.0, me_mode="local", n_steps=61, store_states=False,
        )
        r_afm = simulate_cavity_dimer_hold(
            rho_s, n_qubits=2, n_fock=5, tau_hold=6.0, g0=0.25,
            delta_g_vec=[0.10, -0.10], Delta_c=0.0, kappa=0.30,
            J_gap=0.25, detunings=[0.06, -0.06], T_ratio=0.0, me_mode="local", n_steps=61, store_states=False,
        )
        self.assertGreater(r_afm["metrics"]["W_hold"], r_pas["metrics"]["W_hold"] + 0.15)

        # At accidental resonance Delta_c = -4*J_gap = -1.0 with delta_g=15%, AF gap loses protection vs Delta_c=0
        r_res = simulate_cavity_dimer_hold(
            rho_s, n_qubits=2, n_fock=5, tau_hold=6.0, g0=0.25,
            delta_g_vec=[0.15, -0.15], Delta_c=-1.0, kappa=0.30,
            J_gap=0.25, detunings=[0.06, -0.06], T_ratio=0.0, me_mode="local", n_steps=61, store_states=False,
        )
        r_opt = simulate_cavity_dimer_hold(
            rho_s, n_qubits=2, n_fock=5, tau_hold=6.0, g0=0.25,
            delta_g_vec=[0.15, -0.15], Delta_c=0.5, kappa=0.30,
            J_gap=0.25, detunings=[0.06, -0.06], T_ratio=0.0, me_mode="local", n_steps=61, store_states=False,
        )
        self.assertGreater(r_opt["metrics"]["W_hold"], r_res["metrics"]["W_hold"])

    def test_03_jointly_robust_grape_gradient_matches_fd(self) -> None:
        vops = _resolve_drive_ops("dimer_dfs_split", 4)
        op_x = (vops["sx_A"] - vops["sx_B"]).full()
        op_y = (vops["sy_A"] - vops["sy_B"]).full()
        op_z0 = vops["zz_01"].full()
        op_z1 = vops["zz_23"].full()
        P_ss = ideal_singlet_product_state(4).full()
        c_ops = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, 0.10, 0.15, 4), [])
        c_mats = [c.full() for c in c_ops]
        cd_mats = [c.conj().T for c in c_mats]
        cdc_sum = sum(cd @ c for cd, c in zip(cd_mats, c_mats))

        HB1, Hm1, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, [0.04, -0.04, 0.02, -0.02])
        HB2, Hm2, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, [-0.03, 0.03, -0.02, 0.02])
        r1 = thermal_gibbs_state(HB1, 0.5, OMEGA_0).full()
        r2 = thermal_gibbs_state(HB2, 0.5, OMEGA_0).full()
        train = [(r1, Hm1, 1.15, 0.85), (r2, Hm2, 0.85, 1.15)]

        Td, n_steps, n_harm = 1.6, 18, 3
        t_arr = np.linspace(0.0, Td, n_steps + 1)
        dt = Td / n_steps
        env = crab_envelope(t_arr, Td)
        B = np.array([env * np.sin(m * np.pi * t_arr / Td) for m in range(1, n_harm + 1)])
        dB = np.gradient(B, dt, axis=1)
        rng = np.random.default_rng(7003)
        x = rng.normal(0.0, 0.35, size=3 * n_harm)
        eps = 1e-6

        _, gc = heun_joint_charge_val_grad(x, train, P_ss, op_x, op_y, op_z0, op_z1, B, dB, dt, c_mats, cd_mats, cdc_sum, lam_var=8.0)
        _, gd = heun_joint_discharge_val_grad(x, train, op_x, op_y, op_z0, op_z1, B, dB, dt, c_mats, cd_mats, cdc_sum, lam_var=3.0)
        for idx in (0, 3, 6):
            xp, xm = x.copy(), x.copy()
            xp[idx] += eps
            xm[idx] -= eps
            fpc, _ = heun_joint_charge_val_grad(xp, train, P_ss, op_x, op_y, op_z0, op_z1, B, dB, dt, c_mats, cd_mats, cdc_sum, lam_var=8.0)
            fmc, _ = heun_joint_charge_val_grad(xm, train, P_ss, op_x, op_y, op_z0, op_z1, B, dB, dt, c_mats, cd_mats, cdc_sum, lam_var=8.0)
            self.assertLess(abs(gc[idx] - (fpc - fmc) / (2 * eps)), 1e-5)

            fpd, _ = heun_joint_discharge_val_grad(xp, train, op_x, op_y, op_z0, op_z1, B, dB, dt, c_mats, cd_mats, cdc_sum, lam_var=3.0)
            fmd, _ = heun_joint_discharge_val_grad(xm, train, op_x, op_y, op_z0, op_z1, B, dB, dt, c_mats, cd_mats, cdc_sum, lam_var=3.0)
            self.assertLess(abs(gd[idx] - (fpd - fmd) / (2 * eps)), 1e-5)

    def test_04_phase_trigger_zero_work_and_singlet_to_triplet(self) -> None:
        rho_s = ideal_singlet_product_state(2)
        res = simulate_cavity_extraction(
            rho_s, n_qubits=2, n_fock=4, mode="single", g0=0.30, kappa=0.05, T_trig=1.4, T_swap=12.0, n_steps_swap=121
        )
        m = res["metrics"]
        self.assertLess(abs(m["W_trig"]), 1e-5, msg=f"Phase trigger work {m['W_trig']} not zero!")
        self.assertLess(m["first_law_err"], 1e-5)
        self.assertGreater(m["W_cav_max"], 1.4)

    def test_05_N4_simultaneous_one_third_trapping_vs_sequential(self) -> None:
        rho_ss = ideal_singlet_product_state(4)
        r_sim = simulate_cavity_extraction(
            rho_ss, n_qubits=4, n_fock=5, mode="simultaneous", g0=0.30, kappa=0.20, T_trig=1.4, T_swap=28.0, n_steps_swap=221
        )
        r_seq = simulate_cavity_extraction(
            rho_ss, n_qubits=4, n_fock=5, mode="sequential", g0=0.30, kappa=0.20, T_trig=1.4, T_swap=44.0, J_lock=0.45, n_steps_swap=281
        )
        self.assertLess(r_sim["metrics"]["first_law_err"], 1e-5)
        self.assertLess(r_seq["metrics"]["first_law_err"], 1e-5)
        # Simultaneous must trap ~1/3 (~1.333) of initial energy 4.0; sequential releases almost all!
        self.assertGreater(r_sim["metrics"]["E_B_end"], 1.20)
        self.assertGreater(r_seq["metrics"]["E_emit"], 3.50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
