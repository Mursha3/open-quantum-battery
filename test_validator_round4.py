"""Unit tests for Round 4 thermodynamic validator, Global ME, switching work, and N=6."""

import unittest

import numpy as np

from sim import OMEGA_0, get_base_operators
from sim_r4 import (
    build_gap_hamiltonian,
    prepare_dfs_charged_state,
    simulate_hold_thermo,
)
from validator import validate_round4_thermo

DET_REP = [0.06, -0.055, 0.05, -0.055]


class TestValidatorRound4(unittest.TestCase):
    def test_01_first_law_quench_and_ramps_plus_gauge_invariance(self) -> None:
        prep = prepare_dfs_charged_state(4, leak_ratio=0.10, detunings=DET_REP)
        H_gap = build_gap_hamiltonian(4, topology="dimers", J_gap=0.25, Delta_gap=1.0)
        id4 = get_base_operators(4, OMEGA_0)["id_full"]

        w_exts = []
        for tau_r in (0.0, 0.05, 0.50):
            s = simulate_hold_thermo(
                prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
                H_gap, tau_hold=6.0, tau_ramp=tau_r, leak_ratio=0.10, me_mode="local",
            )
            passed, rep = validate_round4_thermo(s, first_law_tol=1e-5, check_convergence=True)
            self.assertTrue(passed, msg=f"tau_ramp={tau_r} failed: {rep}")
            self.assertLess(s["metrics"]["first_law_err"], 1e-6)
            w_exts.append(s["metrics"]["W_ext"])

        # Gauge shift H_gap -> H_gap + 1.25 * I must leave W_ext, Q_total, and W_hold invariant!
        s_base = simulate_hold_thermo(
            prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
            H_gap, tau_hold=6.0, tau_ramp=0.20, leak_ratio=0.10, me_mode="local",
        )
        s_shift = simulate_hold_thermo(
            prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
            H_gap + 1.25 * id4, tau_hold=6.0, tau_ramp=0.20, leak_ratio=0.10, me_mode="local",
        )
        self.assertAlmostEqual(s_base["metrics"]["W_ext"], s_shift["metrics"]["W_ext"], places=6)
        self.assertAlmostEqual(s_base["metrics"]["Q_total"], s_shift["metrics"]["Q_total"], places=6)
        self.assertAlmostEqual(s_base["metrics"]["W_hold"], s_shift["metrics"]["W_hold"], places=6)

    def test_02_global_me_matches_local_at_J0(self) -> None:
        H_zero = build_gap_hamiltonian(4, topology="dimers", J_gap=0.0)
        for r_leak in (0.0, 0.10):
            prep = prepare_dfs_charged_state(4, leak_ratio=r_leak, detunings=DET_REP)
            s_loc = simulate_hold_thermo(
                prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
                H_zero, tau_hold=6.0, tau_ramp=0.0, leak_ratio=r_leak, me_mode="local",
            )
            s_uni = simulate_hold_thermo(
                prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
                H_zero, tau_hold=6.0, tau_ramp=0.0, leak_ratio=r_leak, me_mode="global_unified",
            )
            self.assertLess(abs(s_loc["metrics"]["W_hold"] - s_uni["metrics"]["W_hold"]), 1e-5)

    def test_03_global_me_obeys_second_law_while_local_violates_at_strong_coupling(self) -> None:
        prep = prepare_dfs_charged_state(4, leak_ratio=0.10, detunings=DET_REP)
        H_strong = build_gap_hamiltonian(4, topology="dimers", J_gap=1.0, Delta_gap=1.0)

        s_loc = simulate_hold_thermo(
            prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
            H_strong, tau_hold=6.0, tau_ramp=0.0, leak_ratio=0.10, me_mode="local",
        )
        p_loc_sec, _ = validate_round4_thermo(s_loc, check_convergence=False, check_second_law=True)
        self.assertFalse(p_loc_sec, msg="Expected Local ME at J_gap=1.0 to violate Second Law!")
        self.assertGreater(s_loc["metrics"]["Q_deph"], 0.1)

        s_glob = simulate_hold_thermo(
            prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
            H_strong, tau_hold=6.0, tau_ramp=0.0, leak_ratio=0.10, me_mode="global_full_secular",
        )
        p_glob, rep_g = validate_round4_thermo(s_glob, check_convergence=True, check_second_law=True)
        self.assertTrue(p_glob, msg=f"Full-Secular Global ME failed validation: {rep_g}")
        self.assertAlmostEqual(s_glob["metrics"]["Q_deph"], 0.0, places=8)

    def test_04_ferromagnetic_vs_antiferromagnetic_switching_work(self) -> None:
        prep = prepare_dfs_charged_state(4, leak_ratio=0.10, detunings=DET_REP)
        H_zero = build_gap_hamiltonian(4, topology="dimers", J_gap=0.0)
        s_pas = simulate_hold_thermo(
            prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
            H_zero, tau_hold=6.0, tau_ramp=0.0, leak_ratio=0.10, me_mode="local",
        )
        w_pas = s_pas["metrics"]["W_hold"]

        H_ferro = build_gap_hamiltonian(4, topology="dimers", J_gap=-0.50)
        s_ferro = simulate_hold_thermo(
            prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
            H_ferro, tau_hold=6.0, tau_ramp=0.0, leak_ratio=0.10, me_mode="local",
        )
        dW_f = s_ferro["metrics"]["W_hold"] - w_pas
        self.assertGreater(s_ferro["metrics"]["W_ext"], 0.25)
        self.assertLess(dW_f - s_ferro["metrics"]["W_ext"], 0.0)

        H_afm = build_gap_hamiltonian(4, topology="dimers", J_gap=+0.25)
        s_afm = simulate_hold_thermo(
            prep["rho_charged"], prep["H_B_real"], prep["H_B_mat"], prep["H_B_eigvals"],
            H_afm, tau_hold=6.0, tau_ramp=0.0, leak_ratio=0.10, me_mode="local",
        )
        dW_a = s_afm["metrics"]["W_hold"] - w_pas
        self.assertLess(s_afm["metrics"]["W_ext"], 0.0)
        self.assertGreater(dW_a - max(0.0, s_afm["metrics"]["W_ext"]), 0.05)

    def test_05_xxz_pure_zz_pure_xx_commutators(self) -> None:
        H_B = get_base_operators(4, OMEGA_0)["H_B"]
        H_xxz = build_gap_hamiltonian(4, topology="dimers", J_gap=0.25, Delta_gap=0.85, mode="xxz")
        H_zz = build_gap_hamiltonian(4, topology="dimers", J_gap=0.25, mode="pure_zz")
        H_xx = build_gap_hamiltonian(4, topology="dimers", J_gap=0.25, mode="pure_xx")
        self.assertLess((H_B * H_xxz - H_xxz * H_B).norm(), 1e-10)
        self.assertLess((H_B * H_zz - H_zz * H_B).norm(), 1e-10)
        self.assertGreater((H_B * H_xx - H_xx * H_B).norm(), 1.0)

    def test_06_N6_first_law_and_convergence(self) -> None:
        det6 = [0.05, -0.04, 0.03, -0.05, 0.02, -0.04]
        prep6 = prepare_dfs_charged_state(6, leak_ratio=0.10, detunings=det6)
        norm6 = 1.5 * 6 * 0.25  # equal spectral norm to dimers at J_gap=0.25
        for top in ("dimers", "ring", "all_to_all"):
            H_g = build_gap_hamiltonian(6, topology=top, J_gap=0.25, norm_budget=norm6)
            s6 = simulate_hold_thermo(
                prep6["rho_charged"], prep6["H_B_real"], prep6["H_B_mat"], prep6["H_B_eigvals"],
                H_g, tau_hold=6.0, tau_ramp=0.0, n_qubits=6, leak_ratio=0.10, me_mode="local",
            )
            passed, rep = validate_round4_thermo(s6, first_law_tol=1e-5, check_convergence=True)
            self.assertTrue(passed, msg=f"N=6 top={top} failed: {rep}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
