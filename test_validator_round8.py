"""
Unit tests for Round 8:
  1. Analytic forbidden Purcell resonance (2-level perturbative/exact & 3-level dressed H_eff)
     vs QuTiP Local ME (< 1e-6 on finite-time survival P_S(tau)).
  2. 1-to-1 validation of ExcitationSubspaceSolver (M=2, N=4, dim=17) vs Round 7 full-Hilbert
     simulate_cavity_extraction (dim=80) on both `simultaneous` and `sequential` (< 1e-4 / 1e-5).
  3. Physical Battery -> Cavity -> Load transfer: Scheme A (Bus Swap, W_load > 0, First Law < 1e-5)
     vs Scheme B (static Gardiner-Collett Cascaded ME, p_e < 0.50, W_load == 0).
  4. Exact Clebsch-Gordan simultaneous dark-state trapping fractions (1/3, 2/5, 17/35) and
     M=2,3 numerical check.
  5. Strict save_experiment_r8 rejection of unvalidated / high-error / high-tail rows.
"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from sim_r4 import ideal_singlet_product_state
from sim_r7 import simulate_cavity_dimer_hold, simulate_cavity_extraction
from sim_r8 import (
    analytic_nonherm_2level,
    analytic_nonherm_3level,
    analytic_purcell_2level,
    effective_couplings,
    save_experiment_r8,
    simulate_battery_to_load_bus,
    simulate_battery_to_load_cascaded,
    simulate_multidimer_extraction,
    theoretical_simultaneous_dark_fraction,
)
from validator import validate_round8_subspace


class TestRound8(unittest.TestCase):
    def test_01_analytic_purcell_and_3level_vs_qutip(self) -> None:
        rho_s2 = ideal_singlet_product_state(2)
        g0, dg, kap, J_gap = 0.30, 0.15, 0.05, 0.25
        g_eff, g_B = effective_couplings(g0, dg, -dg)
        self.assertAlmostEqual(g_eff, np.sqrt(2.0) * g0 * dg, places=12)
        self.assertAlmostEqual(g_B, np.sqrt(2.0) * g0, places=12)

        dcs = [-1.2, -1.0, -0.82, -0.5, 0.0]
        r3 = analytic_nonherm_3level(dcs, g_eff=g_eff, g_B=g_B, kappa=kap, J_gap=J_gap, Delta_gap=1.0, tau_hold=6.0)
        for i, dc in enumerate(dcs):
            rq = simulate_cavity_dimer_hold(
                rho_s2, n_qubits=2, n_fock=3, tau_hold=6.0, g0=g0, delta_g_vec=[dg, -dg],
                Delta_c=dc, kappa=kap, J_gap=J_gap, Delta_gap=1.0, detunings=[0.0, 0.0],
                gamma_1_loc=0.0, gamma_phi_loc=0.0, T_ratio=0.0, me_mode="local",
                n_steps=61, store_states=False,
            )
            pS_qt = float(np.real((rq["rho_q_end"] * rho_s2).tr()))
            self.assertLess(abs(pS_qt - float(r3["P_S_tau"][i])), 1e-6, f"3L mismatch at Dc={dc}")

        # Verify weak-coupling Lorentzian agrees with 2L exact non-Hermitian
        p2 = analytic_purcell_2level([-1.0, -0.5], g_eff=0.01, kappa=0.20, J_gap=0.25)
        e2 = analytic_nonherm_2level([-1.0, -0.5], g_eff=0.01, kappa=0.20, J_gap=0.25)
        self.assertLess(float(np.max(np.abs(p2 - e2) / np.maximum(p2, 1e-6))), 0.02)

    def test_02_subspace_vs_full_hilbert_N4(self) -> None:
        rho_s4 = ideal_singlet_product_state(4)
        # Simultaneous comparison
        r_full_sim = simulate_cavity_extraction(
            rho_s4, n_qubits=4, n_fock=5, mode="simultaneous", g0=0.30, kappa=0.20,
            T_trig=1.4, T_swap=20.0, n_steps_swap=161,
        )
        r_sub_sim = simulate_multidimer_extraction(
            2, "simultaneous", g0=0.30, kappa=0.20, T_trig=1.4, T_seg=20.0, n_steps_seg=161,
        )
        ok, rep = validate_round8_subspace(r_sub_sim, ref_metrics=r_full_sim["metrics"], ref_tol=1e-5)
        self.assertTrue(ok, f"Simultaneous subspace validation failed: {rep['failures']}")

        # Sequential (with empty-dimer detuning) comparison
        r_full_seq = simulate_cavity_extraction(
            rho_s4, n_qubits=4, n_fock=5, mode="sequential", g0=0.30, kappa=0.20,
            T_trig=1.4, T_swap=36.0, J_lock=0.45, n_steps_swap=241, detune_park=2.5,
        )
        r_sub_seq = simulate_multidimer_extraction(
            2, "sequential_crowded", g0=0.30, kappa=0.20, Delta_max_ratio=(2.5 / 0.30),
            T_trig=1.4, T_seg=18.0, J_lock=0.45, n_steps_seg=121,
        )
        ok2, rep2 = validate_round8_subspace(r_sub_seq, ref_metrics=r_full_seq["metrics"], ref_tol=1e-5)
        self.assertTrue(ok2, f"Sequential subspace validation failed: {rep2['failures']}")

    def test_03_battery_to_load_scheme_A_vs_B(self) -> None:
        bus2 = simulate_battery_to_load_bus(M=1, g0=0.30, kappa=0.02, n_steps_swap=51)
        m2 = bus2["metrics"]
        self.assertGreater(m2["W_load_local"], 1.80)
        self.assertGreater(m2["p_e_loads"][0], 0.95)
        self.assertLess(m2["first_law_err"], 1e-5)

        bus4 = simulate_battery_to_load_bus(M=2, g0=0.30, kappa=0.02, n_steps_swap=51)
        m4 = bus4["metrics"]
        self.assertGreater(m4["W_load_local"], 3.40)
        self.assertLess(m4["first_law_err"], 1e-5)

        casc2 = simulate_battery_to_load_cascaded(M=1, g0=0.30, kappa_B=0.20, kappa_L=0.40, T_seg=18.0, n_steps=91)
        mc = casc2["metrics"]
        self.assertLess(mc["p_e_max"], 0.50)
        self.assertLess(mc["W_load_peak"], 1e-12)
        self.assertLess(mc["first_law_err"], 1e-5)

    def test_04_simultaneous_dark_fractions(self) -> None:
        self.assertAlmostEqual(theoretical_simultaneous_dark_fraction(1), 0.0, places=10)
        self.assertAlmostEqual(theoretical_simultaneous_dark_fraction(2), 1.0 / 3.0, places=10)
        self.assertAlmostEqual(theoretical_simultaneous_dark_fraction(3), 2.0 / 5.0, places=10)
        self.assertAlmostEqual(theoretical_simultaneous_dark_fraction(4), 17.0 / 35.0, places=10)

        r3 = simulate_multidimer_extraction(3, "simultaneous", g0=0.30, kappa=0.20, T_seg=55.0, n_steps_seg=221)
        self.assertLess(abs(r3["metrics"]["f_trapped"] - 0.40), 0.01)
        self.assertLess(r3["metrics"]["first_law_err"], 1e-5)

    def test_05_csv_guardrails_reject_bad_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "tmp_r8.csv")
            with self.assertRaises(ValueError):
                save_experiment_r8(p, {"exp_id": "bad1", "validated": False, "first_law_err": 1e-8})
            with self.assertRaises(ValueError):
                save_experiment_r8(p, {"exp_id": "bad2", "validated": True, "first_law_err": 2e-5})
            with self.assertRaises(ValueError):
                save_experiment_r8(p, {"exp_id": "bad3", "validated": True, "first_law_err": 1e-8, "fock_tail": 2e-4})


if __name__ == "__main__":
    unittest.main()
