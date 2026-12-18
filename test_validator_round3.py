"""Round 3 unit tests: energy-injection audit, spin-locking singlet refocusing, Dicke vs full 2^N exact match, and Fock convergence."""

import unittest

import numpy as np
import qutip as qt

from sim import OMEGA_0, crab_envelope, flat_top_envelope
from sim_r3 import simulate_dicke_battery, simulate_leaky_dfs_protocol
from validator import validate_dicke_simulation, validate_hold_stabilization


class TestValidatorRound3(unittest.TestCase):
    def test_01_hold_energy_injection_audit_and_spin_locking(self) -> None:
        # 1) Pumping empty |gggg> during hold MUST show huge E_injected_hold > 1.0
        rho_g4 = qt.ket2dm(qt.tensor([qt.basis(2, 1)] * 4))

        def pump_fn(t: np.ndarray, tau: float) -> dict[str, np.ndarray]:
            env = crab_envelope(t, tau)
            return {"sx": env * np.cos(OMEGA_0 * t), "sy": env * np.sin(OMEGA_0 * t)}

        sim_pump = simulate_leaky_dfs_protocol(
            None, 0.0, pump_fn, tau_hold=1.7, rho_init_override=rho_g4, hold_mode="sxy",
            gamma_col_1=0.06, gamma_col_phi=0.18, leak_ratio=0.0, n_hold=120,
        )
        self.assertGreater(sim_pump["metrics"]["E_injected_hold"], 2.0)

        # 2) Exact dimer singlet under detuning +/-3%: passive leaks via singlet->triplet,
        #    while continuous spin-locking rescues W_hold with near-zero E_injected_hold!
        s01 = (qt.tensor(qt.basis(2, 0), qt.basis(2, 1)) - qt.tensor(qt.basis(2, 1), qt.basis(2, 0))).unit()
        rho_dfs = qt.ket2dm(qt.tensor(s01, s01))
        det = [0.06, -0.06, 0.05, -0.05]

        sim_pas = simulate_leaky_dfs_protocol(
            None, 0.0, None, tau_hold=6.0, rho_init_override=rho_dfs, hold_mode="passive",
            leak_ratio=0.0, detunings=det, n_hold=180,
        )

        def lock_fn(t: np.ndarray, tau: float) -> dict[str, np.ndarray]:
            env = flat_top_envelope(t, tau, ramp=0.50)
            return {"sx": 0.9 * env * np.cos(OMEGA_0 * t), "sy": 0.9 * env * np.sin(OMEGA_0 * t)}

        sim_lock = simulate_leaky_dfs_protocol(
            None, 0.0, lock_fn, tau_hold=6.0, rho_init_override=rho_dfs, hold_mode="sxy",
            leak_ratio=0.0, detunings=det, n_hold=200,
        )
        print(
            f"\n[test_01 DFS singlet + detuning] passive W_hold={sim_pas['metrics']['W_hold']:.4f} | "
            f"spin-lock W_hold={sim_lock['metrics']['W_hold']:.4f}, "
            f"E_inj={sim_lock['metrics']['E_injected_hold']:.5f}"
        )
        self.assertGreater(sim_lock["metrics"]["W_hold"], sim_pas["metrics"]["W_hold"] + 0.10)
        self.assertLess(abs(sim_lock["metrics"]["E_injected_hold"]), 0.05)

        passed, rep = validate_hold_stabilization(sim_lock, max_hold_amp=1.0, check_convergence=True)
        self.assertTrue(passed, f"Spin-lock validation failed: {rep['failures']}")

    def test_02_dicke_vs_full_2N_exact_match(self) -> None:
        # Cross-validate symmetric Dicke spin-J basis against full 2^N space for N=2, 3, 4
        def det_fn(t: np.ndarray, T: float) -> np.ndarray:
            return 0.4 * crab_envelope(t, T)

        for N in (2, 3, 4):
            nf = N + 4
            s_dicke = simulate_dicke_battery(
                det_fn, 1.3, n_qubits=N, n_fock=nf, model="tavis_cummings", g_eff=0.5,
                basis_mode="dicke", qubit_noise="collective", n_charge=80, n_hold=30,
            )
            s_full = simulate_dicke_battery(
                det_fn, 1.3, n_qubits=N, n_fock=nf, model="tavis_cummings", g_eff=0.5,
                basis_mode="full", qubit_noise="collective", n_charge=80, n_hold=30,
            )
            md, mf = s_dicke["metrics"], s_full["metrics"]
            print(
                f"\n[test_02 Dicke vs Full N={N}] W_end: {md['W_end']:.6f} vs {mf['W_end']:.6f} | "
                f"W_hold: {md['W_hold']:.6f} vs {mf['W_hold']:.6f}"
            )
            self.assertAlmostEqual(md["W_end"], mf["W_end"], places=4)
            self.assertAlmostEqual(md["W_hold"], mf["W_hold"], places=4)
            self.assertAlmostEqual(md["E_end"], mf["E_end"], places=4)

    def test_03_dicke_fock_truncation_validator(self) -> None:
        # Under-truncated Full Dicke (n_fock = N+1 = 5 for N=4) MUST fail Fock convergence
        sim_under = simulate_dicke_battery(
            None, 1.1, n_qubits=4, n_fock=5, model="dicke", g_eff=0.5,
            basis_mode="dicke", qubit_noise="collective", n_charge=100, n_hold=40,
        )
        passed_u, rep_u = validate_dicke_simulation(sim_under, check_fock_convergence=True, check_step_convergence=False)
        self.assertFalse(passed_u, "Under-truncated Dicke should fail Fock convergence!")
        self.assertTrue(any("Fock" in f for f in rep_u["failures"]))

        # Converged Full Dicke (n_fock = 20 for N=4) MUST pass both Fock & step convergence
        sim_ok = simulate_dicke_battery(
            None, 1.1, n_qubits=4, n_fock=20, model="dicke", g_eff=0.5,
            basis_mode="dicke", qubit_noise="collective", n_charge=100, n_hold=40,
        )
        passed_ok, rep_ok = validate_dicke_simulation(sim_ok, check_fock_convergence=True, check_step_convergence=True)
        self.assertTrue(passed_ok, f"Converged Dicke failed validation: {rep_ok['failures']}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
