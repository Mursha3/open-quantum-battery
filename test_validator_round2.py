"""Round 2 unit tests for spectral-norm budget, Francica decomposition, entanglement, and collective DFS."""

import unittest

import numpy as np
import qutip as qt

from sim import (
    OMEGA_0,
    OMEGA_MAX,
    compute_dark_rate,
    compute_ergotropy_decomposed,
    compute_log_negativity,
    compute_max_v_op_norm,
    crab_envelope,
    get_base_operators,
    get_collapse_operators,
    get_normalized_interaction_ops,
    simulate_round2,
)
from validator import validate_round2


class TestValidatorRound2(unittest.TestCase):
    def test_01_op_norm_violation_fails(self) -> None:
        # J=0.5 static-like pulse on top of |u_sxy| = 1.0 exceeds ||V||_op <= N * OMEGA_MAX
        def cheat_fn(t: np.ndarray, T: float) -> dict[str, np.ndarray]:
            env = crab_envelope(t, T)
            return {
                "sx": env * np.cos(OMEGA_0 * t),
                "sy": env * np.sin(OMEGA_0 * t),
                "int": 0.5 * env,
            }

        sim = simulate_round2(
            cheat_fn, 1.8, n_qubits=2, model="ising_zz", topology="all_to_all", drive_mode="sxy"
        )
        passed, rep = validate_round2(sim, check_convergence=False)
        self.assertFalse(passed)
        self.assertTrue(any("Operator-norm budget violated" in f for f in rep["failures"]))

    def test_02_pair_xy_corotating_and_advantage_N2(self) -> None:
        # Verify co-rotating sign (+1 vs -1) for pair_xy at N=2
        def pair_fn(sign_y: float):
            def fn(t: np.ndarray, T: float) -> dict[str, np.ndarray]:
                env = crab_envelope(t, T)
                return {
                    "sx": np.zeros_like(t),
                    "sy": np.zeros_like(t),
                    "pair_x": env * np.cos(2.0 * OMEGA_0 * t),
                    "pair_y": sign_y * env * np.sin(2.0 * OMEGA_0 * t),
                }
            return fn

        sim_plus = simulate_round2(
            pair_fn(+1.0), 1.6, n_qubits=2, model="pair_xy", topology="all_to_all", drive_mode="sxy"
        )
        sim_minus = simulate_round2(
            pair_fn(-1.0), 1.6, n_qubits=2, model="pair_xy", topology="all_to_all", drive_mode="sxy"
        )
        print(
            f"\n[test_02 N=2 pair_xy sign check] +1: W_end={sim_plus['metrics']['W_end']:.4f}, "
            f"max_log_neg={sim_plus['metrics']['max_log_neg']:.4f}, "
            f"max_V={sim_plus['metrics']['max_V_op_norm']:.4f} | "
            f"-1: W_end={sim_minus['metrics']['W_end']:.4f}"
        )
        self.assertGreater(sim_plus["metrics"]["W_end"], 3.0)
        self.assertLess(sim_minus["metrics"]["W_end"], 0.5)
        self.assertGreater(sim_plus["metrics"]["max_log_neg"], 0.5)
        self.assertGreater(sim_plus["metrics"]["max_comm_norm"], 0.1)

        passed, rep = validate_round2(sim_plus, check_op_norm=True, check_convergence=True)
        self.assertTrue(passed, f"Valid pair_xy N=2 failed: {rep['failures']}")

    def test_03_francica_ergotropy_decomposition(self) -> None:
        base = get_base_operators(n_qubits=1, omega_0=OMEGA_0)
        # |e> -> purely incoherent ergotropy == omega_0
        rho_e = qt.ket2dm(qt.basis(2, 0))
        w, wi, wc, e, ep = compute_ergotropy_decomposed(
            rho_e, base["H_B_mat"], base["H_B_eigvals"], base["energy_blocks"]
        )
        self.assertAlmostEqual(w, OMEGA_0, places=10)
        self.assertAlmostEqual(wi, OMEGA_0, places=10)
        self.assertAlmostEqual(wc, 0.0, places=10)

        # |+> = (|e> + |g>)/sqrt(2) -> purely coherent ergotropy (W_incoh = 0, W_coh = omega_0 / 2)
        psi_plus = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
        rho_plus = qt.ket2dm(psi_plus)
        w2, wi2, wc2, _, _ = compute_ergotropy_decomposed(
            rho_plus, base["H_B_mat"], base["H_B_eigvals"], base["energy_blocks"]
        )
        self.assertAlmostEqual(wi2, 0.0, places=10)
        self.assertAlmostEqual(wc2, 0.5 * OMEGA_0, places=10)
        self.assertAlmostEqual(wi2 + wc2, w2, places=10)

    def test_04_logarithmic_negativity(self) -> None:
        # Product state |g>^4 -> 0
        rho_g4 = qt.ket2dm(qt.tensor([qt.basis(2, 1)] * 4))
        self.assertAlmostEqual(compute_log_negativity(rho_g4, 4), 0.0, places=10)

        # Bell singlet (|eg> - |ge>)/sqrt(2) -> 1.0 ebit
        singlet = (qt.tensor(qt.basis(2, 0), qt.basis(2, 1)) - qt.tensor(qt.basis(2, 1), qt.basis(2, 0))).unit()
        self.assertAlmostEqual(compute_log_negativity(qt.ket2dm(singlet), 2), 1.0, places=10)

    def test_05_collective_dark_singlet_retention(self) -> None:
        # Exact 2-qubit singlet under collective amplitude damping + dephasing
        singlet = (qt.tensor(qt.basis(2, 0), qt.basis(2, 1)) - qt.tensor(qt.basis(2, 1), qt.basis(2, 0))).unit()
        rho_s = qt.ket2dm(singlet)
        self.assertAlmostEqual(compute_dark_rate(rho_s, 2), 0.0, places=10)

        base = get_base_operators(n_qubits=2, omega_0=OMEGA_0)
        c_col = get_collapse_operators(gamma_1=0.06, gamma_phi=0.18, n_qubits=2, noise_mode="collective")
        res = qt.mesolve(base["H_B"], rho_s, np.linspace(0.0, 2.0, 30), c_ops=c_col)
        w0, _, _, _, _ = compute_ergotropy_decomposed(rho_s, base["H_B_mat"], base["H_B_eigvals"], base["energy_blocks"])
        w_end, _, _, _, _ = compute_ergotropy_decomposed(res.states[-1], base["H_B_mat"], base["H_B_eigvals"], base["energy_blocks"])
        self.assertAlmostEqual(w0, OMEGA_0, places=8)
        self.assertAlmostEqual(w_end, w0, places=8)

    def test_06_N5_simulation_passes_convergence(self) -> None:
        def fn_n5(t: np.ndarray, T: float) -> dict[str, np.ndarray]:
            env = crab_envelope(t, T)
            return {"sx": env * np.cos(OMEGA_0 * t), "sy": env * np.sin(OMEGA_0 * t)}

        sim5 = simulate_round2(
            fn_n5, 1.8, n_qubits=5, noise_mode="local", model="none", drive_mode="sxy", compute_entanglement=False
        )
        passed, rep = validate_round2(sim5, check_op_norm=True, check_convergence=True)
        self.assertTrue(passed, f"N=5 validation failed: {rep['failures']}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
