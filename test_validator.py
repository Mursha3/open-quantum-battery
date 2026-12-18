"""Unit tests for sim.py and validator.py."""

import copy
import time
import unittest

import numpy as np
import qutip as qt

from sim import OMEGA_0, OMEGA_MAX, flat_top_envelope, simulate_protocol
from validator import validate_simulation


def valid_resonant_pulse(t: np.ndarray, T: float) -> np.ndarray:
    return OMEGA_MAX * flat_top_envelope(t, T, ramp=0.50) * np.cos(OMEGA_0 * t)


class TestValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.T = np.pi + 0.50
        self.sim = simulate_protocol(valid_resonant_pulse, self.T)

    def test_01_valid_resonant_passes(self) -> None:
        # Ground state must have E=0, W=0
        self.assertAlmostEqual(float(self.sim["E_charge"][0]), 0.0, places=10)
        self.assertAlmostEqual(float(self.sim["W_charge"][0]), 0.0, places=10)
        passed, report = validate_simulation(self.sim)
        self.assertTrue(passed, f"Expected valid sim to pass, got failures: {report['failures']}")

    def test_02_trace_corrupted_fails(self) -> None:
        bad = copy.copy(self.sim)
        bad["states_charge"] = list(self.sim["states_charge"])
        bad["states_charge"][-1] = 1.001 * bad["states_charge"][-1]
        passed, report = validate_simulation(bad, check_convergence=False)
        self.assertFalse(passed)
        self.assertTrue(any("Trace error" in f for f in report["failures"]))

    def test_03_non_psd_fails(self) -> None:
        bad = copy.copy(self.sim)
        bad["states_charge"] = list(self.sim["states_charge"])
        M = bad["states_charge"][-1].full().copy()
        # Shift two diagonal entries while preserving trace = 1 to create negative eigenvalue
        vals, vecs = np.linalg.eigh(M)
        vals[0] = -1e-3
        vals[-1] += 1e-3 - np.min(vals) + 1e-3  # ensure trace stays 1
        # Simpler exact construction: subtract 1e-3 from zero eigenvalue and add to max
        vals, vecs = np.linalg.eigh(0.5 * (M + M.conj().T))
        delta = 1e-3 + max(0.0, vals[0])
        vals[0] -= delta
        vals[-1] += delta
        M_bad = (vecs @ np.diag(vals) @ vecs.conj().T)
        bad["states_charge"][-1] = qt.Qobj(M_bad, dims=bad["states_charge"][-1].dims)
        passed, report = validate_simulation(bad, check_convergence=False)
        self.assertFalse(passed)
        self.assertTrue(any("Minimum eigenvalue" in f for f in report["failures"]))

    def test_04_non_hermitian_fails(self) -> None:
        bad = copy.copy(self.sim)
        bad["states_charge"] = list(self.sim["states_charge"])
        M = bad["states_charge"][-1].full().copy()
        M[0, 1] += 1e-3j
        bad["states_charge"][-1] = qt.Qobj(M, dims=bad["states_charge"][-1].dims)
        passed, report = validate_simulation(bad, check_convergence=False)
        self.assertFalse(passed)
        self.assertTrue(any("Hermiticity" in f for f in report["failures"]))

    def test_05_over_amplitude_fails(self) -> None:
        def over_pulse(t: np.ndarray, T: float) -> np.ndarray:
            return 1.05 * OMEGA_MAX * flat_top_envelope(t, T, ramp=0.50) * np.cos(OMEGA_0 * t)

        sim_bad = simulate_protocol(over_pulse, self.T)
        passed, report = validate_simulation(sim_bad, check_convergence=False)
        self.assertFalse(passed)
        self.assertTrue(any("Control amplitude" in f for f in report["failures"]))

    def test_06_discontinuous_step_pulse_fails(self) -> None:
        def step_pulse(t: np.ndarray, T: float) -> np.ndarray:
            out = np.zeros_like(t)
            mid = (t >= 0.2 * T) & (t <= 0.8 * T)
            out[mid] = OMEGA_MAX
            return out

        sim_bad = simulate_protocol(step_pulse, self.T)
        passed, report = validate_simulation(sim_bad, check_convergence=False)
        self.assertFalse(passed)
        self.assertTrue(any("slew rate" in f or "bandwidth" in f for f in report["failures"]))

    def test_07_nonzero_boundary_fails(self) -> None:
        def jump_pulse(t: np.ndarray, T: float) -> np.ndarray:
            return OMEGA_MAX * np.cos(OMEGA_0 * t)

        sim_bad = simulate_protocol(jump_pulse, self.T)
        passed, report = validate_simulation(sim_bad, check_convergence=False)
        self.assertFalse(passed)
        self.assertTrue(any("Boundary discontinuity" in f for f in report["failures"]))

    def test_08_active_hold_violates_passive_hold(self) -> None:
        def zero_hold(t: np.ndarray, tau: float) -> np.ndarray:
            return 0.5 * flat_top_envelope(t, tau, ramp=0.2)

        sim_hold = simulate_protocol(valid_resonant_pulse, self.T, hold_pulse_fn=zero_hold)
        passed, report = validate_simulation(sim_hold, passive_hold=True, check_convergence=False)
        self.assertFalse(passed)
        self.assertTrue(any("Passive hold violated" in f for f in report["failures"]))

    def test_09_coarse_grid_fails_convergence(self) -> None:
        sim_coarse = simulate_protocol(valid_resonant_pulse, self.T, n_charge=4, n_hold=4)
        passed, report = validate_simulation(sim_coarse, check_convergence=True)
        self.assertFalse(passed)
        self.assertTrue(any("Step convergence" in f for f in report["failures"]))

    def test_10_unitary_holding_conserves_energy(self) -> None:
        sim_unitary = simulate_protocol(
            valid_resonant_pulse, self.T, gamma_1=0.0, gamma_phi=0.0
        )
        E_end = sim_unitary["metrics"]["E_end"]
        E_hold = sim_unitary["metrics"]["E_hold"]
        self.assertAlmostEqual(E_end, E_hold, places=6)


if __name__ == "__main__":
    # Run quick speed benchmark before tests
    t0 = time.perf_counter()
    _ = simulate_protocol(valid_resonant_pulse, np.pi + 0.50)
    t1 = time.perf_counter()
    _ = simulate_protocol(valid_resonant_pulse, np.pi + 0.50)
    t2 = time.perf_counter()
    print(f"Benchmark: first call (with cache build) = {t1 - t0:.4f}s, cached call = {t2 - t1:.4f}s")
    unittest.main(verbosity=2)
