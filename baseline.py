"""
Step 2: Baseline experiments for the Open Quantum Battery (N=4).

Runs and validates:
- #0  (0_constant): Constant drive with smooth raised-cosine envelope (T=4.0)
- #0b (0b_resonant_T4): Resonant drive at omega_0 = 2.0 (T=4.0)
- #0c (0c_resonant_pi): Resonant pi-pulse baseline (T = pi + 0.50, compensating ramp area)
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from sim import (
    DEFAULT_DELTA,
    DEFAULT_J,
    DEFAULT_TOPOLOGY,
    OMEGA_0,
    OMEGA_MAX,
    TAU_HOLD,
    flat_top_envelope,
    init_experiments_csv,
    save_experiment,
    save_trajectory_npz,
    simulate_protocol,
)
from validator import validate_simulation

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(PROJECT_DIR, "experiments.csv")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")


def run_baselines() -> list[dict]:
    init_experiments_csv(CSV_PATH)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    ramp = 0.50
    cases = [
        {
            "exp_id": "0",
            "name": "0_constant",
            "T_charge": 4.0,
            "pulse_fn": lambda t, T: OMEGA_MAX * flat_top_envelope(t, T, ramp=ramp),
            "hypothesis": "Baseline #0: Stały impuls (DC) z gładką obwiednią raised-cosine.",
            "params": {"type": "constant", "amp": OMEGA_MAX, "ramp": ramp, "T_charge": 4.0},
        },
        {
            "exp_id": "0b",
            "name": "0b_resonant_T4",
            "T_charge": 4.0,
            "pulse_fn": lambda t, T: OMEGA_MAX * flat_top_envelope(t, T, ramp=ramp) * np.cos(OMEGA_0 * t),
            "hypothesis": "Baseline #0b: Impuls rezonansowy cos(omega_0 t) o stałym czasie T=4.0.",
            "params": {"type": "resonant", "amp": OMEGA_MAX, "omega_d": OMEGA_0, "ramp": ramp, "T_charge": 4.0},
        },
        {
            "exp_id": "0c",
            "name": "0c_resonant_pi",
            "T_charge": float(np.pi + ramp),
            "pulse_fn": lambda t, T: OMEGA_MAX * flat_top_envelope(t, T, ramp=ramp) * np.cos(OMEGA_0 * t),
            "hypothesis": "Baseline #0c: Sprawiedliwy impuls rezonansowy pi (T = pi + ramp = 3.6416).",
            "params": {
                "type": "resonant_pi",
                "amp": OMEGA_MAX,
                "omega_d": OMEGA_0,
                "ramp": ramp,
                "T_charge": float(np.pi + ramp),
            },
        },
    ]

    rows = []
    for case in cases:
        t0 = time.perf_counter()
        sim = simulate_protocol(
            case["pulse_fn"],
            case["T_charge"],
            topology=DEFAULT_TOPOLOGY,
            J=DEFAULT_J,
            Delta=DEFAULT_DELTA,
            control_mode="sx",
            tau_hold=TAU_HOLD,
        )
        passed, rep = validate_simulation(sim, passive_hold=True, check_convergence=True)
        elapsed = time.perf_counter() - t0
        m = sim["metrics"]
        print(
            f"[{case['name']}] passed={passed} ({elapsed:.2f}s) | "
            f"W_end={m['W_end']:.4f} W_max={m['W_max']:.4f} W_hold={m['W_hold']:.4f} "
            f"ret={m['retention']:.4f} P_avg={m['P_avg']:.4f} score={m['score']:.4f} | "
            f"conv_err={rep['step_conv_err']:.5f} max_slew={rep['max_slew']:.3f}"
        )
        if not passed:
            raise RuntimeError(f"Baseline {case['name']} failed validation: {rep['failures']}")

        save_trajectory_npz(os.path.join(RESULTS_DIR, f"{case['name']}.npz"), sim)

        row = {
            "exp_id": case["exp_id"],
            "round": 0,
            "name": case["name"],
            "track": "baseline",
            "topology": DEFAULT_TOPOLOGY,
            "J": DEFAULT_J,
            "Delta": DEFAULT_DELTA,
            "control_mode": "sx",
            "T_charge": round(case["T_charge"], 6),
            "tau_hold": TAU_HOLD,
            "W_end": round(m["W_end"], 6),
            "W_max": round(m["W_max"], 6),
            "t_max": round(m["t_max"], 6),
            "W_hold": round(m["W_hold"], 6),
            "retention": round(m["retention"], 6),
            "P_avg": round(m["P_avg"], 6),
            "E_end": round(m["E_end"], 6),
            "E_hold": round(m["E_hold"], 6),
            "score": round(m["score"], 6),
            "validated": True,
            "max_trace_err": f"{rep['max_trace_err']:.3e}",
            "min_eigval": f"{rep['min_eigval']:.3e}",
            "max_amp": round(rep["max_amp"], 6),
            "max_slew": round(rep["max_slew"], 6),
            "step_conv_err": f"{rep['step_conv_err']:.5f}",
            "hypothesis": case["hypothesis"],
            "params_json": json.dumps(case["params"]),
        }
        save_experiment(CSV_PATH, row)
        rows.append(row)

    return rows


if __name__ == "__main__":
    run_baselines()
