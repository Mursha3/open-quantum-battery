"""
Autonomous iterative optimization loop (11 rounds) for the Open Quantum Battery (N=4).

Usage:
    python optimizer.py --round 1
    ...
    python optimizer.py --round 11
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Callable

import cma
import numpy as np
from scipy.optimize import differential_evolution, minimize

from sim import (
    DEFAULT_DELTA,
    DEFAULT_GAMMA_1,
    DEFAULT_GAMMA_PHI,
    DEFAULT_J,
    DEFAULT_TOPOLOGY,
    OMEGA_0,
    OMEGA_MAX,
    SLEW_MAX,
    TAU_HOLD,
    W_MAX_TH,
    crab_envelope,
    flat_top_envelope,
    load_experiments,
    save_experiment,
    save_trajectory_npz,
    simulate_protocol,
)
from validator import compute_pulse_metrics, validate_simulation

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(PROJECT_DIR, "experiments.csv")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
STATE_PATH = os.path.join(RESULTS_DIR, "opt_state.json")


def load_opt_state() -> dict[str, Any]:
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_opt_state(state: dict[str, Any]) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


# ---------------------------------------------------------------------------
# Pulse Parameterizations
# ---------------------------------------------------------------------------
def make_detuned_pulse(
    omega_d: float, phase: float, amp: float, ramp: float
) -> Callable[[np.ndarray, float], np.ndarray]:
    def pulse(t: np.ndarray, T: float) -> np.ndarray:
        return amp * flat_top_envelope(t, T, ramp=ramp) * np.cos(omega_d * t + phase)

    return pulse


def make_chirp_crab_pulse(
    omega_d: float,
    phase: float,
    chirp: float,
    c0: float,
    freqs: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    base_fn: Callable[[np.ndarray, float], np.ndarray] | None = None,
) -> Callable[[np.ndarray, float], np.ndarray]:
    freqs_arr = np.asarray(freqs, dtype=float)
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)

    def pulse(t: np.ndarray, T: float) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, T)
        carrier = c0 * np.cos(omega_d * t_arr + 0.5 * chirp * (t_arr - 0.5 * T) ** 2 + phase)
        fourier = np.zeros_like(t_arr)
        for k in range(len(freqs_arr)):
            fourier += a_arr[k] * np.cos(freqs_arr[k] * t_arr) + b_arr[k] * np.sin(freqs_arr[k] * t_arr)
        raw = env * (carrier + fourier)
        if base_fn is not None:
            raw = raw + base_fn(t_arr, T)
        return OMEGA_MAX * np.tanh(raw)

    return pulse


def make_dcrab_pulse(
    stages: list[dict[str, Any]],
) -> Callable[[np.ndarray, float], np.ndarray]:
    """Sum multiple dressed CRAB stages smoothly under tanh saturation."""

    def pulse(t: np.ndarray, T: float) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, T)
        raw = np.zeros_like(t_arr)
        for st in stages:
            c0 = st.get("c0", 0.0)
            if c0 != 0.0:
                omega_d = st["omega_d"]
                phase = st["phase"]
                chirp = st.get("chirp", 0.0)
                raw += env * c0 * np.cos(
                    omega_d * t_arr + 0.5 * chirp * (t_arr - 0.5 * T) ** 2 + phase
                )
            freqs = np.asarray(st["freqs"], dtype=float)
            a = np.asarray(st["a"], dtype=float)
            b = np.asarray(st["b"], dtype=float)
            for k in range(len(freqs)):
                raw += env * (a[k] * np.cos(freqs[k] * t_arr) + b[k] * np.sin(freqs[k] * t_arr))
        return OMEGA_MAX * np.tanh(raw)

    return pulse


def make_sxy_crab_pulse(
    omega_d: float,
    phase: float,
    chirp: float,
    cx: float,
    cy: float,
    sign_y: float,
    freqs: np.ndarray,
    ax: np.ndarray,
    bx: np.ndarray,
    ay: np.ndarray,
    by: np.ndarray,
) -> Callable[[np.ndarray, float], np.ndarray]:
    """Dual-quadrature pulse strictly bounded in Euclidean norm <= OMEGA_MAX."""
    freqs_arr = np.asarray(freqs, dtype=float)
    ax_arr = np.asarray(ax, dtype=float)
    bx_arr = np.asarray(bx, dtype=float)
    ay_arr = np.asarray(ay, dtype=float)
    by_arr = np.asarray(by, dtype=float)

    def pulse(t: np.ndarray, T: float) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, T)
        arg = omega_d * t_arr + 0.5 * chirp * (t_arr - 0.5 * T) ** 2 + phase
        rx = cx * np.cos(arg)
        ry = sign_y * cy * np.sin(arg)
        for k in range(len(freqs_arr)):
            rx += ax_arr[k] * np.cos(freqs_arr[k] * t_arr) + bx_arr[k] * np.sin(freqs_arr[k] * t_arr)
            ry += ay_arr[k] * np.cos(freqs_arr[k] * t_arr) + by_arr[k] * np.sin(freqs_arr[k] * t_arr)
        rx *= env
        ry *= env
        norm = np.sqrt(rx ** 2 + ry ** 2)
        scale = np.where(norm > 1e-12, OMEGA_MAX * np.tanh(norm) / np.maximum(norm, 1e-12), OMEGA_MAX)
        return np.vstack([scale * rx, scale * ry])

    return pulse


def make_local_sx_pulse(
    omega_edge: float,
    phase_edge: float,
    c0_edge: float,
    omega_bulk: float,
    phase_bulk: float,
    c0_bulk: float,
    freqs: np.ndarray,
    a_edge: np.ndarray,
    b_edge: np.ndarray,
    a_bulk: np.ndarray,
    b_bulk: np.ndarray,
) -> Callable[[np.ndarray, float], np.ndarray]:
    """Two-channel (edge vs bulk) single-axis pulse."""
    freqs_arr = np.asarray(freqs, dtype=float)

    def pulse(t: np.ndarray, T: float) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, T)
        r_e = c0_edge * np.cos(omega_edge * t_arr + phase_edge)
        r_b = c0_bulk * np.cos(omega_bulk * t_arr + phase_bulk)
        for k in range(len(freqs_arr)):
            r_e += a_edge[k] * np.cos(freqs_arr[k] * t_arr) + b_edge[k] * np.sin(freqs_arr[k] * t_arr)
            r_b += a_bulk[k] * np.cos(freqs_arr[k] * t_arr) + b_bulk[k] * np.sin(freqs_arr[k] * t_arr)
        u_e = OMEGA_MAX * np.tanh(env * r_e)
        u_b = OMEGA_MAX * np.tanh(env * r_b)
        return np.vstack([u_e, u_b])

    return pulse


# ---------------------------------------------------------------------------
# Evaluation, Validation & Saving Helpers
# ---------------------------------------------------------------------------
def evaluate_objective(
    pulse_fn: Callable[[np.ndarray, float], Any],
    T_charge: float,
    *,
    topology: str = DEFAULT_TOPOLOGY,
    J: float = DEFAULT_J,
    Delta: float = DEFAULT_DELTA,
    control_mode: str = "sx",
    objective_key: str = "score",
    hold_int_on: bool = True,
    hold_pulse_fn: Callable[[np.ndarray, float], np.ndarray] | None = None,
) -> float:
    """Fast objective evaluation for optimizers (returns scalar to MINIMIZE)."""
    sim = simulate_protocol(
        pulse_fn,
        float(T_charge),
        topology=topology,
        J=J,
        Delta=Delta,
        control_mode=control_mode,
        hold_int_on=hold_int_on,
        hold_pulse_fn=hold_pulse_fn,
        store_states=False,
    )
    pm = compute_pulse_metrics(sim["u_charge"], sim["t_charge"], control_mode)
    penalty = 0.0
    if pm["max_slew"] > SLEW_MAX - 0.15:
        excess = pm["max_slew"] - (SLEW_MAX - 0.15)
        penalty += 0.3 * excess ** 2 + 0.1 * excess
    if pm["max_bw_leak"] > 0.008:
        penalty += 25.0 * (pm["max_bw_leak"] - 0.008)
    if pm["max_boundary"] > 1e-3:
        penalty += 50.0 * (pm["max_boundary"] - 1e-3)

    m = sim["metrics"]
    if objective_key == "score":
        val = m["score"]
    elif objective_key == "W_hold":
        val = m["W_hold"] / W_MAX_TH
    elif objective_key == "W_end":
        val = m["W_end"] / W_MAX_TH
    else:
        raise ValueError(f"Unknown objective_key: {objective_key}")
    return float(-(val - penalty))


def validate_and_record(
    *,
    exp_id: str,
    round_num: int,
    name: str,
    track: str,
    pulse_fn: Callable[[np.ndarray, float], Any],
    T_charge: float,
    topology: str,
    J: float,
    Delta: float,
    control_mode: str,
    hypothesis: str,
    params_dict: dict[str, Any],
    passive_hold: bool = True,
    hold_int_on: bool = True,
    hold_pulse_fn: Callable[[np.ndarray, float], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run full simulation, validate strictly (including 2x convergence), save .npz and CSV."""
    n_charge = max(160, int(round(40.0 * T_charge)))
    sim = simulate_protocol(
        pulse_fn,
        float(T_charge),
        topology=topology,
        J=J,
        Delta=Delta,
        control_mode=control_mode,
        n_charge=n_charge,
        hold_int_on=hold_int_on,
        hold_pulse_fn=hold_pulse_fn,
        store_states=True,
    )
    passed, rep = validate_simulation(
        sim, passive_hold=passive_hold, check_convergence=True, check_bandwidth=True
    )

    # If convergence barely failed on coarse grid, refine grid cleanly
    if not passed and any("Step convergence" in f for f in rep["failures"]):
        n_charge = int(round(1.5 * n_charge))
        sim = simulate_protocol(
            pulse_fn,
            float(T_charge),
            topology=topology,
            J=J,
            Delta=Delta,
            control_mode=control_mode,
            n_charge=n_charge,
            n_hold=90,
            hold_int_on=hold_int_on,
            hold_pulse_fn=hold_pulse_fn,
            store_states=True,
        )
        passed, rep = validate_simulation(
            sim, passive_hold=passive_hold, check_convergence=True, check_bandwidth=True
        )

    m = sim["metrics"]
    print(
        f"[{name}] passed={passed} | W_end={m['W_end']:.4f} W_max={m['W_max']:.4f} "
        f"W_hold={m['W_hold']:.4f} ret={m['retention']:.4f} P_avg={m['P_avg']:.4f} "
        f"score={m['score']:.4f} | T={T_charge:.4f} slew={rep['max_slew']:.3f} "
        f"bw={rep['max_bw_leak']:.5f} conv={rep['step_conv_err']:.5f}"
    )
    if not passed:
        raise RuntimeError(f"Experiment {name} failed validation: {rep['failures']}")

    save_trajectory_npz(os.path.join(RESULTS_DIR, f"{name}.npz"), sim)

    row = {
        "exp_id": exp_id,
        "round": round_num,
        "name": name,
        "track": track,
        "topology": topology,
        "J": J,
        "Delta": Delta,
        "control_mode": control_mode,
        "T_charge": round(float(T_charge), 6),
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
        "hypothesis": hypothesis,
        "params_json": json.dumps(params_dict),
    }
    save_experiment(CSV_PATH, row)
    return row


def run_de_plus_powell(
    obj: Callable[[np.ndarray], float],
    bounds: list[tuple[float, float]],
    *,
    maxiter: int = 18,
    popsize: int = 8,
    seed: int = 42,
    init_x: np.ndarray | None = None,
    powell_maxfev: int = 400,
) -> tuple[np.ndarray, float]:
    """Run Differential Evolution followed by bounded Powell polish."""
    res_de = differential_evolution(
        obj,
        bounds=bounds,
        maxiter=maxiter,
        popsize=popsize,
        seed=seed,
        polish=False,
        tol=1e-4,
    )
    best_x = res_de.x
    best_val = float(res_de.fun)

    if init_x is not None:
        init_val = float(obj(np.asarray(init_x, dtype=float)))
        if init_val < best_val:
            best_x = np.asarray(init_x, dtype=float)
            best_val = init_val

    res_p = minimize(
        obj,
        best_x,
        method="Powell",
        bounds=bounds,
        options={"maxfev": powell_maxfev, "ftol": 1e-5},
    )
    if float(res_p.fun) < best_val:
        best_x = res_p.x
        best_val = float(res_p.fun)
    return best_x, best_val


def run_cma_plus_powell(
    obj: Callable[[np.ndarray], float],
    x0: np.ndarray,
    bounds: list[tuple[float, float]],
    *,
    sigma0: float = 0.25,
    maxfevals: int = 900,
    seed: int = 42,
    powell_maxfev: int = 400,
) -> tuple[np.ndarray, float]:
    """Run bounded CMA-ES in normalized [0, 1] coordinates followed by Powell polish."""
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    span = np.maximum(hi - lo, 1e-12)

    def to_norm(x: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(x, dtype=float) - lo) / span, 0.0, 1.0)

    def from_norm(u: np.ndarray) -> np.ndarray:
        return lo + np.clip(u, 0.0, 1.0) * span

    es = cma.CMAEvolutionStrategy(
        to_norm(x0),
        sigma0,
        {"bounds": [0.0, 1.0], "maxfevals": maxfevals, "seed": seed, "verbose": -9},
    )
    while not es.stop():
        sols = es.ask()
        vals = [obj(from_norm(s)) for s in sols]
        es.tell(sols, vals)

    best_x = from_norm(es.result.xbest)
    best_val = float(es.result.fbest)

    res_p = minimize(
        obj,
        best_x,
        method="Powell",
        bounds=bounds,
        options={"maxfev": powell_maxfev, "ftol": 1e-5},
    )
    if float(res_p.fun) < best_val:
        best_x = res_p.x
        best_val = float(res_p.fun)
    return best_x, best_val


def _print_leaderboards() -> None:
    rows = load_experiments(CSV_PATH)
    fair = [r for r in rows if r["track"] == "single_axis_fair" or r["track"] == "baseline"]
    best_fair = max(fair, key=lambda r: float(r["score"]))
    best_all = max(rows, key=lambda r: float(r["score"]))
    print(
        f"Leaderboard | Best single_axis_fair: {best_fair['name']} (score={best_fair['score']}, "
        f"W_end={best_fair['W_end']}, W_hold={best_fair['W_hold']}) | "
        f"Best overall: {best_all['name']} (score={best_all['score']}, "
        f"W_end={best_all['W_end']}, W_hold={best_all['W_hold']})"
    )


# ---------------------------------------------------------------------------
# Round Implementations (1 - 11)
# ---------------------------------------------------------------------------
def round_1() -> None:
    print("=== Round 1: Tuned resonant & detuned pulse (single_axis_fair) ===")
    bounds = [
        (1.6, 5.2),      # T_charge
        (1.3, 2.7),      # omega_d
        (-np.pi, np.pi), # phase
        (0.55, 1.0),     # amp
        (0.40, 0.90),    # ramp
    ]

    def obj(x: np.ndarray) -> float:
        T, wd, ph, amp, ramp = x
        fn = make_detuned_pulse(wd, ph, amp, ramp)
        return evaluate_objective(fn, T, control_mode="sx")

    best_x, _ = run_de_plus_powell(obj, bounds, maxiter=20, popsize=8, seed=101, powell_maxfev=400)
    T, wd, ph, amp, ramp = [float(v) for v in best_x]
    fn = make_detuned_pulse(wd, ph, amp, ramp)
    params = {"type": "detuned_flattop", "T_charge": T, "omega_d": wd, "phase": ph, "amp": amp, "ramp": ramp}
    row = validate_and_record(
        exp_id="1",
        round_num=1,
        name="1_detuned_flattop",
        track="single_axis_fair",
        pulse_fn=fn,
        T_charge=T,
        topology=DEFAULT_TOPOLOGY,
        J=DEFAULT_J,
        Delta=DEFAULT_DELTA,
        control_mode="sx",
        hypothesis="Oddziaływanie XXZ przesuwa efektywną częstość przejścia względem omega_0=2.0; dostrojenie (omega_d, T_charge, fazy) poprawi inwersję i moc.",
        params_dict=params,
    )
    st = load_opt_state()
    st["r1"] = params
    st["best_fair"] = {"name": row["name"], "score": float(row["score"]), "params": params}
    save_opt_state(st)


def round_2() -> None:
    print("=== Round 2: CRAB Fourier basis + Powell (single_axis_fair) ===")
    st = load_opt_state()
    r1 = st["r1"]
    rng = np.random.default_rng(202)
    K = 5
    freqs = np.sort(rng.uniform(0.5, 4.5, size=K))

    # x = [T_charge, omega_d, phase, c0, a0..a4, b0..b4]
    bounds = (
        [(1.8, 5.0), (1.4, 2.6), (-np.pi, np.pi), (0.2, 2.5)]
        + [(-1.5, 1.5)] * K
        + [(-1.5, 1.5)] * K
    )
    x0 = np.array([r1["T_charge"], r1["omega_d"], r1["phase"], 1.3] + [0.0] * (2 * K))

    def unpack(x: np.ndarray):
        T, wd, ph, c0 = x[:4]
        a = x[4 : 4 + K]
        b = x[4 + K : 4 + 2 * K]
        return float(T), float(wd), float(ph), float(c0), a, b

    def obj(x: np.ndarray) -> float:
        T, wd, ph, c0, a, b = unpack(x)
        fn = make_chirp_crab_pulse(wd, ph, 0.0, c0, freqs, a, b)
        return evaluate_objective(fn, T, control_mode="sx")

    best_x = x0.copy()
    best_val = obj(best_x)
    # Multi-start Powell around R1 solution + small random Fourier perturbations
    for trial in range(3):
        start = x0.copy()
        if trial > 0:
            start[4:] = rng.normal(0.0, 0.2, size=2 * K)
            start = np.clip(start, [b[0] for b in bounds], [b[1] for b in bounds])
        res = minimize(obj, start, method="Powell", bounds=bounds, options={"maxfev": 650, "ftol": 1e-5})
        if float(res.fun) < best_val:
            best_val = float(res.fun)
            best_x = res.x

    T, wd, ph, c0, a, b = unpack(best_x)
    fn = make_chirp_crab_pulse(wd, ph, 0.0, c0, freqs, a, b)
    params = {
        "type": "crab",
        "T_charge": T,
        "omega_d": wd,
        "phase": ph,
        "chirp": 0.0,
        "c0": c0,
        "freqs": freqs.tolist(),
        "a": a.tolist(),
        "b": b.tolist(),
    }
    row = validate_and_record(
        exp_id="2",
        round_num=2,
        name="2_crab_powell",
        track="single_axis_fair",
        pulse_fn=fn,
        T_charge=T,
        topology=DEFAULT_TOPOLOGY,
        J=DEFAULT_J,
        Delta=DEFAULT_DELTA,
        control_mode="sx",
        hypothesis="Wielotonowa modulacja w bazie Fouriera (CRAB, K=5) z gładką obwiednią sin^2 pozwala precyzyjnie nawigować po rozszczepionym spektrum XXZ.",
        params_dict=params,
    )
    st["r2"] = params
    if float(row["score"]) > st["best_fair"]["score"]:
        st["best_fair"] = {"name": row["name"], "score": float(row["score"]), "params": params}
    save_opt_state(st)


def round_3() -> None:
    print("=== Round 3: Global CRAB via Differential Evolution (single_axis_fair) ===")
    st = load_opt_state()
    r1 = st["r1"]
    rng = np.random.default_rng(303)
    K = 5
    freqs = np.sort(rng.uniform(0.5, 4.8, size=K))

    bounds = (
        [(1.8, 4.8), (1.4, 2.6), (-np.pi, np.pi), (0.3, 2.8)]
        + [(-1.8, 1.8)] * K
        + [(-1.8, 1.8)] * K
    )

    def unpack(x: np.ndarray):
        T, wd, ph, c0 = x[:4]
        a = x[4 : 4 + K]
        b = x[4 + K : 4 + 2 * K]
        return float(T), float(wd), float(ph), float(c0), a, b

    def obj(x: np.ndarray) -> float:
        T, wd, ph, c0, a, b = unpack(x)
        fn = make_chirp_crab_pulse(wd, ph, 0.0, c0, freqs, a, b)
        return evaluate_objective(fn, T, control_mode="sx")

    init_x = np.array([r1["T_charge"], r1["omega_d"], r1["phase"], 1.4] + [0.0] * (2 * K))
    best_x, _ = run_de_plus_powell(
        obj, bounds, maxiter=22, popsize=7, seed=303, init_x=init_x, powell_maxfev=500
    )
    T, wd, ph, c0, a, b = unpack(best_x)
    fn = make_chirp_crab_pulse(wd, ph, 0.0, c0, freqs, a, b)
    params = {
        "type": "crab_de",
        "T_charge": T,
        "omega_d": wd,
        "phase": ph,
        "chirp": 0.0,
        "c0": c0,
        "freqs": freqs.tolist(),
        "a": a.tolist(),
        "b": b.tolist(),
    }
    row = validate_and_record(
        exp_id="3",
        round_num=3,
        name="3_crab_de",
        track="single_axis_fair",
        pulse_fn=fn,
        T_charge=T,
        topology=DEFAULT_TOPOLOGY,
        J=DEFAULT_J,
        Delta=DEFAULT_DELTA,
        control_mode="sx",
        hypothesis="Globalna optymalizacja Differential Evolution w przestrzeni CRAB wyjdzie z lokalnych minimów metody Powella.",
        params_dict=params,
    )
    st["r3"] = params
    if float(row["score"]) > st["best_fair"]["score"]:
        st["best_fair"] = {"name": row["name"], "score": float(row["score"]), "params": params}
    save_opt_state(st)


def round_4() -> None:
    print("=== Round 4: Chirped CRAB via CMA-ES (single_axis_fair) ===")
    st = load_opt_state()
    bf = st["best_fair"]["params"]
    rng = np.random.default_rng(404)
    K = 5
    freqs = np.array(bf["freqs"], dtype=float) if "freqs" in bf else np.sort(rng.uniform(0.5, 4.8, size=K))

    # x = [T_charge, omega_d, phase, chirp, c0, a0..a4, b0..b4]
    bounds = (
        [(1.8, 4.6), (1.4, 2.6), (-np.pi, np.pi), (-1.5, 1.5), (0.3, 3.0)]
        + [(-2.0, 2.0)] * K
        + [(-2.0, 2.0)] * K
    )
    x0 = np.array(
        [
            bf["T_charge"],
            bf["omega_d"],
            bf["phase"],
            0.0,
            bf.get("c0", 1.5),
            *bf.get("a", [0.0] * K),
            *bf.get("b", [0.0] * K),
        ],
        dtype=float,
    )

    def unpack(x: np.ndarray):
        T, wd, ph, ch, c0 = x[:5]
        a = x[5 : 5 + K]
        b = x[5 + K : 5 + 2 * K]
        return float(T), float(wd), float(ph), float(ch), float(c0), a, b

    def obj(x: np.ndarray) -> float:
        T, wd, ph, ch, c0, a, b = unpack(x)
        fn = make_chirp_crab_pulse(wd, ph, ch, c0, freqs, a, b)
        return evaluate_objective(fn, T, control_mode="sx")

    best_x, _ = run_cma_plus_powell(obj, x0, bounds, sigma0=0.18, maxfevals=1200, seed=404, powell_maxfev=500)
    T, wd, ph, ch, c0, a, b = unpack(best_x)
    fn = make_chirp_crab_pulse(wd, ph, ch, c0, freqs, a, b)
    params = {
        "type": "chirp_crab_cmaes",
        "T_charge": T,
        "omega_d": wd,
        "phase": ph,
        "chirp": ch,
        "c0": c0,
        "freqs": freqs.tolist(),
        "a": a.tolist(),
        "b": b.tolist(),
    }
    row = validate_and_record(
        exp_id="4",
        round_num=4,
        name="4_chirp_crab_cmaes",
        track="single_axis_fair",
        pulse_fn=fn,
        T_charge=T,
        topology=DEFAULT_TOPOLOGY,
        J=DEFAULT_J,
        Delta=DEFAULT_DELTA,
        control_mode="sx",
        hypothesis="Świergot częstości (chirp) optymalizowany przez CMA-ES umożliwia adiabatyczne/quasi-optymalne przejście przez multiplet XXZ przy minimalizacji końcowej koherencji.",
        params_dict=params,
    )
    st["r4"] = params
    if float(row["score"]) > st["best_fair"]["score"]:
        st["best_fair"] = {"name": row["name"], "score": float(row["score"]), "params": params}
    save_opt_state(st)


def round_5() -> None:
    print("=== Round 5: dCRAB (dressed CRAB) + local polish (single_axis_fair) ===")
    st = load_opt_state()
    bf = st["best_fair"]["params"]
    rng = np.random.default_rng(505)

    stages: list[dict[str, Any]] = []
    if "freqs" in bf:
        stages.append(
            {
                "omega_d": bf["omega_d"],
                "phase": bf["phase"],
                "chirp": bf.get("chirp", 0.0),
                "c0": bf.get("c0", 1.5),
                "freqs": bf["freqs"],
                "a": bf["a"],
                "b": bf["b"],
            }
        )
    else:
        stages.append(
            {
                "omega_d": bf["omega_d"],
                "phase": bf["phase"],
                "chirp": 0.0,
                "c0": bf.get("amp", 1.0),
                "freqs": [1.0, 2.0, 3.0, 4.0],
                "a": [0.0] * 4,
                "b": [0.0] * 4,
            }
        )

    T_cur = float(bf["T_charge"])
    K_dress = 4
    # Two dressing iterations
    for d_idx in range(2):
        freqs_new = np.sort(rng.uniform(0.4, 5.2, size=K_dress))
        bounds = [(max(1.5, T_cur - 0.6), min(4.8, T_cur + 0.6))] + [(-1.2, 1.2)] * (2 * K_dress)
        x0 = np.array([T_cur] + [0.0] * (2 * K_dress))

        def obj_dress(x: np.ndarray, base_stages=list(stages), f_new=freqs_new) -> float:
            T = float(x[0])
            a_new = x[1 : 1 + K_dress]
            b_new = x[1 + K_dress : 1 + 2 * K_dress]
            cand_stages = base_stages + [
                {"c0": 0.0, "freqs": f_new.tolist(), "a": a_new.tolist(), "b": b_new.tolist()}
            ]
            fn = make_dcrab_pulse(cand_stages)
            return evaluate_objective(fn, T, control_mode="sx")

        best_x, _ = run_cma_plus_powell(
            obj_dress, x0, bounds, sigma0=0.20, maxfevals=750, seed=505 + d_idx, powell_maxfev=400
        )
        T_cur = float(best_x[0])
        stages.append(
            {
                "c0": 0.0,
                "freqs": freqs_new.tolist(),
                "a": best_x[1 : 1 + K_dress].tolist(),
                "b": best_x[1 + K_dress : 1 + 2 * K_dress].tolist(),
            }
        )

    fn = make_dcrab_pulse(stages)
    params = {"type": "dcrab", "T_charge": T_cur, "stages": stages}
    row = validate_and_record(
        exp_id="5",
        round_num=5,
        name="5_dcrab",
        track="single_axis_fair",
        pulse_fn=fn,
        T_charge=T_cur,
        topology=DEFAULT_TOPOLOGY,
        J=DEFAULT_J,
        Delta=DEFAULT_DELTA,
        control_mode="sx",
        hypothesis="Iteracyjne dCRAB (2 warstwy nowych losowych częstości Fouriera) przełamuje fałszywe pułapki wynikające z obcięcia bazy.",
        params_dict=params,
    )
    st["r5"] = params
    if float(row["score"]) > st["best_fair"]["score"]:
        st["best_fair"] = {"name": row["name"], "score": float(row["score"]), "params": params}
    save_opt_state(st)


def round_6() -> None:
    print("=== Round 6: Topology exploration (ring & all_to_all, raw & normalized J) ===")
    st = load_opt_state()
    configs = [
        ("6a", "6a_ring_J030", "ring", 0.30, "Pierścień 4-kubitowy (J=0.30, 4 wiązania): symetria cykliczna wspiera stany kolektywne."),
        ("6b", "6b_ring_J0225", "ring", 0.225, "Pierścień z zachowanym budżetem oddziaływań (J_eff=0.225, 4*J_eff=3*0.30): izolacja efektu samej topologii."),
        ("6c", "6c_all2all_J030", "all_to_all", 0.30, "Topologia all-to-all (J=0.30, 6 wiązań): pełna symetria permutacyjna ogranicza dynamikę do podprzestrzeni Dicke."),
        ("6d", "6d_all2all_J015", "all_to_all", 0.15, "All-to-all z zachowanym budżetem oddziaływań (J_eff=0.15, 6*J_eff=3*0.30): czysty test symetrii permutacyjnej."),
    ]
    rng = np.random.default_rng(606)
    K = 5
    freqs = np.sort(rng.uniform(0.5, 4.8, size=K))
    bounds = (
        [(1.8, 4.5), (1.4, 2.6), (-np.pi, np.pi), (-1.2, 1.2), (0.3, 3.0)]
        + [(-1.8, 1.8)] * K
        + [(-1.8, 1.8)] * K
    )

    topo_results = {}
    for idx, (exp_id, name, topo, J_val, hyp) in enumerate(configs):
        def unpack(x: np.ndarray):
            T, wd, ph, ch, c0 = x[:5]
            return float(T), float(wd), float(ph), float(ch), float(c0), x[5 : 5 + K], x[5 + K : 5 + 2 * K]

        def obj(x: np.ndarray, t=topo, jv=J_val) -> float:
            T, wd, ph, ch, c0, a, b = unpack(x)
            fn = make_chirp_crab_pulse(wd, ph, ch, c0, freqs, a, b)
            return evaluate_objective(fn, T, topology=t, J=jv, Delta=DEFAULT_DELTA, control_mode="sx")

        best_x, _ = run_de_plus_powell(
            obj, bounds, maxiter=16, popsize=6, seed=606 + idx, powell_maxfev=400
        )
        T, wd, ph, ch, c0, a, b = unpack(best_x)
        fn = make_chirp_crab_pulse(wd, ph, ch, c0, freqs, a, b)
        params = {
            "type": "chirp_crab_topo",
            "T_charge": T,
            "omega_d": wd,
            "phase": ph,
            "chirp": ch,
            "c0": c0,
            "freqs": freqs.tolist(),
            "a": a.tolist(),
            "b": b.tolist(),
            "topology": topo,
            "J": J_val,
        }
        row = validate_and_record(
            exp_id=exp_id,
            round_num=6,
            name=name,
            track="topology",
            pulse_fn=fn,
            T_charge=T,
            topology=topo,
            J=J_val,
            Delta=DEFAULT_DELTA,
            control_mode="sx",
            hypothesis=hyp,
            params_dict=params,
        )
        topo_results[name] = {"score": float(row["score"]), "topology": topo, "J": J_val, "params": params}

    st["r6"] = topo_results
    best_topo = max(topo_results.values(), key=lambda d: d["score"])
    st["best_topo"] = best_topo
    save_opt_state(st)


def round_7() -> None:
    print("=== Round 7: Dual-quadrature (I/Q) CRAB on 1D chain ===")
    # Briefly verify co-rotating sign (+1 vs -1) for H_B = +(omega_0/2) sz
    for sign_y in (+1.0, -1.0):
        fn_test = make_sxy_crab_pulse(
            OMEGA_0, 0.0, 0.0, 1.8, 1.8, sign_y, np.array([1.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0])
        )
        sim_test = simulate_protocol(fn_test, 1.9, control_mode="sxy", store_states=False)
        print(f"  Circular polarization sign check (sign_y={sign_y:+.0f}, T=1.9): W_end={sim_test['metrics']['W_end']:.4f}")

    rng = np.random.default_rng(707)
    K = 4
    freqs = np.sort(rng.uniform(0.6, 5.5, size=K))
    # x = [T_charge, omega_d, phase, chirp, cx, cy, ax(K), bx(K), ay(K), by(K)]
    bounds = (
        [(1.1, 3.2), (1.4, 2.6), (-np.pi, np.pi), (-1.5, 1.5), (0.5, 3.0), (0.5, 3.0)]
        + [(-1.5, 1.5)] * (4 * K)
    )

    def unpack(x: np.ndarray):
        T, wd, ph, ch, cx, cy = x[:6]
        ax = x[6 : 6 + K]
        bx = x[6 + K : 6 + 2 * K]
        ay = x[6 + 2 * K : 6 + 3 * K]
        by = x[6 + 3 * K : 6 + 4 * K]
        return float(T), float(wd), float(ph), float(ch), float(cx), float(cy), ax, bx, ay, by

    def obj(x: np.ndarray) -> float:
        T, wd, ph, ch, cx, cy, ax, bx, ay, by = unpack(x)
        fn = make_sxy_crab_pulse(wd, ph, ch, cx, cy, +1.0, freqs, ax, bx, ay, by)
        return evaluate_objective(fn, T, control_mode="sxy")

    x_init = np.array([1.75, OMEGA_0, 0.0, 0.0, 2.0, 2.0] + [0.0] * (4 * K))
    best_x, _ = run_de_plus_powell(
        obj, bounds, maxiter=18, popsize=6, seed=707, init_x=x_init, powell_maxfev=500
    )
    T, wd, ph, ch, cx, cy, ax, bx, ay, by = unpack(best_x)
    fn = make_sxy_crab_pulse(wd, ph, ch, cx, cy, +1.0, freqs, ax, bx, ay, by)
    params = {
        "type": "sxy_crab",
        "T_charge": T,
        "omega_d": wd,
        "phase": ph,
        "chirp": ch,
        "cx": cx,
        "cy": cy,
        "sign_y": 1.0,
        "freqs": freqs.tolist(),
        "ax": ax.tolist(),
        "bx": bx.tolist(),
        "ay": ay.tolist(),
        "by": by.tolist(),
    }
    row = validate_and_record(
        exp_id="7",
        round_num=7,
        name="7_sxy_crab_chain",
        track="dual_quadrature",
        pulse_fn=fn,
        T_charge=T,
        topology=DEFAULT_TOPOLOGY,
        J=DEFAULT_J,
        Delta=DEFAULT_DELTA,
        control_mode="sxy",
        hypothesis="Polaryzacja kołowa (sx + sy) tłumi składową przeciwbieżną (counter-rotating), podwajając efektywną częstość Rabiego i skracając czas ekspozycji na dekoherencję o połowę.",
        params_dict=params,
    )
    st = load_opt_state()
    st["r7"] = params
    st["best_overall"] = {
        "name": row["name"],
        "score": float(row["score"]),
        "topology": DEFAULT_TOPOLOGY,
        "J": DEFAULT_J,
        "control_mode": "sxy",
        "params": params,
    }
    save_opt_state(st)


def round_8() -> None:
    print("=== Round 8: Dual-quadrature + Best Topologies via CMA-ES ===")
    st = load_opt_state()
    r7 = st["r7"]
    freqs = np.array(r7["freqs"], dtype=float)
    K = len(freqs)
    bounds = (
        [(1.1, 3.0), (1.4, 2.6), (-np.pi, np.pi), (-1.5, 1.5), (0.5, 3.2), (0.5, 3.2)]
        + [(-1.5, 1.5)] * (4 * K)
    )
    x0 = np.array(
        [
            r7["T_charge"],
            r7["omega_d"],
            r7["phase"],
            r7["chirp"],
            r7["cx"],
            r7["cy"],
            *r7["ax"],
            *r7["bx"],
            *r7["ay"],
            *r7["by"],
        ],
        dtype=float,
    )

    def unpack(x: np.ndarray):
        T, wd, ph, ch, cx, cy = x[:6]
        ax = x[6 : 6 + K]
        bx = x[6 + K : 6 + 2 * K]
        ay = x[6 + 2 * K : 6 + 3 * K]
        by = x[6 + 3 * K : 6 + 4 * K]
        return float(T), float(wd), float(ph), float(ch), float(cx), float(cy), ax, bx, ay, by

    targets = [
        ("8a", "8a_sxy_ring_J0225", "ring", 0.225, "Połączenie polaryzacji kołowej z pierścieniem (znormalizowane J=0.225) maksymalizuje szybkość ładowania w podprzestrzeni symetrycznej."),
        ("8b", "8b_sxy_all2all_J015", "all_to_all", 0.15, "Połączenie polaryzacji kołowej z all-to-all (znormalizowane J=0.15) zbliża dynamikę do granicy szybkości kwantowej (QSL)."),
        ("8c", "8c_sxy_all2all_J030", "all_to_all", 0.30, "Polaryzacja kołowa na nieznormalizowanej sieci all-to-all (J=0.30): test maksymalnej kolektywności."),
    ]
    for idx, (exp_id, name, topo, J_val, hyp) in enumerate(targets):
        def obj(x: np.ndarray, t=topo, jv=J_val) -> float:
            T, wd, ph, ch, cx, cy, ax, bx, ay, by = unpack(x)
            fn = make_sxy_crab_pulse(wd, ph, ch, cx, cy, +1.0, freqs, ax, bx, ay, by)
            return evaluate_objective(fn, T, topology=t, J=jv, Delta=DEFAULT_DELTA, control_mode="sxy")

        best_x, _ = run_cma_plus_powell(
            obj, x0, bounds, sigma0=0.16, maxfevals=1100, seed=808 + idx, powell_maxfev=400
        )
        T, wd, ph, ch, cx, cy, ax, bx, ay, by = unpack(best_x)
        fn = make_sxy_crab_pulse(wd, ph, ch, cx, cy, +1.0, freqs, ax, bx, ay, by)
        params = {
            "type": "sxy_crab",
            "T_charge": T,
            "omega_d": wd,
            "phase": ph,
            "chirp": ch,
            "cx": cx,
            "cy": cy,
            "sign_y": 1.0,
            "freqs": freqs.tolist(),
            "ax": ax.tolist(),
            "bx": bx.tolist(),
            "ay": ay.tolist(),
            "by": by.tolist(),
            "topology": topo,
            "J": J_val,
        }
        row = validate_and_record(
            exp_id=exp_id,
            round_num=8,
            name=name,
            track="dual_quadrature",
            pulse_fn=fn,
            T_charge=T,
            topology=topo,
            J=J_val,
            Delta=DEFAULT_DELTA,
            control_mode="sxy",
            hypothesis=hyp,
            params_dict=params,
        )
        if float(row["score"]) > st["best_overall"]["score"]:
            st["best_overall"] = {
                "name": row["name"],
                "score": float(row["score"]),
                "topology": topo,
                "J": J_val,
                "control_mode": "sxy",
                "params": params,
            }
    save_opt_state(st)


def round_9() -> None:
    print("=== Round 9: Local / Site-addressed control (edge vs bulk) on 1D chain ===")
    st = load_opt_state()
    bf = st["best_fair"]["params"]
    rng = np.random.default_rng(909)
    K = 4
    freqs = np.sort(rng.uniform(0.5, 4.8, size=K))

    # x = [T, w_e, ph_e, c0_e, w_b, ph_b, c0_b, a_e(K), b_e(K), a_b(K), b_b(K)]
    bounds = (
        [(1.8, 4.6), (1.4, 2.6), (-np.pi, np.pi), (0.3, 3.0), (1.4, 2.6), (-np.pi, np.pi), (0.3, 3.0)]
        + [(-1.8, 1.8)] * (4 * K)
    )
    wd_init = bf.get("omega_d", OMEGA_0) if "omega_d" in bf else OMEGA_0
    ph_init = bf.get("phase", 0.0) if "phase" in bf else 0.0
    x0 = np.array(
        [bf["T_charge"], wd_init, ph_init, 1.6, wd_init, ph_init, 1.6] + [0.0] * (4 * K),
        dtype=float,
    )

    def unpack(x: np.ndarray):
        T, we, phe, c0e, wb, phb, c0b = x[:7]
        ae = x[7 : 7 + K]
        be = x[7 + K : 7 + 2 * K]
        ab = x[7 + 2 * K : 7 + 3 * K]
        bb = x[7 + 3 * K : 7 + 4 * K]
        return float(T), float(we), float(phe), float(c0e), float(wb), float(phb), float(c0b), ae, be, ab, bb

    def obj(x: np.ndarray) -> float:
        T, we, phe, c0e, wb, phb, c0b, ae, be, ab, bb = unpack(x)
        fn = make_local_sx_pulse(we, phe, c0e, wb, phb, c0b, freqs, ae, be, ab, bb)
        return evaluate_objective(fn, T, control_mode="local_sx")

    best_x, _ = run_cma_plus_powell(obj, x0, bounds, sigma0=0.18, maxfevals=1200, seed=909, powell_maxfev=450)
    T, we, phe, c0e, wb, phb, c0b, ae, be, ab, bb = unpack(best_x)
    fn = make_local_sx_pulse(we, phe, c0e, wb, phb, c0b, freqs, ae, be, ab, bb)
    params = {
        "type": "local_sx_crab",
        "T_charge": T,
        "omega_edge": we,
        "phase_edge": phe,
        "c0_edge": c0e,
        "omega_bulk": wb,
        "phase_bulk": phb,
        "c0_bulk": c0b,
        "freqs": freqs.tolist(),
        "a_edge": ae.tolist(),
        "b_edge": be.tolist(),
        "a_bulk": ab.tolist(),
        "b_bulk": bb.tolist(),
    }
    row = validate_and_record(
        exp_id="9",
        round_num=9,
        name="9_local_sx_edge_bulk",
        track="local_control",
        pulse_fn=fn,
        T_charge=T,
        topology=DEFAULT_TOPOLOGY,
        J=DEFAULT_J,
        Delta=DEFAULT_DELTA,
        control_mode="local_sx",
        hypothesis="Niezależne sterowanie kubitami brzegowymi (0,3 - 1 sąsiad) i wewnętrznymi (1,2 - 2 sąsiadów) kompensuje niejednorodne przesunięcia Zeemana w otwartym łańcuchu.",
        params_dict=params,
    )
    st["r9"] = params
    save_opt_state(st)


def _pulse_from_params(params: dict[str, Any]) -> Callable[[np.ndarray, float], Any]:
    t = params["type"]
    if t == "detuned_flattop":
        return make_detuned_pulse(params["omega_d"], params["phase"], params["amp"], params["ramp"])
    if t in ("crab", "crab_de", "chirp_crab_cmaes", "chirp_crab_topo"):
        return make_chirp_crab_pulse(
            params["omega_d"],
            params["phase"],
            params.get("chirp", 0.0),
            params["c0"],
            np.array(params["freqs"]),
            np.array(params["a"]),
            np.array(params["b"]),
        )
    if t == "dcrab":
        return make_dcrab_pulse(params["stages"])
    if t == "sxy_crab":
        return make_sxy_crab_pulse(
            params["omega_d"],
            params["phase"],
            params.get("chirp", 0.0),
            params["cx"],
            params["cy"],
            params.get("sign_y", 1.0),
            np.array(params["freqs"]),
            np.array(params["ax"]),
            np.array(params["bx"]),
            np.array(params["ay"]),
            np.array(params["by"]),
        )
    raise ValueError(f"Unsupported params type: {t}")


def round_10() -> None:
    print("=== Round 10: State protection & holding-phase strategies ===")
    st = load_opt_state()
    rng = np.random.default_rng(1010)
    K = 5
    freqs = np.sort(rng.uniform(0.5, 4.8, size=K))

    # 10a: Retention-first optimization on single_axis_fair
    bf = st["best_fair"]["params"]
    bounds_sx = (
        [(1.8, 4.6), (1.4, 2.6), (-np.pi, np.pi), (-1.5, 1.5), (0.3, 3.0)]
        + [(-2.0, 2.0)] * (2 * K)
    )
    x0_sx = np.array(
        [
            bf["T_charge"],
            bf.get("omega_d", OMEGA_0) if "omega_d" in bf else OMEGA_0,
            bf.get("phase", 0.0) if "phase" in bf else 0.0,
            bf.get("chirp", 0.0),
            bf.get("c0", 1.5),
            *([0.0] * (2 * K)),
        ]
    )

    def unpack_sx(x: np.ndarray):
        T, wd, ph, ch, c0 = x[:5]
        return float(T), float(wd), float(ph), float(ch), float(c0), x[5 : 5 + K], x[5 + K : 5 + 2 * K]

    def obj_10a(x: np.ndarray) -> float:
        T, wd, ph, ch, c0, a, b = unpack_sx(x)
        fn = make_chirp_crab_pulse(wd, ph, ch, c0, freqs, a, b)
        return evaluate_objective(fn, T, control_mode="sx", objective_key="W_hold")

    bx_10a, _ = run_cma_plus_powell(obj_10a, x0_sx, bounds_sx, sigma0=0.18, maxfevals=1000, seed=1010, powell_maxfev=400)
    T, wd, ph, ch, c0, a, b = unpack_sx(bx_10a)
    fn_10a = make_chirp_crab_pulse(wd, ph, ch, c0, freqs, a, b)
    p_10a = {
        "type": "chirp_crab_cmaes",
        "T_charge": T,
        "omega_d": wd,
        "phase": ph,
        "chirp": ch,
        "c0": c0,
        "freqs": freqs.tolist(),
        "a": a.tolist(),
        "b": b.tolist(),
    }
    validate_and_record(
        exp_id="10a",
        round_num=10,
        name="10a_fair_ret_first",
        track="state_protection",
        pulse_fn=fn_10a,
        T_charge=T,
        topology=DEFAULT_TOPOLOGY,
        J=DEFAULT_J,
        Delta=DEFAULT_DELTA,
        control_mode="sx",
        hypothesis="Bezpośrednia maksymalizacja W_hold (cel retencyjny) redukuje końcową koherencję podatną na czyste defazowanie gamma_phi.",
        params_dict=p_10a,
    )

    # 10b: Retention-first on best overall config
    bo = st["best_overall"]
    bo_p = bo["params"]
    freqs_o = np.array(bo_p["freqs"], dtype=float)
    Ko = len(freqs_o)
    bounds_o = (
        [(1.1, 3.0), (1.4, 2.6), (-np.pi, np.pi), (-1.5, 1.5), (0.5, 3.2), (0.5, 3.2)]
        + [(-1.5, 1.5)] * (4 * Ko)
    )
    x0_o = np.array(
        [
            bo_p["T_charge"],
            bo_p["omega_d"],
            bo_p["phase"],
            bo_p["chirp"],
            bo_p["cx"],
            bo_p["cy"],
            *bo_p["ax"],
            *bo_p["bx"],
            *bo_p["ay"],
            *bo_p["by"],
        ]
    )

    def unpack_o(x: np.ndarray):
        T, wd, ph, ch, cx, cy = x[:6]
        return (
            float(T), float(wd), float(ph), float(ch), float(cx), float(cy),
            x[6 : 6 + Ko], x[6 + Ko : 6 + 2 * Ko], x[6 + 2 * Ko : 6 + 3 * Ko], x[6 + 3 * Ko : 6 + 4 * Ko],
        )

    def obj_10b(x: np.ndarray) -> float:
        T, wd, ph, ch, cx, cy, ax, bx, ay, by = unpack_o(x)
        fn = make_sxy_crab_pulse(wd, ph, ch, cx, cy, +1.0, freqs_o, ax, bx, ay, by)
        return evaluate_objective(
            fn, T, topology=bo["topology"], J=bo["J"], control_mode="sxy", objective_key="W_hold"
        )

    bx_10b, _ = run_cma_plus_powell(obj_10b, x0_o, bounds_o, sigma0=0.14, maxfevals=1000, seed=1011, powell_maxfev=400)
    T, wd, ph, ch, cx, cy, ax, bx, ay, by = unpack_o(bx_10b)
    fn_10b = make_sxy_crab_pulse(wd, ph, ch, cx, cy, +1.0, freqs_o, ax, bx, ay, by)
    p_10b = {
        "type": "sxy_crab",
        "T_charge": T,
        "omega_d": wd,
        "phase": ph,
        "chirp": ch,
        "cx": cx,
        "cy": cy,
        "sign_y": 1.0,
        "freqs": freqs_o.tolist(),
        "ax": ax.tolist(),
        "bx": bx.tolist(),
        "ay": ay.tolist(),
        "by": by.tolist(),
        "topology": bo["topology"],
        "J": bo["J"],
    }
    row_10b = validate_and_record(
        exp_id="10b",
        round_num=10,
        name="10b_overall_ret_first",
        track="state_protection",
        pulse_fn=fn_10b,
        T_charge=T,
        topology=bo["topology"],
        J=bo["J"],
        Delta=DEFAULT_DELTA,
        control_mode="sxy",
        hypothesis="Optymalizacja W_hold w trybie dwukwadraturowym na najlepszej topologii weryfikuje kompromis między szybkością ładowania a retencją.",
        params_dict=p_10b,
    )
    if float(row_10b["score"]) > st["best_overall"]["score"]:
        st["best_overall"] = {
            "name": row_10b["name"],
            "score": float(row_10b["score"]),
            "topology": bo["topology"],
            "J": bo["J"],
            "control_mode": "sxy",
            "params": p_10b,
        }

    # 10c: Zero-energy staggered sigma_z holding field on best_fair
    fn_bf = _pulse_from_params(bf)
    T_bf = float(bf["T_charge"])

    def hold_sz_fn(t: np.ndarray, tau: float) -> np.ndarray:
        return 1.0 * flat_top_envelope(t, tau, ramp=0.25)

    validate_and_record(
        exp_id="10c",
        round_num=10,
        name="10c_staggered_sz_hold",
        track="state_protection",
        pulse_fn=fn_bf,
        T_charge=T_bf,
        topology=DEFAULT_TOPOLOGY,
        J=DEFAULT_J,
        Delta=DEFAULT_DELTA,
        control_mode="sx",
        hypothesis="Naprzemienne pole sigma_z podczas przechowywania ([sz, H_B]=0, zero wstrzykiwania energii) rozsprzęga wymianę XXZ między sąsiednimi kubitami.",
        params_dict={"base": st["best_fair"]["name"], "hold_sz_amp": 1.0},
        passive_hold=False,
        hold_pulse_fn=hold_sz_fn,
    )

    # 10d: Switchable H_int OFF during holding on best_fair
    validate_and_record(
        exp_id="10d",
        round_num=10,
        name="10d_switchable_int_off",
        track="state_protection",
        pulse_fn=fn_bf,
        T_charge=T_bf,
        topology=DEFAULT_TOPOLOGY,
        J=DEFAULT_J,
        Delta=DEFAULT_DELTA,
        control_mode="sx",
        hypothesis="Wyłączenie sprzężenia H_int w fazie przechowywania izoluje wpływ oddziaływań spinowych XXZ na retencję ergotropii w środowisku Lindblada.",
        params_dict={"base": st["best_fair"]["name"], "hold_int_on": False},
        passive_hold=True,
        hold_int_on=False,
    )
    save_opt_state(st)


def round_11() -> None:
    print("=== Round 11: Adaptive synthesis, J-sweep & robustness check ===")
    st = load_opt_state()
    bo = st["best_overall"]
    bo_p = bo["params"]
    bf = st["best_fair"]["params"]

    # 11a: Higher-order refinement of overall winner with fresh dCRAB frequencies in sxy
    rng = np.random.default_rng(1111)
    K_extra = 4
    freqs_base = np.array(bo_p["freqs"], dtype=float)
    freqs_all = np.concatenate([freqs_base, np.sort(rng.uniform(0.5, 6.0, size=K_extra))])
    K_tot = len(freqs_all)
    bounds = (
        [(1.1, 2.8), (1.4, 2.6), (-np.pi, np.pi), (-1.5, 1.5), (0.5, 3.2), (0.5, 3.2)]
        + [(-1.5, 1.5)] * (4 * K_tot)
    )
    x0 = np.array(
        [
            bo_p["T_charge"],
            bo_p["omega_d"],
            bo_p["phase"],
            bo_p["chirp"],
            bo_p["cx"],
            bo_p["cy"],
            *bo_p["ax"], *([0.0] * K_extra),
            *bo_p["bx"], *([0.0] * K_extra),
            *bo_p["ay"], *([0.0] * K_extra),
            *bo_p["by"], *([0.0] * K_extra),
        ],
        dtype=float,
    )

    def unpack(x: np.ndarray):
        T, wd, ph, ch, cx, cy = x[:6]
        return (
            float(T), float(wd), float(ph), float(ch), float(cx), float(cy),
            x[6 : 6 + K_tot], x[6 + K_tot : 6 + 2 * K_tot],
            x[6 + 2 * K_tot : 6 + 3 * K_tot], x[6 + 3 * K_tot : 6 + 4 * K_tot],
        )

    def obj_11a(x: np.ndarray) -> float:
        T, wd, ph, ch, cx, cy, ax, bx, ay, by = unpack(x)
        fn = make_sxy_crab_pulse(wd, ph, ch, cx, cy, +1.0, freqs_all, ax, bx, ay, by)
        return evaluate_objective(fn, T, topology=bo["topology"], J=bo["J"], control_mode="sxy")

    bx, _ = run_cma_plus_powell(obj_11a, x0, bounds, sigma0=0.10, maxfevals=1000, seed=1111, powell_maxfev=450)
    T, wd, ph, ch, cx, cy, ax, bx_c, ay, by = unpack(bx)
    fn_11a = make_sxy_crab_pulse(wd, ph, ch, cx, cy, +1.0, freqs_all, ax, bx_c, ay, by)
    p_11a = {
        "type": "sxy_crab",
        "T_charge": T,
        "omega_d": wd,
        "phase": ph,
        "chirp": ch,
        "cx": cx,
        "cy": cy,
        "sign_y": 1.0,
        "freqs": freqs_all.tolist(),
        "ax": ax.tolist(),
        "bx": bx_c.tolist(),
        "ay": ay.tolist(),
        "by": by.tolist(),
        "topology": bo["topology"],
        "J": bo["J"],
    }
    row_11a = validate_and_record(
        exp_id="11a",
        round_num=11,
        name="11a_sxy_dcrab_refined",
        track="dual_quadrature",
        pulse_fn=fn_11a,
        T_charge=T,
        topology=bo["topology"],
        J=bo["J"],
        Delta=DEFAULT_DELTA,
        control_mode="sxy",
        hypothesis="Rozszerzona baza dCRAB (K=8 częstości) dla najlepszego protokołu sprawdza zbieżność do dyssypatywnej granicy szybkości kwantowej.",
        params_dict=p_11a,
    )
    if float(row_11a["score"]) > st["best_overall"]["score"]:
        st["best_overall"] = {
            "name": row_11a["name"],
            "score": float(row_11a["score"]),
            "topology": bo["topology"],
            "J": bo["J"],
            "control_mode": "sxy",
            "params": p_11a,
        }
    save_opt_state(st)

    # Diagnostic J-coupling sweep & Robustness check (saved to results/round11_analysis.json)
    win_all = st["best_overall"]
    fn_all = _pulse_from_params(win_all["params"])
    T_all = float(win_all["params"]["T_charge"])

    fn_fair = _pulse_from_params(bf)
    T_fair = float(bf["T_charge"])

    j_sweep = {}
    for J_test in (0.0, 0.30, 0.60):
        s_f = simulate_protocol(fn_fair, T_fair, topology="chain", J=J_test, control_mode="sx", store_states=False)
        s_o = simulate_protocol(fn_all, T_all, topology="chain", J=J_test, control_mode="sxy", store_states=False)
        j_sweep[f"J={J_test:.2f}"] = {
            "fair_chain": s_f["metrics"],
            "sxy_chain": s_o["metrics"],
        }

    robustness = {}
    for label, fn_base, T_base, topo_b, J_b, cm_b in [
        ("best_overall", fn_all, T_all, win_all["topology"], win_all["J"], "sxy"),
        ("best_fair", fn_fair, T_fair, DEFAULT_TOPOLOGY, DEFAULT_J, "sx"),
    ]:
        cases = {}
        for cname, scale, g1, gphi in [
            ("nominal", 1.0, DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI),
            ("amp_minus_10pct", 0.90, DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI),
            ("amp_plus_10pct", 1.10, DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI),
            ("dephasing_2x", 1.0, DEFAULT_GAMMA_1, 2.0 * DEFAULT_GAMMA_PHI),
        ]:
            scaled_fn = lambda t, T, f=fn_base, sc=scale: sc * np.asarray(f(t, T), dtype=float)
            sim_r = simulate_protocol(
                scaled_fn, T_base, topology=topo_b, J=J_b, control_mode=cm_b,
                gamma_1=g1, gamma_phi=gphi, store_states=False,
            )
            cases[cname] = sim_r["metrics"]
        robustness[label] = cases

    analysis = {"j_sweep": j_sweep, "robustness": robustness, "best_fair_name": st["best_fair"]["name"], "best_overall_name": win_all["name"]}
    with open(os.path.join(RESULTS_DIR, "round11_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)
    print("Round 11 diagnostic J-sweep and robustness analysis saved to results/round11_analysis.json.")


ROUND_MAP = {
    1: round_1,
    2: round_2,
    3: round_3,
    4: round_4,
    5: round_5,
    6: round_6,
    7: round_7,
    8: round_8,
    9: round_9,
    10: round_10,
    11: round_11,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, required=True, choices=list(ROUND_MAP.keys()))
    args = parser.parse_args()
    t0 = time.perf_counter()
    ROUND_MAP[args.round]()
    print(f"Round {args.round} finished in {time.perf_counter() - t0:.2f}s")
    _print_leaderboards()


if __name__ == "__main__":
    main()
