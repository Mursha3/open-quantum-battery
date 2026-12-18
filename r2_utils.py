"""
Shared pulse parameterizations, op-norm projection, optimizers, and recording helpers for Round 2.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

import cma
import numpy as np
from scipy.optimize import minimize

from sim import (
    DEFAULT_GAMMA_1,
    DEFAULT_GAMMA_PHI,
    OMEGA_0,
    OMEGA_MAX,
    SLEW_MAX,
    TAU_HOLD,
    compute_max_v_op_norm,
    crab_envelope,
    get_base_operators,
    get_normalized_interaction_ops,
    load_experiments_r2,
    save_experiment_r2,
    save_trajectory_r2_npz,
    simulate_round2,
)
from validator import compute_channel_dict_metrics, validate_round2

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R2_PATH = os.path.join(PROJECT_DIR, "experiments_round2.csv")
RESULTS_R2_DIR = os.path.join(PROJECT_DIR, "results_r2")
BASELINES_JSON = os.path.join(RESULTS_R2_DIR, "baselines_r2.json")


def load_baselines_r2() -> dict[str, Any]:
    if os.path.exists(BASELINES_JSON):
        with open(BASELINES_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_baselines_r2(data: dict[str, Any]) -> None:
    os.makedirs(RESULTS_R2_DIR, exist_ok=True)
    with open(BASELINES_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def make_sxy_crab_channels(
    omega_d: float,
    phase: float,
    chirp: float,
    cx: float,
    cy: float,
    freqs: np.ndarray | list[float],
    ax: np.ndarray | list[float],
    bx: np.ndarray | list[float],
    ay: np.ndarray | list[float],
    by: np.ndarray | list[float],
    *,
    hard_cap: bool = True,
) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """Build smooth J=0 sxy channels strictly satisfying sqrt(ux^2+uy^2) <= OMEGA_MAX."""
    freqs_a = np.asarray(freqs, dtype=float)
    ax_a = np.asarray(ax, dtype=float)
    bx_a = np.asarray(bx, dtype=float)
    ay_a = np.asarray(ay, dtype=float)
    by_a = np.asarray(by, dtype=float)

    def fn(t: np.ndarray, T: float) -> dict[str, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, T)
        arg = omega_d * t_arr + 0.5 * chirp * (t_arr - 0.5 * T) ** 2 + phase
        rx = cx * np.cos(arg)
        ry = cy * np.sin(arg)
        for k in range(len(freqs_a)):
            rx += ax_a[k] * np.cos(freqs_a[k] * t_arr) + bx_a[k] * np.sin(freqs_a[k] * t_arr)
            ry += ay_a[k] * np.cos(freqs_a[k] * t_arr) + by_a[k] * np.sin(freqs_a[k] * t_arr)
        rx *= env
        ry *= env
        if hard_cap:
            norm = np.sqrt(rx ** 2 + ry ** 2)
            scale = np.where(norm > 1e-12, OMEGA_MAX * np.tanh(norm) / np.maximum(norm, 1e-12), OMEGA_MAX)
            rx = scale * rx
            ry = scale * ry
        return {"sx": rx, "sy": ry}

    return fn


def make_interacting_channel_fn(
    *,
    n_qubits: int,
    model: str,
    topology: str,
    Delta: float = 1.0,
    drive_mode: str = "sxy",
    dynamic_J: bool = True,
    static_int_amp: float = 0.0,
    params: dict[str, Any],
    op_norm_margin: float = 0.998,
) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """
    Construct multi-channel control dict (drive + interaction) and automatically project
    onto the spectral-norm ball ||V(t)||_op <= op_norm_margin * N * OMEGA_MAX via exact
    uniform scaling (preserving boundary zeros, smoothness, and bandwidth).
    """
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    int_ops = get_normalized_interaction_ops(model=model, topology=topology, n_qubits=n_qubits, Delta=Delta)
    if drive_mode == "sxy":
        drive_ops = {"sx": base["Sx_coll"], "sy": base["Sy_coll"]}
    elif drive_mode == "sublattice_sxy":
        drive_ops = {"sx_A": base["Sx_A"], "sy_A": base["Sy_A"], "sx_B": base["Sx_B"], "sy_B": base["Sy_B"]}
    else:
        raise ValueError(f"Unsupported drive_mode: {drive_mode!r}")
    v_ops = {**drive_ops, **int_ops}
    static_op = (static_int_amp * int_ops["int"]) if (not dynamic_J and static_int_amp != 0.0 and "int" in int_ops) else None

    freqs = np.asarray(params["freqs"], dtype=float)
    budget = op_norm_margin * float(n_qubits) * OMEGA_MAX

    def _fourier(t_arr: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.zeros_like(t_arr)
        for k in range(len(freqs)):
            out += a[k] * np.cos(freqs[k] * t_arr) + b[k] * np.sin(freqs[k] * t_arr)
        return out

    def raw_fn(t: np.ndarray, T: float) -> dict[str, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, T)
        ch: dict[str, np.ndarray] = {}

        if drive_mode == "sxy":
            arg = params["omega_d"] * t_arr + 0.5 * params.get("chirp", 0.0) * (t_arr - 0.5 * T) ** 2 + params["phase"]
            rx = (params["cx"] * np.cos(arg) + _fourier(t_arr, params["ax"], params["bx"])) * env
            ry = (params["cy"] * np.sin(arg) + _fourier(t_arr, params["ay"], params["by"])) * env
            norm_r = np.sqrt(rx ** 2 + ry ** 2)
            sc_r = np.where(norm_r > 1e-12, OMEGA_MAX * np.tanh(norm_r) / np.maximum(norm_r, 1e-12), OMEGA_MAX)
            ch["sx"] = sc_r * rx
            ch["sy"] = sc_r * ry
        elif drive_mode == "sublattice_sxy":
            arg_a = params["omega_A"] * t_arr + params["phase_A"]
            arg_b = params["omega_B"] * t_arr + params["phase_B"]
            rxa = (params["c_A"] * np.cos(arg_a) + _fourier(t_arr, params["ax_A"], params["bx_A"])) * env
            rya = (params["c_Ay"] * np.sin(arg_a) + _fourier(t_arr, params["ay_A"], params["by_A"])) * env
            na = np.sqrt(rxa ** 2 + rya ** 2)
            sca = np.where(na > 1e-12, OMEGA_MAX * np.tanh(na) / np.maximum(na, 1e-12), OMEGA_MAX)
            ch["sx_A"] = sca * rxa
            ch["sy_A"] = sca * rya

            rxb = (params["c_B"] * np.cos(arg_b) + _fourier(t_arr, params["ax_B"], params["bx_B"])) * env
            ryb = (params["c_By"] * np.sin(arg_b) + _fourier(t_arr, params["ay_B"], params["by_B"])) * env
            nb = np.sqrt(rxb ** 2 + ryb ** 2)
            scb = np.where(nb > 1e-12, OMEGA_MAX * np.tanh(nb) / np.maximum(nb, 1e-12), OMEGA_MAX)
            ch["sx_B"] = scb * rxb
            ch["sy_B"] = scb * ryb

        if dynamic_J and model in ("ising_zz", "xxz", "ising_xx"):
            ch["int"] = env * np.tanh(params["c_int"] + _fourier(t_arr, params["a_int"], params["b_int"]))
        elif model == "pair_xy":
            arg_p = params["omega_p"] * t_arr + 0.5 * params.get("chirp_p", 0.0) * (t_arr - 0.5 * T) ** 2 + params["phase_p"]
            px = (params["c_px"] * np.cos(arg_p) + _fourier(t_arr, params["apx"], params["bpx"])) * env
            py = (params["c_py"] * np.sin(arg_p) + _fourier(t_arr, params["apy"], params["bpy"])) * env
            norm_p = np.sqrt(px ** 2 + py ** 2)
            sc_p = np.where(norm_p > 1e-12, OMEGA_MAX * np.tanh(norm_p) / np.maximum(norm_p, 1e-12), OMEGA_MAX)
            ch["pair_x"] = sc_p * px
            ch["pair_y"] = sc_p * py

        return ch

    def projected_fn(t: np.ndarray, T: float) -> dict[str, np.ndarray]:
        ch = raw_fn(t, T)
        max_n = compute_max_v_op_norm(v_ops, ch, static_op=static_op, sample_indices=None)
        if max_n > budget:
            # Rescale only time-dependent channels so total op-norm fits strictly inside budget
            if static_op is not None:
                s_norm = compute_max_v_op_norm(v_ops, {}, static_op=static_op)
                avail = max(1e-6, budget - s_norm)
                dyn_norm = compute_max_v_op_norm(v_ops, ch, static_op=None, sample_indices=None)
                alpha = min(1.0, avail / max(dyn_norm, 1e-12))
            else:
                alpha = budget / max(max_n, 1e-12)
            ch = {k: alpha * v for k, v in ch.items()}
            if static_op is not None:
                full_n = compute_max_v_op_norm(v_ops, ch, static_op=static_op, sample_indices=None)
                if full_n > budget:
                    ch = {k: (budget / max(full_n, 1e-12)) * 0.99 * v for k, v in ch.items()}
        return ch

    return projected_fn


def run_cma_powell(
    obj: Callable[[np.ndarray], float],
    x0: np.ndarray,
    bounds: list[tuple[float, float]],
    *,
    sigma0: float = 0.22,
    maxfevals: int = 800,
    seed: int = 42,
    powell_maxfev: int = 350,
) -> tuple[np.ndarray, float]:
    """Bounded CMA-ES in [0,1]^d + bounded Powell polish."""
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
    x0_arr = np.clip(np.asarray(x0, dtype=float), lo, hi)
    x0_val = float(obj(x0_arr))
    if x0_val < best_val:
        best_x = x0_arr
        best_val = x0_val
    if powell_maxfev > 0:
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


def channel_penalty(u_channels: dict[str, np.ndarray], t_charge: np.ndarray) -> float:
    """Smooth penalty keeping slew <= SLEW_MAX and bandwidth leakage < 0.01."""
    cm = compute_channel_dict_metrics(u_channels, t_charge)
    pen = 0.0
    if cm["max_slew"] > SLEW_MAX - 0.2:
        ex = cm["max_slew"] - (SLEW_MAX - 0.2)
        pen += 0.35 * ex ** 2 + 0.1 * ex
    if cm["max_bw_leak"] > 0.0055:
        pen += 100.0 * (cm["max_bw_leak"] - 0.0055)
    if cm["max_bw_leak"] > 0.0085:
        pen += 2.0
    if cm["max_boundary"] > 1e-3:
        pen += 50.0 * (cm["max_boundary"] - 1e-3)
    return float(pen)


def validate_and_record_r2(
    *,
    exp_id: str,
    track: str,
    channel_fn: Callable[[np.ndarray, float], dict[str, np.ndarray]],
    T_charge: float,
    n_qubits: int,
    noise_mode: str,
    model: str,
    topology: str,
    Delta: float = 1.0,
    drive_mode: str = "sxy",
    dynamic_J: bool = True,
    static_int_amp: float = 0.0,
    baseline_P_avg: float | None = None,
    baseline_W_hold: float | None = None,
    notes: str = "",
    params_dict: dict[str, Any],
    save_npz: bool = True,
) -> dict[str, Any]:
    """Run full-resolution Round 2 simulation, validate strictly, save .npz and experiments_round2.csv."""
    n_charge = max(160, int(round(45.0 * T_charge)))
    n_hold = 60
    sim = simulate_round2(
        channel_fn,
        float(T_charge),
        n_qubits=n_qubits,
        noise_mode=noise_mode,
        model=model,
        topology=topology,
        Delta=Delta,
        drive_mode=drive_mode,
        dynamic_J=dynamic_J,
        static_int_amp=static_int_amp,
        n_charge=n_charge,
        n_hold=n_hold,
        compute_entanglement=True,
        store_states=True,
    )
    passed, rep = validate_round2(sim, check_op_norm=True, check_convergence=True, check_bandwidth=True)

    if not passed and any("Step convergence" in f for f in rep["failures"]):
        n_charge = int(round(1.6 * n_charge))
        sim = simulate_round2(
            channel_fn,
            float(T_charge),
            n_qubits=n_qubits,
            noise_mode=noise_mode,
            model=model,
            topology=topology,
            Delta=Delta,
            drive_mode=drive_mode,
            dynamic_J=dynamic_J,
            static_int_amp=static_int_amp,
            n_charge=n_charge,
            n_hold=90,
            compute_entanglement=True,
            store_states=True,
        )
        passed, rep = validate_round2(sim, check_op_norm=True, check_convergence=True, check_bandwidth=True)

    m = sim["metrics"]
    gamma_p = float(m["P_avg"] / baseline_P_avg) if (baseline_P_avg and baseline_P_avg > 1e-12) else 1.0
    gamma_w = float(m["W_hold"] / baseline_W_hold) if (baseline_W_hold and baseline_W_hold > 1e-12) else 1.0

    print(
        f"[{exp_id}] N={n_qubits} {noise_mode} {model}/{topology} | passed={passed} | "
        f"T={T_charge:.4f} W_end={m['W_end']:.4f} (incoh={m['W_incoh_end']:.3f}, coh={m['W_coh_end']:.3f}) "
        f"W_hold={m['W_hold']:.4f} ret={m['retention']:.4f} P_avg={m['P_avg']:.4f} P_peak={m['P_peak']:.4f} | "
        f"Gamma_P={gamma_p:.4f} Gamma_W={gamma_w:.4f} max_EN={m['max_log_neg']:.3f} "
        f"comm={m['max_comm_norm']:.3f} dark={m['dark_rate_end']:.3f} | "
        f"||V||={m['max_V_op_norm']:.4f}/{m['op_norm_budget']:.1f} slew={rep['max_slew']:.2f} "
        f"bw={rep['max_bw_leak']:.5f} conv={rep['step_conv_err']:.5f}"
    )
    if not passed:
        raise RuntimeError(f"Round 2 experiment {exp_id} failed validation: {rep['failures']}")

    if save_npz:
        save_trajectory_r2_npz(os.path.join(RESULTS_R2_DIR, f"{exp_id}.npz"), sim)

    row = {
        "exp_id": exp_id,
        "track": track,
        "N": int(n_qubits),
        "noise_mode": noise_mode,
        "model": model,
        "topology": topology,
        "dynamic_J": bool(dynamic_J),
        "T_charge": round(float(T_charge), 6),
        "tau_hold": TAU_HOLD,
        "W_end": round(m["W_end"], 6),
        "W_max": round(m["W_max"], 6),
        "W_hold": round(m["W_hold"], 6),
        "W_incoh_end": round(m["W_incoh_end"], 6),
        "W_coh_end": round(m["W_coh_end"], 6),
        "W_incoh_hold": round(m["W_incoh_hold"], 6),
        "W_coh_hold": round(m["W_coh_hold"], 6),
        "retention": round(m["retention"], 6),
        "P_avg": round(m["P_avg"], 6),
        "P_peak": round(m["P_peak"], 6),
        "Gamma_P": round(gamma_p, 6),
        "Gamma_W": round(gamma_w, 6),
        "max_log_neg": round(m["max_log_neg"], 6),
        "end_log_neg": round(m["end_log_neg"], 6),
        "hold_log_neg": round(m["hold_log_neg"], 6),
        "max_comm_norm": round(m["max_comm_norm"], 6),
        "dark_rate_end": round(m["dark_rate_end"], 6),
        "max_V_op_norm": round(m["max_V_op_norm"], 6),
        "op_norm_budget": round(m["op_norm_budget"], 6),
        "score": round(m["score"], 6),
        "validated": True,
        "max_trace_err": f"{rep['max_trace_err']:.3e}",
        "min_eigval": f"{rep['min_eigval']:.3e}",
        "max_slew": round(rep["max_slew"], 6),
        "step_conv_err": f"{rep['step_conv_err']:.5f}",
        "notes": notes,
        "params_json": json.dumps(params_dict),
    }
    save_experiment_r2(CSV_R2_PATH, row)
    return row
