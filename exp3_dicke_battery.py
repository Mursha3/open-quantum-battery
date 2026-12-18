"""
Round 3 — Experiment 3: Breaking the alpha <= 1 Ceiling with an Open Dicke / Tavis-Cummings
Cavity-Coupled Quantum Battery (N = 2..6).

Physical setup:
  - omega_0 = omega_c = 2.0, g_0 = 0.5, kappa = 0.05, gamma_1 = 0.06, gamma_phi = 0.18
  - Initial state: empty qubits |g>^N + cavity Fock |n_ph = N> (exactly 1 photon per qubit!)
  - Passive holding after cavity decoupling (ptrace): tau_hold = 2.0

Regimes compared:
  1. Parallel independent JC pairs (N x |g, 1>, g_0 = 0.5): alpha = 1.000 exact
  2. Collective Tavis-Cummings (g_eff = g_0 = 0.5, fixed shared cavity), N=2..6 (exact Dicke basis)
  3. Collective Full Dicke (g_eff = g_0 = 0.5, counter-rotating terms), N=2..6 (Fock-converged!)
  4. Kac-normalized Collective TC (g_eff = g_0 / sqrt(N)), N=2..6
  5. Full-2^N Local Qubit Noise verification for N=2, 3, 4 (both g_0 and Kac g_0 / sqrt(N))
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from r2_utils import channel_penalty, run_cma_powell
from sim import DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, OMEGA_0, TAU_HOLD, crab_envelope
from sim_r3 import save_experiment_r3, simulate_dicke_battery
from validator import validate_dicke_simulation

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R3_PATH = os.path.join(PROJECT_DIR, "experiments_round3.csv")
RESULTS_R3_DIR = os.path.join(PROJECT_DIR, "results_r3")
OUT_JSON = os.path.join(RESULTS_R3_DIR, "exp3_dicke.json")

G0 = 0.5
KAPPA = 0.05
MAX_DETUNING = 2.5


def make_detuning_crab_fn(
    c0: float, freqs: np.ndarray, a: np.ndarray, b: np.ndarray
) -> Callable[[np.ndarray, float], np.ndarray]:
    def fn(t: np.ndarray, T: float) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, T)
        raw = np.full_like(t_arr, c0)
        for k in range(len(freqs)):
            raw += a[k] * np.cos(freqs[k] * t_arr) + b[k] * np.sin(freqs[k] * t_arr)
        return MAX_DETUNING * np.tanh(env * raw)

    return fn


def optimize_cavity_detuning(
    *,
    n_qubits: int,
    n_fock: int,
    model: str,
    g_eff: float,
    basis_mode: str,
    qubit_noise: str,
    seed: int,
    T_bounds: tuple[float, float],
    maxfevals: int = 240,
    powell_maxfev: int = 60,
) -> tuple[float, dict[str, Any], float]:
    """Optimize (T_charge, cavity detuning CRAB) and also compare with static delta_c = 0."""
    # First find optimal static resonant T_charge (delta_c = 0) via 1D grid + refinement
    t_grid = np.linspace(T_bounds[0], T_bounds[1], 22)
    best_t_stat = float(t_grid[0])
    best_sc_stat = -1.0
    for tg in t_grid:
        s = simulate_dicke_battery(
            None, float(tg), n_qubits=n_qubits, n_fock=n_fock, model=model, g_eff=g_eff,
            kappa=KAPPA, gamma_1=DEFAULT_GAMMA_1, gamma_phi=DEFAULT_GAMMA_PHI,
            tau_hold=TAU_HOLD, basis_mode=basis_mode, qubit_noise=qubit_noise,
            n_charge=70, n_hold=20, rtol=1e-5, atol=1e-7, store_states=False,
        )
        if s["metrics"]["score"] > best_sc_stat:
            best_sc_stat = float(s["metrics"]["score"])
            best_t_stat = float(tg)

    res_t = minimize(
        lambda x: -simulate_dicke_battery(
            None, float(np.clip(x[0], T_bounds[0], T_bounds[1])),
            n_qubits=n_qubits, n_fock=n_fock, model=model, g_eff=g_eff,
            kappa=KAPPA, gamma_1=DEFAULT_GAMMA_1, gamma_phi=DEFAULT_GAMMA_PHI,
            tau_hold=TAU_HOLD, basis_mode=basis_mode, qubit_noise=qubit_noise,
            n_charge=80, n_hold=25, rtol=1e-5, atol=1e-7, store_states=False,
        )["metrics"]["score"],
        np.array([best_t_stat]),
        method="Nelder-Mead",
        options={"maxfev": 25},
    )
    T_stat = float(np.clip(res_t.x[0], T_bounds[0], T_bounds[1]))

    # Now optimize smooth CRAB detuning delta_c(t) + T_charge starting from T_stat
    rng = np.random.default_rng(seed)
    K = 2
    freqs = np.sort(rng.uniform(0.6, 3.2, size=K))
    bounds = [T_bounds, (-1.2, 1.2)] + [(-1.0, 1.0)] * (2 * K)
    x0 = np.array([T_stat, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

    def unpack(x: np.ndarray):
        return float(x[0]), float(x[1]), x[2 : 2 + K], x[2 + K : 2 + 2 * K]

    def obj(x: np.ndarray) -> float:
        T, c0, a, b = unpack(x)
        fn = make_detuning_crab_fn(c0, freqs, a, b)
        t_val = np.linspace(0.0, T, max(120, int(round(50.0 * T))))
        pen = channel_penalty({"delta_c": fn(t_val, T)}, t_val)
        if pen > 1.0:
            return float(pen)
        s = simulate_dicke_battery(
            fn, T, n_qubits=n_qubits, n_fock=n_fock, model=model, g_eff=g_eff,
            kappa=KAPPA, gamma_1=DEFAULT_GAMMA_1, gamma_phi=DEFAULT_GAMMA_PHI,
            tau_hold=TAU_HOLD, basis_mode=basis_mode, qubit_noise=qubit_noise,
            n_charge=80, n_hold=25, rtol=1e-5, atol=1e-7, store_states=False,
        )
        return float(-(s["metrics"]["score"] - pen))

    bx, _ = run_cma_powell(obj, x0, bounds, sigma0=0.18, maxfevals=maxfevals, seed=seed, powell_maxfev=powell_maxfev)
    T_b, c0_b, a_b, b_b = unpack(bx)
    params = {"T_charge": T_b, "T_static_opt": T_stat, "c0": c0_b, "freqs": freqs.tolist(), "a": a_b.tolist(), "b": b_b.tolist()}
    return T_b, params, T_stat


def validate_with_adaptive_fock(
    *,
    exp_id: str,
    regime: str,
    model: str,
    n_qubits: int,
    n_fock_init: int,
    g_eff: float,
    basis_mode: str,
    qubit_noise: str,
    det_fn: Callable[[np.ndarray, float], np.ndarray] | None,
    T_charge: float,
    par_P_avg: float,
    par_W_hold: float,
    params: dict[str, Any],
    notes: str,
) -> dict[str, Any]:
    """Run full-resolution Dicke sim, auto-raising n_fock if needed until Fock & step convergence pass."""
    n_fock = int(n_fock_init)
    n_charge = max(120, int(round(60.0 * T_charge)))
    n_hold = 50
    for attempt in range(4):
        sim = simulate_dicke_battery(
            det_fn, T_charge, n_qubits=n_qubits, n_fock=n_fock, model=model, g_eff=g_eff,
            kappa=KAPPA, gamma_1=DEFAULT_GAMMA_1, gamma_phi=DEFAULT_GAMMA_PHI,
            tau_hold=TAU_HOLD, basis_mode=basis_mode, qubit_noise=qubit_noise,
            n_charge=n_charge, n_hold=n_hold, rtol=1e-6, atol=1e-8, store_states=True,
        )
        passed, rep = validate_dicke_simulation(
            sim, max_detuning=MAX_DETUNING, check_fock_convergence=True, check_step_convergence=True
        )
        if passed:
            break
        if any("Fock" in f for f in rep["failures"]):
            n_fock += 4
            print(f"  [{exp_id}] Increasing n_fock -> {n_fock} after Fock check: {rep['failures']}")
        elif any("Step convergence" in f for f in rep["failures"]):
            n_charge = int(round(1.6 * n_charge))
            print(f"  [{exp_id}] Increasing n_charge -> {n_charge} after step check.")
        else:
            raise RuntimeError(f"Exp 3 {exp_id} failed non-convergence validation: {rep['failures']}")
    else:
        raise RuntimeError(f"Exp 3 {exp_id} failed validation after retries: {rep['failures']}")

    m = sim["metrics"]
    gp = m["P_avg"] / par_P_avg if par_P_avg > 1e-12 else 1.0
    gw = m["W_hold"] / par_W_hold if par_W_hold > 1e-12 else 1.0
    print(
        f"  [{exp_id}] N={n_qubits} Nf={n_fock} g={g_eff:.3f} | T={T_charge:.4f} "
        f"W_end={m['W_end']:.4f} W_hold={m['W_hold']:.4f} ret={m['retention']:.3f} "
        f"P_avg={m['P_avg']:.4f} P_pk={m['P_peak']:.4f} | Gamma_P={gp:.4f} Gamma_W={gw:.4f} "
        f"S(rhoB)={m['ent_cav_bat']:.3f} tail={rep['fock_tail_pop']:.1e} "
        f"fock_err={rep['fock_conv_err']:.5f} step_err={rep['step_conv_err']:.5f}"
    )

    row = {
        "exp_id": exp_id,
        "exp_group": "exp3_dicke",
        "N": n_qubits,
        "regime": regime,
        "model": f"{model}_{basis_mode}_{qubit_noise}",
        "param_x": n_qubits,
        "param_y": round(g_eff, 6),
        "T_charge": round(T_charge, 6),
        "tau_hold": TAU_HOLD,
        "W_end": round(m["W_end"], 6),
        "W_max": round(m["W_max"], 6),
        "W_hold": round(m["W_hold"], 6),
        "retention": round(m["retention"], 6),
        "P_avg": round(m["P_avg"], 6),
        "P_peak": round(m["P_peak"], 6),
        "Gamma_P": round(gp, 6),
        "Gamma_W": round(gw, 6),
        "W_hold_mean": round(m["W_hold"], 6),
        "W_hold_std": 0.0,
        "W_hold_min": round(m["W_hold"], 6),
        "E_injected_hold": 0.0,
        "ctrl_fluence_hold": 0.0,
        "ctrl_rf_cost": 0.0,
        "ent_metric": round(m["ent_cav_bat"], 6),
        "N_fock": n_fock,
        "fock_tail_pop": f"{rep['fock_tail_pop']:.3e}",
        "fock_conv_err": f"{rep['fock_conv_err']:.5f}",
        "step_conv_err": f"{rep['step_conv_err']:.5f}",
        "max_V_op_norm": round(g_eff, 6),
        "op_norm_budget": round(G0, 6),
        "validated": True,
        "notes": notes,
        "params_json": json.dumps(params),
    }
    save_experiment_r3(CSV_R3_PATH, row)
    return {
        "exp_id": exp_id,
        "N": n_qubits,
        "n_fock": n_fock,
        "T_charge": T_charge,
        "W_end": m["W_end"],
        "W_hold": m["W_hold"],
        "retention": m["retention"],
        "P_avg": m["P_avg"],
        "P_peak": m["P_peak"],
        "Gamma_P": gp,
        "Gamma_W": gw,
        "ent_cav_bat": m["ent_cav_bat"],
        "fock_tail_pop": float(rep["fock_tail_pop"]),
        "fock_conv_err": float(rep["fock_conv_err"]),
        "step_conv_err": float(rep["step_conv_err"]),
    }


def fit_power_law(Ns: list[int], vals: list[float]) -> dict[str, float]:
    lx = np.log(np.asarray(Ns, dtype=float))
    ly = np.log(np.asarray(vals, dtype=float))
    if len(Ns) >= 3:
        coeff, cov = np.polyfit(lx, ly, 1, cov=True)
        alpha = float(coeff[0])
        err = float(np.sqrt(max(0.0, cov[0, 0])))
    else:
        coeff = np.polyfit(lx, ly, 1)
        alpha, err = float(coeff[0]), 0.0
    return {"alpha": alpha, "alpha_err": err, "prefactor": float(np.exp(coeff[1]))}


def run_exp3() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R3_DIR, exist_ok=True)

    # 1. Parallel independent JC unit (N=1, |g, 1>, g_0 = 0.5)
    print("=== Exp 3: Parallel JC baseline (N=1 -> scaled to N=2..6) ===")
    T1, p1, _ = optimize_cavity_detuning(
        n_qubits=1, n_fock=5, model="tavis_cummings", g_eff=G0,
        basis_mode="dicke", qubit_noise="collective", seed=7001, T_bounds=(1.2, 4.0),
        maxfevals=250, powell_maxfev=80,
    )
    fn1 = make_detuning_crab_fn(p1["c0"], np.array(p1["freqs"]), np.array(p1["a"]), np.array(p1["b"]))
    r1 = validate_with_adaptive_fock(
        exp_id="E3_par_jc_N1", regime="parallel_jc", model="tavis_cummings",
        n_qubits=1, n_fock_init=5, g_eff=G0, basis_mode="dicke", qubit_noise="collective",
        det_fn=fn1, T_charge=T1, par_P_avg=1.0, par_W_hold=1.0, params=p1,
        notes="Jednostka bazowa N=1 (1 kubit + 1 rezonator, |g,1>, g_0=0.5).",
    )
    P1_avg = r1["P_avg"]
    P1_peak = r1["P_peak"]
    W1_hold = r1["W_hold"]
    W1_end = r1["W_end"]

    out: dict[str, Any] = {
        "params": {"omega_0": OMEGA_0, "g_0": G0, "kappa": KAPPA, "gamma_1": DEFAULT_GAMMA_1, "gamma_phi": DEFAULT_GAMMA_PHI},
        "parallel_N1": r1,
        "regimes": {
            "parallel_jc": {},
            "tc_g0_static": {},
            "tc_g0_opt": {},
            "dicke_g0_opt": {},
            "tc_kac_opt": {},
            "tc_g0_local": {},
            "tc_kac_local": {},
        },
    }
    for N in (2, 3, 4, 5, 6):
        out["regimes"]["parallel_jc"][str(N)] = {
            "N": N, "P_avg": N * P1_avg, "P_peak": N * P1_peak,
            "W_end": N * W1_end, "W_hold": N * W1_hold, "retention": r1["retention"],
            "Gamma_P": 1.0, "Gamma_W": 1.0, "ent_cav_bat": N * r1["ent_cav_bat"],
        }

    # 2. Collective Tavis-Cummings (g_eff = g_0 = 0.5), N = 2..6
    print("\n=== Exp 3: Collective Tavis-Cummings (g_eff = g_0 = 0.5, N=2..6) ===")
    for N in (2, 3, 4, 5, 6):
        nf = N + 4
        t_lo = max(0.35, 0.8 / np.sqrt(N))
        t_hi = max(1.8, 3.6 / np.sqrt(N))
        T_b, p_b, T_stat = optimize_cavity_detuning(
            n_qubits=N, n_fock=nf, model="tavis_cummings", g_eff=G0,
            basis_mode="dicke", qubit_noise="collective", seed=7100 + N,
            T_bounds=(t_lo, t_hi), maxfevals=220, powell_maxfev=60,
        )
        # Validate static resonant delta_c=0
        r_st = validate_with_adaptive_fock(
            exp_id=f"E3_tc_g0_stat_N{N}", regime="tc_g0_static", model="tavis_cummings",
            n_qubits=N, n_fock_init=nf, g_eff=G0, basis_mode="dicke", qubit_noise="collective",
            det_fn=None, T_charge=T_stat, par_P_avg=N * P1_avg, par_W_hold=N * W1_hold,
            params={"T_charge": T_stat, "delta_c": 0.0},
            notes=f"Kolektywny Tavis-Cummings bez modulacji (g=g0=0.5, N={N}).",
        )
        out["regimes"]["tc_g0_static"][str(N)] = r_st

        # Validate CRAB detuning optimized
        fn_b = make_detuning_crab_fn(p_b["c0"], np.array(p_b["freqs"]), np.array(p_b["a"]), np.array(p_b["b"]))
        r_opt = validate_with_adaptive_fock(
            exp_id=f"E3_tc_g0_opt_N{N}", regime="tc_g0_opt", model="tavis_cummings",
            n_qubits=N, n_fock_init=nf, g_eff=G0, basis_mode="dicke", qubit_noise="collective",
            det_fn=fn_b, T_charge=T_b, par_P_avg=N * P1_avg, par_W_hold=N * W1_hold,
            params=p_b, notes=f"Kolektywny Tavis-Cummings + optymalne delta_c(t) (g=g0=0.5, N={N}).",
        )
        out["regimes"]["tc_g0_opt"][str(N)] = r_opt

    # 3. Collective Full Dicke (counter-rotating terms, g_eff = g_0 = 0.5), N = 2..6
    print("\n=== Exp 3: Collective Full Dicke (counter-rotating, g_eff = g_0 = 0.5, N=2..6) ===")
    for N in (2, 3, 4, 5, 6):
        nf = 2 * N + 10
        t_lo = max(0.35, 0.8 / np.sqrt(N))
        t_hi = max(1.8, 3.6 / np.sqrt(N))
        T_b, p_b, _ = optimize_cavity_detuning(
            n_qubits=N, n_fock=nf, model="dicke", g_eff=G0,
            basis_mode="dicke", qubit_noise="collective", seed=7200 + N,
            T_bounds=(t_lo, t_hi), maxfevals=180 if N <= 5 else 140, powell_maxfev=50,
        )
        fn_b = make_detuning_crab_fn(p_b["c0"], np.array(p_b["freqs"]), np.array(p_b["a"]), np.array(p_b["b"]))
        r_d = validate_with_adaptive_fock(
            exp_id=f"E3_dicke_g0_opt_N{N}", regime="dicke_g0_opt", model="dicke",
            n_qubits=N, n_fock_init=nf, g_eff=G0, basis_mode="dicke", qubit_noise="collective",
            det_fn=fn_b, T_charge=T_b, par_P_avg=N * P1_avg, par_W_hold=N * W1_hold,
            params=p_b, notes=f"Pełny model Dickego (człony przeciwbieżne, g=g0=0.5, N={N}).",
        )
        out["regimes"]["dicke_g0_opt"][str(N)] = r_d

    # 4. Kac-Normalized Collective TC (g_eff = g_0 / sqrt(N)), N = 2..6
    print("\n=== Exp 3: Kac-Normalized Collective TC (g_eff = g_0 / sqrt(N), N=2..6) ===")
    for N in (2, 3, 4, 5, 6):
        g_kac = G0 / np.sqrt(float(N))
        nf = N + 4
        T_b, p_b, _ = optimize_cavity_detuning(
            n_qubits=N, n_fock=nf, model="tavis_cummings", g_eff=g_kac,
            basis_mode="dicke", qubit_noise="collective", seed=7300 + N,
            T_bounds=(1.0, 3.6), maxfevals=220, powell_maxfev=60,
        )
        fn_b = make_detuning_crab_fn(p_b["c0"], np.array(p_b["freqs"]), np.array(p_b["a"]), np.array(p_b["b"]))
        r_k = validate_with_adaptive_fock(
            exp_id=f"E3_tc_kac_opt_N{N}", regime="tc_kac_opt", model="tavis_cummings",
            n_qubits=N, n_fock_init=nf, g_eff=g_kac, basis_mode="dicke", qubit_noise="collective",
            det_fn=fn_b, T_charge=T_b, par_P_avg=N * P1_avg, par_W_hold=N * W1_hold,
            params=p_b, notes=f"Kac-znormalizowany Tavis-Cummings (g=g0/sqrt(N), N={N}).",
        )
        out["regimes"]["tc_kac_opt"][str(N)] = r_k

    # 5. Full-2^N Local Qubit Noise Verification at N = 2, 3, 4 (TC g0 & Kac)
    print("\n=== Exp 3: Full-2^N Local Qubit Noise Verification (N=2, 3, 4) ===")
    for N in (2, 3, 4):
        nf = N + 3
        for reg_name, g_val, tb, sd in [
            ("tc_g0_local", G0, (max(0.4, 0.8 / np.sqrt(N)), 3.2 / np.sqrt(N)), 7400 + N),
            ("tc_kac_local", G0 / np.sqrt(float(N)), (1.0, 3.5), 7500 + N),
        ]:
            T_b, p_b, _ = optimize_cavity_detuning(
                n_qubits=N, n_fock=nf, model="tavis_cummings", g_eff=g_val,
                basis_mode="full", qubit_noise="local", seed=sd,
                T_bounds=tb, maxfevals=140 if N <= 3 else 100, powell_maxfev=40,
            )
            fn_b = make_detuning_crab_fn(p_b["c0"], np.array(p_b["freqs"]), np.array(p_b["a"]), np.array(p_b["b"]))
            r_loc = validate_with_adaptive_fock(
                exp_id=f"E3_{reg_name}_N{N}", regime=reg_name, model="tavis_cummings",
                n_qubits=N, n_fock_init=nf, g_eff=g_val, basis_mode="full", qubit_noise="local",
                det_fn=fn_b, T_charge=T_b, par_P_avg=N * P1_avg, par_W_hold=N * W1_hold,
                params=p_b, notes=f"Pełna przestrzeń 2^N z szumem lokalnym ({reg_name}, N={N}).",
            )
            out["regimes"][reg_name][str(N)] = r_loc

    # 6. Fock-dimension convergence sweep for N=6 Full Dicke (Panel D)
    print("\n=== Exp 3: Fock truncation convergence sweep at N=6 Full Dicke ===")
    r_d6 = out["regimes"]["dicke_g0_opt"]["6"]
    T_d6 = float(r_d6["T_charge"])
    # Reference at n_fock = r_d6["n_fock"] + 4
    ref_nf = int(r_d6["n_fock"]) + 4
    s_ref = simulate_dicke_battery(
        None, T_d6, n_qubits=6, n_fock=ref_nf, model="dicke", g_eff=G0,
        kappa=KAPPA, gamma_1=DEFAULT_GAMMA_1, gamma_phi=DEFAULT_GAMMA_PHI,
        tau_hold=TAU_HOLD, basis_mode="dicke", qubit_noise="collective",
        n_charge=120, n_hold=50, store_states=False,
    )
    W_ref = s_ref["metrics"]["W_end"]
    fock_sweep = []
    for nf_test in range(7, ref_nf, 2):
        s_t = simulate_dicke_battery(
            None, T_d6, n_qubits=6, n_fock=nf_test, model="dicke", g_eff=G0,
            kappa=KAPPA, gamma_1=DEFAULT_GAMMA_1, gamma_phi=DEFAULT_GAMMA_PHI,
            tau_hold=TAU_HOLD, basis_mode="dicke", qubit_noise="collective",
            n_charge=120, n_hold=50, store_states=False,
        )
        rel_err = abs(s_t["metrics"]["W_end"] - W_ref) / max(abs(W_ref), 1e-6)
        fock_sweep.append({
            "n_fock": nf_test,
            "W_end": s_t["metrics"]["W_end"],
            "rel_err": float(rel_err),
            "tail_pop": float(s_t["metrics"]["fock_tail_pop"]),
        })
        print(f"  [Fock sweep N=6 Dicke] Nf={nf_test:2d}: W_end={s_t['metrics']['W_end']:.4f}, rel_err={rel_err:.5f}, tail={s_t['metrics']['fock_tail_pop']:.2e}")
    out["fock_sweep_N6"] = fock_sweep

    # 7. Power-law fits with uncertainty
    fits = {}
    for reg_key, ns in [
        ("parallel_jc", [2, 3, 4, 5, 6]),
        ("tc_g0_static", [2, 3, 4, 5, 6]),
        ("tc_g0_opt", [2, 3, 4, 5, 6]),
        ("dicke_g0_opt", [2, 3, 4, 5, 6]),
        ("tc_kac_opt", [2, 3, 4, 5, 6]),
        ("tc_g0_local", [2, 3, 4]),
        ("tc_kac_local", [2, 3, 4]),
    ]:
        p_avgs = [out["regimes"][reg_key][str(n)]["P_avg"] for n in ns]
        p_pks = [out["regimes"][reg_key][str(n)]["P_peak"] for n in ns]
        f_avg = fit_power_law(ns, p_avgs)
        f_pk = fit_power_law(ns, p_pks)
        fits[reg_key] = {"avg": f_avg, "peak": f_pk}
        print(
            f"Power-law fit [{reg_key:13s}]: alpha_avg = {f_avg['alpha']:.4f} ± {f_avg['alpha_err']:.4f} | "
            f"alpha_peak = {f_pk['alpha']:.4f} ± {f_pk['alpha_err']:.4f}"
        )
    out["fits"] = fits

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nExp 3 finished in {time.perf_counter() - t0:.2f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_exp3()
