"""
Round 3 — Experiment 1: Disorder vs Dissipation Phase Diagram (N=4).

Sweeps:
  - Coupling disorder delta_J in [0%, 2%, 5%, 8%, 12%, 15%]
  - Energy relaxation gamma_1 in [0.01, 0.03, 0.06, 0.12] (with gamma_phi = 3 * gamma_1)
  - Fixed hardware imperfections: detunings +/-5% omega_0, drive amplitude +/-5%

Optimizes robust J=0 (sxy) and robust interacting A5_pair_xy (all-to-all + sxy) on a
10-member common-random-number ensemble, validates every nominal protocol strictly via
validate_round2, and benchmarks on an independent 25-member test ensemble.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

from r2_utils import (
    CSV_R2_PATH,
    channel_penalty,
    load_baselines_r2,
    make_interacting_channel_fn,
    make_sxy_crab_channels,
    run_cma_powell,
)
from sim import OMEGA_0, TAU_HOLD, load_experiments_r2, simulate_round2
from sim_r3 import (
    eval_precomputed_ensemble,
    init_experiments_r3_csv,
    precompute_disorder_ensemble,
    save_experiment_r3,
)
from validator import validate_round2

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R3_PATH = os.path.join(PROJECT_DIR, "experiments_round3.csv")
RESULTS_R3_DIR = os.path.join(PROJECT_DIR, "results_r3")
OUT_JSON = os.path.join(RESULTS_R3_DIR, "exp1_phase_diagram.json")

DELTA_J_GRID = [0.00, 0.02, 0.05, 0.08, 0.12, 0.15]
GAMMA1_GRID = [0.01, 0.03, 0.06, 0.12]


def make_unit_draws(seed: int, count: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        out.append({
            "u_det": rng.uniform(-1.0, 1.0, size=4).tolist(),
            "u_amp": float(rng.uniform(-1.0, 1.0)),
            "u_bond": rng.uniform(-1.0, 1.0, size=6).tolist(),
        })
    return out


def instantiate_ensemble(unit_draws: list[dict[str, Any]], delta_J: float) -> list[dict[str, Any]]:
    out = []
    for d in unit_draws:
        out.append({
            "detunings": [0.05 * OMEGA_0 * float(v) for v in d["u_det"]],
            "amp_scale": 1.0 + 0.05 * float(d["u_amp"]),
            "bond_scales": [1.0 + float(delta_J) * float(v) for v in d["u_bond"]],
        })
    return out


def optimize_robust_j0_for_gamma(
    pre_train: list[dict[str, Any]],
    seed_params: dict[str, Any],
    gamma_1: float,
    seed: int,
) -> tuple[float, dict[str, Any]]:
    gamma_phi = 3.0 * gamma_1
    freqs = np.array(seed_params["freqs"], dtype=float)
    K = len(freqs)
    bounds = (
        [(1.4, 3.4), (1.4, 2.6), (-np.pi, np.pi), (-1.8, 1.8), (0.6, 3.8), (0.6, 3.8)]
        + [(-1.8, 1.8)] * (4 * K)
    )
    x0 = np.array(
        [
            seed_params["T_charge"], seed_params["omega_d"], seed_params["phase"],
            seed_params["chirp"], seed_params["cx"], seed_params["cy"],
            *seed_params["ax"], *seed_params["bx"], *seed_params["ay"], *seed_params["by"],
        ],
        dtype=float,
    )

    def unpack(x: np.ndarray):
        T, wd, ph, ch, cx, cy = x[:6]
        ax, bx = x[6 : 6 + K], x[6 + K : 6 + 2 * K]
        ay, by = x[6 + 2 * K : 6 + 3 * K], x[6 + 3 * K : 6 + 4 * K]
        return float(T), float(wd), float(ph), float(ch), float(cx), float(cy), ax, bx, ay, by

    def obj(x: np.ndarray) -> float:
        T, wd, ph, ch, cx, cy, ax, bx, ay, by = unpack(x)
        fn = make_sxy_crab_channels(wd, ph, ch, cx, cy, freqs, ax, bx, ay, by, hard_cap=True)
        t_val = np.linspace(0.0, T, max(160, int(round(45.0 * T))))
        pen = channel_penalty(fn(t_val, T), t_val)
        if pen > 1.0:
            return float(pen)
        ev = eval_precomputed_ensemble(
            fn, T, pre_train, gamma_1=gamma_1, gamma_phi=gamma_phi, n_charge=84, n_hold=20
        )
        rob = float(np.mean(ev["score"]) - 0.5 * np.std(ev["score"]))
        return float(-(rob - pen))

    bx, _ = run_cma_powell(obj, x0, bounds, sigma0=0.14, maxfevals=220, seed=seed, powell_maxfev=60)
    T, wd, ph, ch, cx, cy, ax, bx_c, ay, by = unpack(bx)
    return T, {
        "T_charge": T, "omega_d": wd, "phase": ph, "chirp": ch, "cx": cx, "cy": cy,
        "freqs": freqs.tolist(), "ax": ax.tolist(), "bx": bx_c.tolist(), "ay": ay.tolist(), "by": by.tolist(),
    }


def optimize_robust_pair_for_point(
    pre_train: list[dict[str, Any]],
    seed_params: dict[str, Any],
    gamma_1: float,
    seed: int,
    *,
    objective_mode: str = "score",
) -> tuple[float, dict[str, Any]]:
    gamma_phi = 3.0 * gamma_1
    freqs = np.array(seed_params["freqs"], dtype=float)
    K = len(freqs)
    bounds = (
        [(1.28, 2.9), (1.2, 2.8), (-np.pi, np.pi), (-1.8, 1.8), (0.0, 3.6), (0.0, 3.6)]
        + [(-1.2, 1.2)] * (4 * K)
        + [(3.4, 4.6), (-np.pi, np.pi), (-1.5, 1.5), (0.0, 3.6), (0.0, 3.6)]
        + [(-1.2, 1.2)] * (4 * K)
    )
    x0 = np.array(
        [
            seed_params["T_charge"], seed_params["omega_d"], seed_params["phase"],
            seed_params["chirp"], seed_params["cx"], seed_params["cy"],
            *seed_params["ax"], *seed_params["bx"], *seed_params["ay"], *seed_params["by"],
            seed_params["omega_p"], seed_params["phase_p"], seed_params["chirp_p"],
            seed_params["c_px"], seed_params["c_py"],
            *seed_params["apx"], *seed_params["bpx"], *seed_params["apy"], *seed_params["bpy"],
        ],
        dtype=float,
    )

    def unpack(x: np.ndarray) -> tuple[float, dict[str, Any]]:
        i = 0
        T, wd, ph, ch, cx, cy = x[i : i + 6]; i += 6
        ax, bx, ay, by = x[i : i + K], x[i + K : i + 2 * K], x[i + 2 * K : i + 3 * K], x[i + 3 * K : i + 4 * K]
        i += 4 * K
        wp, php, chp, cpx, cpy = x[i : i + 5]; i += 5
        apx, bpx, apy, bpy = x[i : i + K], x[i + K : i + 2 * K], x[i + 2 * K : i + 3 * K], x[i + 3 * K : i + 4 * K]
        return float(T), {
            "T_charge": float(T), "omega_d": float(wd), "phase": float(ph), "chirp": float(ch),
            "cx": float(cx), "cy": float(cy), "freqs": freqs.tolist(),
            "ax": ax.tolist(), "bx": bx.tolist(), "ay": ay.tolist(), "by": by.tolist(),
            "omega_p": float(wp), "phase_p": float(php), "chirp_p": float(chp),
            "c_px": float(cpx), "c_py": float(cpy),
            "apx": apx.tolist(), "bpx": bpx.tolist(), "apy": apy.tolist(), "bpy": bpy.tolist(),
        }

    def obj(x: np.ndarray) -> float:
        T, p = unpack(x)
        fn = make_interacting_channel_fn(
            n_qubits=4, model="pair_xy", topology="all_to_all", drive_mode="sxy", dynamic_J=True, params=p,
        )
        t_val = np.linspace(0.0, T, max(160, int(round(45.0 * T))))
        pen = channel_penalty(fn(t_val, T), t_val)
        if pen > 1.0:
            return float(pen)
        ev = eval_precomputed_ensemble(
            fn, T, pre_train, gamma_1=gamma_1, gamma_phi=gamma_phi, n_charge=84, n_hold=20
        )
        if objective_mode == "score":
            rob = float(np.mean(ev["score"]) - 0.5 * np.std(ev["score"]))
        else:
            rob = float((np.mean(ev["W_hold"]) - np.std(ev["W_hold"])) / 8.0)
        return float(-(rob - pen))

    bx, _ = run_cma_powell(obj, x0, bounds, sigma0=0.14, maxfevals=200, seed=seed, powell_maxfev=60)
    return unpack(bx)


def validate_nominal_and_record(
    *,
    exp_id: str,
    regime: str,
    model: str,
    delta_J: float,
    gamma_1: float,
    fn: Any,
    T_charge: float,
    test_stats: dict[str, float],
    gamma_p_rob: float,
    gamma_w_rob: float,
    params: dict[str, Any],
    notes: str,
) -> dict[str, Any]:
    n_charge = max(160, int(round(45.0 * T_charge)))
    sim = simulate_round2(
        fn, T_charge, n_qubits=4, noise_mode="local", model=model, topology="all_to_all",
        drive_mode="sxy", dynamic_J=True, gamma_1=gamma_1, gamma_phi=3.0 * gamma_1,
        tau_hold=TAU_HOLD, n_charge=n_charge, n_hold=60, compute_entanglement=True, store_states=True,
    )
    passed, rep = validate_round2(sim, check_op_norm=True, check_convergence=True, check_bandwidth=True)
    if not passed:
        raise RuntimeError(f"Exp 1 {exp_id} failed nominal validation: {rep['failures']}")

    m = sim["metrics"]
    row = {
        "exp_id": exp_id,
        "exp_group": "exp1_phase",
        "N": 4,
        "regime": regime,
        "model": model,
        "param_x": round(delta_J, 4),
        "param_y": round(gamma_1, 4),
        "T_charge": round(T_charge, 6),
        "tau_hold": TAU_HOLD,
        "W_end": round(m["W_end"], 6),
        "W_max": round(m["W_max"], 6),
        "W_hold": round(m["W_hold"], 6),
        "retention": round(m["retention"], 6),
        "P_avg": round(m["P_avg"], 6),
        "P_peak": round(m["P_peak"], 6),
        "Gamma_P": round(gamma_p_rob, 6),
        "Gamma_W": round(gamma_w_rob, 6),
        "W_hold_mean": round(test_stats["W_hold_mean"], 6),
        "W_hold_std": round(test_stats["W_hold_std"], 6),
        "W_hold_min": round(test_stats["W_hold_min"], 6),
        "E_injected_hold": 0.0,
        "ctrl_fluence_hold": 0.0,
        "ctrl_rf_cost": 0.0,
        "ent_metric": round(m["max_log_neg"], 6),
        "N_fock": 0,
        "fock_tail_pop": 0.0,
        "fock_conv_err": 0.0,
        "step_conv_err": f"{rep['step_conv_err']:.5f}",
        "max_V_op_norm": round(m["max_V_op_norm"], 6),
        "op_norm_budget": round(m["op_norm_budget"], 6),
        "validated": True,
        "notes": notes,
        "params_json": json.dumps(params),
    }
    save_experiment_r3(CSV_R3_PATH, row)
    return row


def summarize_eval(ev: dict[str, np.ndarray]) -> dict[str, float]:
    wh, we, pa, sc = ev["W_hold"], ev["W_end"], ev["P_avg"], ev["score"]
    return {
        "W_hold_mean": float(np.mean(wh)),
        "W_hold_std": float(np.std(wh)),
        "W_hold_min": float(np.min(wh)),
        "W_hold_rob": float(np.mean(wh) - np.std(wh)),
        "W_end_mean": float(np.mean(we)),
        "P_avg_mean": float(np.mean(pa)),
        "P_avg_std": float(np.std(pa)),
        "P_avg_rob": float(np.mean(pa) - np.std(pa)),
        "score_mean": float(np.mean(sc)),
        "score_std": float(np.std(sc)),
        "score_rob": float(np.mean(sc) - 0.5 * np.std(sc)),
    }


def run_exp1() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R3_DIR, exist_ok=True)
    if os.path.exists(CSV_R3_PATH):
        os.remove(CSV_R3_PATH)
    init_experiments_r3_csv(CSV_R3_PATH)

    baselines = load_baselines_r2()
    b4_p = baselines["local"]["4"]["params"]
    r2_rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
    a5_seed = json.loads(r2_rows["A5_pair_xy_all2all"]["params_json"])

    train_draws = make_unit_draws(3001, 10)
    test_draws = make_unit_draws(3999, 25)

    # Precompute J=0 ensembles once (independent of delta_J)
    pre_j0_train = precompute_disorder_ensemble(instantiate_ensemble(train_draws, 0.0), model="none")
    pre_j0_test = precompute_disorder_ensemble(instantiate_ensemble(test_draws, 0.0), model="none")

    # Precompute pair_xy ensembles for each delta_J
    pre_pair_train = {
        dj: precompute_disorder_ensemble(instantiate_ensemble(train_draws, dj), model="pair_xy", topology="all_to_all")
        for dj in DELTA_J_GRID
    }
    pre_pair_test = {
        dj: precompute_disorder_ensemble(instantiate_ensemble(test_draws, dj), model="pair_xy", topology="all_to_all")
        for dj in DELTA_J_GRID
    }

    j0_results: dict[str, Any] = {}
    pair_grid: dict[str, dict[str, Any]] = {}

    # 1) Optimize robust J=0 once per gamma_1
    print("=== Exp 1: Optimizing robust J=0 (sxy) across gamma_1 ===")
    prev_j0_p = b4_p
    for gi, g1 in enumerate(GAMMA1_GRID):
        T_j0, p_j0 = optimize_robust_j0_for_gamma(pre_j0_train, prev_j0_p, g1, seed=5100 + gi)
        fn_j0 = make_sxy_crab_channels(
            p_j0["omega_d"], p_j0["phase"], p_j0["chirp"], p_j0["cx"], p_j0["cy"],
            p_j0["freqs"], p_j0["ax"], p_j0["bx"], p_j0["ay"], p_j0["by"], hard_cap=True,
        )
        n_ch = max(160, int(round(45.0 * T_j0)))
        ev_test = eval_precomputed_ensemble(
            fn_j0, T_j0, pre_j0_test, gamma_1=g1, gamma_phi=3.0 * g1,
            n_charge=n_ch, n_hold=60, rtol=1e-6, atol=1e-8,
        )
        stats = summarize_eval(ev_test)
        exp_id = f"E1_J0_g{int(round(g1 * 100)):02d}"
        validate_nominal_and_record(
            exp_id=exp_id, regime="J0_robust", model="none", delta_J=0.0, gamma_1=g1,
            fn=fn_j0, T_charge=T_j0, test_stats=stats, gamma_p_rob=1.0, gamma_w_rob=1.0,
            params=p_j0, notes=f"Exp 1 robust J=0 baseline (gamma_1={g1}, gamma_phi={3*g1}).",
        )
        j0_results[f"{g1:.2f}"] = {"T_charge": T_j0, "stats": stats, "params": p_j0}
        prev_j0_p = p_j0
        print(
            f"  [J0 g1={g1:.2f}] T={T_j0:.3f} | P_rob={stats['P_avg_rob']:.3f} (mean={stats['P_avg_mean']:.3f}) | "
            f"W_rob={stats['W_hold_rob']:.3f} (mean={stats['W_hold_mean']:.3f}, std={stats['W_hold_std']:.3f})"
        )

    # 2) Sweep (gamma_1, delta_J) for robust pair_xy
    print("\n=== Exp 1: Sweeping 24 grid points for robust pair_xy (all-to-all) ===")
    mat_gamma_p_rob = np.zeros((len(GAMMA1_GRID), len(DELTA_J_GRID)))
    mat_gamma_p_mean = np.zeros((len(GAMMA1_GRID), len(DELTA_J_GRID)))
    mat_gamma_w_rob = np.zeros((len(GAMMA1_GRID), len(DELTA_J_GRID)))
    mat_gamma_w_mean = np.zeros((len(GAMMA1_GRID), len(DELTA_J_GRID)))
    mat_gamma_sc_rob = np.zeros((len(GAMMA1_GRID), len(DELTA_J_GRID)))

    for gi, g1 in enumerate(GAMMA1_GRID):
        j0_st = j0_results[f"{g1:.2f}"]["stats"]
        pair_grid[f"{g1:.2f}"] = {}
        prev_pair_p = a5_seed
        for di, dj in enumerate(DELTA_J_GRID):
            T_p, p_p = optimize_robust_pair_for_point(
                pre_pair_train[dj], prev_pair_p, g1, seed=5200 + gi * 20 + di, objective_mode="score"
            )
            fn_p = make_interacting_channel_fn(
                n_qubits=4, model="pair_xy", topology="all_to_all", drive_mode="sxy", dynamic_J=True, params=p_p,
            )
            n_ch = max(160, int(round(45.0 * T_p)))
            ev_test = eval_precomputed_ensemble(
                fn_p, T_p, pre_pair_test[dj], gamma_1=g1, gamma_phi=3.0 * g1,
                n_charge=n_ch, n_hold=60, rtol=1e-6, atol=1e-8,
            )
            st = summarize_eval(ev_test)
            gp_rob = st["P_avg_rob"] / j0_st["P_avg_rob"]
            gp_mean = st["P_avg_mean"] / j0_st["P_avg_mean"]
            gw_rob = st["W_hold_rob"] / j0_st["W_hold_rob"]
            gw_mean = st["W_hold_mean"] / j0_st["W_hold_mean"]
            gsc_rob = st["score_rob"] / j0_st["score_rob"]

            exp_id = f"E1_pair_g{int(round(g1 * 100)):02d}_dJ{int(round(dj * 100)):02d}"
            row = validate_nominal_and_record(
                exp_id=exp_id, regime="pair_xy_robust", model="pair_xy", delta_J=dj, gamma_1=g1,
                fn=fn_p, T_charge=T_p, test_stats=st, gamma_p_rob=gp_rob, gamma_w_rob=gw_rob,
                params=p_p, notes=f"Exp 1 robust pair_xy (g1={g1}, dJ={int(dj*100)}%).",
            )
            mat_gamma_p_rob[gi, di] = gp_rob
            mat_gamma_p_mean[gi, di] = gp_mean
            mat_gamma_w_rob[gi, di] = gw_rob
            mat_gamma_w_mean[gi, di] = gw_mean
            mat_gamma_sc_rob[gi, di] = gsc_rob

            pair_grid[f"{g1:.2f}"][f"{dj:.2f}"] = {
                "exp_id": exp_id,
                "T_charge": T_p,
                "stats": st,
                "Gamma_P_rob": gp_rob,
                "Gamma_P_mean": gp_mean,
                "Gamma_W_rob": gw_rob,
                "Gamma_W_mean": gw_mean,
                "Gamma_score_rob": gsc_rob,
                "max_log_neg": float(row["ent_metric"]),
            }
            prev_pair_p = p_p
            print(
                f"  [pair g1={g1:.2f} dJ={dj*100:2.0f}%] T={T_p:.3f} EN={float(row['ent_metric']):.2f} | "
                f"Gamma_P_rob={gp_rob:.4f} (mean={gp_mean:.4f}) | Gamma_W_rob={gw_rob:.4f} (mean={gw_mean:.4f})"
            )

    # 3) Diagnostic pure-W_hold robust slice at gamma_1 = 0.06
    print("\n=== Exp 1 Diagnostic: Pure W_hold robust objective at gamma_1=0.06 ===")
    j0_06 = j0_results["0.06"]["stats"]
    diag_whold = {}
    for di_idx, dj in enumerate((0.00, 0.05, 0.12)):
        T_w, p_w = optimize_robust_pair_for_point(
            pre_pair_train[dj], a5_seed, 0.06, seed=5900 + di_idx, objective_mode="W_hold"
        )
        fn_w = make_interacting_channel_fn(
            n_qubits=4, model="pair_xy", topology="all_to_all", drive_mode="sxy", dynamic_J=True, params=p_w,
        )
        ev_w = eval_precomputed_ensemble(
            fn_w, T_w, pre_pair_test[dj], gamma_1=0.06, gamma_phi=0.18,
            n_charge=max(160, int(round(45.0 * T_w))), n_hold=60, rtol=1e-6, atol=1e-8,
        )
        st_w = summarize_eval(ev_w)
        gw_r = st_w["W_hold_rob"] / j0_06["W_hold_rob"]
        gp_r = st_w["P_avg_rob"] / j0_06["P_avg_rob"]
        diag_whold[f"{dj:.2f}"] = {"T_charge": T_w, "stats": st_w, "Gamma_W_rob": gw_r, "Gamma_P_rob": gp_r}
        print(f"  [diag W_hold g1=0.06 dJ={dj*100:2.0f}%] T={T_w:.3f} | Gamma_W_rob={gw_r:.4f} Gamma_P_rob={gp_r:.4f}")

    summary = {
        "delta_J_grid": DELTA_J_GRID,
        "gamma1_grid": GAMMA1_GRID,
        "j0_results": j0_results,
        "pair_grid": pair_grid,
        "mat_Gamma_P_rob": mat_gamma_p_rob.tolist(),
        "mat_Gamma_P_mean": mat_gamma_p_mean.tolist(),
        "mat_Gamma_W_rob": mat_gamma_w_rob.tolist(),
        "mat_Gamma_W_mean": mat_gamma_w_mean.tolist(),
        "mat_Gamma_score_rob": mat_gamma_sc_rob.tolist(),
        "diag_whold_g06": diag_whold,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nExp 1 finished in {time.perf_counter() - t0:.2f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_exp1()
