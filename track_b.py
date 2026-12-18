"""
Step 4 (Track B): Multi-Ensemble Robust Quantum Control at N=4 (local noise).

Trains robust composite/dCRAB pulses on a 15-member hardware disorder ensemble:
  - qubit detunings delta_omega_i in [-5%, +5%] omega_0 ([-0.10, +0.10])
  - drive amplitude calibration error in [-5%, +5%]
  - spin-spin coupling disorder in [-10%, +10%]
and benchmarks 5 protocols on an independent 50-member test ensemble.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import numpy as np

from r2_utils import (
    CSV_R2_PATH,
    RESULTS_R2_DIR,
    channel_penalty,
    load_baselines_r2,
    make_interacting_channel_fn,
    make_sxy_crab_channels,
    run_cma_powell,
    validate_and_record_r2,
)
from sim import (
    OMEGA_0,
    load_experiments,
    load_experiments_r2,
    simulate_round2,
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R1_PATH = os.path.join(PROJECT_DIR, "experiments.csv")
ENSEMBLES_JSON = os.path.join(RESULTS_R2_DIR, "ensembles.json")
ROBUSTNESS_JSON = os.path.join(RESULTS_R2_DIR, "robustness_50.json")


def generate_ensembles() -> dict[str, list[dict[str, Any]]]:
    if os.path.exists(ENSEMBLES_JSON):
        with open(ENSEMBLES_JSON, "r", encoding="utf-8") as f:
            return json.load(f)

    def sample(seed: int, count: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(count):
            out.append({
                "detunings": rng.uniform(-0.05 * OMEGA_0, 0.05 * OMEGA_0, size=4).tolist(),
                "amp_scale": float(rng.uniform(0.95, 1.05)),
                "bond_scales": rng.uniform(0.90, 1.10, size=6).tolist(),
            })
        return out

    data = {"train_15": sample(2026, 15), "test_50": sample(9999, 50)}
    os.makedirs(RESULTS_R2_DIR, exist_ok=True)
    with open(ENSEMBLES_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return data


def eval_ensemble(
    channel_fn: Callable[[np.ndarray, float], dict[str, np.ndarray]],
    T_charge: float,
    ensemble: list[dict[str, Any]],
    *,
    model: str,
    topology: str,
    Delta: float = 1.0,
    dynamic_J: bool = True,
    static_int_amp: float = 0.0,
    n_charge: int = 160,
    n_hold: int = 60,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    w_holds = np.empty(len(ensemble), dtype=float)
    w_ends = np.empty(len(ensemble), dtype=float)
    for idx, mem in enumerate(ensemble):
        b_scales = mem["bond_scales"] if model != "none" else None
        sim = simulate_round2(
            channel_fn,
            float(T_charge),
            n_qubits=4,
            noise_mode="local",
            model=model,
            topology=topology,
            Delta=Delta,
            drive_mode="sxy",
            dynamic_J=dynamic_J,
            static_int_amp=static_int_amp,
            n_charge=n_charge,
            n_hold=n_hold,
            rtol=rtol,
            atol=atol,
            detunings=mem["detunings"],
            amp_scale=mem["amp_scale"],
            bond_scales=b_scales,
            compute_entanglement=False,
            store_states=False,
            op_norm_sample_pts=24,
        )
        w_holds[idx] = sim["metrics"]["W_hold"]
        w_ends[idx] = sim["metrics"]["W_end"]
    return w_holds, w_ends


def optimize_robust_j0(train_ens: list[dict[str, Any]], seed: int = 4100) -> tuple[float, dict]:
    baselines = load_baselines_r2()
    b4_p = baselines["local"]["4"]["params"]
    rng = np.random.default_rng(seed)
    K_extra = 2
    freqs = np.array(b4_p["freqs"] + np.sort(rng.uniform(0.9, 4.5, size=K_extra)).tolist(), dtype=float)
    K = len(freqs)

    bounds = (
        [(1.4, 4.2), (1.4, 2.6), (-np.pi, np.pi), (-2.0, 2.0), (0.6, 3.6), (0.6, 3.6)]
        + [(-1.8, 1.8)] * (4 * K)
    )
    x0 = np.array(
        [
            b4_p["T_charge"], b4_p["omega_d"], b4_p["phase"], b4_p["chirp"], b4_p["cx"], b4_p["cy"],
            *b4_p["ax"], *([0.0] * K_extra),
            *b4_p["bx"], *([0.0] * K_extra),
            *b4_p["ay"], *([0.0] * K_extra),
            *b4_p["by"], *([0.0] * K_extra),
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

    def obj(x: np.ndarray) -> float:
        T, wd, ph, ch, cx, cy, ax, bx, ay, by = unpack(x)
        fn = make_sxy_crab_channels(wd, ph, ch, cx, cy, freqs, ax, bx, ay, by, hard_cap=True)
        t_chk = np.linspace(0.0, T, max(160, int(round(45.0 * T))))
        pen = channel_penalty(fn(t_chk, T), t_chk)
        if pen > 1.0:
            return float(pen)
        wh, _ = eval_ensemble(
            fn, T, train_ens, model="none", topology="all_to_all",
            n_charge=96, n_hold=24, rtol=1e-5, atol=1e-7,
        )
        robust_obj = float(np.mean(wh) - np.std(wh))
        return float(-(robust_obj / 8.0 - pen))

    bx, _ = run_cma_powell(obj, x0, bounds, sigma0=0.20, maxfevals=450, seed=seed, powell_maxfev=120)
    T, wd, ph, ch, cx, cy, ax, bx_c, ay, by = unpack(bx)
    params = {
        "T_charge": T, "omega_d": wd, "phase": ph, "chirp": ch, "cx": cx, "cy": cy,
        "freqs": freqs.tolist(), "ax": ax.tolist(), "bx": bx_c.tolist(), "ay": ay.tolist(), "by": by.tolist(),
    }
    return T, params


def optimize_robust_pair_xy(
    train_ens: list[dict[str, Any]], seed_params: dict[str, Any], seed: int = 4200
) -> tuple[float, dict]:
    freqs = np.array(seed_params["freqs"], dtype=float)
    K = len(freqs)
    bounds = (
        [(1.0, 3.6), (1.2, 2.8), (-np.pi, np.pi), (-2.0, 2.0), (0.0, 2.8), (0.0, 2.8)]
        + [(-1.4, 1.4)] * (4 * K)
        + [(3.0, 5.0), (-np.pi, np.pi), (-2.0, 2.0), (0.0, 3.2), (0.0, 3.2)]
        + [(-1.4, 1.4)] * (4 * K)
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
        p = {
            "T_charge": float(T), "omega_d": float(wd), "phase": float(ph), "chirp": float(ch),
            "cx": float(cx), "cy": float(cy), "freqs": freqs.tolist(),
            "ax": ax.tolist(), "bx": bx.tolist(), "ay": ay.tolist(), "by": by.tolist(),
            "omega_p": float(wp), "phase_p": float(php), "chirp_p": float(chp),
            "c_px": float(cpx), "c_py": float(cpy),
            "apx": apx.tolist(), "bpx": bpx.tolist(), "apy": apy.tolist(), "bpy": bpy.tolist(),
        }
        return float(T), p

    def obj(x: np.ndarray) -> float:
        T, p = unpack(x)
        fn = make_interacting_channel_fn(
            n_qubits=4, model="pair_xy", topology="all_to_all", drive_mode="sxy", dynamic_J=True, params=p,
        )
        t_chk = np.linspace(0.0, T, max(160, int(round(45.0 * T))))
        pen = channel_penalty(fn(t_chk, T), t_chk)
        if pen > 1.0:
            return float(pen)
        wh, _ = eval_ensemble(
            fn, T, train_ens, model="pair_xy", topology="all_to_all",
            n_charge=96, n_hold=24, rtol=1e-5, atol=1e-7,
        )
        robust_obj = float(np.mean(wh) - np.std(wh))
        return float(-(robust_obj / 8.0 - pen))

    bx, _ = run_cma_powell(obj, x0, bounds, sigma0=0.18, maxfevals=450, seed=seed, powell_maxfev=120)
    T_best, p_best = unpack(bx)
    return T_best, p_best


def run_track_b() -> None:
    t0 = time.perf_counter()
    ensembles = generate_ensembles()
    train_ens = ensembles["train_15"]
    test_ens = ensembles["test_50"]
    baselines = load_baselines_r2()
    b4 = baselines["local"]["4"]

    # Load Track A5 (pair_xy_all2all) & Round 1 11a
    r2_rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
    a5_params = json.loads(r2_rows["A5_pair_xy_all2all"]["params_json"])

    r1_rows = {r["name"]: r for r in load_experiments(CSV_R1_PATH)}
    r1_11a_params = json.loads(r1_rows["11a_sxy_dcrab_refined"]["params_json"])

    # Verify Round 1 11a nominal match in simulate_round2
    fn_r1 = make_sxy_crab_channels(
        r1_11a_params["omega_d"], r1_11a_params["phase"], r1_11a_params["chirp"],
        r1_11a_params["cx"], r1_11a_params["cy"], r1_11a_params["freqs"],
        r1_11a_params["ax"], r1_11a_params["bx"], r1_11a_params["ay"], r1_11a_params["by"],
        hard_cap=True,
    )
    sim_r1_chk = simulate_round2(
        fn_r1, float(r1_11a_params["T_charge"]), n_qubits=4, noise_mode="local",
        model="xxz", topology="all_to_all", Delta=1.0, dynamic_J=False, static_int_amp=0.225,
        compute_entanglement=False, store_states=False,
    )
    print(f"Round 1 11a nominal check: W_end={sim_r1_chk['metrics']['W_end']:.4f} (expected 6.2578)")

    # Optimize B1_robust_J0_sxy & B2_robust_pair_xy on 15-member training ensemble
    print("\n=== Training B1_robust_J0_sxy on 15-member ensemble ===")
    T_b1, p_b1 = optimize_robust_j0(train_ens, seed=4100)
    fn_b1 = make_sxy_crab_channels(
        p_b1["omega_d"], p_b1["phase"], p_b1["chirp"], p_b1["cx"], p_b1["cy"],
        p_b1["freqs"], p_b1["ax"], p_b1["bx"], p_b1["ay"], p_b1["by"], hard_cap=True,
    )
    validate_and_record_r2(
        exp_id="B1_robust_J0_sxy",
        track="track_B_robust",
        channel_fn=fn_b1,
        T_charge=T_b1,
        n_qubits=4,
        noise_mode="local",
        model="none",
        topology="all_to_all",
        drive_mode="sxy",
        dynamic_J=True,
        baseline_P_avg=b4["P_avg"],
        baseline_W_hold=b4["W_hold"],
        notes="Optymalizacja odporna (15 realizacji zaburzeń, J=0, sxy): maks. mean(W_hold) - std(W_hold).",
        params_dict=p_b1,
    )

    print("\n=== Training B2_robust_pair_xy on 15-member ensemble ===")
    T_b2, p_b2 = optimize_robust_pair_xy(train_ens, a5_params, seed=4200)
    fn_b2 = make_interacting_channel_fn(
        n_qubits=4, model="pair_xy", topology="all_to_all", drive_mode="sxy", dynamic_J=True, params=p_b2,
    )
    validate_and_record_r2(
        exp_id="B2_robust_pair_xy",
        track="track_B_robust",
        channel_fn=fn_b2,
        T_charge=T_b2,
        n_qubits=4,
        noise_mode="local",
        model="pair_xy",
        topology="all_to_all",
        drive_mode="sxy",
        dynamic_J=True,
        baseline_P_avg=b4["P_avg"],
        baseline_W_hold=b4["W_hold"],
        notes="Optymalizacja odporna (15 realizacji zaburzeń, pair_xy all-to-all + sxy): maks. mean(W_hold) - std(W_hold).",
        params_dict=p_b2,
    )

    # Full-precision evaluation on 50-realization independent test ensemble
    print("\n=== Benchmarking all 5 protocols on 50-realization test ensemble ===")
    b4_p = b4["params"]
    fn_j0 = make_sxy_crab_channels(
        b4_p["omega_d"], b4_p["phase"], b4_p["chirp"], b4_p["cx"], b4_p["cy"],
        b4_p["freqs"], b4_p["ax"], b4_p["bx"], b4_p["ay"], b4_p["by"], hard_cap=True,
    )
    fn_a5 = make_interacting_channel_fn(
        n_qubits=4, model="pair_xy", topology="all_to_all", drive_mode="sxy", dynamic_J=True, params=a5_params,
    )

    eval_specs = [
        ("base_J0_local_N4", fn_j0, float(b4["T_charge"]), "none", "all_to_all", 1.0, True, 0.0),
        ("R1_11a_unprotected", fn_r1, float(r1_11a_params["T_charge"]), "xxz", "all_to_all", 1.0, False, 0.225),
        ("A5_pair_xy_unprotected", fn_a5, float(a5_params["T_charge"]), "pair_xy", "all_to_all", 1.0, True, 0.0),
        ("B1_robust_J0_sxy", fn_b1, T_b1, "none", "all_to_all", 1.0, True, 0.0),
        ("B2_robust_pair_xy", fn_b2, T_b2, "pair_xy", "all_to_all", 1.0, True, 0.0),
    ]

    results_50: dict[str, Any] = {}
    for label, fn, T_c, mod, top, dlt, dynj, stamp in eval_specs:
        n_ch = max(160, int(round(45.0 * T_c)))
        wh, we = eval_ensemble(
            fn, T_c, test_ens, model=mod, topology=top, Delta=dlt,
            dynamic_J=dynj, static_int_amp=stamp, n_charge=n_ch, n_hold=60, rtol=1e-6, atol=1e-8,
        )
        stats = {
            "W_hold_all": wh.tolist(),
            "W_end_all": we.tolist(),
            "W_hold_mean": float(np.mean(wh)),
            "W_hold_std": float(np.std(wh)),
            "W_hold_min": float(np.min(wh)),
            "W_hold_p10": float(np.percentile(wh, 10)),
            "W_hold_median": float(np.median(wh)),
            "W_end_mean": float(np.mean(we)),
            "W_end_std": float(np.std(we)),
            "W_end_min": float(np.min(we)),
            "robust_score": float(np.mean(wh) - np.std(wh)),
        }
        results_50[label] = stats
        print(
            f"[50-test {label}] W_hold: mean={stats['W_hold_mean']:.4f} std={stats['W_hold_std']:.4f} "
            f"min={stats['W_hold_min']:.4f} p10={stats['W_hold_p10']:.4f} (mean-std={stats['robust_score']:.4f})"
        )

    with open(ROBUSTNESS_JSON, "w", encoding="utf-8") as f:
        json.dump(results_50, f, indent=2)
    print(f"Track B finished in {time.perf_counter() - t0:.2f}s. Saved {ROBUSTNESS_JSON}")


if __name__ == "__main__":
    run_track_b()
