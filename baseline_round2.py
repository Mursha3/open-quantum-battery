"""
Step 2 (Round 2): Compute strict Parallel Optimal J=0 baselines (sxy, ||u|| <= Omega_max)
for N = 2, 3, 4, 5 under both local and collective Lindblad noise.
"""

from __future__ import annotations

import os
import time

import numpy as np

from r2_utils import (
    CSV_R2_PATH,
    RESULTS_R2_DIR,
    channel_penalty,
    make_sxy_crab_channels,
    run_cma_powell,
    save_baselines_r2,
    validate_and_record_r2,
)
from sim import OMEGA_0, init_experiments_r2_csv, simulate_round2


def optimize_j0_sxy(
    n_qubits: int,
    noise_mode: str,
    *,
    seed: int,
    maxfevals: int = 1200,
    powell_maxfev: int = 350,
    init_params: dict | None = None,
) -> tuple[float, dict]:
    rng = np.random.default_rng(seed)
    K = 4
    freqs = (
        np.array(init_params["freqs"], dtype=float)
        if init_params is not None
        else np.sort(rng.uniform(0.6, 5.2, size=K))
    )
    # x = [T_charge, omega_d, phase, chirp, cx, cy, ax(K), bx(K), ay(K), by(K)]
    bounds = (
        [(0.6, 2.8), (1.4, 2.6), (-np.pi, np.pi), (-1.5, 1.5), (0.6, 3.5), (0.6, 3.5)]
        + [(-1.5, 1.5)] * (4 * K)
    )
    if init_params is not None:
        x0 = np.array(
            [
                init_params["T_charge"],
                init_params["omega_d"],
                init_params["phase"],
                init_params["chirp"],
                init_params["cx"],
                init_params["cy"],
                *init_params["ax"],
                *init_params["bx"],
                *init_params["ay"],
                *init_params["by"],
            ],
            dtype=float,
        )
    else:
        x0 = np.array([1.72, OMEGA_0, 0.0, 0.0, 2.2, 2.2] + [0.0] * (4 * K), dtype=float)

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
        sim = simulate_round2(
            fn,
            T,
            n_qubits=n_qubits,
            noise_mode=noise_mode,
            model="none",
            topology="all_to_all",
            drive_mode="sxy",
            n_charge=100,
            n_hold=30,
            compute_entanglement=False,
            store_states=False,
        )
        pen = channel_penalty(sim["u_channels"], sim["t_charge"])
        return float(-(sim["metrics"]["score"] - pen))

    best_x, _ = run_cma_powell(
        obj, x0, bounds, sigma0=0.18, maxfevals=maxfevals, seed=seed, powell_maxfev=powell_maxfev
    )
    T, wd, ph, ch, cx, cy, ax, bx, ay, by = unpack(best_x)
    params = {
        "T_charge": T,
        "omega_d": wd,
        "phase": ph,
        "chirp": ch,
        "cx": cx,
        "cy": cy,
        "freqs": freqs.tolist(),
        "ax": ax.tolist(),
        "bx": bx.tolist(),
        "ay": ay.tolist(),
        "by": by.tolist(),
    }
    return T, params


def run_all_baselines() -> None:
    t_start = time.perf_counter()
    os.makedirs(RESULTS_R2_DIR, exist_ok=True)
    # Reset experiments_round2.csv cleanly when computing baselines
    if os.path.exists(CSV_R2_PATH):
        os.remove(CSV_R2_PATH)
    init_experiments_r2_csv(CSV_R2_PATH)

    baselines: dict[str, dict] = {"local": {}, "collective": {}}

    # 1. Local noise: optimize at N=1 (exact independent optimal) and verify at N=4
    print("=== Optimizing J=0 sxy baseline at N=1 (local noise) ===")
    T1, p1 = optimize_j0_sxy(1, "local", seed=1001, maxfevals=1500, powell_maxfev=400)
    fn1 = make_sxy_crab_channels(
        p1["omega_d"], p1["phase"], p1["chirp"], p1["cx"], p1["cy"],
        p1["freqs"], p1["ax"], p1["bx"], p1["ay"], p1["by"], hard_cap=True,
    )

    # Cross-check directly at N=4 to verify extensivity
    T4_chk, p4_chk = optimize_j0_sxy(4, "local", seed=1004, maxfevals=700, powell_maxfev=250, init_params=p1)
    fn4_chk = make_sxy_crab_channels(
        p4_chk["omega_d"], p4_chk["phase"], p4_chk["chirp"], p4_chk["cx"], p4_chk["cy"],
        p4_chk["freqs"], p4_chk["ax"], p4_chk["bx"], p4_chk["ay"], p4_chk["by"], hard_cap=True,
    )
    sim1_as4 = simulate_round2(fn1, T1, n_qubits=4, noise_mode="local", model="none", compute_entanglement=False, store_states=False)
    sim4_chk = simulate_round2(fn4_chk, T4_chk, n_qubits=4, noise_mode="local", model="none", compute_entanglement=False, store_states=False)
    print(f"Extensivity check at N=4: N=1-opt score={sim1_as4['metrics']['score']:.6f} vs direct N=4 score={sim4_chk['metrics']['score']:.6f}")
    if sim4_chk["metrics"]["score"] > sim1_as4["metrics"]["score"]:
        T_loc, p_loc, fn_loc = T4_chk, p4_chk, fn4_chk
    else:
        T_loc, p_loc, fn_loc = T1, p1, fn1

    for N in (2, 3, 4, 5):
        row = validate_and_record_r2(
            exp_id=f"base_J0_local_N{N}",
            track="baseline_J0_local",
            channel_fn=fn_loc,
            T_charge=T_loc,
            n_qubits=N,
            noise_mode="local",
            model="none",
            topology="all_to_all",
            drive_mode="sxy",
            dynamic_J=True,
            notes=f"Ścisły baseline Parallel Optimal (J=0, sxy, ||u||<=1.0) dla N={N}, szum lokalny.",
            params_dict=p_loc,
        )
        baselines["local"][str(N)] = {
            "exp_id": row["exp_id"],
            "T_charge": float(row["T_charge"]),
            "W_end": float(row["W_end"]),
            "W_hold": float(row["W_hold"]),
            "P_avg": float(row["P_avg"]),
            "P_peak": float(row["P_peak"]),
            "score": float(row["score"]),
            "params": p_loc,
        }

    # 2. Collective noise: optimize separately for each N=2..5
    print("\n=== Optimizing J=0 sxy baselines for N=2..5 (collective noise) ===")
    prev_p = p_loc
    for N in (2, 3, 4, 5):
        maxf = 1100 if N <= 4 else 800
        T_col, p_col = optimize_j0_sxy(
            N, "collective", seed=2000 + N, maxfevals=maxf, powell_maxfev=300, init_params=prev_p
        )
        fn_col = make_sxy_crab_channels(
            p_col["omega_d"], p_col["phase"], p_col["chirp"], p_col["cx"], p_col["cy"],
            p_col["freqs"], p_col["ax"], p_col["bx"], p_col["ay"], p_col["by"], hard_cap=True,
        )
        row = validate_and_record_r2(
            exp_id=f"base_J0_col_N{N}",
            track="baseline_J0_collective",
            channel_fn=fn_col,
            T_charge=T_col,
            n_qubits=N,
            noise_mode="collective",
            model="none",
            topology="all_to_all",
            drive_mode="sxy",
            dynamic_J=True,
            notes=f"Ścisły baseline J=0 (sxy, ||u||<=1.0) dla N={N}, szum kolektywny (J_-, J_z).",
            params_dict=p_col,
        )
        baselines["collective"][str(N)] = {
            "exp_id": row["exp_id"],
            "T_charge": float(row["T_charge"]),
            "W_end": float(row["W_end"]),
            "W_hold": float(row["W_hold"]),
            "P_avg": float(row["P_avg"]),
            "P_peak": float(row["P_peak"]),
            "score": float(row["score"]),
            "params": p_col,
        }
        prev_p = p_col

    save_baselines_r2(baselines)
    print(f"\nAll Round 2 J=0 baselines completed and validated in {time.perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    run_all_baselines()
