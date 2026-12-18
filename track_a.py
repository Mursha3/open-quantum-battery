"""
Step 3 (Track A): Many-body quantum charging advantage, model comparison,
N=2..5 scaling under local noise, and collective noise / subradiant DFS trapping.

Usage:
    python track_a.py --part models
    python track_a.py --part scaling_local
    python track_a.py --part collective
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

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
from sim import OMEGA_0, load_experiments_r2, save_trajectory_r2_npz, simulate_round2


# ---------------------------------------------------------------------------
# Generic Interacting Pulse Packing & Optimization
# ---------------------------------------------------------------------------
def optimize_interacting_protocol(
    *,
    n_qubits: int,
    noise_mode: str,
    model: str,
    topology: str,
    Delta: float = 1.0,
    drive_mode: str = "sxy",
    dynamic_J: bool = True,
    objective: str = "score",
    tau_hold_opt: float = 2.0,
    seed: int = 42,
    maxfevals: int = 900,
    powell_maxfev: int = 300,
    T_bounds: tuple[float, float] = (1.0, 2.8),
    seed_j0_params: dict[str, Any] | None = None,
) -> tuple[float, float, dict[str, Any]]:
    """Optimize an op-norm-projected interacting protocol via CMA-ES + Powell."""
    rng = np.random.default_rng(seed)
    if seed_j0_params is not None and drive_mode == "sxy" and model != "pair_xy":
        freqs = np.array(seed_j0_params["freqs"], dtype=float)
        K = len(freqs)
        T_init = float(seed_j0_params["T_charge"])
    elif model == "pair_xy":
        K = 2
        freqs = np.sort(rng.uniform(0.5, 3.0, size=K))
        T_init = 1.46 if (n_qubits % 2 == 0) else 1.36
    elif drive_mode == "sublattice_sxy":
        K = 1
        freqs = np.sort(rng.uniform(0.8, 3.5, size=K))
        T_init = 0.5 * (T_bounds[0] + T_bounds[1])
    else:
        K = 3
        freqs = np.sort(rng.uniform(0.7, 4.8, size=K))
        T_init = 0.5 * (T_bounds[0] + T_bounds[1])
    T_init = float(np.clip(T_init, T_bounds[0] + 0.02, T_bounds[1] - 0.02))

    # Build ordered parameter spec: (name, lo, hi, init)
    spec: list[tuple[str, float, float, float]] = [
        ("T_charge", T_bounds[0], T_bounds[1], T_init),
    ]
    if drive_mode == "sxy":
        if seed_j0_params is not None and model != "pair_xy":
            spec += [
                ("omega_d", 1.2, 2.8, float(seed_j0_params["omega_d"])),
                ("phase", -np.pi, np.pi, float(seed_j0_params["phase"])),
                ("chirp", -1.5, 1.5, float(seed_j0_params["chirp"])),
                ("cx", 0.0, 3.8, float(seed_j0_params["cx"])),
                ("cy", 0.0, 3.8, float(seed_j0_params["cy"])),
            ]
            for arr_name in ("ax", "bx", "ay", "by"):
                for v in seed_j0_params[arr_name]:
                    spec.append((arr_name, -1.6, 1.6, float(v)))
        else:
            c_xy_init = (0.0 if n_qubits % 2 == 0 else 0.60) if model == "pair_xy" else 2.2
            spec += [
                ("omega_d", 1.2, 2.8, OMEGA_0),
                ("phase", -np.pi, np.pi, 0.0),
                ("chirp", -1.5, 1.5, 0.0),
                ("cx", 0.0, 3.8, c_xy_init),
                ("cy", 0.0, 3.8, c_xy_init),
            ]
            for arr_name in ("ax", "bx", "ay", "by"):
                for _ in range(K):
                    spec.append((arr_name, -0.8 if model == "pair_xy" else -1.5, 0.8 if model == "pair_xy" else 1.5, 0.0))
    elif drive_mode == "sublattice_sxy":
        spec += [
            ("omega_A", 1.2, 2.8, OMEGA_0),
            ("phase_A", -np.pi, np.pi, 0.0),
            ("c_A", -2.5, 2.5, 1.2),
            ("c_Ay", -2.5, 2.5, 1.2),
            ("omega_B", 1.2, 2.8, OMEGA_0),
            ("phase_B", -np.pi, np.pi, np.pi),
            ("c_B", -2.5, 2.5, 1.2),
            ("c_By", -2.5, 2.5, 1.2),
        ]
        for arr_name in ("ax_A", "bx_A", "ay_A", "by_A", "ax_B", "bx_B", "ay_B", "by_B"):
            for _ in range(K):
                spec.append((arr_name, -1.0, 1.0, 0.0))

    if dynamic_J and model in ("ising_zz", "xxz", "ising_xx"):
        c_int_init = 0.05 if seed_j0_params is not None else 0.4
        spec += [("c_int", -2.5, 2.5, c_int_init)]
        for arr_name in ("a_int", "b_int"):
            for _ in range(K):
                spec.append((arr_name, -1.2, 1.2, 0.0))
    elif not dynamic_J and model in ("ising_zz", "xxz", "ising_xx"):
        spec += [("static_int_amp", -0.65, 0.65, 0.05 if seed_j0_params is not None else 0.20)]
    elif model == "pair_xy":
        spec += [
            ("omega_p", 3.5, 4.4, 2.0 * OMEGA_0),
            ("phase_p", -np.pi, np.pi, 0.0),
            ("chirp_p", -1.0, 1.0, 0.0),
            ("c_px", 0.0, 3.6, 1.35),
            ("c_py", 0.0, 3.6, 1.35),
        ]
        for arr_name in ("apx", "bpx", "apy", "bpy"):
            for _ in range(K):
                spec.append((arr_name, -0.8, 0.8, 0.0))

    bounds = [(lo, hi) for _, lo, hi, _ in spec]
    x0 = np.array([init for _, _, _, init in spec], dtype=float)

    def unpack(x: np.ndarray) -> tuple[float, float, dict[str, Any]]:
        p: dict[str, Any] = {"freqs": freqs.tolist()}
        array_buckets: dict[str, list[float]] = {}
        for val, (name, _, _, _) in zip(x, spec):
            if name in (
                "ax", "bx", "ay", "by",
                "ax_A", "bx_A", "ay_A", "by_A", "ax_B", "bx_B", "ay_B", "by_B",
                "a_int", "b_int", "apx", "bpx", "apy", "bpy",
            ):
                array_buckets.setdefault(name, []).append(float(val))
            else:
                p[name] = float(val)
        for k, lst in array_buckets.items():
            p[k] = lst
        T_val = float(p.pop("T_charge"))
        static_amp = float(p.pop("static_int_amp", 0.0))
        p["T_charge"] = T_val
        p["static_int_amp"] = static_amp
        return T_val, static_amp, p

    n_ch_fast = 120 if n_qubits <= 4 else 96
    n_hd_fast = 24
    op_pts = 48

    def obj(x: np.ndarray) -> float:
        T_val, static_amp, p = unpack(x)
        fn = make_interacting_channel_fn(
            n_qubits=n_qubits,
            model=model,
            topology=topology,
            Delta=Delta,
            drive_mode=drive_mode,
            dynamic_J=dynamic_J,
            static_int_amp=static_amp,
            params=p,
        )
        sim = simulate_round2(
            fn,
            T_val,
            n_qubits=n_qubits,
            noise_mode=noise_mode,
            model=model,
            topology=topology,
            Delta=Delta,
            drive_mode=drive_mode,
            dynamic_J=dynamic_J,
            static_int_amp=static_amp,
            tau_hold=tau_hold_opt,
            n_charge=n_ch_fast,
            n_hold=n_hd_fast,
            rtol=1e-5,
            atol=1e-7,
            compute_entanglement=False,
            store_states=False,
            op_norm_sample_pts=op_pts,
        )
        t_val = np.linspace(0.0, T_val, max(160, int(round(45.0 * T_val))))
        pen = channel_penalty(fn(t_val, T_val), t_val)
        m = sim["metrics"]
        if objective == "score":
            val = m["score"]
        elif objective == "W_hold":
            val = m["W_hold"] / (n_qubits * OMEGA_0) + 0.05 * (m["W_end"] / (n_qubits * OMEGA_0))
        else:
            raise ValueError(objective)
        return float(-(val - pen))

    sig = 0.14 if model == "pair_xy" else 0.22
    best_x, _ = run_cma_powell(
        obj, x0, bounds, sigma0=sig, maxfevals=maxfevals, seed=seed, powell_maxfev=powell_maxfev
    )
    T_best, static_best, p_best = unpack(best_x)
    return T_best, static_best, p_best


# ---------------------------------------------------------------------------
# Part 1: Model Comparison at N=4 (local noise)
# ---------------------------------------------------------------------------
def run_part_models() -> None:
    print("=== Track A Part 1: Model Comparison at N=4 (local noise) ===")
    baselines = load_baselines_r2()
    b4 = baselines["local"]["4"]

    specs = [
        ("A1_ising_zz_chain", "ising_zz", "chain", 1.0, True, (1.2, 2.6), "Ising ZZ (łańcuch 1D, dynamiczne J(t)) + sxy."),
        ("A2_xxz_aniso_dyn", "xxz", "chain", 0.25, True, (1.2, 2.6), "Anizotropowy XXZ (Delta=0.25, łańcuch 1D, dynamiczne J(t) wyłączane przed hold) + sxy."),
        ("A2b_xxz_aniso_stat", "xxz", "chain", 0.25, False, (1.2, 2.6), "Anizotropowy XXZ (Delta=0.25, łańcuch 1D, statyczne J aktywne w fazie hold) + sxy."),
        ("A3_lmg_zz_all2all", "ising_zz", "all_to_all", 1.0, True, (1.2, 2.6), "Model LMG (all-to-all ZZ, dynamiczne J(t)) + sxy."),
        ("A4_ising_xx_all2all", "ising_xx", "all_to_all", 1.0, True, (1.1, 2.6), "All-to-all Ising XX (niekomutujący z H_B, dynamiczne J(t)) + sxy."),
        ("A5_pair_xy_all2all", "pair_xy", "all_to_all", 1.0, True, (1.15, 2.2), "Dwuciałowe ładowanie kołowe par (pair_xy, all-to-all, 2*omega_0) + sxy."),
        ("A6_pair_xy_chain", "pair_xy", "chain", 1.0, True, (1.15, 2.2), "Dwuciałowe ładowanie kołowe par (pair_xy, łańcuch 1D) + sxy."),
    ]

    existing = {r["exp_id"] for r in load_experiments_r2(CSV_R2_PATH)}
    for idx, (exp_id, model, topo, delta, dyn_j, tb, notes) in enumerate(specs):
        if exp_id in existing:
            print(f"[{exp_id}] already validated in experiments_round2.csv, skipping.")
            continue
        T_b, st_b, p_b = optimize_interacting_protocol(
            n_qubits=4,
            noise_mode="local",
            model=model,
            topology=topo,
            Delta=delta,
            drive_mode="sxy",
            dynamic_J=dyn_j,
            seed=3100 + idx,
            maxfevals=850,
            powell_maxfev=280,
            T_bounds=tb,
            seed_j0_params=b4["params"] if model != "pair_xy" else None,
        )
        fn = make_interacting_channel_fn(
            n_qubits=4, model=model, topology=topo, Delta=delta, drive_mode="sxy",
            dynamic_J=dyn_j, static_int_amp=st_b, params=p_b,
        )
        validate_and_record_r2(
            exp_id=exp_id,
            track="track_A_models",
            channel_fn=fn,
            T_charge=T_b,
            n_qubits=4,
            noise_mode="local",
            model=model,
            topology=topo,
            Delta=delta,
            drive_mode="sxy",
            dynamic_J=dyn_j,
            static_int_amp=st_b,
            baseline_P_avg=b4["P_avg"],
            baseline_W_hold=b4["W_hold"],
            notes=notes,
            params_dict=p_b,
        )


# ---------------------------------------------------------------------------
# Part 2: N=2..5 Scaling (local noise)
# ---------------------------------------------------------------------------
def run_part_scaling_local() -> None:
    print("=== Track A Part 2: N=2..5 Scaling under local noise ===")
    baselines = load_baselines_r2()
    rows_existing = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}

    scaling: dict[str, dict[str, dict[str, float]]] = {"J0": {}, "lmg_zz": {}, "pair_xy": {}}
    for N in (2, 3, 4, 5):
        b = baselines["local"][str(N)]
        scaling["J0"][str(N)] = {"P_avg": b["P_avg"], "P_peak": b["P_peak"], "W_hold": b["W_hold"], "Gamma_P": 1.0, "Gamma_W": 1.0}

        # lmg_zz
        if N == 4 and "A3_lmg_zz_all2all" in rows_existing:
            r_lmg = rows_existing["A3_lmg_zz_all2all"]
        else:
            maxf = 850 if N <= 4 else 600
            powf = 280 if N <= 4 else 180
            T_b, st_b, p_b = optimize_interacting_protocol(
                n_qubits=N, noise_mode="local", model="ising_zz", topology="all_to_all",
                drive_mode="sxy", dynamic_J=True, seed=3200 + N, maxfevals=maxf, powell_maxfev=powf,
                T_bounds=(1.1, 2.6), seed_j0_params=b["params"],
            )
            fn = make_interacting_channel_fn(
                n_qubits=N, model="ising_zz", topology="all_to_all", drive_mode="sxy", dynamic_J=True, params=p_b,
            )
            r_lmg = validate_and_record_r2(
                exp_id=f"A_scale_lmg_N{N}",
                track="track_A_scaling_local",
                channel_fn=fn,
                T_charge=T_b,
                n_qubits=N,
                noise_mode="local",
                model="ising_zz",
                topology="all_to_all",
                drive_mode="sxy",
                dynamic_J=True,
                baseline_P_avg=b["P_avg"],
                baseline_W_hold=b["W_hold"],
                notes=f"Skalowanie N={N}: LMG ZZ all-to-all (szum lokalny).",
                params_dict=p_b,
            )
        scaling["lmg_zz"][str(N)] = {
            "P_avg": float(r_lmg["P_avg"]),
            "P_peak": float(r_lmg["P_peak"]),
            "W_hold": float(r_lmg["W_hold"]),
            "Gamma_P": float(r_lmg["Gamma_P"]),
            "Gamma_W": float(r_lmg["Gamma_W"]),
            "max_log_neg": float(r_lmg["max_log_neg"]),
        }

        # pair_xy
        if N == 4 and "A5_pair_xy_all2all" in rows_existing:
            r_pair = rows_existing["A5_pair_xy_all2all"]
        else:
            maxf = 950 if N <= 4 else 650
            powf = 300 if N <= 4 else 200
            T_b, st_b, p_b = optimize_interacting_protocol(
                n_qubits=N, noise_mode="local", model="pair_xy", topology="all_to_all",
                drive_mode="sxy", dynamic_J=True, seed=3300 + N, maxfevals=maxf, powell_maxfev=powf, T_bounds=(1.15, 2.2),
            )
            fn = make_interacting_channel_fn(
                n_qubits=N, model="pair_xy", topology="all_to_all", drive_mode="sxy", dynamic_J=True, params=p_b,
            )
            r_pair = validate_and_record_r2(
                exp_id=f"A_scale_pair_N{N}",
                track="track_A_scaling_local",
                channel_fn=fn,
                T_charge=T_b,
                n_qubits=N,
                noise_mode="local",
                model="pair_xy",
                topology="all_to_all",
                drive_mode="sxy",
                dynamic_J=True,
                baseline_P_avg=b["P_avg"],
                baseline_W_hold=b["W_hold"],
                notes=f"Skalowanie N={N}: pair_xy all-to-all (szum lokalny).",
                params_dict=p_b,
            )
        scaling["pair_xy"][str(N)] = {
            "P_avg": float(r_pair["P_avg"]),
            "P_peak": float(r_pair["P_peak"]),
            "W_hold": float(r_pair["W_hold"]),
            "Gamma_P": float(r_pair["Gamma_P"]),
            "Gamma_W": float(r_pair["Gamma_W"]),
            "max_log_neg": float(r_pair["max_log_neg"]),
        }

    # Power-law fits P(N) ~ N^alpha
    Ns = np.array([2.0, 3.0, 4.0, 5.0])
    fits = {}
    for mkey in ("J0", "lmg_zz", "pair_xy"):
        p_avgs = np.array([scaling[mkey][str(int(n))]["P_avg"] for n in Ns])
        p_peaks = np.array([scaling[mkey][str(int(n))]["P_peak"] for n in Ns])
        alpha_avg = float(np.polyfit(np.log(Ns), np.log(p_avgs), 1)[0])
        alpha_peak = float(np.polyfit(np.log(Ns), np.log(p_peaks), 1)[0])
        fits[mkey] = {"alpha_avg": alpha_avg, "alpha_peak": alpha_peak}
        print(f"Scaling fit [{mkey}]: alpha_avg={alpha_avg:.4f}, alpha_peak={alpha_peak:.4f}")

    with open(os.path.join(RESULTS_R2_DIR, "scaling_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"scaling_local": scaling, "fits_local": fits}, f, indent=2)


# ---------------------------------------------------------------------------
# Part 3: Collective Noise & Subradiant DFS (N=2..5)
# ---------------------------------------------------------------------------
def run_part_collective() -> None:
    print("=== Track A Part 3: Collective Noise & Subradiant DFS (N=2..5) ===")
    baselines = load_baselines_r2()
    col_summary: dict[str, dict] = {"pair_fast": {}, "subrad": {}}

    p_subrad_N4 = None
    T_subrad_N4 = None
    p_fast_N4 = None
    T_fast_N4 = None

    for N in (2, 3, 4, 5):
        b = baselines["collective"][str(N)]
        maxf = 850 if N <= 4 else 600
        powf = 260 if N <= 4 else 180

        # 1) Fast symmetric pair_xy charging under collective noise
        T_f, _, p_f = optimize_interacting_protocol(
            n_qubits=N, noise_mode="collective", model="pair_xy", topology="all_to_all",
            drive_mode="sxy", dynamic_J=True, objective="score",
            seed=3400 + N, maxfevals=maxf, powell_maxfev=powf, T_bounds=(1.35, 2.3),
        )
        fn_f = make_interacting_channel_fn(
            n_qubits=N, model="pair_xy", topology="all_to_all", drive_mode="sxy", dynamic_J=True, params=p_f,
        )
        r_f = validate_and_record_r2(
            exp_id=f"A_col_pair_fast_N{N}",
            track="track_A_collective_fast",
            channel_fn=fn_f,
            T_charge=T_f,
            n_qubits=N,
            noise_mode="collective",
            model="pair_xy",
            topology="all_to_all",
            drive_mode="sxy",
            dynamic_J=True,
            baseline_P_avg=b["P_avg"],
            baseline_W_hold=b["W_hold"],
            notes=f"Szum kolektywny N={N}: szybkie ładowanie symetryczne pair_xy + sxy.",
            params_dict=p_f,
        )
        col_summary["pair_fast"][str(N)] = {
            "P_avg": float(r_f["P_avg"]), "W_hold": float(r_f["W_hold"]),
            "Gamma_P": float(r_f["Gamma_P"]), "Gamma_W": float(r_f["Gamma_W"]),
            "dark_rate_end": float(r_f["dark_rate_end"]), "max_log_neg": float(r_f["max_log_neg"]),
        }
        if N == 4:
            p_fast_N4, T_fast_N4 = p_f, T_f

        # 2) Symmetry-breaking subradiant / DFS preparation (maximizing W_hold directly)
        topo_sub = "dimers" if N % 2 == 0 else "chain"
        T_s, _, p_s = optimize_interacting_protocol(
            n_qubits=N, noise_mode="collective", model="ising_zz", topology=topo_sub,
            drive_mode="sublattice_sxy", dynamic_J=True, objective="W_hold",
            seed=3500 + N, maxfevals=1100, powell_maxfev=powf, T_bounds=(1.2, 3.6),
        )
        fn_s = make_interacting_channel_fn(
            n_qubits=N, model="ising_zz", topology=topo_sub, drive_mode="sublattice_sxy", dynamic_J=True, params=p_s,
        )
        r_s = validate_and_record_r2(
            exp_id=f"A_col_subrad_N{N}",
            track="track_A_collective_subrad",
            channel_fn=fn_s,
            T_charge=T_s,
            n_qubits=N,
            noise_mode="collective",
            model="ising_zz",
            topology=topo_sub,
            drive_mode="sublattice_sxy",
            dynamic_J=True,
            baseline_P_avg=b["P_avg"],
            baseline_W_hold=b["W_hold"],
            notes=f"Szum kolektywny N={N}: łamanie symetrii (sublattice A/B + ising_zz/{topo_sub}), maksymalizacja W_hold (stany subradiantne/DFS).",
            params_dict=p_s,
        )
        col_summary["subrad"][str(N)] = {
            "P_avg": float(r_s["P_avg"]), "W_hold": float(r_s["W_hold"]),
            "Gamma_P": float(r_s["Gamma_P"]), "Gamma_W": float(r_s["Gamma_W"]),
            "dark_rate_end": float(r_s["dark_rate_end"]), "max_log_neg": float(r_s["max_log_neg"]),
            "retention": float(r_s["retention"]),
        }
        if N == 4:
            p_subrad_N4, T_subrad_N4 = p_s, T_s

    # Dedicated long-storage DFS experiment at N=4 (trained at tau_hold=6.0, validated at standard tau_hold=2.0)
    b4 = baselines["collective"]["4"]
    T_dfs, _, p_dfs = optimize_interacting_protocol(
        n_qubits=4, noise_mode="collective", model="ising_zz", topology="dimers",
        drive_mode="sublattice_sxy", dynamic_J=True, objective="W_hold", tau_hold_opt=6.0,
        seed=3599, maxfevals=1200, powell_maxfev=300, T_bounds=(1.2, 3.8),
    )
    fn_dfs = make_interacting_channel_fn(
        n_qubits=4, model="ising_zz", topology="dimers", drive_mode="sublattice_sxy", dynamic_J=True, params=p_dfs,
    )
    validate_and_record_r2(
        exp_id="A_col_dfs_long_N4",
        track="track_A_collective_subrad",
        channel_fn=fn_dfs,
        T_charge=T_dfs,
        n_qubits=4,
        noise_mode="collective",
        model="ising_zz",
        topology="dimers",
        drive_mode="sublattice_sxy",
        dynamic_J=True,
        baseline_P_avg=b4["P_avg"],
        baseline_W_hold=b4["W_hold"],
        notes="Szum kolektywny N=4: optymalizacja W_hold dla długiego przechowywania (tau_hold_opt=6.0) w podprzestrzeni DFS.",
        params_dict=p_dfs,
    )

    # Long holding diagnostic at N=4 (tau_hold = 6.0)
    p_b4 = b4["params"]
    fn_b4 = make_sxy_crab_channels(
        p_b4["omega_d"], p_b4["phase"], p_b4["chirp"], p_b4["cx"], p_b4["cy"],
        p_b4["freqs"], p_b4["ax"], p_b4["bx"], p_b4["ay"], p_b4["by"], hard_cap=True,
    )
    sim_b4_long = simulate_round2(
        fn_b4, float(b4["T_charge"]), n_qubits=4, noise_mode="collective", model="none",
        tau_hold=6.0, n_charge=160, n_hold=120, compute_entanglement=False, store_states=False,
    )
    fn_f4 = make_interacting_channel_fn(
        n_qubits=4, model="pair_xy", topology="all_to_all", drive_mode="sxy", dynamic_J=True, params=p_fast_N4,
    )
    sim_f4_long = simulate_round2(
        fn_f4, float(T_fast_N4), n_qubits=4, noise_mode="collective", model="pair_xy", topology="all_to_all",
        tau_hold=6.0, n_charge=160, n_hold=120, compute_entanglement=False, store_states=False,
    )
    fn_s4 = make_interacting_channel_fn(
        n_qubits=4, model="ising_zz", topology="dimers", drive_mode="sublattice_sxy", dynamic_J=True, params=p_subrad_N4,
    )
    sim_s4_long = simulate_round2(
        fn_s4, float(T_subrad_N4), n_qubits=4, noise_mode="collective", model="ising_zz", topology="dimers",
        drive_mode="sublattice_sxy", tau_hold=6.0, n_charge=160, n_hold=120, compute_entanglement=False, store_states=False,
    )
    sim_dfs_long = simulate_round2(
        fn_dfs, float(T_dfs), n_qubits=4, noise_mode="collective", model="ising_zz", topology="dimers",
        drive_mode="sublattice_sxy", tau_hold=6.0, n_charge=160, n_hold=120, compute_entanglement=False, store_states=False,
    )
    np.savez_compressed(
        os.path.join(RESULTS_R2_DIR, "collective_long_hold_N4.npz"),
        t_b4=sim_b4_long["t_full"], W_b4=sim_b4_long["W_full"], T_b4=float(b4["T_charge"]),
        t_f4=sim_f4_long["t_full"], W_f4=sim_f4_long["W_full"], T_f4=float(T_fast_N4),
        t_s4=sim_s4_long["t_full"], W_s4=sim_s4_long["W_full"], T_s4=float(T_subrad_N4),
        t_d4=sim_dfs_long["t_full"], W_d4=sim_dfs_long["W_full"], T_d4=float(T_dfs),
    )
    print(
        f"Long-hold diagnostic (N=4, tau_hold=6.0): "
        f"J0 W(6)={sim_b4_long['metrics']['W_hold']:.4f}, "
        f"pair_fast W(6)={sim_f4_long['metrics']['W_hold']:.4f}, "
        f"subrad W(6)={sim_s4_long['metrics']['W_hold']:.4f}, "
        f"dfs_long W(6)={sim_dfs_long['metrics']['W_hold']:.4f}"
    )

    with open(os.path.join(RESULTS_R2_DIR, "collective_summary.json"), "w", encoding="utf-8") as f:
        json.dump(col_summary, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, choices=["models", "scaling_local", "collective"])
    args = parser.parse_args()
    t0 = time.perf_counter()
    if args.part == "models":
        run_part_models()
    elif args.part == "scaling_local":
        run_part_scaling_local()
    elif args.part == "collective":
        run_part_collective()
    print(f"Track A --part {args.part} finished in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
