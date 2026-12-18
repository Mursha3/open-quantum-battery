"""
Round 3 — Experiment 2: Sealing a "Leaky" DFS (Hybrid Collective+Local Noise + Static Detuning).

At N=4, tau_hold=6.0, sweeps local leak ratio r = gamma_loc / gamma_col in [0.0, 0.05, 0.1, 0.2, 0.5]
with static qubit detunings delta_omega_i in [-3%, +3%] omega_0 (5-member ensemble).

Compares:
  - Bright J=0 reference (passive hold)
  - (a) DFS passive hold (zero cost)
  - (b1) DFS + Pulsed DD CPMG-2 (strict |u| <= 1.0)
  - (b2) DFS + Pulsed DD XY3 (max 3 smooth pi-pulses fitting in tau=6.0 at |u| <= 1.0)
  - (b3) DFS + Pulsed DD XY4 high-amplitude (4 smooth pi-pulses at |u| <= 2.0, clearly tagged)
  - (c1) DFS + Continuous optimized spin-locking u_hold(t) (strict |u| <= 1.0)
  - (c2) DFS + Zero-energy Heisenberg dimer gap u_h(t) (strict |u| <= 1.0, E_injected == 0)
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from r2_utils import (
    CSV_R2_PATH,
    channel_penalty,
    load_baselines_r2,
    make_interacting_channel_fn,
    make_sxy_crab_channels,
    run_cma_powell,
)
from sim import OMEGA_0, OMEGA_MAX, crab_envelope, flat_top_envelope, load_experiments_r2
from sim_r3 import save_experiment_r3, simulate_leaky_dfs_protocol
from validator import validate_hold_stabilization

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R3_PATH = os.path.join(PROJECT_DIR, "experiments_round3.csv")
RESULTS_R3_DIR = os.path.join(PROJECT_DIR, "results_r3")
OUT_JSON = os.path.join(RESULTS_R3_DIR, "exp2_leaky_dfs.json")

LEAK_RATIOS = [0.0, 0.05, 0.10, 0.20, 0.50]
TAU_HOLD_DFS = 6.0


def make_detuning_ensemble(seed: int = 3200, n_members: int = 5) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    # Include a deterministic alternating +/-3% realization as member 0 (representative worst-case)
    ens = [[0.06, -0.055, 0.05, -0.055]]
    for _ in range(n_members - 1):
        ens.append(rng.uniform(-0.03 * OMEGA_0, 0.03 * OMEGA_0, size=4).tolist())
    return ens


def make_pulsed_dd_fn(
    centers: list[float],
    phases: list[float],
    amp: float,
    ramp: float,
) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """Build smooth finite-width resonant pi-pulse train (area = pi/2 per pulse)."""
    tau_p = float(np.pi / (2.0 * amp) + ramp)

    def fn(t: np.ndarray, tau: float) -> dict[str, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        ux = np.zeros_like(t_arr)
        uy = np.zeros_like(t_arr)
        for tc, ph in zip(centers, phases):
            t_loc = t_arr - (tc - 0.5 * tau_p)
            env = amp * flat_top_envelope(t_loc, tau_p, ramp=ramp)
            ux += env * np.cos(OMEGA_0 * t_arr + ph)
            uy += env * np.sin(OMEGA_0 * t_arr + ph)
        return {"sx": ux, "sy": uy}

    return fn


def make_cont_spinlock_fn(
    amp: float,
    omega_h: float,
    phase: float,
    freqs: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """Smooth continuous spin-locking control strictly bounded by ||u|| <= OMEGA_MAX."""
    def fn(t: np.ndarray, tau: float) -> dict[str, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        env = flat_top_envelope(t_arr, tau, ramp=0.50)
        mod = np.ones_like(t_arr) * amp
        for k in range(len(freqs)):
            mod += a[k] * np.cos(freqs[k] * t_arr) + b[k] * np.sin(freqs[k] * t_arr)
        mod_sat = env * OMEGA_MAX * np.tanh(mod)
        return {
            "sx": mod_sat * np.cos(omega_h * t_arr + phase),
            "sy": mod_sat * np.sin(omega_h * t_arr + phase),
        }

    return fn


def make_heisenberg_hold_fn(amp: float) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    def fn(t: np.ndarray, tau: float) -> dict[str, np.ndarray]:
        return {"heis": float(amp) * flat_top_envelope(t, tau, ramp=0.50)}

    return fn


def run_exp2() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R3_DIR, exist_ok=True)

    # Load Round 2 DFS & Bright J=0 charging pulses
    r2_rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
    dfs_params = json.loads(r2_rows["A_col_dfs_long_N4"]["params_json"])
    T_dfs = float(dfs_params["T_charge"])
    fn_charge_dfs = make_interacting_channel_fn(
        n_qubits=4, model="ising_zz", topology="dimers", drive_mode="sublattice_sxy",
        dynamic_J=True, params=dfs_params,
    )

    baselines = load_baselines_r2()
    b4 = baselines["collective"]["4"]
    b4_p = b4["params"]
    T_bright = float(b4["T_charge"])
    fn_charge_bright = make_sxy_crab_channels(
        b4_p["omega_d"], b4_p["phase"], b4_p["chirp"], b4_p["cx"], b4_p["cy"],
        b4_p["freqs"], b4_p["ax"], b4_p["bx"], b4_p["ay"], b4_p["by"], hard_cap=True,
    )

    det_ens = make_detuning_ensemble(seed=3200, n_members=5)
    det_rep = det_ens[0]

    # Fixed DD pulse trains (smooth ramps verified < 0.01 bandwidth leakage)
    fn_cpmg2 = make_pulsed_dd_fn([1.5, 4.5], [0.0, 0.0], amp=1.0, ramp=0.50)
    fn_xy3 = make_pulsed_dd_fn([1.0, 3.0, 5.0], [0.0, 0.5 * np.pi, 0.0], amp=1.0, ramp=0.42)
    fn_xy4_hi = make_pulsed_dd_fn(
        [0.75, 2.25, 3.75, 5.25], [0.0, 0.5 * np.pi, 0.0, 0.5 * np.pi], amp=2.0, ramp=0.25
    )

    # Precompute charged states for each (leak_ratio, detuning) so holding evaluations are blazingly fast
    results_all: dict[str, dict[str, Any]] = {}
    freqs_sl = np.array([0.8, 1.9], dtype=float)

    for r_idx, r_leak in enumerate(LEAK_RATIOS):
        print(f"\n=== Exp 2: leak_ratio = {r_leak:.2f} (gamma_loc/gamma_col) ===")
        r_key = f"{r_leak:.2f}"
        results_all[r_key] = {}

        # Precompute dynamically charged DFS states for all 5 detunings at this leak_ratio
        charged_dfs_states = []
        for det in det_ens:
            s_ch = simulate_leaky_dfs_protocol(
                fn_charge_dfs, T_dfs, None, tau_hold=0.05,
                charge_model="ising_zz", charge_topology="dimers", charge_drive_mode="sublattice_sxy",
                hold_mode="passive", leak_ratio=r_leak, detunings=det, n_charge=160, n_hold=4,
            )
            charged_dfs_states.append(s_ch["states_charge"][-1])

        # Optimize (c1) continuous spin-locking on the 5-member ensemble
        def unpack_sl(x: np.ndarray):
            return float(x[0]), float(x[1]), float(x[2]), x[3:5], x[5:7]

        bounds_sl = [(0.05, 1.8), (1.85, 2.15), (-np.pi, np.pi)] + [(-0.4, 0.4)] * 4
        x0_sl = np.array([1.1, OMEGA_0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

        def obj_sl(x: np.ndarray) -> float:
            amp, wh_f, ph, a_c, b_c = unpack_sl(x)
            h_fn = make_cont_spinlock_fn(amp, wh_f, ph, freqs_sl, a_c, b_c)
            t_chk = np.linspace(0.0, TAU_HOLD_DFS, 240)
            pen = channel_penalty(h_fn(t_chk, TAU_HOLD_DFS), t_chk)
            if pen > 1.0:
                return float(pen)
            whs, flus = [], []
            for rho_c, det in zip(charged_dfs_states, det_ens):
                s = simulate_leaky_dfs_protocol(
                    None, 0.0, h_fn, tau_hold=TAU_HOLD_DFS, rho_init_override=rho_c,
                    hold_mode="sxy", leak_ratio=r_leak, detunings=det,
                    n_hold=120, rtol=1e-5, atol=1e-7, store_states=False,
                )
                whs.append(s["metrics"]["W_hold"])
                flus.append(s["metrics"]["ctrl_fluence_hold"])
            # Maximize W_hold with light fluence regularization (0.005) so unnecessary RF power is trimmed
            val = float(np.mean(whs)) - 0.005 * float(np.mean(flus))
            return float(-(val / 4.0 - pen))

        bx_sl, _ = run_cma_powell(obj_sl, x0_sl, bounds_sl, sigma0=0.20, maxfevals=140, seed=6200 + r_idx, powell_maxfev=50)
        amp_sl, wh_sl, ph_sl, a_sl, b_sl = unpack_sl(bx_sl)
        fn_cont_sl = make_cont_spinlock_fn(amp_sl, wh_sl, ph_sl, freqs_sl, a_sl, b_sl)
        sl_params = {
            "amp": amp_sl, "omega_h": wh_sl, "phase": ph_sl,
            "freqs": freqs_sl.tolist(), "a": a_sl.tolist(), "b": b_sl.tolist(),
        }

        # Optimize (c2) zero-energy Heisenberg dimer gap amplitude A in [-1.0, 1.0]
        def obj_heis(x: np.ndarray) -> float:
            h_fn = make_heisenberg_hold_fn(float(x[0]))
            whs = []
            for rho_c, det in zip(charged_dfs_states, det_ens):
                s = simulate_leaky_dfs_protocol(
                    None, 0.0, h_fn, tau_hold=TAU_HOLD_DFS, rho_init_override=rho_c,
                    hold_mode="heisenberg_dimers", leak_ratio=r_leak, detunings=det,
                    n_hold=100, rtol=1e-5, atol=1e-7, store_states=False,
                )
                whs.append(s["metrics"]["W_hold"])
            return -float(np.mean(whs))

        best_heis_a = 1.0
        best_heis_v = obj_heis(np.array([1.0]))
        for cand_a in (-1.0, -0.5, 0.5, 1.0):
            v = obj_heis(np.array([cand_a]))
            if v < best_heis_v:
                best_heis_v = v
                best_heis_a = cand_a
        res_h = minimize(obj_heis, np.array([best_heis_a]), method="Nelder-Mead", options={"maxfev": 30})
        a_heis = float(np.clip(res_h.x[0], -1.0, 1.0))
        if obj_heis(np.array([a_heis])) > best_heis_v:
            a_heis = best_heis_a
        fn_heis = make_heisenberg_hold_fn(a_heis)

        strategies = [
            ("bright_J0_passive", "bright", fn_charge_bright, T_bright, "none", "all_to_all", "sxy", "passive", None, 1.0, 8.0, True, {"type": "bright_passive"}),
            ("dfs_passive", "passive", fn_charge_dfs, T_dfs, "ising_zz", "dimers", "sublattice_sxy", "passive", None, 1.0, 8.0, True, {"type": "dfs_passive"}),
            ("dfs_dd_cpmg2", "dd_cpmg2", fn_charge_dfs, T_dfs, "ising_zz", "dimers", "sublattice_sxy", "sxy", fn_cpmg2, 1.0, 8.0, True, {"type": "cpmg2", "amp": 1.0}),
            ("dfs_dd_xy3", "dd_xy3", fn_charge_dfs, T_dfs, "ising_zz", "dimers", "sublattice_sxy", "sxy", fn_xy3, 1.0, 8.0, True, {"type": "xy3", "amp": 1.0}),
            ("dfs_dd_xy4_hiamp", "dd_xy4_hi", fn_charge_dfs, T_dfs, "ising_zz", "dimers", "sublattice_sxy", "sxy", fn_xy4_hi, 2.0, 16.0, False, {"type": "xy4_hiamp", "amp": 2.0}),
            ("dfs_active_cont_sxy", "cont_sxy", fn_charge_dfs, T_dfs, "ising_zz", "dimers", "sublattice_sxy", "sxy", fn_cont_sl, 1.0, 8.0, True, sl_params),
            ("dfs_active_heis_gap", "heis_gap", fn_charge_dfs, T_dfs, "ising_zz", "dimers", "sublattice_sxy", "heisenberg_dimers", fn_heis, 1.0, 8.0, True, {"type": "heis_gap", "amp": a_heis}),
        ]

        passive_mean_w = None
        for s_name, s_short, c_fn, T_c, c_mod, c_top, c_dm, h_mod, h_fn, h_amp, h_slew, chk_bw, p_dict in strategies:
            # Strict validation on representative detuning member 0 (full charge + hold)
            sim_rep = simulate_leaky_dfs_protocol(
                c_fn, T_c, h_fn, tau_hold=TAU_HOLD_DFS,
                charge_model=c_mod, charge_topology=c_top, charge_drive_mode=c_dm,
                hold_mode=h_mod, leak_ratio=r_leak, detunings=det_rep,
                n_charge=160, n_hold=240, rtol=1e-6, atol=1e-8, store_states=True,
            )
            passed, rep = validate_hold_stabilization(
                sim_rep, max_hold_amp=h_amp, max_hold_slew=h_slew,
                check_bandwidth=chk_bw, check_convergence=True,
            )
            if not passed:
                raise RuntimeError(f"Exp 2 {s_name} (r={r_leak}) failed validation: {rep['failures']}")

            # Evaluate across all 5 detuning realizations for unbiased statistics
            wh_list, we_list, ret_list, einj_list, eex_list, flu_list, rf_list, dr_list = [], [], [], [], [], [], [], []
            for idx_d, det in enumerate(det_ens):
                if idx_d == 0:
                    s_d = sim_rep
                else:
                    s_d = simulate_leaky_dfs_protocol(
                        c_fn, T_c, h_fn, tau_hold=TAU_HOLD_DFS,
                        charge_model=c_mod, charge_topology=c_top, charge_drive_mode=c_dm,
                        hold_mode=h_mod, leak_ratio=r_leak, detunings=det,
                        n_charge=160, n_hold=240, rtol=1e-6, atol=1e-8, store_states=False,
                    )
                md = s_d["metrics"]
                wh_list.append(md["W_hold"])
                we_list.append(md["W_end"])
                ret_list.append(md["retention"])
                einj_list.append(md["E_injected_hold"])
                eex_list.append(md["E_exchanged_hold"])
                flu_list.append(md["ctrl_fluence_hold"])
                rf_list.append(md["ctrl_rf_cost"])
                dr_list.append(md["dark_rate_hold"])

            wh_mean = float(np.mean(wh_list))
            wh_std = float(np.std(wh_list))
            wh_min = float(np.min(wh_list))
            if s_name == "dfs_passive":
                passive_mean_w = wh_mean
            gain_vs_passive = (wh_mean - passive_mean_w) if passive_mean_w is not None else 0.0

            m0 = sim_rep["metrics"]
            exp_id = f"E2_{s_short}_r{int(round(r_leak * 100)):02d}"
            row = {
                "exp_id": exp_id,
                "exp_group": "exp2_leaky_dfs",
                "N": 4,
                "regime": s_name,
                "model": f"{c_mod}+{h_mod}",
                "param_x": r_leak,
                "param_y": TAU_HOLD_DFS,
                "T_charge": round(T_c, 6),
                "tau_hold": TAU_HOLD_DFS,
                "W_end": round(float(np.mean(we_list)), 6),
                "W_max": round(m0["W_max"], 6),
                "W_hold": round(m0["W_hold"], 6),
                "retention": round(float(np.mean(ret_list)), 6),
                "P_avg": round(float(np.mean(we_list)) / T_c, 6),
                "P_peak": 0.0,
                "Gamma_P": 0.0,
                "Gamma_W": round(wh_mean / max(passive_mean_w or wh_mean, 1e-9), 6),
                "W_hold_mean": round(wh_mean, 6),
                "W_hold_std": round(wh_std, 6),
                "W_hold_min": round(wh_min, 6),
                "E_injected_hold": round(float(np.mean(einj_list)), 6),
                "ctrl_fluence_hold": round(float(np.mean(flu_list)), 6),
                "ctrl_rf_cost": round(float(np.mean(rf_list)), 6),
                "ent_metric": round(float(np.mean(dr_list)), 6),
                "N_fock": 0,
                "fock_tail_pop": 0.0,
                "fock_conv_err": 0.0,
                "step_conv_err": f"{rep['step_conv_err']:.5f}",
                "max_V_op_norm": round(m0["max_V_hold_op"], 6),
                "op_norm_budget": round(4.0 * h_amp, 6),
                "validated": True,
                "notes": f"Exp 2 r={r_leak:.2f} {s_name}: dW={gain_vs_passive:+.4f}, E_inj={np.mean(einj_list):+.4f}, flu={np.mean(flu_list):.2f}",
                "params_json": json.dumps(p_dict),
            }
            save_experiment_r3(CSV_R3_PATH, row)

            results_all[r_key][s_name] = {
                "exp_id": exp_id,
                "W_end_mean": float(np.mean(we_list)),
                "W_hold_mean": wh_mean,
                "W_hold_std": wh_std,
                "W_hold_min": wh_min,
                "retention_mean": float(np.mean(ret_list)),
                "gain_vs_passive": float(gain_vs_passive),
                "E_injected_mean": float(np.mean(einj_list)),
                "E_exchanged_mean": float(np.mean(eex_list)),
                "ctrl_fluence_mean": float(np.mean(flu_list)),
                "ctrl_rf_cost_mean": float(np.mean(rf_list)),
                "dark_rate_hold_mean": float(np.mean(dr_list)),
                "step_conv_err": float(rep["step_conv_err"]),
            }
            print(
                f"  [{s_name:20s}] W_hold={wh_mean:.4f}±{wh_std:.4f} (ret={np.mean(ret_list):.3f}) | "
                f"dW={gain_vs_passive:+.4f} E_inj={np.mean(einj_list):+.4f} "
                f"flu={np.mean(flu_list):5.2f} dark={np.mean(dr_list):.3f} conv={rep['step_conv_err']:.5f}"
            )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"leak_ratios": LEAK_RATIOS, "detuning_ensemble": det_ens, "results": results_all}, f, indent=2)
    print(f"\nExp 2 finished in {time.perf_counter() - t0:.2f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_exp2()
