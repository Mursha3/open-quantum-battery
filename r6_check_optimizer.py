"""
Check of the Round 6 crossover: does it depend on how hard the discharge pulses were optimized?

Round 6 Task 1 tuned the `bright_J0` 2-qubit discharge with 2 restarts and 55 iterations per
candidate, and reused one Round 5 discharge pulse for `af_dimer_50`. Here BOTH batteries get the same
optimizer, pulse basis, power, slew and bandwidth limits, T_dis candidates and iteration limit
(300 iterations, re-tuned for every storage time). Same hardware ensembles: pulses are tuned on
4 training realizations (seed 5100) and scored on 50 separate test realizations (seed 5200).

Usage:
  python r6_check_optimizer.py              # re-score the stored pulses (about 1-3 min)
  python r6_check_optimizer.py --optimize   # search for the pulses again (about 25 min on 10 processes)

Pulse search gives a lower bound on the extractable work, so the crossover is an estimate.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from r2_utils import CSV_R2_PATH, channel_penalty, make_sxy_crab_channels
from r5_stage2_full_cycle import (
    CROSS_RATIO_HW, DELTA_GAP_HW, DJ_GAP_HW, LEAK_RATIO, TAU_RAMP, _build_charge_fn, make_hardware_ensemble,
)
from r5_stage3_pareto import _interp_crossover
from sim import DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, OMEGA_0, _build_battery_hamiltonian_with_disorder, load_experiments_r2
from sim_r4 import build_gap_hamiltonian
from sim_r5 import get_thermal_hybrid_c_ops, simulate_full_battery_cycle
from sim_r6 import make_fourier_dimer_2q_fn, optimize_open_grape_dimer_2q

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(ROOT, "results_r6", "optimizer_check.json")
T_RATIOS = (0.0, 0.15)
TAUS = (1.0, 2.0, 3.0, 4.0)
TD_CANDIDATES = (2.4, 3.2, 3.4)
N_SEEDS = {"bright_J0_2q": 6, "af_dimer_50": 2}
KEYS = ("sx_A", "sy_A", "sx_B", "sy_B", "int")
N_PROC = min(10, os.cpu_count() or 1)

with open(os.path.join(ROOT, "results_r5", "stage2_full_cycle.json"), "r", encoding="utf-8") as _f:
    S2 = json.load(_f)
J_STAR = float(S2["J_gap_star"])
TRAIN = make_hardware_ensemble(seed=5100, n_members=8)
TEST = make_hardware_ensemble(seed=5200, n_members=50)
B1 = json.loads({r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}["B1_robust_J0_sxy"]["params_json"])


def run_cycle(name: str, tr: float, tau: float, det: Any, bond_u: Any, dis_fn: Any, Td: float, **kw: Any) -> dict[str, Any]:
    """One full charge / hold / discharge cycle with the Round 6 Task 1 settings."""
    if name == "bright_J0_2q":
        fc = make_sxy_crab_channels(
            B1["omega_d"], B1["phase"], B1["chirp"], B1["cx"], B1["cy"],
            B1["freqs"], B1["ax"], B1["bx"], B1["ay"], B1["by"], hard_cap=True,
        )
        Tc, c_mode, H_gap, ramp, me = float(B1["T_charge"]), "sxy", None, 0.0, "local"
    else:
        cfg = S2["pulses"][f"{tr:.2f}"]["dfs_charge"]
        fc, Tc, c_mode, ramp, me = _build_charge_fn(cfg), float(cfg["T_charge"]), "dimer_dfs", TAU_RAMP, "global_unified"
        H_gap = build_gap_hamiltonian(
            4, topology="dimers", J_gap=J_STAR, Delta_gap=DELTA_GAP_HW,
            bond_scales=[1.0 + DJ_GAP_HW * float(u) for u in bond_u], J_cross=CROSS_RATIO_HW * J_STAR,
        )
    return simulate_full_battery_cycle(
        fc, Tc, dis_fn, Td, charge_drive_mode=c_mode, dis_drive_mode="dimer_dfs",
        H_gap=H_gap, tau_ramp=ramp, tau_hold=tau, detunings=det, leak_ratio=LEAK_RATIO,
        T_ratio=tr, phi_spectrum="one_over_f", hold_me_mode=me, store_states=False, **kw,
    )


def zero_pulse(t: np.ndarray, _Td: float) -> dict[str, np.ndarray]:
    return {k: np.zeros_like(np.asarray(t, dtype=float)) for k in KEYS}


def optimize_job(job: tuple[str, float, float, float, int]) -> tuple[tuple, dict[str, Any] | None]:
    name, tr, tau, Td, seed = job
    states = []
    for det, bu in zip(TRAIN["detunings"][:4], TRAIN["bond_u"][:4]):
        cyc = run_cycle(name, tr, tau, det, bu, zero_pulse, 0.5, n_charge=81, n_ramp=11, n_hold=61, n_dis=15, rtol=1e-7, atol=1e-9)
        HB, Hmat, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
        states.append((cyc["rho_unlocked"], HB, Hmat))
    c_ops = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, LEAK_RATIO, tr, 4), [])
    try:
        _, _, meta = optimize_open_grape_dimer_2q(
            states, c_ops, Td_candidates=(Td,), n_harm=7, n_steps=42, n_restarts=1, maxiter=300, seed=seed,
        )
    except RuntimeError:  # this start point gave no pulse within the smoothness limits
        return job, None
    return job, meta


def score_job(args: tuple[str, float, float, dict[str, Any], int]) -> tuple[float, float, float, float, float]:
    name, tr, tau, pulse, i = args
    fn = make_fourier_dimer_2q_fn(np.array(pulse["coeffs"]), scale=pulse["scale"])
    m = run_cycle(name, tr, tau, TEST["detunings"][i], TEST["bond_u"][i], fn, pulse["Td"])["metrics"]
    return m["W_extracted"], m["W_hold_erg"], m["eta_RT"], m["first_law_err"], m["max_V_dis_op"]


def main() -> None:
    t0 = time.perf_counter()
    points = [(n, tr, tau) for n in N_SEEDS for tr in T_RATIOS for tau in TAUS]
    with ProcessPoolExecutor(N_PROC) as ex:
        if "--optimize" in sys.argv:
            jobs = [(*p, Td, 9000 + 31 * s) for p in points for Td in TD_CANDIDATES for s in range(N_SEEDS[p[0]])]
            pulses: dict[tuple, dict[str, Any]] = {}
            for job, meta in ex.map(optimize_job, jobs):
                p = job[:3]
                if meta and (p not in pulses or meta["train_W_extracted"] > pulses[p]["train_W_extracted"]):
                    pulses[p] = meta
        else:
            with open(OUT_JSON, "r", encoding="utf-8") as f:
                pulses = {(r["battery"], r["T_ratio"], r["tau_hold"]): r["pulse"] for r in json.load(f)["points"]}

        rows = []
        for p in points:
            pulse = pulses[p]
            t = np.linspace(0.0, pulse["Td"], 151)
            pen = float(channel_penalty(make_fourier_dimer_2q_fn(np.array(pulse["coeffs"]), scale=pulse["scale"])(t, pulse["Td"]), t))
            v = np.array(list(ex.map(score_job, [(*p, pulse, i) for i in range(50)])))
            if pen > 0.0 or v[:, 3].max() >= 1e-5 or v[:, 4].max() > 4.0 + 1e-6:
                raise RuntimeError(f"{p}: pulse limits or first law violated (penalty={pen:.2e})")
            rows.append({
                "battery": p[0], "T_ratio": p[1], "tau_hold": p[2],
                "W_extracted_mean": float(v[:, 0].mean()), "W_extracted_std": float(v[:, 0].std()),
                "W_hold_erg_mean": float(v[:, 1].mean()), "eta_RT_mean": float(v[:, 2].mean()),
                "max_first_law_err": float(v[:, 3].max()), "max_V_dis_op": float(v[:, 4].max()), "pulse": pulse,
            })
            r = rows[-1]
            print(f"{p[0]:13s} T={p[1]:.2f} tau={p[2]:.0f} | W_ext={r['W_extracted_mean']:.3f}±{r['W_extracted_std']:.3f} | eta_RT={100 * r['eta_RT_mean']:.1f}%", flush=True)

    cross = {}
    for tr in T_RATIOS:
        y = {n: [r["W_extracted_mean"] for r in rows if r["battery"] == n and r["T_ratio"] == tr] for n in N_SEEDS}
        cross[f"{tr:.2f}"] = _interp_crossover(list(TAUS), y["af_dimer_50"], y["bright_J0_2q"])
        print(f"T={tr:.2f}: crossover tau = {cross[f'{tr:.2f}']:.2f}")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"crossovers": cross, "points": rows}, f, indent=1)
    print(f"Finished in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
