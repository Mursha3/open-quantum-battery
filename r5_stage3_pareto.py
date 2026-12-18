"""
Round 5 — Stage 3: Capacity vs Efficiency Pareto Frontier & Exact tau_crossover.

Sweeps tau_hold in [1.0, 2.0, 4.0, 6.0, 10.0, 15.0] at BOTH T_ratio = 0.0 and T_ratio = 0.15
(N=4, r_leak=0.10, one_over_f hold spectrum, first 15 hardware realizations of seed=5200)
across 5 full 5-stage cycles:
  1. af_dimer_50   (~50% capacity, |S>x|S> + +J_gap* Lock/Hold/Unlock)
  2. dfs_passive_50 (~50% capacity, |S>x|S>, J_gap=0 reference)
  3. hybrid_65     (~65% capacity: Dimer (0,1) singlet + +J_gap* lock; Dimer (2,3) ~80% bright)
  4. hybrid_75     (~75% capacity: Dimer (0,1) singlet + +J_gap* lock; Dimer (2,3) ~100% bright |ee>)
  5. bright_J0_100 (~100% capacity, sxy Charge & per-tau_hold tuned sxy Discharge)

Determines exact interpolated tau_crossover where 50% AF-Dimer & Hybrid-75 overtake
100% Bright J=0 in BOTH real extracted work W_extracted AND theoretical ergotropy W_hold_erg.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from r2_utils import CSV_R2_PATH, channel_penalty, make_sxy_crab_channels, run_cma_powell
from r5_stage2_full_cycle import (
    CROSS_RATIO_HW,
    DELTA_GAP_HW,
    DJ_GAP_HW,
    LEAK_RATIO,
    TAU_RAMP,
    _build_charge_fn,
    make_degen_dfs_pulse_fn,
    make_hardware_ensemble,
    make_simple_sxy_dis_fn,
)
from sim import DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, OMEGA_0, OMEGA_MAX, _build_battery_hamiltonian_with_disorder, crab_envelope, flat_top_envelope, load_experiments_r2
from sim_r4 import build_gap_hamiltonian
from sim_r5 import (
    _project_op_norm,
    _resolve_drive_ops,
    _run_spline_drive_stage,
    get_hybrid_dimer_operators,
    get_thermal_hybrid_c_ops,
    make_hybrid_asym_channel_fn,
    save_experiment_r5,
    simulate_full_battery_cycle,
    thermal_gibbs_state,
)
from validator import validate_round5_cycle

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R5_PATH = os.path.join(PROJECT_DIR, "experiments_round5.csv")
RESULTS_R5_DIR = os.path.join(PROJECT_DIR, "results_r5")
S2_JSON = os.path.join(RESULTS_R5_DIR, "stage2_full_cycle.json")
OUT_JSON = os.path.join(RESULTS_R5_DIR, "stage3_pareto.json")

TAU_HOLDS = [1.0, 2.0, 4.0, 6.0, 10.0, 15.0]
N_EVAL = 15


def _interp_crossover(taus: list[float], y_dimer: list[float], y_bright: list[float]) -> float | None:
    """Linearly interpolate first tau where y_dimer >= y_bright (after starting below)."""
    diff = [yd - yb for yd, yb in zip(y_dimer, y_bright)]
    if diff[0] >= 0.0:
        return float(taus[0])
    for i in range(len(taus) - 1):
        if diff[i] < 0.0 and diff[i + 1] >= 0.0:
            frac = (-diff[i]) / max(diff[i + 1] - diff[i], 1e-12)
            return float(taus[i] + frac * (taus[i + 1] - taus[i]))
    return None


def _build_hybrid_charge_fn(charge_dfs_cfg: dict[str, Any], bright_params: dict[str, Any]) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """Use robust singlet drive on Dimer (0,1) + controlled excitation on Dimer (2,3)."""
    v_ops = get_hybrid_dimer_operators(n_qubits=4)
    p = charge_dfs_cfg["params"]
    amp_b = float(bright_params["amp"])
    wd_b = float(bright_params["wd"])
    ph_b = float(bright_params["phase"])

    if charge_dfs_cfg["kind"] == "degen":
        w_res = float(p["w_res"])
        ph = float(p["phase"])
        cx, cy, c_int = float(p["cx"]), float(p["cy"]), float(p["c_int"])
        ax1, bx1 = float(p["ax1"]), float(p["bx1"])
        ay1, by1 = float(p["ay1"]), float(p["by1"])
        ai1, bi1 = float(p["ai1"]), float(p["bi1"])
        f1, f2 = float(p.get("f1", 1.15)), float(p.get("f2", 2.35))

        def fn(t: np.ndarray, T_c: float) -> dict[str, np.ndarray]:
            t_arr = np.asarray(t, dtype=float)
            env = crab_envelope(t_arr, T_c)
            env_int = flat_top_envelope(t_arr, T_c, ramp=0.18 * T_c)
            arg = w_res * t_arr + ph
            rx = (cx * np.cos(arg) + ax1 * np.cos(f1 * t_arr) + bx1 * np.sin(f1 * t_arr)) * env
            ry = (cy * np.sin(arg) + ay1 * np.cos(f2 * t_arr) + by1 * np.sin(f2 * t_arr)) * env
            ci = 2.0 * (c_int + ai1 * np.cos(f1 * t_arr) + bi1 * np.sin(f1 * t_arr)) * env_int
            ch = {
                "sx_0": rx, "sy_0": ry,
                "sx_1": -rx, "sy_1": -ry,
                "zz_01": ci,
                "sx_23": amp_b * env * np.cos(wd_b * t_arr + ph_b),
                "sy_23": amp_b * env * np.sin(wd_b * t_arr + ph_b),
            }
            return _project_op_norm(ch, v_ops, n_qubits=4, op_norm_margin=0.996)

        return fn

    # Fallback R2 sublattice DFS parameters scaled to single dimer
    dfs2_p = dict(p)
    dfs2_p["c_int"] = 2.0 * float(p["c_int"])
    dfs2_p["a_int"] = [2.0 * float(v) for v in p["a_int"]]
    dfs2_p["b_int"] = [2.0 * float(v) for v in p["b_int"]]
    br_p = {
        "omega_d": wd_b, "phase": ph_b, "chirp": 0.0, "cx": amp_b, "cy": amp_b,
        "freqs": [1.0], "ax": [0.0], "bx": [0.0], "ay": [0.0], "by": [0.0],
    }
    return make_hybrid_asym_channel_fn(dfs2_p, br_p, n_qubits=4, op_norm_margin=0.996)


def _optimize_hybrid_charge_amp(
    charge_dfs_cfg: dict[str, Any], target_cap_frac: float, train_dets: list[list[float]], T_ratio: float
) -> dict[str, Any]:
    """Tune bright dimer (2,3) drive amplitude so initial E_end matches target_cap_frac * 8.0 (~65% or ~75%)."""
    Tc = float(charge_dfs_cfg["T_charge"])
    t_c = np.linspace(0.0, Tc, 81)
    v_ops = get_hybrid_dimer_operators(4)
    c_hyb = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, LEAK_RATIO, T_ratio, 4), [])
    opts = {"atol": 1e-7, "rtol": 1e-5, "nsteps": 15000, "store_states": True}
    pre = []
    for det in train_dets[:4]:
        HB, Hmat, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
        pre.append((HB, Hmat, thermal_gibbs_state(HB, T_ratio, OMEGA_0)))

    target_E = float(target_cap_frac) * 8.0

    def obj(x: np.ndarray) -> float:
        amp = float(x[0])
        fn = _build_hybrid_charge_fn(charge_dfs_cfg, {"amp": amp, "wd": OMEGA_0, "phase": 0.0})
        u_c = fn(t_c, Tc)
        es = []
        for HB, Hm, r0 in pre:
            st = _run_spline_drive_stage(r0, HB, Hm, v_ops, u_c, t_c, c_hyb, opts)
            es.append(float(np.real(np.einsum("ij,ji->", st["rho_end"].full(), Hm))))
        e_mean = float(np.mean(es))
        # For hybrid_75 maximize E up to 6.0; for hybrid_65 match ~5.2
        if target_cap_frac >= 0.72:
            return -e_mean
        return abs(e_mean - target_E)

    best_a, best_v = 1.0, obj(np.array([1.0]))
    for a0 in (0.65, 0.90, 1.15, 1.45, 1.80):
        v = obj(np.array([a0]))
        if v < best_v:
            best_v, best_a = v, a0
    res = minimize(obj, np.array([best_a]), method="Nelder-Mead", options={"maxfev": 20})
    a_opt = float(np.clip(res.x[0], 0.3, 2.2))
    if obj(np.array([a_opt])) > best_v:
        a_opt = best_a
    return {"amp": a_opt, "wd": OMEGA_0, "phase": 0.0}


def _optimize_hybrid_discharge(
    dis_dfs_p: dict[str, Any],
    Td_dfs: float,
    fn_hyb_c: Callable,
    Tc: float,
    train_ens: dict[str, Any],
    J_gap: float,
    tau_hold: float,
    T_ratio: float,
) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """Optimize Dimer (2,3) bright readout (amp, wd, phase) alongside robust Dimer (0,1) DFS readout."""
    v_ops = get_hybrid_dimer_operators(4)
    dummy_d = lambda t, Td: {k: np.zeros_like(t) for k in v_ops}
    unlocked = []
    for det, bu in zip(train_ens["detunings"][:4], train_ens["bond_u"][:4]):
        b_sc = [1.0 + DJ_GAP_HW * float(u) for u in bu]
        Hg = build_gap_hamiltonian(4, topology="dimers", J_gap=J_gap, Delta_gap=DELTA_GAP_HW, bond_scales=[b_sc[0], 0.0])
        cyc = simulate_full_battery_cycle(
            fn_hyb_c, Tc, dummy_d, 0.5,
            charge_drive_mode="hybrid_asym_dimer", dis_drive_mode="hybrid_asym_dimer",
            H_gap=Hg, tau_ramp=TAU_RAMP, tau_hold=tau_hold, detunings=det,
            leak_ratio=LEAK_RATIO, T_ratio=T_ratio, phi_spectrum="one_over_f",
            n_charge=81, n_ramp=25, n_hold=61, n_dis=15, rtol=1e-7, atol=1e-9, store_states=False,
        )
        HB, Hmat, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
        unlocked.append((cyc["rho_unlocked"], HB, Hmat))

    c_hyb = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, LEAK_RATIO, T_ratio, 4), [])
    opts = {"atol": 1e-7, "rtol": 1e-5, "nsteps": 15000, "store_states": True}
    t_d = np.linspace(0.0, Td_dfs, 71)
    fn_dfs_d = make_degen_dfs_pulse_fn(dis_dfs_p)
    u_dfs_d = fn_dfs_d(t_d, Td_dfs)
    env = crab_envelope(t_d, Td_dfs)

    def _mk_fn(amp_b: float, wd_b: float, ph_b: float) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
        def fn(t: np.ndarray, Td: float) -> dict[str, np.ndarray]:
            t_arr = np.asarray(t, dtype=float)
            ud = fn_dfs_d(t_arr, Td)
            ev = crab_envelope(t_arr, Td)
            ch = {
                "sx_0": 0.5 * ud["sx_A"], "sy_0": 0.5 * ud["sy_A"],
                "sx_1": 0.5 * ud["sx_B"], "sy_1": 0.5 * ud["sy_B"],
                "zz_01": 2.0 * ud["int"],
                "sx_23": float(amp_b) * ev * np.cos(float(wd_b) * t_arr + float(ph_b)),
                "sy_23": float(amp_b) * ev * np.sin(float(wd_b) * t_arr + float(ph_b)),
            }
            return _project_op_norm(ch, v_ops, n_qubits=4, op_norm_margin=0.996)
        return fn

    def obj(x: np.ndarray) -> float:
        fn_t = _mk_fn(float(x[0]), float(x[1]), float(x[2]))
        u_t = fn_t(t_d, Td_dfs)
        w_exts = [-_run_spline_drive_stage(ru, HB, Hm, v_ops, u_t, t_d, c_hyb, opts)["W_ext"] for ru, HB, Hm in unlocked]
        return -float(np.mean(w_exts))

    best_x = np.array([0.85, OMEGA_0, 0.0])
    best_v = obj(best_x)
    for ph0 in np.linspace(-np.pi, np.pi, 6, endpoint=False):
        cand = np.array([0.85, OMEGA_0, ph0])
        v = obj(cand)
        if v < best_v:
            best_v, best_x = v, cand
    res = minimize(obj, best_x, method="Powell", options={"maxfev": 40})
    return _mk_fn(float(np.clip(res.x[0], 0.0, 2.0)), float(np.clip(res.x[1], 1.5, 2.5)), float(res.x[2]))


def _optimize_bright_dis_for_tau(
    fn_b_c: Callable, T_b: float, train_dets: list[list[float]], tau_hold: float, T_ratio: float
) -> tuple[Callable, float]:
    """Tune fair sxy discharge (T_dis, amp, wd, phase) for Bright J=0 at a specific tau_hold."""
    v_ops = _resolve_drive_ops("sxy", 4)
    dummy_d = lambda t, Td: {"sx": np.zeros_like(t), "sy": np.zeros_like(t)}
    unlocked = []
    for det in train_dets[:4]:
        cyc = simulate_full_battery_cycle(
            fn_b_c, T_b, dummy_d, 0.5,
            charge_drive_mode="sxy", dis_drive_mode="sxy",
            H_gap=None, tau_ramp=0.0, tau_hold=tau_hold, detunings=det,
            leak_ratio=LEAK_RATIO, T_ratio=T_ratio, hold_me_mode="local",
            n_charge=81, n_ramp=11, n_hold=61, n_dis=15, rtol=1e-7, atol=1e-9, store_states=False,
        )
        HB, Hmat, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
        unlocked.append((cyc["rho_unlocked"], HB, Hmat))

    c_hyb = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, LEAK_RATIO, T_ratio, 4), [])
    opts = {"atol": 1e-7, "rtol": 1e-5, "nsteps": 15000, "store_states": True}

    def obj(x: np.ndarray) -> float:
        Td = float(np.clip(x[0], 1.30, 2.8))
        bp = dict(amp=float(np.clip(x[1], 0.01, 1.25)), wd=float(np.clip(x[2], 1.75, 2.25)), phase=float(x[3]), ax1=0.0, bx1=0.0, ay1=0.0, by1=0.0)
        fn = make_simple_sxy_dis_fn(bp)
        t_d = np.linspace(0.0, Td, 61)
        u_d = fn(t_d, Td)
        pen = float(channel_penalty(u_d, t_d))
        if pen > 0.0:
            return 10.0 + pen
        return -float(np.mean([-_run_spline_drive_stage(ru, HB, Hm, v_ops, u_d, t_d, c_hyb, opts)["W_ext"] for ru, HB, Hm in unlocked]))

    best_x = np.array([1.5, 0.75, OMEGA_0, 0.0])
    best_v = obj(best_x)
    for Td0 in (1.35, 1.75):
        for ph0 in np.linspace(-np.pi, np.pi, 6, endpoint=False):
            cand = np.array([Td0, 0.75, OMEGA_0, ph0])
            v = obj(cand)
            if v < best_v:
                best_v, best_x = v, cand
    res = minimize(obj, best_x, method="Powell", options={"maxfev": 45})
    Td_opt = float(np.clip(res.x[0], 1.30, 2.8))
    bp_opt = dict(amp=float(np.clip(res.x[1], 0.01, 1.25)), wd=float(np.clip(res.x[2], 1.75, 2.25)), phase=float(res.x[3]), ax1=0.0, bx1=0.0, ay1=0.0, by1=0.0)
    return make_simple_sxy_dis_fn(bp_opt), Td_opt


def run_stage3() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R5_DIR, exist_ok=True)
    with open(S2_JSON, "r", encoding="utf-8") as f:
        s2 = json.load(f)
    J_STAR = float(s2["J_gap_star"])

    train_ens = make_hardware_ensemble(seed=5100, n_members=8)
    eval_ens = make_hardware_ensemble(seed=5200, n_members=N_EVAL)

    r2_rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
    b1_p = json.loads(r2_rows["B1_robust_J0_sxy"]["params_json"])
    T_bright_c = float(b1_p["T_charge"])
    fn_bright_c = make_sxy_crab_channels(
        b1_p["omega_d"], b1_p["phase"], b1_p["chirp"], b1_p["cx"], b1_p["cy"],
        b1_p["freqs"], b1_p["ax"], b1_p["bx"], b1_p["ay"], b1_p["by"], hard_cap=True,
    )

    out: dict[str, Any] = {"tau_holds": TAU_HOLDS, "J_gap_star": J_STAR, "n_eval": N_EVAL, "results": {}, "crossovers": {}}

    for tr in (0.0, 0.15):
        tk = f"{tr:.2f}"
        t_tag = f"T{int(round(tr * 100)):03d}"
        print(f"\n================ Stage 3 Pareto Frontier: T_ratio = {tk} ================")

        pls = s2["pulses"][tk]
        dfs_charge_cfg = pls["dfs_charge"]
        T_dfs_c = float(dfs_charge_cfg["T_charge"])
        fn_dfs_c = _build_charge_fn(dfs_charge_cfg)
        fn_afm_d = make_degen_dfs_pulse_fn(pls["dfs_afm_dis"]["params"])
        T_afm_d = float(pls["dfs_afm_dis"]["T_dis"])
        fn_pas_d = make_degen_dfs_pulse_fn(pls["dfs_pas_dis"]["params"])
        T_pas_d = float(pls["dfs_pas_dis"]["T_dis"])

        br_h65 = _optimize_hybrid_charge_amp(dfs_charge_cfg, 0.65, train_ens["detunings"], tr)
        br_h75 = _optimize_hybrid_charge_amp(dfs_charge_cfg, 0.75, train_ens["detunings"], tr)
        fn_h65_c = _build_hybrid_charge_fn(dfs_charge_cfg, br_h65)
        fn_h75_c = _build_hybrid_charge_fn(dfs_charge_cfg, br_h75)

        out["results"][tk] = {r: {} for r in ("af_dimer_50", "dfs_passive_50", "hybrid_65", "hybrid_75", "bright_J0_100")}

        for th in TAU_HOLDS:
            thk = f"{th:.1f}"
            th_tag = f"t{int(round(th)):02d}"
            print(f"\n  --- tau_hold = {th:.1f} ---")

            fn_br_d, T_br_d = _optimize_bright_dis_for_tau(fn_bright_c, T_bright_c, train_ens["detunings"], th, tr)
            fn_h65_d = _optimize_hybrid_discharge(pls["dfs_afm_dis"]["params"], T_afm_d, fn_h65_c, T_dfs_c, train_ens, J_STAR, th, tr)
            fn_h75_d = _optimize_hybrid_discharge(pls["dfs_afm_dis"]["params"], T_afm_d, fn_h75_c, T_dfs_c, train_ens, J_STAR, th, tr)

            specs = [
                ("af_dimer_50", "dimer_dfs", fn_dfs_c, T_dfs_c, fn_afm_d, T_afm_d, J_STAR, TAU_RAMP, "global_unified", [1.0, 1.0]),
                ("dfs_passive_50", "dimer_dfs", fn_dfs_c, T_dfs_c, fn_pas_d, T_pas_d, 0.0, 0.0, "global_unified", [1.0, 1.0]),
                ("hybrid_65", "hybrid_asym_dimer", fn_h65_c, T_dfs_c, fn_h65_d, T_afm_d, J_STAR, TAU_RAMP, "global_unified", [1.0, 0.0]),
                ("hybrid_75", "hybrid_asym_dimer", fn_h75_c, T_dfs_c, fn_h75_d, T_afm_d, J_STAR, TAU_RAMP, "global_unified", [1.0, 0.0]),
                ("bright_J0_100", "sxy", fn_bright_c, T_bright_c, fn_br_d, T_br_d, 0.0, 0.0, "local", [0.0, 0.0]),
            ]

            for name, mode, fc, Tc, fd, Td, jg, tramp, me_m, mask in specs:
                metrics_acc: dict[str, list[float]] = {k: [] for k in (
                    "E_end", "W_charge", "W_lock_unlock", "W_hold_erg",
                    "W_extracted", "W_extracted_net", "E_in_total", "eta_RT", "eta_RT_rev", "Sigma_hold", "Q_cycle", "first_law_err",
                )}
                step_conv = 0.0
                for idx, (det, bu) in enumerate(zip(eval_ens["detunings"], eval_ens["bond_u"])):
                    b_sc = [(1.0 + DJ_GAP_HW * float(u)) * m_val for u, m_val in zip(bu, mask)]
                    j_cr = CROSS_RATIO_HW * jg if mask[1] > 0.0 else 0.0
                    Hg = build_gap_hamiltonian(
                        4, topology="dimers", J_gap=jg, Delta_gap=DELTA_GAP_HW, bond_scales=b_sc, J_cross=j_cr,
                    ) if jg > 0 else None
                    cyc = simulate_full_battery_cycle(
                        fc, Tc, fd, Td,
                        charge_drive_mode=mode, dis_drive_mode=mode,
                        H_gap=Hg, tau_ramp=tramp, tau_hold=th, detunings=det,
                        leak_ratio=LEAK_RATIO, T_ratio=tr, phi_spectrum="one_over_f", hold_me_mode=me_m,
                        store_states=(idx == 0),
                    )
                    if idx == 0:
                        ok, rep = validate_round5_cycle(cyc, first_law_tol=1e-5, check_convergence=True)
                        if not ok:
                            raise RuntimeError(f"Stage 3 {name} th={th} T={tk} failed validation: {rep['failures']}")
                        step_conv = float(rep["step_conv_err"])
                    elif cyc["metrics"]["first_law_err"] >= 1e-5:
                        raise RuntimeError(f"Stage 3 {name} First Law {cyc['metrics']['first_law_err']:.3e} >= 1e-5")
                    m = cyc["metrics"]
                    for k in metrics_acc:
                        metrics_acc[k].append(float(m[k]))

                cap_pct = float(100.0 * np.mean(metrics_acc["E_end"]) / 8.0)
                rec = {f"{k}_mean": float(np.mean(v)) for k, v in metrics_acc.items()}
                rec.update({f"{k}_std": float(np.std(v)) for k, v in metrics_acc.items()})
                rec["capacity_pct_actual"] = cap_pct
                rec["step_conv_err"] = step_conv
                rec["max_first_law_err"] = float(np.max(metrics_acc["first_law_err"]))
                out["results"][tk][name][thk] = rec

                save_experiment_r5(CSV_R5_PATH, {
                    "exp_id": f"S3_{name[:8]}_{t_tag}_{th_tag}",
                    "stage": "stage3_pareto",
                    "N": 4,
                    "regime": name,
                    "me_mode": me_m,
                    "phi_spectrum": "one_over_f",
                    "T_ratio": round(tr, 4),
                    "J_gap": round(jg, 4),
                    "r_leak": LEAK_RATIO,
                    "tau_hold": th,
                    "capacity_pct": round(cap_pct, 2),
                    "W_charge_in": round(rec["W_charge_mean"], 6),
                    "W_lock_unlock": round(rec["W_lock_unlock_mean"], 6),
                    "W_hold_erg": round(rec["W_hold_erg_mean"], 6),
                    "W_extracted": round(rec["W_extracted_mean"], 6),
                    "W_extracted_net": round(rec["W_extracted_net_mean"], 6),
                    "E_in_total": round(rec["E_in_total_mean"], 6),
                    "eta_RT": round(rec["eta_RT_mean"], 6),
                    "eta_RT_rev": round(rec["eta_RT_rev_mean"], 6),
                    "Delta_W_net_cons": 0.0,
                    "W_hold_std": round(rec["W_hold_erg_std"], 6),
                    "W_extracted_std": round(rec["W_extracted_std"], 6),
                    "sigma_reduction": 1.0,
                    "Q_total": round(rec["Q_cycle_mean"], 6),
                    "Sigma_second_law": round(rec["Sigma_hold_mean"], 6),
                    "first_law_err": f"{rec['max_first_law_err']:.3e}",
                    "step_conv_err": f"{step_conv:.5f}",
                    "validated": True,
                    "notes": f"Stage 3 Pareto {name} cap={cap_pct:.1f}% tau_hold={th:.1f} T={tk}",
                    "params_json": json.dumps({"tau_hold": th, "cap_pct": cap_pct}),
                })
                print(
                    f"    [{name:15s}] cap={cap_pct:4.1f}% | W_erg={rec['W_hold_erg_mean']:.3f} "
                    f"| W_ext={rec['W_extracted_mean']:.3f}±{rec['W_extracted_std']:.3f} "
                    f"| eta_RT={100*rec['eta_RT_mean']:.1f}%"
                )

        # Compute exact crossovers vs bright_J0_100
        th_keys = [f"{th:.1f}" for th in TAU_HOLDS]
        yb_ext = [out["results"][tk]["bright_J0_100"][k]["W_extracted_mean"] for k in th_keys]
        yb_erg = [out["results"][tk]["bright_J0_100"][k]["W_hold_erg_mean"] for k in th_keys]
        out["crossovers"][tk] = {}
        for cmp_name in ("af_dimer_50", "hybrid_75", "hybrid_65"):
            yc_ext = [out["results"][tk][cmp_name][k]["W_extracted_mean"] for k in th_keys]
            yc_erg = [out["results"][tk][cmp_name][k]["W_hold_erg_mean"] for k in th_keys]
            tx_ext = _interp_crossover(TAU_HOLDS, yc_ext, yb_ext)
            tx_erg = _interp_crossover(TAU_HOLDS, yc_erg, yb_erg)
            out["crossovers"][tk][cmp_name] = {"tau_cross_W_extracted": tx_ext, "tau_cross_W_hold_erg": tx_erg}
            print(f"  Crossover [{cmp_name} vs bright_J0_100, T={tk}]: tau(W_ext)={tx_ext}, tau(W_erg)={tx_erg}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nStage 3 finished in {time.perf_counter() - t0:.2f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_stage3()
