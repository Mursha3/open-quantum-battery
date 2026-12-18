"""
Round 5 — Stage 2: Complete 5-Stage End-to-End Physical Battery Cycle under Hardware Disorder.

Executes Charge -> Lock (+J_gap*, tau_ramp=0.20) -> Hold (tau_hold=6.0, KMS Global Unified ME, 1/f)
-> Unlock (+J_gap*, tau_ramp=0.20) -> Real Noisy Discharge on 50 random test realizations (seed=5200):
  delta_omega_i in +/-3% omega_0, delta_J_gap in +/-5%, Delta_gap = 0.95, J_cross = 0.05 * J_gap*
at BOTH T_ratio = 0.0 and T_ratio = 0.15 (r_leak = 0.10).

Optimizes multi-ensemble (8 training realizations, seed=5100) robust Charging & Discharging pulses
for:
  - bright_J0_cycle (sxy, ||u|| <= 1.0, no DFS/gap)
  - dfs_passive_cycle (robust DFS charge + robust DFS real discharge, J_gap = 0)
  - af_dimer_full_cycle (robust DFS charge + +J_gap* Lock/Hold/Unlock + robust DFS real discharge)

Validates realization 0 of every cycle via validate_round5_cycle and saves all 50-member stats
& optimized pulse parameters to results_r5/stage2_full_cycle.json + experiments_round5.csv.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import numpy as np

from r2_utils import CSV_R2_PATH, channel_penalty, make_sxy_crab_channels, run_cma_powell
from sim import DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, OMEGA_0, OMEGA_MAX, _build_battery_hamiltonian_with_disorder, compute_dark_rate, compute_ergotropy, crab_envelope, flat_top_envelope, load_experiments_r2
from sim_r4 import build_gap_hamiltonian, compute_dimer_singlet_fidelity
from sim_r5 import (
    _project_op_norm,
    _resolve_drive_ops,
    _run_spline_drive_stage,
    get_thermal_hybrid_c_ops,
    make_dimer_dfs_channel_fn,
    save_experiment_r5,
    simulate_full_battery_cycle,
    thermal_gibbs_state,
)
from validator import validate_round5_cycle

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R5_PATH = os.path.join(PROJECT_DIR, "experiments_round5.csv")
RESULTS_R5_DIR = os.path.join(PROJECT_DIR, "results_r5")
OUT_JSON = os.path.join(RESULTS_R5_DIR, "stage2_full_cycle.json")
S1_JSON = os.path.join(RESULTS_R5_DIR, "stage1_finite_T.json")

TAU_RAMP = 0.20
TAU_HOLD = 6.0
LEAK_RATIO = 0.10
DELTA_GAP_HW = 0.95
DJ_GAP_HW = 0.05
CROSS_RATIO_HW = 0.05


def make_hardware_ensemble(seed: int, n_members: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    detunings = rng.uniform(-0.03 * OMEGA_0, 0.03 * OMEGA_0, size=(n_members, 4)).tolist()
    bond_u = rng.uniform(-1.0, 1.0, size=(n_members, 2)).tolist()
    return {"detunings": detunings, "bond_u": bond_u}


def make_degen_dfs_pulse_fn(params: dict[str, Any], *, op_norm_margin: float = 0.996) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """
    Smooth anharmonic |gggg> <-> |SS> dimer DFS charge/discharge pulse:
      - int: flat_top + harmonic modulation around c_int (default ~+0.50 puts |S> and |gg> near degeneracy)
      - antisymmetric sublattice drive: sx_A = -sx_B, sy_A = -sy_B with CRAB modulation
      - strictly projected via smooth tanh _project_op_norm to ||V(t)||_op <= 4.0.
    """
    v_ops = _resolve_drive_ops("dimer_dfs", n_qubits=4)
    w_res = float(params["w_res"])
    ph = float(params["phase"])
    cx = float(params["cx"])
    cy = float(params["cy"])
    c_int = float(params["c_int"])
    ax1, bx1 = float(params["ax1"]), float(params["bx1"])
    ay1, by1 = float(params["ay1"]), float(params["by1"])
    ai1, bi1 = float(params["ai1"]), float(params["bi1"])
    f1, f2 = float(params.get("f1", 1.15)), float(params.get("f2", 2.35))

    def fn(t: np.ndarray, T_d: float) -> dict[str, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, T_d)
        env_int = flat_top_envelope(t_arr, T_d, ramp=0.18 * T_d)
        arg = w_res * t_arr + ph
        rx = (cx * np.cos(arg) + ax1 * np.cos(f1 * t_arr) + bx1 * np.sin(f1 * t_arr)) * env
        ry = (cy * np.sin(arg) + ay1 * np.cos(f2 * t_arr) + by1 * np.sin(f2 * t_arr)) * env
        ci = (c_int + ai1 * np.cos(f1 * t_arr) + bi1 * np.sin(f1 * t_arr)) * env_int
        ch = {"sx_A": rx, "sy_A": ry, "sx_B": -rx, "sy_B": -ry, "int": ci}
        return _project_op_norm(ch, v_ops, n_qubits=4, op_norm_margin=op_norm_margin)

    return fn


def make_simple_sxy_dis_fn(params: dict[str, Any]) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """Smooth sxy discharge pulse strictly respecting sqrt(ux^2+uy^2) <= OMEGA_MAX."""
    amp = float(params["amp"])
    wd = float(params["wd"])
    ph = float(params["phase"])
    ax1, bx1 = float(params["ax1"]), float(params["bx1"])
    ay1, by1 = float(params["ay1"]), float(params["by1"])
    f1 = 1.45

    def fn(t: np.ndarray, T_d: float) -> dict[str, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, T_d)
        rx = (amp * np.cos(wd * t_arr + ph) + ax1 * np.cos(f1 * t_arr) + bx1 * np.sin(f1 * t_arr)) * env
        ry = (amp * np.sin(wd * t_arr + ph) + ay1 * np.cos(f1 * t_arr) + by1 * np.sin(f1 * t_arr)) * env
        nrm = np.sqrt(rx ** 2 + ry ** 2)
        sc = np.where(nrm > 1e-12, OMEGA_MAX * np.tanh(nrm / OMEGA_MAX) / np.maximum(nrm, 1e-12), 1.0)
        return {"sx": rx * sc, "sy": ry * sc}

    return fn


def _optimize_robust_dfs_charge(train_ens: dict[str, Any], T_ratio: float) -> tuple[dict[str, Any], float]:
    """Optimize multi-ensemble robust DFS charging pulse reducing sigma(W_end)."""
    r2_rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
    dfs_r2 = json.loads(r2_rows["A_col_dfs_long_N4"]["params_json"])
    dets = train_ens["detunings"]
    c_hyb = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, LEAK_RATIO, T_ratio, 4), [])
    vops = _resolve_drive_ops("dimer_dfs", 4)
    opts = {"atol": 1e-7, "rtol": 1e-5, "nsteps": 15000, "store_states": True}

    pre_states = []
    for det in dets:
        HB, Hmat, Heig, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
        pre_states.append((HB, Hmat, Heig, thermal_gibbs_state(HB, T_ratio, OMEGA_0)))

    def eval_fn(fn_ch: Callable, T_c: float, n_pts: int = 81) -> tuple[float, float, float, float]:
        t_c = np.linspace(0.0, T_c, n_pts)
        u_c = fn_ch(t_c, T_c)
        pen = float(channel_penalty(u_c, t_c))
        if pen > 0.0:
            return 0.0, 1.0, 0.0, pen
        ws, fids = [], []
        for HB, Hmat, Heig, rho0 in pre_states:
            st = _run_spline_drive_stage(rho0, HB, Hmat, vops, u_c, t_c, c_hyb, opts)
            w_e, _, _ = compute_ergotropy(st["rho_end"], H_B_mat=Hmat, H_B_eigvals=Heig)
            ws.append(w_e)
            fids.append(compute_dimer_singlet_fidelity(st["rho_end"], 4))
        return float(np.mean(ws)), float(np.std(ws)), float(np.mean(fids)), 0.0

    # Candidate 1: Reference R2 sublattice DFS pulse
    T_r2 = float(dfs_r2["T_charge"])
    wm_r2, ws_r2, fid_r2, _ = eval_fn(make_dimer_dfs_channel_fn(dfs_r2), T_r2, n_pts=101)
    score_r2 = wm_r2 + 2.5 * fid_r2 - 3.0 * ws_r2
    print(f"  [Train Charge R2_DFS ] W_end={wm_r2:.4f}±{ws_r2:.4f}, fid={fid_r2:.4f}, score={score_r2:.4f}")

    # Candidate 2: Robust anharmonic degenerate DFS pulse (fast + low dispersion + high singlet fidelity)
    def unpack_c(x: np.ndarray) -> tuple[float, dict[str, Any]]:
        return float(x[0]), dict(
            w_res=float(x[1]), phase=float(x[2]), cx=float(x[3]), cy=float(x[4]), c_int=float(x[5]),
            ax1=float(x[6]), bx1=float(x[7]), ay1=float(x[8]), by1=float(x[9]), ai1=float(x[10]), bi1=float(x[11]),
        )

    x0 = np.array([2.2, 0.05, 0.0, 0.90, 0.0, 0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    bnds = [
        (1.4, 3.2), (-0.5, 0.5), (-np.pi, np.pi), (-1.2, 1.2), (-1.2, 1.2), (0.35, 0.65),
    ] + [(-0.35, 0.35)] * 6

    def obj_c(x: np.ndarray) -> float:
        Tc, dp = unpack_c(x)
        wm, wsd, fm, pen = eval_fn(make_degen_dfs_pulse_fn(dp), Tc, n_pts=75)
        if pen > 0.0:
            return 10.0 + float(pen)
        return -(wm + 3.5 * fm - 3.0 * wsd)

    bx, _ = run_cma_powell(obj_c, x0, bnds, sigma0=0.20, maxfevals=140, seed=5210 + int(round(T_ratio * 100)), powell_maxfev=45)
    Tc_opt, dp_opt = unpack_c(bx)
    wm_opt, ws_opt, fid_opt, _ = eval_fn(make_degen_dfs_pulse_fn(dp_opt), Tc_opt, n_pts=101)
    score_opt = wm_opt + 2.5 * fid_opt - 3.0 * ws_opt
    print(f"  [Train Charge Robust  ] W_end={wm_opt:.4f}±{ws_opt:.4f}, fid={fid_opt:.4f}, score={score_opt:.4f} (T={Tc_opt:.3f})")

    if fid_opt >= 0.62 and score_opt > score_r2 - 0.05:
        return {"kind": "degen", "T_charge": Tc_opt, "params": dp_opt, "train_std": ws_opt}, Tc_opt
    return {"kind": "r2", "T_charge": T_r2, "params": dfs_r2, "train_std": ws_r2}, T_r2


def _build_charge_fn(cfg: dict[str, Any]) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    if cfg["kind"] == "degen":
        return make_degen_dfs_pulse_fn(cfg["params"])
    return make_dimer_dfs_channel_fn(cfg["params"])


def _optimize_robust_dfs_discharge(
    charge_cfg: dict[str, Any],
    train_ens: dict[str, Any],
    J_gap: float,
    T_ratio: float,
) -> tuple[dict[str, Any], float]:
    """Optimize multi-ensemble robust DFS discharge pulse on post-Hold-Unlock states."""
    fn_c = _build_charge_fn(charge_cfg)
    T_c = float(charge_cfg["T_charge"])
    dummy_d = lambda t, Td: {"sx_A": np.zeros_like(t), "sy_A": np.zeros_like(t), "sx_B": np.zeros_like(t), "sy_B": np.zeros_like(t), "int": np.zeros_like(t)}

    unlocked = []
    for det, bu in zip(train_ens["detunings"], train_ens["bond_u"]):
        b_sc = [1.0 + DJ_GAP_HW * float(u) for u in bu]
        Hg = build_gap_hamiltonian(4, topology="dimers", J_gap=J_gap, Delta_gap=DELTA_GAP_HW, bond_scales=b_sc, J_cross=CROSS_RATIO_HW * J_gap) if J_gap > 0 else None
        cyc = simulate_full_battery_cycle(
            fn_c, T_c, dummy_d, 0.5,
            H_gap=Hg, tau_ramp=TAU_RAMP if J_gap > 0 else 0.0, tau_hold=TAU_HOLD,
            detunings=det, leak_ratio=LEAK_RATIO, T_ratio=T_ratio, phi_spectrum="one_over_f",
            n_charge=101, n_ramp=31, n_hold=81, n_dis=21, rtol=1e-7, atol=1e-9, store_states=False,
        )
        HB, Hmat, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
        unlocked.append((cyc["rho_unlocked"], HB, Hmat))

    c_hyb = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, LEAK_RATIO, T_ratio, 4), [])
    vops = _resolve_drive_ops("dimer_dfs", 4)
    opts = {"atol": 1e-7, "rtol": 1e-5, "nsteps": 15000, "store_states": True}

    def unpack_d(x: np.ndarray) -> tuple[float, dict[str, Any]]:
        return float(x[0]), dict(
            w_res=float(x[1]), phase=float(x[2]), cx=float(x[3]), cy=float(x[4]), c_int=float(x[5]),
            ax1=float(x[6]), bx1=float(x[7]), ay1=float(x[8]), by1=float(x[9]), ai1=float(x[10]), bi1=float(x[11]),
        )

    x0 = np.array([2.6, 0.0, 0.0, 0.78, 0.0, 0.52, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    bnds = [
        (1.4, 3.4), (-0.5, 0.5), (-np.pi, np.pi), (-1.2, 1.2), (-1.2, 1.2), (0.35, 0.65),
    ] + [(-0.35, 0.35)] * 6

    def obj_d(x: np.ndarray) -> float:
        Td, dp = unpack_d(x)
        fn_d = make_degen_dfs_pulse_fn(dp)
        t_d = np.linspace(0.0, Td, 75)
        u_d = fn_d(t_d, Td)
        pen = float(channel_penalty(u_d, t_d))
        if pen > 0.0:
            return 10.0 + pen
        w_exts = []
        for rho_u, HB, Hmat in unlocked:
            st = _run_spline_drive_stage(rho_u, HB, Hmat, vops, u_d, t_d, c_hyb, opts)
            w_exts.append(-st["W_ext"])
        return -(float(np.mean(w_exts)) - 1.5 * float(np.std(w_exts)))

    bx, _ = run_cma_powell(obj_d, x0, bnds, sigma0=0.22, maxfevals=150, seed=5230 + int(round(J_gap * 100 + T_ratio * 10)), powell_maxfev=45)
    Td_opt, dp_opt = unpack_d(bx)
    return dp_opt, Td_opt


def _optimize_robust_bright_discharge(
    fn_b_c: Callable, T_b: float, train_ens: dict[str, Any], T_ratio: float
) -> tuple[dict[str, Any], float]:
    """Optimize fair sxy discharge pulse (||u|| <= 1.0) on post-hold Bright J=0 states."""
    dummy_d = lambda t, Td: {"sx": np.zeros_like(t), "sy": np.zeros_like(t)}
    unlocked = []
    for det in train_ens["detunings"]:
        cyc = simulate_full_battery_cycle(
            fn_b_c, T_b, dummy_d, 0.5,
            charge_drive_mode="sxy", dis_drive_mode="sxy",
            H_gap=None, tau_ramp=0.0, tau_hold=TAU_HOLD, detunings=det,
            leak_ratio=LEAK_RATIO, T_ratio=T_ratio, hold_me_mode="local",
            n_charge=101, n_ramp=11, n_hold=81, n_dis=21, rtol=1e-7, atol=1e-9, store_states=False,
        )
        HB, Hmat, _, _ = _build_battery_hamiltonian_with_disorder(4, OMEGA_0, det)
        unlocked.append((cyc["rho_unlocked"], HB, Hmat))

    c_hyb = sum(get_thermal_hybrid_c_ops(DEFAULT_GAMMA_1, DEFAULT_GAMMA_PHI, LEAK_RATIO, T_ratio, 4), [])
    vops = _resolve_drive_ops("sxy", 4)
    opts = {"atol": 1e-7, "rtol": 1e-5, "nsteps": 15000, "store_states": True}

    def unpack_b(x: np.ndarray) -> tuple[float, dict[str, Any]]:
        return float(x[0]), dict(
            amp=float(x[1]), wd=float(x[2]), phase=float(x[3]),
            ax1=float(x[4]), bx1=float(x[5]), ay1=float(x[6]), by1=float(x[7]),
        )

    def obj_b(x: np.ndarray) -> float:
        Td, bp = unpack_b(x)
        fn_d = make_simple_sxy_dis_fn(bp)
        t_d = np.linspace(0.0, Td, 75)
        u_d = fn_d(t_d, Td)
        pen = float(channel_penalty(u_d, t_d))
        if pen > 0.0:
            return 10.0 + pen
        w_exts = [-_run_spline_drive_stage(ru, HB, Hm, vops, u_d, t_d, c_hyb, opts)["W_ext"] for ru, HB, Hm in unlocked]
        return -(float(np.mean(w_exts)) - 0.5 * float(np.std(w_exts)))

    # Multi-start phase scan so Powell/CMA never misses Bloch orientation (strict slew/bw respected)
    best_x0 = np.array([1.6, 0.7, OMEGA_0, 0.0, 0.0, 0.0, 0.0, 0.0])
    best_v = obj_b(best_x0)
    for Td0 in (1.35, 1.75, 2.2):
        for ph0 in np.linspace(-np.pi, np.pi, 6, endpoint=False):
            cand = np.array([Td0, 0.75, OMEGA_0, ph0, 0.0, 0.0, 0.0, 0.0])
            v = obj_b(cand)
            if v < best_v:
                best_v = v
                best_x0 = cand

    bnds = [(1.30, 2.8), (0.01, 1.25), (1.75, 2.25), (-np.pi, np.pi)] + [(-0.25, 0.25)] * 4
    bx, _ = run_cma_powell(obj_b, best_x0, bnds, sigma0=0.25, maxfevals=100, seed=5280 + int(round(T_ratio * 100)), powell_maxfev=40)
    Td_opt, bp_opt = unpack_b(bx)
    return bp_opt, Td_opt


def run_stage2() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R5_DIR, exist_ok=True)

    # Determine optimal below-crossing J_gap* from Stage 1 (default 0.40)
    J_STAR = 0.40
    if os.path.exists(S1_JSON):
        with open(S1_JSON, "r", encoding="utf-8") as f:
            s1 = json.load(f)
        J_STAR = float(s1["summary"]["one_over_f"]["optimal_J_by_T"]["0.20"]["best_J_below_crit"])
    print(f"Stage 2 using optimal below-crossing gap J_gap* = {J_STAR:.2f}")

    train_ens = make_hardware_ensemble(seed=5100, n_members=8)
    test_ens = make_hardware_ensemble(seed=5200, n_members=50)

    # Robust Bright J=0 charger from Round 2 B1_robust_J0_sxy
    r2_rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
    b1_p = json.loads(r2_rows["B1_robust_J0_sxy"]["params_json"])
    T_bright_c = float(b1_p["T_charge"])
    fn_bright_c = make_sxy_crab_channels(
        b1_p["omega_d"], b1_p["phase"], b1_p["chirp"], b1_p["cx"], b1_p["cy"],
        b1_p["freqs"], b1_p["ax"], b1_p["bx"], b1_p["ay"], b1_p["by"], hard_cap=True,
    )

    stage2_res: dict[str, Any] = {"J_gap_star": J_STAR, "T_ratios": [0.0, 0.15], "cycles": {}, "pulses": {}}

    for tr in (0.0, 0.15):
        tk = f"{tr:.2f}"
        t_tag = f"T{int(round(tr * 100)):03d}"
        print(f"\n================ Stage 2: T_ratio = {tk} (50 test realizations) ================")

        charge_cfg, T_dfs_c = _optimize_robust_dfs_charge(train_ens, T_ratio=tr)
        fn_dfs_c = _build_charge_fn(charge_cfg)

        dis_afm_p, T_dis_afm = _optimize_robust_dfs_discharge(charge_cfg, train_ens, J_gap=J_STAR, T_ratio=tr)
        fn_dis_afm = make_degen_dfs_pulse_fn(dis_afm_p)

        dis_pas_p, T_dis_pas = _optimize_robust_dfs_discharge(charge_cfg, train_ens, J_gap=0.0, T_ratio=tr)
        fn_dis_pas = make_degen_dfs_pulse_fn(dis_pas_p)

        dis_br_p, T_dis_br = _optimize_robust_bright_discharge(fn_bright_c, T_bright_c, train_ens, T_ratio=tr)
        fn_dis_br = make_simple_sxy_dis_fn(dis_br_p)

        stage2_res["pulses"][tk] = {
            "dfs_charge": charge_cfg,
            "dfs_afm_dis": {"T_dis": T_dis_afm, "params": dis_afm_p},
            "dfs_pas_dis": {"T_dis": T_dis_pas, "params": dis_pas_p},
            "bright_dis": {"T_dis": T_dis_br, "params": dis_br_p},
        }

        cycles_spec = [
            ("bright_J0_cycle", "sxy", fn_bright_c, T_bright_c, fn_dis_br, T_dis_br, 0.0, 0.0, "local"),
            ("dfs_passive_cycle", "dimer_dfs", fn_dfs_c, T_dfs_c, fn_dis_pas, T_dis_pas, 0.0, 0.0, "global_unified"),
            ("af_dimer_full_cycle", "dimer_dfs", fn_dfs_c, T_dfs_c, fn_dis_afm, T_dis_afm, J_STAR, TAU_RAMP, "global_unified"),
        ]

        stage2_res["cycles"][tk] = {}
        pas_std_ext = None
        pas_std_hold = None
        pas_w_hold = None

        for name, mode, fc, Tc, fd, Td, jg, tramp, me_m in cycles_spec:
            vals: dict[str, list[float]] = {k: [] for k in (
                "W_charge", "W_lock_unlock", "W_end_erg", "W_hold_erg",
                "W_extracted", "W_extracted_net", "E_in_total", "eta_RT", "eta_RT_rev",
                "extraction_ratio", "Q_cycle", "Sigma_hold", "first_law_err",
            )}
            step_conv = 0.0
            for idx, (det, bu) in enumerate(zip(test_ens["detunings"], test_ens["bond_u"])):
                b_sc = [1.0 + DJ_GAP_HW * float(u) for u in bu]
                Hg = build_gap_hamiltonian(
                    4, topology="dimers", J_gap=jg, Delta_gap=DELTA_GAP_HW,
                    bond_scales=b_sc, J_cross=CROSS_RATIO_HW * jg,
                ) if jg > 0 else None
                cyc = simulate_full_battery_cycle(
                    fc, Tc, fd, Td,
                    charge_drive_mode=mode, dis_drive_mode=mode,
                    H_gap=Hg, tau_ramp=tramp, tau_hold=TAU_HOLD, detunings=det,
                    leak_ratio=LEAK_RATIO, T_ratio=tr, phi_spectrum="one_over_f", hold_me_mode=me_m,
                    store_states=(idx == 0),
                )
                if idx == 0:
                    ok, rep = validate_round5_cycle(cyc, first_law_tol=1e-5, check_convergence=True)
                    if not ok:
                        raise RuntimeError(f"Stage 2 {name} (T={tk}) failed validation: {rep['failures']}")
                    step_conv = float(rep["step_conv_err"])
                elif cyc["metrics"]["first_law_err"] >= 1e-5:
                    raise RuntimeError(f"Stage 2 {name} idx={idx} First Law {cyc['metrics']['first_law_err']:.3e} >= 1e-5")
                m = cyc["metrics"]
                for k in vals:
                    vals[k].append(float(m[k]))

            summary = {f"{k}_mean": float(np.mean(v)) for k, v in vals.items()}
            summary.update({f"{k}_std": float(np.std(v)) for k, v in vals.items()})
            summary["W_extracted_arr"] = vals["W_extracted"]
            summary["W_extracted_net_arr"] = vals["W_extracted_net"]
            summary["eta_RT_arr"] = vals["eta_RT"]
            summary["W_hold_erg_arr"] = vals["W_hold_erg"]
            summary["W_end_erg_arr"] = vals["W_end_erg"]
            summary["step_conv_err"] = step_conv
            summary["max_first_law_err"] = float(np.max(vals["first_law_err"]))

            if name == "dfs_passive_cycle":
                pas_std_ext = summary["W_extracted_std"]
                pas_std_hold = summary["W_hold_erg_std"]
                pas_w_hold = summary["W_hold_erg_mean"]
            sig_red_ext = (pas_std_ext / summary["W_extracted_std"]) if (pas_std_ext and summary["W_extracted_std"] > 1e-9) else 1.0
            sig_red_hold = (pas_std_hold / summary["W_hold_erg_std"]) if (pas_std_hold and summary["W_hold_erg_std"] > 1e-9) else 1.0
            summary["sigma_reduction_extracted"] = float(sig_red_ext)
            summary["sigma_reduction_hold"] = float(sig_red_hold)
            dw_net_cons = (summary["W_hold_erg_mean"] - (pas_w_hold or summary["W_hold_erg_mean"])) - max(0.0, summary["W_lock_unlock_mean"])
            summary["Delta_W_net_cons"] = float(dw_net_cons)

            stage2_res["cycles"][tk][name] = summary
            cap_pct = 50.0 if "dfs" in name or "af_dimer" in name else 100.0
            row = {
                "exp_id": f"S2_{name[:10]}_{t_tag}",
                "stage": "stage2_full_cycle",
                "N": 4,
                "regime": name,
                "me_mode": me_m,
                "phi_spectrum": "one_over_f",
                "T_ratio": round(tr, 4),
                "J_gap": round(jg, 4),
                "r_leak": LEAK_RATIO,
                "tau_hold": TAU_HOLD,
                "capacity_pct": cap_pct,
                "W_charge_in": round(summary["W_charge_mean"], 6),
                "W_lock_unlock": round(summary["W_lock_unlock_mean"], 6),
                "W_hold_erg": round(summary["W_hold_erg_mean"], 6),
                "W_extracted": round(summary["W_extracted_mean"], 6),
                "W_extracted_net": round(summary["W_extracted_net_mean"], 6),
                "E_in_total": round(summary["E_in_total_mean"], 6),
                "eta_RT": round(summary["eta_RT_mean"], 6),
                "eta_RT_rev": round(summary["eta_RT_rev_mean"], 6),
                "Delta_W_net_cons": round(dw_net_cons, 6),
                "W_hold_std": round(summary["W_hold_erg_std"], 6),
                "W_extracted_std": round(summary["W_extracted_std"], 6),
                "sigma_reduction": round(sig_red_ext, 4),
                "Q_total": round(summary["Q_cycle_mean"], 6),
                "Sigma_second_law": round(summary["Sigma_hold_mean"], 6),
                "first_law_err": f"{summary['max_first_law_err']:.3e}",
                "step_conv_err": f"{step_conv:.5f}",
                "validated": True,
                "notes": f"Stage 2 50-member full cycle {name} T={tk}",
                "params_json": json.dumps({"T_charge": Tc, "T_dis": Td, "ext_ratio": summary["extraction_ratio_mean"]}),
            }
            save_experiment_r5(CSV_R5_PATH, row)
            print(
                f"  [{name:20s}] W_end={summary['W_end_erg_mean']:.3f}±{summary['W_end_erg_std']:.3f} | "
                f"W_hold={summary['W_hold_erg_mean']:.3f} | W_ext={summary['W_extracted_mean']:.3f}±{summary['W_extracted_std']:.3f} "
                f"({100*summary['extraction_ratio_mean']:.1f}%) | eta_RT={100*summary['eta_RT_mean']:.1f}% | sig_ext={sig_red_ext:.2f}x"
            )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(stage2_res, f, indent=2)
    print(f"\nStage 2 finished in {time.perf_counter() - t0:.2f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_stage2()
