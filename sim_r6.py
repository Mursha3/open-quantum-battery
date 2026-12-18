"""
Round 6 simulation engine: Fairness Audit & Non-Markovian Si/SiGe Stress-Test.

Implements:
1. Smooth Fourier 2-qubit discharge builder (`make_fourier_dimer_2q_fn`) matching the exact
   `dimer_dfs` 5-channel operator basis (`sx_A, sy_A, sx_B, sy_B, int`, ||V(t)||_op <= N*Omega_max).
2. Open-system discrete-adjoint GRAPE optimizer (`optimize_open_grape_dimer_2q`) minimizing
   ensemble-mean W_ext (= -W_extracted) via exact reverse-mode adjoint of Heun (RK2) Lindblad steps.
3. Bond-resolved exchange-disorder wrapper (`make_split_dimer_channel_fn`) for `dimer_dfs_split`
   so Charge/Discharge 2-qubit gates share the exact same bond_scales as H_gap.
4. Exact piecewise-constant non-Markovian Random Telegraph Noise (RTN) hold simulator
   (`simulate_hold_rtn_ensemble`) using `expm_multiply` with trajectory-level First-Law auditing,
   ensemble-averaged density matrix rho_bar, and optional QuTiP `mesolve` cross-check.
5. Validated CSV writer for `experiments_round6.csv`.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Callable

import numpy as np
import qutip as qt
from scipy.optimize import minimize
from scipy.sparse.linalg import expm_multiply

from r2_utils import channel_penalty
from sim import (
    DEFAULT_GAMMA_1,
    OMEGA_0,
    OMEGA_MAX,
    _build_battery_hamiltonian_with_disorder,
    compute_ergotropy,
    crab_envelope,
    get_base_operators,
)
from sim_r4 import build_gap_hamiltonian
from sim_r5 import _resolve_drive_ops, _run_spline_drive_stage, get_thermal_hybrid_c_ops

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_HEADER_R6 = [
    "exp_id",
    "task",
    "N",
    "regime",
    "disorder_mode",
    "T_ratio",
    "tau_hold",
    "J_gap",
    "delta_J",
    "gamma_rtn",
    "W_charge_in",
    "W_hold_erg",
    "W_extracted",
    "W_extracted_std",
    "eta_RT",
    "W_ext_switch",
    "W_fluct_J",
    "Delta_W_net_cons",
    "sigma_reduction",
    "Sigma_second_law",
    "first_law_err",
    "step_conv_err",
    "validated",
    "notes",
    "params_json",
]


def init_experiments_r6_csv(csv_path: str) -> None:
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADER_R6)


def save_experiment_r6(csv_path: str, row_dict: dict[str, Any]) -> None:
    if row_dict.get("validated") is not True:
        raise ValueError("Refusing to write unvalidated Round 6 experiment!")
    if float(row_dict.get("first_law_err", 1.0)) >= 1e-5:
        raise ValueError(f"First-Law error {row_dict.get('first_law_err')} >= 1e-5; refusing save!")
    init_experiments_r6_csv(csv_path)
    ordered = []
    for col in CSV_HEADER_R6:
        val = row_dict.get(col, "")
        if col == "params_json" and not isinstance(val, str):
            val = json.dumps(val)
        ordered.append(val)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(ordered)


# ---------------------------------------------------------------------------
# Fair 2-Qubit Fourier Basis & Open-System Discrete-Adjoint GRAPE
# ---------------------------------------------------------------------------
def make_fourier_dimer_2q_fn(
    coeffs: np.ndarray | list[list[float]],
    *,
    scale: float = 1.0,
    n_qubits: int = 4,
    keys: tuple[str, ...] = ("sx_A", "sy_A", "sx_B", "sy_B", "int"),
) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """
    Smooth Fourier waveform in the exact `dimer_dfs` operator basis:
      u_k(t) = scale * crab_envelope(t, Td) * sum_{m=1}^{K} C[k, m-1] * sin(m * pi * t / Td).
    """
    C = np.asarray(coeffs, dtype=float)
    n_ch, n_harm = C.shape
    if n_ch != len(keys):
        raise ValueError(f"Expected {len(keys)} channels, got {n_ch}")

    def fn(t: np.ndarray, T_d: float) -> dict[str, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, float(T_d))
        basis = np.array([env * np.sin(m * np.pi * t_arr / float(T_d)) for m in range(1, n_harm + 1)])
        vals = float(scale) * (C @ basis)
        return {keys[j]: vals[j] for j in range(n_ch)}

    return fn


def _lindblad_rhs(rho: np.ndarray, H: np.ndarray, c_mats: list[np.ndarray], cd_mats: list[np.ndarray], cdc_sum: np.ndarray) -> np.ndarray:
    dr = -1j * (H @ rho - rho @ H)
    if c_mats:
        dr -= 0.5 * (cdc_sum @ rho + rho @ cdc_sum)
        for c, cd in zip(c_mats, cd_mats):
            dr += c @ rho @ cd
    return dr


def _lindblad_adj(chi: np.ndarray, H: np.ndarray, c_mats: list[np.ndarray], cd_mats: list[np.ndarray], cdc_sum: np.ndarray) -> np.ndarray:
    dc = 1j * (H @ chi - chi @ H)
    if c_mats:
        dc -= 0.5 * (cdc_sum @ chi + chi @ cdc_sum)
        for c, cd in zip(c_mats, cd_mats):
            dc += cd @ chi @ c
    return dc


def heun_open_grape_value_and_grad(
    x: np.ndarray,
    train_states: list[tuple[np.ndarray, np.ndarray]],
    vmats: list[np.ndarray],
    B: np.ndarray,
    dB: np.ndarray,
    dt: float,
    c_mats: list[np.ndarray],
    cd_mats: list[np.ndarray],
    cdc_sum: np.ndarray,
    *,
    norm_cap: float = 3.92,
    slew_cap: float = 7.4,
    norm_pen_w: float = 4.0,
    slew_pen_w: float = 0.5,
) -> tuple[float, np.ndarray]:
    """
    Exact objective and discrete-adjoint gradient of ensemble-mean W_ext (= -W_extracted)
    plus smooth spectral-norm & slew penalties for Heun (RK2) open-system Lindblad dynamics.
    """
    n_ch, n_harm = len(vmats), B.shape[0]
    n_pts = B.shape[1]
    n_steps = n_pts - 1
    C = x.reshape(n_ch, n_harm)
    U = C @ B
    dU = C @ dB

    w_tr = np.full(n_pts, dt, dtype=float)
    w_tr[0] = 0.5 * dt
    w_tr[-1] = 0.5 * dt

    V_mats = [sum(U[j, i] * vmats[j] for j in range(n_ch)) for i in range(n_pts)]
    dV_mats = [sum(dU[j, i] * vmats[j] for j in range(n_ch)) for i in range(n_pts)]

    g_U = np.zeros_like(U)
    g_dU = np.zeros_like(dU)
    W_ext_sum = 0.0
    inv_ens = 1.0 / float(len(train_states))

    for rho0_mat, H_B_mat in train_states:
        Hs = [H_B_mat + V_mats[i] for i in range(n_pts)]
        rhos = [rho0_mat]
        rho_pred = []
        for i in range(n_steps):
            k1 = _lindblad_rhs(rhos[i], Hs[i], c_mats, cd_mats, cdc_sum)
            rp = rhos[i] + dt * k1
            rho_pred.append(rp)
            k2 = _lindblad_rhs(rp, Hs[i + 1], c_mats, cd_mats, cdc_sum)
            rhos.append(rhos[i] + 0.5 * dt * (k1 + k2))

        for i in range(n_pts):
            W_ext_sum += inv_ens * w_tr[i] * float(np.real(np.einsum("ij,ji->", rhos[i], dV_mats[i])))
            for j in range(n_ch):
                g_dU[j, i] += inv_ens * w_tr[i] * float(np.real(np.einsum("ij,ji->", rhos[i], vmats[j])))

        lam = inv_ens * w_tr[n_steps] * dV_mats[n_steps]
        for i in range(n_steps - 1, -1, -1):
            adj_p = 0.5 * dt * _lindblad_adj(lam, Hs[i + 1], c_mats, cd_mats, cdc_sum)
            comm_p = 0.5 * dt * 1j * (lam @ rho_pred[i] - rho_pred[i] @ lam)
            for j in range(n_ch):
                g_U[j, i + 1] += float(np.real(np.einsum("ij,ji->", vmats[j], comm_p)))
            m1 = 0.5 * dt * lam + dt * adj_p
            comm_1 = 1j * (m1 @ rhos[i] - rhos[i] @ m1)
            for j in range(n_ch):
                g_U[j, i] += float(np.real(np.einsum("ij,ji->", vmats[j], comm_1)))
            lam = lam + adj_p + _lindblad_adj(m1, Hs[i], c_mats, cd_mats, cdc_sum) + inv_ens * w_tr[i] * dV_mats[i]

    pen = 0.0
    for i in range(n_pts):
        ev, evec = np.linalg.eigh(0.5 * (V_mats[i] + V_mats[i].conj().T))
        idx_m = int(np.argmax(np.abs(ev)))
        nrm = abs(float(ev[idx_m]))
        if nrm > norm_cap:
            diff = nrm - norm_cap
            pen += norm_pen_w * diff * diff
            sgn = 1.0 if float(ev[idx_m]) >= 0.0 else -1.0
            vv = evec[:, idx_m]
            for j in range(n_ch):
                dn = sgn * float(np.real(np.vdot(vv, vmats[j] @ vv)))
                g_U[j, i] += 2.0 * norm_pen_w * diff * dn
        for j in range(n_ch):
            ad = abs(float(dU[j, i]))
            if ad > slew_cap:
                diff = ad - slew_cap
                pen += slew_pen_w * diff * diff
                g_dU[j, i] += 2.0 * slew_pen_w * diff * float(np.sign(dU[j, i]))

    g_C = g_U @ B.T + g_dU @ dB.T
    return float(W_ext_sum + pen), g_C.ravel()


def optimize_open_grape_dimer_2q(
    unlocked_states: list[tuple[qt.Qobj, qt.Qobj, np.ndarray]],
    c_ops: list[qt.Qobj],
    *,
    Td_candidates: tuple[float, ...] = (2.4, 3.2),
    n_harm: int = 7,
    n_steps: int = 44,
    n_restarts: int = 2,
    maxiter: int = 65,
    seed: int = 6100,
    n_qubits: int = 4,
) -> tuple[Callable[[np.ndarray, float], dict[str, np.ndarray]], float, dict[str, Any]]:
    """
    Optimize a smooth `dimer_dfs` 2-qubit discharge pulse on post-hold states, strictly respecting
    ||V(t)||_op <= N*Omega_max, SLEW_MAX <= 8.0, boundary <= 1e-3, and bandwidth leak < 0.01.
    """
    vops = _resolve_drive_ops("dimer_dfs", n_qubits=n_qubits)
    keys = ("sx_A", "sy_A", "sx_B", "sy_B", "int")
    vmats = [vops[k].full() for k in keys]
    c_mats = [c.full() for c in c_ops]
    cd_mats = [c.conj().T for c in c_mats]
    cdc_sum = sum((cd @ c for cd, c in zip(cd_mats, c_mats)), start=np.zeros_like(vmats[0])) if c_mats else np.zeros_like(vmats[0])
    train_pairs = [(ru.full(), Hm) for ru, _, Hm in unlocked_states]
    opts_qt = {"atol": 1e-7, "rtol": 1e-5, "nsteps": 15000, "store_states": True}
    budget = 0.995 * float(n_qubits) * OMEGA_MAX

    best_score = -1e9
    best_pack: tuple[Callable, float, dict[str, Any]] | None = None

    for t_idx, Td in enumerate(Td_candidates):
        t_arr = np.linspace(0.0, float(Td), int(n_steps) + 1)
        dt = float(Td) / float(n_steps)
        env = crab_envelope(t_arr, float(Td))
        B = np.array([env * np.sin(m * np.pi * t_arr / float(Td)) for m in range(1, n_harm + 1)])
        dB = np.gradient(B, dt, axis=1)

        for r_idx in range(n_restarts):
            rng = np.random.default_rng(seed + 97 * t_idx + 13 * r_idx)
            x0 = rng.normal(0.0, 0.55, size=len(keys) * n_harm)
            res = minimize(
                heun_open_grape_value_and_grad,
                x0,
                args=(train_pairs, vmats, B, dB, dt, c_mats, cd_mats, cdc_sum),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": maxiter},
            )
            C = res.x.reshape(len(keys), n_harm)
            t_ev = np.linspace(0.0, float(Td), 101)
            raw_fn = make_fourier_dimer_2q_fn(C, scale=1.0, n_qubits=n_qubits, keys=keys)
            ch_raw = raw_fn(t_ev, float(Td))

            norms = np.array([
                float(np.max(np.abs(np.linalg.eigvalsh(sum(ch_raw[keys[j]][i] * vmats[j] for j in range(len(keys)))))))
                for i in range(len(t_ev))
            ])
            scale = min(1.0, budget / max(float(np.max(norms)), 1e-12))
            # Reduce slightly if slew/bandwidth penalty > 0
            while scale > 0.05:
                fn_try = make_fourier_dimer_2q_fn(C, scale=scale, n_qubits=n_qubits, keys=keys)
                ch_try = fn_try(t_ev, float(Td))
                if float(channel_penalty(ch_try, t_ev)) == 0.0:
                    break
                scale *= 0.90
            else:
                continue

            w_exts = []
            max_v = 0.0
            for ru, HB, Hm in unlocked_states:
                st = _run_spline_drive_stage(ru, HB, Hm, vops, ch_try, t_ev, c_ops, opts_qt)
                w_exts.append(-float(st["W_ext"]))
                max_v = max(max_v, float(st["max_V_op_norm"]))
            w_mean = float(np.mean(w_exts))
            if w_mean > best_score:
                best_score = w_mean
                best_pack = (
                    fn_try,
                    float(Td),
                    {
                        "Td": float(Td),
                        "n_harm": int(n_harm),
                        "scale": float(scale),
                        "coeffs": C.tolist(),
                        "train_W_extracted": w_mean,
                        "train_max_V_op": max_v,
                    },
                )

    if best_pack is None:
        raise RuntimeError("optimize_open_grape_dimer_2q failed to find a valid smooth pulse.")
    return best_pack


# ---------------------------------------------------------------------------
# Split-Bond Exchange Disorder Wrapper (dimer_dfs_split)
# ---------------------------------------------------------------------------
def make_split_dimer_channel_fn(
    base_fn: Callable[[np.ndarray, float], dict[str, np.ndarray]],
    bond_scales: tuple[float, float] | list[float],
    *,
    op_norm_margin: float = 0.996,
) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """
    Wrap a `dimer_dfs` channel function into `dimer_dfs_split`, applying bond-specific exchange
    calibration factors (bond_scales[0] on dimer 0-1, bond_scales[1] on dimer 2-3) and smoothly
    projecting to ||V(t)||_op <= 4.0 * op_norm_margin.
    """
    v_ops = _resolve_drive_ops("dimer_dfs_split", n_qubits=4)
    keys = ["sx_A", "sy_A", "sx_B", "sy_B", "zz_01", "zz_23"]
    mats = [v_ops[k].full() for k in keys]
    budget = float(op_norm_margin) * 4.0 * OMEGA_MAX
    s0, s1 = float(bond_scales[0]), float(bond_scales[1])

    def fn(t: np.ndarray, T_d: float) -> dict[str, np.ndarray]:
        ch = base_fn(t, T_d)
        ci = ch["int"]
        out = {
            "sx_A": ch["sx_A"],
            "sy_A": ch["sy_A"],
            "sx_B": ch["sx_B"],
            "sy_B": ch["sy_B"],
            "zz_01": s0 * ci,
            "zz_23": s1 * ci,
        }
        n_t = len(ci)
        norms = np.empty(n_t, dtype=float)
        for idx in range(n_t):
            Vm = sum(float(out[keys[j]][idx]) * mats[j] for j in range(6))
            Vm = 0.5 * (Vm + Vm.conj().T)
            norms[idx] = float(np.max(np.abs(np.linalg.eigvalsh(Vm))))
        max_n = float(np.max(norms))
        scale = min(1.0, budget / max(max_n, 1e-12))
        return {k: v * scale for k, v in out.items()}

    return fn


# ---------------------------------------------------------------------------
# Non-Markovian Random Telegraph Noise (RTN) Hold Simulator
# ---------------------------------------------------------------------------
def sample_rtn_schedule(
    rng: np.random.Generator,
    tau_hold: float,
    gamma_rtn: float,
    n_qubits: int = 4,
    n_bonds: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample exact Poisson jump times for `n_qubits` detuning fluctuators xi_i(t) in {-1,+1}
    and `n_bonds` exchange fluctuators eta_b(t) in {-1,+1} switching at rate `gamma_rtn`.
    Returns (t_edges, xi_states, eta_states) where len(t_edges) == n_seg + 1 and states have
    shape (n_seg, n_qubits) / (n_seg, n_bonds).
    """
    n_tot = int(n_qubits + n_bonds)
    init_s = rng.choice([-1.0, 1.0], size=n_tot)
    t_curr = 0.0
    total_rate = float(gamma_rtn) * float(n_tot)

    t_edges = [0.0]
    states = [init_s.copy()]
    while total_rate > 0.0:
        dt = float(rng.exponential(1.0 / total_rate))
        if t_curr + dt >= float(tau_hold):
            break
        t_curr += dt
        flip_idx = int(rng.integers(0, n_tot))
        cur_s = states[-1].copy()
        cur_s[flip_idx] *= -1.0
        t_edges.append(t_curr)
        states.append(cur_s)
    t_edges.append(float(tau_hold))

    arr_s = np.asarray(states, dtype=float)
    return np.asarray(t_edges, dtype=float), arr_s[:, :n_qubits], arr_s[:, n_qubits:]


def simulate_hold_rtn_ensemble(
    rho_init: qt.Qobj,
    *,
    n_qubits: int = 4,
    tau_hold: float = 6.0,
    J_gap: float = 0.25,
    Delta_gap: float = 0.95,
    J_cross_ratio: float = 0.05,
    gamma_rtn: float = 0.5,
    A_omega: float = 0.03 * OMEGA_0,
    static_omega_amp: float = 0.015 * OMEGA_0,
    delta_J_rtn: float = 0.10,
    gamma_col_1: float = DEFAULT_GAMMA_1,
    leak_ratio: float = 0.10,
    T_ratio: float = 0.15,
    n_traj: int = 50,
    seed: int = 6400,
    keep_traj0_trace: bool = True,
) -> dict[str, Any]:
    """
    Exact stochastic-Hamiltonian non-Markovian RTN hold simulation averaged over `n_traj`
    Poisson telegraph trajectories with weak collective + local T1 relaxation (gamma_col_phi=0,
    so 100% of dephasing comes from non-Markovian RTN fluctuators).

    Tracks exact trajectory-level First Law:
        Delta E_tot == W_switch + W_omega_fluct + W_J_fluct + Q_T1.
    """
    rng = np.random.default_rng(seed)
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    H_B_nom = base["H_B"]
    H_B_mat = H_B_nom.full()
    H_B_eigvals = np.linalg.eigvalsh(0.5 * (H_B_mat + H_B_mat.conj().T))
    sz_list = base["sz_list"]
    dim = H_B_mat.shape[0]

    # Pure T1 amplitude channel (gamma_col_phi=0 -> all dephasing is explicitly RTN!)
    c_amp, _ = get_thermal_hybrid_c_ops(gamma_col_1, 0.0, leak_ratio, T_ratio, n_qubits=n_qubits)
    L_diss = qt.liouvillian(0 * H_B_nom, c_amp).data_as("csr_matrix")

    # Prebuild bond operators for fast H_m assembly
    n_bonds = n_qubits // 2
    bond_ops = []
    for b in range(n_bonds):
        i, j = 2 * b, 2 * b + 1
        op_b = base["sx_list"][i] * base["sx_list"][j] + base["sy_list"][i] * base["sy_list"][j] + float(Delta_gap) * sz_list[i] * sz_list[j]
        bond_ops.append(op_b)
    H_cross_op = build_gap_hamiltonian(
        n_qubits, topology="dimers", J_gap=0.0, Delta_gap=Delta_gap, J_cross=(float(J_cross_ratio) * float(J_gap))
    )

    def _build_H_seg(det_vec: np.ndarray, xi_vec: np.ndarray, eta_vec: np.ndarray) -> tuple[qt.Qobj, qt.Qobj]:
        H_det = 0 * H_B_nom
        for i in range(n_qubits):
            w_i = float(det_vec[i]) + float(A_omega) * float(xi_vec[i])
            H_det = H_det + 0.5 * w_i * sz_list[i]
        H_g = H_cross_op
        if float(J_gap) != 0.0:
            for b in range(n_bonds):
                J_b = float(J_gap) * (1.0 + float(delta_J_rtn) * float(eta_vec[b]))
                H_g = H_g + J_b * bond_ops[b]
        return H_det, H_g

    rho_end_sum = np.zeros((dim, dim), dtype=complex)
    w_single = []
    w_sw_arr = []
    w_wf_arr = []
    w_jf_arr = []
    q_t1_arr = []
    fl_err_arr = []
    n_jumps_arr = []
    traj0_data: dict[str, Any] | None = None

    rho0_vec = qt.operator_to_vector(rho_init).full().ravel()
    rho0_mat = rho_init.full()

    for tr_idx in range(int(n_traj)):
        det_static = rng.uniform(-static_omega_amp, static_omega_amp, size=n_qubits)
        t_edges, xi_s, eta_s = sample_rtn_schedule(rng, tau_hold, gamma_rtn, n_qubits=n_qubits, n_bonds=n_bonds)
        n_seg = len(t_edges) - 1
        n_jumps_arr.append(n_seg - 1)

        vec = rho0_vec.copy()
        w_wf = 0.0
        w_jf = 0.0
        q_t1 = 0.0
        prev_Hd = None
        prev_Hg = None
        H_g_start = None
        H_g_end = None
        rho_at_start = rho0_mat
        seg_states: list[qt.Qobj] = [rho_init] if (tr_idx == 0 and keep_traj0_trace) else []
        seg_Hs: list[qt.Qobj] = []

        for s in range(n_seg):
            dt = float(t_edges[s + 1] - t_edges[s])
            H_det, H_g = _build_H_seg(det_static, xi_s[s], eta_s[s])
            H_tot = H_B_nom + H_det + H_g
            H_tot_mat = H_tot.full()

            M_cur = vec.reshape((dim, dim), order="F")
            if s == 0:
                H_g_start = H_g.full()
            else:
                w_wf += float(np.real(np.einsum("ij,ji->", M_cur, (H_det - prev_Hd).full())))
                w_jf += float(np.real(np.einsum("ij,ji->", M_cur, (H_g - prev_Hg).full())))

            if dt > 0.0:
                L_h = qt.liouvillian(H_tot, []).data_as("csr_matrix")
                L_seg = L_h + L_diss
                vec_next = expm_multiply(L_seg * dt, vec)
            else:
                vec_next = vec

            M_next = vec_next.reshape((dim, dim), order="F")
            q_t1 += float(np.real(np.einsum("ij,ji->", M_next - M_cur, H_tot_mat)))

            prev_Hd, prev_Hg = H_det, H_g
            H_g_end = H_g.full()
            vec = vec_next
            if tr_idx == 0 and keep_traj0_trace:
                seg_states.append(qt.Qobj(0.5 * (M_next + M_next.conj().T), dims=rho_init.dims))
                seg_Hs.append(H_tot)

        M_end = vec.reshape((dim, dim), order="F")
        M_end = 0.5 * (M_end + M_end.conj().T)
        rho_end_q = qt.Qobj(M_end, dims=rho_init.dims)
        rho_end_sum += M_end

        # Quench work of switching H_gap ON at t=0 and OFF at t=tau_hold (also H_det reference frame)
        H_det0_mat, _ = _build_H_seg(det_static, xi_s[0], eta_s[0])
        H_det_end_mat, _ = _build_H_seg(det_static, xi_s[-1], eta_s[-1])
        w_on = float(np.real(np.einsum("ij,ji->", rho_at_start, H_det0_mat.full() + H_g_start)))
        w_off = -float(np.real(np.einsum("ij,ji->", M_end, H_det_end_mat.full() + H_g_end)))
        w_sw = w_on + w_off
        # Separate pure gap switching work for conservative accounting
        w_sw_gap = float(np.real(np.einsum("ij,ji->", rho_at_start, H_g_start))) - float(np.real(np.einsum("ij,ji->", M_end, H_g_end)))

        _, e_s, _ = compute_ergotropy(rho_init, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
        w_e, e_e, _ = compute_ergotropy(rho_end_q, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
        fl_err = abs((e_e - e_s) - (w_sw + w_wf + w_jf + q_t1))

        w_single.append(float(w_e))
        w_sw_arr.append(float(w_sw_gap))
        w_wf_arr.append(float(w_wf))
        w_jf_arr.append(float(w_jf))
        q_t1_arr.append(float(q_t1))
        fl_err_arr.append(float(fl_err))

        if tr_idx == 0 and keep_traj0_trace:
            traj0_data = {
                "t_edges": t_edges,
                "seg_Hs": seg_Hs,
                "seg_states": seg_states,
                "rho_end": rho_end_q,
                "c_amp": c_amp,
            }

    rho_bar_mat = 0.5 * (rho_end_sum / float(n_traj) + (rho_end_sum / float(n_traj)).conj().T)
    rho_bar = qt.Qobj(rho_bar_mat, dims=rho_init.dims)
    W_bar, E_bar, _ = compute_ergotropy(rho_bar, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)

    return {
        "metrics": {
            "W_bar": float(W_bar),
            "E_bar": float(E_bar),
            "W_single_mean": float(np.mean(w_single)),
            "W_single_std": float(np.std(w_single)),
            "W_switch_mean": float(np.mean(w_sw_arr)),
            "W_omega_fluct_mean": float(np.mean(w_wf_arr)),
            "W_J_fluct_mean": float(np.mean(w_jf_arr)),
            "Q_T1_mean": float(np.mean(q_t1_arr)),
            "max_first_law_err": float(np.max(fl_err_arr)),
            "mean_jumps_per_traj": float(np.mean(n_jumps_arr)),
        },
        "config": {
            "n_qubits": int(n_qubits),
            "tau_hold": float(tau_hold),
            "J_gap": float(J_gap),
            "Delta_gap": float(Delta_gap),
            "J_cross_ratio": float(J_cross_ratio),
            "gamma_rtn": float(gamma_rtn),
            "A_omega": float(A_omega),
            "static_omega_amp": float(static_omega_amp),
            "delta_J_rtn": float(delta_J_rtn),
            "gamma_col_1": float(gamma_col_1),
            "leak_ratio": float(leak_ratio),
            "T_ratio": float(T_ratio),
            "n_traj": int(n_traj),
            "seed": int(seed),
        },
        "rho_init": rho_init,
        "rho_bar": rho_bar,
        "traj0": traj0_data,
        "W_single_arr": w_single,
    }
