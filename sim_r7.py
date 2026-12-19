"""
Round 7 simulation engine:
  1. Explicit Cavity-Dimer QED with coupling asymmetry g_k = g_0 * (1 + delta_g_k),
     thermal cavity bath kappa * (n_th + 1) / n_th, weak local qubit noise,
     both Local ME and Global Unified/Full-Secular KMS ME, exact First/Second Law
     and Fock-truncation tail tracking.
  2. Jointly-robust multi-ensemble discrete-adjoint GRAPE (Heun/RK2) optimizing
     3-channel antisymmetric dimer charge & discharge pulses simultaneously across
     delta_omega in [-3%, +3%] AND delta_J in [-20%, +20%] under ||V(t)||_op <= 4.0.
  3. Zero-work local differential phase trigger H_trig(t) = (Delta_trig(t)/2)(sz_0 - sz_1)
     and cavity-mediated extraction (vacuum Rabi swap & cavity emission with coherent vs
     incoherent decomposition) for N=2 and N=4 (simultaneous vs sequential).
  4. Validated CSV logger for `experiments_round7.csv`.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Callable

import numpy as np
import qutip as qt
from scipy.integrate import simpson
from scipy.optimize import minimize

from r2_utils import channel_penalty
from sim import (
    OMEGA_0,
    OMEGA_MAX,
    _build_battery_hamiltonian_with_disorder,
    compute_ergotropy,
    compute_ergotropy_decomposed,
    crab_envelope,
    get_base_operators,
)
from sim_r4 import _adjoint_dissipator, build_gap_hamiltonian, ideal_singlet_product_state
from sim_r5 import (
    _resolve_drive_ops,
    bose_n,
    spectral_weight_phi,
    von_neumann_entropy_nats,
)
from sim_r6 import _lindblad_adj, _lindblad_rhs

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_HEADER_R7 = [
    "exp_id",
    "stage",
    "N",
    "N_fock",
    "me_mode",
    "regime",
    "T_ratio",
    "J_gap",
    "Delta_c",
    "delta_g",
    "delta_J",
    "kappa",
    "W_hold",
    "W_ext_switch",
    "W_trig",
    "W_cav_max",
    "E_emit",
    "E_emit_coh",
    "E_emit_incoh",
    "W_extracted",
    "W_extracted_std",
    "eta_RT",
    "Delta_W_net_cons",
    "sigma_reduction",
    "Sigma_second_law",
    "fock_tail",
    "first_law_err",
    "step_conv_err",
    "validated",
    "notes",
    "params_json",
]


def init_experiments_r7_csv(csv_path: str) -> None:
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADER_R7)


def save_experiment_r7(csv_path: str, row_dict: dict[str, Any]) -> None:
    if row_dict.get("validated") is not True:
        raise ValueError("Refusing to write unvalidated Round 7 experiment!")
    if float(row_dict.get("first_law_err", 1.0)) >= 1e-5:
        raise ValueError(f"First-Law error {row_dict.get('first_law_err')} >= 1e-5; refusing save!")
    if row_dict.get("fock_tail", "") != "" and float(row_dict["fock_tail"]) >= 1e-4:
        raise ValueError(f"Fock tail {row_dict['fock_tail']} >= 1e-4; refusing save!")
    init_experiments_r7_csv(csv_path)
    ordered = []
    for col in CSV_HEADER_R7:
        val = row_dict.get(col, "")
        if col == "params_json" and not isinstance(val, str):
            val = json.dumps(val)
        ordered.append(val)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(ordered)


# ---------------------------------------------------------------------------
# Stage 1: Explicit Cavity-Dimer QED Simulator
# ---------------------------------------------------------------------------
def build_cavity_dimer_ops(n_qubits: int, n_fock: int) -> dict[str, Any]:
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    id_c = qt.qeye(n_fock)
    id_q = base["id_full"]
    a_loc = qt.destroy(n_fock)
    a = qt.tensor(id_q, a_loc)
    return {
        "base": base,
        "id_c": id_c,
        "id_q": id_q,
        "a_loc": a_loc,
        "a": a,
        "adag_a": a.dag() * a,
        "sx": [qt.tensor(op, id_c) for op in base["sx_list"]],
        "sy": [qt.tensor(op, id_c) for op in base["sy_list"]],
        "sz": [qt.tensor(op, id_c) for op in base["sz_list"]],
        "sm": [qt.tensor(op, id_c) for op in base["sm_list"]],
        "sp_a": [qt.tensor(op.dag(), a_loc) for op in base["sm_list"]],
        "sm_adag": [qt.tensor(op, a_loc.dag()) for op in base["sm_list"]],
    }


def _build_cavity_global_kms_c_ops(
    H_tot: qt.Qobj,
    ops: dict[str, Any],
    *,
    n_qubits: int,
    kappa: float,
    gamma_1_loc: float,
    gamma_phi_loc: float,
    T_ratio: float,
    phi_spectrum: str = "one_over_f",
    cluster_tol: float = 0.12,
    deph_tol: float = 1e-6,
    zero_tol: float = 1e-7,
) -> tuple[list[qt.Qobj], list[qt.Qobj]]:
    """
    Build finite-temperature KMS Global Master Equation jump operators in the joint
    qubit+cavity eigenbasis of H_tot, obeying exact detailed balance & Spohn Second Law.
    """
    H_mat = 0.5 * (H_tot.full() + H_tot.full().conj().T)
    eigvals, U = np.linalg.eigh(H_mat)
    U_dag = U.conj().T
    wmat = eigvals[None, :] - eigvals[:, None]  # wmat[a, b] = E_b - E_a
    dims = H_tot.dims

    c_kms: list[qt.Qobj] = []
    c_deph0: list[qt.Qobj] = []

    amp_specs: list[tuple[qt.Qobj, float]] = []
    if kappa > 0.0:
        amp_specs.append((ops["a"] + ops["a"].dag(), float(kappa)))
    if gamma_1_loc > 0.0:
        for sx_k in ops["sx"]:
            amp_specs.append((sx_k, float(gamma_1_loc)))

    phi_specs: list[tuple[qt.Qobj, float]] = []
    if gamma_phi_loc > 0.0:
        for sz_k in ops["sz"]:
            phi_specs.append((sz_k, 0.5 * float(gamma_phi_loc)))

    def _cluster_and_add(A_op: qt.Qobj, base_rate: float, is_phi: bool) -> None:
        A_eig = U_dag @ A_op.full() @ U
        mask_pos = wmat > (zero_tol if is_phi else zero_tol)
        # Zero-frequency pure dephasing
        if is_phi:
            mask0 = np.abs(wmat) <= deph_tol
            if np.any(mask0):
                L0 = np.where(mask0, A_eig, 0.0)
                if np.max(np.abs(L0)) > 1e-12:
                    c_deph0.append(qt.Qobj(np.sqrt(base_rate) * (U @ L0 @ U_dag), dims=dims))
        # Positive Bohr transitions clustered within cluster_tol
        pos_ws = wmat[mask_pos]
        if pos_ws.size == 0:
            return
        pos_ws = np.sort(pos_ws)
        clusters: list[list[float]] = [[float(pos_ws[0])]]
        for wv in pos_ws[1:]:
            if float(wv) - clusters[-1][-1] <= cluster_tol:
                clusters[-1].append(float(wv))
            else:
                clusters.append([float(wv)])

        for cl in clusters:
            w_lo, w_hi = cl[0], cl[-1]
            w_rep = 0.5 * (w_lo + w_hi)
            cmask = (wmat >= w_lo - 1e-12) & (wmat <= w_hi + 1e-12)
            # Downhill operator |a><b| with E_b - E_a ~ w_rep > 0
            L_down = np.where(cmask, A_eig, 0.0)
            if np.max(np.abs(L_down)) < 1e-12:
                continue
            sw = spectral_weight_phi(w_rep, phi_spectrum, omega_0=OMEGA_0) if is_phi else 1.0
            n_b = bose_n(w_rep, T_ratio, omega_0=OMEGA_0)
            g_down = base_rate * sw * (n_b + 1.0)
            g_up = base_rate * sw * n_b
            if g_down > 1e-15:
                c_kms.append(qt.Qobj(np.sqrt(g_down) * (U @ L_down @ U_dag), dims=dims))
            if g_up > 1e-15:
                L_up = L_down.conj().T
                c_kms.append(qt.Qobj(np.sqrt(g_up) * (U @ L_up @ U_dag), dims=dims))

    for op_a, r_a in amp_specs:
        _cluster_and_add(op_a, r_a, is_phi=False)
    for op_p, r_p in phi_specs:
        _cluster_and_add(op_p, r_p, is_phi=True)

    return c_kms, c_deph0


def simulate_cavity_dimer_hold(
    rho_q_init: qt.Qobj,
    *,
    n_qubits: int = 2,
    n_fock: int = 5,
    tau_hold: float = 6.0,
    g0: float = 0.25,
    delta_g_vec: list[float] | np.ndarray | None = None,
    Delta_c: float = 0.0,
    kappa: float = 0.30,
    J_gap: float = 0.25,
    Delta_gap: float = 0.95,
    J_cross_ratio: float = 0.05,
    detunings: list[float] | np.ndarray | None = None,
    gamma_1_loc: float = 0.006,
    gamma_phi_loc: float = 0.018,
    T_ratio: float = 0.15,
    phi_spectrum: str = "one_over_f",
    me_mode: str = "local",
    cluster_tol: float = 0.12,
    n_steps: int = 81,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    store_states: bool = True,
) -> dict[str, Any]:
    """
    Explicit Cavity-Dimer QED hold simulation starting in rho_q_init (x) |0><0|_cav.
    Tracks exact quench switching work W_ext, First Law, Spohn Second Law, and Fock tail.
    """
    ops = build_cavity_dimer_ops(n_qubits, n_fock)
    base = ops["base"]
    id_c = ops["id_c"]
    dets = np.zeros(n_qubits) if detunings is None else np.asarray(detunings, dtype=float)
    dgs = np.zeros(n_qubits) if delta_g_vec is None else np.asarray(delta_g_vec, dtype=float)

    H_B_q, H_B_mat, H_B_eigvals, _ = _build_battery_hamiltonian_with_disorder(n_qubits, OMEGA_0, dets)
    H_B_full = qt.tensor(H_B_q, id_c)
    j_cr = float(J_cross_ratio) * float(J_gap) if n_qubits >= 4 else 0.0
    H_gap_q = build_gap_hamiltonian(n_qubits, topology="dimers", J_gap=J_gap, Delta_gap=Delta_gap, J_cross=j_cr)
    H_gap_full = qt.tensor(H_gap_q, id_c)

    omega_c = OMEGA_0 + float(Delta_c)
    H_cav = omega_c * ops["adag_a"]
    for k in range(n_qubits):
        g_k = float(g0) * (1.0 + float(dgs[k]))
        H_cav = H_cav + g_k * (ops["sp_a"][k] + ops["sm_adag"][k])
    H_cav = 0.5 * (H_cav + H_cav.dag())

    H_tot = 0.5 * (H_B_full + H_gap_full + H_cav + (H_B_full + H_gap_full + H_cav).dag())
    rho0 = qt.tensor(rho_q_init, qt.fock_dm(n_fock, 0))

    if me_mode == "local":
        c_kms: list[qt.Qobj] = []
        c_deph0: list[qt.Qobj] = []
        n_c = bose_n(omega_c, T_ratio, omega_0=OMEGA_0)
        n_q = bose_n(OMEGA_0, T_ratio, omega_0=OMEGA_0)
        if kappa > 0.0:
            c_kms.append(np.sqrt(kappa * (n_c + 1.0)) * ops["a"])
            if n_c > 0.0:
                c_kms.append(np.sqrt(kappa * n_c) * ops["a"].dag())
        if gamma_1_loc > 0.0:
            for sm in ops["sm"]:
                c_kms.append(np.sqrt(gamma_1_loc * (n_q + 1.0)) * sm)
                if n_q > 0.0:
                    c_kms.append(np.sqrt(gamma_1_loc * n_q) * sm.dag())
        if gamma_phi_loc > 0.0:
            for sz in ops["sz"]:
                c_deph0.append(np.sqrt(0.5 * gamma_phi_loc) * sz)
    elif me_mode in ("global_unified", "global_full_secular"):
        ctol = 1e-6 if me_mode == "global_full_secular" else float(cluster_tol)
        c_kms, c_deph0 = _build_cavity_global_kms_c_ops(
            H_tot, ops, n_qubits=n_qubits, kappa=kappa,
            gamma_1_loc=gamma_1_loc, gamma_phi_loc=gamma_phi_loc,
            T_ratio=T_ratio, phi_spectrum=phi_spectrum, cluster_tol=ctol,
        )
    else:
        raise ValueError(f"Unknown me_mode: {me_mode!r}")

    c_ops = c_kms + c_deph0
    t_arr = np.linspace(0.0, float(tau_hold), int(n_steps))
    opts = {"atol": atol, "rtol": rtol, "nsteps": 30000, "store_states": True}
    L_tot = qt.liouvillian(H_tot, c_ops) if c_ops else H_tot
    res = qt.mesolve(L_tot, rho0, t_arr, options=opts)
    states = list(res.states)

    H_tot_mat = H_tot.full()
    H_gap_mat = H_gap_full.full()
    L_Htot = _adjoint_dissipator(c_ops, H_tot_mat)
    L_deph = _adjoint_dissipator(c_deph0, H_tot_mat)

    q_dot = np.empty(len(t_arr), dtype=float)
    qd_dot = np.empty(len(t_arr), dtype=float)
    s_arr = np.empty(len(t_arr), dtype=float)
    max_tail = 0.0
    q_sites = list(range(n_qubits))
    for i, st in enumerate(states):
        M = st.full()
        q_dot[i] = float(np.real(np.einsum("ij,ji->", M, L_Htot)))
        qd_dot[i] = float(np.real(np.einsum("ij,ji->", M, L_deph)))
        s_arr[i] = von_neumann_entropy_nats(st)
        rho_c_diag = np.real(np.diag(st.ptrace(n_qubits).full()))
        max_tail = max(max_tail, float(rho_c_diag[-1]))

    Q_total = float(simpson(q_dot, x=t_arr))
    Q_deph0 = float(simpson(qd_dot, x=t_arr))

    M0 = rho0.full()
    Me = states[-1].full()
    W_on = float(np.real(np.einsum("ij,ji->", M0, H_gap_mat)))
    W_off = -float(np.real(np.einsum("ij,ji->", Me, H_gap_mat)))
    W_ext = W_on + W_off

    E0_tot = float(np.real(np.einsum("ij,ji->", M0, (H_B_full + H_cav).full())))
    Ee_tot = float(np.real(np.einsum("ij,ji->", Me, (H_B_full + H_cav).full())))
    first_law_err = abs((Ee_tot - E0_tot) - (W_ext + Q_total))

    Delta_S = float(s_arr[-1] - s_arr[0])
    if T_ratio > 0.0:
        beta = 1.0 / (float(T_ratio) * OMEGA_0)
        Sigma_total = float(Delta_S - beta * Q_total)
    else:
        Sigma_total = float(-Q_total)

    rho_q_end = states[-1].ptrace(q_sites)
    W_hold, E_hold, _ = compute_ergotropy(rho_q_end, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
    n_cav_end = float(np.real((states[-1] * ops["adag_a"]).tr()))

    return {
        "metrics": {
            "W_hold": float(W_hold),
            "E_hold": float(E_hold),
            "W_ext": float(W_ext),
            "W_on": float(W_on),
            "W_off": float(W_off),
            "Q_total": Q_total,
            "Q_deph0": Q_deph0,
            "Delta_S_vn": Delta_S,
            "Sigma_total": Sigma_total,
            "first_law_err": float(first_law_err),
            "max_fock_tail": float(max_tail),
            "n_cav_end": n_cav_end,
        },
        "config": {
            "n_qubits": int(n_qubits),
            "n_fock": int(n_fock),
            "tau_hold": float(tau_hold),
            "g0": float(g0),
            "delta_g_vec": [float(v) for v in dgs],
            "Delta_c": float(Delta_c),
            "kappa": float(kappa),
            "J_gap": float(J_gap),
            "Delta_gap": float(Delta_gap),
            "J_cross_ratio": float(J_cross_ratio),
            "detunings": [float(v) for v in dets],
            "gamma_1_loc": float(gamma_1_loc),
            "gamma_phi_loc": float(gamma_phi_loc),
            "T_ratio": float(T_ratio),
            "phi_spectrum": phi_spectrum,
            "me_mode": me_mode,
            "cluster_tol": float(cluster_tol),
            "n_steps": int(n_steps),
            "rtol": float(rtol),
            "atol": float(atol),
        },
        "rho_q_init": rho_q_init,
        "rho_q_end": rho_q_end,
        "states": states if store_states else [],
    }


# ---------------------------------------------------------------------------
# Stage 2: Jointly-Robust Multi-Ensemble Discrete-Adjoint GRAPE
# ---------------------------------------------------------------------------
def make_antisym_fourier_dfs_fn(
    coeffs: np.ndarray | list[list[float]],
    *,
    scale: float = 1.0,
) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """
    Smooth 3-channel antisymmetric dimer DFS pulse mapped to `dimer_dfs` 5-channel format:
      sx_A = -sx_B = u_0(t), sy_A = -sy_B = u_1(t), int = u_2(t).
    """
    C = np.asarray(coeffs, dtype=float)
    n_harm = C.shape[1]

    def fn(t: np.ndarray, T_d: float) -> dict[str, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, float(T_d))
        B = np.array([env * np.sin(m * np.pi * t_arr / float(T_d)) for m in range(1, n_harm + 1)])
        U = float(scale) * (C @ B)
        return {"sx_A": U[0], "sy_A": U[1], "sx_B": -U[0], "sy_B": -U[1], "int": U[2]}

    return fn


def _joint_norm_slew_penalty(
    U: np.ndarray,
    dU: np.ndarray,
    g_U: np.ndarray,
    g_dU: np.ndarray,
    op_x: np.ndarray,
    op_y: np.ndarray,
    op_z_hi: np.ndarray,
    *,
    norm_cap: float = 3.85,
    slew_cap: float = 7.2,
) -> float:
    pen = 0.0
    for i in range(U.shape[1]):
        Vm = U[0, i] * op_x + U[1, i] * op_y + U[2, i] * op_z_hi
        ev, evec = np.linalg.eigh(0.5 * (Vm + Vm.conj().T))
        idx_m = int(np.argmax(np.abs(ev)))
        nrm = abs(float(ev[idx_m]))
        if nrm > norm_cap:
            diff = nrm - norm_cap
            pen += 4.0 * diff * diff
            sgn = 1.0 if float(ev[idx_m]) >= 0.0 else -1.0
            vv = evec[:, idx_m]
            for j, opj in enumerate((op_x, op_y, op_z_hi)):
                g_U[j, i] += 8.0 * diff * sgn * float(np.real(np.vdot(vv, opj @ vv)))
        for j in range(3):
            ad = abs(float(dU[j, i]))
            if ad > slew_cap:
                diff = ad - slew_cap
                pen += 0.5 * diff * diff
                g_dU[j, i] += 1.0 * diff * float(np.sign(dU[j, i]))
    return pen


def heun_joint_charge_val_grad(
    x: np.ndarray,
    train_data: list[tuple[np.ndarray, np.ndarray, float, float]],
    P_target: np.ndarray,
    op_x: np.ndarray,
    op_y: np.ndarray,
    op_z0: np.ndarray,
    op_z1: np.ndarray,
    B: np.ndarray,
    dB: np.ndarray,
    dt: float,
    c_mats: list[np.ndarray],
    cd_mats: list[np.ndarray],
    cdc_sum: np.ndarray,
    *,
    lam_var: float = 12.0,
    s_norm_hi: float = 1.20,
) -> tuple[float, np.ndarray]:
    """Objective & exact adjoint gradient for jointly-robust charging: -E[F] + lam_var * Var(F)."""
    n_harm = B.shape[0]
    n_steps = B.shape[1] - 1
    C = x.reshape(3, n_harm)
    U = C @ B
    dU = C @ dB

    fids = []
    g_U_list = []
    for r0, Hm, s0, s1 in train_data:
        V_z = s0 * op_z0 + s1 * op_z1
        vm = (op_x, op_y, V_z)
        Hs = [Hm + U[0, i] * op_x + U[1, i] * op_y + U[2, i] * V_z for i in range(n_steps + 1)]
        rhos = [r0]
        rps = []
        for i in range(n_steps):
            k1 = _lindblad_rhs(rhos[i], Hs[i], c_mats, cd_mats, cdc_sum)
            rp = rhos[i] + dt * k1
            rps.append(rp)
            k2 = _lindblad_rhs(rp, Hs[i + 1], c_mats, cd_mats, cdc_sum)
            rhos.append(rhos[i] + 0.5 * dt * (k1 + k2))
        fids.append(float(np.real(np.einsum("ij,ji->", rhos[-1], P_target))))

        lam = -P_target.copy()
        gU = np.zeros_like(U)
        for i in range(n_steps - 1, -1, -1):
            adj_p = 0.5 * dt * _lindblad_adj(lam, Hs[i + 1], c_mats, cd_mats, cdc_sum)
            comm_p = 0.5 * dt * 1j * (lam @ rps[i] - rps[i] @ lam)
            for j in range(3):
                gU[j, i + 1] += float(np.real(np.einsum("ij,ji->", vm[j], comm_p)))
            m1 = 0.5 * dt * lam + dt * adj_p
            comm_1 = 1j * (m1 @ rhos[i] - rhos[i] @ m1)
            for j in range(3):
                gU[j, i] += float(np.real(np.einsum("ij,ji->", vm[j], comm_1)))
            lam = lam + adj_p + _lindblad_adj(m1, Hs[i], c_mats, cd_mats, cdc_sum)
        g_U_list.append(gU)

    f_arr = np.asarray(fids, dtype=float)
    f_mean = float(np.mean(f_arr))
    f_var = float(np.var(f_arr))
    M = float(len(fids))
    g_U = np.zeros_like(U)
    for m in range(len(fids)):
        wm = (1.0 / M) - float(lam_var) * (2.0 * (f_arr[m] - f_mean) / M)
        g_U += wm * g_U_list[m]

    g_dU = np.zeros_like(dU)
    pen = _joint_norm_slew_penalty(U, dU, g_U, g_dU, op_x, op_y, float(s_norm_hi) * (op_z0 + op_z1))
    g_C = g_U @ B.T + g_dU @ dB.T
    return float(-f_mean + float(lam_var) * f_var + pen), g_C.ravel()


def heun_joint_discharge_val_grad(
    x: np.ndarray,
    train_data: list[tuple[np.ndarray, np.ndarray, float, float]],
    op_x: np.ndarray,
    op_y: np.ndarray,
    op_z0: np.ndarray,
    op_z1: np.ndarray,
    B: np.ndarray,
    dB: np.ndarray,
    dt: float,
    c_mats: list[np.ndarray],
    cd_mats: list[np.ndarray],
    cdc_sum: np.ndarray,
    *,
    lam_var: float = 4.0,
    s_norm_hi: float = 1.20,
) -> tuple[float, np.ndarray]:
    """Objective & exact adjoint gradient for jointly-robust discharge: E[W_ext] + lam_var * Var(W_ext)."""
    n_harm = B.shape[0]
    n_pts = B.shape[1]
    n_steps = n_pts - 1
    C = x.reshape(3, n_harm)
    U = C @ B
    dU = C @ dB

    w_tr = np.full(n_pts, dt, dtype=float)
    w_tr[0] = 0.5 * dt
    w_tr[-1] = 0.5 * dt

    w_exts = []
    g_U_list = []
    g_dU_list = []
    for r0, Hm, s0, s1 in train_data:
        V_z = s0 * op_z0 + s1 * op_z1
        vm = (op_x, op_y, V_z)
        Hs = [Hm + U[0, i] * op_x + U[1, i] * op_y + U[2, i] * V_z for i in range(n_pts)]
        dV_mats = [dU[0, i] * op_x + dU[1, i] * op_y + dU[2, i] * V_z for i in range(n_pts)]
        rhos = [r0]
        rps = []
        for i in range(n_steps):
            k1 = _lindblad_rhs(rhos[i], Hs[i], c_mats, cd_mats, cdc_sum)
            rp = rhos[i] + dt * k1
            rps.append(rp)
            k2 = _lindblad_rhs(rp, Hs[i + 1], c_mats, cd_mats, cdc_sum)
            rhos.append(rhos[i] + 0.5 * dt * (k1 + k2))

        w_e = 0.0
        g_dU_m = np.zeros_like(dU)
        for i in range(n_pts):
            w_e += w_tr[i] * float(np.real(np.einsum("ij,ji->", rhos[i], dV_mats[i])))
            for j in range(3):
                g_dU_m[j, i] += w_tr[i] * float(np.real(np.einsum("ij,ji->", rhos[i], vm[j])))
        w_exts.append(w_e)

        lam = w_tr[n_steps] * dV_mats[n_steps]
        gU_m = np.zeros_like(U)
        for i in range(n_steps - 1, -1, -1):
            adj_p = 0.5 * dt * _lindblad_adj(lam, Hs[i + 1], c_mats, cd_mats, cdc_sum)
            comm_p = 0.5 * dt * 1j * (lam @ rps[i] - rps[i] @ lam)
            for j in range(3):
                gU_m[j, i + 1] += float(np.real(np.einsum("ij,ji->", vm[j], comm_p)))
            m1 = 0.5 * dt * lam + dt * adj_p
            comm_1 = 1j * (m1 @ rhos[i] - rhos[i] @ m1)
            for j in range(3):
                gU_m[j, i] += float(np.real(np.einsum("ij,ji->", vm[j], comm_1)))
            lam = lam + adj_p + _lindblad_adj(m1, Hs[i], c_mats, cd_mats, cdc_sum) + w_tr[i] * dV_mats[i]
        g_U_list.append(gU_m)
        g_dU_list.append(g_dU_m)

    w_arr = np.asarray(w_exts, dtype=float)
    w_mean = float(np.mean(w_arr))
    w_var = float(np.var(w_arr))
    M = float(len(w_exts))
    g_U = np.zeros_like(U)
    g_dU = np.zeros_like(dU)
    for m in range(len(w_exts)):
        wm = (1.0 / M) + float(lam_var) * (2.0 * (w_arr[m] - w_mean) / M)
        g_U += wm * g_U_list[m]
        g_dU += wm * g_dU_list[m]

    pen = _joint_norm_slew_penalty(U, dU, g_U, g_dU, op_x, op_y, float(s_norm_hi) * (op_z0 + op_z1))
    g_C = g_U @ B.T + g_dU @ dB.T
    return float(w_mean + float(lam_var) * w_var + pen), g_C.ravel()


def _enforce_split_feasibility(
    C: np.ndarray, Td: float, op_x: np.ndarray, op_y: np.ndarray, op_z_hi: np.ndarray, *, max_op_norm: float = 3.96
) -> float:
    t_ev = np.linspace(0.0, float(Td), 101)
    scale = 1.0
    for _ in range(20):
        fn = make_antisym_fourier_dfs_fn(C, scale=scale)
        ch = fn(t_ev, float(Td))
        norms = np.array([
            float(np.max(np.abs(np.linalg.eigvalsh(
                0.5 * (
                    (ch["sx_A"][i] * op_x + ch["sy_A"][i] * op_y + ch["int"][i] * op_z_hi)
                    + (ch["sx_A"][i] * op_x + ch["sy_A"][i] * op_y + ch["int"][i] * op_z_hi).conj().T
                )
            ))))
            for i in range(len(t_ev))
        ])
        if float(np.max(norms)) <= max_op_norm and float(channel_penalty(ch, t_ev)) == 0.0:
            return scale
        if float(np.max(norms)) > max_op_norm:
            scale *= (max_op_norm / float(np.max(norms))) * 0.995
        else:
            scale *= 0.92
    return scale


def optimize_jointly_robust_pulse(
    kind: str,
    train_data: list[tuple[np.ndarray, np.ndarray, float, float]],
    c_ops: list[qt.Qobj],
    *,
    T_candidates: tuple[float, ...] = (3.6, 4.4),
    n_harm: int = 8,
    n_steps: int = 48,
    n_restarts: int = 2,
    maxiter: int = 75,
    lam_var: float = 12.0,
    seed: int = 7100,
) -> tuple[Callable[[np.ndarray, float], dict[str, np.ndarray]], float, dict[str, Any]]:
    """Optimize a jointly-robust charge or discharge pulse across (delta_omega, delta_J)."""
    vops = _resolve_drive_ops("dimer_dfs_split", 4)
    op_x = (vops["sx_A"] - vops["sx_B"]).full()
    op_y = (vops["sy_A"] - vops["sy_B"]).full()
    op_z0 = vops["zz_01"].full()
    op_z1 = vops["zz_23"].full()
    P_ss = ideal_singlet_product_state(4).full()
    c_mats = [c.full() for c in c_ops]
    cd_mats = [c.conj().T for c in c_mats]
    cdc_sum = sum((cd @ c for cd, c in zip(cd_mats, c_mats)), start=np.zeros_like(op_x))

    best_obj = 1e9
    best_pack = None

    for ti, Td in enumerate(T_candidates):
        t_arr = np.linspace(0.0, float(Td), int(n_steps) + 1)
        dt = float(Td) / float(n_steps)
        env = crab_envelope(t_arr, float(Td))
        B = np.array([env * np.sin(m * np.pi * t_arr / float(Td)) for m in range(1, n_harm + 1)])
        dB = np.gradient(B, dt, axis=1)

        for ri in range(n_restarts):
            rng = np.random.default_rng(seed + 101 * ti + 17 * ri)
            x0 = rng.normal(0.0, 0.30, size=3 * n_harm)
            x0[2 * n_harm] = 0.55 if ri % 2 == 0 else 0.70

            if kind == "charge":
                res = minimize(
                    lambda xv: heun_joint_charge_val_grad(
                        xv, train_data, P_ss, op_x, op_y, op_z0, op_z1, B, dB, dt, c_mats, cd_mats, cdc_sum, lam_var=lam_var
                    ),
                    x0,
                    jac=True, method="L-BFGS-B", options={"maxiter": maxiter},
                )
            elif kind == "discharge":
                res = minimize(
                    lambda xv: heun_joint_discharge_val_grad(
                        xv, train_data, op_x, op_y, op_z0, op_z1, B, dB, dt, c_mats, cd_mats, cdc_sum, lam_var=lam_var
                    ),
                    x0,
                    jac=True, method="L-BFGS-B", options={"maxiter": maxiter},
                )
            else:
                raise ValueError(kind)

            C = res.x.reshape(3, n_harm)
            sc = _enforce_split_feasibility(C, float(Td), op_x, op_y, 1.30 * (op_z0 + op_z1))
            C_sc = C * sc
            if kind == "charge":
                val, _ = heun_joint_charge_val_grad(
                    C_sc.ravel(), train_data, P_ss, op_x, op_y, op_z0, op_z1, B, dB, dt, c_mats, cd_mats, cdc_sum, lam_var=lam_var
                )
            else:
                val, _ = heun_joint_discharge_val_grad(
                    C_sc.ravel(), train_data, op_x, op_y, op_z0, op_z1, B, dB, dt, c_mats, cd_mats, cdc_sum, lam_var=lam_var
                )

            if val < best_obj:
                best_obj = val
                fn = make_antisym_fourier_dfs_fn(C_sc, scale=1.0)
                best_pack = (fn, float(Td), {"T": float(Td), "n_harm": int(n_harm), "scale": float(sc), "coeffs": C_sc.tolist(), "train_obj": float(val)})

    if best_pack is None:
        raise RuntimeError(f"optimize_jointly_robust_pulse({kind}) failed")
    return best_pack


# ---------------------------------------------------------------------------
# Stage 3: Zero-Work Phase Trigger & Cavity-Mediated Extraction
# ---------------------------------------------------------------------------
def _run_phase_trigger(
    rho_full: qt.Qobj,
    H_static: qt.Qobj,
    H_diff_z: qt.Qobj,
    c_ops: list[qt.Qobj],
    T_trig: float,
    *,
    n_steps: int = 61,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> tuple[qt.Qobj, float, float, float]:
    """
    Smooth differential detuning trigger H_trig(t) = (Delta_trig(t)/2) * H_diff_z,
    with integral Delta_trig(t) dt = pi rotating |S> <-> |T_0> while commuting with H_B.
    Returns (rho_end, W_trig, Q_trig, first_law_err).
    """
    t_arr = np.linspace(0.0, float(T_trig), int(n_steps))
    amp = np.pi / float(T_trig)  # since integral_0^T 2*sin^2(pi*t/T) dt = T

    def f_cb(t_val: float) -> float:
        s = float(np.sin(np.pi * float(t_val) / float(T_trig)))
        return amp * s * s

    f_arr = amp * (np.sin(np.pi * t_arr / float(T_trig)) ** 2)
    df_arr = (amp * np.pi / float(T_trig)) * np.sin(2.0 * np.pi * t_arr / float(T_trig))

    H_arg = [H_static, [H_diff_z, f_cb]]
    opts = {"atol": atol, "rtol": rtol, "nsteps": 30000, "store_states": True}
    res = qt.mesolve(H_arg, rho_full, t_arr, c_ops=c_ops, options=opts)
    states = list(res.states)

    Hs_mat = H_static.full()
    Hd_mat = H_diff_z.full()
    L_Hs = _adjoint_dissipator(c_ops, Hs_mat)
    L_Hd = _adjoint_dissipator(c_ops, Hd_mat)

    w_dot = np.empty(len(t_arr), dtype=float)
    q_dot = np.empty(len(t_arr), dtype=float)
    for i, st in enumerate(states):
        M = st.full()
        w_dot[i] = float(df_arr[i]) * float(np.real(np.einsum("ij,ji->", M, Hd_mat)))
        q_dot[i] = float(np.real(np.einsum("ij,ji->", M, L_Hs + float(f_arr[i]) * L_Hd)))

    W_trig = float(simpson(w_dot, x=t_arr))
    Q_trig = float(simpson(q_dot, x=t_arr))
    E_s = float(np.real(np.einsum("ij,ji->", rho_full.full(), Hs_mat)))
    E_e = float(np.real(np.einsum("ij,ji->", states[-1].full(), Hs_mat)))
    return states[-1], W_trig, Q_trig, abs((E_e - E_s) - (W_trig + Q_trig))


def simulate_cavity_extraction(
    rho_q_init: qt.Qobj,
    *,
    n_qubits: int = 2,
    n_fock: int = 5,
    mode: str = "single",  # "single" (N=2), "simultaneous" (N=4), "sequential" (N=4)
    g0: float = 0.30,
    kappa: float = 0.20,
    delta_g_vec: list[float] | np.ndarray | None = None,
    detunings: list[float] | np.ndarray | None = None,
    T_trig: float = 1.4,
    T_swap: float = 18.0,
    J_lock: float = 0.45,
    gamma_1_loc: float = 0.0,
    gamma_phi_loc: float = 0.0,
    n_steps_swap: int = 181,
    detune_park: float = 3.0,
) -> dict[str, Any]:
    """
    Zero-work phase trigger + resonant vacuum Rabi swap / cavity emission extraction.
    For mode="sequential" (N=4): locks/detunes Dimer 2 while Dimer 1 triggers and emits
    into the cavity, then brings Dimer 2 to resonance, triggers it, and emits into the cavity.
    """
    ops = build_cavity_dimer_ops(n_qubits, n_fock)
    id_c = ops["id_c"]
    dets = np.zeros(n_qubits) if detunings is None else np.asarray(detunings, dtype=float)
    dgs = np.zeros(n_qubits) if delta_g_vec is None else np.asarray(delta_g_vec, dtype=float)

    H_B_q, H_B_mat, _, _ = _build_battery_hamiltonian_with_disorder(n_qubits, OMEGA_0, dets)
    H_B_full = qt.tensor(H_B_q, id_c)
    H_cav_int = sum(
        (float(g0) * (1.0 + float(dgs[k])) * (ops["sp_a"][k] + ops["sm_adag"][k]) for k in range(n_qubits)),
        start=0 * H_B_full,
    )
    H_cav_res = OMEGA_0 * ops["adag_a"] + H_cav_int
    H_cav_res = 0.5 * (H_cav_res + H_cav_res.dag())
    H_static = H_B_full + H_cav_res

    c_ops: list[qt.Qobj] = []
    if kappa > 0.0:
        c_ops.append(np.sqrt(kappa) * ops["a"])
    if gamma_1_loc > 0.0:
        for sm in ops["sm"]:
            c_ops.append(np.sqrt(gamma_1_loc) * sm)
    if gamma_phi_loc > 0.0:
        for sz in ops["sz"]:
            c_ops.append(np.sqrt(0.5 * gamma_phi_loc) * sz)

    rho = qt.tensor(rho_q_init, qt.fock_dm(n_fock, 0))
    opts = {"atol": 1e-8, "rtol": 1e-6, "nsteps": 30000, "store_states": True}
    a_loc_mat = ops["a_loc"].full()
    H_cav_loc_mat = OMEGA_0 * (ops["a_loc"].dag() * ops["a_loc"]).full()
    H_cav_loc_eig = np.linalg.eigvalsh(H_cav_loc_mat)

    def _measure_cav_stage(states_seg: list[qt.Qobj], t_seg: np.ndarray):
        n_t = len(t_seg)
        n_arr = np.empty(n_t, dtype=float)
        a_abs2 = np.empty(n_t, dtype=float)
        eb_arr = np.empty(n_t, dtype=float)
        wcav_arr = np.empty(n_t, dtype=float)
        wincoh_arr = np.empty(n_t, dtype=float)
        wcoh_arr = np.empty(n_t, dtype=float)
        max_tail = 0.0
        for i, st in enumerate(states_seg):
            n_arr[i] = float(np.real((st * ops["adag_a"]).tr()))
            a_val = complex((st * ops["a"]).tr())
            a_abs2[i] = float(abs(a_val) ** 2)
            eb_arr[i] = float(np.real((st * H_B_full).tr()))
            rho_c = st.ptrace(n_qubits)
            rc_mat = rho_c.full()
            max_tail = max(max_tail, float(np.real(rc_mat[-1, -1])))
            wc, wi, wco, _, _ = compute_ergotropy_decomposed(rho_c, H_B_mat=H_cav_loc_mat, H_B_eigvals=H_cav_loc_eig)
            wcav_arr[i] = wc
            wincoh_arr[i] = wi
            wcoh_arr[i] = wco
        e_emit = float(OMEGA_0 * kappa * simpson(n_arr, x=t_seg))
        e_emit_coh = float(OMEGA_0 * kappa * simpson(a_abs2, x=t_seg))
        return {
            "t": t_seg, "n_cav": n_arr, "a_abs2": a_abs2, "E_B": eb_arr,
            "W_cav": wcav_arr, "W_cav_incoh": wincoh_arr, "W_cav_coh": wcoh_arr,
            "E_emit": e_emit, "E_emit_coh": e_emit_coh, "E_emit_incoh": e_emit - e_emit_coh,
            "max_tail": max_tail,
        }

    # Build differential detuning operators
    H_diff_0 = 0.5 * (ops["sz"][0] - ops["sz"][1])
    H_diff_all = H_diff_0 + (0.5 * (ops["sz"][2] - ops["sz"][3]) if n_qubits == 4 else 0 * H_B_full)

    if mode in ("single", "simultaneous"):
        H_trig_op = H_diff_0 if mode == "single" else H_diff_all
        # Decouple cavity interaction during the fast local differential-Z phase gate (exact W_trig ~ 0)
        H_trig_base = H_B_full + OMEGA_0 * ops["adag_a"]
        rho_t, w_tr, q_tr, fl_tr = _run_phase_trigger(rho, H_trig_base, H_trig_op, c_ops, T_trig)
        w_sw_c = float(np.real((H_cav_int * rho_t).tr()))
        t_sw = np.linspace(0.0, float(T_swap), int(n_steps_swap))
        res_sw = qt.mesolve(H_static, rho_t, t_sw, c_ops=c_ops, options=opts)
        seg = _measure_cav_stage(list(res_sw.states), t_sw)
        E_s = float(np.real((rho * H_trig_base).tr()))
        E_e = float(np.real((res_sw.states[-1] * H_static).tr()))
        L_Hst = _adjoint_dissipator(c_ops, H_static.full())
        q_sw = float(simpson([float(np.real(np.einsum("ij,ji->", st.full(), L_Hst))) for st in res_sw.states], x=t_sw))
        fl_tot = abs((E_e - E_s) - (w_tr + w_sw_c + q_tr + q_sw))

        return {
            "metrics": {
                "W_trig": float(w_tr),
                "W_park_switch": float(w_sw_c),
                "E_B_init": float(np.real((rho * H_B_full).tr())),
                "E_B_end": float(seg["E_B"][-1]),
                "E_cav_max": float(OMEGA_0 * np.max(seg["n_cav"])),
                "W_cav_max": float(np.max(seg["W_cav"])),
                "W_cav_incoh_at_max": float(seg["W_cav_incoh"][int(np.argmax(seg["W_cav"]))]),
                "W_cav_coh_at_max": float(seg["W_cav_coh"][int(np.argmax(seg["W_cav"]))]),
                "E_emit": float(seg["E_emit"]),
                "E_emit_coh": float(seg["E_emit_coh"]),
                "E_emit_incoh": float(seg["E_emit_incoh"]),
                "max_fock_tail": float(seg["max_tail"]),
                "first_law_err": float(max(fl_tr, fl_tot)),
            },
            "trace": seg,
            "rho_end": res_sw.states[-1],
        }

    if mode in ("sequential", "sequential_nodetune"):
        if n_qubits != 4:
            raise ValueError("sequential mode requires n_qubits=4")
        use_det1 = (mode == "sequential")
        # Step 1: Lock Dimer 2 with +J_lock (shifts |S>_2 -> |T0>_2 off-resonance from cavity)
        H_lock_2 = qt.tensor(build_gap_hamiltonian(4, topology="dimers", J_gap=J_lock, bond_scales=[0.0, 1.0]), id_c)
        H_s1_trig = H_B_full + H_lock_2 + OMEGA_0 * ops["adag_a"]
        H_s1_res = H_B_full + H_lock_2 + H_cav_res
        w_lk2_on = float(np.real((H_lock_2 * rho).tr()))
        rho_t1, w_tr1, q_tr1, fl_tr1 = _run_phase_trigger(rho, H_s1_trig, H_diff_0, c_ops, T_trig)
        w_sw1 = float(np.real((H_cav_int * rho_t1).tr()))
        t_sw1 = np.linspace(0.0, float(T_swap) * 0.5, int(n_steps_swap // 2) + 1)
        res1 = qt.mesolve(H_s1_res, rho_t1, t_sw1, c_ops=c_ops, options=opts)
        seg1 = _measure_cav_stage(list(res1.states), t_sw1)
        rho_mid = res1.states[-1]
        w_lk2_off = -float(np.real((H_lock_2 * rho_mid).tr()))

        # Step 2: Unlock Dimer 2; optionally detune empty Dimer 1 (Delta_z = detune_park) to prevent
        # cavity-mediated re-absorption into (|T0>_1|gg>_2 - |gg>_1|T0>_2)/sqrt(2)
        H_blk_1 = (0.5 * float(detune_park) * (ops["sz"][0] + ops["sz"][1])) if use_det1 else (0 * H_B_full)
        w_blk_on = float(np.real((H_blk_1 * rho_mid).tr()))
        w_c_off = -float(np.real((H_cav_int * rho_mid).tr()))
        H_diff_2 = 0.5 * (ops["sz"][2] - ops["sz"][3])
        H_s2_trig = H_B_full + H_blk_1 + OMEGA_0 * ops["adag_a"]
        H_s2_res = H_B_full + H_blk_1 + H_cav_res
        rho_t2, w_tr2, q_tr2, fl_tr2 = _run_phase_trigger(rho_mid, H_s2_trig, H_diff_2, c_ops, T_trig)
        w_sw2 = float(np.real((H_cav_int * rho_t2).tr()))
        t_sw2 = np.linspace(0.0, float(T_swap) * 0.5, int(n_steps_swap // 2) + 1)
        res2 = qt.mesolve(H_s2_res, rho_t2, t_sw2, c_ops=c_ops, options=opts)
        seg2 = _measure_cav_stage(list(res2.states), t_sw2)
        w_blk_off = -float(np.real((H_blk_1 * res2.states[-1]).tr()))

        L_H1 = _adjoint_dissipator(c_ops, H_s1_res.full())
        L_H2 = _adjoint_dissipator(c_ops, H_s2_res.full())
        q_sw1 = float(simpson([float(np.real(np.einsum("ij,ji->", st.full(), L_H1))) for st in res1.states], x=t_sw1))
        q_sw2 = float(simpson([float(np.real(np.einsum("ij,ji->", st.full(), L_H2))) for st in res2.states], x=t_sw2))

        E_0_tot = float(np.real((rho * (H_B_full + OMEGA_0 * ops["adag_a"])).tr()))
        E_e_tot = float(np.real((res2.states[-1] * H_static).tr()))
        W_all = w_lk2_on + w_tr1 + w_sw1 + w_lk2_off + w_blk_on + w_c_off + w_tr2 + w_sw2 + w_blk_off
        fl_tot = abs((E_e_tot - E_0_tot) - (W_all + q_tr1 + q_sw1 + q_tr2 + q_sw2))

        t_comb = np.concatenate([seg1["t"], seg1["t"][-1] + seg2["t"][1:]])
        eb_comb = np.concatenate([seg1["E_B"], seg2["E_B"][1:]])
        ncav_comb = np.concatenate([seg1["n_cav"], seg2["n_cav"][1:]])
        wcav_comb = np.concatenate([seg1["W_cav"], seg2["W_cav"][1:]])

        return {
            "metrics": {
                "W_trig": float(w_tr1 + w_tr2),
                "W_lock2_switch": float(w_lk2_on + w_lk2_off),
                "W_det1_switch": float(w_blk_on + w_blk_off),
                "W_park_switch": float(w_sw1 + w_c_off + w_sw2),
                "E_B_init": float(np.real((rho * H_B_full).tr())),
                "E_B_end": float(seg2["E_B"][-1]),
                "E_cav_max": float(OMEGA_0 * np.max(ncav_comb)),
                "W_cav_max": float(max(np.max(seg1["W_cav"]), np.max(seg2["W_cav"]))),
                "W_cav_sum_peaks": float(np.max(seg1["W_cav"]) + np.max(seg2["W_cav"])),
                "W_cav_incoh_at_max": float(seg1["W_cav_incoh"][int(np.argmax(seg1["W_cav"]))] + seg2["W_cav_incoh"][int(np.argmax(seg2["W_cav"]))]),
                "W_cav_coh_at_max": float(seg1["W_cav_coh"][int(np.argmax(seg1["W_cav"]))] + seg2["W_cav_coh"][int(np.argmax(seg2["W_cav"]))]),
                "E_emit": float(seg1["E_emit"] + seg2["E_emit"]),
                "E_emit_coh": float(seg1["E_emit_coh"] + seg2["E_emit_coh"]),
                "E_emit_incoh": float(seg1["E_emit_incoh"] + seg2["E_emit_incoh"]),
                "max_fock_tail": float(max(seg1["max_tail"], seg2["max_tail"])),
                "first_law_err": float(max(fl_tr1, fl_tr2, fl_tot)),
            },
            "trace": {"t": t_comb, "E_B": eb_comb, "n_cav": ncav_comb, "W_cav": wcav_comb, "seg1": seg1, "seg2": seg2},
            "rho_end": res2.states[-1],
        }

    raise ValueError(f"Unknown extraction mode: {mode!r}")
