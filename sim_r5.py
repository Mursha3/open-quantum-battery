"""
Round 5 simulation engine for the Open Quantum Battery:
  1. Finite-temperature KMS Global Master Equation (Ohmic and 1/f + white floor spectra)
     with exact First-Law (Delta E = W + Q) and Spohn Second-Law (Sigma = Delta S - beta Q >= 0) tracking.
  2. Complete 5-stage physical battery cycle:
       Charge -> Smooth Lock (+J_gap) -> Hold (KMS Global ME) -> Smooth Unlock (+J_gap) -> Real Noisy Discharge
     using CubicSpline C^2 drives and Simpson quadrature for exact work extraction & round-trip efficiency eta_RT.
  3. Asymmetric dimer hybrid-capacity builder (50% DFS, 65% Hybrid, 75% Hybrid, 100% Bright J=0)
     under unified spectral-norm budget ||V(t)||_op <= N * Omega_max.
  4. Physical SI/frequency/time mapping helpers for Si/SiGe spin qubits and superconducting transmons.
"""

from __future__ import annotations

import csv
import json
import os
from functools import lru_cache
from typing import Any, Callable

import numpy as np
import qutip as qt
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline

from sim import (
    DEFAULT_GAMMA_1,
    DEFAULT_GAMMA_PHI,
    OMEGA_0,
    OMEGA_MAX,
    _build_battery_hamiltonian_with_disorder,
    compute_dark_rate,
    compute_ergotropy,
    crab_envelope,
    get_base_operators,
    get_normalized_interaction_ops,
)
from sim_r4 import _adjoint_dissipator, build_gap_hamiltonian, compute_dimer_singlet_fidelity

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

KB_OVER_H_MHZ_PER_MK = 20.83661912  # k_B / h in MHz / mK

CSV_HEADER_R5 = [
    "exp_id",
    "stage",
    "N",
    "regime",
    "me_mode",
    "phi_spectrum",
    "T_ratio",
    "J_gap",
    "r_leak",
    "tau_hold",
    "capacity_pct",
    "W_charge_in",
    "W_lock_unlock",
    "W_hold_erg",
    "W_extracted",
    "W_extracted_net",
    "E_in_total",
    "eta_RT",
    "eta_RT_rev",
    "Delta_W_net_cons",
    "W_hold_std",
    "W_extracted_std",
    "sigma_reduction",
    "Q_total",
    "Sigma_second_law",
    "first_law_err",
    "step_conv_err",
    "validated",
    "notes",
    "params_json",
]


def init_experiments_r5_csv(csv_path: str) -> None:
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADER_R5)


def save_experiment_r5(csv_path: str, row_dict: dict[str, Any]) -> None:
    if row_dict.get("validated") is not True:
        raise ValueError("Refusing to write unvalidated Round 5 experiment!")
    if float(row_dict.get("first_law_err", 1.0)) >= 1e-5:
        raise ValueError(f"First-Law error {row_dict.get('first_law_err')} >= 1e-5; refusing save!")
    init_experiments_r5_csv(csv_path)
    ordered = []
    for col in CSV_HEADER_R5:
        val = row_dict.get(col, "")
        if col == "params_json" and not isinstance(val, str):
            val = json.dumps(val)
        ordered.append(val)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(ordered)


# ---------------------------------------------------------------------------
# Thermal / KMS Spectral Functions & Entropic Utilities
# ---------------------------------------------------------------------------
def bose_n(omega: float, T_ratio: float, omega_0: float = OMEGA_0) -> float:
    """Bose-Einstein occupation n_B(omega) at dimensionless T_ratio = k_B T / omega_0."""
    if T_ratio <= 0.0 or omega <= 0.0:
        return 0.0
    x = float(omega) / (float(T_ratio) * float(omega_0))
    if x >= 700.0:
        return 0.0
    return float(1.0 / np.expm1(x))


def spectral_weight_phi(
    omega: float,
    spectrum: str = "ohmic",
    *,
    omega_0: float = OMEGA_0,
    omega_c: float = 4.0,
    omega_ir: float = 0.05,
    s0: float = 0.15,
) -> float:
    """
    Dimensionless spectral-density weight S_phi(omega) modulating longitudinal bath rates at omega > 0:
      - 'flat':       1.0
      - 'ohmic':      (omega / omega_0) * exp(-(omega - omega_0) / omega_c)  [=1 at omega=omega_0]
      - 'one_over_f': A / (omega + omega_ir) + s0  [normalized =1.0 at omega=1.0 (J_gap=0.25)]
    """
    w = abs(float(omega))
    if spectrum == "flat":
        return 1.0
    if spectrum == "ohmic":
        return float((w / omega_0) * np.exp(-(w - omega_0) / omega_c))
    if spectrum == "one_over_f":
        A = (1.0 - float(s0)) * (1.0 + float(omega_ir))
        return float(A / (w + float(omega_ir)) + float(s0))
    raise ValueError(f"Unknown phi_spectrum: {spectrum!r}")


def thermal_gibbs_state(H_op: qt.Qobj, T_ratio: float, omega_0: float = OMEGA_0) -> qt.Qobj:
    """Exact Gibbs state rho_th = exp(-beta H) / Z (at T_ratio=0 returns ground projector)."""
    H_mat = 0.5 * (H_op.full() + H_op.full().conj().T)
    evals, U = np.linalg.eigh(H_mat)
    e0 = float(evals[0])
    if T_ratio <= 0.0:
        weights = np.where(np.abs(evals - e0) < 1e-10, 1.0, 0.0)
    else:
        beta = 1.0 / (float(T_ratio) * float(omega_0))
        x = np.clip(-beta * (evals - e0), -700.0, 0.0)
        weights = np.exp(x)
    weights = weights / float(np.sum(weights))
    M = (U * weights[None, :]) @ U.conj().T
    M = 0.5 * (M + M.conj().T)
    return qt.Qobj(M, dims=H_op.dims)


def von_neumann_entropy_nats(rho: qt.Qobj) -> float:
    """Von Neumann entropy S_vN(rho) = -Tr(rho ln rho) in nats (matches beta * Q in Spohn's inequality)."""
    M = 0.5 * (rho.full() + rho.full().conj().T)
    vals = np.linalg.eigvalsh(M)
    vals = vals[vals > 1e-15]
    return float(-np.sum(vals * np.log(vals)))


@lru_cache(maxsize=64)
def get_thermal_hybrid_c_ops(
    gamma_col_1: float,
    gamma_col_phi: float,
    leak_ratio: float,
    T_ratio: float,
    n_qubits: int = 4,
) -> tuple[list[qt.Qobj], list[qt.Qobj]]:
    """
    Hybrid collective + local Lindblad operators for Charge/Lock/Unlock/Discharge stages,
    including finite-T KMS excitation rates n_B(omega_0) on amplitude channels.
    Returns (c_ops_amp, c_ops_deph).
    """
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    n0 = bose_n(OMEGA_0, T_ratio, omega_0=OMEGA_0)
    r_down = np.sqrt(float(gamma_col_1) * (n0 + 1.0)) if gamma_col_1 > 0.0 else 0.0
    r_up = np.sqrt(float(gamma_col_1) * n0) if (gamma_col_1 > 0.0 and n0 > 0.0) else 0.0

    c_amp: list[qt.Qobj] = []
    c_deph: list[qt.Qobj] = []

    if r_down > 0.0:
        c_amp.append(r_down * base["J_m"])
    if r_up > 0.0:
        c_amp.append(r_up * base["J_p"])
    if gamma_col_phi > 0.0:
        c_deph.append(np.sqrt(0.5 * float(gamma_col_phi)) * base["J_z"])

    if leak_ratio > 0.0:
        g1_l = float(leak_ratio) * float(gamma_col_1)
        gp_l = float(leak_ratio) * float(gamma_col_phi)
        rd_l = np.sqrt(g1_l * (n0 + 1.0)) if g1_l > 0.0 else 0.0
        ru_l = np.sqrt(g1_l * n0) if (g1_l > 0.0 and n0 > 0.0) else 0.0
        for sm in base["sm_list"]:
            if rd_l > 0.0:
                c_amp.append(rd_l * sm)
            if ru_l > 0.0:
                c_amp.append(ru_l * sm.dag())
        if gp_l > 0.0:
            rphi_l = np.sqrt(0.5 * gp_l)
            for sz in base["sz_list"]:
                c_deph.append(rphi_l * sz)

    return c_amp, c_deph


def build_kms_global_c_ops(
    H_tot: qt.Qobj,
    n_qubits: int,
    *,
    gamma_col_1: float = DEFAULT_GAMMA_1,
    gamma_col_phi: float = DEFAULT_GAMMA_PHI,
    leak_ratio: float = 0.10,
    T_ratio: float = 0.0,
    phi_spectrum: str = "ohmic",
    cluster_tol: float = 0.15,
    deph_tol: float = 1e-6,
    zero_tol: float = 1e-7,
    include_finite_phi: bool = True,
) -> tuple[list[qt.Qobj], list[qt.Qobj]]:
    """
    Build finite-temperature KMS Global Master Equation jump operators in the eigenbasis of H_tot.

    - Transverse amplitude bath (J_+ + J_- at gamma_col_1, sx_k at r * gamma_col_1):
      Flat amplitude spectrum with exact KMS pair (gamma*(n_B+1) downhill, gamma*n_B uphill).
    - Longitudinal dephasing/z bath (J_z at 0.5*gamma_col_phi, sz_k at 0.5*r*gamma_col_phi):
      1) Zero-frequency pure dephasing |E_b - E_a| <= deph_tol at nominal rate (zero heat).
      2) Finite-frequency transitions omega_{ba} > zero_tol modulated by phi_spectrum (ohmic or 1/f),
         inducing KMS uphill/downhill transitions (e.g. |S> <-> |T_0> at omega = 4*J_gap) when T > 0!
    Returns (c_ops_amp_kms, c_ops_deph_zero).
    """
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    sx, sz = base["sx_list"], base["sz_list"]
    J_x_full = base["J_p"] + base["J_m"]

    H_mat = 0.5 * (H_tot.full() + H_tot.full().conj().T)
    eigvals, U = np.linalg.eigh(H_mat)
    U_dag = U.conj().T
    wmat = eigvals[None, :] - eigvals[:, None]  # wmat[a, b] = E_b - E_a
    dims = H_tot.dims

    c_ops_kms: list[qt.Qobj] = []
    c_ops_deph0: list[qt.Qobj] = []

    amp_specs: list[tuple[qt.Qobj, float]] = []
    phi_specs: list[tuple[qt.Qobj, float]] = []

    if gamma_col_1 > 0.0:
        amp_specs.append((J_x_full, float(gamma_col_1)))
    if gamma_col_phi > 0.0:
        phi_specs.append((base["J_z"], 0.5 * float(gamma_col_phi)))
    if leak_ratio > 0.0:
        r_g1 = float(leak_ratio) * float(gamma_col_1)
        r_gphi = 0.5 * float(leak_ratio) * float(gamma_col_phi)
        for k in range(n_qubits):
            if r_g1 > 0.0:
                amp_specs.append((sx[k], r_g1))
            if r_gphi > 0.0:
                phi_specs.append((sz[k], r_gphi))

    def _add_clustered_kms(A_op: qt.Qobj, base_rate: float, spec_kind: str) -> None:
        if base_rate <= 0.0:
            return
        At = U_dag @ A_op.full() @ U
        pairs = np.argwhere((wmat > zero_tol) & (np.abs(At) > 1e-12))
        if len(pairs) == 0:
            return
        ws = np.array([wmat[a, b] for a, b in pairs], dtype=float)
        order = np.argsort(ws)

        clusters: list[list[int]] = []
        cur = [int(order[0])]
        ref_w = float(ws[order[0]])
        for oi in order[1:]:
            oi_i = int(oi)
            if ws[oi_i] - ref_w <= cluster_tol:
                cur.append(oi_i)
            else:
                clusters.append(cur)
                cur = [oi_i]
                ref_w = float(ws[oi_i])
        clusters.append(cur)

        for cl in clusters:
            w_bar = float(np.mean([ws[oi_i] for oi_i in cl]))
            M_eig = np.zeros_like(At)
            for oi_i in cl:
                a, b = int(pairs[oi_i, 0]), int(pairs[oi_i, 1])
                M_eig[a, b] = At[a, b]
            L_down_lab = U @ M_eig @ U_dag
            if np.linalg.norm(L_down_lab) <= 1e-12:
                continue

            wt = 1.0 if spec_kind == "flat" else spectral_weight_phi(w_bar, phi_spectrum)
            rate_eff = base_rate * wt
            if rate_eff <= 0.0:
                continue
            nb = bose_n(w_bar, T_ratio, omega_0=OMEGA_0)
            c_ops_kms.append(qt.Qobj(np.sqrt(rate_eff * (nb + 1.0)) * L_down_lab, dims=dims))
            if nb > 0.0:
                c_ops_kms.append(qt.Qobj(np.sqrt(rate_eff * nb) * L_down_lab.conj().T, dims=dims))

    for A_op, rate in amp_specs:
        _add_clustered_kms(A_op, rate, "flat")

    for A_op, rate in phi_specs:
        At = U_dag @ A_op.full() @ U
        M0 = np.where(np.abs(wmat) <= deph_tol, At, 0.0)
        if np.linalg.norm(M0) > 1e-12:
            L0 = U @ M0 @ U_dag
            L0 = 0.5 * (L0 + L0.conj().T)
            c_ops_deph0.append(qt.Qobj(np.sqrt(rate) * L0, dims=dims))
        if include_finite_phi:
            _add_clustered_kms(A_op, rate, phi_spectrum)

    return c_ops_kms, c_ops_deph0


# ---------------------------------------------------------------------------
# Stage 1 KMS Hold Simulator
# ---------------------------------------------------------------------------
def simulate_hold_kms(
    rho_init: qt.Qobj,
    H_B_real: qt.Qobj,
    H_B_mat: np.ndarray,
    H_B_eigvals: np.ndarray,
    H_gap: qt.Qobj,
    *,
    tau_hold: float = 6.0,
    n_qubits: int = 4,
    gamma_col_1: float = DEFAULT_GAMMA_1,
    gamma_col_phi: float = DEFAULT_GAMMA_PHI,
    leak_ratio: float = 0.10,
    T_ratio: float = 0.0,
    phi_spectrum: str = "ohmic",
    me_mode: str = "global_unified",
    cluster_tol: float = 0.15,
    include_finite_phi: bool = True,
    n_steps: int = 161,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    store_states: bool = True,
) -> dict[str, Any]:
    """
    Simulate static-hold under KMS Global ME (or thermal Local ME) with exact
    First-Law and Spohn Second-Law (Sigma_tot = Delta S_vN - beta Q >= 0) tracking.
    """
    H_gap_h = 0.5 * (H_gap + H_gap.dag())
    H_tot = H_B_real + H_gap_h
    H_gap_mat = H_gap_h.full()

    if me_mode == "local":
        c_kms, c_deph0 = get_thermal_hybrid_c_ops(gamma_col_1, gamma_col_phi, leak_ratio, T_ratio, n_qubits=n_qubits)
    elif me_mode in ("global_unified", "global_full_secular"):
        ctol = 1e-6 if me_mode == "global_full_secular" else float(cluster_tol)
        c_kms, c_deph0 = build_kms_global_c_ops(
            H_tot,
            n_qubits=n_qubits,
            gamma_col_1=gamma_col_1,
            gamma_col_phi=gamma_col_phi,
            leak_ratio=leak_ratio,
            T_ratio=T_ratio,
            phi_spectrum=phi_spectrum,
            cluster_tol=ctol,
            include_finite_phi=include_finite_phi,
        )
    else:
        raise ValueError(f"Unknown me_mode: {me_mode!r}")

    c_ops = c_kms + c_deph0
    t_arr = np.linspace(0.0, float(tau_hold), int(n_steps))
    opts = {"atol": atol, "rtol": rtol, "nsteps": 30000, "store_states": True}
    L_tot = qt.liouvillian(H_tot, c_ops) if c_ops else H_tot
    res = qt.mesolve(L_tot, rho_init, t_arr, options=opts)
    states = list(res.states)

    H_tot_mat = H_tot.full()
    L_tot_Htot = _adjoint_dissipator(c_ops, H_tot_mat)
    L_deph_Htot = _adjoint_dissipator(c_deph0, H_tot_mat)

    q_dot = np.empty(len(t_arr), dtype=float)
    qd_dot = np.empty(len(t_arr), dtype=float)
    s_arr = np.empty(len(t_arr), dtype=float)
    for k, st in enumerate(states):
        M = st.full()
        q_dot[k] = float(np.real(np.einsum("ij,ji->", M, L_tot_Htot)))
        qd_dot[k] = float(np.real(np.einsum("ij,ji->", M, L_deph_Htot)))
        s_arr[k] = von_neumann_entropy_nats(st)

    Q_total = float(simpson(q_dot, x=t_arr))
    Q_deph0 = float(simpson(qd_dot, x=t_arr))

    # Switching work for instantaneous quench
    M_start = rho_init.full()
    M_end = states[-1].full()
    W_on = float(np.real(np.einsum("ij,ji->", M_start, H_gap_mat)))
    W_off = float(-np.real(np.einsum("ij,ji->", M_end, H_gap_mat)))
    W_ext = W_on + W_off

    W_start, E_start, _ = compute_ergotropy(rho_init, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
    W_hold, E_hold, _ = compute_ergotropy(states[-1], H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
    Delta_E = float(E_hold - E_start)
    first_law_err = float(abs(Delta_E - (W_ext + Q_total)))

    Delta_S_vn = float(s_arr[-1] - s_arr[0])
    if T_ratio > 0.0:
        beta = 1.0 / (float(T_ratio) * OMEGA_0)
        Sigma_total = float(Delta_S_vn - beta * Q_total)
        # Check cumulative entropy production monotonicity
        dt = np.diff(t_arr)
        q_step = 0.5 * (q_dot[:-1] + q_dot[1:]) * dt
        sigma_steps = np.diff(s_arr) - beta * q_step
        min_sigma_step = float(np.min(sigma_steps))
    else:
        Sigma_total = float(-Q_total)  # at T=0, Second Law is Q_total <= 0
        min_sigma_step = float(-np.max(q_dot))

    return {
        "metrics": {
            "W_start": float(W_start),
            "W_hold": float(W_hold),
            "E_start": float(E_start),
            "E_hold": float(E_hold),
            "Delta_E": Delta_E,
            "W_ext": W_ext,
            "W_on": W_on,
            "W_off": W_off,
            "Q_total": Q_total,
            "Q_deph0": Q_deph0,
            "Delta_S_vn": Delta_S_vn,
            "Sigma_total": Sigma_total,
            "min_sigma_step": min_sigma_step,
            "first_law_err": first_law_err,
            "dark_rate_hold": compute_dark_rate(states[-1], n_qubits),
            "singlet_fid_hold": compute_dimer_singlet_fidelity(states[-1], n_qubits),
        },
        "config": {
            "n_qubits": int(n_qubits),
            "tau_hold": float(tau_hold),
            "gamma_col_1": float(gamma_col_1),
            "gamma_col_phi": float(gamma_col_phi),
            "leak_ratio": float(leak_ratio),
            "T_ratio": float(T_ratio),
            "phi_spectrum": phi_spectrum,
            "me_mode": me_mode,
            "cluster_tol": float(cluster_tol),
            "include_finite_phi": bool(include_finite_phi),
            "n_steps": int(n_steps),
            "rtol": float(rtol),
            "atol": float(atol),
        },
        "states": states if store_states else [],
        "rho_init": rho_init,
        "rho_end": states[-1],
        "H_B_real": H_B_real,
        "H_B_mat": H_B_mat,
        "H_B_eigvals": H_B_eigvals,
        "H_gap": H_gap_h,
    }


# ---------------------------------------------------------------------------
# Multi-Channel Control Builders for Full 5-Stage Cycle & Hybrids
# ---------------------------------------------------------------------------
def _project_op_norm(
    ch: dict[str, np.ndarray],
    v_ops: dict[str, qt.Qobj],
    n_qubits: int,
    op_norm_margin: float = 0.998,
) -> dict[str, np.ndarray]:
    """Smoothly scale all channels so ||V(t)||_op <= budget everywhere (C^infinity smooth, zero kink)."""
    budget = float(op_norm_margin) * float(n_qubits) * OMEGA_MAX
    keys = list(ch.keys())
    mats = [v_ops[k].full() for k in keys]
    n_t = len(ch[keys[0]])
    norms = np.zeros(n_t, dtype=float)
    for idx in range(n_t):
        V = np.zeros_like(mats[0])
        for mat, k in zip(mats, keys):
            val = float(ch[k][idx])
            if val != 0.0:
                V += val * mat
        V = 0.5 * (V + V.conj().T)
        norms[idx] = float(np.max(np.abs(np.linalg.eigvalsh(V))))
    scale = np.where(norms > 1e-12, budget * np.tanh(norms / budget) / np.maximum(norms, 1e-12), 1.0)
    return {k: ch[k] * scale for k in keys}


def make_dimer_dfs_channel_fn(
    params: dict[str, Any],
    *,
    n_qubits: int = 4,
    op_norm_margin: float = 0.998,
) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """Sublattice A/B sxy + dimer Ising ZZ charger/discharger strictly bounded by ||V||_op <= N*Omega_max."""
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    int_ops = get_normalized_interaction_ops("ising_zz", "dimers", n_qubits=n_qubits)
    v_ops = {
        "sx_A": base["Sx_A"],
        "sy_A": base["Sy_A"],
        "sx_B": base["Sx_B"],
        "sy_B": base["Sy_B"],
        **int_ops,
    }
    freqs = np.asarray(params["freqs"], dtype=float)

    def _fourier(t_arr: np.ndarray, a: list[float], b: list[float]) -> np.ndarray:
        out = np.zeros_like(t_arr)
        for k in range(len(freqs)):
            out += float(a[k]) * np.cos(freqs[k] * t_arr) + float(b[k]) * np.sin(freqs[k] * t_arr)
        return out

    def fn(t: np.ndarray, T: float) -> dict[str, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, T)
        arg_a = float(params["omega_A"]) * t_arr + float(params["phase_A"])
        arg_b = float(params["omega_B"]) * t_arr + float(params["phase_B"])

        rxa = (float(params["c_A"]) * np.cos(arg_a) + _fourier(t_arr, params["ax_A"], params["bx_A"])) * env
        rya = (float(params["c_Ay"]) * np.sin(arg_a) + _fourier(t_arr, params["ay_A"], params["by_A"])) * env
        na = np.sqrt(rxa ** 2 + rya ** 2)
        sca = np.where(na > 1e-12, OMEGA_MAX * np.tanh(na) / np.maximum(na, 1e-12), OMEGA_MAX)

        rxb = (float(params["c_B"]) * np.cos(arg_b) + _fourier(t_arr, params["ax_B"], params["bx_B"])) * env
        ryb = (float(params["c_By"]) * np.sin(arg_b) + _fourier(t_arr, params["ay_B"], params["by_B"])) * env
        nb = np.sqrt(rxb ** 2 + ryb ** 2)
        scb = np.where(nb > 1e-12, OMEGA_MAX * np.tanh(nb) / np.maximum(nb, 1e-12), OMEGA_MAX)

        c_int_arr = (float(params["c_int"]) + _fourier(t_arr, params["a_int"], params["b_int"])) * env
        ch = {
            "sx_A": sca * rxa,
            "sy_A": sca * rya,
            "sx_B": scb * rxb,
            "sy_B": scb * ryb,
            "int": c_int_arr,
        }
        return _project_op_norm(ch, v_ops, n_qubits=n_qubits, op_norm_margin=op_norm_margin)

    return fn


def get_hybrid_dimer_operators(n_qubits: int = 4) -> dict[str, qt.Qobj]:
    """Operators for asymmetric dimer hybrid control: Dimer 0 (0,1) in DFS mode + Dimer 1 (2,3) in Bright mode."""
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    sx, sy, sz = base["sx_list"], base["sy_list"], base["sz_list"]
    return {
        "sx_0": sx[0],
        "sy_0": sy[0],
        "sx_1": sx[1],
        "sy_1": sy[1],
        "zz_01": sz[0] * sz[1],
        "sx_23": sx[2] + sx[3],
        "sy_23": sy[2] + sy[3],
    }


def make_hybrid_asym_channel_fn(
    params_dfs2: dict[str, Any],
    params_bright: dict[str, Any],
    *,
    n_qubits: int = 4,
    op_norm_margin: float = 0.998,
) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """
    Independent control over Dimer (0,1) (DFS singlet) and Dimer (2,3) (Bright J=0 excitation),
    jointly projected to ||V(t)||_op <= N * Omega_max = 4.0.
    """
    v_ops = get_hybrid_dimer_operators(n_qubits=n_qubits)
    freqs_d = np.asarray(params_dfs2["freqs"], dtype=float)
    freqs_b = np.asarray(params_bright["freqs"], dtype=float)

    def _fourier(t_arr: np.ndarray, fr: np.ndarray, a: list[float], b: list[float]) -> np.ndarray:
        out = np.zeros_like(t_arr)
        for k in range(len(fr)):
            out += float(a[k]) * np.cos(fr[k] * t_arr) + float(b[k]) * np.sin(fr[k] * t_arr)
        return out

    def fn(t: np.ndarray, T: float) -> dict[str, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        env = crab_envelope(t_arr, T)

        arg0 = float(params_dfs2["omega_A"]) * t_arr + float(params_dfs2["phase_A"])
        arg1 = float(params_dfs2["omega_B"]) * t_arr + float(params_dfs2["phase_B"])
        rx0 = (float(params_dfs2["c_A"]) * np.cos(arg0) + _fourier(t_arr, freqs_d, params_dfs2["ax_A"], params_dfs2["bx_A"])) * env
        ry0 = (float(params_dfs2["c_Ay"]) * np.sin(arg0) + _fourier(t_arr, freqs_d, params_dfs2["ay_A"], params_dfs2["by_A"])) * env
        rx1 = (float(params_dfs2["c_B"]) * np.cos(arg1) + _fourier(t_arr, freqs_d, params_dfs2["ax_B"], params_dfs2["bx_B"])) * env
        ry1 = (float(params_dfs2["c_By"]) * np.sin(arg1) + _fourier(t_arr, freqs_d, params_dfs2["ay_B"], params_dfs2["by_B"])) * env
        zz01 = (float(params_dfs2["c_int"]) + _fourier(t_arr, freqs_d, params_dfs2["a_int"], params_dfs2["b_int"])) * env

        argb = float(params_bright["omega_d"]) * t_arr + 0.5 * float(params_bright.get("chirp", 0.0)) * (t_arr - 0.5 * T) ** 2 + float(params_bright["phase"])
        rxb = (float(params_bright["cx"]) * np.cos(argb) + _fourier(t_arr, freqs_b, params_bright["ax"], params_bright["bx"])) * env
        ryb = (float(params_bright["cy"]) * np.sin(argb) + _fourier(t_arr, freqs_b, params_bright["ay"], params_bright["by"])) * env
        nb = np.sqrt(rxb ** 2 + ryb ** 2)
        scb = np.where(nb > 1e-12, OMEGA_MAX * np.tanh(nb) / np.maximum(nb, 1e-12), OMEGA_MAX)

        ch = {
            "sx_0": OMEGA_MAX * np.tanh(rx0 / OMEGA_MAX) if False else rx0,
            "sy_0": ry0,
            "sx_1": rx1,
            "sy_1": ry1,
            "zz_01": 4.0 * zz01 if abs(float(params_dfs2["c_int"])) < 1.5 and False else zz01,
            "sx_23": scb * rxb,
            "sy_23": scb * ryb,
        }
        return _project_op_norm(ch, v_ops, n_qubits=n_qubits, op_norm_margin=op_norm_margin)

    return fn


def time_reverse_channel_fn(
    forward_fn: Callable[[np.ndarray, float], dict[str, np.ndarray]],
    T_forward: float,
    *,
    phase_sign: dict[str, float] | None = None,
) -> Callable[[np.ndarray, float], dict[str, np.ndarray]]:
    """
    Create an intuitive initialization for Discharge by time-reversing the charging pulse
    (t -> T_f * (1 - t/T_d)), optionally flipping signs on selected channels.
    """
    def fn(t: np.ndarray, T_dis: float) -> dict[str, np.ndarray]:
        t_arr = np.asarray(t, dtype=float)
        t_rev = np.clip(float(T_forward) * (1.0 - t_arr / float(T_dis)), 0.0, float(T_forward))
        ch = forward_fn(t_rev, float(T_forward))
        if phase_sign:
            ch = {k: float(phase_sign.get(k, 1.0)) * v for k, v in ch.items()}
        return ch

    return fn


# ---------------------------------------------------------------------------
# Full 5-Stage Physical Battery Cycle Simulator
# ---------------------------------------------------------------------------
def _resolve_drive_ops(drive_mode: str, n_qubits: int = 4) -> dict[str, qt.Qobj]:
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    if drive_mode == "sxy":
        return {"sx": base["Sx_coll"], "sy": base["Sy_coll"]}
    if drive_mode == "dimer_dfs":
        int_ops = get_normalized_interaction_ops("ising_zz", "dimers", n_qubits=n_qubits)
        return {
            "sx_A": base["Sx_A"],
            "sy_A": base["Sy_A"],
            "sx_B": base["Sx_B"],
            "sy_B": base["Sy_B"],
            **int_ops,
        }
    if drive_mode == "dimer_dfs_split":
        if n_qubits != 4:
            raise ValueError(f"dimer_dfs_split requires n_qubits=4, got {n_qubits}")
        sz = base["sz_list"]
        return {
            "sx_A": base["Sx_A"],
            "sy_A": base["Sy_A"],
            "sx_B": base["Sx_B"],
            "sy_B": base["Sy_B"],
            "zz_01": 2.0 * sz[0] * sz[1],
            "zz_23": 2.0 * sz[2] * sz[3],
        }
    if drive_mode == "hybrid_asym_dimer":
        return get_hybrid_dimer_operators(n_qubits=n_qubits)
    raise ValueError(f"Unknown drive_mode: {drive_mode!r}")


def _run_spline_drive_stage(
    rho_init: qt.Qobj,
    H_B_real: qt.Qobj,
    H_B_mat: np.ndarray,
    v_ops: dict[str, qt.Qobj],
    ch_vals: dict[str, np.ndarray],
    t_arr: np.ndarray,
    c_ops: list[qt.Qobj],
    opts: dict[str, Any],
) -> dict[str, Any]:
    """Run a time-dependent Charge or Discharge stage using CubicSpline callables + exact Simpson work/heat."""
    keys = [k for k in ch_vals if np.max(np.abs(ch_vals[k])) > 0.0]
    if not keys:
        res = qt.mesolve(H_B_real, rho_init, t_arr, c_ops=c_ops, options=opts)
        states = list(res.states)
        L_HB = _adjoint_dissipator(c_ops, H_B_mat)
        q_dot = np.array([float(np.real(np.einsum("ij,ji->", st.full(), L_HB))) for st in states])
        Q_tot = float(simpson(q_dot, x=t_arr))
        E_s = float(np.real(np.einsum("ij,ji->", rho_init.full(), H_B_mat)))
        E_e = float(np.real(np.einsum("ij,ji->", states[-1].full(), H_B_mat)))
        return {
            "states": states,
            "rho_end": states[-1],
            "W_ext": 0.0,
            "Q_total": Q_tot,
            "first_law_err": float(abs((E_e - E_s) - Q_tot)),
            "max_V_op_norm": 0.0,
        }

    splines = {k: CubicSpline(t_arr, np.asarray(ch_vals[k], dtype=float), bc_type="not-a-knot") for k in keys}
    H_arg: list[Any] = [H_B_real]
    for k in keys:
        sp = splines[k]
        H_arg.append([v_ops[k], lambda t_val, _sp=sp: float(_sp(t_val))])

    res = qt.mesolve(H_arg, rho_init, t_arr, c_ops=c_ops, options=opts)
    states = list(res.states)

    mats = {k: v_ops[k].full() for k in keys}
    L_HB = _adjoint_dissipator(c_ops, H_B_mat)
    L_v = {k: _adjoint_dissipator(c_ops, mats[k]) for k in keys}
    d_vals = {k: splines[k](t_arr, 1) for k in keys}

    w_dot = np.empty(len(t_arr), dtype=float)
    q_dot = np.empty(len(t_arr), dtype=float)
    v_norms = np.empty(len(t_arr), dtype=float)
    for i, st in enumerate(states):
        M = st.full()
        V_t = np.zeros_like(H_B_mat, dtype=complex)
        dV_t = np.zeros_like(H_B_mat, dtype=complex)
        L_H_t = L_HB.copy()
        for k in keys:
            c_i = float(ch_vals[k][i])
            dc_i = float(d_vals[k][i])
            if c_i != 0.0:
                V_t += c_i * mats[k]
                L_H_t += c_i * L_v[k]
            if dc_i != 0.0:
                dV_t += dc_i * mats[k]
        V_t = 0.5 * (V_t + V_t.conj().T)
        v_norms[i] = float(np.max(np.abs(np.linalg.eigvalsh(V_t))))
        w_dot[i] = float(np.real(np.einsum("ij,ji->", M, dV_t)))
        q_dot[i] = float(np.real(np.einsum("ij,ji->", M, L_H_t)))

    W_ext = float(simpson(w_dot, x=t_arr))
    Q_tot = float(simpson(q_dot, x=t_arr))
    E_s = float(np.real(np.einsum("ij,ji->", rho_init.full(), H_B_mat)))
    E_e = float(np.real(np.einsum("ij,ji->", states[-1].full(), H_B_mat)))
    return {
        "states": states,
        "rho_end": states[-1],
        "W_ext": W_ext,
        "Q_total": Q_tot,
        "first_law_err": float(abs((E_e - E_s) - (W_ext + Q_tot))),
        "max_V_op_norm": float(np.max(v_norms)),
    }


def _run_ramp_stage(
    rho_init: qt.Qobj,
    H_B_real: qt.Qobj,
    H_B_mat: np.ndarray,
    H_gap: qt.Qobj,
    tau_ramp: float,
    direction: str,
    c_ops: list[qt.Qobj],
    n_ramp: int,
    opts: dict[str, Any],
) -> dict[str, Any]:
    """Run smooth C^1 cosine-squared Lock (0->1) or Unlock (1->0) ramp with exact First-Law check."""
    if tau_ramp <= 0.0 or H_gap.norm() < 1e-12:
        E_s = float(np.real(np.einsum("ij,ji->", rho_init.full(), H_B_mat)))
        E_end_tot = float(np.real(((H_B_real + (H_gap if direction == "lock" else 0 * H_gap)) * rho_init).tr()))
        E_beg_tot = float(np.real(((H_B_real + (0 * H_gap if direction == "lock" else H_gap)) * rho_init).tr()))
        W_sw = E_end_tot - E_beg_tot
        return {
            "states": [rho_init],
            "rho_end": rho_init,
            "W_ext": float(W_sw),
            "Q_total": 0.0,
            "first_law_err": 0.0,
        }

    H_gap_h = 0.5 * (H_gap + H_gap.dag())
    H_gap_mat = H_gap_h.full()
    t_arr = np.linspace(0.0, float(tau_ramp), int(n_ramp))

    if direction == "lock":
        def f_cb(t_val: float) -> float:
            s = float(np.sin(0.5 * np.pi * float(t_val) / float(tau_ramp)))
            return s * s
        f_arr = np.sin(0.5 * np.pi * t_arr / float(tau_ramp)) ** 2
        df_arr = 0.5 * (np.pi / float(tau_ramp)) * np.sin(np.pi * t_arr / float(tau_ramp))
    elif direction == "unlock":
        def f_cb(t_val: float) -> float:
            u = float(tau_ramp) - float(t_val)
            s = float(np.sin(0.5 * np.pi * max(0.0, u) / float(tau_ramp)))
            return s * s
        u_arr = float(tau_ramp) - t_arr
        f_arr = np.sin(0.5 * np.pi * u_arr / float(tau_ramp)) ** 2
        df_arr = -0.5 * (np.pi / float(tau_ramp)) * np.sin(np.pi * u_arr / float(tau_ramp))
    else:
        raise ValueError(direction)

    res = qt.mesolve([H_B_real, [H_gap_h, f_cb]], rho_init, t_arr, c_ops=c_ops, options=opts)
    states = list(res.states)

    L_HB = _adjoint_dissipator(c_ops, H_B_mat)
    L_Hg = _adjoint_dissipator(c_ops, H_gap_mat)
    w_dot = np.empty(len(t_arr), dtype=float)
    q_dot = np.empty(len(t_arr), dtype=float)
    for k, st in enumerate(states):
        M = st.full()
        w_dot[k] = float(df_arr[k]) * float(np.real(np.einsum("ij,ji->", M, H_gap_mat)))
        q_dot[k] = float(np.real(np.einsum("ij,ji->", M, L_HB + float(f_arr[k]) * L_Hg)))

    W_ext = float(simpson(w_dot, x=t_arr))
    Q_tot = float(simpson(q_dot, x=t_arr))
    if direction == "lock":
        E_s = float(np.real(np.einsum("ij,ji->", rho_init.full(), H_B_mat)))
        E_e = float(np.real(np.einsum("ij,ji->", states[-1].full(), H_B_mat + H_gap_mat)))
    else:
        E_s = float(np.real(np.einsum("ij,ji->", rho_init.full(), H_B_mat + H_gap_mat)))
        E_e = float(np.real(np.einsum("ij,ji->", states[-1].full(), H_B_mat)))
    return {
        "states": states,
        "rho_end": states[-1],
        "W_ext": W_ext,
        "Q_total": Q_tot,
        "first_law_err": float(abs((E_e - E_s) - (W_ext + Q_tot))),
    }


def simulate_full_battery_cycle(
    charge_fn: Callable[[np.ndarray, float], dict[str, np.ndarray]],
    T_charge: float,
    discharge_fn: Callable[[np.ndarray, float], dict[str, np.ndarray]],
    T_dis: float,
    *,
    n_qubits: int = 4,
    charge_drive_mode: str = "dimer_dfs",
    dis_drive_mode: str = "dimer_dfs",
    H_gap: qt.Qobj | None = None,
    tau_ramp: float = 0.20,
    tau_hold: float = 6.0,
    detunings: np.ndarray | list[float] | None = None,
    gamma_col_1: float = DEFAULT_GAMMA_1,
    gamma_col_phi: float = DEFAULT_GAMMA_PHI,
    leak_ratio: float = 0.10,
    T_ratio: float = 0.0,
    phi_spectrum: str = "one_over_f",
    hold_me_mode: str = "global_unified",
    cluster_tol: float = 0.15,
    n_charge: int = 161,
    n_ramp: int = 51,
    n_hold: int = 121,
    n_dis: int = 161,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    store_states: bool = True,
) -> dict[str, Any]:
    """
    Execute complete 5-stage physical battery cycle:
      rho_init(T) -> [Charge] -> [Lock] -> [Hold (KMS Global ME)] -> [Unlock] -> [Real Noisy Discharge].
    Computes exact per-stage & full-cycle First-Law balances and round-trip efficiency eta_RT.
    """
    H_B_real, H_B_mat, H_B_eigvals, _ = _build_battery_hamiltonian_with_disorder(n_qubits, OMEGA_0, detunings)
    rho_init = thermal_gibbs_state(H_B_real, T_ratio, omega_0=OMEGA_0)
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    if H_gap is None:
        H_gap = 0 * base["id_full"]
    H_gap_h = 0.5 * (H_gap + H_gap.dag())
    has_gap = H_gap_h.norm() > 1e-12

    c_amp_hyb, c_deph_hyb = get_thermal_hybrid_c_ops(gamma_col_1, gamma_col_phi, leak_ratio, T_ratio, n_qubits=n_qubits)
    c_hyb = c_amp_hyb + c_deph_hyb
    opts = {"atol": atol, "rtol": rtol, "nsteps": 30000, "store_states": True}

    # Stage 1: Charge
    t_charge = np.linspace(0.0, float(T_charge), int(n_charge))
    u_charge = charge_fn(t_charge, float(T_charge))
    v_ops_c = _resolve_drive_ops(charge_drive_mode, n_qubits=n_qubits)
    st_charge = _run_spline_drive_stage(rho_init, H_B_real, H_B_mat, v_ops_c, u_charge, t_charge, c_hyb, opts)
    rho_charged = st_charge["rho_end"]

    # Stage 2: Lock
    st_lock = _run_ramp_stage(rho_charged, H_B_real, H_B_mat, H_gap_h, tau_ramp, "lock", c_hyb, n_ramp, opts)
    rho_locked = st_lock["rho_end"]

    # Stage 3: Hold (under H_B_real + H_gap under KMS Global ME or Local ME)
    H_tot = H_B_real + H_gap_h
    H_tot_mat = H_tot.full()
    if hold_me_mode == "local":
        c_hold = c_hyb
    elif hold_me_mode in ("global_unified", "global_full_secular"):
        ctol = 1e-6 if hold_me_mode == "global_full_secular" else float(cluster_tol)
        ck, cd0 = build_kms_global_c_ops(
            H_tot,
            n_qubits=n_qubits,
            gamma_col_1=gamma_col_1,
            gamma_col_phi=gamma_col_phi,
            leak_ratio=leak_ratio,
            T_ratio=T_ratio,
            phi_spectrum=phi_spectrum,
            cluster_tol=ctol,
        )
        c_hold = ck + cd0
    else:
        raise ValueError(hold_me_mode)

    t_hold = np.linspace(0.0, float(tau_hold), int(n_hold))
    L_hold = qt.liouvillian(H_tot, c_hold) if c_hold else H_tot
    res_h = qt.mesolve(L_hold, rho_locked, t_hold, options=opts)
    states_hold = list(res_h.states)
    rho_held_locked = states_hold[-1]
    L_hold_H = _adjoint_dissipator(c_hold, H_tot_mat)
    q_h_dot = np.array([float(np.real(np.einsum("ij,ji->", st.full(), L_hold_H))) for st in states_hold])
    Q_hold = float(simpson(q_h_dot, x=t_hold))
    E_hl_s = float(np.real(np.einsum("ij,ji->", rho_locked.full(), H_tot_mat)))
    E_hl_e = float(np.real(np.einsum("ij,ji->", rho_held_locked.full(), H_tot_mat)))
    fl_hold = float(abs((E_hl_e - E_hl_s) - Q_hold))
    dS_hold = von_neumann_entropy_nats(rho_held_locked) - von_neumann_entropy_nats(rho_locked)
    if T_ratio > 0.0:
        beta = 1.0 / (float(T_ratio) * OMEGA_0)
        Sigma_hold = float(dS_hold - beta * Q_hold)
    else:
        Sigma_hold = float(-Q_hold)

    # Stage 4: Unlock
    st_unlock = _run_ramp_stage(rho_held_locked, H_B_real, H_B_mat, H_gap_h, tau_ramp, "unlock", c_hyb, n_ramp, opts)
    rho_unlocked = st_unlock["rho_end"]

    # Stage 5: Real Noisy Discharge (Work Extraction)
    t_dis = np.linspace(0.0, float(T_dis), int(n_dis))
    u_dis = discharge_fn(t_dis, float(T_dis))
    v_ops_d = _resolve_drive_ops(dis_drive_mode, n_qubits=n_qubits)
    st_dis = _run_spline_drive_stage(rho_unlocked, H_B_real, H_B_mat, v_ops_d, u_dis, t_dis, c_hyb, opts)
    rho_final = st_dis["rho_end"]

    # Metrics & Cycle Energy Accounting
    W_charge = float(st_charge["W_ext"])
    W_lock = float(st_lock["W_ext"]) if has_gap else 0.0
    W_unlock = float(st_unlock["W_ext"]) if has_gap else 0.0
    W_dis_work = float(st_dis["W_ext"])
    W_extracted = -W_dis_work  # positive work extracted out of the battery

    W_lock_unlock = W_lock + W_unlock
    W_extracted_net = W_extracted - max(0.0, W_lock_unlock)
    E_in_total = W_charge + max(0.0, W_lock_unlock)
    eta_RT = float(W_extracted_net / E_in_total) if E_in_total > 1e-9 else 0.0
    eta_RT_rev = float((W_extracted - W_lock_unlock) / W_charge) if W_charge > 1e-9 else 0.0

    W_end_erg, E_end, _ = compute_ergotropy(rho_charged, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
    W_hold_erg, E_hold, _ = compute_ergotropy(rho_unlocked, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
    E_start_th = float(np.real(np.einsum("ij,ji->", rho_init.full(), H_B_mat)))
    E_final = float(np.real(np.einsum("ij,ji->", rho_final.full(), H_B_mat)))

    W_cycle_total = W_charge + W_lock + W_unlock + W_dis_work
    Q_cycle_total = float(st_charge["Q_total"] + st_lock["Q_total"] + Q_hold + st_unlock["Q_total"] + st_dis["Q_total"])
    cycle_first_law_err = float(abs((E_final - E_start_th) - (W_cycle_total + Q_cycle_total)))
    max_stage_fl = max(
        float(st_charge["first_law_err"]),
        float(st_lock["first_law_err"]),
        fl_hold,
        float(st_unlock["first_law_err"]),
        float(st_dis["first_law_err"]),
    )

    all_states: list[qt.Qobj] = []
    if store_states:
        all_states.extend(st_charge["states"])
        all_states.extend(st_lock["states"][1:] if len(st_lock["states"]) > 1 else [])
        all_states.extend(states_hold[1:])
        all_states.extend(st_unlock["states"][1:] if len(st_unlock["states"]) > 1 else [])
        all_states.extend(st_dis["states"][1:])

    metrics = {
        "W_charge": W_charge,
        "W_lock": W_lock,
        "W_unlock": W_unlock,
        "W_lock_unlock": W_lock_unlock,
        "W_extracted": W_extracted,
        "W_extracted_net": W_extracted_net,
        "E_in_total": E_in_total,
        "eta_RT": eta_RT,
        "eta_RT_rev": eta_RT_rev,
        "W_end_erg": float(W_end_erg),
        "W_hold_erg": float(W_hold_erg),
        "extraction_ratio": float(W_extracted / W_hold_erg) if W_hold_erg > 1e-9 else 0.0,
        "E_end": float(E_end),
        "E_hold": float(E_hold),
        "E_final": float(E_final),
        "Q_charge": float(st_charge["Q_total"]),
        "Q_hold": float(Q_hold),
        "Q_dis": float(st_dis["Q_total"]),
        "Q_cycle": Q_cycle_total,
        "Sigma_hold": Sigma_hold,
        "cycle_first_law_err": cycle_first_law_err,
        "max_stage_first_law_err": max_stage_fl,
        "first_law_err": max(cycle_first_law_err, max_stage_fl),
        "max_V_charge_op": float(st_charge["max_V_op_norm"]),
        "max_V_dis_op": float(st_dis["max_V_op_norm"]),
        "singlet_fid_end": compute_dimer_singlet_fidelity(rho_charged, n_qubits),
        "dark_rate_end": compute_dark_rate(rho_charged, n_qubits),
    }
    config = {
        "n_qubits": int(n_qubits),
        "T_charge": float(T_charge),
        "T_dis": float(T_dis),
        "charge_drive_mode": charge_drive_mode,
        "dis_drive_mode": dis_drive_mode,
        "tau_ramp": float(tau_ramp),
        "tau_hold": float(tau_hold),
        "gamma_col_1": float(gamma_col_1),
        "gamma_col_phi": float(gamma_col_phi),
        "leak_ratio": float(leak_ratio),
        "T_ratio": float(T_ratio),
        "phi_spectrum": phi_spectrum,
        "hold_me_mode": hold_me_mode,
        "cluster_tol": float(cluster_tol),
        "n_charge": int(n_charge),
        "n_ramp": int(n_ramp),
        "n_hold": int(n_hold),
        "n_dis": int(n_dis),
        "rtol": float(rtol),
        "atol": float(atol),
    }
    return {
        "metrics": metrics,
        "config": config,
        "states": all_states,
        "t_charge": t_charge,
        "t_dis": t_dis,
        "u_charge": u_charge,
        "u_dis": u_dis,
        "charge_fn": charge_fn,
        "discharge_fn": discharge_fn,
        "H_gap": H_gap_h,
        "detunings": detunings,
        "rho_charged": rho_charged,
        "rho_unlocked": rho_unlocked,
        "rho_final": rho_final,
    }


# ---------------------------------------------------------------------------
# Stage 4 Physical Hardware Blueprint Unit Converter
# ---------------------------------------------------------------------------
def map_to_hardware(
    *,
    f0_ghz: float,
    T_bath_mk: float,
    T1_us: float,
    T2_star_us: float,
    J_gap_dim: float,
    T_ratio_crit: float,
    tau_hold_dim: float,
    tau_crossover_dim: float,
    gamma_1_dim: float = DEFAULT_GAMMA_1,
) -> dict[str, float]:
    """
    Exact SI mapping from dimensionless units (omega_0 = 2.0, hbar = 1, gamma_1 = 0.06):
      - Coupling J_gap/h [MHz] = (J_gap_dim / OMEGA_0) * (f0_ghz * 1000)
      - Singlet-triplet gap f_ST [MHz] = 4 * J_gap/h = 2 * J_gap_dim * f0_ghz * 1000
      - Thermal ratio theta_bath = k_B T / (h f0) = (20.836619 * T_bath_mk) / (f0_ghz * 1000)
      - Critical temperature T_crit [mK] = T_ratio_crit * (f0_ghz * 1000) / 20.836619
      - Physical time [us] = (gamma_1_dim * tau_dim) * T1_us
    """
    f0_mhz = float(f0_ghz) * 1000.0
    j_mhz = (float(J_gap_dim) / OMEGA_0) * f0_mhz
    gap_st_mhz = 4.0 * j_mhz
    theta_bath = (KB_OVER_H_MHZ_PER_MK * float(T_bath_mk)) / f0_mhz
    t_crit_mk = (float(T_ratio_crit) * f0_mhz) / KB_OVER_H_MHZ_PER_MK
    kT_over_gap = (KB_OVER_H_MHZ_PER_MK * float(T_bath_mk)) / max(gap_st_mhz, 1e-12)
    tau_hold_us = float(gamma_1_dim) * float(tau_hold_dim) * float(T1_us)
    tau_cross_us = float(gamma_1_dim) * float(tau_crossover_dim) * float(T1_us)
    gamma_phi_over_gamma1 = (T1_us / T2_star_us) - 0.5
    return {
        "f0_ghz": float(f0_ghz),
        "T_bath_mk": float(T_bath_mk),
        "T1_us": float(T1_us),
        "T2_star_us": float(T2_star_us),
        "J_gap_MHz": float(j_mhz),
        "gap_4J_MHz": float(gap_st_mhz),
        "theta_bath": float(theta_bath),
        "T_crit_mK": float(t_crit_mk),
        "kBT_over_4J": float(kT_over_gap),
        "tau_hold_us": float(tau_hold_us),
        "tau_crossover_us": float(tau_cross_us),
        "effective_gamma_phi_over_gamma1": float(gamma_phi_over_gamma1),
    }
