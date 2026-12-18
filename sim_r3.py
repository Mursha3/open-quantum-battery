"""
Round 3 simulation engine for the Open Quantum Battery project:
- Fast precomputed disorder-ensemble evaluator (Experiment 1)
- Hybrid collective+local noise & active hold stabilization with thermodynamic work accounting (Experiment 2)
- Open Dicke / Tavis-Cummings cavity-coupled quantum battery in exact Dicke spin-J & full 2^N spaces (Experiment 3)
"""

from __future__ import annotations

import csv
import json
import os
from functools import lru_cache
from typing import Any, Callable

import numpy as np
import qutip as qt

from sim import (
    DEFAULT_GAMMA_1,
    DEFAULT_GAMMA_PHI,
    OMEGA_0,
    OMEGA_MAX,
    TAU_HOLD,
    _build_battery_hamiltonian_with_disorder,
    compute_dark_rate,
    compute_ergotropy,
    compute_ergotropy_decomposed,
    compute_ergotropy_trajectory,
    compute_max_v_op_norm,
    compute_score,
    get_base_operators,
    get_collapse_operators,
    get_normalized_interaction_ops,
)

CSV_HEADER_R3 = [
    "exp_id",
    "exp_group",
    "N",
    "regime",
    "model",
    "param_x",
    "param_y",
    "T_charge",
    "tau_hold",
    "W_end",
    "W_max",
    "W_hold",
    "retention",
    "P_avg",
    "P_peak",
    "Gamma_P",
    "Gamma_W",
    "W_hold_mean",
    "W_hold_std",
    "W_hold_min",
    "E_injected_hold",
    "ctrl_fluence_hold",
    "ctrl_rf_cost",
    "ent_metric",
    "N_fock",
    "fock_tail_pop",
    "fock_conv_err",
    "step_conv_err",
    "max_V_op_norm",
    "op_norm_budget",
    "validated",
    "notes",
    "params_json",
]


def init_experiments_r3_csv(csv_path: str) -> None:
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADER_R3)


def save_experiment_r3(csv_path: str, row_dict: dict[str, Any]) -> None:
    if row_dict.get("validated") is not True:
        raise ValueError("Refusing to write unvalidated Round 3 experiment!")
    init_experiments_r3_csv(csv_path)
    ordered = []
    for col in CSV_HEADER_R3:
        val = row_dict.get(col, "")
        if col == "params_json" and not isinstance(val, str):
            val = json.dumps(val)
        ordered.append(val)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(ordered)


def load_experiments_r3(csv_path: str) -> list[dict[str, str]]:
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Exp 1: Fast Precomputed Ensemble Evaluator (N=4)
# ---------------------------------------------------------------------------
def precompute_disorder_ensemble(
    members: list[dict[str, Any]],
    *,
    model: str,
    topology: str = "all_to_all",
    n_qubits: int = 4,
    Delta: float = 1.0,
) -> list[dict[str, Any]]:
    """Prebuild H_B_real and perturbed interaction operators once per disorder level."""
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    drive_ops = {"sx": base["Sx_coll"], "sy": base["Sy_coll"]}
    pre: list[dict[str, Any]] = []
    for mem in members:
        H_B_real, H_B_mat, H_B_eigvals, _ = _build_battery_hamiltonian_with_disorder(
            n_qubits, OMEGA_0, mem["detunings"]
        )
        b_scales = mem["bond_scales"] if model != "none" else None
        int_ops = get_normalized_interaction_ops(
            model=model, topology=topology, n_qubits=n_qubits, Delta=Delta, bond_scales=b_scales
        )
        pre.append({
            "H_B_real": H_B_real,
            "H_B_mat": H_B_mat,
            "H_B_eigvals": H_B_eigvals,
            "v_ops": {**drive_ops, **int_ops},
            "drive_keys": set(drive_ops.keys()),
            "amp_scale": float(mem["amp_scale"]),
            "rho0": base["rho0"],
        })
    return pre


def eval_precomputed_ensemble(
    channel_fn: Callable[[np.ndarray, float], dict[str, np.ndarray]],
    T_charge: float,
    precomputed: list[dict[str, Any]],
    *,
    gamma_1: float,
    gamma_phi: float,
    tau_hold: float = TAU_HOLD,
    n_qubits: int = 4,
    n_charge: int = 84,
    n_hold: int = 20,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> dict[str, np.ndarray]:
    """Evaluate a pulse over precomputed ensemble members cleanly and rapidly."""
    c_ops = get_collapse_operators(gamma_1=gamma_1, gamma_phi=gamma_phi, n_qubits=n_qubits, noise_mode="local")
    t_charge = np.linspace(0.0, float(T_charge), int(n_charge))
    t_hold = np.linspace(0.0, float(tau_hold), int(n_hold))
    u_nom = channel_fn(t_charge, float(T_charge))
    opts = {"atol": atol, "rtol": rtol, "nsteps": 10000, "store_states": True}

    n_m = len(precomputed)
    w_ends = np.empty(n_m, dtype=float)
    w_holds = np.empty(n_m, dtype=float)
    p_avgs = np.empty(n_m, dtype=float)
    scores = np.empty(n_m, dtype=float)

    for idx, mem in enumerate(precomputed):
        H_list: list[Any] = [mem["H_B_real"]]
        amp_sc = mem["amp_scale"]
        for k, arr in u_nom.items():
            a = amp_sc * arr if k in mem["drive_keys"] else arr
            H_list.append([mem["v_ops"][k], a])
        res1 = qt.mesolve(H_list, mem["rho0"], t_charge, c_ops=c_ops, options=opts)
        rho_end = res1.states[-1]
        res2 = qt.mesolve(mem["H_B_real"], rho_end, t_hold, c_ops=c_ops, options=opts)
        rho_hold = res2.states[-1]

        w_e, _, _ = compute_ergotropy(rho_end, H_B_mat=mem["H_B_mat"], H_B_eigvals=mem["H_B_eigvals"])
        w_h, _, _ = compute_ergotropy(rho_hold, H_B_mat=mem["H_B_mat"], H_B_eigvals=mem["H_B_eigvals"])
        p_a = w_e / float(T_charge)
        sc = compute_score(w_e, w_h, p_a, n_qubits=n_qubits)

        w_ends[idx] = w_e
        w_holds[idx] = w_h
        p_avgs[idx] = p_a
        scores[idx] = sc

    return {"W_end": w_ends, "W_hold": w_holds, "P_avg": p_avgs, "score": scores}


# ---------------------------------------------------------------------------
# Exp 2: Hybrid Noise + Active Hold Stabilization with Energy Audit
# ---------------------------------------------------------------------------
@lru_cache(maxsize=16)
def get_hybrid_collapse_operators(
    gamma_col_1: float,
    gamma_col_phi: float,
    leak_ratio: float,
    n_qubits: int = 4,
) -> list[qt.Qobj]:
    """Collective Lindblad operators + local independent leak scaled by leak_ratio."""
    c_ops = list(get_collapse_operators(gamma_col_1, gamma_col_phi, n_qubits=n_qubits, noise_mode="collective"))
    if leak_ratio > 0.0:
        c_ops.extend(
            get_collapse_operators(
                leak_ratio * gamma_col_1, leak_ratio * gamma_col_phi, n_qubits=n_qubits, noise_mode="local"
            )
        )
    return c_ops


@lru_cache(maxsize=8)
def get_heisenberg_dimers_op(n_qubits: int = 4) -> qt.Qobj:
    """Normalized dimer Heisenberg operator sum_{dimers} (sx sx + sy sy + sz sz) with ||O||_op = N."""
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    sx, sy, sz = base["sx_list"], base["sy_list"], base["sz_list"]
    op = 0 * base["id_full"]
    for i in range(0, n_qubits - 1, 2):
        op = op + (sx[i] * sx[i + 1] + sy[i] * sy[i + 1] + sz[i] * sz[i + 1])
    op = 0.5 * (op + op.dag())
    max_sv = float(np.max(np.abs(np.linalg.eigvalsh(op.full()))))
    return (float(n_qubits) / max_sv) * op


def simulate_leaky_dfs_protocol(
    charge_channel_fn: Callable[[np.ndarray, float], dict[str, np.ndarray]] | None,
    T_charge: float,
    hold_fn: Callable[[np.ndarray, float], dict[str, np.ndarray]] | None,
    tau_hold: float = 6.0,
    *,
    n_qubits: int = 4,
    charge_model: str = "ising_zz",
    charge_topology: str = "dimers",
    charge_drive_mode: str = "sublattice_sxy",
    rho_init_override: qt.Qobj | None = None,
    hold_mode: str = "passive",
    gamma_col_1: float = DEFAULT_GAMMA_1,
    gamma_col_phi: float = DEFAULT_GAMMA_PHI,
    leak_ratio: float = 0.0,
    detunings: np.ndarray | list[float] | None = None,
    n_charge: int = 160,
    n_hold: int = 240,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    store_states: bool = True,
) -> dict[str, Any]:
    """
    Simulate DFS charging + holding under hybrid collective/local noise and static detuning.
    Computes exact thermodynamic work injected during hold E_injected_hold and control fluence.
    """
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    H_B_real, H_B_mat, H_B_eigvals, energy_blocks = _build_battery_hamiltonian_with_disorder(
        n_qubits, OMEGA_0, detunings
    )
    c_ops = get_hybrid_collapse_operators(
        float(gamma_col_1), float(gamma_col_phi), float(leak_ratio), n_qubits=n_qubits
    )
    opts = {"atol": atol, "rtol": rtol, "nsteps": 15000, "store_states": True}

    # Charging phase (or direct initial state for unit tests)
    if rho_init_override is not None:
        t_charge = np.array([0.0])
        states_charge = [rho_init_override]
        rho_charged = rho_init_override
        u_charge: dict[str, np.ndarray] = {}
    else:
        assert charge_channel_fn is not None
        int_ops = get_normalized_interaction_ops(charge_model, charge_topology, n_qubits=n_qubits)
        if charge_drive_mode == "sxy":
            d_ops = {"sx": base["Sx_coll"], "sy": base["Sy_coll"]}
        elif charge_drive_mode == "sublattice_sxy":
            d_ops = {"sx_A": base["Sx_A"], "sy_A": base["Sy_A"], "sx_B": base["Sx_B"], "sy_B": base["Sy_B"]}
        else:
            raise ValueError(charge_drive_mode)
        v_ops_c = {**d_ops, **int_ops}
        t_charge = np.linspace(0.0, float(T_charge), int(n_charge))
        u_charge = charge_channel_fn(t_charge, float(T_charge))
        H_charge_list: list[Any] = [H_B_real] + [[v_ops_c[k], u_charge[k]] for k in u_charge]
        res_c = qt.mesolve(H_charge_list, base["rho0"], t_charge, c_ops=c_ops, options=opts)
        states_charge = res_c.states
        rho_charged = states_charge[-1]

    # Holding phase
    t_hold = np.linspace(0.0, float(tau_hold), int(n_hold))
    u_hold: dict[str, np.ndarray] = {}
    hold_v_ops: dict[str, qt.Qobj] = {}
    if hold_mode == "passive" or hold_fn is None:
        H_hold_arg: Any = H_B_real
    elif hold_mode == "sxy":
        hold_v_ops = {"sx": base["Sx_coll"], "sy": base["Sy_coll"]}
        u_hold = hold_fn(t_hold, float(tau_hold))
        H_hold_arg = [H_B_real, [hold_v_ops["sx"], u_hold["sx"]], [hold_v_ops["sy"], u_hold["sy"]]]
    elif hold_mode == "heisenberg_dimers":
        hold_v_ops = {"heis": get_heisenberg_dimers_op(n_qubits=n_qubits)}
        u_hold = hold_fn(t_hold, float(tau_hold))
        H_hold_arg = [H_B_real, [hold_v_ops["heis"], u_hold["heis"]]]
    else:
        raise ValueError(f"Unknown hold_mode: {hold_mode!r}")

    res_h = qt.mesolve(H_hold_arg, rho_charged, t_hold, c_ops=c_ops, options=opts)
    states_hold = res_h.states

    # Exact thermodynamic audit during holding
    E_injected_hold = 0.0
    E_exchanged_hold = 0.0
    ctrl_fluence_hold = 0.0
    ctrl_rf_cost = 0.0
    max_hold_amp = 0.0
    max_V_hold_op = 0.0

    if u_hold:
        keys = list(u_hold.keys())
        mats = [hold_v_ops[k].full() for k in keys]
        arrs = [np.asarray(u_hold[k], dtype=float) for k in keys]
        p_in = np.zeros(len(t_hold), dtype=float)
        v_norms = np.zeros(len(t_hold), dtype=float)
        for idx, st in enumerate(states_hold):
            V_mat = np.zeros_like(mats[0])
            for mat, a in zip(mats, arrs):
                c = float(a[idx])
                if c != 0.0:
                    V_mat += c * mat
            V_mat = 0.5 * (V_mat + V_mat.conj().T)
            v_norms[idx] = float(np.max(np.abs(np.linalg.eigvalsh(V_mat))))
            comm = H_B_mat @ V_mat - V_mat @ H_B_mat
            p_in[idx] = float(np.real(-1j * np.trace(comm @ st.full())))
        E_injected_hold = float(np.trapezoid(p_in, t_hold))
        E_exchanged_hold = float(np.trapezoid(np.abs(p_in), t_hold))
        ctrl_fluence_hold = float(np.trapezoid(v_norms, t_hold))
        max_V_hold_op = float(np.max(v_norms))

        if hold_mode == "sxy":
            amp_sq = u_hold["sx"] ** 2 + u_hold["sy"] ** 2
            max_hold_amp = float(np.max(np.sqrt(amp_sq)))
            ctrl_rf_cost = float(np.trapezoid(amp_sq, t_hold))
        else:
            amp_sq = sum((v ** 2 for v in u_hold.values()))
            max_hold_amp = float(np.max(np.sqrt(amp_sq)))
            ctrl_rf_cost = float(np.trapezoid(amp_sq, t_hold))

    W_end, W_incoh_end, W_coh_end, E_end, _ = compute_ergotropy_decomposed(
        rho_charged, H_B_mat, H_B_eigvals, energy_blocks
    )
    W_hold, W_incoh_hold, W_coh_hold, E_hold, _ = compute_ergotropy_decomposed(
        states_hold[-1], H_B_mat, H_B_eigvals, energy_blocks
    )
    W_hold_arr, E_hold_arr, _ = compute_ergotropy_trajectory(states_hold, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
    retention = float(W_hold / W_end) if W_end > 1e-9 else 0.0
    dark_end = compute_dark_rate(rho_charged, n_qubits)
    dark_hold = compute_dark_rate(states_hold[-1], n_qubits)

    metrics = {
        "W_end": float(W_end),
        "W_max": float(max(W_end, float(np.max(W_hold_arr)))),
        "W_hold": float(W_hold),
        "W_incoh_end": float(W_incoh_end),
        "W_coh_end": float(W_coh_end),
        "W_incoh_hold": float(W_incoh_hold),
        "W_coh_hold": float(W_coh_hold),
        "E_end": float(E_end),
        "E_hold": float(E_hold),
        "retention": retention,
        "dark_rate_end": float(dark_end),
        "dark_rate_hold": float(dark_hold),
        "E_injected_hold": E_injected_hold,
        "E_exchanged_hold": E_exchanged_hold,
        "ctrl_fluence_hold": ctrl_fluence_hold,
        "ctrl_rf_cost": ctrl_rf_cost,
        "max_hold_amp": max_hold_amp,
        "max_V_hold_op": max_V_hold_op,
    }
    config = {
        "n_qubits": int(n_qubits),
        "T_charge": float(T_charge),
        "tau_hold": float(tau_hold),
        "charge_model": charge_model,
        "charge_topology": charge_topology,
        "charge_drive_mode": charge_drive_mode,
        "hold_mode": hold_mode,
        "gamma_col_1": float(gamma_col_1),
        "gamma_col_phi": float(gamma_col_phi),
        "leak_ratio": float(leak_ratio),
        "n_charge": int(n_charge),
        "n_hold": int(n_hold),
        "rtol": float(rtol),
        "atol": float(atol),
    }
    return {
        "t_charge": t_charge,
        "t_hold": t_hold,
        "states_charge": states_charge if store_states else [],
        "states_hold": states_hold if store_states else [],
        "u_charge": u_charge,
        "u_hold": u_hold,
        "W_hold_arr": W_hold_arr,
        "E_hold_arr": E_hold_arr,
        "metrics": metrics,
        "config": config,
        "charge_channel_fn": charge_channel_fn,
        "hold_fn": hold_fn,
        "rho_init_override": rho_init_override,
        "detunings": detunings,
    }


# ---------------------------------------------------------------------------
# Exp 3: Open Dicke / Tavis-Cummings Cavity Battery (N=1..6)
# ---------------------------------------------------------------------------
def compute_dicke_ergotropy(rho_B: qt.Qobj, n_qubits: int, omega_0: float = OMEGA_0) -> tuple[float, float, float]:
    """
    Exact full-2^N-space ergotropy (W, E, E_passive) from a reduced density matrix
    rho_B in the symmetric Dicke spin-(N/2) basis (dimension N+1).

    In the full 2^N-qubit space, the first N+1 ascending eigenvalues of H_B are:
        [0.0, omega_0, omega_0, ..., omega_0] (1 ground state + N single-excitation states).
    Since rank(rho_B) <= N+1, E_passive = r_0 * 0 + (1 - r_0) * omega_0 exactly!
    """
    M = rho_B.full()
    M = 0.5 * (M + M.conj().T)
    # In QuTiP jmat(N/2, 'z'), basis(N+1, k) has m = N/2 - k, so excitation count = N - k
    e_diag = omega_0 * np.arange(n_qubits, -1, -1, dtype=float)
    E = float(np.real(np.dot(np.diag(M), e_diag)))
    r_desc = np.clip(np.linalg.eigvalsh(M)[::-1], 0.0, 1.0)
    s = float(np.sum(r_desc))
    if s > 0.0:
        r_desc = r_desc / s
    # Exact full-2^N ascending spectrum for first N+1 levels: [0, omega_0, ..., omega_0]
    e_full_asc = np.full(n_qubits + 1, omega_0, dtype=float)
    e_full_asc[0] = 0.0
    E_passive = float(np.dot(r_desc, e_full_asc))
    W = max(0.0, E - E_passive)
    return W, E, E_passive


def compute_vn_entropy_bits(rho: qt.Qobj) -> float:
    """Von Neumann entropy S(rho) = -Tr(rho log2 rho) in bits."""
    M = rho.full()
    M = 0.5 * (M + M.conj().T)
    vals = np.linalg.eigvalsh(M)
    vals = vals[vals > 1e-15]
    return float(-np.sum(vals * np.log2(vals)))


@lru_cache(maxsize=64)
def get_dicke_operators(n_qubits: int, n_fock: int, omega_0: float = OMEGA_0) -> dict[str, Any]:
    """Build cached operators in the symmetric Dicke spin-(N/2) x Fock basis."""
    j = 0.5 * n_qubits
    id_c = qt.qeye(n_fock)
    id_s = qt.qeye(n_qubits + 1)

    a = qt.tensor(qt.destroy(n_fock), id_s)
    adag_a = a.dag() * a
    Jp = qt.tensor(id_c, qt.jmat(j, "+"))
    Jm = qt.tensor(id_c, qt.jmat(j, "-"))
    Jz = qt.tensor(id_c, qt.jmat(j, "z"))  # spin-z: +N/2 .. -N/2

    H_cav0 = omega_0 * adag_a
    H_B_joint = omega_0 * (Jz + 0.5 * n_qubits * qt.tensor(id_c, id_s))
    H_tc = a * Jp + a.dag() * Jm
    H_dicke = (a + a.dag()) * (Jp + Jm)

    # Reduced spin-only battery ops for holding phase after cavity decoupling
    H_B_only = omega_0 * (qt.jmat(j, "z") + 0.5 * n_qubits * id_s)
    Jm_only = qt.jmat(j, "-")
    Jz_only = qt.jmat(j, "z")

    # Initial state: |n_ph = N> x |J=N/2, m=-N/2> (basis(N+1, N))
    psi0 = qt.tensor(qt.basis(n_fock, n_qubits), qt.basis(n_qubits + 1, n_qubits))
    rho0 = qt.ket2dm(psi0)

    # Projector onto top Fock level |N_fock - 1><N_fock - 1|
    P_top = qt.tensor(qt.ket2dm(qt.basis(n_fock, n_fock - 1)), id_s)

    return {
        "a": a,
        "adag_a": adag_a,
        "Jp": Jp,
        "Jm": Jm,
        "Jz": Jz,
        "H_cav0": H_cav0,
        "H_B_joint": H_B_joint,
        "H_tc": H_tc,
        "H_dicke": H_dicke,
        "H_B_only": H_B_only,
        "Jm_only": Jm_only,
        "Jz_only": Jz_only,
        "rho0": rho0,
        "P_top": P_top,
    }


@lru_cache(maxsize=32)
def get_full_cavity_operators(n_qubits: int, n_fock: int, omega_0: float = OMEGA_0) -> dict[str, Any]:
    """Build cached operators in the FULL 2^N-qubit x Fock Hilbert space (N=1..4)."""
    id_c = qt.qeye(n_fock)
    id2 = qt.qeye(2)
    base_s = get_base_operators(n_qubits=n_qubits, omega_0=omega_0)

    def lift_s(op: qt.Qobj) -> qt.Qobj:
        return qt.tensor(id_c, op)

    a = qt.tensor([qt.destroy(n_fock)] + [id2] * n_qubits)
    adag_a = a.dag() * a
    sm_list = [lift_s(op) for op in base_s["sm_list"]]
    sp_list = [op.dag() for op in sm_list]
    sz_list = [lift_s(op) for op in base_s["sz_list"]]
    Jm = sum(sm_list, start=0 * a)
    Jp = sum(sp_list, start=0 * a)
    Jz_pauli = sum(sz_list, start=0 * a)  # sum sigma_z

    H_cav0 = omega_0 * adag_a
    H_B_joint = lift_s(base_s["H_B"])
    H_tc = a * Jp + a.dag() * Jm
    H_dicke = (a + a.dag()) * (Jp + Jm)

    psi0 = qt.tensor([qt.basis(n_fock, n_qubits)] + [qt.basis(2, 1)] * n_qubits)
    rho0 = qt.ket2dm(psi0)
    P_top = qt.tensor([qt.ket2dm(qt.basis(n_fock, n_fock - 1))] + [id2] * n_qubits)

    return {
        "a": a,
        "adag_a": adag_a,
        "sm_list": sm_list,
        "sz_list": sz_list,
        "Jm": Jm,
        "Jp": Jp,
        "Jz_pauli": Jz_pauli,
        "H_cav0": H_cav0,
        "H_B_joint": H_B_joint,
        "H_tc": H_tc,
        "H_dicke": H_dicke,
        "rho0": rho0,
        "P_top": P_top,
        "base_s": base_s,
    }


def simulate_dicke_battery(
    detuning_fn: Callable[[np.ndarray, float], np.ndarray] | None,
    T_charge: float,
    *,
    n_qubits: int,
    n_fock: int,
    model: str = "tavis_cummings",
    g_eff: float = 0.5,
    kappa: float = 0.05,
    gamma_1: float = DEFAULT_GAMMA_1,
    gamma_phi: float = DEFAULT_GAMMA_PHI,
    tau_hold: float = TAU_HOLD,
    basis_mode: str = "dicke",
    qubit_noise: str = "collective",
    n_charge: int = 120,
    n_hold: int = 50,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    store_states: bool = True,
) -> dict[str, Any]:
    """
    Simulate an open cavity-coupled quantum battery (Tavis-Cummings or full Dicke)
    with initial Fock state |n_ph = N>, optional time-dependent cavity detuning delta_c(t),
    followed by cavity decoupling (ptrace) and passive battery holding for tau_hold.
    """
    if n_fock <= n_qubits:
        raise ValueError(f"n_fock ({n_fock}) must exceed initial photon count n_qubits ({n_qubits}).")
    if basis_mode == "dicke" and qubit_noise != "collective":
        raise ValueError("basis_mode='dicke' is exact only for qubit_noise='collective'; use basis_mode='full' for local noise.")

    t_charge = np.linspace(0.0, float(T_charge), int(n_charge))
    t_hold = np.linspace(0.0, float(tau_hold), int(n_hold))
    delta_c = np.zeros_like(t_charge) if detuning_fn is None else np.asarray(detuning_fn(t_charge, float(T_charge)), dtype=float)
    opts = {"atol": atol, "rtol": rtol, "nsteps": 15000, "store_states": True}

    if basis_mode == "dicke":
        ops = get_dicke_operators(n_qubits=n_qubits, n_fock=n_fock, omega_0=OMEGA_0)
        H_int = ops["H_tc"] if model == "tavis_cummings" else ops["H_dicke"]
        H_static = ops["H_cav0"] + ops["H_B_joint"] + float(g_eff) * H_int
        H_charge: Any = [H_static, [ops["adag_a"], delta_c]] if np.max(np.abs(delta_c)) > 0.0 else H_static

        c_charge = []
        if kappa > 0.0:
            c_charge.append(np.sqrt(kappa) * ops["a"])
        if gamma_1 > 0.0:
            c_charge.append(np.sqrt(gamma_1) * ops["Jm"])
        if gamma_phi > 0.0:
            # sum sigma_z = 2 * Jz => sqrt(gamma_phi / 2) * 2 * Jz = sqrt(2 * gamma_phi) * Jz
            c_charge.append(np.sqrt(2.0 * gamma_phi) * ops["Jz"])

        res_c = qt.mesolve(H_charge, ops["rho0"], t_charge, c_ops=c_charge, options=opts)
        states_charge = res_c.states

        # Trace out cavity (keep index 1 = Dicke spin)
        rho_B_charge = [st.ptrace(1) for st in states_charge]
        fock_tail_pop = float(max(np.real((ops["P_top"] * st).tr()) for st in states_charge))

        # Holding phase after decoupling cavity
        c_hold = []
        if gamma_1 > 0.0:
            c_hold.append(np.sqrt(gamma_1) * ops["Jm_only"])
        if gamma_phi > 0.0:
            c_hold.append(np.sqrt(2.0 * gamma_phi) * ops["Jz_only"])
        res_h = qt.mesolve(ops["H_B_only"], rho_B_charge[-1], t_hold, c_ops=c_hold, options=opts)
        states_hold = res_h.states

        W_charge = np.empty(len(rho_B_charge), dtype=float)
        E_charge = np.empty(len(rho_B_charge), dtype=float)
        for i, rb in enumerate(rho_B_charge):
            W_charge[i], E_charge[i], _ = compute_dicke_ergotropy(rb, n_qubits=n_qubits, omega_0=OMEGA_0)
        W_hold_arr = np.empty(len(states_hold), dtype=float)
        E_hold_arr = np.empty(len(states_hold), dtype=float)
        for i, rb in enumerate(states_hold):
            W_hold_arr[i], E_hold_arr[i], _ = compute_dicke_ergotropy(rb, n_qubits=n_qubits, omega_0=OMEGA_0)
        ent_cav_bat = compute_vn_entropy_bits(rho_B_charge[-1])

    elif basis_mode == "full":
        ops = get_full_cavity_operators(n_qubits=n_qubits, n_fock=n_fock, omega_0=OMEGA_0)
        H_int = ops["H_tc"] if model == "tavis_cummings" else ops["H_dicke"]
        H_static = ops["H_cav0"] + ops["H_B_joint"] + float(g_eff) * H_int
        H_charge = [H_static, [ops["adag_a"], delta_c]] if np.max(np.abs(delta_c)) > 0.0 else H_static

        c_charge = []
        if kappa > 0.0:
            c_charge.append(np.sqrt(kappa) * ops["a"])
        if qubit_noise == "collective":
            if gamma_1 > 0.0:
                c_charge.append(np.sqrt(gamma_1) * ops["Jm"])
            if gamma_phi > 0.0:
                c_charge.append(np.sqrt(gamma_phi / 2.0) * ops["Jz_pauli"])
        elif qubit_noise == "local":
            if gamma_1 > 0.0:
                for sm in ops["sm_list"]:
                    c_charge.append(np.sqrt(gamma_1) * sm)
            if gamma_phi > 0.0:
                for sz in ops["sz_list"]:
                    c_charge.append(np.sqrt(gamma_phi / 2.0) * sz)
        else:
            raise ValueError(qubit_noise)

        res_c = qt.mesolve(H_charge, ops["rho0"], t_charge, c_ops=c_charge, options=opts)
        states_charge = res_c.states
        spin_indices = list(range(1, n_qubits + 1))
        rho_B_charge = [st.ptrace(spin_indices) for st in states_charge]
        fock_tail_pop = float(max(np.real((ops["P_top"] * st).tr()) for st in states_charge))

        base_s = ops["base_s"]
        c_hold = get_collapse_operators(gamma_1=gamma_1, gamma_phi=gamma_phi, n_qubits=n_qubits, noise_mode=qubit_noise)
        res_h = qt.mesolve(base_s["H_B"], rho_B_charge[-1], t_hold, c_ops=c_hold, options=opts)
        states_hold = res_h.states

        W_charge, E_charge, _ = compute_ergotropy_trajectory(
            rho_B_charge, H_B_mat=base_s["H_B_mat"], H_B_eigvals=base_s["H_B_eigvals"]
        )
        W_hold_arr, E_hold_arr, _ = compute_ergotropy_trajectory(
            states_hold, H_B_mat=base_s["H_B_mat"], H_B_eigvals=base_s["H_B_eigvals"]
        )
        ent_cav_bat = compute_vn_entropy_bits(rho_B_charge[-1])
    else:
        raise ValueError(f"Unknown basis_mode: {basis_mode!r}")

    W_end = float(W_charge[-1])
    idx_max = int(np.argmax(W_charge))
    W_max = float(W_charge[idx_max])
    t_max = float(t_charge[idx_max])
    W_hold = float(W_hold_arr[-1])
    retention = float(W_hold / W_end) if W_end > 1e-9 else 0.0
    P_avg = float(W_end / T_charge)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_inst = np.where(t_charge > 1e-9, W_charge / t_charge, 0.0)
    P_peak = float(np.max(p_inst))
    score = compute_score(W_end=W_end, W_hold=W_hold, P_avg=P_avg, n_qubits=n_qubits)

    metrics = {
        "W_end": W_end,
        "W_max": W_max,
        "t_max": t_max,
        "W_hold": W_hold,
        "E_end": float(E_charge[-1]),
        "E_hold": float(E_hold_arr[-1]),
        "retention": retention,
        "P_avg": P_avg,
        "P_peak": P_peak,
        "score": float(score),
        "ent_cav_bat": float(ent_cav_bat),
        "fock_tail_pop": fock_tail_pop,
    }
    config = {
        "n_qubits": int(n_qubits),
        "n_fock": int(n_fock),
        "model": model,
        "g_eff": float(g_eff),
        "kappa": float(kappa),
        "gamma_1": float(gamma_1),
        "gamma_phi": float(gamma_phi),
        "T_charge": float(T_charge),
        "tau_hold": float(tau_hold),
        "basis_mode": basis_mode,
        "qubit_noise": qubit_noise,
        "n_charge": int(n_charge),
        "n_hold": int(n_hold),
        "rtol": float(rtol),
        "atol": float(atol),
    }
    return {
        "t_charge": t_charge,
        "t_hold": t_hold,
        "delta_c": delta_c,
        "states_charge": states_charge if store_states else [],
        "states_hold": states_hold if store_states else [],
        "W_charge": W_charge,
        "W_hold_arr": W_hold_arr,
        "metrics": metrics,
        "config": config,
        "detuning_fn": detuning_fn,
    }
