"""
Open Quantum Battery (N=4 qubits) simulator using QuTiP 5.

Physical conventions:
- hbar = 1, omega_0 = 2.0
- QuTiP sigmaz() has +1 on basis(2, 0) (|e>) and -1 on basis(2, 1) (|g>).
- H_B = (omega_0 / 2) * sum_i (sigmaz_i + I), so |g>^N has E = 0 and |e>^N has E = N * omega_0 = 8.0.
- All dissipation is modeled with Lindblad master equation (qutip.mesolve).
"""

from __future__ import annotations

import csv
import json
import os
from functools import lru_cache
from typing import Any, Callable

import numpy as np
import qutip as qt

# ---------------------------------------------------------------------------
# Fixed Physical Constants & Limits
# ---------------------------------------------------------------------------
N_QUBITS = 4
OMEGA_0 = 2.0
W_MAX_TH = N_QUBITS * OMEGA_0  # 8.0
P_REF = W_MAX_TH / np.pi       # ~2.546479

DEFAULT_TOPOLOGY = "chain"
DEFAULT_J = 0.30
DEFAULT_DELTA = 1.0

DEFAULT_GAMMA_1 = 0.06
DEFAULT_GAMMA_PHI = 0.18

OMEGA_MAX = 1.0
SLEW_MAX = 8.0
OMEGA_CUT = 10.0
TAU_HOLD = 2.0

CSV_HEADER = [
    "exp_id",
    "round",
    "name",
    "track",
    "topology",
    "J",
    "Delta",
    "control_mode",
    "T_charge",
    "tau_hold",
    "W_end",
    "W_max",
    "t_max",
    "W_hold",
    "retention",
    "P_avg",
    "E_end",
    "E_hold",
    "score",
    "validated",
    "max_trace_err",
    "min_eigval",
    "max_amp",
    "max_slew",
    "step_conv_err",
    "hypothesis",
    "params_json",
]


CSV_HEADER_R2 = [
    "exp_id",
    "track",
    "N",
    "noise_mode",
    "model",
    "topology",
    "dynamic_J",
    "T_charge",
    "tau_hold",
    "W_end",
    "W_max",
    "W_hold",
    "W_incoh_end",
    "W_coh_end",
    "W_incoh_hold",
    "W_coh_hold",
    "retention",
    "P_avg",
    "P_peak",
    "Gamma_P",
    "Gamma_W",
    "max_log_neg",
    "end_log_neg",
    "hold_log_neg",
    "max_comm_norm",
    "dark_rate_end",
    "max_V_op_norm",
    "op_norm_budget",
    "score",
    "validated",
    "max_trace_err",
    "min_eigval",
    "max_slew",
    "step_conv_err",
    "notes",
    "params_json",
]


def build_topology_edges(topology: str, n_qubits: int = N_QUBITS) -> list[tuple[int, int]]:
    """Return undirected edge list (i, j) for the given spin-chain topology."""
    if topology == "chain":
        return [(i, i + 1) for i in range(n_qubits - 1)]
    if topology == "ring":
        if n_qubits <= 2:
            return [(i, i + 1) for i in range(n_qubits - 1)]
        return [(i, (i + 1) % n_qubits) for i in range(n_qubits)]
    if topology == "all_to_all":
        return [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
    if topology == "dimers":
        return [(i, i + 1) for i in range(0, n_qubits - 1, 2)]
    raise ValueError(f"Unknown topology: {topology!r}")


def _embed_op(op: qt.Qobj, site: int, n_qubits: int = N_QUBITS) -> qt.Qobj:
    """Embed a single-qubit operator onto `site` in an N-qubit Hilbert space."""
    id2 = qt.qeye(2)
    ops = [op if i == site else id2 for i in range(n_qubits)]
    return qt.tensor(ops)


@lru_cache(maxsize=32)
def get_base_operators(n_qubits: int = N_QUBITS, omega_0: float = OMEGA_0) -> dict[str, Any]:
    """Build and cache single-qubit operators, H_B, its spectrum, and ground state."""
    sx_list = [_embed_op(qt.sigmax(), i, n_qubits) for i in range(n_qubits)]
    sy_list = [_embed_op(qt.sigmay(), i, n_qubits) for i in range(n_qubits)]
    sz_list = [_embed_op(qt.sigmaz(), i, n_qubits) for i in range(n_qubits)]
    sm_list = [_embed_op(qt.sigmam(), i, n_qubits) for i in range(n_qubits)]
    id_full = qt.tensor([qt.qeye(2)] * n_qubits)

    H_B = 0.5 * omega_0 * sum((sz + id_full for sz in sz_list), start=0 * id_full)
    H_B = 0.5 * (H_B + H_B.dag())
    H_B_mat = H_B.full()
    H_B_eigvals = np.linalg.eigvalsh(H_B_mat)  # ascending

    # Collective drives & collective jump operators
    Sx_coll = sum(sx_list, start=0 * id_full)
    Sy_coll = sum(sy_list, start=0 * id_full)
    Sz_stag = sum((((-1) ** i) * sz_list[i] for i in range(n_qubits)), start=0 * id_full)
    J_m = sum(sm_list, start=0 * id_full)
    J_p = J_m.dag()
    J_z = sum(sz_list, start=0 * id_full)
    J_p_J_m_mat = (J_p * J_m).full()

    # Sublattice drives (even A vs odd B) for symmetry-breaking / DFS prep
    Sx_A = sum((sx_list[i] for i in range(0, n_qubits, 2)), start=0 * id_full)
    Sy_A = sum((sy_list[i] for i in range(0, n_qubits, 2)), start=0 * id_full)
    Sz_A = sum((sz_list[i] for i in range(0, n_qubits, 2)), start=0 * id_full)
    Sx_B = sum((sx_list[i] for i in range(1, n_qubits, 2)), start=0 * id_full)
    Sy_B = sum((sy_list[i] for i in range(1, n_qubits, 2)), start=0 * id_full)
    Sz_B = sum((sz_list[i] for i in range(1, n_qubits, 2)), start=0 * id_full)

    # Edge (0, N-1) and Bulk (1..N-2) collective sx drives for local_sx mode
    edge_sites = [0] if n_qubits == 1 else [0, n_qubits - 1]
    bulk_sites = [i for i in range(1, n_qubits - 1)]
    Sx_edge = sum((sx_list[i] for i in edge_sites), start=0 * id_full)
    Sx_bulk = sum((sx_list[i] for i in bulk_sites), start=0 * id_full)

    # Energy eigenspace blocks for Francica incoherent/coherent ergotropy decomposition
    diag_rounded = np.round(np.diag(H_B_mat).real, 8)
    _, inv = np.unique(diag_rounded, return_inverse=True)
    energy_blocks = [np.where(inv == k)[0] for k in range(int(np.max(inv)) + 1)]

    # Ground state: basis(2, 1) corresponds to sigmaz = -1 -> E = 0
    psi0 = qt.tensor([qt.basis(2, 1)] * n_qubits)
    rho0 = qt.ket2dm(psi0)

    return {
        "sx_list": sx_list,
        "sy_list": sy_list,
        "sz_list": sz_list,
        "sm_list": sm_list,
        "id_full": id_full,
        "H_B": H_B,
        "H_B_mat": H_B_mat,
        "H_B_eigvals": H_B_eigvals,
        "energy_blocks": energy_blocks,
        "Sx_coll": Sx_coll,
        "Sy_coll": Sy_coll,
        "Sz_stag": Sz_stag,
        "J_m": J_m,
        "J_p": J_p,
        "J_z": J_z,
        "J_p_J_m_mat": J_p_J_m_mat,
        "Sx_A": Sx_A,
        "Sy_A": Sy_A,
        "Sz_A": Sz_A,
        "Sx_B": Sx_B,
        "Sy_B": Sy_B,
        "Sz_B": Sz_B,
        "Sx_edge": Sx_edge,
        "Sx_bulk": Sx_bulk,
        "rho0": rho0,
    }


@lru_cache(maxsize=64)
def get_system_hamiltonian(
    topology: str = DEFAULT_TOPOLOGY,
    J: float = DEFAULT_J,
    Delta: float = DEFAULT_DELTA,
    n_qubits: int = N_QUBITS,
    omega_0: float = OMEGA_0,
) -> dict[str, Any]:
    """Build and cache H_int and H_static = H_B + H_int for a given coupling config."""
    base = get_base_operators(n_qubits=n_qubits, omega_0=omega_0)
    edges = build_topology_edges(topology, n_qubits=n_qubits)
    H_int = 0 * base["id_full"]
    if J != 0.0:
        sx = base["sx_list"]
        sy = base["sy_list"]
        sz = base["sz_list"]
        for i, j in edges:
            H_int = H_int + 0.5 * J * (sx[i] * sx[j] + sy[i] * sy[j] + Delta * sz[i] * sz[j])
    H_int = 0.5 * (H_int + H_int.dag())
    H_static = base["H_B"] + H_int
    return {
        **base,
        "edges": edges,
        "H_int": H_int,
        "H_static": H_static,
    }


@lru_cache(maxsize=64)
def get_collapse_operators(
    gamma_1: float = DEFAULT_GAMMA_1,
    gamma_phi: float = DEFAULT_GAMMA_PHI,
    n_qubits: int = N_QUBITS,
    noise_mode: str = "local",
) -> list[qt.Qobj]:
    """Build and cache local or collective Lindblad collapse operators."""
    base = get_base_operators(n_qubits=n_qubits)
    c_ops: list[qt.Qobj] = []
    if noise_mode == "local":
        if gamma_1 > 0.0:
            amp_rate = np.sqrt(gamma_1)
            for sm in base["sm_list"]:
                c_ops.append(amp_rate * sm)
        if gamma_phi > 0.0:
            deph_rate = np.sqrt(gamma_phi / 2.0)
            for sz in base["sz_list"]:
                c_ops.append(deph_rate * sz)
    elif noise_mode == "collective":
        if gamma_1 > 0.0:
            c_ops.append(np.sqrt(gamma_1) * base["J_m"])
        if gamma_phi > 0.0:
            c_ops.append(np.sqrt(gamma_phi / 2.0) * base["J_z"])
    else:
        raise ValueError(f"Unknown noise_mode: {noise_mode!r}")
    return c_ops


@lru_cache(maxsize=128)
def _get_nominal_interaction_ops_and_scales(
    model: str,
    topology: str,
    n_qubits: int,
    Delta: float,
) -> tuple[dict[str, qt.Qobj], dict[str, float]]:
    """Return interaction basis operators normalized to spectral norm N, plus raw-to-N scale factors."""
    if model == "none" or n_qubits < 2:
        return {}, {}
    base = get_base_operators(n_qubits=n_qubits)
    edges = build_topology_edges(topology, n_qubits=n_qubits)
    sx, sy, sz = base["sx_list"], base["sy_list"], base["sz_list"]
    id_full = base["id_full"]

    raw_ops: dict[str, qt.Qobj] = {}
    if model == "ising_zz":
        raw_ops["int"] = sum((sz[i] * sz[j] for i, j in edges), start=0 * id_full)
    elif model == "xxz":
        raw_ops["int"] = sum(
            (sx[i] * sx[j] + sy[i] * sy[j] + Delta * sz[i] * sz[j] for i, j in edges),
            start=0 * id_full,
        )
    elif model == "ising_xx":
        raw_ops["int"] = sum((sx[i] * sx[j] for i, j in edges), start=0 * id_full)
    elif model == "pair_xy":
        raw_ops["pair_x"] = sum((sx[i] * sx[j] - sy[i] * sy[j] for i, j in edges), start=0 * id_full)
        raw_ops["pair_y"] = sum((sx[i] * sy[j] + sy[i] * sx[j] for i, j in edges), start=0 * id_full)
    else:
        raise ValueError(f"Unknown interaction model: {model!r}")

    norm_ops: dict[str, qt.Qobj] = {}
    scales: dict[str, float] = {}
    for key, op in raw_ops.items():
        op_h = 0.5 * (op + op.dag())
        max_sv = float(np.max(np.abs(np.linalg.eigvalsh(op_h.full()))))
        sc = float(n_qubits) / max_sv if max_sv > 1e-12 else 0.0
        scales[key] = sc
        norm_ops[key] = sc * op_h
    return norm_ops, scales


def get_normalized_interaction_ops(
    model: str,
    topology: str,
    n_qubits: int,
    Delta: float = 1.0,
    bond_scales: np.ndarray | list[float] | None = None,
) -> dict[str, qt.Qobj]:
    """
    Build interaction operator(s) normalized so nominal spectral norm ||O||_op == N.
    When bond_scales is supplied (for Track B disorder), uses the nominal scale factor
    so bond perturbations genuinely alter coupling strength rather than being normalized out.
    """
    norm_ops, scales = _get_nominal_interaction_ops_and_scales(
        model, topology, int(n_qubits), float(Delta)
    )
    if bond_scales is None or not norm_ops:
        return norm_ops

    base = get_base_operators(n_qubits=n_qubits)
    edges = build_topology_edges(topology, n_qubits=n_qubits)
    if len(bond_scales) != len(edges):
        raise ValueError(f"Expected {len(edges)} bond_scales, got {len(bond_scales)}")
    sx, sy, sz = base["sx_list"], base["sy_list"], base["sz_list"]
    id_full = base["id_full"]

    perturbed: dict[str, qt.Qobj] = {}
    if model == "ising_zz":
        op = sum((float(w) * sz[i] * sz[j] for w, (i, j) in zip(bond_scales, edges)), start=0 * id_full)
        perturbed["int"] = scales["int"] * 0.5 * (op + op.dag())
    elif model == "xxz":
        op = sum(
            (float(w) * (sx[i] * sx[j] + sy[i] * sy[j] + Delta * sz[i] * sz[j]) for w, (i, j) in zip(bond_scales, edges)),
            start=0 * id_full,
        )
        perturbed["int"] = scales["int"] * 0.5 * (op + op.dag())
    elif model == "ising_xx":
        op = sum((float(w) * sx[i] * sx[j] for w, (i, j) in zip(bond_scales, edges)), start=0 * id_full)
        perturbed["int"] = scales["int"] * 0.5 * (op + op.dag())
    elif model == "pair_xy":
        op_x = sum((float(w) * (sx[i] * sx[j] - sy[i] * sy[j]) for w, (i, j) in zip(bond_scales, edges)), start=0 * id_full)
        op_y = sum((float(w) * (sx[i] * sy[j] + sy[i] * sx[j]) for w, (i, j) in zip(bond_scales, edges)), start=0 * id_full)
        perturbed["pair_x"] = scales["pair_x"] * 0.5 * (op_x + op_x.dag())
        perturbed["pair_y"] = scales["pair_y"] * 0.5 * (op_y + op_y.dag())
    return perturbed


def flat_top_envelope(t: np.ndarray | float, T: float, ramp: float = 0.50) -> np.ndarray:
    """Smooth raised-cosine flat-top envelope vanishing at t=0 and t=T."""
    t_arr = np.asarray(t, dtype=float)
    r = min(float(ramp), T / 2.5)
    env = np.ones_like(t_arr)
    if r <= 0.0:
        return np.where((t_arr >= 0.0) & (t_arr <= T), 1.0, 0.0)
    mask_rise = (t_arr >= 0.0) & (t_arr < r)
    mask_fall = (t_arr > T - r) & (t_arr <= T)
    mask_out = (t_arr < 0.0) | (t_arr > T)
    env[mask_rise] = np.sin(0.5 * np.pi * t_arr[mask_rise] / r) ** 2
    env[mask_fall] = np.sin(0.5 * np.pi * (T - t_arr[mask_fall]) / r) ** 2
    env[mask_out] = 0.0
    return env


def crab_envelope(t: np.ndarray | float, T: float) -> np.ndarray:
    """Smooth sin^2(pi*t/T) envelope vanishing smoothly with zero derivative at endpoints."""
    t_arr = np.asarray(t, dtype=float)
    out = np.sin(np.pi * np.clip(t_arr, 0.0, T) / T) ** 2
    return np.where((t_arr >= 0.0) & (t_arr <= T), out, 0.0)


def compute_ergotropy(
    rho: qt.Qobj,
    H_B_mat: np.ndarray | None = None,
    H_B_eigvals: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """
    Compute (W, E, E_passive) for a density matrix rho wrt fixed battery Hamiltonian H_B.

    W = max(0, E - E_passive), where E_passive = sum_k r_k^{(desc)} * e_k^{(asc)}.
    """
    if H_B_mat is None or H_B_eigvals is None:
        base = get_base_operators()
        H_B_mat = base["H_B_mat"]
        H_B_eigvals = base["H_B_eigvals"]

    M = rho.full()
    M = 0.5 * (M + M.conj().T)
    E = float(np.real(np.trace(M @ H_B_mat)))
    r_desc = np.linalg.eigvalsh(M)[::-1]
    r_desc = np.clip(r_desc, 0.0, 1.0)
    s = float(np.sum(r_desc))
    if s > 0.0:
        r_desc = r_desc / s
    E_passive = float(np.dot(r_desc, H_B_eigvals))
    W = max(0.0, E - E_passive)
    return W, E, E_passive


def compute_ergotropy_trajectory(
    states: list[qt.Qobj],
    H_B_mat: np.ndarray | None = None,
    H_B_eigvals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized/loop wrapper computing W(t), E(t), E_passive(t) over a list of states."""
    if H_B_mat is None or H_B_eigvals is None:
        base = get_base_operators()
        H_B_mat = base["H_B_mat"]
        H_B_eigvals = base["H_B_eigvals"]

    n = len(states)
    W_arr = np.empty(n, dtype=float)
    E_arr = np.empty(n, dtype=float)
    Ep_arr = np.empty(n, dtype=float)
    for idx, st in enumerate(states):
        w, e, ep = compute_ergotropy(st, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
        W_arr[idx] = w
        E_arr[idx] = e
        Ep_arr[idx] = ep
    return W_arr, E_arr, Ep_arr


def compute_score(
    W_end: float, W_hold: float, P_avg: float, n_qubits: int = N_QUBITS
) -> float:
    """Composite ranking score combining final ergotropy, retained ergotropy, and charging power."""
    w_max_n = n_qubits * OMEGA_0
    p_ref_n = w_max_n / np.pi
    return (
        0.45 * (W_end / w_max_n)
        + 0.35 * (W_hold / w_max_n)
        + 0.20 * min(P_avg / p_ref_n, 2.0)
    )


def compute_ergotropy_decomposed(
    rho: qt.Qobj,
    H_B_mat: np.ndarray,
    H_B_eigvals: np.ndarray,
    energy_blocks: list[np.ndarray] | None = None,
) -> tuple[float, float, float, float, float]:
    """
    Francica et al. (PRL 2020) decomposition: W = W_incoh + W_coh.
    Returns (W, W_incoh, W_coh, E, E_passive).
    """
    M = rho.full()
    M = 0.5 * (M + M.conj().T)
    E = float(np.real(np.trace(M @ H_B_mat)))

    r_desc = np.clip(np.linalg.eigvalsh(M)[::-1], 0.0, 1.0)
    s = float(np.sum(r_desc))
    if s > 0.0:
        r_desc = r_desc / s
    E_passive = float(np.dot(r_desc, H_B_eigvals))
    W = max(0.0, E - E_passive)

    if energy_blocks is None:
        M_deph = np.diag(np.diag(M))
    else:
        M_deph = np.zeros_like(M)
        for idx in energy_blocks:
            if len(idx) == 1:
                i0 = int(idx[0])
                M_deph[i0, i0] = M[i0, i0]
            else:
                M_deph[np.ix_(idx, idx)] = M[np.ix_(idx, idx)]

    r_deph = np.clip(np.linalg.eigvalsh(M_deph)[::-1], 0.0, 1.0)
    s_d = float(np.sum(r_deph))
    if s_d > 0.0:
        r_deph = r_deph / s_d
    Ep_deph = float(np.dot(r_deph, H_B_eigvals))
    W_incoh = min(W, max(0.0, E - Ep_deph))
    W_coh = max(0.0, W - W_incoh)
    return W, W_incoh, W_coh, E, E_passive


def compute_log_negativity(rho: qt.Qobj, n_qubits: int) -> float:
    """Logarithmic negativity E_N = log2(||rho^{T_A}||_1) across half-system bipartition."""
    if n_qubits < 2:
        return 0.0
    n_A = n_qubits // 2
    mask = [1 if i < n_A else 0 for i in range(n_qubits)]
    rho_pt = qt.partial_transpose(rho, mask)
    M_pt = rho_pt.full()
    M_pt = 0.5 * (M_pt + M_pt.conj().T)
    tr_norm = float(np.sum(np.abs(np.linalg.eigvalsh(M_pt))))
    return float(np.log2(max(1.0, tr_norm)))


def compute_dark_rate(rho: qt.Qobj, n_qubits: int) -> float:
    """Collective decay indicator Re Tr(J_+ J_- rho) / N (0 for exact dark states)."""
    base = get_base_operators(n_qubits=n_qubits)
    M = rho.full()
    return float(np.real(np.trace(base["J_p_J_m_mat"] @ M))) / float(n_qubits)


def compute_max_v_op_norm(
    v_ops: dict[str, qt.Qobj],
    u_channels: dict[str, np.ndarray],
    static_op: qt.Qobj | None = None,
    sample_indices: np.ndarray | None = None,
) -> float:
    """Compute max_t || V(t) ||_op across charging grid (or sampled indices)."""
    keys = [k for k in u_channels if k in v_ops]
    mats = [v_ops[k].full() for k in keys]
    arrs = [u_channels[k] for k in keys]
    static_mat = static_op.full() if static_op is not None else None

    if not arrs and static_mat is None:
        return 0.0
    n_t = len(arrs[0]) if arrs else 1
    idx_iter = sample_indices if sample_indices is not None else range(n_t)

    max_norm = 0.0
    for idx in idx_iter:
        V = static_mat.copy() if static_mat is not None else np.zeros_like(mats[0])
        for mat, arr in zip(mats, arrs):
            c = float(arr[idx])
            if c != 0.0:
                V += c * mat
        V = 0.5 * (V + V.conj().T)
        sv = float(np.max(np.abs(np.linalg.eigvalsh(V))))
        if sv > max_norm:
            max_norm = sv
    return max_norm


def compute_max_commutator_norm(
    int_ops: dict[str, qt.Qobj],
    u_channels: dict[str, np.ndarray],
    states_charge: list[qt.Qobj],
    static_op: qt.Qobj | None = None,
) -> float:
    """Compute max_t || [H_int(t), rho(t)] ||_F to verify non-trivial many-body participation."""
    keys = [k for k in u_channels if k in int_ops]
    mats = [int_ops[k].full() for k in keys]
    arrs = [u_channels[k] for k in keys]
    static_mat = static_op.full() if static_op is not None else None

    if not mats and static_mat is None:
        return 0.0

    max_c = 0.0
    for idx, st in enumerate(states_charge):
        H_i = static_mat.copy() if static_mat is not None else np.zeros_like(mats[0])
        for mat, arr in zip(mats, arrs):
            c = float(arr[idx])
            if c != 0.0:
                H_i += c * mat
        M = st.full()
        comm = H_i @ M - M @ H_i
        fnorm = float(np.linalg.norm(comm, ord="fro"))
        if fnorm > max_c:
            max_c = fnorm
    return max_c


def _eval_pulse_array(
    pulse_fn: Callable[[np.ndarray, float], Any],
    t_arr: np.ndarray,
    T: float,
    control_mode: str,
) -> np.ndarray:
    """Evaluate pulse_fn on t_arr and normalize shape according to control_mode."""
    raw = np.asarray(pulse_fn(t_arr, T), dtype=float)
    if control_mode == "sx":
        if raw.ndim == 2 and raw.shape[0] == 1:
            raw = raw[0]
        if raw.shape != (len(t_arr),):
            raise ValueError(f"sx pulse must have shape ({len(t_arr)},), got {raw.shape}")
        return raw
    if control_mode == "sxy":
        if raw.shape != (2, len(t_arr)):
            raise ValueError(f"sxy pulse must have shape (2, {len(t_arr)}), got {raw.shape}")
        return raw
    if control_mode == "local_sx":
        if raw.shape not in ((2, len(t_arr)), (N_QUBITS, len(t_arr))):
            raise ValueError(
                f"local_sx pulse must have shape (2, {len(t_arr)}) or ({N_QUBITS}, {len(t_arr)}), got {raw.shape}"
            )
        return raw
    raise ValueError(f"Unknown control_mode: {control_mode!r}")


def simulate_protocol(
    pulse_fn: Callable[[np.ndarray, float], Any],
    T_charge: float,
    *,
    topology: str = DEFAULT_TOPOLOGY,
    J: float = DEFAULT_J,
    Delta: float = DEFAULT_DELTA,
    control_mode: str = "sx",
    gamma_1: float = DEFAULT_GAMMA_1,
    gamma_phi: float = DEFAULT_GAMMA_PHI,
    tau_hold: float = TAU_HOLD,
    n_charge: int | None = None,
    n_hold: int = 60,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    hold_int_on: bool = True,
    hold_pulse_fn: Callable[[np.ndarray, float], np.ndarray] | None = None,
    store_states: bool = True,
) -> dict[str, Any]:
    """
    Simulate battery charging on [0, T_charge] followed by holding on [0, tau_hold].

    Uses two separate qutip.mesolve calls to prevent spline interpolation leakage
    into the holding window and keep static holding fast.
    """
    if T_charge <= 0.0:
        raise ValueError("T_charge must be positive.")
    if n_charge is None:
        n_charge = max(160, int(round(40.0 * T_charge)))

    sys_ops = get_system_hamiltonian(topology=topology, J=J, Delta=Delta)
    c_ops = get_collapse_operators(gamma_1=gamma_1, gamma_phi=gamma_phi)
    opts = {"atol": atol, "rtol": rtol, "nsteps": 10000, "store_states": True}

    t_charge = np.linspace(0.0, float(T_charge), int(n_charge))
    u_charge = _eval_pulse_array(pulse_fn, t_charge, float(T_charge), control_mode)

    if control_mode == "sx":
        H_charge = [sys_ops["H_static"], [sys_ops["Sx_coll"], u_charge]]
    elif control_mode == "sxy":
        H_charge = [
            sys_ops["H_static"],
            [sys_ops["Sx_coll"], u_charge[0]],
            [sys_ops["Sy_coll"], u_charge[1]],
        ]
    elif control_mode == "local_sx":
        if u_charge.shape[0] == 2:
            H_charge = [
                sys_ops["H_static"],
                [sys_ops["Sx_edge"], u_charge[0]],
                [sys_ops["Sx_bulk"], u_charge[1]],
            ]
        else:
            H_charge = [sys_ops["H_static"]] + [
                [sys_ops["sx_list"][i], u_charge[i]] for i in range(N_QUBITS)
            ]
    else:
        raise ValueError(f"Unsupported control_mode: {control_mode!r}")

    res_charge = qt.mesolve(H_charge, sys_ops["rho0"], t_charge, c_ops=c_ops, options=opts)
    states_charge = res_charge.states
    rho_charged = states_charge[-1]

    # Holding phase
    t_hold = np.linspace(0.0, float(tau_hold), int(n_hold))
    H_hold_base = sys_ops["H_static"] if hold_int_on else sys_ops["H_B"]

    hold_drive_active = hold_pulse_fn is not None
    u_hold: np.ndarray | None = None
    if hold_pulse_fn is not None:
        u_hold = np.asarray(hold_pulse_fn(t_hold, float(tau_hold)), dtype=float)
        if u_hold.shape != (len(t_hold),):
            raise ValueError(f"hold_pulse_fn must return shape ({len(t_hold)},), got {u_hold.shape}")
        H_hold = [H_hold_base, [sys_ops["Sz_stag"], u_hold]]
    else:
        H_hold = H_hold_base

    if tau_hold > 0.0:
        res_hold = qt.mesolve(H_hold, rho_charged, t_hold, c_ops=c_ops, options=opts)
        states_hold = res_hold.states
    else:
        states_hold = [rho_charged]

    W_charge, E_charge, Ep_charge = compute_ergotropy_trajectory(
        states_charge, H_B_mat=sys_ops["H_B_mat"], H_B_eigvals=sys_ops["H_B_eigvals"]
    )
    W_hold_arr, E_hold_arr, Ep_hold_arr = compute_ergotropy_trajectory(
        states_hold, H_B_mat=sys_ops["H_B_mat"], H_B_eigvals=sys_ops["H_B_eigvals"]
    )

    # Concatenate without duplicating boundary point t = T_charge
    if len(t_hold) > 1:
        t_full = np.concatenate([t_charge, float(T_charge) + t_hold[1:]])
        W_full = np.concatenate([W_charge, W_hold_arr[1:]])
        E_full = np.concatenate([E_charge, E_hold_arr[1:]])
        Ep_full = np.concatenate([Ep_charge, Ep_hold_arr[1:]])
    else:
        t_full = t_charge.copy()
        W_full = W_charge.copy()
        E_full = E_charge.copy()
        Ep_full = Ep_charge.copy()

    W_end = float(W_charge[-1])
    idx_max = int(np.argmax(W_charge))
    W_max = float(W_charge[idx_max])
    t_max = float(t_charge[idx_max])
    W_hold = float(W_hold_arr[-1])
    retention = float(W_hold / W_end) if W_end > 1e-9 else 0.0
    P_avg = float(W_end / T_charge)
    E_end = float(E_charge[-1])
    E_hold = float(E_hold_arr[-1])
    score = compute_score(W_end=W_end, W_hold=W_hold, P_avg=P_avg)

    metrics = {
        "W_end": W_end,
        "W_max": W_max,
        "t_max": t_max,
        "W_hold": W_hold,
        "retention": retention,
        "P_avg": P_avg,
        "E_end": E_end,
        "E_hold": E_hold,
        "score": score,
    }

    config = {
        "topology": topology,
        "J": float(J),
        "Delta": float(Delta),
        "control_mode": control_mode,
        "gamma_1": float(gamma_1),
        "gamma_phi": float(gamma_phi),
        "T_charge": float(T_charge),
        "tau_hold": float(tau_hold),
        "n_charge": int(n_charge),
        "n_hold": int(n_hold),
        "rtol": float(rtol),
        "atol": float(atol),
        "hold_int_on": bool(hold_int_on),
        "hold_drive_active": bool(hold_drive_active),
    }

    return {
        "t_charge": t_charge,
        "t_hold": t_hold,
        "t_full": t_full,
        "states_charge": states_charge if store_states else [],
        "states_hold": states_hold if store_states else [],
        "u_charge": u_charge,
        "u_hold": u_hold,
        "W_charge": W_charge,
        "E_charge": E_charge,
        "Ep_charge": Ep_charge,
        "W_hold_arr": W_hold_arr,
        "E_hold_arr": E_hold_arr,
        "Ep_hold_arr": Ep_hold_arr,
        "W_full": W_full,
        "E_full": E_full,
        "Ep_full": Ep_full,
        "metrics": metrics,
        "config": config,
        "pulse_fn": pulse_fn,
        "hold_pulse_fn": hold_pulse_fn,
    }


def save_trajectory_npz(path: str, sim_result: dict[str, Any]) -> None:
    """Save pulse and trajectory arrays to compressed .npz for plotting/inspection."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(
        path,
        t_charge=sim_result["t_charge"],
        t_hold=sim_result["t_hold"],
        t_full=sim_result["t_full"],
        u_charge=sim_result["u_charge"],
        W_charge=sim_result["W_charge"],
        E_charge=sim_result["E_charge"],
        W_hold_arr=sim_result["W_hold_arr"],
        E_hold_arr=sim_result["E_hold_arr"],
        W_full=sim_result["W_full"],
        E_full=sim_result["E_full"],
        Ep_full=sim_result["Ep_full"],
        config_json=json.dumps(sim_result["config"]),
        metrics_json=json.dumps(sim_result["metrics"]),
    )


def init_experiments_csv(csv_path: str) -> None:
    """Create experiments.csv with header if it does not exist or is empty."""
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)


def save_experiment(csv_path: str, row_dict: dict[str, Any]) -> None:
    """Append a validated experiment row to experiments.csv; refuse unvalidated rows."""
    if row_dict.get("validated") is not True:
        raise ValueError("Refusing to write unvalidated experiment to experiments.csv!")
    init_experiments_csv(csv_path)
    ordered = []
    for col in CSV_HEADER:
        val = row_dict[col]
        if col == "params_json" and not isinstance(val, str):
            val = json.dumps(val)
        ordered.append(val)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(ordered)


def load_experiments(csv_path: str) -> list[dict[str, str]]:
    """Read all rows from experiments.csv."""
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Round 2 Generalized Multi-Qubit Simulator (N=1..5, Local & Collective)
# ---------------------------------------------------------------------------
def _build_battery_hamiltonian_with_disorder(
    n_qubits: int,
    omega_0: float,
    detunings: np.ndarray | list[float] | None,
) -> tuple[qt.Qobj, np.ndarray, np.ndarray, list[np.ndarray]]:
    base = get_base_operators(n_qubits=n_qubits, omega_0=omega_0)
    if detunings is None:
        return base["H_B"], base["H_B_mat"], base["H_B_eigvals"], base["energy_blocks"]
    if len(detunings) != n_qubits:
        raise ValueError(f"Expected {n_qubits} detunings, got {len(detunings)}")
    sz = base["sz_list"]
    id_full = base["id_full"]
    H_B = sum(
        (0.5 * (omega_0 + float(detunings[i])) * (sz[i] + id_full) for i in range(n_qubits)),
        start=0 * id_full,
    )
    H_B = 0.5 * (H_B + H_B.dag())
    H_B_mat = H_B.full()
    H_B_eigvals = np.linalg.eigvalsh(H_B_mat)
    diag_rounded = np.round(np.diag(H_B_mat).real, 8)
    _, inv = np.unique(diag_rounded, return_inverse=True)
    energy_blocks = [np.where(inv == k)[0] for k in range(int(np.max(inv)) + 1)]
    return H_B, H_B_mat, H_B_eigvals, energy_blocks


def simulate_round2(
    channel_fn: Callable[[np.ndarray, float], dict[str, np.ndarray]],
    T_charge: float,
    *,
    n_qubits: int = N_QUBITS,
    noise_mode: str = "local",
    model: str = "none",
    topology: str = "all_to_all",
    Delta: float = 1.0,
    drive_mode: str = "sxy",
    dynamic_J: bool = True,
    static_int_amp: float = 0.0,
    gamma_1: float = DEFAULT_GAMMA_1,
    gamma_phi: float = DEFAULT_GAMMA_PHI,
    tau_hold: float = TAU_HOLD,
    n_charge: int | None = None,
    n_hold: int = 60,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    detunings: np.ndarray | list[float] | None = None,
    amp_scale: float = 1.0,
    bond_scales: np.ndarray | list[float] | None = None,
    compute_entanglement: bool = True,
    store_states: bool = True,
    op_norm_sample_pts: int | None = None,
) -> dict[str, Any]:
    """
    Generalized N-qubit charging + holding simulator for Round 2.

    Supports:
    - Local or collective Lindblad dissipation
    - Spectral-norm normalized interaction models (none, ising_zz, xxz, ising_xx, pair_xy)
    - Global sxy or symmetry-breaking sublattice_sxy (A/B) driving
    - Dynamic J(t) (off during holding) or static J (on during holding)
    - Hardware disorder (detunings, amp_scale, bond_scales)
    - Francica ergotropy decomposition & bipartite logarithmic negativity
    """
    if T_charge <= 0.0:
        raise ValueError("T_charge must be positive.")
    if n_charge is None:
        n_charge = max(140, int(round(40.0 * T_charge)))

    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    H_B_real, H_B_mat, H_B_eigvals, energy_blocks = _build_battery_hamiltonian_with_disorder(
        n_qubits, OMEGA_0, detunings
    )
    int_ops = get_normalized_interaction_ops(
        model=model, topology=topology, n_qubits=n_qubits, Delta=Delta, bond_scales=bond_scales
    )
    c_ops = get_collapse_operators(
        gamma_1=gamma_1, gamma_phi=gamma_phi, n_qubits=n_qubits, noise_mode=noise_mode
    )

    drive_ops: dict[str, qt.Qobj] = {}
    if drive_mode == "sxy":
        drive_ops = {"sx": base["Sx_coll"], "sy": base["Sy_coll"]}
    elif drive_mode == "sublattice_sxy":
        drive_ops = {
            "sx_A": base["Sx_A"],
            "sy_A": base["Sy_A"],
            "sx_B": base["Sx_B"],
            "sy_B": base["Sy_B"],
        }
    else:
        raise ValueError(f"Unsupported drive_mode: {drive_mode!r}")

    v_ops = {**drive_ops, **int_ops}

    t_charge = np.linspace(0.0, float(T_charge), int(n_charge))
    raw_channels = channel_fn(t_charge, float(T_charge))
    u_channels: dict[str, np.ndarray] = {}
    for k, arr in raw_channels.items():
        if k not in v_ops:
            raise ValueError(f"Channel {k!r} not valid for model={model!r}, drive_mode={drive_mode!r}")
        a = np.asarray(arr, dtype=float)
        if a.shape != (len(t_charge),):
            raise ValueError(f"Channel {k!r} must have shape ({len(t_charge)},), got {a.shape}")
        if k in drive_ops and amp_scale != 1.0:
            a = float(amp_scale) * a
        u_channels[k] = a

    static_int_op: qt.Qobj | None = None
    if not dynamic_J and static_int_amp != 0.0 and "int" in int_ops:
        static_int_op = float(static_int_amp) * int_ops["int"]

    H_static_charge = H_B_real if static_int_op is None else (H_B_real + static_int_op)
    H_charge_list: list[Any] = [H_static_charge]
    for k, a in u_channels.items():
        H_charge_list.append([v_ops[k], a])
    H_charge_arg: Any = H_charge_list[0] if len(H_charge_list) == 1 else H_charge_list

    opts = {"atol": atol, "rtol": rtol, "nsteps": 10000, "store_states": True}
    res_charge = qt.mesolve(H_charge_arg, base["rho0"], t_charge, c_ops=c_ops, options=opts)
    states_charge = res_charge.states
    rho_charged = states_charge[-1]

    # Holding phase (passive: external drives off; static H_int only if dynamic_J=False)
    t_hold = np.linspace(0.0, float(tau_hold), int(n_hold))
    H_hold = H_B_real if (dynamic_J or static_int_op is None) else (H_B_real + static_int_op)
    if tau_hold > 0.0:
        res_hold = qt.mesolve(H_hold, rho_charged, t_hold, c_ops=c_ops, options=opts)
        states_hold = res_hold.states
    else:
        states_hold = [rho_charged]

    # Compute operator-norm budget usage
    sample_idx = None
    if op_norm_sample_pts is not None and op_norm_sample_pts < len(t_charge):
        sample_idx = np.unique(np.linspace(0, len(t_charge) - 1, op_norm_sample_pts, dtype=int))
    max_V_op_norm = compute_max_v_op_norm(
        v_ops, u_channels, static_op=static_int_op, sample_indices=sample_idx
    )

    W_charge, E_charge, Ep_charge = compute_ergotropy_trajectory(
        states_charge, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals
    )
    W_hold_arr, E_hold_arr, Ep_hold_arr = compute_ergotropy_trajectory(
        states_hold, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals
    )
    W_end, W_incoh_end, W_coh_end, E_end, _ = compute_ergotropy_decomposed(
        states_charge[-1], H_B_mat, H_B_eigvals, energy_blocks
    )
    W_hold, W_incoh_hold, W_coh_hold, E_hold, _ = compute_ergotropy_decomposed(
        states_hold[-1], H_B_mat, H_B_eigvals, energy_blocks
    )
    idx_max = int(np.argmax(W_charge))
    W_max = float(W_charge[idx_max])
    t_max = float(t_charge[idx_max])
    with np.errstate(divide="ignore", invalid="ignore"):
        p_inst = np.where(t_charge > 1e-9, W_charge / t_charge, 0.0)
    P_peak = float(np.max(p_inst))

    if compute_entanglement and n_qubits >= 2:
        # Evaluate log-negativity along charging trajectory
        log_negs = [compute_log_negativity(st, n_qubits) for st in states_charge]
        max_log_neg = float(max(log_negs))
        end_log_neg = float(log_negs[-1])
        hold_log_neg = float(compute_log_negativity(states_hold[-1], n_qubits))
        max_comm_norm = compute_max_commutator_norm(
            int_ops, u_channels, states_charge, static_op=static_int_op
        )
    else:
        max_log_neg = 0.0
        end_log_neg = 0.0
        hold_log_neg = 0.0
        max_comm_norm = 0.0

    dark_rate_end = compute_dark_rate(states_charge[-1], n_qubits)
    dark_rate_hold = compute_dark_rate(states_hold[-1], n_qubits)

    if len(t_hold) > 1 and len(W_charge) == len(t_charge):
        t_full = np.concatenate([t_charge, float(T_charge) + t_hold[1:]])
        W_full = np.concatenate([W_charge, W_hold_arr[1:]])
        E_full = np.concatenate([E_charge, E_hold_arr[1:]])
        Ep_full = np.concatenate([Ep_charge, Ep_hold_arr[1:]])
    else:
        t_full = t_charge.copy()
        W_full = W_charge.copy()
        E_full = E_charge.copy()
        Ep_full = Ep_charge.copy()

    retention = float(W_hold / W_end) if W_end > 1e-9 else 0.0
    P_avg = float(W_end / T_charge)
    score = compute_score(W_end=W_end, W_hold=W_hold, P_avg=P_avg, n_qubits=n_qubits)

    metrics = {
        "W_end": float(W_end),
        "W_max": float(W_max),
        "t_max": float(t_max),
        "W_hold": float(W_hold),
        "W_incoh_end": float(W_incoh_end),
        "W_coh_end": float(W_coh_end),
        "W_incoh_hold": float(W_incoh_hold),
        "W_coh_hold": float(W_coh_hold),
        "retention": retention,
        "P_avg": P_avg,
        "P_peak": float(P_peak),
        "E_end": float(E_end),
        "E_hold": float(E_hold),
        "max_log_neg": max_log_neg,
        "end_log_neg": end_log_neg,
        "hold_log_neg": hold_log_neg,
        "max_comm_norm": float(max_comm_norm),
        "dark_rate_end": float(dark_rate_end),
        "dark_rate_hold": float(dark_rate_hold),
        "max_V_op_norm": float(max_V_op_norm),
        "op_norm_budget": float(n_qubits * OMEGA_MAX),
        "score": float(score),
    }

    config = {
        "n_qubits": int(n_qubits),
        "noise_mode": noise_mode,
        "model": model,
        "topology": topology,
        "Delta": float(Delta),
        "drive_mode": drive_mode,
        "dynamic_J": bool(dynamic_J),
        "static_int_amp": float(static_int_amp),
        "gamma_1": float(gamma_1),
        "gamma_phi": float(gamma_phi),
        "T_charge": float(T_charge),
        "tau_hold": float(tau_hold),
        "n_charge": int(n_charge),
        "n_hold": int(n_hold),
        "rtol": float(rtol),
        "atol": float(atol),
        "amp_scale": float(amp_scale),
        "hold_drive_active": False,
    }

    return {
        "t_charge": t_charge,
        "t_hold": t_hold,
        "t_full": t_full,
        "states_charge": states_charge if store_states else [],
        "states_hold": states_hold if store_states else [],
        "u_channels": u_channels,
        "u_hold": None,
        "W_charge": W_charge,
        "E_charge": E_charge,
        "Ep_charge": Ep_charge,
        "W_hold_arr": W_hold_arr,
        "E_hold_arr": E_hold_arr,
        "Ep_hold_arr": Ep_hold_arr,
        "W_full": W_full,
        "E_full": E_full,
        "Ep_full": Ep_full,
        "metrics": metrics,
        "config": config,
        "channel_fn": channel_fn,
        "detunings": detunings,
        "bond_scales": bond_scales,
    }


def save_trajectory_r2_npz(path: str, sim_result: dict[str, Any]) -> None:
    """Save Round 2 pulse channels and trajectory arrays to compressed .npz."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ch_dict = {f"ch_{k}": v for k, v in sim_result["u_channels"].items()}
    np.savez_compressed(
        path,
        t_charge=sim_result["t_charge"],
        t_hold=sim_result["t_hold"],
        t_full=sim_result["t_full"],
        W_charge=sim_result["W_charge"],
        E_charge=sim_result["E_charge"],
        W_hold_arr=sim_result["W_hold_arr"],
        E_hold_arr=sim_result["E_hold_arr"],
        W_full=sim_result["W_full"],
        E_full=sim_result["E_full"],
        Ep_full=sim_result["Ep_full"],
        config_json=json.dumps(sim_result["config"]),
        metrics_json=json.dumps(sim_result["metrics"]),
        **ch_dict,
    )


def init_experiments_r2_csv(csv_path: str) -> None:
    """Create experiments_round2.csv with Round 2 header if missing/empty."""
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER_R2)


def save_experiment_r2(csv_path: str, row_dict: dict[str, Any]) -> None:
    """Append a validated Round 2 experiment row to experiments_round2.csv."""
    if row_dict.get("validated") is not True:
        raise ValueError("Refusing to write unvalidated Round 2 experiment!")
    init_experiments_r2_csv(csv_path)
    ordered = []
    for col in CSV_HEADER_R2:
        val = row_dict[col]
        if col == "params_json" and not isinstance(val, str):
            val = json.dumps(val)
        ordered.append(val)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(ordered)


def load_experiments_r2(csv_path: str) -> list[dict[str, str]]:
    """Read all rows from experiments_round2.csv."""
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
