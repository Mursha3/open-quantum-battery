"""
Round 4 simulation engine: Referee Stress-Test of the Commuting Heisenberg Gap Mechanism.

Implements:
1. Exact First-Law thermodynamic auditing during piecewise-smooth ramping and instantaneous quenching:
       Delta E_total = Tr(H_B (rho_end - rho_start)) == W_ext + Q_total
   with separate tracking of W_on, W_off, Q_amp, Q_deph, and max positive heat-flux violation max(Qdot_+).
2. Global (Secular & Unified / Partial-Secular) Master Equation at T = 0 in the full eigenbasis of
   H_tot = H_B_real + H_gap, respecting detailed balance (downhill relaxation + eigenbasis pure dephasing).
3. Realistic gap Hamiltonian builder supporting XXZ anisotropy (Delta_gap), pure ZZ / pure XX controls,
   dimer bond calibration disorder, inter-dimer cross-talk, and equal-norm vs fixed-bond topologies
   (dimers, chain, ring, all_to_all) for N = 2, 4, 6.
4. Experiment logging to experiments_round4.csv with strict validation enforcement.
"""

from __future__ import annotations

import csv
import json
import os
from functools import lru_cache
from typing import Any

import numpy as np
import qutip as qt
from scipy.integrate import simpson

from r2_utils import CSV_R2_PATH, make_interacting_channel_fn
from sim import (
    DEFAULT_GAMMA_1,
    DEFAULT_GAMMA_PHI,
    OMEGA_0,
    _build_battery_hamiltonian_with_disorder,
    build_topology_edges,
    compute_dark_rate,
    compute_ergotropy,
    compute_ergotropy_decomposed,
    get_base_operators,
    load_experiments_r2,
)
from sim_r3 import get_hybrid_collapse_operators, simulate_leaky_dfs_protocol

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_HEADER_R4 = [
    "exp_id",
    "audit",
    "N",
    "me_mode",
    "topology",
    "J_gap",
    "Delta_gap",
    "tau_ramp",
    "r_leak",
    "delta_J_gap",
    "J_cross_ratio",
    "W_hold_mean",
    "W_hold_std",
    "W_hold_passive",
    "W_ext_mean",
    "W_on_mean",
    "W_off_mean",
    "Q_total_mean",
    "Q_amp_mean",
    "Q_deph_mean",
    "Delta_W_net",
    "Delta_W_net_cons",
    "sigma_reduction",
    "first_law_err",
    "max_Qdot_pos",
    "step_conv_err",
    "validated",
    "notes",
    "params_json",
]


def init_experiments_r4_csv(csv_path: str) -> None:
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADER_R4)


def save_experiment_r4(csv_path: str, row_dict: dict[str, Any]) -> None:
    if row_dict.get("validated") is not True:
        raise ValueError("Refusing to write unvalidated Round 4 experiment!")
    if float(row_dict.get("first_law_err", 1.0)) >= 1e-5:
        raise ValueError(f"First-Law error {row_dict.get('first_law_err')} >= 1e-5; refusing save!")
    init_experiments_r4_csv(csv_path)
    ordered = []
    for col in CSV_HEADER_R4:
        val = row_dict.get(col, "")
        if col == "params_json" and not isinstance(val, str):
            val = json.dumps(val)
        ordered.append(val)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(ordered)


# ---------------------------------------------------------------------------
# Gap Hamiltonian Builders & Initial DFS State Preparation
# ---------------------------------------------------------------------------
def build_gap_hamiltonian(
    n_qubits: int,
    *,
    topology: str = "dimers",
    J_gap: float = 0.25,
    Delta_gap: float = 1.0,
    mode: str = "xxz",
    bond_scales: np.ndarray | list[float] | None = None,
    J_cross: float = 0.0,
    cross_Delta: float | None = None,
    norm_budget: float | None = None,
) -> qt.Qobj:
    """
    Build H_gap in standard Pauli units:
      mode='xxz':     J_gap * sum_{(i,j)} w_e (sx_i sx_j + sy_i sy_j + Delta_gap sz_i sz_j)
      mode='pure_zz': J_gap * sum_{(i,j)} w_e (sz_i sz_j)
      mode='pure_xx': J_gap * sum_{(i,j)} w_e (sx_i sx_j)

    If J_cross != 0.0 and topology == 'dimers', adds inter-dimer bridge couplings (1,2), (3,4), ...
    If norm_budget is provided, scales the UNPERTURBED nominal H_gap so ||H_nom||_op == norm_budget
    (respecting sign(J_gap)), then applies that scale to perturbed edges if provided.
    """
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    sx, sy, sz = base["sx_list"], base["sy_list"], base["sz_list"]
    id_full = base["id_full"]
    edges = build_topology_edges(topology, n_qubits=n_qubits)

    if J_gap == 0.0 and J_cross == 0.0:
        return 0 * id_full

    def _edge_term(i: int, j: int, d_val: float) -> qt.Qobj:
        if mode == "xxz":
            return sx[i] * sx[j] + sy[i] * sy[j] + float(d_val) * sz[i] * sz[j]
        if mode == "pure_zz":
            return sz[i] * sz[j]
        if mode == "pure_xx":
            return sx[i] * sx[j]
        raise ValueError(f"Unknown gap mode: {mode!r}")

    scale_norm = 1.0
    if norm_budget is not None and len(edges) > 0:
        unit_nom = sum((_edge_term(i, j, Delta_gap) for i, j in edges), start=0 * id_full)
        unit_nom = 0.5 * (unit_nom + unit_nom.dag())
        max_sv = float(np.max(np.abs(np.linalg.eigvalsh(unit_nom.full()))))
        if max_sv > 1e-12:
            sgn = 1.0 if J_gap >= 0.0 else -1.0
            scale_norm = sgn * float(norm_budget) / (max_sv * max(abs(J_gap), 1e-12))

    weights = np.ones(len(edges), dtype=float) if bond_scales is None else np.asarray(bond_scales, dtype=float)
    if len(weights) != len(edges):
        raise ValueError(f"Expected {len(edges)} bond_scales for topology={topology!r}, got {len(weights)}")

    H = 0 * id_full
    if J_gap != 0.0:
        eff_J = float(J_gap) * scale_norm
        for w, (i, j) in zip(weights, edges):
            H = H + (eff_J * float(w)) * _edge_term(i, j, Delta_gap)

    if J_cross != 0.0:
        d_c = float(Delta_gap) if cross_Delta is None else float(cross_Delta)
        bridge_edges = [(i, i + 1) for i in range(1, n_qubits - 1, 2)]
        eff_cross = float(J_cross) * scale_norm
        for i, j in bridge_edges:
            H = H + eff_cross * _edge_term(i, j, d_c)

    return 0.5 * (H + H.dag())


@lru_cache(maxsize=1)
def _load_dfs_charge_params() -> dict[str, Any]:
    r2_rows = {r["exp_id"]: r for r in load_experiments_r2(CSV_R2_PATH)}
    return json.loads(r2_rows["A_col_dfs_long_N4"]["params_json"])


def ideal_singlet_product_state(n_qubits: int) -> qt.Qobj:
    """Ideal dimer-singlet product state |S>^{otimes N/2}, lying strictly in collective DFS."""
    if n_qubits % 2 != 0:
        raise ValueError(f"Even n_qubits required for dimer singlets, got {n_qubits}")
    S = (qt.tensor(qt.basis(2, 0), qt.basis(2, 1)) - qt.tensor(qt.basis(2, 1), qt.basis(2, 0))).unit()
    psi = qt.tensor([S] * (n_qubits // 2))
    return qt.ket2dm(psi)


def compute_dimer_singlet_fidelity(rho: qt.Qobj, n_qubits: int) -> float:
    """Overlap <S^{otimes N/2}| rho |S^{otimes N/2}>."""
    if n_qubits % 2 != 0:
        return 0.0
    rho_ss = ideal_singlet_product_state(n_qubits)
    return float(np.real(qt.expect(rho_ss, rho)))


def prepare_dfs_charged_state(
    n_qubits: int,
    leak_ratio: float,
    detunings: np.ndarray | list[float],
    *,
    gamma_col_1: float = DEFAULT_GAMMA_1,
    gamma_col_phi: float = DEFAULT_GAMMA_PHI,
    use_ideal_singlet: bool = False,
    n_charge: int = 160,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> dict[str, Any]:
    """
    Build H_B_real (with detuning disorder) and prepare the charged DFS state rho_charged
    using the validated Round 2 sublattice protocol A_col_dfs_long_N4 (or ideal singlet product).
    """
    H_B_real, H_B_mat, H_B_eigvals, energy_blocks = _build_battery_hamiltonian_with_disorder(
        n_qubits, OMEGA_0, detunings
    )
    if use_ideal_singlet:
        rho_c = ideal_singlet_product_state(n_qubits)
        T_c = 0.0
    else:
        p = _load_dfs_charge_params()
        T_c = float(p["T_charge"])
        fn = make_interacting_channel_fn(
            n_qubits=n_qubits,
            model="ising_zz",
            topology="dimers",
            drive_mode="sublattice_sxy",
            dynamic_J=True,
            params=p,
        )
        sim_c = simulate_leaky_dfs_protocol(
            fn,
            T_c,
            None,
            tau_hold=0.05,
            n_qubits=n_qubits,
            charge_model="ising_zz",
            charge_topology="dimers",
            charge_drive_mode="sublattice_sxy",
            hold_mode="passive",
            gamma_col_1=gamma_col_1,
            gamma_col_phi=gamma_col_phi,
            leak_ratio=leak_ratio,
            detunings=detunings,
            n_charge=n_charge,
            n_hold=4,
            rtol=rtol,
            atol=atol,
            store_states=True,
        )
        rho_c = sim_c["states_charge"][-1]

    W_end, _, _ = compute_ergotropy(rho_c, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
    return {
        "rho_charged": rho_c,
        "H_B_real": H_B_real,
        "H_B_mat": H_B_mat,
        "H_B_eigvals": H_B_eigvals,
        "energy_blocks": energy_blocks,
        "T_charge": T_c,
        "W_end": float(W_end),
        "dark_rate_end": compute_dark_rate(rho_c, n_qubits),
        "singlet_fid_end": compute_dimer_singlet_fidelity(rho_c, n_qubits),
    }


# ---------------------------------------------------------------------------
# Smooth Ramp Envelope & Global (Secular / Unified) Master Equation
# ---------------------------------------------------------------------------
def ramp_envelope_and_deriv(t: float, tau_hold: float, tau_ramp: float) -> tuple[float, float]:
    """Smooth C^1 cosine-squared envelope f(t) and analytic derivative df/dt on [0, tau_hold]."""
    if tau_ramp <= 0.0:
        return (1.0 if 0.0 <= t <= tau_hold else 0.0), 0.0
    r = min(float(tau_ramp), 0.5 * float(tau_hold))
    if t <= 0.0 or t >= tau_hold:
        return 0.0, 0.0
    if t < r:
        ang = 0.5 * np.pi * t / r
        s = float(np.sin(ang))
        df = 0.5 * (np.pi / r) * float(np.sin(2.0 * ang))
        return s * s, df
    if t > tau_hold - r:
        u = tau_hold - t
        ang = 0.5 * np.pi * u / r
        s = float(np.sin(ang))
        df = -0.5 * (np.pi / r) * float(np.sin(2.0 * ang))
        return s * s, df
    return 1.0, 0.0


def build_global_secular_c_ops(
    H_tot: qt.Qobj,
    n_qubits: int,
    *,
    gamma_col_1: float = DEFAULT_GAMMA_1,
    gamma_col_phi: float = DEFAULT_GAMMA_PHI,
    leak_ratio: float = 0.0,
    cluster_tol: float = 0.15,
    deph_tol: float = 1e-6,
    zero_tol: float = 1e-7,
    include_z_relax: bool = False,
) -> tuple[list[qt.Qobj], list[qt.Qobj]]:
    """
    Build T=0 Global Master Equation Lindblad jump operators in the eigenbasis of H_tot = H_B + H_gap.

    - Relaxation bath operators (collective J_+ + J_- at gamma_col_1, local sx_k at r*gamma_col_1):
      Keep ONLY strictly downhill transitions (omega_{ba} = E_b - E_a > zero_tol, detailed balance at T=0)
      and secularize frequencies into clusters separated by > cluster_tol.
      If include_z_relax=True, also allows downhill secular transitions generated by z-bath operators
      (J_z / sz_k at effective low-frequency relaxation weight ~0.15 * gamma_1 as stress-test upper bound).
    - Pure dephasing bath operators (collective J_z at gamma_col_phi/2, local sz_k at r*gamma_col_phi/2):
      Projected onto the energy-conserving eigenbasis subspace |E_b - E_a| <= deph_tol.

    Returns (c_ops_amp, c_ops_deph).
    """
    base = get_base_operators(n_qubits=n_qubits, omega_0=OMEGA_0)
    sx, sz = base["sx_list"], base["sz_list"]
    J_x_full = base["J_p"] + base["J_m"]  # Note: J_x = sum (sig_+ + sig_-) = 0.5 Sx_coll? Wait:
    # Check exact correspondence with Local ME!
    # In Local ME: sqrt(gamma_1) * J_m = sqrt(gamma_1) * sum sm_k, where sx_k = sp_k + sm_k!
    # Downhill projection of sp_k + sm_k at T=0 for H_B >= 0 recovers sm_k identically!
    # Similarly J_+ + J_- = sum (sp_k + sm_k) -> downhill projection at J_gap=0 recovers J_m = sum sm_k identically!
    H_mat = 0.5 * (H_tot.full() + H_tot.full().conj().T)
    eigvals, U = np.linalg.eigh(H_mat)
    U_dag = U.conj().T
    wmat = eigvals[None, :] - eigvals[:, None]  # wmat[a, b] = E_b - E_a; |a><b| lowers by wmat[a, b]
    dims = H_tot.dims

    c_ops_amp: list[qt.Qobj] = []
    c_ops_deph: list[qt.Qobj] = []

    relax_specs: list[tuple[qt.Qobj, float]] = []
    deph_specs: list[tuple[qt.Qobj, float]] = []

    if gamma_col_1 > 0.0:
        relax_specs.append((J_x_full, float(gamma_col_1)))
    if gamma_col_phi > 0.0:
        deph_specs.append((base["J_z"], 0.5 * float(gamma_col_phi)))
        if include_z_relax:
            relax_specs.append((base["J_z"], 0.25 * float(gamma_col_1)))

    if leak_ratio > 0.0:
        r_g1 = float(leak_ratio) * float(gamma_col_1)
        r_gphi = 0.5 * float(leak_ratio) * float(gamma_col_phi)
        for k in range(n_qubits):
            if r_g1 > 0.0:
                relax_specs.append((sx[k], r_g1))
            if r_gphi > 0.0:
                deph_specs.append((sz[k], r_gphi))
                if include_z_relax:
                    relax_specs.append((sz[k], 0.25 * r_g1))

    for A_op, rate in relax_specs:
        if rate <= 0.0:
            continue
        At = U_dag @ A_op.full() @ U
        pairs = np.argwhere((wmat > zero_tol) & (np.abs(At) > 1e-12))
        if len(pairs) == 0:
            continue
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

        pref = np.sqrt(rate)
        for cl in clusters:
            M_eig = np.zeros_like(At)
            for oi_i in cl:
                a, b = int(pairs[oi_i, 0]), int(pairs[oi_i, 1])
                M_eig[a, b] = At[a, b]
            L_lab = U @ M_eig @ U_dag
            if np.linalg.norm(L_lab) > 1e-12:
                c_ops_amp.append(qt.Qobj(pref * L_lab, dims=dims))

    for A_op, rate in deph_specs:
        if rate <= 0.0:
            continue
        At = U_dag @ A_op.full() @ U
        M_eig = np.where(np.abs(wmat) <= deph_tol, At, 0.0)
        if np.linalg.norm(M_eig) > 1e-12:
            L_lab = U @ M_eig @ U_dag
            # Keep Hermitian numerically
            L_lab = 0.5 * (L_lab + L_lab.conj().T)
            c_ops_deph.append(qt.Qobj(np.sqrt(rate) * L_lab, dims=dims))

    return c_ops_amp, c_ops_deph


def _adjoint_dissipator(c_ops: list[qt.Qobj], H_mat: np.ndarray) -> np.ndarray:
    """Compute matrix representation of L^dagger(H) = sum_m (L_m^dag H L_m - 0.5 {L_m^dag L_m, H})."""
    out = np.zeros_like(H_mat, dtype=complex)
    for L_op in c_ops:
        L = L_op.full()
        Ld = L.conj().T
        LdL = Ld @ L
        out += Ld @ H_mat @ L - 0.5 * (LdL @ H_mat + H_mat @ LdL)
    return 0.5 * (out + out.conj().T)


# ---------------------------------------------------------------------------
# Core Thermodynamic Hold Simulator (Quench & Smooth Ramps, Local & Global ME)
# ---------------------------------------------------------------------------
def simulate_hold_thermo(
    rho_init: qt.Qobj,
    H_B_real: qt.Qobj,
    H_B_mat: np.ndarray,
    H_B_eigvals: np.ndarray,
    H_gap: qt.Qobj,
    *,
    tau_hold: float = 6.0,
    tau_ramp: float = 0.0,
    n_qubits: int = 4,
    gamma_col_1: float = DEFAULT_GAMMA_1,
    gamma_col_phi: float = DEFAULT_GAMMA_PHI,
    leak_ratio: float = 0.0,
    me_mode: str = "local",
    global_cluster_tol: float = 0.15,
    include_z_relax: bool = False,
    n_ramp: int = 101,
    n_flat: int = 201,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    store_states: bool = True,
) -> dict[str, Any]:
    """
    Simulate the holding phase under H(t) = H_B_real + f(t) * H_gap with exact First-Law
    and Second-Law accounting.

    me_mode options:
      - 'local': standard local + collective hybrid Lindblad operators (works for quench & smooth ramps)
      - 'global_unified': eigenbasis Global ME with cluster_tol (default 0.15)
      - 'global_full_secular': eigenbasis Global ME with cluster_tol=1e-6 (strict Bohr separation)
    """
    H_gap_h = 0.5 * (H_gap + H_gap.dag())
    H_gap_mat = H_gap_h.full()

    # Collapse operators partitioned into amplitude relaxation vs pure dephasing
    if me_mode == "local":
        c_ops_amp: list[qt.Qobj] = []
        c_ops_deph: list[qt.Qobj] = []
        if gamma_col_1 > 0.0:
            c_ops_amp.extend(get_hybrid_collapse_operators(gamma_col_1, 0.0, leak_ratio, n_qubits=n_qubits))
        if gamma_col_phi > 0.0:
            c_ops_deph.extend(get_hybrid_collapse_operators(0.0, gamma_col_phi, leak_ratio, n_qubits=n_qubits))
    elif me_mode in ("global_unified", "global_full_secular"):
        if tau_ramp > 0.0:
            raise ValueError("Global Secular ME is defined cleanly for static hold Hamiltonian (tau_ramp=0.0).")
        ctol = 1e-6 if me_mode == "global_full_secular" else float(global_cluster_tol)
        c_ops_amp, c_ops_deph = build_global_secular_c_ops(
            H_B_real + H_gap_h,
            n_qubits=n_qubits,
            gamma_col_1=gamma_col_1,
            gamma_col_phi=gamma_col_phi,
            leak_ratio=leak_ratio,
            cluster_tol=ctol,
            deph_tol=1e-6,
            include_z_relax=include_z_relax,
        )
    else:
        raise ValueError(f"Unknown me_mode: {me_mode!r}")

    c_ops = c_ops_amp + c_ops_deph
    opts = {"atol": atol, "rtol": rtol, "nsteps": 25000, "store_states": True}

    # Precompute adjoint dissipators L^dag(H_B) and L^dag(H_gap) once
    L_amp_HB = _adjoint_dissipator(c_ops_amp, H_B_mat)
    L_amp_Hg = _adjoint_dissipator(c_ops_amp, H_gap_mat)
    L_deph_HB = _adjoint_dissipator(c_ops_deph, H_B_mat)
    L_deph_Hg = _adjoint_dissipator(c_ops_deph, H_gap_mat)

    def _eval_segment_fluxes(t_seg: np.ndarray, st_seg: list[qt.Qobj], f_arr: np.ndarray, df_arr: np.ndarray):
        w_dot = np.empty(len(t_seg), dtype=float)
        q_amp_dot = np.empty(len(t_seg), dtype=float)
        q_deph_dot = np.empty(len(t_seg), dtype=float)
        for k, st in enumerate(st_seg):
            M = st.full()
            fk = float(f_arr[k])
            dfk = float(df_arr[k])
            w_dot[k] = dfk * float(np.real(np.einsum("ij,ji->", M, H_gap_mat)))
            qa = float(np.real(np.einsum("ij,ji->", M, L_amp_HB + fk * L_amp_Hg)))
            qd = float(np.real(np.einsum("ij,ji->", M, L_deph_HB + fk * L_deph_Hg)))
            q_amp_dot[k] = qa
            q_deph_dot[k] = qd
        q_dot = q_amp_dot + q_deph_dot
        w_int = float(simpson(w_dot, x=t_seg)) if np.max(np.abs(df_arr)) > 0.0 else 0.0
        qa_int = float(simpson(q_amp_dot, x=t_seg))
        qd_int = float(simpson(q_deph_dot, x=t_seg))
        q_int = qa_int + qd_int
        max_pos = float(max(0.0, float(np.max(q_dot))))
        return w_int, q_int, qa_int, qd_int, max_pos

    all_states: list[qt.Qobj] = []
    if tau_ramp <= 0.0:
        # Instantaneous quench at t=0^+ and t=tau_hold^-
        t_seg = np.linspace(0.0, float(tau_hold), int(n_flat))
        res = qt.mesolve(H_B_real + H_gap_h, rho_init, t_seg, c_ops=c_ops, options=opts)
        states_seg = res.states
        all_states = list(states_seg)
        rho_end = states_seg[-1]

        M_start = rho_init.full()
        M_end = rho_end.full()
        W_on = float(np.real(np.einsum("ij,ji->", M_start, H_gap_mat)))
        W_off = float(-np.real(np.einsum("ij,ji->", M_end, H_gap_mat)))
        W_ext = W_on + W_off

        f_arr = np.ones_like(t_seg)
        df_arr = np.zeros_like(t_seg)
        _, Q_total, Q_amp, Q_deph, max_Qdot_pos = _eval_segment_fluxes(t_seg, states_seg, f_arr, df_arr)
    else:
        r = min(float(tau_ramp), 0.49 * float(tau_hold))
        t1 = np.linspace(0.0, r, int(n_ramp))
        t2 = np.linspace(r, float(tau_hold) - r, int(n_flat))
        t3 = np.linspace(float(tau_hold) - r, float(tau_hold), int(n_ramp))

        def f1_cb(t_val: float) -> float:
            ang = 0.5 * np.pi * float(t_val) / r
            s = float(np.sin(ang))
            return s * s

        def f3_cb(t_val: float) -> float:
            u = float(tau_hold) - float(t_val)
            ang = 0.5 * np.pi * max(0.0, u) / r
            s = float(np.sin(ang))
            return s * s

        res1 = qt.mesolve([H_B_real, [H_gap_h, f1_cb]], rho_init, t1, c_ops=c_ops, options=opts)
        res2 = qt.mesolve(H_B_real + H_gap_h, res1.states[-1], t2, c_ops=c_ops, options=opts)
        res3 = qt.mesolve([H_B_real, [H_gap_h, f3_cb]], res2.states[-1], t3, c_ops=c_ops, options=opts)

        f1_arr = np.sin(0.5 * np.pi * t1 / r) ** 2
        df1_arr = 0.5 * (np.pi / r) * np.sin(np.pi * t1 / r)

        f2_arr = np.ones_like(t2)
        df2_arr = np.zeros_like(t2)

        u3 = float(tau_hold) - t3
        f3_arr = np.sin(0.5 * np.pi * u3 / r) ** 2
        df3_arr = -0.5 * (np.pi / r) * np.sin(np.pi * u3 / r)

        w1, q1, qa1, qd1, mp1 = _eval_segment_fluxes(t1, res1.states, f1_arr, df1_arr)
        w2, q2, qa2, qd2, mp2 = _eval_segment_fluxes(t2, res2.states, f2_arr, df2_arr)
        w3, q3, qa3, qd3, mp3 = _eval_segment_fluxes(t3, res3.states, f3_arr, df3_arr)

        W_on = w1
        W_off = w3
        W_ext = w1 + w2 + w3
        Q_total = q1 + q2 + q3
        Q_amp = qa1 + qa2 + qa3
        Q_deph = qd1 + qd2 + qd3
        max_Qdot_pos = max(mp1, mp2, mp3)

        all_states = list(res1.states) + list(res2.states[1:]) + list(res3.states[1:])
        rho_end = res3.states[-1]

    W_start, E_start, _ = compute_ergotropy(rho_init, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
    W_hold, E_hold, _ = compute_ergotropy(rho_end, H_B_mat=H_B_mat, H_B_eigvals=H_B_eigvals)
    Delta_E_total = float(E_hold - E_start)
    first_law_err = float(abs(Delta_E_total - (W_ext + Q_total)))

    metrics = {
        "W_start": float(W_start),
        "W_hold": float(W_hold),
        "E_start": float(E_start),
        "E_hold": float(E_hold),
        "Delta_E_total": Delta_E_total,
        "W_ext": float(W_ext),
        "W_on": float(W_on),
        "W_off": float(W_off),
        "Q_total": float(Q_total),
        "Q_amp": float(Q_amp),
        "Q_deph": float(Q_deph),
        "first_law_err": first_law_err,
        "max_Qdot_pos": float(max_Qdot_pos),
        "dark_rate_hold": compute_dark_rate(rho_end, n_qubits),
        "singlet_fid_hold": compute_dimer_singlet_fidelity(rho_end, n_qubits),
    }
    config = {
        "n_qubits": int(n_qubits),
        "tau_hold": float(tau_hold),
        "tau_ramp": float(tau_ramp),
        "gamma_col_1": float(gamma_col_1),
        "gamma_col_phi": float(gamma_col_phi),
        "leak_ratio": float(leak_ratio),
        "me_mode": me_mode,
        "global_cluster_tol": float(global_cluster_tol),
        "include_z_relax": bool(include_z_relax),
        "n_ramp": int(n_ramp),
        "n_flat": int(n_flat),
        "rtol": float(rtol),
        "atol": float(atol),
    }
    return {
        "metrics": metrics,
        "config": config,
        "states": all_states if store_states else [],
        "rho_init": rho_init,
        "rho_end": rho_end,
        "H_B_real": H_B_real,
        "H_B_mat": H_B_mat,
        "H_B_eigvals": H_B_eigvals,
        "H_gap": H_gap_h,
    }
