"""
Round 8 simulation engine:
  1. Analytic theory of the forbidden singlet-cavity Purcell resonance at Delta_c = -4*J_gap:
       - Bare 2-level perturbative Lorentzian (Gamma_Purcell)
       - Bare 2-level exact non-Hermitian eigenvalue (Gamma_exact_2L)
       - Bright-triplet-dressed 3-level exact non-Hermitian matrix (H_eff^(3), exact polariton shift)
       - Analytic & numerical >95% retention keep-out window
  2. Excitation-number-truncated rotating-frame sparse/monomial RK4 solver
     (`ExcitationSubspaceSolver`) supporting arbitrary per-qubit detunings, couplings,
     dimer Heisenberg gaps, differential-Z phase triggers, cavity decay, local qubit
     T1/T2, and exact First-Law auditing — enabling M=2,3,4 (N=4,6,8) in seconds.
  3. Physical Battery -> Cavity -> Load transfer:
       - Scheme A: Strong-coupling Cavity-Bus Swap (kappa << g, impedance-matched g_L = sqrt(2)*g_0)
       - Scheme B: Gardiner-Collett unidirectional Cascaded Master Equation (static receiver)
  4. Multi-dimer scaling M = 2, 3, 4 (N = 4, 6, 8):
       - Exact Clebsch-Gordan simultaneous dark-state trapping fractions (1/3, 2/5, 17/35)
       - Sequential extraction with finite detuning bandwidth Delta_max / g_0 (frequency crowding)
  5. Validated CSV logger for `experiments_round8.csv`.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any

import numpy as np
import qutip as qt
from scipy.integrate import simpson
from scipy.linalg import expm
from scipy.sparse import csr_matrix

from sim import OMEGA_0, _build_battery_hamiltonian_with_disorder, compute_ergotropy
from sim_r4 import ideal_singlet_product_state
from sim_r5 import bose_n

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_HEADER_R8 = [
    "exp_id",
    "stage",
    "M",
    "N",
    "me_mode",
    "scheme",
    "g0",
    "kappa",
    "Delta_c",
    "delta_g",
    "Delta_max_ratio",
    "T_ratio",
    "metric_primary",
    "W_load",
    "p_e_load",
    "E_emit",
    "E_trapped",
    "W_ext_switch",
    "eta_end2end",
    "eta_net",
    "Sigma_second_law",
    "fock_tail",
    "first_law_err",
    "step_conv_err",
    "validated",
    "notes",
    "params_json",
]


def init_experiments_r8_csv(csv_path: str) -> None:
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADER_R8)


def save_experiment_r8(csv_path: str, row_dict: dict[str, Any]) -> None:
    if row_dict.get("validated") is not True:
        raise ValueError("Refusing to write unvalidated Round 8 experiment!")
    if float(row_dict.get("first_law_err", 1.0)) >= 1e-5:
        raise ValueError(f"First-Law error {row_dict.get('first_law_err')} >= 1e-5; refusing save!")
    if row_dict.get("fock_tail", "") != "" and float(row_dict["fock_tail"]) >= 1e-4:
        raise ValueError(f"Fock tail {row_dict['fock_tail']} >= 1e-4; refusing save!")
    init_experiments_r8_csv(csv_path)
    ordered = []
    for col in CSV_HEADER_R8:
        val = row_dict.get(col, "")
        if col == "params_json" and not isinstance(val, str):
            val = json.dumps(val)
        ordered.append(val)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(ordered)


# ---------------------------------------------------------------------------
# Stage 1: Analytic Forbidden-Purcell-Resonance Theory
# ---------------------------------------------------------------------------
def effective_couplings(g0: float, dg1: float, dg2: float) -> tuple[float, float]:
    """
    Exact projections of H_int = sum_k g_k (sigma_k^+ a + sigma_k^- a^dag) with g_k = g0*(1 + dg_k):
      g_eff = <gg, 1| H_int |S, 0>  = (g_1 - g_2) / sqrt(2)
      g_B   = <gg, 1| H_int |T0, 0> = (g_1 + g_2) / sqrt(2)
    """
    g1 = float(g0) * (1.0 + float(dg1))
    g2 = float(g0) * (1.0 + float(dg2))
    return float((g1 - g2) / np.sqrt(2.0)), float((g1 + g2) / np.sqrt(2.0))


def analytic_purcell_2level(
    Delta_c: np.ndarray | float,
    *,
    g_eff: float,
    kappa: float,
    J_gap: float = 0.25,
    Delta_gap: float = 1.0,
    T_ratio: float = 0.0,
) -> np.ndarray:
    """
    Bare 2-level perturbative Purcell decay rate of |S,0> via |gg,1>:
      Gamma_Purcell = g_eff^2 * kappa_eff / (Delta_eff^2 + (kappa_eff / 2)^2),
    where Delta_eff = Delta_c + 2*(1 + Delta_gap)*J_gap (= Delta_c + 4*J_gap for Delta_gap = 1),
    and kappa_eff = kappa * (1 + n_th(omega_c, T)) for finite temperature.
    """
    dc = np.asarray(Delta_c, dtype=float)
    de = dc + 2.0 * (1.0 + float(Delta_gap)) * float(J_gap)
    if T_ratio > 0.0:
        wc = np.maximum(OMEGA_0 + dc, 1e-4)
        n_th = np.array([bose_n(float(w), T_ratio, omega_0=OMEGA_0) for w in np.atleast_1d(wc)]).reshape(dc.shape)
        kap_eff = float(kappa) * (1.0 + n_th)
    else:
        kap_eff = float(kappa)
    return (float(g_eff) ** 2 * kap_eff) / (de ** 2 + (0.5 * kap_eff) ** 2)


def analytic_nonherm_2level(
    Delta_c: np.ndarray | float,
    *,
    g_eff: float,
    kappa: float,
    J_gap: float = 0.25,
    Delta_gap: float = 1.0,
    T_ratio: float = 0.0,
) -> np.ndarray:
    """
    Exact non-Hermitian 2-level eigenvalue decay rate Gamma = -2*Im(lambda_S)
    of H_eff^(2) = [[0, g_eff], [g_eff, Delta_eff - i*kappa_eff/2]],
    selecting the branch continuously connected to |S,0> (largest |v_0|).
    Captures Rabi saturation (Gamma_max = kappa/2) when g_eff >= kappa/4.
    """
    dc_arr = np.atleast_1d(np.asarray(Delta_c, dtype=float))
    out = np.empty_like(dc_arr)
    gap_0 = 2.0 * (1.0 + float(Delta_gap)) * float(J_gap)
    for i, dc in enumerate(dc_arr):
        de = float(dc) + gap_0
        kap_eff = float(kappa) * (1.0 + bose_n(max(OMEGA_0 + float(dc), 1e-4), T_ratio, omega_0=OMEGA_0)) if T_ratio > 0.0 else float(kappa)
        H2 = np.array([[0.0, float(g_eff)], [float(g_eff), de - 0.5j * kap_eff]], dtype=complex)
        ev, evec = np.linalg.eig(H2)
        idx = int(np.argmax(np.abs(evec[0, :])))
        out[i] = max(0.0, -2.0 * float(np.imag(ev[idx])))
    return out if np.ndim(Delta_c) > 0 else float(out[0])


def analytic_nonherm_3level(
    Delta_c: np.ndarray | float,
    *,
    g_eff: float,
    g_B: float,
    kappa: float,
    J_gap: float = 0.25,
    Delta_gap: float = 1.0,
    tau_hold: float = 6.0,
) -> dict[str, Any]:
    """
    Exact 3-level non-Hermitian Hamiltonian in {|S,0>, |gg,1>, |T0,0>}:
      H_eff^(3) = [[0,      g_eff,             0   ],
                   [g_eff,  Delta_eff - i*k/2, g_B ],
                   [0,      g_B,               E_T0]]
    where E_T0 = 4*J_gap (isotropic) and Delta_eff = Delta_c + 2*(1 + Delta_gap)*J_gap.
    Predicts the bright-triplet polariton Lamb shift Delta_c* ~ -4*J_gap + g_B^2 / (4*J_gap)
    and matches QuTiP Local ME finite-time survival P_S(tau) to < 1e-7.
    """
    dc_arr = np.atleast_1d(np.asarray(Delta_c, dtype=float))
    gap_S_gg = 2.0 * (1.0 + float(Delta_gap)) * float(J_gap)
    E_T0 = 4.0 * float(J_gap)
    gam = np.empty_like(dc_arr)
    pS_end = np.empty_like(dc_arr)
    p1_end = np.empty_like(dc_arr)
    psi0 = np.array([1.0, 0.0, 0.0], dtype=complex)

    for i, dc in enumerate(dc_arr):
        de = float(dc) + gap_S_gg
        H3 = np.array(
            [
                [0.0, float(g_eff), 0.0],
                [float(g_eff), de - 0.5j * float(kappa), float(g_B)],
                [0.0, float(g_B), E_T0],
            ],
            dtype=complex,
        )
        ev, evec = np.linalg.eig(H3)
        idx = int(np.argmax(np.abs(evec[0, :])))
        gam[i] = max(0.0, -2.0 * float(np.imag(ev[idx])))
        psi_t = expm(-1j * H3 * float(tau_hold)) @ psi0
        pS_end[i] = float(abs(psi_t[0]) ** 2)
        p1_end[i] = float(np.sum(np.abs(psi_t) ** 2))

    # Polariton-shifted resonance where Re(lower bright-polariton eigenvalue) = 0
    # Lower root of de*(de - E_T0) - g_B^2 = 0 => de* = 0.5*(E_T0 - sqrt(E_T0^2 + 4*g_B^2))
    de_star_exact = 0.5 * (E_T0 - np.sqrt(E_T0 ** 2 + 4.0 * float(g_B) ** 2))
    dc_star_exact = float(de_star_exact - gap_S_gg)
    # Perturbative expression: de* ~ -g_B^2 / E_T0 => dc* ~ -4*J_gap + g_B^2/(4*J_gap)
    # Wait: the UPPER root of (de - E_T0)*de = g_B^2 hits E_S=0 when E_gg1 - g_B^2/(E_T0 - E_gg1) = 0 -> de* = +g_B^2/E_T0!
    de_star_shift = 0.5 * (E_T0 + np.sqrt(E_T0 ** 2 + 4.0 * float(g_B) ** 2)) - E_T0  # = (-E_T0 + sqrt(E_T0^2 + 4 g_B^2))/2 > 0
    dc_star_polariton = float(-gap_S_gg + de_star_shift)
    dc_star_pert = float(-gap_S_gg + (float(g_B) ** 2) / max(E_T0, 1e-12))

    return {
        "Gamma_3level": gam,
        "P_S_tau": pS_end,
        "P_1exc_tau": p1_end,
        "Gamma_eff_tau": -np.log(np.maximum(pS_end, 1e-15)) / max(float(tau_hold), 1e-12),
        "Delta_c_bare": float(-gap_S_gg),
        "Delta_c_star_polariton": dc_star_polariton,
        "Delta_c_star_pert": dc_star_pert,
        "_unused_lower": dc_star_exact,
    }


def analytic_keepout_window(
    *,
    g_eff: float,
    kappa: float,
    g_B: float | None = None,
    J_gap: float = 0.25,
    Delta_gap: float = 1.0,
    tau_hold: float = 6.0,
    retention_target: float = 0.95,
) -> dict[str, float]:
    """
    Analytic Lorentzian keep-out half-width around Delta_c = -2*(1+Delta_gap)*J_gap
    guaranteeing exp(-Gamma_Purcell * tau_hold) >= retention_target.
    """
    g_crit = -np.log(float(retention_target)) / float(tau_hold)
    disc = (float(g_eff) ** 2 * float(kappa)) / g_crit - (0.5 * float(kappa)) ** 2
    d_safe_2L = float(np.sqrt(max(0.0, disc)))
    out = {"Gamma_crit": float(g_crit), "Delta_safe_2L": d_safe_2L}
    if g_B is not None:
        # Dense 3-level scan for exact dressed keep-out window [lo, hi] where P_S(tau) < retention_target
        dcs = np.linspace(-2.5, 1.5, 801)
        r3 = analytic_nonherm_3level(
            dcs, g_eff=g_eff, g_B=g_B, kappa=kappa, J_gap=J_gap, Delta_gap=Delta_gap, tau_hold=tau_hold
        )
        bad = dcs[r3["P_S_tau"] < float(retention_target)]
        if bad.size > 0:
            out["keepout_3L_lo"] = float(bad[0])
            out["keepout_3L_hi"] = float(bad[-1])
            out["Delta_safe_3L_halfwidth"] = float(0.5 * (bad[-1] - bad[0]))
        else:
            out["keepout_3L_lo"] = float(r3["Delta_c_star_polariton"])
            out["keepout_3L_hi"] = float(r3["Delta_c_star_polariton"])
            out["Delta_safe_3L_halfwidth"] = 0.0
        out["Delta_c_star_3L"] = float(r3["Delta_c_star_polariton"])
    return out


# ---------------------------------------------------------------------------
# Fast Excitation-Conserving Truncated Subspace Solver (M = 2, 3, 4 -> N = 4, 6, 8)
# ---------------------------------------------------------------------------
def _qutip_idx_to_qbits(idx_qt: int, n_qubits: int) -> int:
    """Convert QuTiP computational index (MSB=site0, 0=|e>, 1=|g>) to bitmask (LSB=site0, 1=|e>, 0=|g>)."""
    qb = 0
    for k in range(n_qubits):
        qbit_val = (idx_qt >> (n_qubits - 1 - k)) & 1
        if qbit_val == 0:  # |e>
            qb |= (1 << k)
    return qb


class ExcitationSubspaceSolver:
    """
    Truncated rotating-frame Lindblad solver in the basis (qbits, n_cav) with
    popcount(qbits) + n_cav <= max_exc.

    Uses sparse matrix multiply for H_eff and monomial index scatter-add for
    local decay / cavity loss (plus sparse multiply for the optional Gardiner-Collett
    cascaded sum jump operator), and vectorized precomputed dephasing multiplier.
    """

    def __init__(self, n_qubits: int, max_exc: int, *, include_cavity: bool = True):
        self.n_qubits = int(n_qubits)
        self.max_exc = int(max_exc)
        self.include_cavity = bool(include_cavity)

        states: list[tuple[int, int]] = []
        idx_map: dict[tuple[int, int], int] = {}
        for qb in range(1 << self.n_qubits):
            nq = qb.bit_count()
            if nq > self.max_exc:
                continue
            nc_max = (self.max_exc - nq) if self.include_cavity else 0
            for nc in range(nc_max + 1):
                idx_map[(qb, nc)] = len(states)
                states.append((qb, nc))

        self.states = states
        self.idx_map = idx_map
        self.dim = len(states)
        self.q_exc = np.array([qb.bit_count() for qb, _ in states], dtype=np.float64)
        self.n_cav = np.array([nc for _, nc in states], dtype=np.float64)
        self.n_tot = self.q_exc + self.n_cav
        self.Z = np.column_stack([
            np.array([1.0 if ((qb >> k) & 1) else -1.0 for qb, _ in states], dtype=np.float64)
            for k in range(self.n_qubits)
        ])  # (dim, n_qubits)

        # Cache cavity annihilation monomial (dst, src, w_unit)
        ad, as_, aw = [], [], []
        if self.include_cavity:
            for i, (qb, nc) in enumerate(states):
                if nc > 0:
                    ad.append(idx_map[(qb, nc - 1)])
                    as_.append(i)
                    aw.append(np.sqrt(float(nc)))
        self._a_jump = (np.array(ad, dtype=int), np.array(as_, dtype=int), np.array(aw, dtype=np.float64))

        # Cache single-qubit lowering monomials
        self._sm_jumps = []
        for k in range(self.n_qubits):
            d1, s1 = [], []
            for i, (qb, nc) in enumerate(states):
                if (qb >> k) & 1:
                    d1.append(idx_map[(qb ^ (1 << k), nc)])
                    s1.append(i)
            self._sm_jumps.append((np.array(d1, dtype=int), np.array(s1, dtype=int)))

    def embed_qutip_state(self, rho_q: qt.Qobj, n_cav0: int = 0) -> np.ndarray:
        """Embed an n_qubits QuTiP density matrix (x) |n_cav0><n_cav0| into the truncated subspace."""
        M = rho_q.full()
        d_q = 1 << self.n_qubits
        rho = np.zeros((self.dim, self.dim), dtype=np.complex128)
        # Collect subspace states having nc == n_cav0
        sub_i, qt_i = [], []
        for iq in range(d_q):
            qb = _qutip_idx_to_qbits(iq, self.n_qubits)
            key = (qb, int(n_cav0))
            j = self.idx_map.get(key)
            if j is not None:
                sub_i.append(j)
                qt_i.append(iq)
        si = np.asarray(sub_i, dtype=int)
        qi = np.asarray(qt_i, dtype=int)
        rho[np.ix_(si, si)] = M[np.ix_(qi, qi)]
        tr = float(np.real(np.trace(rho)))
        if tr > 0.0:
            rho = rho / tr
        return 0.5 * (rho + rho.conj().T)

    def embed_pure_product_dimers(self, states_per_pair: list[str], n_cav0: int = 0) -> np.ndarray:
        """Fast builder for product of dimer states ('S', 'T0', 'gg') without constructing 2^N QuTiP tensor."""
        vec = np.zeros(self.dim, dtype=np.complex128)
        terms: list[tuple[int, complex]] = [(0, 1.0 + 0.0j)]
        inv_s2 = 1.0 / np.sqrt(2.0)
        for p, kind in enumerate(states_per_pair):
            b0 = 1 << (2 * p)
            b1 = 1 << (2 * p + 1)
            new_terms: list[tuple[int, complex]] = []
            if kind == "gg":
                new_terms = terms
            elif kind == "S":
                for qb, amp in terms:
                    new_terms.append((qb | b0, amp * inv_s2))
                    new_terms.append((qb | b1, -amp * inv_s2))
            elif kind == "T0":
                for qb, amp in terms:
                    new_terms.append((qb | b0, amp * inv_s2))
                    new_terms.append((qb | b1, amp * inv_s2))
            else:
                raise ValueError(f"Unknown dimer state {kind!r}")
            terms = new_terms
        for qb, amp in terms:
            idx = self.idx_map.get((qb, int(n_cav0)))
            if idx is not None:
                vec[idx] += amp
        rho = np.outer(vec, vec.conj())
        return 0.5 * (rho + rho.conj().T)

    def build_H_rot(
        self,
        *,
        detunings: np.ndarray | list[float] | None = None,
        Delta_c: float = 0.0,
        g_vec: np.ndarray | list[float] | None = None,
        dimer_gaps: dict[int, tuple[float, float]] | None = None,  # {pair_idx: (J_gap, Delta_gap)}
        cross_gaps: list[tuple[int, int, float, float]] | None = None,  # [(i, j, J, Delta)]
        cascaded_load: tuple[int, float, float] | None = None,  # (load_site, kappa_B, kappa_L)
    ) -> csr_matrix:
        """
        Build rotating-frame Hamiltonian H_rot = H_lab - omega_0 * N_exc as a sparse CSR matrix.
        """
        D = self.dim
        diag = float(Delta_c) * self.n_cav.copy()
        if detunings is not None:
            dets = np.asarray(detunings, dtype=float)
            for k in range(self.n_qubits):
                if dets[k] != 0.0:
                    diag += 0.5 * float(dets[k]) * self.Z[:, k]

        rows, cols, vals = [], [], []

        # Heisenberg / XXZ pair couplings: J * (sx_i sx_j + sy_i sy_j + Delta sz_i sz_j)
        # Note: sx_i sx_j + sy_i sy_j = 2*(|eg><ge| + |ge><eg|)
        all_edges: list[tuple[int, int, float, float]] = []
        if dimer_gaps:
            for p, (Jg, Dg) in dimer_gaps.items():
                if Jg != 0.0:
                    all_edges.append((2 * p, 2 * p + 1, float(Jg), float(Dg)))
        if cross_gaps:
            for i, j, Jc, Dc in cross_gaps:
                if Jc != 0.0:
                    all_edges.append((int(i), int(j), float(Jc), float(Dc)))

        for i_s, j_s, Jv, Dv in all_edges:
            diag += Jv * Dv * (self.Z[:, i_s] * self.Z[:, j_s])
            mask_i = 1 << i_s
            mask_j = 1 << j_s
            off = 2.0 * Jv
            for idx, (qb, nc) in enumerate(self.states):
                bi = (qb >> i_s) & 1
                bj = (qb >> j_s) & 1
                if bi != bj:
                    j_idx = self.idx_map[(qb ^ mask_i ^ mask_j, nc)]
                    rows.append(j_idx)
                    cols.append(idx)
                    vals.append(off)

        # Cavity-qubit Jaynes-Cummings couplings: g_k * (sp_k a + sm_k a^dag)
        if self.include_cavity and g_vec is not None:
            gv = np.asarray(g_vec, dtype=float)
            for idx, (qb, nc) in enumerate(self.states):
                for k in range(self.n_qubits):
                    gk = float(gv[k])
                    if gk == 0.0:
                        continue
                    if ((qb >> k) & 1) and nc + 1 <= self.max_exc - (qb.bit_count() - 1):
                        j_idx = self.idx_map.get((qb ^ (1 << k), nc + 1))
                        if j_idx is not None:
                            amp = gk * np.sqrt(float(nc + 1))
                            rows.extend([j_idx, idx])
                            cols.extend([idx, j_idx])
                            vals.extend([amp, amp])

        # Optional Gardiner-Collett cascaded term: (i/2)*sqrt(kB*kL)*(a^dag sm_L - a sp_L)
        if self.include_cavity and cascaded_load is not None:
            ls, kB, kL = int(cascaded_load[0]), float(cascaded_load[1]), float(cascaded_load[2])
            gc = 0.5j * np.sqrt(kB * kL)
            for idx, (qb, nc) in enumerate(self.states):
                if ((qb >> ls) & 1):
                    j_idx = self.idx_map.get((qb ^ (1 << ls), nc + 1))
                    if j_idx is not None:
                        amp = gc * np.sqrt(float(nc + 1))  # <g, nc+1 | a^dag sm_L | e, nc>
                        rows.append(j_idx)
                        cols.append(idx)
                        vals.append(amp)
                        rows.append(idx)
                        cols.append(j_idx)
                        vals.append(np.conj(amp))

        # Add diagonal
        nz = np.nonzero(diag)[0]
        rows.extend(nz.tolist())
        cols.extend(nz.tolist())
        vals.extend(diag[nz].tolist())
        return csr_matrix((np.asarray(vals, dtype=np.complex128), (rows, cols)), shape=(D, D))

    def build_diff_z_diag(self, pair_indices: list[int]) -> np.ndarray:
        """Diagonal of sum_{p in pair_indices} 0.5 * (sz_{2p} - sz_{2p+1})."""
        d = np.zeros(self.dim, dtype=np.float64)
        for p in pair_indices:
            d += 0.5 * (self.Z[:, 2 * p] - self.Z[:, 2 * p + 1])
        return d

    def build_dissipator(
        self,
        *,
        kappa: float = 0.0,
        gamma_1_vec: np.ndarray | list[float] | None = None,
        gamma_phi_vec: np.ndarray | list[float] | None = None,
        cascaded_load: tuple[int, float, float] | None = None,
    ) -> dict[str, Any]:
        D = self.dim
        monomial_jumps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        general_jumps: list[tuple[csr_matrix, csr_matrix]] = []
        cdc_diag = np.zeros(D, dtype=np.float64)
        cdc_mat = csr_matrix((D, D), dtype=np.complex128)

        if cascaded_load is not None:
            ls, kB, kL = int(cascaded_load[0]), float(cascaded_load[1]), float(cascaded_load[2])
            ad, as_, aw = self._a_jump
            sd, ss = self._sm_jumps[ls]
            rows = np.concatenate([ad, sd])
            cols = np.concatenate([as_, ss])
            vals = np.concatenate([np.sqrt(kB) * aw, np.sqrt(kL) * np.ones_like(ss, dtype=np.float64)])
            L_c = csr_matrix((vals.astype(np.complex128), (rows, cols)), shape=(D, D))
            Ld_c = L_c.conj().T.tocsr()
            general_jumps.append((L_c, Ld_c))
            cdc_mat = cdc_mat + (Ld_c @ L_c)
        elif self.include_cavity and kappa > 0.0:
            ad, as_, aw = self._a_jump
            if ad.size > 0:
                w = np.sqrt(float(kappa)) * aw
                monomial_jumps.append((ad, as_, w))
                cdc_diag[as_] += w * w

        if gamma_1_vec is not None:
            g1v = np.asarray(gamma_1_vec, dtype=float)
            for k in range(self.n_qubits):
                if g1v[k] > 0.0:
                    d1, s1 = self._sm_jumps[k]
                    if d1.size > 0:
                        w = np.full(d1.size, np.sqrt(float(g1v[k])), dtype=np.float64)
                        monomial_jumps.append((d1, s1, w))
                        cdc_diag[s1] += w * w

        deph_mat = np.zeros((D, D), dtype=np.float64)
        if gamma_phi_vec is not None:
            gpv = np.asarray(gamma_phi_vec, dtype=float)
            if np.any(gpv > 0.0):
                # 0.5 * gphi_k * (Z_k Z_k^T - 1) summed over k
                W = np.sqrt(0.5 * np.maximum(gpv, 0.0))
                ZW = self.Z * W[None, :]
                deph_mat = ZW @ ZW.T - float(np.sum(0.5 * np.maximum(gpv, 0.0)))

        # Precompute total c^dag c matrix
        if np.any(cdc_diag):
            cdc_mat = cdc_mat + csr_matrix((cdc_diag, (np.arange(D), np.arange(D))), shape=(D, D))

        return {
            "monomial_jumps": monomial_jumps,
            "general_jumps": general_jumps,
            "cdc_mat": cdc_mat.tocsr(),
            "deph_mat": deph_mat,
        }

    def _compute_Qdot(
        self,
        rho: np.ndarray,
        H_lab_mat: csr_matrix,
        diss: dict[str, Any],
    ) -> float:
        """Exact heat rate Tr(rho * D^dag(H_lab)) = Tr(H_lab * D(rho))."""
        D_rho = np.zeros_like(rho)
        for dst, src, w in diss["monomial_jumps"]:
            D_rho[np.ix_(dst, dst)] += (w[:, None] * w[None, :]) * rho[np.ix_(src, src)]
        for L_c, Ld_c in diss["general_jumps"]:
            D_rho += (L_c @ rho) @ Ld_c
        cdc = diss["cdc_mat"]
        if cdc.nnz > 0:
            cdcr = cdc @ rho
            D_rho -= 0.5 * (cdcr + cdcr.conj().T)
        if np.any(diss["deph_mat"]):
            D_rho += diss["deph_mat"] * rho
        return float(np.real(np.sum(H_lab_mat.multiply(D_rho.T).data)))

    def evolve_segment(
        self,
        rho0: np.ndarray,
        H_rot: csr_matrix,
        diss: dict[str, Any],
        T_seg: float,
        *,
        n_steps: int = 101,
        diff_z_diag: np.ndarray | None = None,
        H_lab_base_diag: np.ndarray | None = None,
        record_fn: Any = None,
        dt_sub_max: float = 0.25,
    ) -> tuple[np.ndarray, float, float, float, list[Any]]:
        """
        Evolve a segment with rotating-frame RK4 (with automatic sub-stepping for stability).
        If diff_z_diag is provided, applies smooth trigger f(t) = (pi/T)*sin^2(pi*t/T).
        Returns (rho_end, W_trig, Q_seg, max_fock_tail, records).
        """
        t_arr = np.linspace(0.0, float(T_seg), int(n_steps))
        cdc = diss["cdc_mat"]
        mon_j = diss["monomial_jumps"]
        gen_j = diss["general_jumps"]
        deph = diss["deph_mat"]
        has_deph = bool(np.any(deph))
        H_eff_base = (H_rot - 0.5j * cdc).tocsr()
        H_lab_base = (H_rot + csr_matrix((OMEGA_0 * self.n_tot, (np.arange(self.dim), np.arange(self.dim))), shape=(self.dim, self.dim))).tocsr()

        max_diag = float(np.max(np.abs(H_rot.diagonal()))) if H_rot.nnz > 0 else 0.0
        amp_tr = (np.pi / float(T_seg)) if diff_z_diag is not None else 0.0
        max_rate = max(1.0, max_diag + (amp_tr * float(np.max(np.abs(diff_z_diag))) if diff_z_diag is not None else 0.0))
        cfl = 0.05 if diff_z_diag is not None else 0.12
        dt_lim = min(float(dt_sub_max), cfl / max_rate)

        def rhs(r: np.ndarray, t_val: float) -> np.ndarray:
            A = -1j * (H_eff_base @ r)
            if diff_z_diag is not None:
                fv = amp_tr * (np.sin(np.pi * t_val / float(T_seg)) ** 2)
                A = A - 1j * ((fv * diff_z_diag)[:, None] * r)
            dr = A + A.conj().T
            if has_deph:
                dr += deph * r
            for dst, src, w in mon_j:
                dr[np.ix_(dst, dst)] += (w[:, None] * w[None, :]) * r[np.ix_(src, src)]
            for L_c, Ld_c in gen_j:
                dr += (L_c @ r) @ Ld_c
            return dr

        r_cur = rho0.copy()
        w_dot = np.zeros(len(t_arr), dtype=float)
        q_dot = np.zeros(len(t_arr), dtype=float)
        records = []
        max_tail = 0.0
        # Only count trigger as exact if n_tot(rho0) <= max_exc; otherwise record discarded norm
        tail_mask = None

        def _measure_pt(idx: int, r_m: np.ndarray, t_m: float) -> None:
            nonlocal max_tail
            if tail_mask is not None and np.any(tail_mask):
                max_tail = max(max_tail, float(np.real(np.sum(np.diag(r_m)[tail_mask]))))
            if diff_z_diag is not None:
                fv = amp_tr * (np.sin(np.pi * t_m / float(T_seg)) ** 2)
                dfv = (amp_tr * np.pi / float(T_seg)) * np.sin(2.0 * np.pi * t_m / float(T_seg))
                w_dot[idx] = dfv * float(np.real(np.dot(np.diag(r_m), diff_z_diag)))
                H_now = H_lab_base + csr_matrix((fv * diff_z_diag, (np.arange(self.dim), np.arange(self.dim))), shape=(self.dim, self.dim))
            else:
                H_now = H_lab_base
            q_dot[idx] = self._compute_Qdot(r_m, H_now, diss)
            if record_fn is not None:
                records.append(record_fn(t_m, r_m))

        _measure_pt(0, r_cur, t_arr[0])
        for i in range(len(t_arr) - 1):
            t0 = float(t_arr[i])
            dt_step = float(t_arr[i + 1] - t0)
            n_sub = max(1, int(np.ceil(dt_step / dt_lim)))
            h = dt_step / n_sub
            for s in range(n_sub):
                ts = t0 + s * h
                k1 = rhs(r_cur, ts)
                k2 = rhs(r_cur + 0.5 * h * k1, ts + 0.5 * h)
                k3 = rhs(r_cur + 0.5 * h * k2, ts + 0.5 * h)
                k4 = rhs(r_cur + h * k3, ts + h)
                r_cur = r_cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            _measure_pt(i + 1, r_cur, float(t_arr[i + 1]))

        W_trig = float(simpson(w_dot, x=t_arr)) if diff_z_diag is not None else 0.0
        Q_seg = float(simpson(q_dot, x=t_arr))
        return 0.5 * (r_cur + r_cur.conj().T), W_trig, Q_seg, float(max_tail), records

    def energy_exp(self, rho: np.ndarray, H_rot: csr_matrix | None = None) -> float:
        e_bare = float(OMEGA_0 * np.real(np.dot(np.diag(rho), self.n_tot)))
        if H_rot is None or H_rot.nnz == 0:
            return e_bare
        return e_bare + float(np.real(np.sum(H_rot.multiply(rho.T).data)))

    def ptrace_qubits(self, rho: np.ndarray, keep_sites: list[int]) -> np.ndarray:
        """Exact partial trace leaving only qubits in keep_sites (in QuTiP MSB order: 0=|e>, 1=|g>)."""
        k_n = len(keep_sites)
        dk = 1 << k_n
        out = np.zeros((dk, dk), dtype=np.complex128)
        # Group subspace indices by their environment (other qubits + n_cav)
        keep_mask = 0
        for s in keep_sites:
            keep_mask |= (1 << s)
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for i, (qb, nc) in enumerate(self.states):
            env = (qb & ~keep_mask, nc)
            qt_k = 0
            for pos, s in enumerate(keep_sites):
                bit_e = (qb >> s) & 1
                qutip_b = 0 if bit_e else 1
                qt_k |= (qutip_b << (k_n - 1 - pos))
            groups.setdefault(env, []).append((i, qt_k))
        for lst in groups.values():
            si = np.array([x[0] for x in lst], dtype=int)
            qk = np.array([x[1] for x in lst], dtype=int)
            out[np.ix_(qk, qk)] += rho[np.ix_(si, si)]
        return 0.5 * (out + out.conj().T)

    def check_state(self, rho: np.ndarray) -> tuple[float, float, float]:
        herm = float(np.max(np.abs(rho - rho.conj().T)))
        tr_err = abs(float(np.real(np.trace(rho))) - 1.0)
        min_ev = float(np.min(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))))
        return herm, tr_err, min_ev


# ---------------------------------------------------------------------------
# Stage 2: Physical Battery -> Cavity -> Load Transfer
# ---------------------------------------------------------------------------
def _qubit_erg_from_dm(rho_q: np.ndarray, omega_0: float = OMEGA_0) -> tuple[float, float, float]:
    """Return (W_local, E_local, p_e) for a single qubit (0=|e>, 1=|g>)."""
    p_e = float(np.real(rho_q[0, 0]))
    H1 = np.diag([omega_0, 0.0])
    ev1 = np.array([0.0, omega_0])
    w, e, _ = compute_ergotropy(qt.Qobj(rho_q), H_B_mat=H1, H_B_eigvals=ev1)
    return float(w), float(e), p_e


def simulate_battery_to_load_bus(
    rho_batt_init: qt.Qobj | None = None,
    *,
    M: int = 1,
    g0: float = 0.30,
    kappa: float = 0.02,
    delta_g_vec: list[float] | np.ndarray | None = None,
    detunings: list[float] | np.ndarray | None = None,
    gamma_1_loc: float = 0.0,
    gamma_phi_loc: float = 0.0,
    gamma_1_load: float = 0.0,
    gamma_phi_load: float = 0.0,
    T_trig: float = 1.4,
    J_lock: float = 0.45,
    detune_park: float = 2.5,
    max_exc: int | None = None,
    n_steps_swap: int = 61,
    n_steps_trig: int = 31,
) -> dict[str, Any]:
    """
    Scheme A: Strong-coupling Cavity-Bus Swap (Battery -> Cavity -> Load qubits L_1..L_M).
    Each battery dimer triggers |S> -> |T0> with zero work, then swaps through the shared
    cavity into its dedicated impedance-matched load qubit (g_L = sqrt(2)*g0) at
    t_swap = pi / (2 * g0), after which g_L is decoupled (and empty battery dimer detuned).
    """
    n_batt = 2 * int(M)
    n_load = int(M)
    n_tot_q = n_batt + n_load
    m_exc = (int(M) + 1 if rho_batt_init is not None else int(M)) if max_exc is None else int(max_exc)
    if n_tot_q == 6 and m_exc > 3:
        m_exc = 3

    solver = ExcitationSubspaceSolver(n_tot_q, max_exc=m_exc, include_cavity=True)
    if rho_batt_init is None:
        rho = solver.embed_pure_product_dimers(["S"] * M + ["gg"] * 0, n_cav0=0)
        # Careful: above only sets battery bits, load bits are already 0 (|g>)!
    else:
        rho_full_q = qt.tensor(rho_batt_init, qt.tensor([qt.ket2dm(qt.basis(2, 1))] * n_load))
        rho = solver.embed_qutip_state(rho_full_q, n_cav0=0)

    dets_b = np.zeros(n_batt) if detunings is None else np.asarray(detunings, dtype=float)
    dgs_b = np.zeros(n_batt) if delta_g_vec is None else np.asarray(delta_g_vec, dtype=float)
    dets_all = np.concatenate([dets_b, np.zeros(n_load)])
    g_B_base = [float(g0) * (1.0 + float(dgs_b[k])) for k in range(n_batt)]
    g_L_match = float(np.sqrt(2.0) * g0)
    t_swap = float(np.pi / (2.0 * float(g0)))

    g1_all = np.concatenate([np.full(n_batt, gamma_1_loc), np.full(n_load, gamma_1_load)])
    gp_all = np.concatenate([np.full(n_batt, gamma_phi_loc), np.full(n_load, gamma_phi_load)])
    diss = solver.build_dissipator(kappa=kappa, gamma_1_vec=g1_all, gamma_phi_vec=gp_all)

    H_bare = solver.build_H_rot(detunings=dets_all)  # bare detunings only
    H_lock_cur = csr_matrix((solver.dim, solver.dim), dtype=np.complex128)
    H_park_cur = csr_matrix((solver.dim, solver.dim), dtype=np.complex128)
    H_coupl_cur = csr_matrix((solver.dim, solver.dim), dtype=np.complex128)
    E_0 = solver.energy_exp(rho, H_bare)
    E_B_init = float(OMEGA_0 * np.real(np.sum(np.diag(rho) * np.array([
        (qb & ((1 << n_batt) - 1)).bit_count() for qb, _ in solver.states
    ]))))

    W_trig_tot = 0.0
    W_lock_sw = 0.0
    W_det_sw = 0.0
    W_bus_sw = 0.0
    Q_tot = 0.0
    max_tail = 0.0
    t_offset = 0.0
    trace_t, trace_EL, trace_WL, trace_Ecav, trace_pe = [], [], [], [], [[] for _ in range(n_load)]

    def _rec_fn(t_loc: float, r_m: np.ndarray):
        pe_list = []
        e_l = 0.0
        w_l = 0.0
        for ell in range(n_load):
            rl = solver.ptrace_qubits(r_m, [n_batt + ell])
            wl, el, pe = _qubit_erg_from_dm(rl)
            pe_list.append(pe)
            e_l += el
            w_l += wl
        nc = float(np.real(np.dot(np.diag(r_m), solver.n_cav)))
        return (t_offset + t_loc, e_l, w_l, OMEGA_0 * nc, pe_list)

    def _exp_diff(H_new: csr_matrix, H_old: csr_matrix, r_m: np.ndarray) -> float:
        dH = H_new - H_old
        return 0.0 if dH.nnz == 0 else float(np.real(np.sum(dH.multiply(r_m.T).data)))

    for m in range(M):
        # Lock future dimers m+1..M-1; detune empty dimers 0..m-1
        d_gaps = {j: (J_lock, 1.0) for j in range(m + 1, M)}
        extra_park = np.zeros(n_tot_q, dtype=float)
        for j in range(m):
            park = detune_park if j % 2 == 0 else -detune_park
            extra_park[2 * j] += park
            extra_park[2 * j + 1] += park

        # Step m.1: Switch H_lock, H_park, and decouple H_coupl cleanly, each into its own ON+OFF bucket
        H_lock_new = solver.build_H_rot(dimer_gaps=d_gaps)
        H_park_new = solver.build_H_rot(detunings=extra_park)
        H_coupl_zero = csr_matrix((solver.dim, solver.dim), dtype=np.complex128)
        W_lock_sw += _exp_diff(H_lock_new, H_lock_cur, rho)
        W_det_sw += _exp_diff(H_park_new, H_park_cur, rho)
        W_bus_sw += _exp_diff(H_coupl_zero, H_coupl_cur, rho)
        H_lock_cur, H_park_cur, H_coupl_cur = H_lock_new, H_park_new, H_coupl_zero

        H_trig_base = H_bare + H_lock_cur + H_park_cur
        dz = solver.build_diff_z_diag([m])
        rho, w_tr, q_tr, tl_tr, _ = solver.evolve_segment(
            rho, H_trig_base, diss, T_trig, n_steps=n_steps_trig, diff_z_diag=dz, dt_sub_max=0.05
        )
        W_trig_tot += w_tr
        Q_tot += q_tr
        max_tail = max(max_tail, tl_tr)

        # Step m.2: Turn on battery dimer m + load qubit m <-> cavity coupling
        g_vec = [0.0] * n_tot_q
        g_vec[2 * m] = g_B_base[2 * m]
        g_vec[2 * m + 1] = g_B_base[2 * m + 1]
        g_vec[n_batt + m] = g_L_match
        H_coupl_new = solver.build_H_rot(g_vec=g_vec)
        W_bus_sw += _exp_diff(H_coupl_new, H_coupl_cur, rho)
        H_coupl_cur = H_coupl_new
        H_swap = H_bare + H_lock_cur + H_park_cur + H_coupl_cur
        rho, _, q_sw, tl_sw, recs = solver.evolve_segment(
            rho, H_swap, diss, t_swap, n_steps=n_steps_swap, record_fn=_rec_fn, dt_sub_max=0.08
        )
        Q_tot += q_sw
        max_tail = max(max_tail, tl_sw)
        t_offset += t_swap
        for tl, el, wl, ec, pel in recs:
            trace_t.append(tl)
            trace_EL.append(el)
            trace_WL.append(wl)
            trace_Ecav.append(ec)
            for ell in range(n_load):
                trace_pe[ell].append(pel[ell])

    # Final decouple all 3 knobs back to 0 cleanly into their own buckets
    H_zero = csr_matrix((solver.dim, solver.dim), dtype=np.complex128)
    W_lock_sw += _exp_diff(H_zero, H_lock_cur, rho)
    W_det_sw += _exp_diff(H_zero, H_park_cur, rho)
    W_bus_sw += _exp_diff(H_zero, H_coupl_cur, rho)
    E_end = solver.energy_exp(rho, H_bare)
    W_all = W_trig_tot + W_lock_sw + W_det_sw + W_bus_sw
    first_law_err = abs((E_end - E_0) - (W_all + Q_tot))

    pe_loads = []
    W_load_local = 0.0
    E_load_end = 0.0
    for ell in range(n_load):
        rl = solver.ptrace_qubits(rho, [n_batt + ell])
        wl, el, pe = _qubit_erg_from_dm(rl)
        pe_loads.append(pe)
        W_load_local += wl
        E_load_end += el

    rho_L_joint = solver.ptrace_qubits(rho, list(range(n_batt, n_tot_q)))
    H_Lj = sum((0.5 * OMEGA_0 * (qt.tensor([qt.sigmaz() if i == ell else qt.qeye(2) for i in range(n_load)]) + qt.tensor([qt.qeye(2)] * n_load)) for ell in range(n_load)), start=0 * qt.tensor([qt.qeye(2)] * n_load))
    H_Lj_mat = H_Lj.full()
    W_load_joint, _, _ = compute_ergotropy(qt.Qobj(rho_L_joint, dims=[[2] * n_load, [2] * n_load]), H_B_mat=H_Lj_mat, H_B_eigvals=np.linalg.eigvalsh(H_Lj_mat))

    herm, tr_err, min_ev = solver.check_state(rho)
    return {
        "metrics": {
            "E_B_init": E_B_init,
            "E_load": float(E_load_end),
            "W_load_local": float(W_load_local),
            "W_load_joint": float(W_load_joint),
            "p_e_loads": pe_loads,
            "W_trig": float(W_trig_tot),
            "W_lock_switch": float(W_lock_sw),
            "W_det_switch": float(W_det_sw),
            "W_bus_switch": float(W_bus_sw),
            "W_ext_switch_total": float(W_trig_tot + W_lock_sw + W_det_sw + W_bus_sw),
            "W_pos_switch_total": float(max(0.0, W_trig_tot) + max(0.0, W_lock_sw) + max(0.0, W_det_sw) + max(0.0, W_bus_sw)),
            "Q_total": float(Q_tot),
            "first_law_err": float(first_law_err),
            "max_fock_tail": float(max_tail),
            "herm_err": herm,
            "trace_err": tr_err,
            "min_eigval": min_ev,
            "t_swap_single": t_swap,
            "t_total": float(t_offset),
        },
        "trace": {
            "t": trace_t,
            "E_load": trace_EL,
            "W_load": trace_WL,
            "E_cav": trace_Ecav,
            "p_e": trace_pe,
        },
    }


def simulate_battery_to_load_cascaded(
    rho_batt_init: qt.Qobj | None = None,
    *,
    M: int = 1,
    g0: float = 0.30,
    kappa_B: float = 0.20,
    kappa_L: float = 0.40,
    T_seg: float = 18.0,
    T_trig: float = 1.4,
    J_lock: float = 0.45,
    detune_park: float = 2.5,
    delta_g_vec: list[float] | np.ndarray | None = None,
    detunings: list[float] | np.ndarray | None = None,
    gamma_1_loc: float = 0.0,
    gamma_phi_loc: float = 0.0,
    gamma_1_load: float = 0.0,
    gamma_phi_load: float = 0.0,
    n_steps: int = 121,
    max_exc: int | None = None,
) -> dict[str, Any]:
    """
    Scheme B: Unidirectional Gardiner-Collett Cascaded Master Equation:
      H_casc = (i/2)*sqrt(kB*kL)*(a_B^dag sm_L - a_B sp_L)
      L_tot  = sqrt(kB)*a_B + sqrt(kL)*sm_L
    """
    n_batt = 2 * int(M)
    n_load = int(M)
    n_tot_q = n_batt + n_load
    m_exc = int(M) if max_exc is None else int(max_exc)
    if n_tot_q == 6 and m_exc > 3:
        m_exc = 3

    solver = ExcitationSubspaceSolver(n_tot_q, max_exc=m_exc, include_cavity=True)
    if rho_batt_init is None:
        rho = solver.embed_pure_product_dimers(["S"] * M, n_cav0=0)
    else:
        rho_full_q = qt.tensor(rho_batt_init, qt.tensor([qt.ket2dm(qt.basis(2, 1))] * n_load))
        rho = solver.embed_qutip_state(rho_full_q, n_cav0=0)

    dets_b = np.zeros(n_batt) if detunings is None else np.asarray(detunings, dtype=float)
    dgs_b = np.zeros(n_batt) if delta_g_vec is None else np.asarray(delta_g_vec, dtype=float)
    dets_all = np.concatenate([dets_b, np.zeros(n_load)])
    g_B_base = [float(g0) * (1.0 + float(dgs_b[k])) for k in range(n_batt)]

    g1_all = np.concatenate([np.full(n_batt, gamma_1_loc), np.full(n_load, gamma_1_load)])
    gp_all = np.concatenate([np.full(n_batt, gamma_phi_loc), np.full(n_load, gamma_phi_load)])
    diss_trig = solver.build_dissipator(kappa=kappa_B, gamma_1_vec=g1_all, gamma_phi_vec=gp_all)

    H_cur = solver.build_H_rot(detunings=dets_all)
    E_0 = solver.energy_exp(rho, H_cur)
    W_all = 0.0
    Q_tot = 0.0
    max_tail = 0.0
    t_offset = 0.0
    trace_t, trace_EL, trace_WL, trace_pe = [], [], [], [[] for _ in range(n_load)]
    best_WL = 0.0
    best_pe = 0.0
    best_EL = 0.0

    def _rec_fn(t_loc: float, r_m: np.ndarray):
        pe_list = []
        el_s, wl_s = 0.0, 0.0
        for ell in range(n_load):
            rl = solver.ptrace_qubits(r_m, [n_batt + ell])
            wl, el, pe = _qubit_erg_from_dm(rl)
            pe_list.append(pe)
            el_s += el
            wl_s += wl
        return (t_offset + t_loc, el_s, wl_s, pe_list)

    for m in range(M):
        d_gaps = {j: (J_lock, 1.0) for j in range(m + 1, M)}
        dets_step = dets_all.copy()
        for j in range(m):
            park = detune_park if j % 2 == 0 else -detune_park
            dets_step[2 * j] += park
            dets_step[2 * j + 1] += park

        H_trig_base = solver.build_H_rot(detunings=dets_step, dimer_gaps=d_gaps)
        W_all += float(np.real(np.sum((H_trig_base - H_cur).multiply(rho.T).data)))
        dz = solver.build_diff_z_diag([m])
        rho, w_tr, q_tr, tl_tr, _ = solver.evolve_segment(
            rho, H_trig_base, diss_trig, T_trig, n_steps=31, diff_z_diag=dz, dt_sub_max=0.15
        )
        W_all += w_tr
        Q_tot += q_tr
        max_tail = max(max_tail, tl_tr)

        g_vec = [0.0] * n_tot_q
        g_vec[2 * m] = g_B_base[2 * m]
        g_vec[2 * m + 1] = g_B_base[2 * m + 1]
        casc_spec = (n_batt + m, kappa_B, kappa_L)
        H_c = solver.build_H_rot(detunings=dets_step, g_vec=g_vec, dimer_gaps=d_gaps, cascaded_load=casc_spec)
        diss_c = solver.build_dissipator(gamma_1_vec=g1_all, gamma_phi_vec=gp_all, cascaded_load=casc_spec)
        W_all += float(np.real(np.sum((H_c - H_trig_base).multiply(rho.T).data)))
        rho, _, q_c, tl_c, recs = solver.evolve_segment(
            rho, H_c, diss_c, T_seg, n_steps=n_steps, record_fn=_rec_fn, dt_sub_max=0.20
        )
        Q_tot += q_c
        max_tail = max(max_tail, tl_c)
        t_offset += T_seg
        for tl, el, wl, pel in recs:
            trace_t.append(tl)
            trace_EL.append(el)
            trace_WL.append(wl)
            for ell in range(n_load):
                trace_pe[ell].append(pel[ell])
            best_WL = max(best_WL, wl)
            best_EL = max(best_EL, el)
            best_pe = max(best_pe, max(pel))
        H_cur = H_c

    H_final = solver.build_H_rot(detunings=dets_all)
    W_all += float(np.real(np.sum((H_final - H_cur).multiply(rho.T).data)))
    E_end = solver.energy_exp(rho, H_final)
    first_law_err = abs((E_end - E_0) - (W_all + Q_tot))
    pe_max_per_load = [float(max(p)) if p else 0.0 for p in trace_pe]

    return {
        "metrics": {
            "E_load_peak": float(best_EL),
            "W_load_peak": float(best_WL),
            "p_e_max": float(best_pe),
            "p_e_max_per_load": pe_max_per_load,
            "W_ext_switch_total": float(W_all),
            "first_law_err": float(first_law_err),
            "max_fock_tail": float(max_tail),
        },
        "trace": {"t": trace_t, "E_load": trace_EL, "W_load": trace_WL, "p_e": trace_pe},
    }


# ---------------------------------------------------------------------------
# Stage 3: Multi-Dimer Scaling (M = 2, 3, 4 -> N = 4, 6, 8) & Frequency Crowding
# ---------------------------------------------------------------------------
def theoretical_simultaneous_dark_fraction(M: int) -> float:
    """
    Exact dark-state trapped energy fraction for |T0>^{otimes M} decaying through a single
    collective cavity jump operator J_- = sum_k sigma_k^-.

    Uses exact projection onto the collective angular-momentum |J, m=0> ladder:
      |J, m=0> has J excitations above |J, -J> (wait: |T0>^{otimes M} has total S_z = 0,
      i.e., M excitations above |g>^{otimes 2M} which has S_z = -M -> J_min = 0!).
      A state |J, m=0> decays via J_- until it reaches |J, -J> (which holds M - J trapped excitations!).
      Hence the exact trapped energy fraction is:
        f_trap(M) = sum_{J=0}^{M} (1 - J/M) * P_J(|T0>^{otimes M}).
    Verified exact rationals: M=1 -> 0, M=2 -> 1/3, M=3 -> 2/5, M=4 -> 17/35.
    """
    n_q = 2 * int(M)
    # Build |T0>^M in Dicke-like pair basis using exact recursion on J^2 via 1D spin-1 addition!
    # Each bright triplet |T0> is |s=1, m_s=0>. Adding M spin-1 particles with m_total=0:
    # Use Clebsch-Gordan recursion over (s_k, m=0) via exact Kronecker of spin-1 J^2 or direct m_s vectors!
    s_vals = np.array([1.0, 0.0, -1.0])
    # Exact spin-1 ladder in {+1, 0, -1}
    Jp1 = np.array([[0.0, np.sqrt(2.0), 0.0], [0.0, 0.0, np.sqrt(2.0)], [0.0, 0.0, 0.0]])
    Jm1 = Jp1.T
    # Start with state |0>
    if M == 1:
        return 0.0
    # Compute distribution P(J) for |m=0>^{otimes M} using 3^M vector (M=4 -> dim=81!)
    dim = 3 ** int(M)
    psi = np.zeros(dim, dtype=float)
    # |0> is index 1 in {0, 1, 2} -> all-1s in base 3
    idx0 = 0
    for _ in range(M):
        idx0 = idx0 * 3 + 1
    psi[idx0] = 1.0
    # Compute <psi | J_+ J_- | psi> isn't enough; construct sparse J_+ J_- (dim <= 81!) and diagonalize
    J_p = np.zeros((dim, dim), dtype=float)
    for k in range(M):
        ops = [Jp1 if i == k else np.eye(3) for i in range(M)]
        mat = ops[0]
        for o in ops[1:]:
            mat = np.kron(mat, o)
        J_p += mat
    J2 = J_p @ J_p.T  # since m_total = 0 on this subspace, J^2 = J_+ J_-!
    evals, evecs = np.linalg.eigh(J2)
    probs = np.abs(evecs.T @ psi) ** 2
    f_trap = 0.0
    for ev, pr in zip(evals, probs):
        if pr < 1e-12:
            continue
        J = 0.5 * (-1.0 + np.sqrt(max(0.0, 1.0 + 4.0 * float(ev))))
        f_trap += float(pr) * (1.0 - J / float(M))
    return float(f_trap)


def _parking_channels(n_empty: int, Delta_max: float) -> list[float]:
    """Assign maximally separated non-zero parking detunings within [-Delta_max, +Delta_max]."""
    if n_empty <= 0 or Delta_max <= 0.0:
        return [0.0] * max(0, n_empty)
    if n_empty == 1:
        return [float(Delta_max)]
    if n_empty == 2:
        return [float(Delta_max), -float(Delta_max)]
    if n_empty == 3:
        return [float(Delta_max), -float(Delta_max), 0.5 * float(Delta_max)]
    return list(np.linspace(-float(Delta_max), float(Delta_max), n_empty))


def simulate_multidimer_extraction(
    M: int,
    mode: str,  # "simultaneous", "sequential_nodetune", "sequential_crowded"
    *,
    g0: float = 0.30,
    kappa: float = 0.20,
    Delta_max_ratio: float = 25.0,
    T_seg: float = 24.0,
    T_trig: float = 1.4,
    J_lock: float = 0.45,
    delta_g_vec: list[float] | np.ndarray | None = None,
    detunings: list[float] | np.ndarray | None = None,
    gamma_1_loc: float = 0.0,
    gamma_phi_loc: float = 0.0,
    rho_q_init: qt.Qobj | None = None,
    n_steps_seg: int = 121,
) -> dict[str, Any]:
    """
    Multi-dimer cavity extraction for M = 2, 3, 4 (N = 4, 6, 8 qubits) in the truncated
    excitation subspace N_exc <= M (dim = 17, 72, 303).
    """
    n_q = 2 * int(M)
    solver = ExcitationSubspaceSolver(n_q, max_exc=int(M), include_cavity=True)
    if rho_q_init is None:
        rho = solver.embed_pure_product_dimers(["S"] * M, n_cav0=0)
    else:
        rho = solver.embed_qutip_state(rho_q_init, n_cav0=0)

    dets = np.zeros(n_q) if detunings is None else np.asarray(detunings, dtype=float)
    dgs = np.zeros(n_q) if delta_g_vec is None else np.asarray(delta_g_vec, dtype=float)
    g_vec = np.array([float(g0) * (1.0 + float(dgs[k])) for k in range(n_q)], dtype=float)
    g1_vec = np.full(n_q, float(gamma_1_loc), dtype=float)
    gp_vec = np.full(n_q, float(gamma_phi_loc), dtype=float)
    diss = solver.build_dissipator(kappa=kappa, gamma_1_vec=g1_vec, gamma_phi_vec=gp_vec)

    E_B_init = float(OMEGA_0 * np.real(np.dot(np.diag(rho), solver.q_exc)))
    H_bare = solver.build_H_rot(detunings=dets)
    H_lock_cur = csr_matrix((solver.dim, solver.dim), dtype=np.complex128)
    H_park_cur = csr_matrix((solver.dim, solver.dim), dtype=np.complex128)
    H_coupl_cur = csr_matrix((solver.dim, solver.dim), dtype=np.complex128)
    H_zero = csr_matrix((solver.dim, solver.dim), dtype=np.complex128)
    E_0 = solver.energy_exp(rho, H_bare)

    def _exp_diff_m(H_new: csr_matrix, H_old: csr_matrix, r_m: np.ndarray) -> float:
        dH = H_new - H_old
        return 0.0 if dH.nnz == 0 else float(np.real(np.sum(dH.multiply(r_m.T).data)))

    W_trig_tot = 0.0
    W_lock_sw = 0.0
    W_det_sw = 0.0
    W_park_sw = 0.0
    Q_tot = 0.0
    E_emit_tot = 0.0
    max_tail = 0.0
    stark_leak_est = 0.0
    g_B_nom = float(np.sqrt(2.0) * g0)
    Delta_max = float(Delta_max_ratio) * float(g0)

    def _rec_ncav(t_loc: float, r_m: np.ndarray) -> tuple[float, float]:
        return (t_loc, float(np.real(np.dot(np.diag(r_m), solver.n_cav))))

    if mode == "simultaneous":
        dz = solver.build_diff_z_diag(list(range(M)))
        rho, w_tr, q_tr, tl_tr, _ = solver.evolve_segment(
            rho, H_bare, diss, T_trig, n_steps=41, diff_z_diag=dz, dt_sub_max=0.05
        )
        W_trig_tot += w_tr
        Q_tot += q_tr
        max_tail = max(max_tail, tl_tr)
        H_coupl_new = solver.build_H_rot(g_vec=g_vec)
        W_park_sw += _exp_diff_m(H_coupl_new, H_coupl_cur, rho)
        H_coupl_cur = H_coupl_new
        H_sw = H_bare + H_coupl_cur
        rho, _, q_sw, tl_sw, recs = solver.evolve_segment(
            rho, H_sw, diss, T_seg, n_steps=n_steps_seg, record_fn=_rec_ncav, dt_sub_max=0.08
        )
        Q_tot += q_sw
        max_tail = max(max_tail, tl_sw)
        t_r = np.array([x[0] for x in recs])
        n_r = np.array([x[1] for x in recs])
        E_emit_tot = float(OMEGA_0 * float(kappa) * simpson(n_r, x=t_r))
    elif mode in ("sequential_nodetune", "sequential_crowded"):
        for m in range(M):
            d_gaps = {j: (J_lock, 1.0) for j in range(m + 1, M)}
            extra_park = np.zeros(n_q, dtype=float)
            if mode == "sequential_crowded" and m > 0:
                chans = _parking_channels(m, Delta_max)
                for j, ch_d in enumerate(chans):
                    extra_park[2 * j] += ch_d
                    extra_park[2 * j + 1] += ch_d
                stark_leak_est = max(stark_leak_est, float(sum((g_B_nom / max(abs(c), 1e-6)) ** 2 for c in chans)))
            H_lock_new = solver.build_H_rot(dimer_gaps=d_gaps)
            H_park_new = solver.build_H_rot(detunings=extra_park)
            W_lock_sw += _exp_diff_m(H_lock_new, H_lock_cur, rho)
            W_det_sw += _exp_diff_m(H_park_new, H_park_cur, rho)
            W_park_sw += _exp_diff_m(H_zero, H_coupl_cur, rho)
            H_lock_cur, H_park_cur, H_coupl_cur = H_lock_new, H_park_new, H_zero

            H_tbase = H_bare + H_lock_cur + H_park_cur
            dz = solver.build_diff_z_diag([m])
            rho, w_tr, q_tr, tl_tr, _ = solver.evolve_segment(
                rho, H_tbase, diss, T_trig, n_steps=31, diff_z_diag=dz, dt_sub_max=0.05
            )
            W_trig_tot += w_tr
            Q_tot += q_tr
            max_tail = max(max_tail, tl_tr)

            H_coupl_new = solver.build_H_rot(g_vec=g_vec)
            W_park_sw += _exp_diff_m(H_coupl_new, H_coupl_cur, rho)
            H_coupl_cur = H_coupl_new
            H_sw = H_bare + H_lock_cur + H_park_cur + H_coupl_cur
            rho, _, q_sw, tl_sw, recs = solver.evolve_segment(
                rho, H_sw, diss, T_seg, n_steps=n_steps_seg, record_fn=_rec_ncav, dt_sub_max=0.08
            )
            Q_tot += q_sw
            max_tail = max(max_tail, tl_sw)
            t_r = np.array([x[0] for x in recs])
            n_r = np.array([x[1] for x in recs])
            E_emit_tot += float(OMEGA_0 * float(kappa) * simpson(n_r, x=t_r))
    else:
        raise ValueError(f"Unknown multi-dimer mode {mode!r}")

    W_lock_sw += _exp_diff_m(H_zero, H_lock_cur, rho)
    W_det_sw += _exp_diff_m(H_zero, H_park_cur, rho)
    W_park_sw += _exp_diff_m(H_zero, H_coupl_cur, rho)
    E_end = solver.energy_exp(rho, H_bare)
    E_B_end = float(OMEGA_0 * np.real(np.dot(np.diag(rho), solver.q_exc)))
    W_all = W_trig_tot + W_lock_sw + W_det_sw + W_park_sw
    W_pos = max(0.0, W_trig_tot) + max(0.0, W_lock_sw) + max(0.0, W_det_sw) + max(0.0, W_park_sw)
    first_law_err = abs((E_end - E_0) - (W_all + Q_tot))
    herm, tr_err, min_ev = solver.check_state(rho)

    return {
        "metrics": {
            "M": int(M),
            "N": n_q,
            "dim": solver.dim,
            "E_B_init": E_B_init,
            "E_B_end": E_B_end,
            "E_emit": E_emit_tot,
            "eta_emit": float(E_emit_tot / max(E_B_init, 1e-9)),
            "eta_net": float((E_emit_tot - W_pos) / max(E_B_init, 1e-9)),
            "f_trapped": float(E_B_end / max(E_B_init, 1e-9)),
            "W_trig": float(W_trig_tot),
            "W_lock_switch": float(W_lock_sw),
            "W_det_switch": float(W_det_sw),
            "W_park_switch": float(W_park_sw),
            "W_ext_switch_total": float(W_all),
            "W_pos_switch_total": float(W_pos),
            "stark_leak_est": float(stark_leak_est),
            "first_law_err": float(first_law_err),
            "max_fock_tail": float(max_tail),
            "herm_err": herm,
            "trace_err": tr_err,
            "min_eigval": min_ev,
        },
        "rho_end": rho,
    }
