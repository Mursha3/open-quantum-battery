"""
Round 7 — Stage 1: Explicit Cavity-Dimer QED & Coupling Asymmetry `delta_g`.

Part 1A (`N=2 + cavity`, N_fock=5, 50 realizations seed=7200):
  delta_g in [0%, 2%, 5%, 10%, 15%], Delta_c = 0.0, T_ratio in {0.0, 0.15},
  both Local ME and Global Full-Secular KMS ME, comparing Passive DFS (J_gap=0)
  vs Antiferromagnetic Gap (J_gap=0.25, Delta_gap=0.95).

Part 1B (`N=2 + cavity`, N_fock=5, 20 realizations, T_ratio=0.15):
  Cavity detuning sweep Delta_c in [-1.0, -0.5, 0.0, +0.5, +1.0] at delta_g in {10%, 15%},
  revealing accidental Purcell resonance at Delta_c = -4*J_gap = -1.0 vs optimal Delta_c >= 0.

Part 1C (`N=4 + cavity`, Local ME N_fock=5 [10 realizations], Global Full-Secular N_fock=4 [3 realizations]):
  Verification across delta_g in [0%, 5%, 10%, 15%] at T_ratio=0.15, Delta_c=0.0, J_cross=0.05*J_gap.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

from sim import OMEGA_0
from sim_r4 import ideal_singlet_product_state
from sim_r7 import save_experiment_r7, simulate_cavity_dimer_hold
from validator import validate_round7_cavity

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_R7_PATH = os.path.join(PROJECT_DIR, "experiments_round7.csv")
RESULTS_R7_DIR = os.path.join(PROJECT_DIR, "results_r7")
OUT_JSON = os.path.join(RESULTS_R7_DIR, "stage1_cavity_qed.json")

G0 = 0.25
KAPPA = 0.30
TAU_HOLD = 6.0
J_GAP = 0.25
DELTA_GAP = 0.95
G1_LOC = 0.006
GP_LOC = 0.018

DG_GRID = [0.00, 0.02, 0.05, 0.10, 0.15]
DC_GRID = [-1.0, -0.5, 0.0, 0.5, 1.0]


def _make_cav_ensemble(seed: int, n_members: int, n_qubits: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dets = rng.uniform(-0.03 * OMEGA_0, 0.03 * OMEGA_0, size=(n_members, n_qubits))
    dg_u = rng.uniform(-1.0, 1.0, size=(n_members, n_qubits))
    return dets, dg_u


def _eval_batch(
    rho_init,
    dets: np.ndarray,
    dg_u: np.ndarray,
    *,
    exp_id: str,
    n_qubits: int,
    n_fock: int,
    dg_amp: float,
    Delta_c: float,
    T_ratio: float,
    me_mode: str,
    J_gap: float,
    pas_ref: dict[str, Any] | None = None,
    n_steps: int = 61,
    notes: str = "",
) -> dict[str, Any]:
    ws, wexs, fls, sigs, tails = [], [], [], [], []
    fock_err = 0.0
    step_err = 0.0
    for idx in range(len(dets)):
        dg_vec = dg_amp * dg_u[idx]
        sim = simulate_cavity_dimer_hold(
            rho_init, n_qubits=n_qubits, n_fock=n_fock, tau_hold=TAU_HOLD,
            g0=G0, delta_g_vec=dg_vec, Delta_c=Delta_c, kappa=KAPPA,
            J_gap=J_gap, Delta_gap=DELTA_GAP, J_cross_ratio=0.05,
            detunings=dets[idx], gamma_1_loc=G1_LOC, gamma_phi_loc=GP_LOC,
            T_ratio=T_ratio, phi_spectrum="one_over_f", me_mode=me_mode,
            cluster_tol=(0.15 if n_qubits == 4 else 0.12),
            n_steps=n_steps, store_states=(idx == 0),
        )
        if idx == 0:
            chk_fock = (n_qubits == 2)
            ok, rep = validate_round7_cavity(
                sim, first_law_tol=1e-5, fock_tail_tol=1e-4, fock_conv_tol=1e-5,
                check_fock_conv=chk_fock, check_step_conv=(n_qubits == 2),
                check_second_law=(me_mode != "local"),
            )
            if not ok:
                raise RuntimeError(f"Stage 1 {exp_id} failed validation: {rep['failures']}")
            fock_err = float(rep["fock_conv_err"])
            step_err = float(rep["step_conv_err"])
        elif sim["metrics"]["first_law_err"] >= 1e-5 or sim["metrics"]["max_fock_tail"] >= 1e-4:
            raise RuntimeError(f"Stage 1 {exp_id} idx={idx} failed First-Law/Fock check!")
        m = sim["metrics"]
        ws.append(m["W_hold"])
        wexs.append(m["W_ext"])
        fls.append(m["first_law_err"])
        sigs.append(m["Sigma_total"])
        tails.append(m["max_fock_tail"])

    wm, wstd = float(np.mean(ws)), float(np.std(ws))
    wex_m = float(np.mean(wexs))
    net_c = (wm - pas_ref["W_hold_mean"] - max(0.0, wex_m)) if pas_ref else 0.0
    sig_r = (pas_ref["W_hold_std"] / max(wstd, 1e-9)) if pas_ref else 1.0
    min_sig = float(np.min(sigs))
    max_fl = float(np.max(fls))
    max_tail = float(np.max(tails))

    save_experiment_r7(CSV_R7_PATH, {
        "exp_id": exp_id,
        "stage": "stage1_cavity_qed",
        "N": n_qubits,
        "N_fock": n_fock,
        "me_mode": me_mode,
        "regime": "af_dimer" if J_gap > 0 else "dfs_passive",
        "T_ratio": T_ratio,
        "J_gap": J_gap,
        "Delta_c": Delta_c,
        "delta_g": dg_amp,
        "delta_J": 0.0,
        "kappa": KAPPA,
        "W_hold": round(wm, 6),
        "W_ext_switch": round(wex_m, 6),
        "W_trig": 0.0,
        "W_cav_max": 0.0,
        "E_emit": 0.0,
        "E_emit_coh": 0.0,
        "E_emit_incoh": 0.0,
        "W_extracted": 0.0,
        "W_extracted_std": round(wstd, 6),
        "eta_RT": 0.0,
        "Delta_W_net_cons": round(net_c, 6),
        "sigma_reduction": round(sig_r, 4),
        "Sigma_second_law": round(min_sig, 6),
        "fock_tail": f"{max_tail:.2e}",
        "first_law_err": f"{max_fl:.2e}",
        "step_conv_err": f"{step_err:.5f}",
        "validated": True,
        "notes": notes,
        "params_json": json.dumps({"n_ens": len(dets), "fock_conv_err": fock_err}),
    })
    return {
        "W_hold_mean": wm, "W_hold_std": wstd, "W_ext_mean": wex_m,
        "Delta_W_net_cons": float(net_c), "sigma_reduction": float(sig_r),
        "Sigma_min": min_sig, "max_fock_tail": max_tail, "max_first_law_err": max_fl,
        "fock_conv_err": fock_err, "step_conv_err": step_err,
    }


def run_stage1() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_R7_DIR, exist_ok=True)
    rho_s2 = ideal_singlet_product_state(2)
    rho_s4 = ideal_singlet_product_state(4)
    dets2, dgu2 = _make_cav_ensemble(7200, 50, 2)
    dets4, dgu4 = _make_cav_ensemble(7400, 10, 4)

    out: dict[str, Any] = {"part1a_N2_dg": {}, "part1b_N2_detuning": {}, "part1c_N4_verify": {}}

    # --- Part 1A: N=2 + cavity (Local: 50 real, Global Full-Secular: 10 real, N_fock=4 verified to 2e-8) ---
    print("\n================ Stage 1A: N=2 + Cavity delta_g Sweep ================")
    for me, nf, n_ens in [("local", 5, 50), ("global_full_secular", 4, 10)]:
        out["part1a_N2_dg"][me] = {}
        for tr in (0.0, 0.15):
            tk = f"{tr:.2f}"
            out["part1a_N2_dg"][me][tk] = {}
            for dg in DG_GRID:
                dk = f"{dg:.2f}"
                pas = _eval_batch(
                    rho_s2, dets2[:n_ens], dgu2[:n_ens],
                    exp_id=f"R7_1A_N2_{me[:3]}_T{int(tr*100):02d}_dg{int(dg*100):02d}_pas",
                    n_qubits=2, n_fock=nf, dg_amp=dg, Delta_c=0.0, T_ratio=tr,
                    me_mode=me, J_gap=0.0, n_steps=41, notes=f"N=2 cavity passive dg={int(dg*100)}% (n={n_ens})",
                )
                afm = _eval_batch(
                    rho_s2, dets2[:n_ens], dgu2[:n_ens],
                    exp_id=f"R7_1A_N2_{me[:3]}_T{int(tr*100):02d}_dg{int(dg*100):02d}_afm",
                    n_qubits=2, n_fock=nf, dg_amp=dg, Delta_c=0.0, T_ratio=tr,
                    me_mode=me, J_gap=J_GAP, pas_ref=pas, n_steps=41, notes=f"N=2 cavity AF-dimer dg={int(dg*100)}% (n={n_ens})",
                )
                out["part1a_N2_dg"][me][tk][dk] = {"passive": pas, "af_dimer": afm}
                print(
                    f"  [{me[:6]:6s} n={n_ens:2d} T={tk} dg={int(dg*100):2d}%] "
                    f"pas={pas['W_hold_mean']:.4f}±{pas['W_hold_std']:.4f} | "
                    f"afm={afm['W_hold_mean']:.4f}±{afm['W_hold_std']:.4f} | "
                    f"net_c={afm['Delta_W_net_cons']:+.4f} | sig={afm['sigma_reduction']:.2f}x"
                )

    # --- Part 1B: Cavity Detuning Sweep Delta_c ---
    print("\n================ Stage 1B: N=2 + Cavity Detuning Delta_c Sweep (T=0.15) ================")
    for me, nf, n_ens in [("local", 5, 20), ("global_full_secular", 4, 8)]:
        out["part1b_N2_detuning"][me] = {}
        for dg in (0.10, 0.15):
            dk = f"{dg:.2f}"
            out["part1b_N2_detuning"][me][dk] = {}
            for dc in DC_GRID:
                dck = f"{dc:+.1f}"
                nf_use = nf if (me == "local" or dc >= 0.0) else (6 if dc <= -0.9 else 5)
                pas = _eval_batch(
                    rho_s2, dets2[:n_ens], dgu2[:n_ens],
                    exp_id=f"R7_1B_N2_{me[:3]}_dg{int(dg*100):02d}_dc{int(dc*10):+03d}_pas",
                    n_qubits=2, n_fock=nf_use, dg_amp=dg, Delta_c=dc, T_ratio=0.15,
                    me_mode=me, J_gap=0.0, n_steps=41, notes=f"Detuning sweep Dc={dc:+.1f}, dg={int(dg*100)}% (n={n_ens})",
                )
                afm = _eval_batch(
                    rho_s2, dets2[:n_ens], dgu2[:n_ens],
                    exp_id=f"R7_1B_N2_{me[:3]}_dg{int(dg*100):02d}_dc{int(dc*10):+03d}_afm",
                    n_qubits=2, n_fock=nf_use, dg_amp=dg, Delta_c=dc, T_ratio=0.15,
                    me_mode=me, J_gap=J_GAP, pas_ref=pas, n_steps=41, notes=f"Detuning sweep Dc={dc:+.1f}, dg={int(dg*100)}% (n={n_ens})",
                )
                out["part1b_N2_detuning"][me][dk][dck] = {"passive": pas, "af_dimer": afm}
                print(
                    f"  [{me[:6]:6s} n={n_ens:2d} dg={int(dg*100):2d}% Dc={dc:+.1f}] "
                    f"pas={pas['W_hold_mean']:.4f} | afm={afm['W_hold_mean']:.4f} | net_c={afm['Delta_W_net_cons']:+.4f}"
                )

    # --- Part 1C: N=4 + cavity verification ---
    print("\n================ Stage 1C: N=4 + Cavity Verification (T=0.15, Delta_c=0.0) ================")
    for me, nf, n_ens, n_st in [("local", 5, 10, 41), ("global_unified", 4, 3, 31)]:
        out["part1c_N4_verify"][me] = {}
        for dg in (0.00, 0.05, 0.10, 0.15):
            dk = f"{dg:.2f}"
            pas = _eval_batch(
                rho_s4, dets4[:n_ens], dgu4[:n_ens],
                exp_id=f"R7_1C_N4_{me[:3]}_dg{int(dg*100):02d}_pas",
                n_qubits=4, n_fock=nf, dg_amp=dg, Delta_c=0.0, T_ratio=0.15,
                me_mode=me, J_gap=0.0, n_steps=n_st, notes=f"N=4 cavity verify passive dg={int(dg*100)}%",
            )
            afm = _eval_batch(
                rho_s4, dets4[:n_ens], dgu4[:n_ens],
                exp_id=f"R7_1C_N4_{me[:3]}_dg{int(dg*100):02d}_afm",
                n_qubits=4, n_fock=nf, dg_amp=dg, Delta_c=0.0, T_ratio=0.15,
                me_mode=me, J_gap=J_GAP, pas_ref=pas, n_steps=n_st, notes=f"N=4 cavity verify AF dg={int(dg*100)}%",
            )
            out["part1c_N4_verify"][me][dk] = {"passive": pas, "af_dimer": afm}
            print(
                f"  [N=4 {me[:6]:6s} dg={int(dg*100):2d}%] "
                f"pas={pas['W_hold_mean']:.4f} | afm={afm['W_hold_mean']:.4f} | "
                f"net_c={afm['Delta_W_net_cons']:+.4f} | sig={afm['sigma_reduction']:.2f}x | tail={afm['max_fock_tail']:.1e}"
            )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nStage 1 finished in {time.perf_counter() - t0:.1f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    run_stage1()
