"""
Validation module for Open Quantum Battery simulations.

Guards against numerical artifacts and physics violations:
1. Hermiticity of raw density matrices: max |M - M^dagger| < 1e-6
2. Trace preservation: max |Tr(rho) - 1| < 1e-6
3. Positive semidefiniteness: min eigval(rho) >= -1e-6
4. Hard control amplitude limit: |u(t)| <= OMEGA_MAX (+ 1e-9 fp tolerance)
5. Smoothness / slew rate: |du/dt| <= SLEW_MAX and |u(0)|, |u(T)| <= 1e-3
6. Spectral bandwidth limit: power fraction above OMEGA_CUT < 0.01
7. Passive holding verification (when passive_hold=True)
8. Time-step convergence check: 2x finer grid agrees within 0.5% on W_end, W_hold, W_max
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from sim import OMEGA_CUT, OMEGA_MAX, SLEW_MAX, simulate_protocol, simulate_round2


def _channel_list(u: np.ndarray) -> list[np.ndarray]:
    if u.ndim == 1:
        return [u]
    return [u[i] for i in range(u.shape[0])]


def compute_pulse_metrics(
    u_charge: np.ndarray,
    t_charge: np.ndarray,
    control_mode: str,
) -> dict[str, float]:
    """Compute max_amp, max_slew, max_boundary, and max_bw_leak across pulse channels."""
    u = np.asarray(u_charge, dtype=float)
    if control_mode == "sxy":
        if u.ndim != 2 or u.shape[0] != 2:
            raise ValueError(f"Expected (2, N) for sxy, got {u.shape}")
        max_amp = float(np.max(np.sqrt(u[0] ** 2 + u[1] ** 2)))
    else:
        max_amp = float(np.max(np.abs(u)))

    channels = _channel_list(u)
    max_slew = 0.0
    max_boundary = 0.0
    max_bw_leak = 0.0

    dt_mean = float(np.mean(np.diff(t_charge)))
    for ch in channels:
        grad = np.gradient(ch, t_charge)
        diff_slew = np.diff(ch) / np.diff(t_charge)
        slew_ch = max(float(np.max(np.abs(grad))), float(np.max(np.abs(diff_slew))))
        max_slew = max(max_slew, slew_ch)
        max_boundary = max(max_boundary, float(abs(ch[0])), float(abs(ch[-1])))

        # Zero-padded 4x FFT for clean frequency resolution
        n_pad = 4 * len(ch)
        fft_vals = np.fft.rfft(ch, n=n_pad)
        power = np.abs(fft_vals) ** 2
        total_power = float(np.sum(power))
        if total_power > 1e-15:
            freqs_hz = np.fft.rfftfreq(n_pad, d=dt_mean)
            omega = 2.0 * np.pi * freqs_hz
            leak = float(np.sum(power[omega > OMEGA_CUT]) / total_power)
            max_bw_leak = max(max_bw_leak, leak)

    return {
        "max_amp": max_amp,
        "max_slew": max_slew,
        "max_boundary": max_boundary,
        "max_bw_leak": max_bw_leak,
    }


def validate_simulation(
    sim_result: dict[str, Any],
    pulse_fn: Callable[[np.ndarray, float], Any] | None = None,
    *,
    passive_hold: bool = True,
    check_convergence: bool = True,
    check_bandwidth: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """
    Run all numerical and physical validation checks on a simulation result.

    Returns (passed, report_dict).
    """
    failures: list[str] = []
    states = list(sim_result.get("states_charge", [])) + list(sim_result.get("states_hold", []))
    if not states:
        return False, {"failures": ["No density matrix states present in sim_result."]}

    max_herm_err = 0.0
    max_trace_err = 0.0
    min_eigval = np.inf

    for rho in states:
        M = rho.full()
        herm_err = float(np.max(np.abs(M - M.conj().T)))
        max_herm_err = max(max_herm_err, herm_err)

        trace_err = float(abs(np.trace(M) - 1.0))
        max_trace_err = max(max_trace_err, trace_err)

        M_herm = 0.5 * (M + M.conj().T)
        ev_min = float(np.min(np.linalg.eigvalsh(M_herm)))
        min_eigval = min(min_eigval, ev_min)

    if max_herm_err >= 1e-6:
        failures.append(f"Hermiticity error {max_herm_err:.3e} >= 1e-6")
    if max_trace_err >= 1e-6:
        failures.append(f"Trace error {max_trace_err:.3e} >= 1e-6")
    if min_eigval < -1e-6:
        failures.append(f"Minimum eigenvalue {min_eigval:.3e} < -1e-6")

    cfg = sim_result["config"]
    p_metrics = compute_pulse_metrics(
        sim_result["u_charge"], sim_result["t_charge"], cfg["control_mode"]
    )
    max_amp = p_metrics["max_amp"]
    max_slew = p_metrics["max_slew"]
    max_boundary = p_metrics["max_boundary"]
    max_bw_leak = p_metrics["max_bw_leak"]

    if max_amp > OMEGA_MAX + 1e-9:
        failures.append(f"Control amplitude {max_amp:.6f} > OMEGA_MAX ({OMEGA_MAX})")
    if max_slew > SLEW_MAX + 1e-6:
        failures.append(f"Control slew rate {max_slew:.4f} > SLEW_MAX ({SLEW_MAX})")
    if max_boundary > 1e-3:
        failures.append(f"Boundary discontinuity max(|u(0)|, |u(T)|) = {max_boundary:.4e} > 1e-3")
    if check_bandwidth and max_bw_leak >= 0.01:
        failures.append(f"High-frequency bandwidth leakage {max_bw_leak:.4f} >= 0.01 (above omega={OMEGA_CUT})")

    # Passive holding check
    u_hold = sim_result.get("u_hold", None)
    hold_drive_active = bool(cfg.get("hold_drive_active", False))
    if passive_hold:
        if hold_drive_active:
            failures.append("Passive hold violated: hold_drive_active=True")
        if u_hold is not None and np.max(np.abs(u_hold)) > 1e-12:
            failures.append("Passive hold violated: non-zero u_hold detected")

    # Convergence check via 2x finer grid + tighter ODE tolerances
    step_conv_err = 0.0
    if check_convergence:
        fn = pulse_fn if pulse_fn is not None else sim_result.get("pulse_fn")
        if fn is None:
            failures.append("Convergence check requested, but pulse_fn is unavailable.")
        else:
            fine = simulate_protocol(
                fn,
                cfg["T_charge"],
                topology=cfg["topology"],
                J=cfg["J"],
                Delta=cfg["Delta"],
                control_mode=cfg["control_mode"],
                gamma_1=cfg["gamma_1"],
                gamma_phi=cfg["gamma_phi"],
                tau_hold=cfg["tau_hold"],
                n_charge=2 * int(cfg["n_charge"]),
                n_hold=2 * int(cfg["n_hold"]),
                rtol=min(cfg["rtol"] * 0.1, 1e-7),
                atol=min(cfg["atol"] * 0.1, 1e-9),
                hold_int_on=cfg.get("hold_int_on", True),
                hold_pulse_fn=sim_result.get("hold_pulse_fn"),
                store_states=False,
            )
            m_c = sim_result["metrics"]
            m_f = fine["metrics"]
            for key in ("W_end", "W_hold", "W_max"):
                v_f = float(m_f[key])
                v_c = float(m_c[key])
                rel = abs(v_f - v_c) / max(abs(v_f), 1e-3)
                step_conv_err = max(step_conv_err, rel)
            if step_conv_err >= 0.005:
                failures.append(f"Step convergence error {step_conv_err:.5f} >= 0.005 (0.5%)")

    passed = len(failures) == 0
    report = {
        "passed": passed,
        "failures": failures,
        "max_herm_err": max_herm_err,
        "max_trace_err": max_trace_err,
        "min_eigval": min_eigval,
        "max_amp": max_amp,
        "max_slew": max_slew,
        "max_boundary": max_boundary,
        "max_bw_leak": max_bw_leak,
        "step_conv_err": step_conv_err,
    }
    return passed, report


def compute_channel_dict_metrics(
    u_channels: dict[str, np.ndarray],
    t_charge: np.ndarray,
) -> dict[str, float]:
    """Compute max_slew, max_boundary, and max_bw_leak across all Round 2 control channels."""
    max_slew = 0.0
    max_boundary = 0.0
    max_bw_leak = 0.0
    dt_mean = float(np.mean(np.diff(t_charge)))
    for ch in u_channels.values():
        grad = np.gradient(ch, t_charge)
        diff_slew = np.diff(ch) / np.diff(t_charge)
        slew_ch = max(float(np.max(np.abs(grad))), float(np.max(np.abs(diff_slew))))
        max_slew = max(max_slew, slew_ch)
        max_boundary = max(max_boundary, float(abs(ch[0])), float(abs(ch[-1])))

        n_pad = 4 * len(ch)
        fft_vals = np.fft.rfft(ch, n=n_pad)
        power = np.abs(fft_vals) ** 2
        total_power = float(np.sum(power))
        if total_power > 1e-15:
            freqs_hz = np.fft.rfftfreq(n_pad, d=dt_mean)
            omega = 2.0 * np.pi * freqs_hz
            leak = float(np.sum(power[omega > OMEGA_CUT]) / total_power)
            max_bw_leak = max(max_bw_leak, leak)

    return {
        "max_slew": max_slew,
        "max_boundary": max_boundary,
        "max_bw_leak": max_bw_leak,
    }


def validate_round2(
    sim_result: dict[str, Any],
    *,
    check_op_norm: bool = True,
    check_convergence: bool = True,
    check_bandwidth: bool = True,
    passive_hold: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """
    Strict Round 2 validator enforcing quantum state validity, smoothness, bandwidth,
    operator-norm charging budget ||V(t)||_op <= N * Omega_max, and 2x step convergence.
    """
    failures: list[str] = []
    states = list(sim_result.get("states_charge", [])) + list(sim_result.get("states_hold", []))
    if not states:
        return False, {"failures": ["No density matrix states present in sim_result."]}

    max_herm_err = 0.0
    max_trace_err = 0.0
    min_eigval = np.inf
    for rho in states:
        M = rho.full()
        max_herm_err = max(max_herm_err, float(np.max(np.abs(M - M.conj().T))))
        max_trace_err = max(max_trace_err, float(abs(np.trace(M) - 1.0)))
        M_herm = 0.5 * (M + M.conj().T)
        min_eigval = min(min_eigval, float(np.min(np.linalg.eigvalsh(M_herm))))

    if max_herm_err >= 1e-6:
        failures.append(f"Hermiticity error {max_herm_err:.3e} >= 1e-6")
    if max_trace_err >= 1e-6:
        failures.append(f"Trace error {max_trace_err:.3e} >= 1e-6")
    if min_eigval < -1e-6:
        failures.append(f"Minimum eigenvalue {min_eigval:.3e} < -1e-6")

    cfg = sim_result["config"]
    m = sim_result["metrics"]
    u_channels = sim_result["u_channels"]
    t_charge = sim_result["t_charge"]

    ch_metrics = compute_channel_dict_metrics(u_channels, t_charge)
    max_slew = ch_metrics["max_slew"]
    max_boundary = ch_metrics["max_boundary"]
    max_bw_leak = ch_metrics["max_bw_leak"]

    if max_slew > SLEW_MAX + 1e-6:
        failures.append(f"Control slew rate {max_slew:.4f} > SLEW_MAX ({SLEW_MAX})")
    if max_boundary > 1e-3:
        failures.append(f"Boundary discontinuity max(|u(0)|, |u(T)|) = {max_boundary:.4e} > 1e-3")
    if check_bandwidth and max_bw_leak >= 0.01:
        failures.append(f"High-frequency bandwidth leakage {max_bw_leak:.4f} >= 0.01 (above omega={OMEGA_CUT})")

    # Operator-norm charging budget check: ||V(t)||_op <= N * Omega_max
    max_V_op_norm = float(m["max_V_op_norm"])
    op_norm_budget = float(m["op_norm_budget"])
    if check_op_norm and max_V_op_norm > op_norm_budget + 1e-5:
        failures.append(
            f"Operator-norm budget violated: max ||V(t)||_op = {max_V_op_norm:.6f} > {op_norm_budget:.6f}"
        )

    # Strict Euclidean norm check for J=0 sxy baseline
    if cfg["model"] == "none" and cfg["drive_mode"] == "sxy":
        ux = u_channels.get("sx", np.zeros_like(t_charge))
        uy = u_channels.get("sy", np.zeros_like(t_charge))
        max_vec = float(np.max(np.sqrt(ux ** 2 + uy ** 2)))
        if max_vec > OMEGA_MAX + 1e-6:
            failures.append(f"J=0 sxy vector norm {max_vec:.6f} > OMEGA_MAX ({OMEGA_MAX})")

    # Passive hold check
    if passive_hold and bool(cfg.get("hold_drive_active", False)):
        failures.append("Passive hold violated: hold_drive_active=True")

    # 2x convergence check
    step_conv_err = 0.0
    if check_convergence:
        fn = sim_result.get("channel_fn")
        if fn is None:
            failures.append("Convergence check requested, but channel_fn is unavailable.")
        else:
            fine = simulate_round2(
                fn,
                cfg["T_charge"],
                n_qubits=cfg["n_qubits"],
                noise_mode=cfg["noise_mode"],
                model=cfg["model"],
                topology=cfg["topology"],
                Delta=cfg["Delta"],
                drive_mode=cfg["drive_mode"],
                dynamic_J=cfg["dynamic_J"],
                static_int_amp=cfg["static_int_amp"],
                gamma_1=cfg["gamma_1"],
                gamma_phi=cfg["gamma_phi"],
                tau_hold=cfg["tau_hold"],
                n_charge=2 * int(cfg["n_charge"]),
                n_hold=2 * int(cfg["n_hold"]),
                rtol=min(cfg["rtol"] * 0.1, 1e-7),
                atol=min(cfg["atol"] * 0.1, 1e-9),
                detunings=sim_result.get("detunings"),
                amp_scale=cfg["amp_scale"],
                bond_scales=sim_result.get("bond_scales"),
                compute_entanglement=False,
                store_states=False,
            )
            m_f = fine["metrics"]
            for key in ("W_end", "W_hold", "W_max"):
                v_f = float(m_f[key])
                v_c = float(m[key])
                rel = abs(v_f - v_c) / max(abs(v_f), 1e-3)
                step_conv_err = max(step_conv_err, rel)
            if step_conv_err >= 0.005:
                failures.append(f"Step convergence error {step_conv_err:.5f} >= 0.005 (0.5%)")

    passed = len(failures) == 0
    report = {
        "passed": passed,
        "failures": failures,
        "max_herm_err": max_herm_err,
        "max_trace_err": max_trace_err,
        "min_eigval": min_eigval,
        "max_slew": max_slew,
        "max_boundary": max_boundary,
        "max_bw_leak": max_bw_leak,
        "max_V_op_norm": max_V_op_norm,
        "op_norm_budget": op_norm_budget,
        "step_conv_err": step_conv_err,
    }
    return passed, report


def _check_states_validity(states: list[Any]) -> tuple[list[str], float, float, float]:
    failures: list[str] = []
    if not states:
        return ["No density matrix states present."], 0.0, 0.0, 0.0
    max_herm_err = 0.0
    max_trace_err = 0.0
    min_eigval = np.inf
    for rho in states:
        M = rho.full()
        max_herm_err = max(max_herm_err, float(np.max(np.abs(M - M.conj().T))))
        max_trace_err = max(max_trace_err, float(abs(np.trace(M) - 1.0)))
        M_herm = 0.5 * (M + M.conj().T)
        min_eigval = min(min_eigval, float(np.min(np.linalg.eigvalsh(M_herm))))
    if max_herm_err >= 1e-6:
        failures.append(f"Hermiticity error {max_herm_err:.3e} >= 1e-6")
    if max_trace_err >= 1e-6:
        failures.append(f"Trace error {max_trace_err:.3e} >= 1e-6")
    if min_eigval < -1e-6:
        failures.append(f"Minimum eigenvalue {min_eigval:.3e} < -1e-6")
    return failures, max_herm_err, max_trace_err, float(min_eigval)


def validate_hold_stabilization(
    sim_result: dict[str, Any],
    *,
    max_hold_amp: float = OMEGA_MAX,
    max_hold_slew: float = SLEW_MAX,
    check_bandwidth: bool = True,
    check_convergence: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Validate Round 3 Exp 2 hybrid-noise DFS charging + active/passive hold stabilization."""
    from sim_r3 import simulate_leaky_dfs_protocol

    states = list(sim_result.get("states_charge", [])) + list(sim_result.get("states_hold", []))
    failures, max_herm_err, max_trace_err, min_eigval = _check_states_validity(states)

    cfg = sim_result["config"]
    m = sim_result["metrics"]
    u_hold = sim_result.get("u_hold") or {}
    t_hold = sim_result["t_hold"]

    max_slew = 0.0
    max_boundary = 0.0
    max_bw_leak = 0.0
    if u_hold:
        cm = compute_channel_dict_metrics(u_hold, t_hold)
        max_slew = cm["max_slew"]
        max_boundary = cm["max_boundary"]
        max_bw_leak = cm["max_bw_leak"]
        if m["max_hold_amp"] > max_hold_amp + 1e-5:
            failures.append(f"Hold amplitude {m['max_hold_amp']:.6f} > max_hold_amp ({max_hold_amp})")
        if max_slew > max_hold_slew + 1e-5:
            failures.append(f"Hold slew rate {max_slew:.4f} > max_hold_slew ({max_hold_slew})")
        if max_boundary > 1e-3:
            failures.append(f"Hold boundary discontinuity {max_boundary:.4e} > 1e-3")
        if check_bandwidth and max_bw_leak >= 0.01:
            failures.append(f"Hold bandwidth leakage {max_bw_leak:.4f} >= 0.01 (above omega={OMEGA_CUT})")

    step_conv_err = 0.0
    if check_convergence:
        fine = simulate_leaky_dfs_protocol(
            sim_result.get("charge_channel_fn"),
            cfg["T_charge"],
            sim_result.get("hold_fn"),
            cfg["tau_hold"],
            n_qubits=cfg["n_qubits"],
            charge_model=cfg["charge_model"],
            charge_topology=cfg["charge_topology"],
            charge_drive_mode=cfg["charge_drive_mode"],
            rho_init_override=sim_result.get("rho_init_override"),
            hold_mode=cfg["hold_mode"],
            gamma_col_1=cfg["gamma_col_1"],
            gamma_col_phi=cfg["gamma_col_phi"],
            leak_ratio=cfg["leak_ratio"],
            detunings=sim_result.get("detunings"),
            n_charge=max(2, 2 * int(cfg["n_charge"])),
            n_hold=2 * int(cfg["n_hold"]),
            rtol=min(cfg["rtol"] * 0.1, 1e-7),
            atol=min(cfg["atol"] * 0.1, 1e-9),
            store_states=False,
        )
        m_f = fine["metrics"]
        for key in ("W_end", "W_hold"):
            rel = abs(float(m_f[key]) - float(m[key])) / max(abs(float(m_f[key])), 1e-3)
            step_conv_err = max(step_conv_err, rel)
        if step_conv_err >= 0.005:
            failures.append(f"Step convergence error {step_conv_err:.5f} >= 0.005")

    passed = len(failures) == 0
    return passed, {
        "passed": passed,
        "failures": failures,
        "max_herm_err": max_herm_err,
        "max_trace_err": max_trace_err,
        "min_eigval": min_eigval,
        "max_slew": max_slew,
        "max_boundary": max_boundary,
        "max_bw_leak": max_bw_leak,
        "step_conv_err": step_conv_err,
    }


def validate_dicke_simulation(
    sim_result: dict[str, Any],
    *,
    max_detuning: float = 2.5,
    max_fock_tail: float = 1e-4,
    check_fock_convergence: bool = True,
    check_step_convergence: bool = True,
    check_bandwidth: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """
    Validate Round 3 Exp 3 open Dicke / Tavis-Cummings cavity battery:
    - Hermiticity, Trace, PSD on joint charging states and reduced battery hold states
    - Smoothness and amplitude limit on cavity detuning control delta_c(t)
    - Fock truncation convergence: tail pop < 1e-4 and n_fock+4 agrees within 0.5%
    - Time-step convergence: 2x grid agrees within 0.5%
    """
    from sim_r3 import simulate_dicke_battery

    states = list(sim_result.get("states_charge", [])) + list(sim_result.get("states_hold", []))
    failures, max_herm_err, max_trace_err, min_eigval = _check_states_validity(states)

    cfg = sim_result["config"]
    m = sim_result["metrics"]
    delta_c = np.asarray(sim_result["delta_c"], dtype=float)
    t_charge = sim_result["t_charge"]

    max_slew = 0.0
    max_bw_leak = 0.0
    if np.max(np.abs(delta_c)) > 0.0:
        cm = compute_channel_dict_metrics({"delta_c": delta_c}, t_charge)
        max_slew = cm["max_slew"]
        max_bw_leak = cm["max_bw_leak"]
        if float(np.max(np.abs(delta_c))) > max_detuning + 1e-5:
            failures.append(f"Cavity detuning {float(np.max(np.abs(delta_c))):.4f} > max_detuning ({max_detuning})")
        if max_slew > SLEW_MAX + 1e-5:
            failures.append(f"Detuning slew rate {max_slew:.4f} > SLEW_MAX ({SLEW_MAX})")
        if cm["max_boundary"] > 1e-3:
            failures.append(f"Detuning boundary discontinuity {cm['max_boundary']:.4e} > 1e-3")
        if check_bandwidth and max_bw_leak >= 0.01:
            failures.append(f"Detuning bandwidth leakage {max_bw_leak:.4f} >= 0.01")

    fock_tail_pop = float(m["fock_tail_pop"])
    fock_conv_err = 0.0
    if check_fock_convergence:
        if fock_tail_pop >= max_fock_tail:
            failures.append(f"Fock top-level tail population {fock_tail_pop:.3e} >= {max_fock_tail:.1e}")
        more_fock = simulate_dicke_battery(
            sim_result.get("detuning_fn"),
            cfg["T_charge"],
            n_qubits=cfg["n_qubits"],
            n_fock=int(cfg["n_fock"]) + 4,
            model=cfg["model"],
            g_eff=cfg["g_eff"],
            kappa=cfg["kappa"],
            gamma_1=cfg["gamma_1"],
            gamma_phi=cfg["gamma_phi"],
            tau_hold=cfg["tau_hold"],
            basis_mode=cfg["basis_mode"],
            qubit_noise=cfg["qubit_noise"],
            n_charge=cfg["n_charge"],
            n_hold=cfg["n_hold"],
            rtol=cfg["rtol"],
            atol=cfg["atol"],
            store_states=False,
        )
        m_f = more_fock["metrics"]
        for key in ("W_end", "W_hold", "W_max", "P_avg"):
            rel = abs(float(m_f[key]) - float(m[key])) / max(abs(float(m_f[key])), 1e-3)
            fock_conv_err = max(fock_conv_err, rel)
        if fock_conv_err >= 0.005:
            failures.append(f"Fock convergence error (N_fock+4) {fock_conv_err:.5f} >= 0.005")

    step_conv_err = 0.0
    if check_step_convergence:
        fine = simulate_dicke_battery(
            sim_result.get("detuning_fn"),
            cfg["T_charge"],
            n_qubits=cfg["n_qubits"],
            n_fock=cfg["n_fock"],
            model=cfg["model"],
            g_eff=cfg["g_eff"],
            kappa=cfg["kappa"],
            gamma_1=cfg["gamma_1"],
            gamma_phi=cfg["gamma_phi"],
            tau_hold=cfg["tau_hold"],
            basis_mode=cfg["basis_mode"],
            qubit_noise=cfg["qubit_noise"],
            n_charge=2 * int(cfg["n_charge"]),
            n_hold=2 * int(cfg["n_hold"]),
            rtol=min(cfg["rtol"] * 0.1, 1e-7),
            atol=min(cfg["atol"] * 0.1, 1e-9),
            store_states=False,
        )
        m_s = fine["metrics"]
        for key in ("W_end", "W_hold", "W_max"):
            rel = abs(float(m_s[key]) - float(m[key])) / max(abs(float(m_s[key])), 1e-3)
            step_conv_err = max(step_conv_err, rel)
        if step_conv_err >= 0.005:
            failures.append(f"Step convergence error {step_conv_err:.5f} >= 0.005")

    passed = len(failures) == 0
    return passed, {
        "passed": passed,
        "failures": failures,
        "max_herm_err": max_herm_err,
        "max_trace_err": max_trace_err,
        "min_eigval": min_eigval,
        "max_slew": max_slew,
        "max_bw_leak": max_bw_leak,
        "fock_tail_pop": fock_tail_pop,
        "fock_conv_err": fock_conv_err,
        "step_conv_err": step_conv_err,
    }


def validate_round4_thermo(
    sim_result: dict[str, Any],
    *,
    first_law_tol: float = 1e-5,
    check_convergence: bool = True,
    check_second_law: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """
    Validate Round 4 thermodynamic hold simulation:
    - Hermiticity, Trace == 1, PSD >= -1e-6 on all stored density matrices
    - Exact First-Law balance |Delta E_total - (W_ext + Q_total)| < first_law_tol
    - Optional Second-Law heat sign check (Q_total <= 1e-5, max_Qdot_pos <= 1e-4)
    - Optional 2x temporal grid & tighter ODE tolerance convergence (< 0.5% on W_hold and W_ext)
    """
    from sim_r4 import simulate_hold_thermo

    states = list(sim_result.get("states", []))
    failures, max_herm_err, max_trace_err, min_eigval = _check_states_validity(states)

    m = sim_result["metrics"]
    cfg = sim_result["config"]
    first_law_err = float(m["first_law_err"])
    if first_law_err >= first_law_tol:
        failures.append(f"First-Law error |Delta_E - (W_ext + Q)| = {first_law_err:.3e} >= {first_law_tol:.1e}")

    if check_second_law:
        q_tot = float(m["Q_total"])
        q_pos = float(m["max_Qdot_pos"])
        if q_tot > 1e-5:
            failures.append(f"Second-Law violation: total heat Q_total = {q_tot:.3e} > 1e-5")
        if q_pos > 1e-4:
            failures.append(f"Second-Law violation: max positive Qdot = {q_pos:.3e} > 1e-4")

    step_conv_err = 0.0
    if check_convergence:
        fine = simulate_hold_thermo(
            sim_result["rho_init"],
            sim_result["H_B_real"],
            sim_result["H_B_mat"],
            sim_result["H_B_eigvals"],
            sim_result["H_gap"],
            tau_hold=cfg["tau_hold"],
            tau_ramp=cfg["tau_ramp"],
            n_qubits=cfg["n_qubits"],
            gamma_col_1=cfg["gamma_col_1"],
            gamma_col_phi=cfg["gamma_col_phi"],
            leak_ratio=cfg["leak_ratio"],
            me_mode=cfg["me_mode"],
            global_cluster_tol=cfg["global_cluster_tol"],
            include_z_relax=cfg["include_z_relax"],
            n_ramp=2 * int(cfg["n_ramp"]) - 1,
            n_flat=2 * int(cfg["n_flat"]) - 1,
            rtol=min(float(cfg["rtol"]) * 0.1, 1e-9),
            atol=min(float(cfg["atol"]) * 0.1, 1e-11),
            store_states=False,
        )
        m_f = fine["metrics"]
        step_conv_err = max(
            step_conv_err,
            abs(float(m_f["W_hold"]) - float(m["W_hold"])) / max(abs(float(m_f["W_hold"])), 1e-2),
            abs(float(m_f["W_ext"]) - float(m["W_ext"])) / max(abs(float(m_f["W_ext"])), 1e-2),
        )
        if step_conv_err >= 0.005:
            failures.append(f"Step convergence error {step_conv_err:.5f} >= 0.005")

    passed = len(failures) == 0
    return passed, {
        "passed": passed,
        "failures": failures,
        "max_herm_err": max_herm_err,
        "max_trace_err": max_trace_err,
        "min_eigval": min_eigval,
        "first_law_err": first_law_err,
        "step_conv_err": step_conv_err,
    }


def validate_round5_kms(
    sim_result: dict[str, Any],
    *,
    first_law_tol: float = 1e-5,
    check_convergence: bool = True,
    check_second_law: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """
    Validate Round 5 finite-temperature KMS hold simulation:
    - Hermiticity, Trace == 1, PSD >= -1e-6
    - Exact First-Law balance |Delta E - (W_ext + Q_total)| < first_law_tol
    - Spohn Second Law: Sigma_total = Delta S_vN - beta Q >= -1e-5 (and Q <= 1e-5 at T=0)
    - 2x temporal grid + tighter ODE tolerance convergence (< 0.5% on W_hold and W_ext)
    """
    from sim_r5 import simulate_hold_kms

    states = list(sim_result.get("states", []))
    failures, max_herm_err, max_trace_err, min_eigval = _check_states_validity(states)

    m = sim_result["metrics"]
    cfg = sim_result["config"]
    first_law_err = float(m["first_law_err"])
    if first_law_err >= first_law_tol:
        failures.append(f"First-Law error {first_law_err:.3e} >= {first_law_tol:.1e}")

    if check_second_law:
        sig_tot = float(m["Sigma_total"])
        min_step = float(m["min_sigma_step"])
        if sig_tot < -1e-5:
            failures.append(f"Second-Law / Spohn violation: Sigma_total = {sig_tot:.3e} < -1e-5")
        if min_step < -1e-4:
            failures.append(f"Second-Law / Spohn step violation: min_sigma_step = {min_step:.3e} < -1e-4")

    step_conv_err = 0.0
    if check_convergence:
        fine = simulate_hold_kms(
            sim_result["rho_init"],
            sim_result["H_B_real"],
            sim_result["H_B_mat"],
            sim_result["H_B_eigvals"],
            sim_result["H_gap"],
            tau_hold=cfg["tau_hold"],
            n_qubits=cfg["n_qubits"],
            gamma_col_1=cfg["gamma_col_1"],
            gamma_col_phi=cfg["gamma_col_phi"],
            leak_ratio=cfg["leak_ratio"],
            T_ratio=cfg["T_ratio"],
            phi_spectrum=cfg["phi_spectrum"],
            me_mode=cfg["me_mode"],
            cluster_tol=cfg["cluster_tol"],
            include_finite_phi=cfg["include_finite_phi"],
            n_steps=2 * int(cfg["n_steps"]) - 1,
            rtol=min(float(cfg["rtol"]) * 0.1, 1e-9),
            atol=min(float(cfg["atol"]) * 0.1, 1e-11),
            store_states=False,
        )
        m_f = fine["metrics"]
        step_conv_err = max(
            abs(float(m_f["W_hold"]) - float(m["W_hold"])) / max(abs(float(m_f["W_hold"])), 1e-2),
            abs(float(m_f["W_ext"]) - float(m["W_ext"])) / max(abs(float(m_f["W_ext"])), 1e-2),
        )
        if step_conv_err >= 0.005:
            failures.append(f"Step convergence error {step_conv_err:.5f} >= 0.005")

    passed = len(failures) == 0
    return passed, {
        "passed": passed,
        "failures": failures,
        "max_herm_err": max_herm_err,
        "max_trace_err": max_trace_err,
        "min_eigval": min_eigval,
        "first_law_err": first_law_err,
        "step_conv_err": step_conv_err,
    }


def validate_round5_cycle(
    sim_result: dict[str, Any],
    *,
    first_law_tol: float = 1e-5,
    check_op_norm: bool = True,
    check_bandwidth: bool = True,
    check_convergence: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """
    Validate Round 5 end-to-end 5-stage physical battery cycle:
    - Hermiticity, Trace == 1, PSD >= -1e-6 on states across all 5 stages
    - Control smoothness, endpoint zeroing, bandwidth (<1%), and ||V(t)||_op <= N * Omega_max
      for BOTH Charge and Discharge pulses
    - Exact cycle-wide & per-stage First Law (< 1e-5) and Spohn Second Law during Hold (Sigma_hold >= -1e-5)
    - 2x temporal grid convergence (< 0.5% on W_extracted, W_charge, W_hold_erg)
    """
    from sim_r5 import simulate_full_battery_cycle

    states = list(sim_result.get("states", []))
    failures, max_herm_err, max_trace_err, min_eigval = _check_states_validity(states)

    m = sim_result["metrics"]
    cfg = sim_result["config"]
    n_q = int(cfg["n_qubits"])
    budget = float(n_q) * OMEGA_MAX

    if check_op_norm:
        if float(m["max_V_charge_op"]) > budget + 1e-5:
            failures.append(f"Charge op-norm {m['max_V_charge_op']:.5f} > budget {budget:.2f}")
        if float(m["max_V_dis_op"]) > budget + 1e-5:
            failures.append(f"Discharge op-norm {m['max_V_dis_op']:.5f} > budget {budget:.2f}")

    for lbl, u_dict, t_arr in [
        ("charge", sim_result["u_charge"], sim_result["t_charge"]),
        ("discharge", sim_result["u_dis"], sim_result["t_dis"]),
    ]:
        cm = compute_channel_dict_metrics(u_dict, t_arr)
        if cm["max_slew"] > SLEW_MAX + 1e-5:
            failures.append(f"{lbl} slew {cm['max_slew']:.4f} > SLEW_MAX ({SLEW_MAX})")
        if cm["max_boundary"] > 1e-3:
            failures.append(f"{lbl} boundary discontinuity {cm['max_boundary']:.4e} > 1e-3")
        if check_bandwidth and cm["max_bw_leak"] >= 0.01:
            failures.append(f"{lbl} bandwidth leak {cm['max_bw_leak']:.4f} >= 0.01")

    fl_err = float(m["first_law_err"])
    if fl_err >= first_law_tol:
        failures.append(f"Cycle/stage First-Law error {fl_err:.3e} >= {first_law_tol:.1e}")
    if float(m["Sigma_hold"]) < -1e-5:
        failures.append(f"Hold Spohn entropy production {m['Sigma_hold']:.3e} < -1e-5")

    step_conv_err = 0.0
    if check_convergence:
        fine = simulate_full_battery_cycle(
            sim_result["charge_fn"],
            cfg["T_charge"],
            sim_result["discharge_fn"],
            cfg["T_dis"],
            n_qubits=n_q,
            charge_drive_mode=cfg["charge_drive_mode"],
            dis_drive_mode=cfg["dis_drive_mode"],
            H_gap=sim_result["H_gap"],
            tau_ramp=cfg["tau_ramp"],
            tau_hold=cfg["tau_hold"],
            detunings=sim_result["detunings"],
            gamma_col_1=cfg["gamma_col_1"],
            gamma_col_phi=cfg["gamma_col_phi"],
            leak_ratio=cfg["leak_ratio"],
            T_ratio=cfg["T_ratio"],
            phi_spectrum=cfg["phi_spectrum"],
            hold_me_mode=cfg["hold_me_mode"],
            cluster_tol=cfg["cluster_tol"],
            n_charge=2 * int(cfg["n_charge"]) - 1,
            n_ramp=2 * int(cfg["n_ramp"]) - 1,
            n_hold=2 * int(cfg["n_hold"]) - 1,
            n_dis=2 * int(cfg["n_dis"]) - 1,
            rtol=min(float(cfg["rtol"]) * 0.1, 1e-9),
            atol=min(float(cfg["atol"]) * 0.1, 1e-11),
            store_states=False,
        )
        mf = fine["metrics"]
        for key in ("W_charge", "W_extracted", "W_hold_erg"):
            rel = abs(float(mf[key]) - float(m[key])) / max(abs(float(mf[key])), 1e-2)
            step_conv_err = max(step_conv_err, rel)
        if step_conv_err >= 0.005:
            failures.append(f"Cycle 2x convergence error {step_conv_err:.5f} >= 0.005")

    passed = len(failures) == 0
    return passed, {
        "passed": passed,
        "failures": failures,
        "max_herm_err": max_herm_err,
        "max_trace_err": max_trace_err,
        "min_eigval": min_eigval,
        "first_law_err": fl_err,
        "step_conv_err": step_conv_err,
    }


def validate_round6_rtn(
    rtn_result: dict[str, Any],
    *,
    first_law_tol: float = 1e-5,
    mesolve_tol: float = 1e-6,
    check_mesolve_match: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """
    Validate Round 6 non-Markovian RTN ensemble simulation:
    - Hermiticity, Trace == 1, PSD >= -1e-6 on ensemble-averaged rho_bar and trajectory 0 states
    - Exact trajectory-level First Law max_first_law_err < first_law_tol
    - Ergotropy convexity: W(rho_bar) <= mean(W(rho^(alpha))) + 1e-6
    - Optional QuTiP `mesolve` cross-check on trajectory 0 piecewise jump schedule (< mesolve_tol)
    """
    import qutip as qt

    states = [rtn_result["rho_bar"]]
    traj0 = rtn_result.get("traj0")
    if traj0 and traj0.get("seg_states"):
        states.extend(traj0["seg_states"])
    failures, max_herm_err, max_trace_err, min_eigval = _check_states_validity(states)

    m = rtn_result["metrics"]
    fl_err = float(m["max_first_law_err"])
    if fl_err >= first_law_tol:
        failures.append(f"RTN trajectory First-Law error {fl_err:.3e} >= {first_law_tol:.1e}")

    conv_gap = float(m["W_bar"] - m["W_single_mean"])
    if conv_gap > 1e-6:
        failures.append(f"Ergotropy convexity violation: W_bar - W_single_mean = {conv_gap:.3e} > 1e-6")

    mesolve_err = 0.0
    if check_mesolve_match and traj0 is not None:
        rho_cur = rtn_result["rho_init"]
        t_edges = traj0["t_edges"]
        c_amp = traj0["c_amp"]
        opts = {"atol": 1e-10, "rtol": 1e-8, "nsteps": 30000, "store_states": True}
        for s_idx, H_seg in enumerate(traj0["seg_Hs"]):
            dt = float(t_edges[s_idx + 1] - t_edges[s_idx])
            if dt <= 0.0:
                continue
            res = qt.mesolve(H_seg, rho_cur, [0.0, dt], c_ops=c_amp, options=opts)
            rho_cur = res.states[-1]
        mesolve_err = float(np.max(np.abs((rho_cur - traj0["rho_end"]).full())))
        if mesolve_err >= mesolve_tol:
            failures.append(f"RTN expm_multiply vs mesolve mismatch {mesolve_err:.3e} >= {mesolve_tol:.1e}")

    passed = len(failures) == 0
    return passed, {
        "passed": passed,
        "failures": failures,
        "max_herm_err": max_herm_err,
        "max_trace_err": max_trace_err,
        "min_eigval": min_eigval,
        "first_law_err": fl_err,
        "mesolve_err": mesolve_err,
    }


def validate_round7_cavity(
    sim_result: dict[str, Any],
    *,
    first_law_tol: float = 1e-5,
    fock_tail_tol: float = 1e-4,
    fock_conv_tol: float = 1e-5,
    check_fock_conv: bool = True,
    check_step_conv: bool = True,
    check_second_law: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """
    Validate Round 7 explicit Cavity-Dimer QED simulation:
    - Hermiticity, Trace == 1, PSD >= -1e-6
    - Fock truncation tail max_fock_tail < fock_tail_tol
    - First-Law error < first_law_tol
    - Spohn Second Law Sigma_total >= -1e-5 (when check_second_law=True)
    - Fock cutoff convergence (N_fock vs N_fock + 2 observable diff < fock_conv_tol)
    - 2x temporal grid convergence (< 0.5% on W_hold)
    """
    from sim_r7 import simulate_cavity_dimer_hold

    states = list(sim_result.get("states", []))
    failures, max_herm_err, max_trace_err, min_eigval = _check_states_validity(states)

    m = sim_result["metrics"]
    cfg = sim_result["config"]
    fl_err = float(m["first_law_err"])
    if fl_err >= first_law_tol:
        failures.append(f"Cavity First-Law error {fl_err:.3e} >= {first_law_tol:.1e}")

    fock_tail = float(m["max_fock_tail"])
    if fock_tail >= fock_tail_tol:
        failures.append(f"Cavity Fock tail {fock_tail:.3e} >= {fock_tail_tol:.1e}")

    if check_second_law and float(m["Sigma_total"]) < -1e-5:
        failures.append(f"Cavity Spohn entropy violation: Sigma_total = {m['Sigma_total']:.3e} < -1e-5")

    fock_conv_err = 0.0
    step_conv_err = 0.0
    if check_fock_conv:
        larger = simulate_cavity_dimer_hold(
            sim_result["rho_q_init"],
            n_qubits=cfg["n_qubits"],
            n_fock=int(cfg["n_fock"]) + 2,
            tau_hold=cfg["tau_hold"],
            g0=cfg["g0"],
            delta_g_vec=cfg["delta_g_vec"],
            Delta_c=cfg["Delta_c"],
            kappa=cfg["kappa"],
            J_gap=cfg["J_gap"],
            Delta_gap=cfg["Delta_gap"],
            J_cross_ratio=cfg["J_cross_ratio"],
            detunings=cfg["detunings"],
            gamma_1_loc=cfg["gamma_1_loc"],
            gamma_phi_loc=cfg["gamma_phi_loc"],
            T_ratio=cfg["T_ratio"],
            phi_spectrum=cfg["phi_spectrum"],
            me_mode=cfg["me_mode"],
            cluster_tol=cfg["cluster_tol"],
            n_steps=cfg["n_steps"],
            rtol=cfg["rtol"],
            atol=cfg["atol"],
            store_states=False,
        )
        fock_conv_err = max(
            abs(float(larger["metrics"]["W_hold"]) - float(m["W_hold"])),
            abs(float(larger["metrics"]["E_hold"]) - float(m["E_hold"])),
        )
        if fock_conv_err >= fock_conv_tol:
            failures.append(f"Fock cutoff convergence error {fock_conv_err:.3e} >= {fock_conv_tol:.1e}")

    if check_step_conv:
        fine = simulate_cavity_dimer_hold(
            sim_result["rho_q_init"],
            n_qubits=cfg["n_qubits"],
            n_fock=cfg["n_fock"],
            tau_hold=cfg["tau_hold"],
            g0=cfg["g0"],
            delta_g_vec=cfg["delta_g_vec"],
            Delta_c=cfg["Delta_c"],
            kappa=cfg["kappa"],
            J_gap=cfg["J_gap"],
            Delta_gap=cfg["Delta_gap"],
            J_cross_ratio=cfg["J_cross_ratio"],
            detunings=cfg["detunings"],
            gamma_1_loc=cfg["gamma_1_loc"],
            gamma_phi_loc=cfg["gamma_phi_loc"],
            T_ratio=cfg["T_ratio"],
            phi_spectrum=cfg["phi_spectrum"],
            me_mode=cfg["me_mode"],
            cluster_tol=cfg["cluster_tol"],
            n_steps=2 * int(cfg["n_steps"]) - 1,
            rtol=min(float(cfg["rtol"]) * 0.1, 1e-9),
            atol=min(float(cfg["atol"]) * 0.1, 1e-11),
            store_states=False,
        )
        step_conv_err = abs(float(fine["metrics"]["W_hold"]) - float(m["W_hold"])) / max(abs(float(fine["metrics"]["W_hold"])), 1e-2)
        if step_conv_err >= 0.005:
            failures.append(f"Cavity 2x step convergence error {step_conv_err:.5f} >= 0.005")

    passed = len(failures) == 0
    return passed, {
        "passed": passed,
        "failures": failures,
        "max_herm_err": max_herm_err,
        "max_trace_err": max_trace_err,
        "min_eigval": min_eigval,
        "first_law_err": fl_err,
        "fock_tail": fock_tail,
        "fock_conv_err": fock_conv_err,
        "step_conv_err": step_conv_err,
    }


def validate_round8_subspace(
    sim_result: dict[str, Any],
    *,
    first_law_tol: float = 1e-5,
    fock_tail_tol: float = 1e-4,
    herm_tol: float = 1e-6,
    trace_tol: float = 1e-6,
    psd_tol: float = -1e-6,
    ref_metrics: dict[str, Any] | None = None,
    ref_tol: float = 1e-5,
) -> tuple[bool, dict[str, Any]]:
    """
    Validate Round 8 excitation-truncated subspace simulation:
    - Hermiticity, Trace == 1, PSD >= -1e-6
    - Fock truncation tail max_fock_tail < fock_tail_tol
    - First-Law error |Delta E - (W_all + Q)| < first_law_tol
    - Optional 1-to-1 comparison against full Hilbert-space reference (< ref_tol)
    """
    m = sim_result["metrics"]
    failures: list[str] = []

    fl_err = float(m["first_law_err"])
    if fl_err >= first_law_tol:
        failures.append(f"R8 First-Law error {fl_err:.3e} >= {first_law_tol:.1e}")

    ftail = float(m.get("max_fock_tail", 0.0))
    if ftail >= fock_tail_tol:
        failures.append(f"R8 Fock tail {ftail:.3e} >= {fock_tail_tol:.1e}")

    herm = float(m.get("herm_err", 0.0))
    tr_err = float(m.get("trace_err", 0.0))
    min_ev = float(m.get("min_eigval", 0.0))
    if herm >= herm_tol:
        failures.append(f"R8 Hermiticity error {herm:.3e} >= {herm_tol:.1e}")
    if tr_err >= trace_tol:
        failures.append(f"R8 Trace error {tr_err:.3e} >= {trace_tol:.1e}")
    if min_ev < psd_tol:
        failures.append(f"R8 PSD violation min_eigval = {min_ev:.3e} < {psd_tol:.1e}")

    ref_err = 0.0
    if ref_metrics is not None:
        for key in ("E_emit", "E_B_end"):
            if key in m and key in ref_metrics:
                ref_err = max(ref_err, abs(float(m[key]) - float(ref_metrics[key])))
        if ref_err >= ref_tol:
            failures.append(f"R8 subspace vs full-Hilbert mismatch {ref_err:.3e} >= {ref_tol:.1e}")

    passed = len(failures) == 0
    return passed, {
        "passed": passed,
        "failures": failures,
        "first_law_err": fl_err,
        "fock_tail": ftail,
        "herm_err": herm,
        "trace_err": tr_err,
        "min_eigval": min_ev,
        "ref_err": ref_err,
    }
