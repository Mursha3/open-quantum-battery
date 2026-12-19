# Open Quantum Battery: Thermodynamic Auditing and Antiferromagnetic Dimer Stabilization

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25416978.svg)](https://doi.org/10.5281/zenodo.25416978)

This repository is a numerical study of small open quantum batteries: 2 to 8 qubits that store energy while they interact with a noisy environment. Energy is stored in dark singlet pairs (dimers) that are protected by an antiferromagnetic exchange gap, and every step (charging, storage, discharge, transfer to a receiver) is checked against the first and second laws of thermodynamics. Eight rounds of simulation show which mechanisms survive realistic noise and full work accounting, and which popular shortcuts fail. All stored results can be checked with one command.

**Technical note:** [PDF](paper/technical_note.pdf), [LaTeX source](paper/technical_note.tex). Not peer reviewed.

| Key number | Value |
| :--- | :--- |
| Rounds completed | 8 |
| Unit tests | 45 / 45 pass |
| Validated records | 849 / 849 in 8 CSV tables |
| Largest first-law error | 7.44e-6, stored for the 705 records of Rounds 4–8 (limit 1e-5) |
| Smallest entropy production, Global ME with cavity | +0.0010, Rounds 7–8 (limit -1e-6) |
| Full storage cycle, 4 qubits, `T = 0.15`, hold time 6 | 2.433 extracted work, 67.1% round-trip efficiency |
| Storage time after which dimers beat an uncoupled battery | 1.69 to 2.09 |
| Work delivered to receiver qubits, noisy 4-qubit battery | 1.179, or 32.0% net of the charging work |

## Reproduce in one command

Python 3.12 or newer:

```bash
pip install -r requirements.txt
python verify_all.py
```

`verify_all.py` needs less than 90 seconds. It runs all 45 unit tests, checks the physics columns of all eight CSV tables, and checks that every report and figure is present. It exits with code 0 only if everything passes. It checks the **stored** tables and does not repeat the simulations. To recompute the numbers, run the scripts in [Recompute the results](#recompute-the-results).

**Units.** The code uses $\hbar = 1$ and a qubit splitting $\omega_0 = 2.0$, so one stored excitation (one full dimer) is worth 2.0 energy units. Temperature is given as $k_B T/\omega_0$. Times are in code units; some figure axes label them $\omega_0^{-1}$.

## Key Findings

### 1. A forbidden Purcell resonance, moved by the bright triplet

A dimer in its singlet state should not emit into a shared cavity. If the two qubits couple to the cavity with slightly different strength ($`g_k = g_0(1 \pm \delta g)`$), the singlet can leak when the cavity is tuned near $\Delta_c = -4J_{\mathrm{gap}}$. A bare two-level picture puts this leak at $-1.00$ (for $J_{\mathrm{gap}} = 0.25$). The cavity also couples strongly to the bright triplet, and this moves the leak. The effect follows from a 3-level non-Hermitian Hamiltonian in the basis $|S,0\rangle, |gg,1\rangle, |T_0,0\rangle$:

```math
H_{\mathrm{eff}}^{(3)} =
\begin{pmatrix}
0 & g_{\mathrm{eff}} & 0 \\
g_{\mathrm{eff}} & \Delta_c + 4J_{\mathrm{gap}} - i\kappa/2 & g_B \\
0 & g_B & 4J_{\mathrm{gap}}
\end{pmatrix},
\qquad
\Delta_c^\star = -4J_{\mathrm{gap}} + \frac{g_B^2}{4J_{\mathrm{gap}}}
```

with $`g_{\mathrm{eff}} = \sqrt{2}\,g_0\,\delta g`$ and $`g_B = \sqrt{2}\,g_0`$. At $\Delta_c^\star$ the lower mixed level of photon and bright triplet has the same energy as the singlet, so the singlet can leak.

- **Position.** For $g_0 = 0.30$ the formula gives $\Delta_c^\star = -0.82$. In all eight QuTiP scans at this coupling, the long-time leak rate peaks at the grid point $-0.82$ (next points: $-0.85$ and $-0.80$). The Global KMS master equation has its ergotropy minimum at the same point on a coarser grid.
- **Agreement.** The 3-level model reproduces the QuTiP singlet population at $\tau = 6$ with RMSE ≤ 1.65e-8. At $T = 0$ with cavity loss only, both describe the same one-excitation dynamics, so this is a consistency check of formula and code, not independent evidence.
- **Keep-out zone.** To keep 95% of the singlet at $\kappa = 0.20$, the model needs no forbidden zone up to a coupling asymmetry of 10%. At 15% the cavity must stay out of $\Delta_c$ from $-1.41$ to $-0.24$.

![Round 8, Stage 1: leak rate, singlet survival, Global and Local master equations, keep-out zone](r8_analytic_purcell_resonance.png)

*Figure 1. (a) Singlet leak rate against cavity detuning: QuTiP (points), 3-level model (blue line), bare 2-level model (red dashed line). (b) Singlet survival at τ = 6. (c) Stored ergotropy in the Global (green) and Local (orange) master equations. (d) Half-width of the keep-out zone against coupling asymmetry. Labels in all figures are in Polish.*

### 2. A work-free trigger, and sequential discharge for several dimers

A short differential detuning pulse commutes with the battery Hamiltonian and turns the dark singlet into the bright triplet. The energy then leaves through the cavity. With noise, the pulse itself costs or returns at most 5.6e-5 energy units of work.

- **Trapping.** If all dimers are triggered at once, part of the energy stays in dark states of the whole register. The simulated trapped shares are 33.48%, 40.07% and 48.62% for 2, 3 and 4 dimers. The exact Clebsch-Gordan values are 1/3, 2/5 and 17/35.
- **Reabsorption.** Triggering one dimer after another is not enough, because empty dimers absorb the next photon. Moving each empty dimer out of resonance solves this and raises the ideal emitted share from 72.1% to 94.4% (Round 7, 4 qubits).
- **Practical limit.** With noise, at most **3 dimers (6 qubits)** share one cavity above 60% net efficiency: 62.3% and 61.3% for detuning bandwidths of 10 and 15 $g_0$. Four dimers reach 53.4% to 56.4%.

Most of this limit comes from local noise during the longer sequence and from switching work. Frequency crowding alone is weaker: without noise, 4 dimers still emit 82.4% at the narrowest bandwidth ($5g_0$) and 89.9% at $25g_0$.

![Round 8, Stage 3: scaling to 4, 6 and 8 qubits with limited detuning bandwidth](r8_scaling_frequency_crowding.png)

*Figure 2. (a) Ideal emitted energy share for sequential discharge with detuning (green), without detuning (orange) and for simultaneous discharge (purple). (b, c) Effect of the detuning bandwidth without noise. (d) Emitted (solid) and net (dashed) efficiency with noise; the red line marks 60%.*

### 3. Battery to cavity to load: real work in the receiver, and control that tolerates charge noise

Emitted energy is not yet useful work. A receiver qubit holds extractable work (ergotropy) only when it is more than half excited: $W_{\mathrm{load}} = \omega_0 \max(0, 2p_e - 1)$.

- **Cavity used as a bus ($\kappa = 0.02$).** Without noise the receiver gets 94.9% of the stored energy as ergotropy. For a realistic 4-qubit battery after storage, the two receiver qubits reach $p_e = 0.686$ and $0.609$ and hold $1.179 \pm 0.047$ units of ergotropy: 32.5% of the charging work, or **32.0% net** of switching costs.
- **One-way cascaded link with fixed couplings.** At $\kappa_B = 0.20$ the receiver never passes $p_e = 0.405$, so it holds **zero** extractable work. A strongly damped battery cavity ($\kappa_B = 1.20$) reaches $p_e = 0.691$, above the $4e^{-2} = 0.541$ limit for exponential pulses. This last run is preliminary, see [Limitations](#limitations--physical-scope).
- **Jointly robust pulses.** Pulses optimized for detuning errors and exchange noise together keep the spread of extracted work at least 2 times smaller than the Round 6 passive battery up to $\delta J$ = **18.83%**, compared with 12.75% for the Round 6 pulses. The price is 46% more gate time and 1.4 to 3.9 percentage points of efficiency.

![Round 8, Stage 2: transfer of ergotropy from the battery to receiver qubits](r8_battery_to_load_ergotropy.png)

*Figure 3. (a) Excited population of one receiver qubit for the cavity bus (green, blue) and the cascaded link (red). (b) Best population in the cascaded link; the purple points are the preliminary strongly damped runs. (c) Ideal sequential transfer from two dimers. (d) End-to-end efficiency of the noisy 4-qubit battery. The two bars on the right (67.1%) are emitted energy and direct 2-qubit discharge, not work in a receiver.*

## Results by round

| Round | What was tested | What survived | What failed |
| :---: | :--- | :--- | :--- |
| [1](REPORT.md) | Pulse shapes, 4 qubits, local noise | Circularly polarized pulses improve the project score by 54% over resonant π pulses | No many-body advantage for isotropic XXZ coupling |
| [2](REPORT_ROUND2.md) | Strict limit on control strength, scaling, dark states | All-to-all pair control gives 1.27 times more power; dark states keep 96% at τ = 6 | Power never scales faster than linearly with size; 10% exchange disorder removes the gain |
| [3](REPORT_ROUND3.md) | Phase diagram, leaky dark states, Dicke battery | The power gain of 1.22 to 1.39 survives up to 15% disorder | Decoupling pulses secretly recharge the battery; the normalized Dicke battery has exponent 0.93 |
| [4](REPORT_ROUND4.md) | First and second law audit | Antiferromagnetic gap with $J_{\mathrm{gap}} < \omega_0/4$, also for 2, 4 and 6 qubits | The Round 3 ferromagnetic gap costs 0.516 units of switching work and loses 0.459 net |
| [5](REPORT_ROUND5.md) | Finite temperature, 1/f noise, full cycle | 2.433 extracted work, 67.1% efficiency, spread 3.11 times smaller | At $J_{\mathrm{gap}} = 0.15$ the gain disappears above $k_B T/\omega_0 = 0.412$ |
| [6](REPORT_ROUND6.md) | Equal discharge controls for both batteries | Dimers win after a storage time of 2.09 (T = 0) or 1.69 (T = 0.15) | The earlier crossover of 1.16 came from an unfair comparison; at 30% gate noise the spread advantage is gone (1.00 times) |
| [7](REPORT_ROUND7.md) | Explicit cavity, jointly robust pulses, emission | Net gain survives 15% coupling asymmetry; noise limit moves from 12.75% to 18.83% | Purcell leak near $\Delta_c = -4J_{\mathrm{gap}}$; reabsorption by empty dimers; the emitted light is incoherent |
| [8](REPORT_ROUND8.md) | Purcell theory, work receiver, 4 to 8 qubits | 3-level formula for the shift; 32.0% net end-to-end work; 3 dimers above 60% | Bare 2-level model at $g_0 = 0.30$; fixed cascaded link at $\kappa_B = 0.20$ delivers no work |

Reports are written in Polish. All numbers are in the CSV tables and in the `results*` folders.

<details>
<summary>Optimizer check of the Round 6 crossover</summary>

`r6_check_optimizer.py` tunes the discharge of both batteries again with the same optimizer (up to 300 iterations for every storage time) and scores the pulses on the same 50 test realizations. Both batteries return more work than in Round 6, and the crossover stays close to 2: 1.97 at T = 0 and 1.85 at T = 0.15.

| Storage time | Uncoupled, T = 0 | Dimers, T = 0 | Uncoupled, T = 0.15 | Dimers, T = 0.15 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **3.847** | 3.030 | **3.811** | 3.006 |
| 2 | 2.864 | **2.889** | 2.849 | **2.991** |
| 3 | 2.093 | **2.890** | 2.077 | **2.924** |
| 4 | 1.477 | **2.826** | 1.461 | **2.900** |

Values are extracted work, mean of 50 realizations.

</details>

## Methodology & AI-Assisted Verification

This project was built in an iterative loop with AI assistants. They proposed hypotheses, wrote simulation code and drafted the reports, including this page. A language model can produce a convincing but wrong result, so no number was accepted because it sounded right. Each record had to pass deterministic checks in `validator.py` and in the test suites:

- **State checks:** density matrices stay Hermitian, positive and normalized (tolerance 1e-6), and results do not change with a finer time step (limit 0.5%).
- **Control limits:** hard caps on amplitude, slew rate, bandwidth and, from Round 2, on the operator norm of the drive.
- **First law:** $|\Delta E - W - Q| < 10^{-5}$ for every record from Round 4 on, with the work of switching the gap on and off included.
- **Second law:** Spohn entropy production $\Sigma \ge -10^{-6}$ in the Global master equation.
- **Cavity truncation:** population of the highest Fock level below 1e-4.

The loop found several of its own mistakes, and they stay documented:

- **Switching work.** The ferromagnetic gap looked useful in Round 3. Round 4 added the switching work and refuted it.
- **Local master equation.** At $T = 0$, the standard Local equation with a strong gap heats the battery from a zero-temperature bath (up to +1.692 units of spurious heat), which breaks the second law. Rounds 4–7 therefore check storage results with a Global (secular) master equation. Five Round 7 records still show this effect (entropy production from -0.0182 to -0.0144). They are Local, `T = 0` rows, kept as a control and labelled as such.
- **Unfair baseline.** Round 5 gave the dimers better discharge controls than the reference battery. Round 6 repeated the comparison with equal controls, and the crossover moved from 1.16 to between 1.69 and 2.09.

**What this does and does not prove.** Anyone can run `verify_all.py` to check the stored records, or the stage scripts to compute them again. The checks show that the numbers follow from the model and respect thermodynamics. They cannot show that the model describes a real device. The work has not been peer reviewed. Corrections are welcome as GitHub issues.

## Limitations & Physical Scope

**What this is.** A model of micro-scale energy storage on a cryogenic quantum chip, for example Si/SiGe spin qubits coupled to a microwave resonator. It is not a way to store energy at everyday scale. Cooling power and control electronics are not included in any efficiency.

- **Collective noise is an assumption.** The gain needs collective decay that is ten times stronger than local decay. Isolated Si/SiGe quantum dots do not behave this way; a shared resonator would be needed. For typical transmon parameters (5 GHz, 15 mK) the estimated efficiency falls to 30.2–51.4%.
- **Where the advantage comes from.** Most of it comes from the dark states. At τ = 6 and T = 0.15, dimers without the gap already return 2.036, against 2.433 with the gap and 0.519 for the uncoupled battery. The extra gain from the gap depends on the noise model: in Round 4 it is +0.051 in the Local and +0.466 to +0.483 in the Global equation.
- **Depth of the Purcell dip is not settled.** At $\Delta_c = -0.82$ and T = 0.15 the Global equation leaves 0.222 of ergotropy and the Local equation leaves 1.833, with only a shallow, broad minimum. The full-secular approximation is weakest at this point, because the level splitting (0.085) is smaller than the cavity linewidth (0.20).
- **The decay-rate fit can fail.** The 3-level eigenvalue does not describe the long-time decay rate for $\kappa = 0.05$ and asymmetry up to 5% (negative $R^2$). The population at τ = 6 still agrees.
- **Preliminary strongly damped result.** The runs at $\kappa_B = 1.20$ ($p_e = 0.691$, ergotropy 0.766) have first-law errors of 3.6e-5 to 8.6e-5, above the project limit of 1e-5. They are stored only in `results_r8/stage2_battery_to_load.json`, are **not** among the 849 validated records, and need a finer time step.
- **Emission is incoherent.** In the lossy regime the battery emits single photons without a fixed phase (coherent part at most 3e-4). At $\kappa = 0.20$ with noise, the cavity itself holds almost no extractable work (0.0014).
- **Efficiencies have different denominators.** The 67.1% for cavity emission counts emitted energy, not work; with the detuning cost subtracted it is about 64.2%. The 32.0% counts ergotropy in the receiver relative to the charging work. Ideal transfer figures are relative to the stored energy.
- **The noise limit of 18.83%** is measured against the Round 6 passive battery and found by interpolation. Against a passive battery re-optimized with the same method, the spread ratio is only 1.85 at 5% noise and falls to 0.72 at 30%.
- **Bandwidth and gate time.** Larger detuning bandwidth costs switching work: net efficiency falls by 2.9 to 3.1 points between $10g_0$ and $25g_0$. At $25g_0$ three dimers fall just below 60% (59.3%).
- **Round 8 transfer and scaling** use the Local equation in a subspace with limited excitations and no thermal photons. The scaling runs start from ideal singlets and use small samples: 8, 4 and 2 noise realizations for 2, 3 and 4 dimers.
- **Optimizer dependence.** Extracted-work values are lower bounds, because better pulses may exist. Most of the difference between the two Round 6 crossovers is optimizer scatter.

## Recompute the results

The figures need `pip install -r requirements-plots.txt`. Each script overwrites its own CSV rows and JSON files.

| Script | Content | Time |
| :--- | :--- | :--- |
| `r6_task1_fair_discharge.py` | Equal 2-qubit discharge controls | about 14 min |
| `r6_task2_silicon_realism.py` | Exchange noise and telegraph noise | about 7 min |
| `r6_check_optimizer.py` | Scores the stored re-tuned pulses (`--optimize` searches again, about 25 min on 10 processes) | about 2 min |
| `r7_stage1_cavity_qed.py` | Explicit cavity, asymmetry and detuning | not measured |
| `r7_stage2_jointly_robust.py` | Jointly robust pulses | not measured |
| `r7_stage3_cavity_extraction.py` | Work-free trigger and cavity emission | about 1 min |
| `r8_stage1_purcell_theory.py` | 3-level theory and detuning scan | about 35 s |
| `r8_stage2_battery_to_load.py` | Transfer to the receiver | about 35 s |
| `r8_stage3_multidimer_scaling.py` | Scaling to 4, 6 and 8 qubits | not measured |
| `plot_round6.py`, `plot_round7.py`, `plot_round8.py` | Figures from stored results | not measured |

Earlier rounds: `baseline.py`, `exp*.py`, `r4_*.py`, `r5_*.py`.

## Related Work

Using dark states and collective dissipation to protect quantum batteries is an established idea, and this project does not claim it as new. Its contribution is an audited, reproducible comparison that counts the work of switching the gap on and off and compares batteries by storage time.

- A. E. Allahverdyan, R. Balian, Th. M. Nieuwenhuizen, "Maximal work extraction from finite quantum systems", *Europhys. Lett.* 67, 565 (2004): definition of ergotropy.
- D. Ferraro et al., "High-Power Collective Charging of a Solid-State Quantum Battery", *Phys. Rev. Lett.* 120, 117702 (2018): the Dicke battery.
- G. Francica et al., "Quantum Coherence and Ergotropy", *Phys. Rev. Lett.* 125, 180603 (2020): the coherent and incoherent parts of ergotropy.
- J. Q. Quach, W. J. Munro, "Using Dark States to Charge and Stabilize Open Quantum Batteries", *Phys. Rev. Applied* 14, 024092 (2020), [arXiv:2002.10044](https://arxiv.org/abs/2002.10044).
- Khoudiri, Ullah, El Allati, Müstecaplıoğlu, "Collective-dissipation-induced dark and metastable-like states for enhanced quantum battery performance" (2026), [arXiv:2608.09693](https://arxiv.org/abs/2608.09693).
- Cheng, Hu, "Extractable Work from Collective Dark-State Charging of Quantum Batteries" (2026), [arXiv:2611.15416](https://arxiv.org/abs/2611.15416).

This list is not a full literature review. The [technical note](paper/technical_note.pdf) has 24 references.

## License & Citation

Released under the [MIT License](LICENSE). To cite this repository, use [CITATION.cff](CITATION.cff). Version 1.0.0 is archived on Zenodo: [10.5281/zenodo.25416979](https://doi.org/10.5281/zenodo.25416979).
