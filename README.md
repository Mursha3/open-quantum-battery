# Open Quantum Battery: Thermodynamic Auditing & Antiferromagnetic Dimer Stabilization

This repository studies open 4-qubit quantum batteries (with scaling checks for $N = 2\text{--}6$) under realistic Lindblad dissipation, strict control-norm bounds, and hardware disorder. Across six iterative rounds with automated numerical and thermodynamic validation (`validator.py`), we identify which charging and storage mechanisms survive first- and second-law auditing and which naive heuristics fail. Under collective dissipation with finite local leakage ($r = 0.10$), finite bath temperature ($k_B T / \omega_0 = 0.15$), $1/f$ noise, and equal-footing 2-qubit discharge controls, pairing dark singlet dimers with an antiferromagnetic Heisenberg gap ($+J_{\mathrm{gap}}$) preserves higher extracted work and round-trip efficiency than an uncoupled $J=0$ battery beyond a storage time of about $\tau_{\mathrm{hold}} \approx 2$, despite a 50% capacity cap. The exact crossover depends on how well the pulses are optimized: $1.69\text{--}2.09$ with the Round 6 pulses, $1.85\text{--}1.97$ when both batteries are re-tuned with the same, longer optimization.

## Key Results (Rounds 1–6)

| Round | Focus | Verified Finding | Refuted / Negative Result |
| :---: | :--- | :--- | :--- |
| **1** | Single-axis & `sxy` control ($N=4$, local noise) | Circular polarization (`11a_sxy_dcrab_refined`) improves `score` by +54% over resonant $\pi$-pulse baseline. | Isotropic XXZ satisfies $[H_{\mathrm{int}}, \rho(t)] = 0$; no genuine many-body advantage in Round 1. |
| **2** | Strict op-norm $\Vert V\Vert_{\mathrm{op}} \le N\Omega_{\max}$, scaling & DFS | All-to-all `pair_xy` gives $\Gamma_P = 1.27\times$ for even $N=2,4$; collective-noise DFS reaches 96% retention at $\tau=6$. | Two-body interactions obey $\alpha \le 1$; $`\delta J = 10\%`$ degrades interacting robust charging below `B1_robust_J0_sxy`. |
| **3** | Phase diagram, leaky DFS & Dicke cavity | Self-averaging preserves $\Gamma_{P,\mathrm{rob}} \in [1.22, 1.39]$ up to $`\delta J=15\%`$; commuting dimer gap yields net-positive stabilization. | RF/DD (`CPMG`, `XY3`, `XY4`, spin-lock) act as hidden trickle-rechargers ($\Delta W - E_{\mathrm{inj}} < 0$). Kac-normalized Dicke battery ($g \propto 1/\sqrt{N}$) yields $\alpha = 0.93 \le 1$. |
| **4** | Referee stress-test (First/Second Law & topology) | Antiferromagnetic gap ($0 < J_{\mathrm{gap}} < \omega_0/4$) has $W_{\mathrm{ext}} \le 0$, obeys Global Secular Second Law ($\dot{Q} \le 0$), and scales for independent dimers ($N=2,4,6$). | Ferromagnetic $-J$ from Round 3 fails under switching work ($W_{\mathrm{ext}} = +0.516$, net $-0.459$ at $r=0.10$). `pure_zz` and `chain`/`ring` topologies fail at $r=0.10$. |
| **5** | Finite-$`T`$ KMS Global ME, $1/f$ noise & full 5-stage cycle | $J_{\mathrm{gap}}^* = 0.25$ remains net-positive up to $k_B T/\omega_0 = 1.00$ under $1/f$ + white noise; full cycle gives $W_{\mathrm{ext}}=2.433$, $`\eta_{\mathrm{RT}}=67.1\%`$, $\sigma_{\mathrm{red}}=3.11\times$ ($T=0.15$). | At $J_{\mathrm{gap}}=0.15$, $1/f$ noise breaks net gain at $`T_{\mathrm{crit}} = 0.412\,\omega_0/k_B`$. Hybrids (65–66%) are Pareto-dominated under shared $\Vert V\Vert_{\mathrm{op}} \le 4.0$. |
| **6** | Equal-footing 2-qubit discharge & Si/SiGe realism | With the same 5-channel 2-qubit discharge basis (`dimer_dfs`), `af_dimer_50` overtakes `bright_J0` at **$\tau_{\mathrm{crossover,fair}} = 2.09$** ($T=0$) and **$1.69$** ($T=0.15$); RTN tests remain net-positive for $`\gamma_{\mathrm{RTN}} \in \{0.1, 0.5, 2.0\}`$. | Local-only `sxy` overestimated the early crossover ($\tau=1.16$). Under full-exchange gate disorder (`full_exchange`), variance reduction drops below $2\times$ around $`\delta J \approx 12\text{--}15\%`$ and vanishes at $`30\%`$ ($1.00\times$). |

### Selected Figures

![Round 4: Switching work and Local vs Global Master Equation audit](r4_switching_and_me_audit.png)

![Round 5: Finite-temperature KMS Global ME under Ohmic and 1/f noise](r5_finite_T_and_1f_noise.png)

![Round 6: Fair 2-qubit discharge comparison, charge noise sweep, and non-Markovian RTN](r6_fair_discharge_and_rtn.png)

### Optimizer check of the crossover

`r6_check_optimizer.py` re-tunes the discharge of both batteries with the same optimizer (up to 300 iterations, re-tuned for every storage time) and scores the pulses on the same 50 test realizations. Both batteries return more work than in Round 6, and the crossover stays close to 2:

| $\tau_{\mathrm{hold}}$ | `bright_J0_2q`, $T=0$ | `af_dimer_50`, $T=0$ | `bright_J0_2q`, $T=0.15$ | `af_dimer_50`, $T=0.15$ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **3.847** | 3.030 | **3.811** | 3.006 |
| 2 | 2.864 | **2.889** | 2.849 | **2.991** |
| 3 | 2.093 | **2.890** | 2.077 | **2.924** |
| 4 | 1.477 | **2.826** | 1.461 | **2.900** |

Extracted work $W_{\mathrm{ext}}$, mean of 50 realizations. Interpolated crossover: $1.97$ ($T=0$) and $1.85$ ($T=0.15$).

## Limitations & Scope

- **Optimizer dependence:** All extracted-work values are lower bounds, because a better pulse may exist. The difference between the two temperatures in Round 6 ($2.09$ vs $1.69$) is mostly optimizer scatter.
- **Where the advantage comes from:** Most of the long-storage advantage comes from the dark dimer states themselves. At $\tau_{\mathrm{hold}} = 6$, $T=0.15$, dimers without the gap already return $2.036$, against $2.433$ with the gap and $0.519$ for `bright_J0_2q`. The size of the extra gain from the gap depends on the noise model: in Round 4 ($r=0.10$, $J_{\mathrm{gap}}=0.25$, $T=0$) it is $+0.051$ in the Local and $+0.466$ to $+0.483$ in the Global master equation. Rounds 5 and 6 use the Global one for the dimers.
- **Collective dissipation requirement in Si/SiGe:** The assumed collective-decay dominance ($r = \gamma_{\mathrm{loc}} / \gamma_{\mathrm{col}} = 0.10$) does **not** occur in isolated Si/SiGe spin quantum dots. Realizing this regime requires coupling the dimers to a shared microwave resonator (cavity-mediated collective decay).
- **Charge-noise cost at GHz exchange couplings:** While the static hold gap $H_{\mathrm{gap}}$ alone tolerates up to $`\delta J = 30\%`$, applying the same $\delta J$ fluctuations to the coherent 2-qubit charging and discharging gates (`full_exchange`) reduces $\sigma_{\mathrm{pas}}/\sigma_{\mathrm{gap}}$ from $2.97\times$ ($`\delta J=5\%`$) to $1.72\times$ ($`15\%`$) and $1.00\times$ ($`30\%`$).
- **Standard transmon thermal bottleneck:** At $`f_0 = 5\,\mathrm{GHz}`$ and $`T = 15\,\mathrm{mK}`$, typical tunable couplers ($`J_{\mathrm{gap}}/h = 50\text{--}100\,\mathrm{MHz}`$) operate close to the thermal scale ($k_B T / 4J_{\mathrm{gap}} = 0.78\text{--}1.56$, $`T_{\mathrm{crit}} = 21.3\text{--}40.1\,\mathrm{mK}`$), yielding $`\eta_{\mathrm{RT}} = 30.2\text{--}51.4\%`$ rather than $`67\%`$.
- **Bath models & open-system extraction:** Round 5 uses a Markovian KMS Global ME for the $1/f$ + white spectrum; Round 6 adds stochastic Poisson RTN trajectories (`gamma_col_phi = 0`) for non-Markovian dephasing, but does not model microscopic multi-TLF spin baths. At very long hold times ($\tau_{\mathrm{hold}} = 15$), open-system 2-qubit discharge of `bright_J0` can extract work ($0.267\text{–}0.286$) exceeding unitary ergotropy ($0.034\text{–}0.035$) via cold-bath-assisted free-energy extraction.
- **System size & energy accounting:** Full 5-stage closed-loop optimization is performed for $N = 4$ (with hold-phase scaling checked for $N = 2, 4, 6$ in Round 4). External cryogenic cooling power and classical waveform-generator wall-plug energy are excluded; accounting includes thermodynamic drive/switching work and bath heat only.

## Quickstart & Reproducibility (~2 min)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
python verify_all.py
```

`verify_all.py` runs all six unit test suites (`test_validator.py` through `test_validator_round6.py`), validates all six experiment CSV tables (`experiments.csv` through `experiments_round6.csv`: `validated == True`, First-Law error $< 10^{-5}$ in Rounds 4–6, Spohn entropy production $\Sigma \ge -10^{-6}$ in Rounds 5–6), and checks that all figures and reports are present, in under 60 seconds. It checks the stored tables; it does not recompute them. To recompute the numbers, run the scripts below.

To reproduce specific Round 6 data and plots from scratch:
- `python r6_task1_fair_discharge.py` (equal-footing 2-qubit discharge audit, ~14 min)
- `python r6_task2_silicon_realism.py` (high $\delta J$ sweep and 50-trajectory RTN, ~7 min)
- `python r6_check_optimizer.py` (re-scores the stored, longer-optimized pulses, ~2 min; add `--optimize` to search for them again, ~25 min on 10 processes)
- `python plot_round6.py` (regenerates `r6_fair_discharge_and_rtn.png`)

## Related Work

Using dark states and collective dissipation to protect quantum batteries is an established idea. This project does not claim it as new. Its contribution is an audited, reproducible comparison at $N = 4$ that counts the work of switching the gap on and off and compares batteries by storage time.

- A. E. Allahverdyan, R. Balian, Th. M. Nieuwenhuizen, "Maximal work extraction from finite quantum systems", *Europhys. Lett.* 67, 565 (2004): definition of ergotropy.
- D. Ferraro et al., "High-Power Collective Charging of a Solid-State Quantum Battery", *Phys. Rev. Lett.* 120, 117702 (2018): the Dicke battery.
- G. Francica et al., "Quantum Coherence and Ergotropy", *Phys. Rev. Lett.* 125, 180603 (2020): the coherent/incoherent split of ergotropy.
- J. Q. Quach, W. J. Munro, "Using Dark States to Charge and Stabilize Open Quantum Batteries", *Phys. Rev. Applied* 14, 024092 (2020), [arXiv:2002.10044](https://arxiv.org/abs/2002.10044).
- Khoudiri, Ullah, El Allati, Müstecaplıoğlu, "Collective-dissipation-induced dark and metastable-like states for enhanced quantum battery performance" (2026), [arXiv:2608.09693](https://arxiv.org/abs/2608.09693).
- Cheng, Hu, "Extractable Work from Collective Dark-State Charging of Quantum Batteries" (2026), [arXiv:2611.15416](https://arxiv.org/abs/2611.15416).

This list is not a full literature review.

## License & Citation

Released under the [MIT License](LICENSE). To cite this repository, use [CITATION.cff](CITATION.cff).
