# Raport Rundy 5: Skończona temperatura, szum 1/f, pełny cykl roboczy baterii kwantowej oraz plan wdrożenia sprzętowego

**Projekt:** [open-quantum-battery](README.md)  
**Dane:** [experiments_round5.csv](experiments_round5.csv) · **Testy:** [test_validator_round5.py](test_validator_round5.py)

---

> ## Podsumowanie wyników Rundy 5 (uzupełnione audytem Rundy 6)
>
> **Status:** Mechanizm antyferromagnetycznej przerwy dimerowej $`+J_{\mathrm{gap}}`$ spełnia I i II zasadę termodynamiki w skończonych temperaturach pod widmem $`1/f`$ w zakresie badanych parametrów ($`N=4`$). *(Uwaga z Rundy 6: poniższe porównanie z `bright_J0_cycle` dotyczyło rozładowania wyłącznie lokalnego `sxy`; przy równoważnym rozładowaniu 2-kubitowym zobacz [REPORT_ROUND6.md](REPORT_ROUND6.md), gdzie $`\tau_{\mathrm{crossover,fair}} = 1.69\text{–}2.09`$. W platformie Si/SiGe założony reżim $`r = 0.10`$ wymaga sprzężenia dimerów ze wspólnym rezonatorem mikrofalowym.)*
>
> 1. **Skończona temperatura i szum 1/f (Etap 1):** Antyferromagnetyczna przerwa dimerowa $+J_{\mathrm{gap}}$ spełnia zarówno I zasadę termodynamiki ($\Delta E_{\mathrm{total}} = W + Q$, błąd $\leq 3.6 \times 10^{-11}$ w KMS), jak i II zasadę Spohna ($\Sigma_{\mathrm{hold}} = \Delta S_{\mathrm{vN}} - \beta Q \geq 0.215$ w całym zakresie parametrów). Dla $J_{\mathrm{gap}} = 0.15$ pod groźniejszym widmem $1/f$ wyznaczono dokładny próg $`T_{\mathrm{crit}} = 0.4123\,\omega_0/k_B`$, natomiast dla $J_{\mathrm{gap}} \geq 0.25$ zysk netto $\Delta W_{\mathrm{net,cons}} > 0$ przetrwa aż powyżej $k_B T / \omega_0 = 1.00$.
> 2. **Pełny 5-etapowy cykl i blokada korelacyjna przy napędzie lokalnym (Etap 2):** Na 50 losowych realizacjach wad sprzętu ($`\delta\omega \in \pm 3\%`$, $`\delta J_{\mathrm{gap}} \in \pm 5\%`$, $\Delta_{\mathrm{gap}} = 0.95$, $`J_{\mathrm{cross}} = 0.05\,J_{\mathrm{gap}}`$) przy $k_B T/\omega_0 = 0.15$ i szumie $1/f$ bateria `AF-Dimer (+J_gap*)` oddaje **$W_{\mathrm{extracted}} = 2.4327 \pm 0.0314$** ($`87.6\%`$ teoretycznej ergotropii) przy sprawności pełnego cyklu **$`\eta_{\mathrm{RT}} = 67.07\%`$** i **redukcji odchylenia standardowego $\sigma(W_{\mathrm{extracted}})$ o $3.11\times$** ($3.65\times$ przy $T=0$). W klasycznej baterii `Bright J=0` przy $\tau_{\mathrm{hold}}=6.0$ teoretyczna ergotropia wynosi $W_{\mathrm{hold,erg}} = 1.6013$, lecz wyłącznie lokalnym rozładowaniem `sxy` daje się wydobyć zaledwie **$W_{\mathrm{extracted}} = 0.0073$** ($`\eta_{\mathrm{RT}} = 0.09\%`$); rozładowanie 2-kubitowe (Runda 6) odzyskuje część tej pracy ($0.519\text{–}0.724$).
> 3. **Wyprzedzenie baterii 100% w absolutnej pracy (Etap 3):** Mimo o połowę niższej pojemności początkowej ($`\sim 47\text{–}49\%`$ vs $`86\%`$ osiągnięte dla $J=0$), `AF-Dimer 50%` oddaje na wyjściu więcej absolutnej pracy $W_{\mathrm{extracted}}$ niż `Bright J=0` od $\tau_{\mathrm{crossover}} = 1.24$ ($T=0$) i $1.15$ ($T=0.15$) przy lokalnym rozładowaniu `sxy` (oraz od **$\tau_{\mathrm{crossover,fair}} = 2.09$ / $1.69$** przy równoważnym rozładowaniu 2-kubitowym w Rundzie 6). Hybrydy $`65\%\text{–}66\%`$ przegrywają z czystym dimerem DFS w realnej ekstrakcji pod wspólnym budżetem $\Vert V\Vert_{\mathrm{op}} \leq 4.0$.
> 4. **Sprzęt fizyczny (Etap 4):** **Kropki kwantowe Si/SiGe ($`15\,\mathrm{GHz}, 50\text{–}100\,\mathrm{mK}`$)** znajdują się w korzystnym oknie temperaturowym ($k_B T / 4J = 0.14\text{–}0.35$, $T_{\mathrm{crit}} = 402.8\text{ mK}$ dla $1.5\text{ GHz}$ i $`> 720\,\mathrm{mK}`$ przy $`J^*=1.875\,\mathrm{GHz}`$, realne $`\eta_{\mathrm{RT}} = 66.8\text{–}67.7\%`$), **przy wymogu rezonatora mikrofalowego dla kolektywnej dyssypacji ($r=0.10$) oraz kontroli szumu ładunkowego $\delta J$ (zob. Runda 6)**. **Standardowe transmony ($`5\,\mathrm{GHz}, 15\,\mathrm{mK}, J_{\mathrm{gap}}/h = 50\text{–}100\,\mathrm{MHz}`$)** działają blisko progu termicznego ($k_B T/4J = 0.78\text{–}1.56$, $`T_{\mathrm{crit}} = 21.3\text{–}40.1\,\mathrm{mK}`$), co obniża sprawność do $`\eta_{\mathrm{RT}} = 30.2\text{–}51.4\%`$ — wyrównanie do Si/SiGe wymaga sprzęgacza $`J_{\mathrm{gap}}/h \sim 400\,\mathrm{MHz}`$ ($`\eta_{\mathrm{RT}} = 67.6\%`$).

---

## 1. Etap 1: Skończona temperatura KMS oraz kolorowe widmo szumu (Ohmic vs $1/f$)

Symulacje przeprowadzono w Globalnym Równaniu Lindblada z warunkiem szczegółowej równowagi Kubo–Martina–Schwingera (KMS) w [sim_r5.py](sim_r5.py) oraz [r5_stage1_finite_T.py](r5_stage1_finite_T.py) dla $N=4$, dimerów Heisenberga $+J_{\mathrm{gap}}$, $\tau_{\mathrm{hold}} = 6.0$, przecieku lokalnego $r = 0.10$ i 5 realizacji odstrojeń $`\delta\omega_i \in \pm 3\%`$:
- Widmo omowe: $S_{\mathrm{ohm}}(\omega) = \gamma_{\mathrm{eff}} \cdot [n_B(\omega)+1] \cdot (\omega/\omega_{\mathrm{ref}}) e^{-\omega/\omega_c}$ (przy $\omega < 0$: $`\gamma(-\omega) = e^{-\beta\omega}\gamma(+\omega)`$),
- Widmo $1/f$ + podłoga biała: $S_{1/f}(\omega) \propto A/(\vert\omega\vert + \omega_{\mathrm{ir}}) + S_0$ z czynnikiem KMS dla przejść termicznych w górę ($\vert S\rangle \to \vert T_0\rangle$ o szczelinie $4J_{\mathrm{gap}}$).

| $k_B T / \omega_0$ | $W_{\mathrm{hold}}$ (DFS pas.) | $W_{\mathrm{hold}}$ (Bright $J=0$) | $\Delta W_{\mathrm{net,cons}}$ Ohmic ($J=0.15 / 0.25 / 0.40 / 0.60$) | $\Delta W_{\mathrm{net,cons}}$ $1/f$ ($J=0.15 / 0.25 / 0.40 / 0.60$) | $\Sigma_{\mathrm{Spohn}}^{\min}$ ($J=0.25$) | Redukcja $\sigma$ ($J=0.25$, $1/f$) |
|---:|---:|---:|:---:|:---:|---:|---:|
| $0.00$ | $1.9608$ | $1.5859$ | $+0.4540 / +0.4765 / +0.4838 / +0.6953$ | $+0.4785 / +0.4846 / +0.4793 / +0.6939$ | $0.339$ | $2.54\times$ |
| $0.05$ | $1.9608$ | $1.5859$ | $+0.4535 / +0.4765 / +0.4807 / +0.6937$ | $+0.4768 / +0.4846 / +0.4763 / +0.6923$ | $3.654$ | $2.54\times$ |
| $0.10$ | $1.9605$ | $1.5855$ | $+0.4433 / +0.4732 / +0.4572 / +0.6827$ | $+0.4426 / +0.4802 / +0.4528 / +0.6813$ | $1.960$ | $2.54\times$ |
| $0.20$ | $1.9069$ | $1.5313$ | $+0.3833 / +0.4257 / +0.3754 / +0.6251$ | $+0.2838 / +0.4205 / +0.3723 / +0.6109$ | $1.155$ | $2.61\times$ |
| $0.35$ | $1.5473$ | $1.1501$ | $+0.2557 / +0.2997 / +0.2348 / +0.4596$ | $+0.0542 / +0.2756 / +0.2347 / +0.4434$ | $0.827$ | $2.60\times$ |
| $0.50$ | $1.1131$ | $0.6786$ | $+0.1523 / +0.1943 / +0.1353 / +0.3473$ | **$-0.0764$** / $+0.1621 / +0.1370 / +0.3302$ | $0.631$ | $2.55\times$ |
| $0.75$ | $0.6140$ | $0.1821$ | $+0.0578 / +0.0968 / +0.0607 / +0.2489$ | **$-0.1537$** / $+0.0632 / +0.0633 / +0.2327$ | $0.401$ | $2.72\times$ |
| $1.00$ | $0.3446$ | $0.0258$ | $+0.0141 / +0.0509 / +0.0360 / +0.2039$ | **$-0.1532$** / $+0.0203 / +0.0385 / +0.1890$ | $0.261$ | $3.03\times$ |

**Kluczowe obserwacje fizyczne Etapu 1:**
- **Różnica widm Ohmic vs $1/f$:** Przy $J_{\mathrm{gap}} = 0.15$ (przerwa $4J = 0.60$) widmo omowe tłumi niskie częstości ($S \propto \omega$) i zachowuje zysk netto do $T/\omega_0 = 1.00$, podczas gdy widmo $1/f$ wzmacnia przejścia w górę $\vert S\rangle \to \vert T_0\rangle$ i niszczy przewagę przy dokładnym **$`T_{\mathrm{crit}} = 0.4123\,\omega_0/k_B`$**.
- **Optymalna przerwa $J_{\mathrm{gap}}^*(T)$:** Poniżej progu przecięcia poziomów ($J < 0.50$, gdzie brak zmiany stanu podstawowego) maksymalny konserwatywny zysk daje **$`J_{\mathrm{gap}}^* = 0.25`$** dla $T/\omega_0 \leq 0.50$ (minimalizuje koszt przełączania $W_{\mathrm{ext}} < 0$), przechodząc płynnie do **$`J_{\mathrm{gap}}^* = 0.40`$** przy wysokich temperaturach $T/\omega_0 \geq 0.75$. Dla $J_{\mathrm{gap}} = 0.60 > 0.50$ singlet staje się stanem podstawowym układu, więc kąpiel termiczna wręcz „dopompowuje” populację singletową kosztem niewielkiej dodatniej pracy przełączania ($W_{\mathrm{ext}} = +0.037$).

![Etap 1: Odporność na skończoną temperaturę i szum 1/f](r5_finite_T_and_1f_noise.png)

---

## 2. Etap 2: Pełny, zamknięty 5-etapowy cykl roboczy baterii kwantowej

W skrypcie [r5_stage2_full_cycle.py](r5_stage2_full_cycle.py) zoptymalizowano metodą wielo-ansamblową (8 realizacji treningowych) impulsy ładowania i rzeczywistego zaszumionego rozładowania, a następnie zweryfikowano cały cykl `Charge -> Smooth Lock -> Hold -> Smooth Unlock -> Real Discharge` ($\tau_{\mathrm{ramp}}=0.20$, $\tau_{\mathrm{hold}}=6.0$, $r=0.10$, szum $1/f$) na **50 losowych realizacjach sprzętu** ($`\delta\omega \in \pm 3\%`$, $`\delta J_{\mathrm{gap}} \in \pm 5\%`$, $\Delta_{\mathrm{gap}}=0.95$, $`J_{\mathrm{cross}}=0.05\,J_{\mathrm{gap}}^*`$):

| Temperatura | Protokół | $W_{\mathrm{charge,in}}$ | $W_{\mathrm{lock+unlock}}$ | $W_{\mathrm{hold,erg}}$ | $W_{\mathrm{extracted}}$ (realne) | $\eta_{\mathrm{RT}}$ (konserw.) | $\eta_{\mathrm{RT,rev}}$ | Redukcja $\sigma(W_{\mathrm{ext}})$ | $\max\text{err}_{\text{I zas.}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $T = 0.00$ | `bright_J0_cycle` | $7.7307$ | $0.0000$ | $1.6124 \pm 0.0147$ | **$0.0068 \pm 0.0006$** ($`0.4\%`$) | **$`0.09\%`$** | $`0.09\%`$ | $1.00\times$ | $1.46 \times 10^{-7}$ |
| $T = 0.00$ | `dfs_passive_cycle` | $3.7767$ | $0.0000$ | $2.3092 \pm 0.0435$ | $2.0165 \pm 0.0947$ ($`87.3\%`$) | $`53.39\%`$ | $`53.39\%`$ | $1.00\times$ | $4.13 \times 10^{-6}$ |
| $T = 0.00$ | **`af_dimer_full_cycle`** | $3.7767$ | $-0.0566$ | $2.7509 \pm 0.0277$ | **$2.4235 \pm 0.0259$** ($`88.1\%`$) | **$`64.17\%`$** | $`65.67\%`$ | **$3.65\times$** | $4.13 \times 10^{-6}$ |
| $T = 0.15$ | `bright_J0_cycle` | $7.7104$ | $0.0000$ | $1.6013 \pm 0.0152$ | **$0.0073 \pm 0.0010$** ($`0.5\%`$) | **$`0.09\%`$** | $`0.09\%`$ | $1.00\times$ | $1.49 \times 10^{-7}$ |
| $T = 0.15$ | `dfs_passive_cycle` | $3.6271$ | $0.0000$ | $2.3706 \pm 0.0457$ | $2.0432 \pm 0.0976$ ($`86.1\%`$) | $`56.33\%`$ | $`56.33\%`$ | $1.00\times$ | $3.12 \times 10^{-6}$ |
| $T = 0.15$ | **`af_dimer_full_cycle`** | $3.6271$ | $-0.0709$ | $2.7758 \pm 0.0305$ | **$2.4327 \pm 0.0314$** ($`87.6\%`$) | **$`67.07\%`$** | $`69.02\%`$ | **$3.11\times$** | $3.12 \times 10^{-6}$ |

**Dlaczego `AF-Dimer` wygrywa aż tak dramatycznie w realnej ekstrakcji?**
1. **Odkrycie blokady korelacyjnej (correlation lock-in) w `Bright J=0`:** Dla klasycznej baterii $J=0$ teoretyczna ergotropia po $\tau_{\mathrm{hold}}=6.0$ wynosi $W_{\mathrm{hold,erg}} = 1.60$, ale w obecności kolektywnej relaksacji $\gamma_{\mathrm{col},1}$ wektory Blocha pojedynczych kubitów opadają poniżej równika ($\langle \sigma_z^{(i)} \rangle < 0$), podczas gdy energia pozostaje uwięziona w korelacjach międzyspinowych ($E > E_{\mathrm{passive}}$ wyłącznie globalnie). Przy dozwolonym dla $J=0$ lokalnym sterowaniu `sxy` praca ta jest **praktycznie nieekstrahowalna** ($W_{\mathrm{extracted}} = 0.007$, sprawność $`0.09\%`$).
2. **Anharmoniczna ekstrakcja dimerowa:** Zastosowanie gładkiego impulsu degenerującego $\vert gg\rangle \leftrightarrow \vert S\rangle$ (składnik `int` w [sim_r5.py](sim_r5.py)) w fazie rozładowania wyciąga **$`87.6\%\text{–}88.1\%`$** dostępnej ergotropii mimo włączonego szumu i wad sprzętu, a w połączeniu z wielo-ansamblowym ładowaniem ($\sigma(W_{\mathrm{end}})$ zbite z $0.030$ do $0.025\text{–}0.029$) daje **redukcję rozrzutu $\sigma(W_{\mathrm{extracted}})$ równą $3.65\times$ ($T=0$) i $3.11\times$ ($T=0.15$)** — wyraźnie powyżej progu $2\times$ z Rundy 4.

![Etap 2: Pełny 5-etapowy cykl i sprawność Round-Trip](r5_full_cycle_eta_RT.png)

---

## 3. Etap 3: Front Pareto (Pojemność vs Sprawność) i dokładny punkt $\tau_{\mathrm{crossover}}$

Skrypt [r5_stage3_pareto.py](r5_stage3_pareto.py) porównał pięć reżimów pojemnościowych przy $`k_B T/\omega_0 \in \{0.00, 0.15\}`$ (15 realizacji testowych na punkt):

| $\tau_{\mathrm{hold}}$ | `af_dimer_50` ($`47.2\%`$) $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ | `dfs_passive_50` ($`47.2\%`$) $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ | `hybrid_65` ($`64.6\%`$) $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ | `hybrid_75` ($`65.9\%`$) $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ | `bright_J0_100` ($`86.2\%`$) $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ |
|---:|:---:|:---:|:---:|:---:|:---:|
| $1.0$ | $2.672$ / **$`73.7\%`$** | $2.625$ / $`72.4\%`$ | $1.980$ / $`36.2\%`$ | $1.954$ / $`35.1\%`$ | **$2.817$** / $`36.5\%`$ |
| $2.0$ | **$2.636$** / **$`72.7\%`$** | $2.534$ / $`69.9\%`$ | $1.525$ / $`27.8\%`$ | $1.530$ / $`27.5\%`$ | $1.836$ / $`23.8\%`$ |
| $4.0$ | **$2.545$** / **$`70.2\%`$** | $2.297$ / $`63.3\%`$ | $0.763$ / $`13.9\%`$ | $0.808$ / $`14.5\%`$ | $0.394$ / $`5.1\%`$ |
| $6.0$ | **$2.436$** / **$`67.2\%`$** | $2.064$ / $`56.9\%`$ | $0.586$ / $`10.7\%`$ | $0.604$ / $`10.9\%`$ | $0.001$ / $`0.0\%`$ |
| $10.0$ | **$2.254$** / **$`62.2\%`$** | $1.544$ / $`42.6\%`$ | $0.533$ / $`9.7\%`$ | $0.565$ / $`10.2\%`$ | $0.000$ / $`0.0\%`$ |
| $15.0$ | **$2.030$** / **$`56.0\%`$** | $0.926$ / $`25.5\%`$ | $0.508$ / $`9.3\%`$ | $0.529$ / $`9.5\%`$ | $0.000$ / $`0.0\%`$ |

*(Wartości w tabeli powyżej dla $`k_B T/\omega_0 = 0.15`$, szum $`1/f`$.)*

- **Dokładne punkty przecięcia (`AF-Dimer 50%` vs `Bright J=0 100%`):**
  - Dla $T = 0.00$: **$\tau_{\mathrm{crossover}}(W_{\mathrm{extracted}}) = 1.240$** (dla teoretycznej ergotropii: $\tau_{\mathrm{crossover}}(W_{\mathrm{erg}}) = 3.793$).
  - Dla $T = 0.15$: **$\tau_{\mathrm{crossover}}(W_{\mathrm{extracted}}) = 1.153$** (dla teoretycznej ergotropii: $\tau_{\mathrm{crossover}}(W_{\mathrm{erg}}) = 3.779$).
- **Dlaczego hybrydy $`65\%\text{–}66\%`$ przegrywają z czystym dimerem $`50\%`$?** Przy wspólnym, rygorystycznym limicie normy operatorowej $`\Vert V(t)\Vert_{\mathrm{op}} \leq N\Omega_{\max} = 4.0`$ dzielenie mocy napędu pomiędzy dimer DFS $`(0,1)`$ i jasny dimer $`(2,3)`$ wydłuża czas jednoczesnego rozładowania obu podukładów, wskutek czego jasna część dimerowa wygasa w trakcie ekstrakcji, a podukład DFS ma zmniejszoną amplitudę sterowania. W rezultacie na froncie Pareto $`W_{\mathrm{extracted}}`$–$`\eta_{\mathrm{RT}}`$ jedynymi punktami niezdominowanymi są `Bright J=0` (wyłącznie dla bardzo krótkiego $`\tau < 1.15`$) oraz **`AF-Dimer 50% (+J_gap*)`** dla całego użytecznego zakresu przechowywania $`\tau_{\mathrm{hold}} \geq 1.2`$.

![Etap 3: Front Pareto i punkt przecięcia tau_crossover](r5_pareto_crossover.png)

---

## 4. Etap 4: Mapowanie na realny sprzęt fizyczny (Si/SiGe vs Transmony)

Przeliczenie w [r5_stage4_blueprint.py](r5_stage4_blueprint.py) oparto na dokładnych relacjach jednostek ($`k_B/h = 20.8366\,\mathrm{MHz/mK}`$, $J_{\mathrm{gap}}/h = (J_{\mathrm{gap}}/\omega_0) f_0$, $\tau_{\mathrm{fiz}} = \gamma_1 \tau T_1$ przy $\gamma_1 = 0.06$) oraz bezpośrednich symulacjach KMS Global ME ($1/f$) i pełnego 5-etapowego cyklu w rzeczywistych punktach pracy:

| Platforma i punkt pracy | $f_0$ [GHz] | $T_{\mathrm{bath}}$ [mK] | $J_{\mathrm{gap}}/h$ [MHz] ($J_{\mathrm{gap}}/\omega_0$) | Przerwa $4J_{\mathrm{gap}}/h$ [MHz] | $k_B T / 4J_{\mathrm{gap}}$ | $T_{\mathrm{crit}}$ [mK] | $\tau_{\mathrm{hold}}$ / $\tau_{\mathrm{cross}}$ [$`\mu`$s] | $\Delta W_{\mathrm{net,cons}}^{\mathrm{KMS}}$ | $W_{\mathrm{extracted}}$ ($\eta_{\mathrm{RT}}$) | Redukcja $\sigma$ (cykl) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Si/SiGe (nominalny)** ($`T_1=500\,\mu\mathrm{s}`$) | $15.0$ | $50$ | **$1875$** ($0.125$) | $7500$ | **$0.139$** | **$> 720$** | $180.0$ / **$34.6$** | $+0.501$ | $2.473$ (**$`67.7\%`$**) | **$4.57\times$** |
| **Si/SiGe (cieplejszy)** ($`T_1=500\,\mu\mathrm{s}`$) | $15.0$ | $100$ | **$1500$** ($0.100$) | $6000$ | **$0.347$** | **$402.8$** | $180.0$ / **$34.6$** | $+0.464$ | $2.437$ (**$`66.8\%`$**) | **$6.03\times$** |
| **Transmon (typ. coupler $`100\,\mathrm{MHz}`$)** | $5.0$ | $15$ | $100$ ($0.020$) | $400$ | $0.781$ | **$40.1$** | $36.0$ / $6.9$ | $+0.880^*$ | $1.877$ ($`51.4\%`$) | $2.33\times$ |
| **Transmon (słaby coupler $`50\,\mathrm{MHz}`$)** | $5.0$ | $15$ | $50$ ($0.010$) | $200$ | $1.563$ | **$21.3$** | $36.0$ / $6.9$ | $+0.288^*$ | $1.104$ ($`30.2\%`$) | $2.15\times$ |
| **Transmon czysto-XY ($\Delta_{\mathrm{gap}}=0$)** | $5.0$ | $15$ | $100$ ($0.020$) | $400$ | $0.781$ | $\approx 40.1$ | $36.0$ / $6.9$ | $+0.880^*$ | $1.870$ ($`51.1\%`$) | $2.33\times$ |
| **Transmon ultrasilny ($`400\,\mathrm{MHz}`$)** | $5.0$ | $15$ | **$400$** ($0.080$) | $1600$ | **$0.195$** | **$98.3$** | $36.0$ / $6.9$ | $+0.492$ | $2.469$ (**$`67.6\%`$**) | **$4.61\times$** |

*\*Uwaga metodologiczna do $`\Delta W_{\mathrm{net,cons}}^{\mathrm{KMS}}`$ w słabych sprzęgaczach transmonowych:* dla $`J_{\mathrm{gap}} \leq 0.04`$ przyjęto mniejszy próg klasteryzacji sekularnej (`cluster_tol = 0.03–0.05` vs `0.15`), co rozdziela pasywne poziomy $`\vert eg\rangle, \vert ge\rangle`$ o różnicy odstrojeń $`\vert\delta\omega_0-\delta\omega_1\vert \sim 0.11`$ i obniża pasywne $`W_{\mathrm{hold,passive}}`$ z $`2.30`$ do $`1.30`$ (stąd wyższy relatywny skok $`\Delta W`$ względem pasywnego $`J=0`$ przy tym samym `cluster_tol`, mimo niższej sprawności absolutnej $`\eta_{\mathrm{RT}}`$). Natomiast same wartości $`W_{\mathrm{hold}}(J \geq 0.04)`$ są niezmiennicze w zakresie `cluster_tol` $`0.01\text{–}0.15`$ do $`0.001`$.

**Wnioski sprzętowe:**
1. **Naturalna przewaga kropek kwantowych Si/SiGe:** Naturalna wymiana Heisenberga ($\Delta_{\mathrm{gap}} \approx 1.0$) daje bez trudu $`J_{\mathrm{gap}}/h \sim 1.5\text{–}2.0\,\mathrm{GHz}`$ i przerwę $`6\text{–}7.5\,\mathrm{GHz}`$ znacznie przewyższającą energię termiczną przy $`50\text{–}100\,\mathrm{mK}`$ ($k_B T / 4J \leq 0.35$) oraz lokalne rozstrojenia ($`T_2^* \sim 10\,\mu\mathrm{s}`$).
2. **Termiczne wąskie gardło standardowych transmonów i zaskakująca równoważność couplerów XY:** Typowe sprzęgacze $`50\text{–}100\,\mathrm{MHz}`$ przy $`15\,\mathrm{mK}`$ ($`k_B T/h = 312.5\,\mathrm{MHz}`$) mają przerwę $4J_{\mathrm{gap}}/h$ porównywalną z $k_B T/h$, więc chociaż nadal biją pasywny DFS ($`T_{\mathrm{crit}} = 21.3\text{–}40.1\,\mathrm{mK} > 15\,\mathrm{mK}`$), tracą sporo do ideału ($`\eta_{\mathrm{RT}} = 30.2\text{–}51.4\%`$). Co bardzo ważne eksperymentalnie, **sprzęgacz czysto-XY ($\Delta_{\mathrm{gap}}=0$, brak członu $ZZ$) daje niemal identyczną sprawność $`\eta_{\mathrm{RT}} = 51.1\%`$ jak pełny Heisenberg ($`51.4\%`$)** — bo o blokadzie decyduje głównie rozszczepienie $4J$ w sektorze $S_z = 0$ między $\vert S\rangle$ a $\vert T_0\rangle$.

---

## 5. Ograniczenia modelu i kierunki dalszych prac

1. **Wymóg dyssypacji kolektywnej w Si/SiGe:** Dominacja rozpadu kolektywnego ($r = 0.10$) nie zachodzi w izolowanych kropkach spinowych i wymaga sprzężenia dimerów ze wspólnym rezonatorem mikrofalowym (cavity-mediated collective decay).
2. **Niskoczęstotliwościowy ogon $1/f$ i szum ładunkowy $\delta J$:** W Rundzie 5 zastosowano markowowskie przybliżenie KMS dla widma $1/f + S_0$ przy $\tau_{\mathrm{hold}} = 6.0$; uzupełnienie o wysoki rozrzut $\delta J$ oraz niemarkowowski szum telegraficzny (RTN) przedstawiono w [REPORT_ROUND6.md](REPORT_ROUND6.md).
3. **Skala pełnego cyklu ($N=4$) i koszt kriostatu:** W Etapie 2–4 pełną optymalizację zamkniętego cyklu wykonano dla $N=4$ (dwa dimery), ponieważ Runda 4 sprawdzała skalowanie mechanizmu dimerowego dla $N = 2, 4, 6$. W bilansie pominięto zewnętrzne zużycie energii chłodzenia samego kriostatu (uwzględniono wyłącznie termodynamiczną pracę napędów $W_{\mathrm{charge}}, W_{\mathrm{lock+unlock}}, W_{\mathrm{extracted}}$).

---

### Pliki wygenerowane w Rundzie 5
- Skrypty: [sim_r5.py](sim_r5.py), [r5_stage1_finite_T.py](r5_stage1_finite_T.py), [r5_stage2_full_cycle.py](r5_stage2_full_cycle.py), [r5_stage3_pareto.py](r5_stage3_pareto.py), [r5_stage4_blueprint.py](r5_stage4_blueprint.py), [plot_round5.py](plot_round5.py)
- Dane i testy: [experiments_round5.csv](experiments_round5.csv), [test_validator_round5.py](test_validator_round5.py), [results_r5](results_r5)
- Wykresy: [r5_finite_T_and_1f_noise.png](r5_finite_T_and_1f_noise.png), [r5_full_cycle_eta_RT.png](r5_full_cycle_eta_RT.png), [r5_pareto_crossover.png](r5_pareto_crossover.png)
