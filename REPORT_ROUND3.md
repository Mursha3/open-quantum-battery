# Raport Badawczy — Runda 3: Granice Przewagi Kwantowej, Termodynamiczny Audyt DFS i Otwarta Bateria Dickego

> [!IMPORTANT]
> **Główny wniosek Rundy 3 (brutalnie szczery):** Każdy z trzech eksperymentów obalił naiwne intuicje z literatury i ujawnił twardą granicę fizyczną:
> 1. **Eksperyment 1 (Mapa fazowa $N=4$):** Nie istnieje linia graniczna $\Gamma=1$ w żadnym z paneli — zachodzi **ostra dychotomia**. Dzięki samouśrednianiu (self-averaging) na 6 wiązaniach układu `all-to-all`, odporna przewaga mocy $`\Gamma_{P,\text{rob}} \in [1.220,\,1.386]`$ **przetrwała na całej mapie** aż do $`\delta J = 15\%`$ i $\gamma_1 = 0.12$. Jednocześnie odporna retencja $`\Gamma_{W,\text{rob}} \in [0.807,\,0.998]`$ **przegrywa z $J=0$ w każdym punkcie siatki** przez dodatkowe defazowanie stanów splątanych ($E_{\mathcal{N}} \approx 1.1\text{--}1.3$).
> 2. **Eksperyment 2 (Przeciekający DFS):** Wszystkie poprzeczne strategie RF — zarówno dynamiczne odsprzęganie (`CPMG-2`, `XY3`, `XY4`), jak i ciągły spin-lock (`cont_sxy`) — tworzą **iluzję uszczelniania DFS** (pozorna retencja aż do $`104.5\%`$!). Ścisły audyt termodynamiczny wykazał, że wstrzyknięta energia $E_{\text{inj}}$ jest **ściśle większa od zysku $\Delta W_{\text{hold}}$ dla każdego $r$** ($\Delta W - E_{\text{inj}} < 0$, do $-0.828$ przy $r=0.50$): impulsy RF działają jak **ukryta doładowarka** populacji rozpadłej do $\vert gggg\rangle$. Jedyną metodą o **dodatnim bilansie netto** ($\Delta W - E_{\text{inj}} > 0$ dla wszystkich $r$) jest bezenergetyczna przerwa dimerowa Heisenberga (`heis_gap`, $[H_{\text{gap}}, H_B] = 0$), która redukuje rozrzut $\sigma(W_{\text{hold}})$ **5-krotnie**, choć z zasady nie może zatrzymać niekoherentnego rozpadu lokalnego ($r>0$).
> 3. **Eksperyment 3 (Otwarta bateria Dickego, $N=2..6$):** Wspólny rezonator o stałej objętości ($g_{\text{eff}} = g_0 = 0.5$, 1 foton/kubit) **przełamuje nie tylko sufit 2-ciałowy $\alpha \le 1$, ale też unitarne skalowanie Ferraro $\alpha = 1.5$**: kolektywny Tavis-Cummings osiąga **$\alpha_{\text{avg}} = 1.80 \pm 0.09$** ($\Gamma_P = 2.92$ dla $N=6$), pełny Dicke **$\alpha_{\text{avg}} = 1.89 \pm 0.11$** ($\Gamma_P = 3.85$), a weryfikacja na pełnej przestrzeni $2^N$ z lokalnym szumem kubitów ($N=2..4$) daje **$\alpha_{\text{avg}} = 1.91 \pm 0.09$** — w wyniku nieoczywistej **synergii dyssypatywnej** (krótszy czas $T_{\text{charge}}$ wykładniczo tłumi straty, więc $W_{\text{end}}/N$ *rośnie* z $N$). Jednak przy uczciwej normalizacji Kaca ($g_{\text{eff}} = g_0/\sqrt{N}$, stała energia sprzężenia na kubit przy objętości $V \propto N$) przewaga **całkowicie znika**: $\alpha_{\text{avg}} = 0.93 \pm 0.01$, $\Gamma_P = 0.84 \to 0.78 < 1$, a rosnące splątanie wnęka–bateria $S(\rho_B)$ degraduje retencję ($\Gamma_W = 0.70 \to 0.57$).

---

## 1. Dyscyplina numeryczna i rozszerzenia `validator.py`

Wszystkie 90 zapisanych eksperymentów w [experiments_round3.csv](experiments_round3.csv) przeszły twardą, automatyczną walidację przed zapisem (zero ręcznych obejść). Zachowano pełną kompatybilność wsteczną z testami Rundy 1 (`10/10`) i Rundy 2 (`6/6`) oraz dodano dedykowane testy jednostkowe Rundy 3 w [test_validator_round3.py](test_validator_round3.py) (`3/3` PASS):

| Moduł walidatora | Twarde kryteria akceptacji | Wynik weryfikacji |
| :--- | :--- | :--- |
| `validate_round2` (Exp 1) | $\vert\mathrm{Tr}(\rho)-1\vert < 10^{-6}$, $\lambda_{\min}(\rho) \ge -10^{-6}$, $\Vert V(t)\Vert_{\text{op}} \le N\Omega_{\max} = 4.0$, pasmo $`< 1\%`$, zbieżność $2\times$ kroków $`< 0.5\%`$ | **28/28 PASS** (`step_err <= 2.3e-5`) |
| `validate_hold_stabilization` (Exp 2) | Jak wyżej dla fazy `hold` ($\tau_{\text{hold}} = 6.0$) + pełny audyt termodynamiczny $`E_{\text{inj}} = \int \mathrm{Tr}(\dot{\rho}_{\text{unit}} H_B)\,dt`$ oraz fluencji $`\mathcal{A}_{\text{hold}} = \int \Vert V_{\text{hold}}(t)\Vert_{\text{op}}\,dt`$ | **35/35 PASS** (`step_err <= 9.1e-5`); test jednostkowy potwierdził wykrywanie pompowania na $\vert gggg\rangle$ |
| `validate_dicke_simulation` (Exp 3) | Hermitowskość/ślad/PSD $< 10^{-6}$, **ogon Focka** $\max_t \mathrm{Tr}(\vert N_{\text{fock}}-1\rangle\langle N_{\text{fock}}-1\vert\rho(t)) < 10^{-4}$, **zbieżność obcięcia** ($N_{\text{fock}}$ vs $N_{\text{fock}}+4$) $`< 0.5\%`$, zbieżność $2\times$ kroków $`< 0.5\%`$ | **27/27 PASS** (`fock_err <= 3.5e-6`, `step_err <= 7.0e-6`, `tail <= 2.75e-5`); test jednostkowy odrzucił niedobcięte $N_{\text{fock}}=5$ i potwierdził zgodność bazy Dickego spin-$`J`$ z pełną $2^N$ do $< 6.6\times 10^{-6}$ dla $N=2,3,4$ |

---

## 2. Eksperyment 1: Mapa fazowa przetrwania przewagi kwantowej (Disorder vs Dissipation)

### Protokół i normalizacja
Dla $N=4$ kubitów zbadano siatkę $4 \times 6 = 24$ punktów: $`\gamma_1 \in \{0.01,\, 0.03,\, 0.06,\, 0.12\}`$ ($\gamma_\phi = 3\gamma_1$) oraz rozrzut sprzężeń $`\delta J \in \{0\%,\, 2\%,\, 5\%,\, 8\%,\, 12\%,\, 15\%\}`$, przy stałym szumie sprzętowym odstrojeń kubitów $`\delta\omega_i \in [-5\%, +5\%]\omega_0`$ i kalibracji amplitudy $`\delta A \in [-5\%, +5\%]`$.
- W każdym punkcie trenowano wielo-ansamblowo (CMA-ES na 10 realizacjach treningowych, finalna ewaluacja na niezależnym zbiorze 25 realizacji testowych) zarówno układ referencyjny `J=0` (`sxy`), jak i układ oddziałujący `pair_xy` (`all-to-all` + dwukwadraturowe pole `sxy` z gładko modulowanym $J(t)$ i optymalizowanym czasem $T_{\text{charge}}$ przy ścisłym ograniczeniu $\Vert V(t)\Vert_{\text{op}} \le 4.0$).
- Funkcja odporności: metryka konserwatywna $\mu - \sigma$ po 25 realizacjach testowych:
  ```math
  \Gamma_{P,\text{rob}} = \frac{P_{\text{rob}}(\text{pair\_xy})}{P_{\text{rob}}(J=0)}, \qquad \Gamma_{W,\text{rob}} = \frac{W_{\text{hold,rob}}(\text{pair\_xy})}{W_{\text{hold,rob}}(J=0)}, \qquad X_{\text{rob}} = \mathbb{E}[X] - \mathrm{Std}[X].
  ```

![Mapa fazowa przetrwania przewagi kwantowej](phase_diagram_robustness.png)

### Wyniki liczbowe — Baseline `J=0` (robust `sxy`, 25 testów)

| $\gamma_1$ | $\gamma_\phi$ | $T_{\text{charge}}$ | $W_{\text{hold}}$ (śr. $\pm$ std) | $W_{\text{hold,rob}}$ | $P_{\text{avg}}$ (śr. $\pm$ std) | $P_{\text{avg,rob}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.01` | `0.03` | `1.948` | `7.185 ± 0.135` | `7.050` | `3.851 ± 0.070` | `3.781` |
| `0.03` | `0.09` | `1.937` | `6.035 ± 0.130` | `5.905` | `3.577 ± 0.071` | `3.506` |
| `0.06` | `0.18` | `1.920` | `4.535 ± 0.107` | `4.428` | `3.210 ± 0.063` | `3.147` |
| `0.12` | `0.36` | `1.873` | `1.945 ± 0.099` | `1.845` | `2.520 ± 0.061` | `2.459` |

### Siatka 2D `pair_xy` vs `J=0` ($\Gamma_{P,\text{rob}}$ / $\Gamma_{W,\text{rob}}$)

| $\gamma_1 \setminus \delta J$ | `0%` | `2%` | `5%` | `8%` | `12%` | `15%` | $T_{\text{charge}}$ | $\max E_{\mathcal{N}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.01`** | **1.370** / 0.991 | **1.332** / 0.998 | **1.332** / 0.996 | **1.331** / 0.993 | **1.325** / 0.987 | **1.318** / 0.981 | `1.42–1.46` | `1.29` |
| **`0.03`** | **1.378** / 0.993 | **1.377** / 0.993 | **1.376** / 0.991 | **1.373** / 0.987 | **1.366** / 0.980 | **1.359** / 0.972 | `1.405` | `1.25` |
| **`0.06`** | **1.241** / 0.942 | **1.241** / 0.942 | **1.239** / 0.937 | **1.235** / 0.930 | **1.227** / 0.917 | **1.220** / 0.904 | `1.509` | `1.18` |
| **`0.12`** | **1.310** / 0.933 | **1.309** / 0.930 | **1.308** / 0.924 | **1.305** / 0.913 | **1.298** / 0.893 | **1.386** / 0.807 | `1.405` (`1.285`) | `1.07–1.09` |

*Kontrola diagnostyczna czystego celu $`W_{\text{hold}}`$ przy $`\gamma_1 = 0.06`$ (bez wagi mocy w funkcji celu):*
- $`\delta J = 0\%`$: $\Gamma_{W,\text{rob}} = 0.881$, $\Gamma_{P,\text{rob}} = 1.368$ ($T=1.328$);
- $`\delta J = 5\%`$: $\Gamma_{W,\text{rob}} = 0.930$, $\Gamma_{P,\text{rob}} = 1.216$ ($T=1.522$);
- $`\delta J = 12\%`$: $\Gamma_{W,\text{rob}} = 0.761$, $\Gamma_{P,\text{rob}} = 1.062$ ($T=1.561$).

### Wyjaśnienie fizyczne i brutalnie szczery werdykt
1. **Brak klasycznej krzywej $\Gamma = 1$ — odkrycie dychotomii Moc vs Retencja:** Wbrew oczekiwaniu, że istnieje pojedyncza granica $\delta J_{\text{crit}}(\gamma_1)$ dzieląca fazę „przewagi” od fazy „porażki”, mapa rozszczepia się na dwie całkowicie rozdzielne płaszczyzny:
   - **Dla mocy ($\Gamma_{P,\text{rob}}$):** Przewaga **nigdy nie spada poniżej 1** — w całym badanym obszarze $`\delta J \le 15\%`$ i $\gamma_1 \le 0.12$ wynosi od $`+22.0\%`$ do $`+38.6\%`$! Dzieje się tak z dwóch powodów: (i) operator dwuwzbudzeń `pair_xy` skraca czas ładowania z $T \approx 1.92$ do $T \approx 1.40\text{--}1.51$ przy zachowaniu tej samej normy $\Vert V\Vert_{\text{op}} \le 4.0$, oraz (ii) w topologii `all-to-all` ($K_4$, 6 wiązań) statyczny rozrzut poszczególnych sprzężeń $J_{ij}$ podlega **samouśrednianiu** ($`\sim \delta J / \sqrt{6} \approx 6\%`$ nawet przy $`\delta J = 15\%`$), dzięki czemu wariancja mocy $\mathrm{Std}[P_{\text{avg}}]$ rośnie zaledwie o ~25–38% w całym zakresie $`\delta J = 0\text{--}15\%`$.
   - **Dla retencji ($\Gamma_{W,\text{rob}}$):** Nawet przy $`\delta J = 0\%`$ i nawet przy optymalizacji nastawionej wyłącznie na $W_{\text{hold}}$, układ oddziałujący **nigdy nie pokonuje odpornego $J=0$** ($\Gamma_{W,\text{rob}} \le 0.998$). Przyczyną jest nieodłączny koszt splątania w układzie otwartym: stany pośrednie o dużej negatywności logarytmicznej ($E_{\mathcal{N}} \approx 1.1\text{--}1.3$) zawierają koherencje wielokubitowe, które defazują z efektywną szybkością skalującą się z odległością Hamminga pod wpływem lokalnego $\gamma_\phi = 3\gamma_1$. Dodatkowo w punkcie $`(\gamma_1=0.12,\, \delta J=15\%)`$ optymalizator kompozytowy świadomie skrócił czas do $T=1.285$, wypychając $\Gamma_{P,\text{rob}} = 1.386$ kosztem spadku $\Gamma_{W,\text{rob}} = 0.807$.
2. **Kiedy splątane ładowanie ma sens sprzętowo?** Wyłącznie w aplikacjach **high-power / burst charging** (liczy się czas dostarczenia ładunku i średnia moc $P_{\text{avg}}$), gdzie zysk $`+22\text{--}38\%`$ jest zaskakująco niewrażliwy na 15% błędy kalibracji sprzężeń. Jeśli jedynym kryterium jest maksymalna zachowana ergotropia $W_{\text{hold}}$ przy rozstrojeniach $`\pm 5\%`$ i silnym defazowaniu, niezależny układ $J=0$ z odpornym impulsem `sxy` pozostaje niepokonany.

---

## 3. Eksperyment 2: Uszczelnianie „przeciekającego” DFS i termodynamiczny audyt stabilizacji

### Protokół i ścisłe rozdzielenie kosztów energetycznych
Dla $N=4$, $\tau_{\text{hold}} = 6.0$ wprowadzono hybrydowy model szumu: kanał kolektywny ($\gamma_{\text{col},1} = 0.06$, $\gamma_{\text{col},\phi} = 0.18$) + lokalny wyciek $`r = \gamma_{\text{loc}}/\gamma_{\text{col}} \in \{0.00,\, 0.05,\, 0.10,\, 0.20,\, 0.50\}`$ + statyczne rozstrojenia częstotliwości $`\delta\omega_i \in [-3\%, +3\%]\omega_0`$ (uśrednione po 5 losowych realizacjach rozstrojenia, każda z pełną fazą ładowania z Rundy 2 `A_col_dfs_long_N4` dla stanów ciemnych vs `J=0` dla stanu jasnego `bright`).

Aby uniemożliwić „oszukiwanie” przez ukryte doładowywanie baterii podczas przechowywania, w każdym eksperymencie obliczono dokładny bilans pracy wstrzykniętej przez pole stabilizujące $V_{\text{hold}}(t)$ do hamiltonianu baterii $H_B$:
```math
E_{\text{inj}} = \int_0^{\tau_{\text{hold}}} \mathrm{Tr}\!\left(-i[V_{\text{hold}}(t), \rho(t)]\, H_B\right) dt, \qquad \Delta W_{\text{netto}} = \underbrace{\big(W_{\text{hold}} - W_{\text{hold}}^{\text{pasywny}}\big)}_{\Delta W_{\text{hold}}} - E_{\text{inj}},
```
oraz raportowano osobno fluencję sterowania $`\mathcal{A}_{\text{hold}} = \int_0^{\tau_{\text{hold}}} \Vert V_{\text{hold}}(t)\Vert_{\text{op}}\,dt`$ (darmowy pasywny hold ma $E_{\text{inj}} = 0$ i $\mathcal{A}_{\text{hold}} = 0$).

![Uszczelnianie przeciekającego DFS i audyt termodynamiczny](leaky_dfs_stabilization.png)

### Wyniki liczbowe — Retencja $W_{\text{hold}}(\tau=6.0)$ i bilans termodynamiczny (5 realizacji $`\delta\omega \in \pm 3\%`$)

| $r = \frac{\gamma_{\text{loc}}}{\gamma_{\text{col}}}$ | Strategia `hold` | $W_{\text{hold}}$ (śr. $\pm$ std) | Retencja | $\Delta W_{\text{hold}}$ vs pasywny | $E_{\text{inj}}$ | **Bilans netto $\Delta W - E_{\text{inj}}$** | Fluencja $\mathcal{A}_{\text{hold}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.00`** | `bright_J0_passive` | `2.199 ± 0.011` | `0.345` | — | `0.000` | `0.000` | `0.00` |
| | `dfs_passive` *(darmowy)* | `3.234 ± 0.085` | `0.936` | `0.000` | `0.000` | `0.000` | `0.00` |
| | `dfs_dd_cpmg2` ($\vert u\vert\le 1$) | `3.470 ± 0.019` | `1.004` | `+0.236` | `+0.292` | **`-0.056`** | `12.57` |
| | `dfs_dd_xy3` ($\vert u\vert\le 1$) | `3.599 ± 0.019` | `1.041` | `+0.365` | `+0.428` | **`-0.063`** | `18.85` |
| | `dfs_dd_xy4_hiamp` ($\vert u\vert\le 2$) | `3.477 ± 0.017` | `1.006` | `+0.242` | `+0.292` | **`-0.050`** | `25.13` |
| | `dfs_active_cont_sxy` ($\vert u\vert\le 1$) | `3.612 ± 0.019` | `1.045` | `+0.377` | `+0.436` | **`-0.058`** | `19.45` |
| | **`dfs_active_heis_gap`** | **`3.310 ± 0.017`** | **`0.958`** | **`+0.076`** | **`+0.007`** | **`+0.069`** | `21.66` |
| **`0.05`** | `bright_J0_passive` | `1.906 ± 0.009` | `0.304` | — | `0.000` | `0.000` | `0.00` |
| | `dfs_passive` *(darmowy)* | `2.705 ± 0.080` | `0.813` | `0.000` | `0.000` | `0.000` | `0.00` |
| | `dfs_dd_xy3` ($\vert u\vert\le 1$) | `3.176 ± 0.020` | `0.955` | `+0.471` | `+0.611` | **`-0.140`** | `18.85` |
| | `dfs_active_cont_sxy` ($\vert u\vert\le 1$) | `3.184 ± 0.023` | `0.957` | `+0.479` | `+0.619` | **`-0.140`** | `18.53` |
| | **`dfs_active_heis_gap`** | **`2.768 ± 0.015`** | **`0.832`** | **`+0.063`** | **`+0.006`** | **`+0.057`** | `21.70` |
| **`0.10`** | `bright_J0_passive` | `1.638 ± 0.008` | `0.265` | — | `0.000` | `0.000` | `0.00` |
| | `dfs_passive` *(darmowy)* | `2.302 ± 0.072` | `0.716` | `0.000` | `0.000` | `0.000` | `0.00` |
| | `dfs_dd_cpmg2` ($\vert u\vert\le 1$) | `2.667 ± 0.017` | `0.830` | `+0.365` | `+0.623` | **`-0.259`** | `12.57` |
| | `dfs_dd_xy3` ($\vert u\vert\le 1$) | `2.824 ± 0.018` | `0.878` | `+0.522` | `+0.786` | **`-0.264`** | `18.85` |
| | `dfs_dd_xy4_hiamp` ($\vert u\vert\le 2$) | `2.679 ± 0.015` | `0.833` | `+0.376` | `+0.634` | **`-0.258`** | `25.13` |
| | `dfs_active_cont_sxy` ($\vert u\vert\le 1$) | `2.837 ± 0.018` | `0.882` | `+0.535` | `+0.797` | **`-0.262`** | `19.10` |
| | **`dfs_active_heis_gap`** | **`2.360 ± 0.013`** | **`0.734`** | **`+0.057`** | **`+0.005`** | **`+0.052`** | `21.72` |
| **`0.20`** | `bright_J0_passive` | `1.173 ± 0.006` | `0.195` | — | `0.000` | `0.000` | `0.00` |
| | `dfs_passive` *(darmowy)* | `1.620 ± 0.056` | `0.537` | `0.000` | `0.000` | `0.000` | `0.00` |
| | `dfs_active_cont_sxy` ($\vert u\vert\le 1$) | `2.254 ± 0.016` | `0.748` | `+0.635` | `+1.120` | **`-0.486`** | `18.81` |
| | **`dfs_active_heis_gap`** | **`1.666 ± 0.008`** | **`0.553`** | **`+0.046`** | **`+0.004`** | **`+0.042`** | `21.74` |
| **`0.50`** | `bright_J0_passive` | `0.259 ± 0.001` | `0.047` | — | `0.000` | `0.000` | `0.00` |
| | `dfs_passive` *(darmowy)* | `0.346 ± 0.019` | `0.138` | `0.000` | `0.000` | `0.000` | `0.00` |
| | `dfs_dd_xy3` ($\vert u\vert\le 1$) | `1.184 ± 0.006` | `0.472` | `+0.837` | `+1.961` | **`-1.124`** | `18.85` |
| | `dfs_active_cont_sxy` ($\vert u\vert\le 1$) | `1.664 ± 0.018` | `0.663` | `+1.318` | `+2.146` | **`-0.828`** | `7.16` |
| | **`dfs_active_heis_gap`** | **`0.364 ± 0.003`** | **`0.145`** | **`+0.017`** | **`+0.002`** | **`+0.015`** | `21.91` |

### Kluczowe odkrycia fizyczne Eksperymentu 2
1. **Przewaga pasywnego DFS przetrwała aż do $r = 0.50$:** Nawet przy rozstrojeniu $`\pm 3\%`$ i silnym lokalnym przecieku, całkowicie darmowy `dfs_passive` zachowuje **+34% do +47% więcej ergotropii** niż `bright_J0_passive` (np. `2.302` vs `1.638` przy $r=0.10$; `0.346` vs `0.259` przy $r=0.50$).
2. **Termodynamiczna iluzja dynamicznego odsprzęgania (Hidden Trickle-Recharging):** Gdyby patrzeć wyłącznie na panel A (retencję $W_{\text{hold}}$), można by fałszywie ogłosić „spektakularny sukces” `XY3` i `cont_sxy` (retencja `104.5%` przy $r=0$, `+1.318` przy $r=0.50$). Panel B brutalnie demaskuje mechanizm:
   - Ponieważ realnie naładowany stan DFS nie jest czystym singletem (ma niezerową populację stanu podstawowego $\vert gggg\rangle$, dodatkowo zasilaną przez lokalną relaksację $r>0$), poprzeczne impulsy $\sigma_x, \sigma_y$ (`CPMG-2`, `XY3`, `XY4`, `cont_sxy`) **nie komutują z $H_B$** i w trakcie „przechowywania” w sposób ciągły pompują energię z generatora RF do $\vert gggg\rangle$.
   - Sprawność tej ukrytej doładowarki wynosi zawsze $\Delta W_{\text{hold}} / E_{\text{inj}} < 1$ (od ~86% przy $r=0$ do ~43–61% przy $r=0.50$). Z termodynamicznego punktu widzenia **każdy z tych protokołów przynosi stratę netto energii** ($`\Delta W - E_{\text{inj}} \in [-1.124,\,-0.050]`$).
3. **Fizyczne ograniczenie pasma dla `XY4`:** 4 gładkie impulsy $\pi$ z obwiednią o narastaniu z pasmem $`<1\%`$ wymagają pola powierzchni $`\int \vert u(t)\vert\,dt \ge 4 \times \frac{\pi}{2} = 6.283 > \tau_{\text{hold}} = 6.0`$ przy limicie $\vert u\vert \le 1.0$. Stąd maksymalną fizyczną sekwencją przy $\vert u\vert \le 1$ jest `XY3`, a `XY4` wymaga podwojenia limitu mocy do $\vert u\vert \le 2.0$ (koszt fluencji $\mathcal{A} = 25.13$).
4. **Jedynym termodynamicznie uczciwym stabilizatorem jest inżynieria przerwy energetycznej (`dfs_active_heis_gap`):** Włączenie podczas `hold` izotropowego sprzężenia Heisenberga na dwóch dimerach $`H_{\text{gap}} = J_{\text{gap}}(\vec{\sigma}_0\cdot\vec{\sigma}_1 + \vec{\sigma}_2\cdot\vec{\sigma}_3)`$ ściśle komutuje z $H_B$ ($[H_{\text{gap}}, H_B] = 0$, więc $E_{\text{inj}} \approx 0$; szczątkowe `0.002–0.007` pochodzi wyłącznie z niejednorodności $\delta\omega_i$) i otwiera przerwę energetyczną $`4 J_{\text{gap}}`$ między singletem DFS a stanami trypletowymi. Efekt: **dodatni bilans netto w każdym punkcie** ($+0.069$ przy $r=0$, $+0.052$ przy $r=0.10$) oraz **5-krotna redukcja wrażliwości na rozstrojenie $\delta\omega_i$** ($\sigma$ spada z `0.085` do `0.017`). Jednocześnie wynik ten stawia twardą granicę: żadne lokalne ani wielociałowe sterowanie unitarne nie potrafi „naprawić” niekoherentnego, markowowskiego rozpadu lokalnego $r > 0$ bez wstrzykiwania świeżej pracy z zewnątrz.

---

## 4. Eksperyment 3: Przełamanie sufitu $\alpha \le 1$ — Otwarta Bateria Dickego / Tavis-Cummingsa

### Model fizyczny, baza Dickego i rygorystyczna walidacja przestrzeni Focka
Zbudowano otwarty model $N = 2..6$ kubitów ($\omega_0 = 2.0$) sprzężonych ze wspólnym modem rezonatora bozonowego ($`\omega_c = \omega_0 + \delta_c(t)`$), zainicjalizowanym w stanie Focka $\vert n_{\text{ph}} = N\rangle$ (stały budżet energetyczny **1 foton na kubit**). Uwzględniono dyssypację wnęki ($\kappa = 0.05$) oraz kubitów ($\gamma_1 = 0.06$, $\gamma_\phi = 0.18$). Po czasie $T_{\text{charge}}$ wnęka jest odsprzęgana, a bateria przechodzi pasywny hold $\tau_{\text{hold}} = 2.0$.

Porównano 4 fizycznie odrębne reżimy:
1. **Równoległy JC (`parallel_jc`):** $N$ niezależnych par (kubit + wnęka z $\vert1\rangle$, $g_0 = 0.5$): dokładne skalowanie liniowe $\alpha_{\text{avg}} = 1.000 \pm 0.000$ ($P_{\text{avg}}(N) = 0.3213\cdot N$, $W_{\text{end}}(N) = 0.9558\cdot N$, $W_{\text{hold}}(N) = 0.6216\cdot N$, retencja `0.650`).
2. **Kolektywny Tavis-Cummings (`tc_g0_static`, `tc_g0_opt`):** stała objętość wnęki ($g_{\text{eff}} = g_0 = 0.5$, $`H_{\text{int}} = g_0(a J_+ + a^\dagger J_-)`$) — przetestowano statyczny rezonans $\delta_c=0$ oraz optymalizowane odstrojenie CRAB $\delta_c(t)$.
3. **Pełny model Dickego (`dicke_g0_opt`):** z członami przeciwbieżnymi $g_0(a + a^\dagger)(J_+ + J_-)$, wchodzący w reżim ultrasilnego sprzężenia ($`g_0\sqrt{N} = 1.225 \approx 0.61\,\omega_0`$ dla $N=6$).
4. **Kolektywny TC z normalizacją Kaca (`tc_kac_opt`):** $g_{\text{eff}} = g_0 / \sqrt{N}$ (uczciwe skalowanie przy wzroście objętości wnęki $V \propto N$, zachowujące intensywność normy sprzężenia na kubit).

Dla $N=2..6$ wykorzystano dokładną symetryczną bazę Dickego ($J = N/2$, wymiar $N+1$ zamiast $2^N$), zwalidowaną względem pełnej przestrzeni $2^N$ dla $N=2,3,4$ z błędem $< 6.6\times 10^{-6}$, a ponadto wykonano niezależne symulacje na **pełnej przestrzeni $2^N$ z lokalnym (niezależnym) szumem na każdym kubicie** (`tc_g0_local`, `tc_kac_local`) dla $N=2, 3, 4$, aby wykluczyć artefakt symetrii kolektywnej.

![Skalowanie otwartej baterii Dickego i zbieżność Focka](dicke_battery_scaling.png)

### Wykładniki skalowania mocy $P(N) \propto N^\alpha$ (dopasowanie log-log z niepewnością standardową)

| Reżim fizyczny | Zakres $N$ | $\alpha_{\text{avg}} \pm \sigma_\alpha$ | $\alpha_{\text{peak}} \pm \sigma_\alpha$ | $\Gamma_P(N=4)$ | $\Gamma_P(N_{\max})$ | $\Gamma_W(N_{\max})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Równoległy JC ($N \times \vert g,1\rangle$) | `2..6` | `1.000 ± 0.000` | `1.000 ± 0.000` | `1.000` | `1.000` | `1.000` |
| **Kac TC ($g_0/\sqrt{N}$, opt.)** | `2..6` | **`0.931 ± 0.007`** | **`0.983 ± 0.016`** | `0.809` | `0.784` ($N=6$) | `0.567` |
| **Kolektywny TC ($g_0$, statyczny)** | `2..6` | **`1.795 ± 0.090`** | **`1.670 ± 0.022`** | `2.251` | **`2.919`** ($N=6$) | **`1.028`** |
| **Kolektywny TC ($g_0$, opt. $\delta_c$)** | `2..6` | **`1.795 ± 0.090`** | **`1.670 ± 0.022`** | `2.251` | **`2.919`** ($N=6$) | **`1.028`** |
| **Pełny Dicke ($g_0$, opt. $\delta_c$)** | `2..6` | **`1.895 ± 0.111`** | **`1.892 ± 0.079`** | `2.184` | **`3.847`** ($N=6$) | `0.781` |
| **TC $g_0$ — szum lokalny ($2^N$)** | `2..4` | **`1.907 ± 0.086`** | **`1.864 ± 0.086`** | **`2.204`** | `2.204` ($N=4$) | `0.989` |
| Kac TC — szum lokalny ($2^N$) | `2..4` | `1.216 ± 0.162`* | `1.135 ± 0.036`* | `0.716` | `0.716` ($N=4$) | `0.553` |

*\*Uwaga krytyczna dla `tc_kac_local`: pozorne $`\alpha > 1`$ na zaledwie 3 punktach $`N=2,3,4`$ wynika wyłącznie z bardzo niskiej wartości początkowej $`\Gamma_P(2) = 0.623 \to 0.746 \to 0.716`$; w każdym $`N`$ układ ten przegrywa z równoległym JC o ponad 25%!*

### Szczegółowa tabela skalowania (TC $g_0$, Pełny Dicke $g_0$, Kac TC $g_0/\sqrt{N}$)

| $N$ | TC $g_0$: $T_c$ / $W_{\text{end}}/N$ / $\Gamma_P$ / $\Gamma_W$ / $S(\rho_B)$ | Dicke $g_0$: $T_c$ / $N_{\text{fock}}$ / $\Gamma_P$ / $\Gamma_W$ / $S(\rho_B)$ | Kac TC: $T_c$ / $\Gamma_P$ / $\Gamma_W$ / $S(\rho_B)$ |
| :---: | :---: | :---: | :---: |
| **`2`** | `2.352` / `0.883` / `1.169` / `0.934` / `1.44 b` | `1.764` / `14` / `1.334` / `0.818` / `1.37 b` | `2.503` / `0.843` / `0.701` / `1.43 b` |
| **`3`** | `1.593` / `0.979` / `1.913` / **`1.009`** / `1.64 b` | `1.514` / `16` / `1.868` / `0.904` / `1.70 b` | `2.807` / `0.830` / `0.725` / `1.79 b` |
| **`4`** | `1.466` / `1.060` / `2.251` / **`1.074`** / `1.86 b` | `1.377` / `18` / `2.184` / `0.957` / `2.00 b` | `2.792` / `0.809` / `0.691` / `2.03 b` |
| **`5`** | `1.370` / `1.103` / `2.505` / **`1.098`** / `2.04 b` | `1.049` / `20` / `2.709` / `0.879` / `2.26 b` | `2.854` / `0.792` / `0.641` / `2.25 b` |
| **`6`** | `1.168` / `1.096` / **`2.919`** / **`1.028`** / `2.13 b` | `0.639` / `22` / **`3.847`** / `0.781` / `2.61 b` | `2.812` / `0.784` / `0.567` / `2.41 b` |

### Walidacja obcięcia Focka (Pełny Dicke, $N=6, g_0=0.5$)
Test zbieżności na Panelu D pokazuje, jak niebezpieczne są zbyt małe obcięcia w reżimie ultrasilnego sprzężenia (człony $a^\dagger J_+$ generują wirtualne fotony powyżej początkowego $\vert n_{\text{ph}}=6\rangle$):
- $N_{\text{fock}} = 7$ (naiwne $N+1$): błąd względny $W_{\text{end}}$ wynosi **`34.5%`**, populacja ogona `1.000` (całkowicie niefizyczny wynik!).
- $N_{\text{fock}} = 11$: błąd `0.17%`, ale ogon nadal `4.08e-2` (odrzucony przez walidator).
- $N_{\text{fock}} = 19$: ogon `4.59e-4` (nadal powyżej progu $10^{-4}$).
- **$N_{\text{fock}} \ge 21$**: ogon `7.78e-5 < 10^{-4}`, błąd względny `5.5e-7` — wszystkie raportowane punkty Dickego dla $N=6$ policzono przy $N_{\text{fock}} = 22$ (`tail = 2.75e-5`, `fock_err = 2.55e-7`).

### Fizyczne wyjaśnienie wyników Eksperymentu 3
1. **Nieoczywiste odkrycie — Synergia Dyssypatywna ($\alpha \approx 1.80 > 1.50$):** W układzie zamkniętym (Ferraro et al., PRL 2018) kolektywna bateria Dickego skaluje moc jak $P \propto N^{3/2}$ ($\Gamma_P \propto \sqrt{N} = 2.45$ dla $N=6$). W naszym **otwartym** układzie $\Gamma_P(6) = 2.92$ (TC) i $3.85$ (Dicke), dając efektywne $\alpha_{\text{avg}} \approx 1.80\text{--}1.91$ — **wyższe niż w układzie bez szumu!** Mechanizm jest czysto fizyczny i piękny: ponieważ wspólny mod przyspiesza ładowanie ($T_c$ spada z `2.975` dla $N=1$ do `1.168` dla $N=6$), bateria spędza znacznie mniej czasu pod działaniem rozpadu $\kappa$ i $\gamma_1, \gamma_\phi$. W rezultacie ergotropia na kubit $W_{\text{end}}/N$ **rośnie z $N$** (`0.883 -> 1.103`), co nie tylko mnoży efekt $\sqrt{N}$ w mocy ładowania, ale też pozwala baterii TC $g_0$ pobić równoległą retencję ($\Gamma_W = 1.009\text{--}1.098$ dla $N=3..6$) mimo wyższego splątania z wnęką! Efekt ten w pełni przetrwał pod niezależnym, lokalnym szumem kubitów w przestrzeni $2^N$ (`tc_g0_local`: $\alpha_{\text{avg}} = 1.91 \pm 0.09$).
2. **Brutalna weryfikacja normalizacji Kaca ($g_0 / \sqrt{N}$):** Kiedy wyłączymy „darmowe” zagęszczanie gęstości energii sprzężenia w stałej objętości wnęki i narzucimy skalowanie Kaca $g_{\text{eff}} = g_0/\sqrt{N}$, kolektywne przyspieszenie zanika ($`T_c \approx 2.80 \approx T_c(N=1)`$). W zamian pozostaje wyłącznie **kara za splątanie wnęka–bateria**: po odsprzęgnięciu rezonatora ślad częściowy po modzie bozonowym zostawia baterię w stanie mieszanym o rosnącej entropii von Neumanna $S(\rho_B)$ (`1.43 -> 2.41` bitów; aż `3.44` bity przy szumie lokalnym dla $N=4$), co zamraża energię w części pasywnej i obniża zarówno moc ($\Gamma_P = 0.78$), jak i retencję ($\Gamma_W = 0.57$).
3. **Brak zysku z modulacji odstrojenia $\delta_c(t)$:** Dla początkowego stanu Focka $\vert n_{\text{ph}}=N\rangle$ i symetrycznego modelu TC statyczny rezonans $\delta_c = 0$ jest już optymalny (CRAB zbiega do $\delta_c(t) \approx 0$ z zyskiem $<10^{-5}$), ponieważ odstrajanie jedynie spowalnia oscylację Rabiego i wydłuża ekspozycję na straty $\kappa, \gamma_1$.
4. **Koszt ultrasilnego sprzężenia (Pełny Dicke):** Przy $N=6$ człony przeciwbieżne przyspieszają pierwszą oscylację do $T_c = 0.639$ ($\Gamma_P = 3.85$), ale drastycznie podbijają entropię splątania z wnęką ($S(\rho_B) = 2.61$ bity), przez co retencja po rozsprzęgnięciu spada poniżej równoległego JC ($\Gamma_W = 0.781$).

---

## 5. Podsumowanie końcowe: Czy pojawił się efekt wart osobnej pracy naukowej?

Tak — Runda 3 wyłoniła **dwa bardzo mocne tematy publikacyjne** i jeden ważny wynik inżynierski, które wykraczają poza standardowy przegląd literatury:

1. **Kandydat #1 (najwyższy potencjał publikacyjny): *„Dissipative Synergy: Transient Super-$`\sqrt{N}`$ Charging Advantage in Open Cavity Quantum Batteries”***
   - **Co jest nieoczywiste:** W powszechnej intuicji dyssypacja wyłącznie *osłabia* skalowanie kwantowe ($\alpha_{\text{open}} < \alpha_{\text{unitary}}$). Eksperyment 3 wykazał odwrotny efekt w skończonym reżimie $N=2..6$: kolektywne przyspieszenie $T_c \sim N^{-1/2}$ wykładniczo redukuje straty otwarte $\propto \exp(-\gamma T_c)$, co powoduje wzrost $W_{\text{end}}/N$ z $N$ i daje efektywny wykładnik $\alpha_{\text{avg}} \approx 1.80\text{--}1.91 > 1.50$ (potwierdzony także w pełnej przestrzeni $2^N$ przy szumie lokalnym!) — przy jednoczesnym precyzyjnym wyznaczeniu granicy załamania tej przewagi pod normalizacją Kaca ($\alpha = 0.93$, $\Gamma_P < 1$) oraz roli entropii rozsprzęgnięcia $S(\rho_B)$.
   - **Co warto dopisać do pełnej pracy:** Rozszerzenie do $N=12..20$ (metoda kumulantów / symetryczne równanie Lindblada z lokalną relaksacją typu PIQS — Permutational Invariant Quantum Solver), wyznaczenie analitycznego $N^*( \gamma_1, \kappa )$ maksymalizującego $W_{\text{end}}/N$ zanim dominować zacznie $S(\rho_B)$ oraz testy ze stanem koherentnym $\vert\alpha\rangle$ zamiast Focka $\vert N\rangle$.

2. **Kandydat #2 (bardzo czysty, ostry artykuł koncepcyjny): *„The Thermodynamic Illusion of Dynamical Decoupling in Leaky Decoherence-Free Quantum Batteries”***
   - **Co jest nieoczywiste:** Stosowanie standardowych sekwencji DD (`CPMG`, `XY4`) lub ciągłego spin-lockingu do „stabilizacji” baterii kwantowej w podprzestrzeni DFS daje spektakularne pozorne poprawy retencji (nawet $`>100\%`$), które w literaturze bez audytu pracy $E_{\text{inj}}$ łatwo pomylić z ochroną koherencji. Eksperyment 2 udowodnił ilościowo, że **100% tej przewagi (z nadwyżką strat) pochodzi z ukrytego doładowywania stanu $\vert gggg\rangle$**, i przeciwstawił temu jedyną termodynamicznie dodatnią strategię — inżynierię komutującej przerwy energetycznej ($[H_{\text{gap}}, H_B]=0$), która redukuje wrażliwość na rozstrojenie 5-krotnie przy $E_{\text{inj}} \approx 0$.
   - **Co warto dopisać do pełnej pracy:** Analiza kwantowego bilansu termodynamicznego dla pełnego cyklu (ładowanie + aktywne $H_{\text{gap}}$ z kosztem przełączania + ekstrakcja pracy) oraz testy w reżimie nie-markowowskim (szum $1/f$), gdzie DD może zyskać prawdziwą przewagę bez pompowania energii.

3. **Wynik inżynierski (Eksperyment 1):** Odkrycie **rozdwojenia mapy fazowej** dla zaburzonych baterii 2-ciałowych (`all-to-all`): odporność mocy na 15% błędy sprzężeń przez samouśrednianie ($1/\sqrt{M_{\text{bonds}}}$) przy jednoczesnej strukturalnej niemożności pokonania $J=0$ w retencji $W_{\text{hold}}$ pod lokalnym defazowaniem.
