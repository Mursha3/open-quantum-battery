# Raport Rundy 6: Audyt uczciwości rozładowania 2-kubitowego, realizm Si/SiGe ($\delta J$ i RTN) oraz pakowanie repozytorium

**Projekt:** [open-quantum-battery](README.md)  
**Dane:** [experiments_round6.csv](experiments_round6.csv) · **Testy:** [test_validator_round6.py](test_validator_round6.py) · **Wykres:** [r6_fair_discharge_and_rtn.png](r6_fair_discharge_and_rtn.png)

---

## Podsumowanie wykonawcze

Runda 6 usuwa trzy konkretne słabości metodologiczne wskazane w audycie wyników Rundy 5 oraz przygotowuje powtarzalną paczkę repozytorium (GitHub / Zenodo):

1. **Uczciwe rozładowanie 2-kubitowe dla `bright_J0`:** Zapewnienie baterii `bright_J0` dokładnie tej samej 5-kanałowej bazy sterowania `dimer_dfs` ($\Vert V(t)\Vert_{\mathrm{op}} \leq 4.0$, $T_{\mathrm{dis}} \leq 3.4$) istotnie poprawia jej odzysk pracy przy długim przechowywaniu (przy $\tau_{\mathrm{hold}}=6.0$: z $0.007$ / $`0.09\%`$ do $0.724$ / $`9.37\%`$ przy $T=0$ oraz $0.519$ / $`6.73\%`$ przy $T=0.15$). Uczciwy punkt przecięcia przesuwa się z $\tau_{\mathrm{crossover,local}} = 1.24$ / $1.16$ na **$\tau_{\mathrm{crossover,fair}} = 2.09$ ($T=0.00$) oraz $1.69$ ($T=0.15$, szum $1/f$)**.
2. **Realizm krzemu (wysoki szum ładunkowy $\delta J$ i niemarkowowski RTN):** Dla zaburzeń działających wyłącznie na przerwę `H_gap` wynik jest praktycznie niewrażliwy aż do $`\delta J = 30\%`$ ($`\eta_{\mathrm{RT}} = 67.0\%`$, redukcja rozrzutu $3.08\times$). Gdy ten sam rozrzut $\delta J$ dotyczy również spójnych bramek 2-kubitowych ładowania i rozładowania (`full_exchange`), zysk średni $\Delta W_{\mathrm{net,cons}}$ pozostaje dodatni ($\approx +0.40$), lecz **redukcja odchylenia standardowego załamuje się między $`10\%`$ a $`15\%`$** ($2.97\times \to 2.34\times \to 1.72\times \to 1.32\times \to 1.00\times$ przy $`30\%`$). W teście niemarkowowskiego RTN (50 trajektorii, brak markowowskiego defazowania) przerwa $+J_{\mathrm{gap}}$ zachowuje dodatni zysk netto względem pasywnego DFS dla wszystkich badanych częstości przełączania $`\gamma_{\mathrm{RTN}} \in \{0.1, 0.5, 2.0\}`$ ($\Delta W_{\mathrm{net,cons}} = +0.1429 \to +0.0241$ przy $`\delta J_{\mathrm{RTN}}=10\%`$).
3. **Wymóg fizyczny dla Si/SiGe:** Założony reżim dominacji dyssypacji kolektywnej ($r = \gamma_{\mathrm{loc}}/\gamma_{\mathrm{col}} = 0.10$) **nie zachodzi w izolowanych kropkach spinowych Si/SiGe** i wymaga sprzężenia dimerów ze wspólnym rezonatorem mikrofalowym (cavity-mediated collective decay).

---

## 1. Zadanie 1: Porównanie rozładowania lokalnego (`sxy`) i równoważnego 2-kubitowego (`dimer_dfs`)

Dla `bright_J0_2q` zastosowano dokładnie tę samą bazę operatorów co w `af_dimer_50` (`sx_A, sy_A, sx_B, sy_B, int`, limit $\Vert V(t)\Vert_{\mathrm{op}} \leq 4.0$, $`T_{\mathrm{dis}} \in \{2.4, 3.2\} \leq 3.4`$), optymalizowaną metodą dyskretnego sprzężonego GRAPE (Heun/RK2, L-BFGS-B, test zgodności gradientu z różnicą centralną $< 10^{-5}$ w [test_validator_round6.py](test_validator_round6.py)). Wyniki uśredniono na wszystkich **50 realizacjach sprzętowych** (`seed=5200`):

### Tabela 1a: $T = 0.00$ (50 realizacji sprzętu, $`\delta\omega \in \pm 3\%`$, $`\delta J_{\mathrm{gap}} \in \pm 5\%`$, $\Delta_{\mathrm{gap}}=0.95$, $`J_{\mathrm{cross}}=0.05\,J_{\mathrm{gap}}^*`$)

| $\tau_{\mathrm{hold}}$ | $W_{\mathrm{hold,erg}}$ (`bright`) | (a) `bright_J0_local` $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ | (b) `bright_J0_2q` (GRAPE) $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ | `af_dimer_50` ($+J_{\mathrm{gap}}^*$) $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ |
|---:|---:|:---:|:---:|:---:|
| $1.0$ | $5.137$ | $2.828 \pm 0.034$ / $`36.58\%`$ | **$3.412 \pm 0.025$** / $`44.14\%`$ | $2.585 \pm 0.028$ / **$`68.43\%`$** |
| $2.0$ | $4.264$ | $1.846 \pm 0.024$ / $`23.88\%`$ | **$2.672 \pm 0.022$** / $`34.57\%`$ | $2.599 \pm 0.022$ / **$`68.81\%`$** |
| $4.0$ | $2.736$ | $0.398 \pm 0.012$ / $`5.15\%`$ | $1.043 \pm 0.036$ / $`13.50\%`$ | **$2.535 \pm 0.025$** / **$`67.13\%`$** |
| $6.0$ | $1.612$ | $0.007 \pm 0.001$ / $`0.09\%`$ | $0.724 \pm 0.040$ / $`9.37\%`$ | **$2.423 \pm 0.026$** / **$`64.17\%`$** |
| $10.0$ | $0.469$ | $0.000 \pm 0.000$ / $`0.00\%`$ | $0.304 \pm 0.034$ / $`3.93\%`$ | **$2.240 \pm 0.026$** / **$`59.32\%`$** |
| $15.0$ | $0.035$ | $0.000 \pm 0.000$ / $`0.00\%`$ | $0.286 \pm 0.007^*$ / $`3.70\%`$ | **$2.025 \pm 0.026$** / **$`53.61\%`$** |

### Tabela 1b: $k_B T / \omega_0 = 0.15$, szum $1/f$ (50 realizacji sprzętu)

| $\tau_{\mathrm{hold}}$ | $W_{\mathrm{hold,erg}}$ (`bright`) | (a) `bright_J0_local` $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ | (b) `bright_J0_2q` (GRAPE) $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ | `af_dimer_50` ($+J_{\mathrm{gap}}^*$) $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ |
|---:|---:|:---:|:---:|:---:|
| $1.0$ | $5.118$ | $2.817 \pm 0.035$ / $`36.54\%`$ | **$3.180 \pm 0.033$** / $`41.24\%`$ | $2.668 \pm 0.032$ / **$`73.55\%`$** |
| $2.0$ | $4.246$ | $1.837 \pm 0.024$ / $`23.82\%`$ | $2.406 \pm 0.035$ / $`31.20\%`$ | **$2.633 \pm 0.030$** / **$`72.60\%`$** |
| $4.0$ | $2.722$ | $0.395 \pm 0.012$ / $`5.12\%`$ | $1.092 \pm 0.036$ / $`14.16\%`$ | **$2.544 \pm 0.028$** / **$`70.13\%`$** |
| $6.0$ | $1.601$ | $0.007 \pm 0.001$ / $`0.09\%`$ | $0.519 \pm 0.040$ / $`6.73\%`$ | **$2.433 \pm 0.031$** / **$`67.07\%`$** |
| $10.0$ | $0.463$ | $0.000 \pm 0.000$ / $`0.00\%`$ | $0.269 \pm 0.014$ / $`3.49\%`$ | **$2.253 \pm 0.028$** / **$`62.10\%`$** |
| $15.0$ | $0.034$ | $0.000 \pm 0.000$ / $`0.00\%`$ | $0.267 \pm 0.007^*$ / $`3.46\%`$ | **$2.028 \pm 0.030$** / **$`55.91\%`$** |

*\*Uwaga termodynamiczna dla $`\tau_{\mathrm{hold}} = 15.0`$:* dla `bright_J0_2q` wyciągnięta praca ($0.267\text{–}0.286$) przewyższa unitarną ergotropię stanu po przechowywaniu ($W_{\mathrm{hold,erg}} = 0.034\text{–}0.035$). Dzieje się tak dlatego, że podczas skończonego rozładowania ($T_{\mathrm{dis}}=3.20$) układ pozostaje sprzężony z zimną kąpielą ($`T/\omega_0 \in \{0.00, 0.15\}`$), która umożliwia odprowadzenie entropii i zamianę części energii swobodnej stanu termicznego/mieszanego na pracę (błąd I zasady $< 10^{-5}$).

### Punkty przecięcia (`af_dimer_50` vs `bright_J0`)

| Temperatura | $\tau_{\mathrm{crossover,local}}$ (tylko `sxy`) | **$\tau_{\mathrm{crossover,fair}}$ (równoważna baza 2q)** | $\tau_{\mathrm{crossover,erg}}$ (teoret. $W_{\mathrm{hold,erg}}$) |
|---|---:|---:|---:|
| $T = 0.00$ | $1.244$ | **$2.094$** | $3.794$ |
| $T = 0.15$ ($1/f$) | $1.158$ | **$1.692$** | $3.780$ |

### Sprawdzenie: czy punkt przecięcia zależy od jakości optymalizacji?

W tabelach 1a i 1b bateria `bright_J0_2q` była strojona krótko (2 starty, 55 iteracji), a `af_dimer_50` używała jednego impulsu z Rundy 5. Skrypt [r6_check_optimizer.py](r6_check_optimizer.py) stroi rozładowanie **obu** baterii tym samym optymalizatorem (do 300 iteracji, osobno dla każdego czasu przechowywania, te same limity mocy i gładkości) i ocenia je na tych samych 50 realizacjach. Dane: [optimizer_check.json](results_r6/optimizer_check.json).

| $\tau_{\mathrm{hold}}$ | `bright_J0_2q`, $T=0$ | `af_dimer_50`, $T=0$ | `bright_J0_2q`, $T=0.15$ | `af_dimer_50`, $T=0.15$ |
|---:|---:|---:|---:|---:|
| $1.0$ | **$3.847$** | $3.030$ | **$3.811$** | $3.006$ |
| $2.0$ | $2.864$ | **$2.889$** | $2.849$ | **$2.991$** |
| $3.0$ | $2.093$ | **$2.890$** | $2.077$ | **$2.924$** |
| $4.0$ | $1.477$ | **$2.826$** | $1.461$ | **$2.900$** |

**Wniosek:** obie baterie oddają więcej pracy niż w tabelach 1a i 1b, a punkt przecięcia zostaje blisko $\tau \approx 2$ (**$1.97$** przy $T=0$ i **$1.85$** przy $T=0.15$). Różnica między temperaturami z tabeli wyżej ($2.09$ i $1.69$) to w większości rozrzut optymalizatora, a nie fizyka. Wszystkie wartości $W_{\mathrm{ext}}$ są dolnymi oszacowaniami, bo może istnieć lepszy impuls.

---

## 2. Zadanie 2: Wysoki szum ładunkowy $\delta J$ oraz niemarkowowski RTN

### 2a. Statyczny rozrzut wymiany $`\delta J \in [5\%, 30\%]`$ (50 realizacji, $\tau_{\mathrm{hold}}=6.0$, $r=0.10$, $k_B T/\omega_0 = 0.15$, szum $1/f$)

| $\delta J$ | `gap_only`: $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ / $\sigma_{\mathrm{red}}$ | `full_exchange` ($H_{\mathrm{gap}}$ + bramki 2q): $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ / $\Delta W_{\mathrm{net,cons}}$ / $\sigma_{\mathrm{red}}$ | `passive_split`: $W_{\mathrm{ext}}$ / $\eta_{\mathrm{RT}}$ |
|---:|:---:|:---:|:---:|
| $`5\%`$ | $2.433 \pm 0.031$ / $`67.1\%`$ / $3.11\times$ | $2.426 \pm 0.033$ / $`66.9\%`$ / $+0.4050$ / **$2.97\times$** | $2.036 \pm 0.098$ / $`56.2\%`$ |
| $`10\%`$ | $2.432 \pm 0.032$ / $`67.0\%`$ / $3.08\times$ | $2.406 \pm 0.043$ / $`66.5\%`$ / $+0.4059$ / **$2.34\times$** | $2.017 \pm 0.100$ / $`55.7\%`$ |
| $`15\%`$ | $2.431 \pm 0.032$ / $`67.0\%`$ / $3.05\times$ | $2.373 \pm 0.063$ / $`65.8\%`$ / $+0.4060$ / **$1.72\times$** | $1.985 \pm 0.108$ / $`55.0\%`$ |
| $`20\%`$ | $2.430 \pm 0.032$ / $`67.0\%`$ / $3.07\times$ | $2.327 \pm 0.095$ / $`64.8\%`$ / $+0.4041$ / **$1.32\times$** | $1.943 \pm 0.125$ / $`54.1\%`$ |
| $`30\%`$ | $2.428 \pm 0.032$ / $`67.0\%`$ / $3.08\times$ | $2.200 \pm 0.186$ / $`61.9\%`$ / $+0.3989$ / **$1.00\times$** | $1.832 \pm 0.187$ / $`51.5\%`$ |

**Wniosek:** W modelu `full_exchange` głównym ograniczeniem szumu ładunkowego w Si/SiGe **nie jest sama przerwa `H_gap`**, lecz spójne bramki 2-kubitowe ładowania i rozładowania (`zz_01`/`zz_23`). Średnia przewaga nad pasywnym DFS z tymi samymi błędami bramek utrzymuje się do $`\delta J = 30\%`$ ($\approx +0.40$), ale przewaga stabilizacji wariancji spada poniżej $2\times$ już przy $`\delta J \approx 12\text{–}15\%`$ i znika ($1.00\times$) przy $`30\%`$.

### 2b. Niemarkowowski szum telegraficzny (RTN, 50 trajektorii, $\tau_{\mathrm{hold}}=6.0$, $r=0.10$, $T/\omega_0=0.15$, $\gamma_\phi^{\mathrm{Markov}}=0$)

Symulacje wykonano w [sim_r6.py](sim_r6.py) metodą `expm_multiply` na przedziałowo-stałych harmonogramach przeskoków Poissona ($`A_\omega = 0.03\,\omega_0`$, statyczne przesunięcie $`\pm 1.5\%\,\omega_0`$, fluktuacje wymiany $`\delta J_{\mathrm{RTN}} \in \{10\%, 20\%\}`$, słaby rozpad $T_1$ z $\gamma_{\mathrm{col},1}=0.06, r=0.10$). Każda konfiguracja przeszła walidację zgodności trajektorii 0 z `qt.mesolve` ($< 10^{-6}$), wypukłości ergotropii oraz I zasady termodynamiki ($< 10^{-5}$):

| $\gamma_{\mathrm{RTN}}$ | Śr. liczba skoków / traj. | `passive_dfs`: $W(\bar{\rho})$ | `af_dimer` ($`\delta J_{\mathrm{RTN}}=10\%`$): $W(\bar{\rho})$ / $\Delta W_{\mathrm{net,cons}}$ / $\sigma_{\mathrm{red}}$ | `af_dimer` ($`\delta J_{\mathrm{RTN}}=20\%`$): $W(\bar{\rho})$ / $\Delta W_{\mathrm{net,cons}}$ / $\sigma_{\mathrm{red}}$ |
|---:|---:|---:|:---:|:---:|
| $0.1$ | $3.7$ | $2.6863$ | $2.8292$ / **$+0.1429$** / $4.32\times$ | $2.8096$ / **$+0.1233$** / $3.81\times$ |
| $0.5$ | $18.3$ | $2.7802$ | $2.8135$ / **$+0.0332$** / $2.34\times$ | $2.8049$ / **$+0.0246$** / $2.20\times$ |
| $2.0$ | $73.6$ | $2.8280$ | $2.8522$ / **$+0.0241$** / $2.56\times$ | $2.8497$ / **$+0.0216$** / $2.59\times$ |

*(Dla wszystkich punktów $`W_{\mathrm{switch}} \in [-0.094, -0.047]`$ i $`W_{\mathrm{switch}} + W_{J\text{-fluct}} < 0`$, więc konserwatywna korekta wynosi $`0.0`$.)* Wraz ze wzrostem $\gamma_{\mathrm{RTN}}$ zachodzi zawężenie ruchowe (motional narrowing), które naturalnie poprawia pasywny DFS ($2.686 \to 2.828$), zmniejszając względny zysk przerwy z $+0.143$ (wolny szum quasistatyczny) do $+0.024$ (szybki RTN), przy zachowaniu dodatniego bilansu netto oraz redukcji rozrzutu $2.2\text{–}4.3\times$.

![Runda 6: Uczciwe rozładowanie 2-kubitowe oraz testy realizmu Si/SiGe](r6_fair_discharge_and_rtn.png)

---

## 3. Wymóg sprzętowy dla Si/SiGe i status paczki repozytorium

- **Si/SiGe — wymóg rezonatora:** Dominacja kolektywnego rozpadu ($r = 0.10$) przyjęta w modelu **nie występuje w izolowanych kropkach spinowych Si/SiGe**. Realizacja tego reżimu wymaga sprzężenia obu dimerów ze wspólnym modem rezonatora mikrofalowego (cavity-mediated collective decay / superradiance engineering), przy jednoczesnym utrzymaniu błędów spójnych bramek wymiennych poniżej $`\delta J \approx 10\text{–}15\%`$.
- **Paczka GitHub / Zenodo:** Dodano angielski [README.md](README.md), [requirements.txt](requirements.txt), [LICENSE](LICENSE) (MIT), [CITATION.cff](CITATION.cff) oraz skrypt weryfikujący [verify_all.py](verify_all.py).
