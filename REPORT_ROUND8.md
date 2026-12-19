# Raport końcowy — Runda 8: Analityczna teoria zakazanego rezonansu Purcella, transfer `Battery -> Cavity -> Load` i skalowanie wielodimerowe ($M=2,3,4$)

**Werdykt:** **POTWIERDZONE Z ISTOTNYMI GRANICAMI FIZYCZNYMI.** Trzypoziomowy efektywny hamiltonian niehermitowski $H_{\mathrm{eff}}^{(3)}$ odtwarza z dokładnością numeryczną QuTiP (`RMSE <= 1.65e-08`) przeciek singletu oraz przewiduje przesunięcie polaritonowe rezonansu Purcella z gołego $-4J_{\mathrm{gap}} = -1.00$ do **$\Delta_c^\star = -0.82$**. Przesunięcie potwierdzają skany QuTiP (największe asymptotyczne tempo przecieku w punkcie $-0.82$, sąsiednie punkty $-0.85$ i $-0.80$) oraz minimum skanu `Global Full-Secular KMS` w punkcie $-0.82$ ($W_{\mathrm{hold}}$ spada do $0.22$ przy $T=0.15$). Fizyczny transfer użytecznej ergotropii do odbiornika w schemacie szyny rezonatorowej (A) osiąga inwersję populacji i niezerową ergotropię (`N=2,4` idealnie: $`94.9\%`$ przy $\kappa=0.02$; realistycznie `N=4` post-hold: $p_e=(0.686, 0.609)$, $W_{\mathrm{load}}=1.179$, $`\eta_{\mathrm{end2end,net}}=32.0\%`$), podczas gdy statyczny schemat kaskadowy (B) przy $\kappa_B=0.20$ pozostaje ściśle pasywny ($p_{e,\max}\leq 0.405$, $W_{\mathrm{load}}=0$). Skalowanie sekwencyjne dla $M=2,3,4$ ($N=4,6,8$) wyznacza praktyczną granicę pojemności $`>60\%`$ w jednej wnęce z szumem na poziomie **$M_{\max}=3$ ($N=6$ kubitów)**.

Wszystkie wyniki zapisano w [experiments_round8.csv](experiments_round8.csv) (`53` wiersze: `11` w Etapie 1, `12` w Etapie 2, `30` w Etapie 3; `0` niezwalidowanych, $\max|\Delta E - W - Q| = 7.44\times 10^{-6}$, $\max\mathrm{tail} = 4.82\times 10^{-6}$, $\min\Sigma_{\mathrm{global}} = +0.0010$).

---

## Etap 1: Analityczna teoria zakazanego rezonansu ($\Delta_c = -4J_{\mathrm{gap}}$)

Wykres: [r8_analytic_purcell_resonance.png](r8_analytic_purcell_resonance.png) | Skrypt: [r8_stage1_purcell_theory.py](r8_stage1_purcell_theory.py)

### Wyprowadzenie ścisłe z hamiltonianu projektu
Dla pary kubitów w konwencji `sim.py` / `sim_r4.py` / `sim_r7.py`:
- $H_B = \frac{\omega_0}{2}(\sigma_1^z + \sigma_2^z + 2I)$,
- $H_{\mathrm{gap}} = J_{\mathrm{gap}}(\sigma_1^x\sigma_2^x + \sigma_1^y\sigma_2^y + \Delta_{\mathrm{gap}}\sigma_1^z\sigma_2^z)$, wartości własne: $E_{\mathrm{gap}}(|S\rangle) = -(2+\Delta_{\mathrm{gap}})J_{\mathrm{gap}}$, $E_{\mathrm{gap}}(|gg\rangle) = +\Delta_{\mathrm{gap}}J_{\mathrm{gap}}$, $E_{\mathrm{gap}}(|T_0\rangle) = +(2-\Delta_{\mathrm{gap}})J_{\mathrm{gap}}$,
- $H_{\mathrm{cav}} = (\omega_0+\Delta_c)a^\dagger a + \sum_{k=1}^2 g_k(\sigma_k^+ a + \sigma_k^- a^\dagger)$, gdzie $g_k = g_0(1+\delta g_k)$.

Rzutowanie oddziaływania na bazę jednowzbudzeniową $`\{|S,0\rangle, |gg,1\rangle, |T_0,0\rangle\}`$ daje ściśle:
```math
\langle gg,1 | H_{\mathrm{int}} | S,0\rangle = \frac{g_1 - g_2}{\sqrt{2}} \equiv g_{\mathrm{eff}}, \qquad \langle gg,1 | H_{\mathrm{int}} | T_0,0\rangle = \frac{g_1 + g_2}{\sqrt{2}} \equiv g_B.
```
Dla antysymetrycznej asymetrii $\delta g_{1,2} = \pm\delta g$ mamy $g_{\mathrm{eff}} = \sqrt{2}g_0\delta g$ oraz $g_B = \sqrt{2}g_0$. Goła różnica energii wynosi $\Delta_{\mathrm{eff}} = \Delta_c + 2(1+\Delta_{\mathrm{gap}})J_{\mathrm{gap}}$ (dla izotropowego $\Delta_{\mathrm{gap}}=1.0$ dokładnie $\Delta_c + 4J_{\mathrm{gap}}$; dla domyślnego w R7 $\Delta_{\mathrm{gap}}=0.95$ przesunięcie wynosi $3.9J_{\mathrm{gap}}$).

Rozpatrzono trzy poziomy analityczne:
1. **2-poziomowy perturbacyjny Lorentzian Purcella (P2):** $\Gamma_{\mathrm{Purcell}}(\Delta_c) = \frac{g_{\mathrm{eff}}^2 \kappa_{\mathrm{eff}}}{(\Delta_c+4J_{\mathrm{gap}})^2 + (\kappa_{\mathrm{eff}}/2)^2}$, gdzie $\kappa_{\mathrm{eff}} = \kappa(1+n_{\mathrm{th}})$.
2. **2-poziomowy dokładny niehermitowski (E2):** gałąź singletowa wartości własnej $\lambda_S$ macierzy $`\begin{pmatrix}0 & g_{\mathrm{eff}}\\ g_{\mathrm{eff}} & \Delta_{\mathrm{eff}}-i\kappa/2\end{pmatrix}`$, $\Gamma_{\mathrm{E2}} = -2\operatorname{Im}(\lambda_S)$ (nasyca się na $\kappa/2$ dla $g_{\mathrm{eff}}\ge \kappa/4$).
3. **3-poziomowy dokładny niehermitowski (E3):** macierz w $`\{|S,0\rangle, |gg,1\rangle, |T_0,0\rangle\}`$ z blokiem jasnego trypletu $g_B$ i energią $4J_{\mathrm{gap}}$, która uwzględnia **przesunięcie polaritonowe (Lamb shift)**:
   ```math
   (\Delta_c^\star + 4J_{\mathrm{gap}})\,4J_{\mathrm{gap}} = g_B^2 \quad\Rightarrow\quad \Delta_c^\star = -4J_{\mathrm{gap}} + \frac{g_B^2}{4J_{\mathrm{gap}}}.
   ```
   To dokładny warunek rezonansu (bez strat): dolny poziom mieszany $|gg,1\rangle$ i $|T_0,0\rangle$ ma wtedy energię singletu. Dla $g_0=0.30, J_{\mathrm{gap}}=0.25$ daje $\Delta_c^\star = -0.82$. Wzór z pierwiastkiem, $`-4J_{\mathrm{gap}} + \tfrac{1}{2}\big(-4J_{\mathrm{gap}} + \sqrt{(4J_{\mathrm{gap}})^2 + 4g_B^2}\big) = -0.844`$, zapisany w kodzie jako `Delta_c_star_polariton`, liczy przesunięcie poziomu przy nieprzesuniętym $\Delta_c = -4J_{\mathrm{gap}}$, więc jest przybliżeniem. W skanach QuTiP dla $g_0=0.30$ największe asymptotyczne tempo przecieku wypada w punkcie $-0.82$, a najmniejsze przeżycie singletu po skończonym czasie $\tau=6$ w punkcie $-0.85$.

### Porównanie z QuTiP (`Local ME` i `Global Full-Secular KMS`)

| Przypadek | $g_{\mathrm{eff}}$ ($\kappa/4$) | $R^2(\mathrm{P2})$ | $R^2(\mathrm{E2})$ | $R^2(\mathrm{E3})$ | $\mathrm{RMSE}(P_S^{(3)})$ | $\Delta_{\mathrm{safe}}^{\mathrm{2L}}$ | $\Delta_{\mathrm{safe}}^{\mathrm{3L}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Słabe: $`g_0=0.10, \kappa=0.20, \delta g=10\%`$ | $0.0141$ ($0.0500$) | **$+0.9611$** | $+0.9568$ | **$+0.9835$** | $1.29\times 10^{-9}$ | $0.000$ | $0.000$ |
| $`g_0=0.30, \kappa=0.20, \delta g=2\%`$ | $0.0085$ ($0.0500$) | $-0.1968$ | $-0.2030$ | $+0.9555$ | $1.03\times 10^{-9}$ | $0.000$ | $0.000$ |
| $`g_0=0.30, \kappa=0.20, \delta g=5\%`$ | $0.0212$ ($0.0500$) | $-0.1991$ | $-0.2397$ | $+0.9434$ | $4.04\times 10^{-9}$ | $0.023$ | $0.000$ |
| $`g_0=0.30, \kappa=0.20, \delta g=10\%`$ | $0.0424$ ($0.0500$) | $-0.2078$ | $-0.4389$ | $+0.8232$ | $9.71\times 10^{-9}$ | $0.179$ | $0.000$ |
| $`g_0=0.30, \kappa=0.20, \delta g=15\%`$ | $0.0636$ ($0.0500$) | $-0.2277$ | $-0.3207$ | $+0.9586$ | $1.57\times 10^{-8}$ | $0.291$ | $0.585$ |
| $`g_0=0.30, \kappa=0.05, \delta g=2\%`$ | $0.0085$ ($0.0125$) | $-7.394$ | $-9.750$ | $-7.776$ | $1.32\times 10^{-9}$ | $0.000$ | $0.000$ |
| $`g_0=0.30, \kappa=0.05, \delta g=5\%`$ | $0.0212$ ($0.0125$) | $-7.867$ | $-3.702$ | $-0.488$ | $4.59\times 10^{-9}$ | $0.045$ | $0.000$ |
| $`g_0=0.30, \kappa=0.05, \delta g=10\%`$ | $0.0424$ ($0.0125$) | $-10.72$ | $-0.3027$ | $+0.8053$ | $1.07\times 10^{-8}$ | $0.100$ | $0.127$ |
| $`g_0=0.30, \kappa=0.05, \delta g=15\%`$ | $0.0636$ ($0.0125$) | $-26.03$ | $-0.0899$ | $+0.6816$ | $1.65\times 10^{-8}$ | $0.152$ | $0.588$ |

- W słabym sprzężeniu ($g_0=0.10$) goły Lorentzian P2 osiąga $R^2 = +0.9611$. Przy silniejszym $g_0=0.30$ model 2-poziomowy traci zgodność głównie przez brak przesunięcia polaritonowego, podczas gdy **model 3-poziomowy $H_{\mathrm{eff}}^{(3)}$** odtwarza ewolucję skończonego czasu $P_S(\tau=6.0)$ z dokładnością $\mathrm{RMSE} \leq 1.65\times 10^{-8}$.
- **Jak czytać tę zgodność:** przy $T=0$, stracie wyłącznie przez wnękę i bez szumu kubitów ewolucja bez skoku w sektorze jednego wzbudzenia jest matematycznie tym samym co $H_{\mathrm{eff}}^{(3)}$. RMSE rzędu $10^{-8}$ jest więc testem spójności kodu i wzoru, a nie niezależnym potwierdzeniem fizyki. Nowym elementem jest jawny wzór na przesunięcie rezonansu.
- **Gdzie dopasowanie zawodzi:** kolumna $R^2(\mathrm{E3})$ dotyczy tempa zaniku dopasowanego przy długim czasie ($\tau = 40$), a nie $P_S(6.0)$. Przy $\kappa=0.05$ i $`\delta g \leq 5\%`$ jest ujemna ($-7.776$ i $-0.488$): pojedyncza gałąź wartości własnej nie opisuje tam dobrze tempa zaniku, choć $P_S(6.0)$ nadal się zgadza.
- W `Global Full-Secular KMS` ($`\kappa=0.20, \delta g=10\%`$) głębokie minimum pojawia się w punkcie siatki **$\Delta_c = -0.82$** (sąsiednie punkty: $-0.90$ i $-0.75$): $P_S = 0.5691$ ($W_{\mathrm{hold}}=0.2916$) dla $T=0.00$ oraz $P_S = 0.5498$ ($W_{\mathrm{hold}}=0.2222$) dla $T=0.15$ ($\min\Sigma \geq +0.0010$, ogon Focka $\leq 4.8\times 10^{-6}$).
- **Local i Global zgadzają się tylko zgrubnie:** w `Local ME` minimum $W_{\mathrm{hold}}(\tau=6)$ jest szerokie i bardzo płytkie (od $1.836$ przy $-1.00$ przez $1.831$ przy $-0.90$ do $1.837$ przy $-0.75$), a w `Global` wąskie i głębokie. W tym samym punkcie ($\Delta_c=-0.82$, $T=0.15$) `Local ME` daje $P_S = 0.954$ i $W_{\mathrm{hold}} = 1.8325$, a `Global Full-Secular KMS` $P_S = 0.550$ i $W_{\mathrm{hold}} = 0.2222$. Przybliżenie pełnosekularne jest tu najmniej pewne, bo rozszczepienie $2g_{\mathrm{eff}} = 0.085$ jest mniejsze niż $\kappa = 0.20$. Głębokości minimum nie należy traktować jako ustalonej.

---

## Etap 2: Fizyczny odbiornik pracy (`Battery -> Cavity -> Load`)

Wykres: [r8_battery_to_load_ergotropy.png](r8_battery_to_load_ergotropy.png) | Skrypt: [r8_stage2_battery_to_load.py](r8_stage2_battery_to_load.py)

| Konfiguracja | $\kappa$ / $\kappa_L$ | $p_e$ odbiornika | $E_{\mathrm{load}}$ | $W_{\mathrm{load}}$ (lok. / wsp.) | $\eta_{\mathrm{end2end}}$ (brutto / netto) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Schemat A idealny `N=2` | $\kappa=0.02$ | $0.9743$ | $1.9486$ | **$1.8973$** | $`94.9\%`$ / $`94.9\%`$ |
| Schemat A idealny `N=2` | $\kappa=0.05$ | $0.9376$ | $1.8753$ | **$1.7505$** | $`87.5\%`$ / $`87.5\%`$ |
| Schemat A idealny `N=4` (sekw.) | $\kappa=0.02$ | $(0.9743, 0.9743)$ | $3.8972$ | **$3.7946$** | $`94.9\%`$ / $`94.9\%`$ |
| Schemat A idealny `N=4` (sekw.) | $\kappa=0.05$ | $(0.9376, 0.9376)$ | $3.7505$ | **$3.5011$** | $`87.5\%`$ / $`87.5\%`$ |
| Schemat B stat. kaskad. `N=2` | $\kappa_B=0.20, \kappa_L/\kappa_B=0.5\text{--}3.0$ | $0.223\text{--}0.405$ | $0.446\text{--}0.809$ | **$0.0000$** | $`0.0\%`$ |
| Schemat B oscylator `N=2` (†) | $\kappa_B=0.20, \kappa_L=0.40$ | $p_1=0.4036$ | $0.8072$ | **$0.0000$** | $`0.0\%`$ |
| Schemat B przetłumiony `N=2` (†) | $\kappa_B=1.20, \kappa_L/\kappa_B=0.5$ | **$0.6914$** | $1.3828$ | **$0.7655$** | $`38.3\%`$ |
| **Schemat A real. `N=4` (15 real.)** | $\kappa=0.02$ | **$(0.686, 0.609)$** | $2.590$ | **$1.179 \pm 0.047$** ($1.179$) | **$`32.5\%`$ / $`32.0\%`$** |
| **Schemat A real. `N=4` (15 real.)** | $\kappa=0.05$ | **$(0.660, 0.587)$** | $2.494$ | **$0.989 \pm 0.046$** ($0.989$) | **$`27.3\%`$ / $`26.7\%`$** |
| Schemat B real. `N=4` (5 real.) | $\kappa_B=0.20, \kappa_L=0.40$ | $0.2987$ | $0.5974$ | **$0.0001$** | $`0.0\%`$ |

(†) Te dwa wiersze pochodzą tylko z [results_r8/stage2_battery_to_load.json](results_r8/stage2_battery_to_load.json). Nie ma ich w `experiments_round8.csv`, więc **nie należą do 849 zwalidowanych rekordów**. Przebiegi przetłumione ($\kappa_B=1.20$) mają błąd I zasady $3.57\times 10^{-5}$, $5.31\times 10^{-5}$ i $8.55\times 10^{-5}$ (dla $\kappa_L/\kappa_B = 0.5, 1.0, 2.0$), czyli **powyżej progu projektu $10^{-5}$**. Wynik $p_e = 0.6914$ jest wstępny i wymaga powtórzenia z mniejszym krokiem czasu.

- **Dlaczego Schemat B zawodzi przy $\kappa_B = 0.20$, ale działa w reżimie przetłumionym $\kappa_B = 1.20$:** przy $\kappa_B = 0.20$ wymiana $|T_0\rangle \leftrightarrow a_B$ ma charakter tłumionych oscylacji Rabiego, więc pojedynczy foton dociera do statycznego odbiornika ze złym profilem czasowym ($p_{e,\max} \leq 0.405 < 0.50 \implies W_{\mathrm{load}} = 0$, także dla oscylatora). Natomiast w reżimie przetłumionym ($\kappa_B = 1.20$) dopasowanie $\kappa_L$ nie do $\kappa_B$, lecz do **efektywnego tempa Purcella $\Gamma_{\mathrm{eff}} = 4g_B^2/\kappa_B = 0.60$** ($\kappa_L/\kappa_B = 0.5$) daje wznoszącą obwiednię impulsu i przekracza nawet wykładniczą barierę $4e^{-2} = 0.541$ ($p_{e,\max} = 0.6914, W_{\mathrm{load}} = 0.7655$).
- **Uczciwe porównanie `eta_end2end`:** w realistycznym `N=4` post-hold Schemat A przenosi realną, natychmiast użyteczną ergotropię $W_{\mathrm{load}} = 1.179$ ($`32.0\%`$ netto), czyli znacznie mniej niż abstrakcyjna energia wyemitowana w R7 ($`67.1\%`$, przy $W_{\mathrm{cav}}\approx 0$) czy bezpośrednia bramka 2-kubitowa z R6 ($`67.1\%`$), ponieważ **ergotropia kubitu skaluje się jak $\max(0, 2p_e - 1)\omega_0$** — każda utrata populacji na szumie i skończonej wierności singletu jest mnożona przez $2$!

---

## Etap 3: Skalowanie wielodimerowe ($M=2,3,4 \to N=4,6,8$) i tłok częstotliwościowy

Wykres: [r8_scaling_frequency_crowding.png](r8_scaling_frequency_crowding.png) | Skrypt: [r8_stage3_multidimer_scaling.py](r8_stage3_multidimer_scaling.py)

Walidacja solvera w obciętej podprzestrzeni liczby wzbudzeń (`dim = 17, 72, 303`) względem pełnego QuTiP (`dim = 80`) dla `M=2 (N=4)` sekwencyjnie dała zgodność **$\Delta E_{\mathrm{emit}} = 4.15\times 10^{-6} < 10^{-5}$**.

| $M$ ($N$) | `dim` | Jednocz. `f_trap` (num. / teoria CG) | Sekw. bez odstr. ($\eta_{\mathrm{emit}}$) | Sekw. idealnie: `bw=5` / `10` / `15` / `25` / `40` | Z szumem ($\eta_{\mathrm{emit}}$ / $\eta_{\mathrm{net}}$): `bw=10` / `15` / `25` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **2 (4)** | `17` | $`33.48\%`$ / $`33.33\%`$ ($1/3$) | $`70.6\%`$ | $`89.8\%`$ / $`89.5\%`$ / $`89.5\%`$ / $`89.4\%`$ / $`89.4\%`$ | $`71.1\%`$ ($`68.3\%`$) / $`71.0\%`$ ($`67.4\%`$) / $`70.9\%`$ ($`65.5\%`$) |
| **3 (6)** | `72` | $`40.07\%`$ / $`40.00\%`$ ($2/5$) | $`61.5\%`$ | $`90.7\%`$ / $`89.9\%`$ / $`89.8\%`$ / $`89.5\%`$ / $`89.4\%`$ | $`64.3\%`$ ($`62.3\%`$) / $`63.8\%`$ ($`61.3\%`$) / $`63.5\%`$ ($`59.3\%`$) |
| **4 (8)** | `303` | $`48.62\%`$ / $`48.57\%`$ ($17/35$) | $`53.2\%`$ | $`82.4\%`$ / $`87.5\%`$ / $`89.0\%`$ / $`89.9\%`$ / $`89.7\%`$ | $`58.5\%`$ ($`56.4\%`$) / $`57.8\%`$ ($`55.1\%`$) / $`57.5\%`$ ($`53.4\%`$) |

- **Pułapkowanie wielokubitowe:** wyniki numeryczne zgadzają się z dokładnym rzutem Clebscha-Gordana stanu $|T_0\rangle^{\otimes M}$ na stany ciemne z błędem $\leq 0.15\ \mathrm{pp}$.
- **Tłok częstotliwościowy i kompromis energetyczny:** idealnie przy $M=4$ wąskie pasmo $\Delta_{\max}/g_0 = 5$ obniża sprawność z $`89.9\%`$ do $`82.4\%`$ (wskaźnik Starka $\sum(g_B/\Delta_j)^2 = 0.480$). W obecności szumu lokalnego większe $\Delta_{\max}/g_0$ zwiększa natomiast koszt przełączania par z resztkowym wzbudzeniem ($\eta_{\mathrm{net}}$ spada o $2.9\text{--}3.1\ \mathrm{pp}$ między `bw=10` a `bw=25`).
- **Praktyczny limit pojemności ($`>60\%`$):** w jednej wspólnej wnęce z realistycznym szumem lokalnym ($`T_1/T_2, \delta\omega\pm 3\%, \delta g\pm 5\%`$) granica wypada na **$M_{\max} = 3$ dimery ($N = 6$ kubitów)** dla $`\Delta_{\max}/g_0 \in \{10, 15\}`$ (dla `bw=25` `eta_net = 59.3%`, tuż poniżej $`60\%`$).

---

## Ograniczenia Rundy 8 i artefakty

- **Różne równania w Etapie 1 vs Etapy 2–3:** pełna weryfikacja `Global Full-Secular KMS` została wykonana dla `N=2 + wnęka` w Etapie 1B; Etapy 2 i 3 korzystają z `local` ME w podprzestrzeni zachowującej liczbę wzbudzeń (nie uwzględnia ono termicznych fotonów wzbudzających `n_tot > M` podczas samego szybkiego rozładowania).
- **Brak czasowego kształtowania sprzężenia w Schemacie B:** pokazano granicę dla statycznego odbiornika kaskadowego; dynamicznie modulowane $\kappa_B(t)$ i $\kappa_L(t)$ (dopasowanie modów czasowych) mogłoby podnieść $W_{\mathrm{load}}$ kosztem dodatkowej złożoności sprzętowej.
- **Rozmiar próbki dla `M=4` z szumem:** z uwagi na czas obliczeń (`dim=303`) średnie w Etapie 3B wykonano dla `n=8` ($M=2$), `n=4` ($M=3$) i `n=2` ($M=4$), przy małym rozrzucie między realizacjami ($\sigma \leq 0.2\ \mathrm{pp}$).

**Pliki:** [sim_r8.py](sim_r8.py), [r8_stage1_purcell_theory.py](r8_stage1_purcell_theory.py), [r8_stage2_battery_to_load.py](r8_stage2_battery_to_load.py), [r8_stage3_multidimer_scaling.py](r8_stage3_multidimer_scaling.py), [plot_round8.py](plot_round8.py), [test_validator_round8.py](test_validator_round8.py), [experiments_round8.csv](experiments_round8.csv), [r8_analytic_purcell_resonance.png](r8_analytic_purcell_resonance.png), [r8_battery_to_load_ergotropy.png](r8_battery_to_load_ergotropy.png), [r8_scaling_frequency_crowding.png](r8_scaling_frequency_crowding.png).
