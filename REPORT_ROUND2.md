# Raport Rundy 2: Przewaga wielociałowa ($N=2..5$), stany subradiantne i odporne sterowanie kwantowe

## 1. Zaostrzone zasady uczciwości (`validator.py`)

W Rundzie 2 wyeliminowano wszelkie „darmowe” zyski wynikające ze zwiększania normy hamiltonianu lub sztucznej geometrii:

1. **Ścisły baseline Parallel Optimal ($J=0$, `sxy`)**: Zoptymalizowano w [baseline_round2.py](baseline_round2.py) układ rozłącznych kubitów w pełnym trybie dwukwadraturowym ($\sqrt{u_x(t)^2 + u_y(t)^2} \le \Omega_{\max} = 1.0$). Przy szumie lokalnym ($\gamma_1 = 0.06, \gamma_\phi = 0.18$) optymalny impuls $N=1$ przenosi się ekstensywnie na $N = 2..5$ ($P_{\text{avg}}(N) \propto N^{1.0000}$, $W_{\text{end}}(N) = 1.56195 \cdot N$, $W_{\text{hold}}(N) = 1.14818 \cdot N$, retencja $`73.51\%`$). Znamienne: ten uczciwy baseline dla $N=4$ ($W_{\text{end}}=6.2478, W_{\text{hold}}=4.5927, P_{\text{avg}}=3.5066$) dorównuje niemal w pełni wynikowi `11a_sxy_dcrab_refined` z Rundy 1 ($W_{\text{end}}=6.2578, P_{\text{avg}}=3.6002$), potwierdzając, że w Rundzie 1 przewagi wielociałowej jeszcze nie było.
2. **Normalizacja normy operatorowej ładowarki ($\Vert V(t)\Vert_{\text{op}} \le N \Omega_{\max}$)**: Każdy operator oddziaływania $O_{\text{int}}$ jest normalizowany tak, aby $\Vert O_{\text{int}}\Vert_{\text{op}} = N$ (równo z $\Vert S_x\Vert_{\text{op}} = \Vert S_y\Vert_{\text{op}} = N$), a walidator [validator.py](validator.py) (`validate_round2`) odrzuca każdy protokół, dla którego w dowolnym punkcie siatki $\max_t \Vert V(t)\Vert_{\text{op}} > N\Omega_{\max} + 10^{-5}$. Jednocześnie zachowano pełną wsteczną kompatybilność z testami Rundy 1 ([test_validator.py](test_validator.py) 10/10 OK; [test_validator_round2.py](test_validator_round2.py) 6/6 OK).
3. **Nowe metryki fizyczne**:
   - Wskaźniki przewagi wielociałowej: $\Gamma_P = P_{\text{avg}} / P_{\text{avg}}^{(J=0)}$ oraz $\Gamma_W = W_{\text{hold}} / W_{\text{hold}}^{(J=0)}$.
   - Dekompozycja ergotropii Francicy (PRL 2020): $W = W_{\text{incoh}} + W_{\text{coh}}$.
   - Logarytmiczna negatywność bipartycji $E_{\mathcal{N}} = \log_2 \Vert\rho^{T_A}\Vert_1$ oraz norma komutatora $\max_t \Vert[H_{\text{int}}(t), \rho(t)]\Vert_F$.

---

## 2. Ścieżka A — Brutalnie szczera analiza przewagi wielociałowej i skalowania

### 2.1 Porównanie modeli dla $N=4$ przy szumie lokalnym

| ID | Model / Topologia | Dyn. $J$ | $T_{\text{charge}}$ | $W_{\text{end}}$ ($W_{\text{incoh}} / W_{\text{coh}}$) | $W_{\text{hold}}$ | $P_{\text{avg}}$ | $P_{\text{peak}}$ | $\Gamma_P$ | $\Gamma_W$ | $\max E_{\mathcal{N}}$ | $\max \Vert[H_{\text{int}},\rho]\Vert_F$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_J0_local_N4` | `none` ($J=0$) | — | 1.7817 | 6.2478 (`6.101/0.147`) | 4.5927 | 3.5066 | 4.1856 | 1.0000 | 1.0000 | 0.000 | 0.000 |
| `A1_ising_zz_chain` | `ising_zz` / chain | Tak | 1.9359 | 6.2202 (`6.168/0.053`) | 4.5949 | 3.2130 | 4.0444 | **0.9163** | 1.0005 | 0.028 | 0.414 |
| `A2_xxz_aniso_dyn` | `xxz` ($\Delta=0.25$) / chain | Tak | 2.1658 | 6.1385 (`6.117/0.021`) | 4.5333 | 2.8344 | 3.5294 | **0.8083** | 0.9871 | 0.002 | 0.243 |
| `A2b_xxz_aniso_stat` | `xxz` ($\Delta=0.25$) / chain | Nie | 1.8539 | 6.2534 (`6.167/0.087`) | **4.6155** | 3.3731 | 4.1284 | **0.9619** | **1.0050** | 0.000 | 0.001 |
| `A3_lmg_zz_all2all` | `ising_zz` (LMG) / all-to-all | Tak | 1.8318 | 6.1652 (`5.985/0.180`) | 4.4957 | 3.3657 | 4.0804 | **0.9598** | 0.9789 | 0.038 | 0.537 |
| `A4_ising_xx_all2all` | `ising_xx` / all-to-all | Tak | 1.9820 | 6.1431 (`6.032/0.112`) | 4.5028 | 3.0995 | 4.0338 | **0.8839** | 0.9804 | 0.139 | 1.032 |
| **`A5_pair_xy_all2all`** | **`pair_xy` / all-to-all** | Tak | **1.4019** | **6.2245** (`6.202/0.023`) | 4.5404 | **4.4399** | **6.1950** | **1.2662** | 0.9886 | **1.196** | **3.331** |
| `A6_pair_xy_chain` | `pair_xy` / chain | Tak | 1.7915 | 5.8901 (`5.504/0.387`) | 4.1646 | 3.2878 | 4.3318 | **0.9376** | 0.9068 | 0.392 | 1.386 |

**Werdykt dla modeli ($N=4$)**:
- **Modele komutujące i LMG/Ising przegrywają wyścig mocy ($\Gamma_P < 1$) przy ścisłej normie operatorowej**: Ani `ising_zz`, ani anizotropowy `xxz` ($\Delta=0.25$), ani model LMG (`A3_lmg_zz_all2all`), ani nawet niekomutujący `ising_xx` (`A4`) nie przyspieszają ładowania ponad `base_J0_local_N4`. Powód jest czysto fizyczny: przy ograniczeniu $\Vert V(t)\Vert_{\text{op}} \le N$ włączenie sprzężenia $ZZ$ lub $XX$ zjada część budżetu normy operatorowej, nie generując tak efektywnych bezpośrednich przejść wielokwantowych $\vert g\rangle^{\otimes 4} \to \vert e\rangle^{\otimes 4}$ jak kołowe sterowanie `sxy`. W modelu statycznym `A2b_xxz_aniso_stat` optymalizator sam wygasił statyczne sprzężenie prawie do zera (`static_int_amp = -0.00062`), aby nie płacić podatku od normy ani od dekoherencji w fazie przechowywania.
- **Prawdziwą przewagę wielociałową $\Gamma_P > 1$ daje wyłącznie `A5_pair_xy_all2all`**: Dwuciałowe ładowanie kołowe ($P_x = \sum(\sigma_x^i\sigma_x^j - \sigma_y^i\sigma_y^j)$, $P_y = \sum(\sigma_x^i\sigma_y^j + \sigma_y^i\sigma_x^j)$ w rezonansie $2\omega_0 \approx 4.0$) bezpośrednio sprzęga stany różniące się o dwa wzbudzenia ($\vert0\rangle \leftrightarrow \vert2\rangle \leftrightarrow \vert4\rangle$), osiągając **$\Gamma_P = 1.2662$** (+26.6% średniej mocy i **+48.0% mocy szczytowej** $P_{\text{peak}} = 6.1950$ vs $4.1856$) przy czasie ładowania skróconym do $T = 1.4019$, silnym splątaniu ($\max E_{\mathcal{N}} = 1.196$ ebita) i $\Vert[H_{\text{int}},\rho]\Vert_F = 3.331$. Co istotne, niemal cała ergotropia jest niekoherentna ($W_{\text{incoh}} = 6.202$ na $6.225$), a jedynie ok. $`0.37\%`$ pochodzi z $W_{\text{coh}}$. Na łańcuchu 1D (`A6_pair_xy_chain`) efekt znika ($\Gamma_P = 0.9376$), bo brakuje kolektywnych połączeń między wszystkimi parami.

### 2.2 Skalowanie $N = 2, 3, 4, 5$ przy szumie lokalnym

| Model | $N=2$ ($\Gamma_P / \Gamma_W$) | $N=3$ ($\Gamma_P / \Gamma_W$) | $N=4$ ($\Gamma_P / \Gamma_W$) | $N=5$ ($\Gamma_P / \Gamma_W$) | Dopasowanie $P_{\text{avg}} \propto N^{\alpha_{\text{avg}}}$ | Dopasowanie $P_{\text{peak}} \propto N^{\alpha_{\text{peak}}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `J0` (`sxy`) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | $\alpha_{\text{avg}} = \mathbf{1.0000}$ | $\alpha_{\text{peak}} = \mathbf{1.0000}$ |
| `lmg_zz` (`all2all`) | 0.854 / 0.966 | 0.839 / 0.995 | 0.960 / 0.979 | 0.865 / 0.989 | $\alpha_{\text{avg}} = \mathbf{1.0620}$ *(start $`<1`$)* | $\alpha_{\text{peak}} = \mathbf{0.9817}$ |
| **`pair_xy`** (`all2all`) | **1.269** / 0.992 | 0.968 / 0.901 | **1.266** / 0.989 | 0.856 / 0.934 | $\alpha_{\text{avg}} = \mathbf{0.7099}$ *(efekt parzystości)* | $\alpha_{\text{peak}} = \mathbf{0.6594}$ |

**Brutalnie szczery wniosek o wykładniku skalowania $\alpha$**:
1. **Czy uzyskano $\alpha > 1$? Nie — i jest ku temu fundamentalny powód teoretyczny**: Zgodnie z twierdzeniem Gyhma–Šafránka–Rosy (*PRL* 2022), przy hamiltonianie zawierającym co najwyżej oddziaływania **2-ciałowe** ($k=2$) i ścisłej ekstensywnej normalizacji normy operatorowej $\Vert V(t)\Vert_{\text{op}} \le N \Omega_{\max}$, współczynnik przewagi kwantowej $\Gamma_P(N)$ jest ograniczony od góry przez stałą niezależną od $N$ (asymptotycznie $\alpha \le 1.0$). Nawet biorąc wyłącznie parzyste rozmiary ($N=2 \to N=4$), mamy $P_{\text{avg}}(2)=2.2249 \to P_{\text{avg}}(4)=4.4399$, czyli $\alpha_{\text{even}} = 0.997 \approx 1.00$ przy niemal stałym współczynniku przewagi **$\Gamma_P \approx 1.27$**. Pozorne $\alpha_{\text{avg}} = 1.062$ dla `lmg_zz` wynika jedynie z gorszego dopasowania przy $N=2,3$ ($\Gamma_P \approx 0.84 \to 0.96$), nigdy nie osiągając $\Gamma_P > 1$. Uzyskanie prawdziwego $\alpha > 1$ przy ścisłej normie $\Vert V\Vert_{\text{op}} \le N$ wymagałoby oddziaływań globalnych $k$-ciałowych ($k \propto N$, np. SYK/wielospinowych) lub zrezygnowania z normalizacji normy (co sztucznie pompuje energię z $N^2$).
2. **Silny efekt parzystości w `pair_xy`**: Operator dwuciałowy $\sigma_+^i\sigma_+^j$ zmienia liczbę wzbudzeń o $\Delta n = \pm 2$. Dla $N=2, 4$ bateria ładuje się czystymi parami ze stałą przewagą $\Gamma_P \approx 1.27$ ($`+27\%`$). Dla nieparzystych $N=3, 5$ ostatni niesparowany kubit wymusza użycie jedno-kubitowego pola `sxy`, co rozdziela normę między dwa kanały i znosi przewagę mocy ($\Gamma_P = 0.968$ dla $N=3$, $0.856$ dla $N=5$), obniżając średni wykładnik potęgowy na $N=2..5$ do $0.71$.
3. **Retencja $\Gamma_W$ przy szumie lokalnym**: Szybsze ładowanie w `A5_pair_xy_all2all` nie przekłada się na $\Gamma_W > 1$ ($\Gamma_W = 0.9886$ dla $N=4$), ponieważ po wyłączeniu sprzężenia końcowy stan jest poddany dokładnie tej samej lokalnej relaksacji $\gamma_1, \gamma_\phi$, a niewielka pozostała nieidealność przejścia daje minimalnie niższą wartość $W_{\text{hold}}$ ($4.5404$ vs $4.5927$).

### 2.3 Szum kolektywny ($J_-, J_z$) i pułapkowanie w stanach subradiantnych (DFS)

| Eksperyment ($N$) | Strategia | $T_{\text{charge}}$ | $W_{\text{end}}$ | $W_{\text{hold}}(\tau=2)$ | Retencja ($\tau=2$) | $\Gamma_P$ | $\Gamma_W(\tau=2)$ | $\langle J_+ J_- \rangle / N$ | $\max E_{\mathcal{N}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_col_pair_fast_N2` | Szybkie `pair_xy` ($N=2$) | 1.4049 | 2.9400 | 2.1831 | 74.26% | **1.1869** | 0.9389 | 0.875 | 0.848 |
| **`A_col_subrad_N2`** | **Sublattice + ZZ ($N=2$)** | 2.2369 | 1.7740 | 1.6779 | **94.58%** | 0.4498 | 0.7216 | **0.070** | **0.823** |
| `A_col_pair_fast_N4` | Szybkie `pair_xy` ($N=4$) | 1.4245 | 5.6743 | 4.1297 | 72.78% | **1.1599** | 0.8870 | 1.107 | 1.042 |
| `A_col_subrad_N4` | Sublattice + ZZ ($\tau_{\text{opt}}=2$, $N=4$) | 2.2308 | 6.2682 | **4.6642** | 74.41% | 0.8182 | **1.0018** | 0.951 | 0.018 |
| `A_col_subrad_N5` | Sublattice + ZZ ($\tau_{\text{opt}}=2$, $N=5$) | 2.1495 | 7.9319 | **5.9274** | 74.73% | 0.8715 | **1.0289** | 0.977 | 0.058 |
| **`A_col_dfs_long_N4`** | **DFS ($N=4$, cel $\tau_{\text{opt}}=6.0$)** | 2.8935 | 3.4405 | **3.3818** | **98.29%** | 0.3462 | 0.7264 | **0.053** | 0.022 |

**Wnioski z szumu kolektywnego i testu długiego przechowywania ($\tau_{\text{hold}} = 6.0$ dla $N=4$)**:
- **Pułapkowanie w stanach subradiantnych działa, ale ma twardy sufit pojemności 50%**: W podprzestrzeni bezdekoherencyjnej (DFS, $J_-\vert\psi\rangle=0$, całkowity spin $S=0$ dla parzystych $N$) maksymalna możliwa energia baterii wynosi dokładnie $N\omega_0 / 2$ (np. singlet $(\vert eg\rangle - \vert ge\rangle)/\sqrt{2}$ dla $N=2$ ma $W_{\max}^{\text{DFS}} = 2.0$ wobec $4.0$ pełnej baterii; dwa singlety dla $N=4$ mają $W_{\max}^{\text{DFS}} = 4.0$ wobec $8.0$).
- Dlatego przy krótkim przechowywaniu ($\tau_{\text{hold}}=2.0$) dla $N=3, 4, 5$ optymalizator maksymalizujący $W_{\text{hold}}(2.0)$ woli pozostać w stanach jasnych (gdzie z $6.27$–$`7.93`$ spada do $4.66$–$`5.93`$, dając jednak już drobny zysk $\Gamma_W = 1.0018$–$`1.0289`$ nad $J=0$ przez lekkie obniżenie `dark_rate`), podczas gdy dla $N=2$ od razu wszedł w stan zbliżony do ciemnego singletu (`dark_rate = 0.070`, **retencja 94.58%**).
- Gdy w eksperymencie `A_col_dfs_long_N4` wydłużono horyzont przechowywania do **$\tau_{\text{hold}} = 6.0$**, optymalizator samodzielnie skierował baterię $N=4$ do podprzestrzeni DFS (`dark_rate = 0.053`, **retencja 98.29%** przy $\tau=2.0$ i **96.0%** przy $\tau=6.0$!). W efekcie po czasie $\tau_{\text{hold}} = 6.0$ wynik **$W_{\text{hold}}(6.0)$ dla `A_col_dfs_long_N4` wynosi `3.3024` wobec `2.1825` dla $J=0$ (+51.3% przewagi!) oraz `1.9141` dla szybkiego `pair_fast` (+72.5% przewagi!)**, co wyraźnie widać jako przecięcie krzywych na Panelu E wykresu [scaling_quantum_advantage.png](scaling_quantum_advantage.png).

![Skalowanie N=2..5 i stany subradiantne](scaling_quantum_advantage.png)

---

## 3. Ścieżka B — Odporność na rozrzut parametrów sprzętu (50 realizacji testowych)

Wszystkie 5 protokołów przetestowano w pełnej rozdzielczości na niezależnym ansamblu **50 losowych realizacji zaburzeń** ($`\delta\omega_i \in [-5\%, +5\%]\omega_0`$, błąd amplitudy $`\pm 5\%`$, rozrzut sprzężeń $`\pm 10\%`$, $\gamma_1=0.06, \gamma_\phi=0.18, \tau_{\text{hold}}=2.0$) zapisanych w [robustness_50.json](results_r2/robustness_50.json):

| Protokół | $T_{\text{charge}}$ | $W_{\text{hold}}$ nominalne | Średnia $\mu(W_{\text{hold}})$ | Odch. std $\sigma(W_{\text{hold}})$ | Najgorszy przypadek ($\min W_{\text{hold}}$) | Percentyl 10% ($p_{10}$) | $\mu - \sigma$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_J0_local_N4` | 1.7817 | 4.5927 | 4.5619 | 0.1142 | 4.2504 | 4.4270 | 4.4477 |
| `R1_11a_unprotected` | 1.7382 | 4.5963 | **4.5661** | 0.1185 | 4.2445 | 4.4267 | 4.4476 |
| `A5_pair_xy_unprotected` | 1.4019 | 4.5404 | 4.4705 | 0.0802 | 4.2072 | 4.3758 | 4.3903 |
| **`B1_robust_J0_sxy`** | **2.1398** | 4.5845 | 4.5505 | **0.0615** | **4.3837** | **4.4710** | **4.4890** |
| `B2_robust_pair_xy` | 2.6344 | 4.2837 | 4.2555 | **0.0551** | 4.1315 | 4.1722 | 4.2005 |

**Brutalnie szczery werdykt dla Ścieżki B**:
1. **Niezabezpieczony protokół Rundy 1 (`R1_11a_unprotected`) jest bardziej wrażliwy niż $J=0$**: Indywidualne odstrojenia kubitów $\delta\omega_i$ łamią symetrię permutacyjną, przez co ukryty dotąd hamiltonian $H_{\text{int}}$ zaczyna zakłócać dynamikę z rozrzutem $`\pm 10\%`$, podnosząc $\sigma$ do `0.1185` i obniżając najgorszy przypadek do `4.2445`.
2. **Wyraźny sukces odpornego impulsu kompozytowego `B1_robust_J0_sxy`**: Trening na 15 realizacjach zaburzeń odkrył gładki, wydłużony dwukwadraturowy impuls dCRAB ($T = 2.1398$, widoczny na wstawce Panelu B w [robustness_comparison.png](robustness_comparison.png)), który przy praktycznie niezmienionej średniej (`4.5505` vs `4.5619`) **obniżył odchylenie standardowe $\sigma$ o 46.1%** względem `J=0` (i o **48.1%** względem `R1_11a`), podnosząc **najgorszy przypadek $\min W_{\text{hold}}$ z `4.2504` do `4.3837` (+0.1333 / +3.14%)** oraz wynik odpornościowy $\mu - \sigma$ z `4.4477` do `4.4890`.
3. **Koszt kompensacji rozrzutu sprzężeń (`B2_robust_pair_xy`)**: W modelu oddziałującym `B2_robust_pair_xy` osiągnął najniższy ze wszystkich rozrzut ($\sigma = 0.0551$, **-51.8%** względem $J=0$), ale jednoczesna kompensacja odstrojeń, błędów amplitudy i rozrzutu sprzężeń $\delta J_{ij}$ wymagała wydłużenia impulsu do $T = 2.6344$. Przy otwartej dynamice ($\gamma_1=0.06, \gamma_\phi=0.18$) dodatkowe straty dyssypacyjne podczas dłuższego ładowania obniżyły średnią do `4.2555` — w obecności dyssypacji Markowa **niezależne odsprzężenie pojedynczych kubitów `B1_robust_J0_sxy` jest znacznie korzystniejsze niż odporne sterowanie dwuciałowe**.

![Porównanie odporności na 50 realizacjach sprzętu](robustness_comparison.png)

---

## 4. Podsumowanie końcowe Rundy 2

- **Czy istnieje prawdziwa przewaga wielociałowa $\Gamma_P > 1$ przy ścisłej normie $\Vert V\Vert_{\text{op}} \le N$?** **Tak** — dla parzystych rozmiarów ($N=2, 4$) i kolektywnego ładowania par `pair_xy` z **$\Gamma_P \approx 1.27$** (+48% mocy szczytowej, $\max E_{\mathcal{N}} = 1.196$ ebita). Nie istnieje jednak dla prostych modeli $ZZ$/XXZ/LMG ani dla $\alpha > 1$ przy oddziaływaniach 2-ciałowych z normą ekstensywną.
- **Czy szum kolektywny pozwala na pułapkowanie energii w DFS?** **Tak** — przy odpowiednim horyzoncie przechowywania ($\tau_{\text{hold}}=6.0$) protokół `A_col_dfs_long_N4` automatycznie przygotowuje ciemny stan subradiantny (`dark_rate=0.053`, retencja **98.29%** dla $\tau=2$, **96.0%** dla $\tau=6$) i bije $J=0$ o **+51.3%** w $W_{\text{hold}}(6.0)$, kosztem sufitu 50% pojemności baterii.
- **Czy optymalizacja wielo-ansamblowa poprawia odporność sprzętu?** **Tak** — `B1_robust_J0_sxy` zmniejsza wariancję $W_{\text{hold}}$ o **46–48%** i podnosi najgorszy przypadek na 50 niezależnych realizacjach z `4.24`–`4.25` do **`4.3837`**.
