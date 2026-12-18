# Raport badawczy: Optymalizacja Otwartej Baterii Kwantowej ($N=4$ kubity)

## 1. Model fizyczny i zabezpieczenia numeryczne

Symulacje wykonano w środowisku [sim.py](sim.py) w oparciu o `qutip 5.4.0` (`mesolve`), `numpy`, `scipy`, `cma` i `matplotlib`:

- **Układ i hamiltonian baterii**: $N = 4$ kubity, $\hbar = 1$, $\omega_0 = 2.0$, stały hamiltonian baterii
  ```math
  H_B = \frac{\omega_0}{2} \sum_{i=0}^{3} (\sigma_z^{(i)} + I), \qquad W_{\max}^{\text{th}} = N \omega_0 = 8.0.
  ```
  Stan początkowy to stan podstawowy $\vert g\rangle^{\otimes 4}$ (`basis(2, 1)` w konwencji QuTiP), w którym $E(0) = 0$ i $W(0) = 0$.
- **Oddziaływanie kubit–kubit (model XXZ)**:
  ```math
  H_{\text{int}} = \frac{J}{2} \sum_{(i,j)\in E} \left(\sigma_x^{(i)}\sigma_x^{(j)} + \sigma_y^{(i)}\sigma_y^{(j)} + \Delta \sigma_z^{(i)}\sigma_z^{(j)}\right),
  ```
  domyślnie na łańcuchu 1D (`chain`) z $J = 0.30$, $\Delta = 1.0$. Ponieważ $[H_{\text{int}}, H_B] = 0$, oddziaływanie nie może sztucznie wstrzykiwać energii do $H_B$ podczas przechowywania.
- **Dissipacja Lindblada**: niezależne kąpiele lokalne dla każdego kubitu: relaksacja energetyczna $\gamma_1 = 0.06$ (operatory $\sqrt{\gamma_1}\sigma_-^{(i)}$) oraz czyste defazowanie $\gamma_\phi = 0.18$ (operatory $`\sqrt{\gamma_\phi/2}\,\sigma_z^{(i)}`$).
- **Metryka celu**: ergotropia $W(t) = E(t) - E_{\text{passive}}(t)$, moc średnia $P_{\text{avg}} = W_{\text{end}} / T_{\text{charge}}$, energia zatrzymana po czasie pasywnego przechowywania $\tau_{\text{hold}} = 2.0$ ($W_{\text{hold}}$), retencja $R = W_{\text{hold}} / W_{\text{end}}$ oraz złożony wskaźnik rankingowy:
  ```math
  \text{score} = 0.45 \frac{W_{\text{end}}}{W_{\max}^{\text{th}}} + 0.35 \frac{W_{\text{hold}}}{W_{\max}^{\text{th}}} + 0.20 \min\!\left(\frac{P_{\text{avg}}}{P_{\text{ref}}}, 2.0\right), \quad P_{\text{ref}} = \frac{W_{\max}^{\text{th}}}{\pi} \approx 2.5465.
  ```
- **Walidator ([validator.py](validator.py))**: każdy zapisany do [experiments.csv](experiments.csv) wynik przeszedł rygorystyczną weryfikację:
  - hermitowskość surowych macierzy $\rho(t)$ ($\max\vert M - M^\dagger\vert < 10^{-6}$),
  - zachowanie śladu ($\vert\text{Tr}(\rho)-1\vert < 10^{-6}$),
  - dodatnia półokreśloność ($\lambda_{\min}(\rho) \ge -10^{-6}$),
  - limit amplitudy $\vert u(t)\vert \le \Omega_{\max} = 1.0$ (dla `sxy`: $\sqrt{u_x^2+u_y^2} \le 1.0$),
  - gładkość impulsu ($\vert\mathrm{d}u/\mathrm{d}t\vert \le \text{SLEW}_{\max} = 8.0$, $\vert u(0)\vert, \vert u(T)\vert \le 10^{-3}$),
  - ograniczenie pasma: $`< 1\%`$ mocy widmowej powyżej $\Omega_{\text{cut}} = 10.0$ ($5\omega_0$), a w bazowych impulsach podniesionego kosinusa zastosowano rampę $\tau_{\text{ramp}} = 0.50$,
  - pasywność fazy przechowywania (dla ścieżek pasywnych),
  - niezależność od kroku czasowego (podwojenie siatki $2\times n_{\text{charge}}, 2\times n_{\text{hold}}$ oraz $10\times$ ciaśniejsze tolerancje ODE dają błąd względny $`< 0.5\%`$ na $W_{\text{end}}, W_{\text{hold}}, W_{\max}$).

Wszystkie 10 testów jednostkowych w [test_validator.py](test_validator.py) przeszły w `0.495 s` (pojedyncza symulacja trwa ok. `0.024 s`).

---

## 2. Zestawienie najlepszych eksperymentów i porównanie z baseline'em

Poniższa tabela prezentuje kluczowe zwalidowane eksperymenty z [experiments.csv](experiments.csv), z wyraźnym rozdzieleniem **ścisłego toru fair** (`single_axis_fair`: łańcuch 1D, $J=0.30, \Delta=1.0$, jedna oś $\sigma_x$, pasywne przechowywanie) oraz **liderów ogólnych** (z dostępem do drugiej kwadratury $\sigma_y$ lub alternatywnej topologii).

| ID | Nazwa | Ścieżka (`track`) | Topologia / oś | $T_{\text{charge}}$ | $W_{\text{end}}$ | $W_{\max}$ | $W_{\text{hold}}$ | Retencja | $P_{\text{avg}}$ | `score` | Zysk `score` vs `#0` / `#0c` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `0_constant` | `baseline` | chain / `sx` | 4.0000 | 1.8464 | 3.2308 | 0.8612 | 0.4664 | 0.4616 | **0.1778** | — / -67.2% |
| `0b` | `0b_resonant_T4` | `baseline` | chain / `sx` | 4.0000 | 4.5826 | 5.2110 | 3.1181 | 0.6804 | 1.1456 | **0.4842** | +172.3% / -10.8% |
| `0c` | `0c_resonant_pi` | `baseline` | chain / `sx` | 3.6416 | 4.9964 | 5.1760 | 3.5137 | 0.7032 | 1.3720 | **0.5425** | +205.1% / — |
| `1` | `1_detuned_flattop` | `single_axis_fair` | chain / `sx` | 2.6900 | 4.9999 | 5.1475 | 3.4049 | 0.6810 | 1.8587 | **0.5762** | +224.1% / +6.2% |
| `3` | `3_crab_de` | `single_axis_fair` | chain / `sx` | 2.6920 | 5.2816 | 5.4339 | 3.7012 | 0.7008 | 1.9620 | **0.6131** | +244.8% / +13.0% |
| `4` | `4_chirp_crab_cmaes` | `single_axis_fair` | chain / `sx` | 2.5194 | 5.4321 | 5.5413 | 3.8733 | 0.7130 | 2.1561 | **0.6444** | +262.4% / +18.8% |
| **`5`** | **`5_dcrab`** *(lider fair)* | `single_axis_fair` | chain / `sx` | **2.4490** | **5.4736** | **5.5573** | **3.9162** | **0.7155** | **2.2351** | **0.6548** | **+268.3% / +20.7%** |
| `6d` | `6d_all2all_J015` | `topology` | all_to_all ($J=0.15$) / `sx` | 2.8712 | 5.3237 | 5.4986 | 3.7736 | 0.7088 | 1.8541 | **0.6102** | +243.2% / +12.5% |
| `9` | `9_local_sx_edge_bulk` | `local_control` | chain / `local_sx` | 2.8945 | 5.2483 | 5.4384 | 3.7133 | 0.7075 | 1.8132 | **0.6001** | +237.5% / +10.6% |
| `7` | `7_sxy_crab_chain` | `dual_quadrature` | chain / `sxy` | 1.8152 | 6.2046 | 6.2897 | 4.5398 | 0.7317 | 3.4181 | **0.8161** | +359.0% / +50.4% |
| `8c` | `8c_sxy_all2all_J030` | `dual_quadrature` | all_to_all / `sxy` | 1.7730 | 6.2191 | 6.2976 | 4.5535 | 0.7322 | 3.5077 | **0.8245** | +363.7% / +52.0% |
| **`10b`** | **`10b_overall_ret_first`** *(lider $`W_{\text{hold}}`$)* | `state_protection` | all_to_all / `sxy` | 1.9679 | **6.2831** | **6.4088** | **4.6618** | **0.7420** | 3.1929 | **0.8081** | +354.5% / +49.0% |
| **`11a`** | **`11a_sxy_dcrab_refined`** *(lider ogólny)* | `dual_quadrature` | all_to_all / `sxy` | **1.7382** | **6.2578** | **6.3272** | **4.5963** | **0.7345** | **3.6002** | **0.8358** | **+370.1% / +54.1%** |

**Zysk względem najsilniejszego baseline'u (`0c_resonant_pi`)**:
- **Zwycięzca ścisły `single_axis_fair` (`5_dcrab`)**: $`+9.55\%`$ ergotropii końcowej $W_{\text{end}}$ (`5.4736` vs `4.9964`), $`+11.46\%`$ ergotropii po przechowywaniu $W_{\text{hold}}$ (`3.9162` vs `3.5137`), $`+62.90\%`$ średniej mocy ładowania $P_{\text{avg}}$ (`2.2351` vs `1.3720`) oraz $`+20.69\%`$ złożonego wyniku `score`.
- **Zwycięzca ogólny (`11a_sxy_dcrab_refined`)**: $`+25.25\%`$ $W_{\text{end}}$ (`6.2578`), $`+30.81\%`$ $W_{\text{hold}}$ (`4.5963`), $`+162.40\%`$ $P_{\text{avg}}$ (`3.6002`), $`+54.06\%`$ `score` (oraz $`+370.1\%`$ względem stałego impulsu `#0`).
- **Rekordzista retencji (`10b_overall_ret_first`)**: $W_{\text{hold}} = 4.6618$ ($`+32.68\%`$ względem `#0c`) przy retencji $`74.20\%`$.

![Porównanie najlepszych protokołów z baseline](best_vs_baseline.png)

---

## 3. Dziennik iteracyjnych rund badawczych (Rundy 1–11)

1. **Runda 1 (`1_detuned_flattop`, `score=0.5762`)**: Optymalizacja czasu ładowania i odstrojenia ($\omega_d = 2.092, T = 2.690$) pokonała `#0c` głównie dzięki wyższej mocy ładowania ($1.859$ vs $1.372$) i krótszej ekspozycji na szum.
2. **Runda 2 (`2_crab_powell`, `score=0.5829`)**: Dodanie 5 częstości Fouriera w bazie CRAB podniosło zarówno $W_{\text{end}}$ (`5.1370`), jak i $W_{\text{hold}}$ (`3.5700`), choć lokalny optimizer Powella utknął w pobliżu punktu startowego.
3. **Runda 3 (`3_crab_de`, `score=0.6131`)**: Globalna optymalizacja Differential Evolution znalazła znacznie lepsze widmo CRAB przy $T = 2.692$, przebijając `#0c` we wszystkich metrykach jednocześnie.
4. **Runda 4 (`4_chirp_crab_cmaes`, `score=0.6444`)**: Wprowadzenie świergotu częstości (`chirp = -1.430`) optymalizowanego przez CMA-ES skróciło $T$ do `2.519` i podniosło $W_{\text{end}} = 5.4321$ oraz $W_{\text{hold}} = 3.8733$.
5. **Runda 5 (`5_dcrab`, `score=0.6548`)**: Dwie iteracje „ubierania” bazy (dCRAB) uformowały gładki impuls kompozytowy zmieniający polaryzację z $-1$ na $+1$ (widoczny na Panelu C wykresu [best_vs_baseline.png](best_vs_baseline.png)), osiągając najlepsze wyniki w klasie `single_axis_fair`.
6. **Runda 6 (`6a`–`6d`, max `score=0.6102`)**: Test topologii `ring` i `all_to_all` z równym budżetem wiązań ($J_{\text{eff}} = 0.225, 0.15$) oraz surowym ($J=0.30$). Znormalizowana sieć `all_to_all` (`6d`) wyprzedziła `ring` i równoważną budżetowo Rundę 3 (`3_crab_de`), nie pobiła jednak wieloetapowego `5_dcrab`.
7. **Runda 7 (`7_sxy_crab_chain`, `score=0.8161`)**: Wprowadzenie drugiej kwadratury ($\sigma_y$) przy zachowaniu wspólnego limitu amplitudy $\sqrt{u_x^2+u_y^2} \le 1.0$. Test znaku potwierdził asymetrię rotacji: `sign_y=+1` dało $W_{\text{end}}=4.9332$, podczas gdy `sign_y=-1` jedynie $0.1397$. Czas ładowania spadł niemal o połowę ($T = 1.8152$), a $W_{\text{end}}$ wzrosło do `6.2046`.
8. **Runda 8 (`8a`–`8c`, `score=0.8245`)**: CMA-ES dla trybu `sxy` na topologiach `ring` i `all_to_all` skrócił ładowanie do $T = 1.7730$ i podniósł moc do $3.5077$.
9. **Runda 9 (`9_local_sx_edge_bulk`, `score=0.6001`)**: Niezależne sterowanie kubitami brzegowymi `(0,3)` i środkowymi `(1,2)` nie pobiło globalnego `5_dcrab` przy ograniczonym budżecie ewaluacji (dwukrotnie wyższy wymiar przestrzeni parametrów).
10. **Runda 10 (`10a`–`10d`)**:
    - Bezpośrednia maksymalizacja $W_{\text{hold}}$ w trybie `sxy` (`10b_overall_ret_first`) dała rekordowe $W_{\text{end}} = 6.2831$, $W_{\text{hold}} = 4.6618$ i retencję $`74.20\%`$ przy nieco dłuższym $T=1.9679$.
    - Naprzemienne pole $\sigma_z$ w fazie przechowywania (`10c_staggered_sz_hold`) nie poprawiło retencji (`3.9131` vs `3.9162`), a wyłączenie $H_{\text{int}}$ w fazie przechowywania (`10d_switchable_int_off`) dało wynik identyczny z `5_dcrab` do 6 miejsc po przecinku (`3.916198`).
11. **Runda 11 (`11a_sxy_dcrab_refined`, `score=0.8358`)**: Rozszerzenie bazy dCRAB do $K=8$ częstości dla `sxy` wyśrubowało wynik do $T=1.7382$, $W_{\text{end}}=6.2578$, $W_{\text{hold}}=4.5963$, $P_{\text{avg}}=3.6002$. Przeprowadzono także test wpływu $`J \in \{0.0, 0.30, 0.60\}`$ oraz analizę odporności.

---

## 4. Wyjaśnienie fizyczne uzyskanych wyników

1. **Dlaczego stały impuls (`#0`) zawodzi, a zwykły rezonans (`#0c`) traci ~37% pojemności**:
   Pole stałe ($u(t)\approx 1$) nie rezonuje z przerwą energetyczną $\omega_0 = 2.0$, przez co indukuje jedynie płytkie, szybkie oscylacje poza rezonansem ($W_{\max}=3.23$, $W_{\text{end}}=1.85$). Impuls rezonansowy $\cos(\omega_0 t)$ wzdłuż jednej osi $\sigma_x$ można rozłożyć na składową współbieżną (co-rotating, częstość efektywna $\Omega_{\max}/2 = 0.5$) oraz przeciwbieżną (counter-rotating, oscylującą z częstością $2\omega_0 = 4.0$). Składowa przeciwbieżna nie tylko powoduje drobne wahania na krzywej $W(t)$ (widoczne w `#0c` na Panelu A), lecz przede wszystkim ogranicza efektywną częstość Rabiego do $\Omega_R = 1.0$, wymuszając długi czas ładowania $T \approx \pi + \tau_{\text{ramp}} \approx 3.64$. W tym czasie relaksacja $\gamma_1 = 0.06$ i defazowanie $\gamma_\phi = 0.18$ mieszają stan czysty, drastycznie podnosząc energię pasywną $E_{\text{passive}} = E - W$ (Panel B: dla `#0c` $E_{\text{end}} = 6.47$, ale $W_{\text{end}} = 5.00$, czyli $1.48$ jednostki energii jest już termodynamicznie zamrożone).

2. **Mechanizm przewagi `5_dcrab` (tryb jednoosiowy $\sigma_x$)**:
   Przy $\Omega_{\max} = 1.0$ i $\omega_0 = 2.0$ system jest w reżimie umiarkowanie silnego sprzężenia ($\Omega_{\max}/\omega_0 = 0.5$), gdzie przybliżenie fali wirującej (RWA) jest niedokładne. Optymalizator dCRAB wykorzystuje dokładnie ten reżim poza RWA: zamiast czystej sinusoidy buduje gładki impuls o profilu zbliżonym do zmiany fazy o $\pi$ (od $-1$ do $+1$ na Panelu C), efektywnie korygując przesunięcie Blocha–Siegerta oraz skracając czas ładowania do $T = 2.45$. Krótszy czas ekspozycji na $\gamma_1$ i $\gamma_\phi$ zmniejsza zarówno stratę energii, jak i generację entropii, podnosząc $W_{\text{end}}$ do $5.47$ i $W_{\text{hold}}$ do $3.92$.

3. **Przełom w trybie dwukwadraturowym `sxy` (`11a_sxy_dcrab_refined`)**:
   W układzie o hamiltonianie $H_B = +\frac{\omega_0}{2}\sum_i \sigma_z^{(i)}$ operator podnoszący $\sigma_+ \propto \sigma_x + i\sigma_y$ wiruje w obrazie oddziaływania jako $e^{+i\omega_0 t}$. Sterowanie kołowe $u_x(t)\sigma_x + u_y(t)\sigma_y = \Omega_{\max}[\cos(\omega_0 t)\sigma_x + \sin(\omega_0 t)\sigma_y]$ dokładnie eliminuje człon przeciwbieżny i **podwaja** amplitudę przejścia rezonansowego przy tej samej normie wektora pola ($\sqrt{u_x^2+u_y^2} \le 1.0$). Czas przejścia $\pi$ spada dzięki temu niemal o połowę (do $T = 1.7382$), co radykalnie ucina zintegrowany czas działania dyssypacji ($`\int \gamma\,dt`$) i zbliża układ do dyssypatywnej granicy szybkości kwantowej (QSL): $W_{\text{end}} = 6.2578$, $W_{\text{hold}} = 4.5963$.

4. **Odkrycie symetrii permutacyjnej dla izotropowego modelu XXX ($\Delta = 1.0$)**:
   Zarówno eksperyment `10d_switchable_int_off` (wyłączenie $H_{\text{int}}$ w fazie przechowywania), jak i diagnostyka `j_sweep` w Rundzie 11 ($`J \in \{0.0, 0.30, 0.60\}`$ w [round11_analysis.json](results/round11_analysis.json)) dały wyniki identyczne co do precyzji numerycznej (`5.473569` dla `5_dcrab` oraz `6.257768` dla `11a_sxy_dcrab_refined`). Wynika to ze ścisłej własności fizycznej:
   - Dla $\Delta = 1.0$ każdy człon oddziaływania $\sigma_x^{(i)}\sigma_x^{(j)} + \sigma_y^{(i)}\sigma_y^{(j)} + \sigma_z^{(i)}\sigma_z^{(j)} = 2P_{ij} - I$ jest operatorem transpozycji par kubitów $P_{ij}$.
   - Stan początkowy $\vert g\rangle^{\otimes 4}$, kolektywne sterowanie ($\sum_i \sigma_{x,y}^{(i)}$) oraz jednorodne lokalne operatory Lindblada ($\gamma_1, \gamma_\phi$ równe dla wszystkich kubitów) tworzą generator w pełni niezmienniczy względem grupy permutacji $S_4$.
   - W konsekwencji $\rho(t)$ pozostaje ściśle symetryczne permutacyjnie dla każdego $t \ge 0$, więc $P_{ij}\rho(t) = \rho(t)P_{ij}$, czyli $[H_{\text{int}}(\Delta=1), \rho(t)] \equiv 0$ niezależnie od topologii (`chain`, `ring`, `all_to_all`) i wartości $J$. Różnice między wynikami `6a`–`6d` czy `8a`–`8c` wynikają wyłącznie ze stochastyki optymalizatora (różne ziarna DE/CMA-ES), a nie z dynamiki $H_{\text{int}}$. Gdyby układ miał anizotropię $\Delta \neq 1.0$ lub niejednorodny szum lokalny (jak łamanie symetrii w Rundzie 9), sprzężenie i topologia bezpośrednio modulowałyby widmo i retencję.

5. **Dlaczego ochrona w fazie przechowywania nie działa dla szumu Markowa**:
   W Rundzie `10c_staggered_sz_hold` naprzemienne pole $\sigma_z$ nie przyniosło zysku ($W_{\text{hold}} = 3.9131$ vs $3.9162$), ponieważ w równaniu Lindblada kąpiel nie ma pamięci ($\tau_B \to 0$) — operatory załamania $\sigma_-^{(i)}$ i $\sigma_z^{(i)}$ działają natychmiastowo i lokalnie, więc odsprzęganie dynamiczne (DD) nie jest w stanie odwrócić czysto markowowskiego defazowania. Jedyną skuteczną ochroną retencji jest przygotowanie stanu o maksymalnej inwersji populacji i minimalnej końcowej koherencji poprzecznej na końcu ładowania, co potwierdziła Runda `10b_overall_ret_first` ($W_{\text{hold}} = 4.6618$, $`R = 74.20\%`$).

---

## 5. Analiza odporności na błędy sterowania i silniejszą dekoherencję

Zapisane w [round11_analysis.json](results/round11_analysis.json) testy wrażliwości pokazują zachowanie obu zwycięskich protokołów przy zmianie amplitudy impulsu o $`\pm 10\%`$ oraz podwojeniu tempa defazowania ($\gamma_\phi = 0.36$):

| Scenariusz | `11a_sxy_dcrab_refined` ($W_{\text{end}}$ / $W_{\text{hold}}$ / `score`) | `5_dcrab` ($W_{\text{end}}$ / $W_{\text{hold}}$ / `score`) |
| :--- | :---: | :---: |
| Nominalny ($\Omega=1.0, \gamma_\phi=0.18$) | `6.2578` / `4.5963` / `0.8358` | `5.4736` / `3.9162` / `0.6548` |
| Błąd amplitudy $`-10\%`$ | `5.8155` / `4.0888` / `0.7688` | `5.1588` / `3.5422` / `0.6106` |
| Błąd amplitudy $`+10\%`$ *(poza limitem $`\Omega_{\max}`$)* | `6.4339` / `4.8013` / `0.8627` | `5.5498` / `4.0170` / `0.6659` |
| Silniejsze defazowanie $2\times \gamma_\phi = 0.36$ | `5.3694` / `3.7680` / `0.7095` | `4.1580` / `2.7143` / `0.4860` |

Przy podwojonym defazowaniu $\gamma_\phi = 0.36$ przewaga szybszego protokołu dwukwadraturowego `11a` staje się jeszcze wyraźniejsza: zatrzymuje on $W_{\text{hold}} = 3.7680$ (ponad $W_{\text{hold}}$ nominalnego baseline'u `#0c`!), podczas gdy wolniejszy `5_dcrab` spada do $2.7143$.

---

## 6. Ograniczenia przyjętego modelu

1. **Przybliżenie Markowa (Lindblada)**: zakłada zerowy czas korelacji rezerwuaru ($\tau_B = 0$), co uniemożliwia realne zbadanie skuteczności sekwencji dynamicznego odsprzęgania (DD, echa spinowego) w warunkach realistycznego szumu kolorowego ($1/f$ lub kąpiel Bozonowa z ostrą częstością odcięcia).
2. **Rezerwuar w temperaturze $T = 0$**: w równaniu uwzględniono wyłącznie tłumienie do stanu podstawowego ($\gamma_1 \mathcal{D}[\sigma_-]$) bez termicznych wzbudzeń $\gamma_\uparrow \mathcal{D}[\sigma_+]$, przez co bateria w granicy $t \to \infty$ dąży do czystego stanu $\vert g\rangle^{\otimes 4}$, a nie do stanu termicznego.
3. **Mały rozmiar układu ($N=4$) i jednorodność parametrów**: identyczne $\omega_0$, $\gamma_1$, $\gamma_\phi$ oraz izotropowe $\Delta=1$ prowadzą do ścisłej symetrii permutacyjnej przy kolektywnym sterowaniu; w rzeczywistych układach (np. kubity nadprzewodzące) występuje rozrzut częstości kubitów i szumu oraz anizotropia $\Delta \neq 1$.
4. **Stały hamiltonian baterii $H_B$ bez wkładu oddziaływań**: założenie $[H_{\text{int}}, H_B]=0$ oraz definiowanie ergotropii wyłącznie względem $H_B$ pomija energię zmagazynowaną w wiązaniach w modelach z nieskomutowanym $H_{\text{int}}$ (np. łańcuch Isinga).
5. **Klasyczna ładowarka i idealna ekstrakcja pracy**: pole sterujące traktowane jest jako klasyczny impuls zewnętrzny bez uwzględnienia kosztu energetycznego jego wygenerowania ani splątania z kwantową ładowarką (np. rezonatorem Dickego), a ergotropia zakłada idealny dostęp do dowolnej globalnej operacji unitarnej na wszystkich 4 kubitach przy rozładowywaniu.
