# Raport końcowy — Runda 7: Jawny model Cavity-Dimer QED, podwójnie odporne sterowanie i ekstrakcja przez rezonator

**Werdykt:** **CZĘŚCIOWO POTWIERDZONE (z istotnymi warunkami fizycznymi).** Zastąpienie fenomenologicznego operatora $J_-$ jawnym stratnym modem rezonatora mikrofalowego utrzymuje dodatni zysk netto przerwy antyferromagnetycznej ($+J_{\mathrm{gap}}$) do asymetrii $`\delta g = 15\%`$ w obu równaniach (Local i Global KMS), lecz ujawnia przypadkowy **rezonans Purcella przy $\Delta_c = -4J_{\mathrm{gap}}$**. Podwójnie odporne sterowanie (R7) przesuwa granicę szumu ładunkowego $\delta J_{\mathrm{crit}}(2.0\times)$ względem bazowego `R6 Passive` z **$`12.7\%`$ do $`18.8\%`$** kosztem dłuższego czasu bramek ($`+46\%`$) i spadku $\eta_{\mathrm{RT}}$ o $1.4\text{--}3.9\ \mathrm{pp}$. Sekwencyjna ekstrakcja wnękowa z bezpracowym spustem fazowym odzyskuje $`94.4\%`$ energii idealnie oraz $E_{\mathrm{emit}} = 2.435$ ($`\eta_{\mathrm{RT}} = 67.1\%`$) po realistycznym `hold`, ale wymaga **odstrojenia pustego dimeru** (przeciwko reabsorpcji fotonu) i generuje emisję niekoherentną typu Focka ($E_{\mathrm{emit,coh}} \leq 3\times 10^{-4}$).

Wszystkie dane liczbowe zapisano w [experiments_round7.csv](experiments_round7.csv) (118 wierszy: 96 w Etapie 1, 12 w Etapie 2, 10 w Etapie 3; każdy przeszedł `validator.py`, maksymalny błąd I zasady $\leq 2.35\times 10^{-6}$, maksymalny ogon Focka $\leq 7.48\times 10^{-5}$, $\min \Sigma_{\mathrm{global}} = +0.0367$).

## Podsumowanie etapów

| Etap | Zakres | Główny wynik ilościowy | Zidentyfikowana granica / pułapka |
| :--- | :--- | :--- | :--- |
| **1** | Jawna wnęka Cavity-Dimer QED ($g_0=0.25, \kappa=0.30, \tau_{\mathrm{hold}}=6.0$) | `N=2` Global KMS ($\Delta_c=0, T=0.15$): $\Delta W_{\mathrm{net,cons}} = +0.6881 \to +0.6777$, $\sigma_{\mathrm{red}} = 3.80\times \to 3.19\times$ ($`\delta g = 0\text{--}15\%`$). `N=4` Global unified: $+0.2340 \to +0.2735$ ($3.61\times \to 3.77\times$, maksimum $4.57\times$ przy $`\delta g=10\%`$). | Przypadkowy **rezonans Purcella przy $\Delta_c = -4J_{\mathrm{gap}} = -1.0$** drenuje singlet ($-0.0273$ w Local ME przy $`\delta g = 15\%`$). W Local ME ($T=0$) pojawia się typowe naruszenie II zasady Spohna ($\Sigma \in [-0.0182, -0.0144]$). |
| **2** | Podwójnie odporne sterowanie `full_exchange` ($N=4, T=0.15$, szum $1/f$, 50 real.) | Względem `R6 Passive` $\delta J_{\mathrm{crit}}(2.0\times)$ rośnie z **$`12.75\%`$ do $`18.83\%`$** ($+6.08\ \mathrm{pp}$). Przy $`\delta J = 30\%`$: $\sigma(W_{\mathrm{ext}})$ spada o **39%** ($0.186 \to 0.113$), $W_{\mathrm{ext}} = 2.252$ (vs $2.200$). | Czas bramek rośnie z $5.49$ do $8.00$ ($`+46\%`$), a $\eta_{\mathrm{RT}}$ spada z $`66.9\%`$ do $`63.0\%`$ przy $`\delta J = 5\%`$. `R7 Passive` również spłaszczył swoją wariancję kosztem $`\eta_{\mathrm{RT}} = 42.5\text{--}43.6\%`$, więc `R7 AF / R7 Pas` wynosi $1.85\times \to 0.72\times$. |
| **3** | Bezpracowy spust fazowy i ekstrakcja przez rezonator | `N=2` ($\kappa=0.05$): $W_{\mathrm{trig}}=0$, $W_{\mathrm{cav,max}}=1.653$ ($\kappa=0.20$: $`E_{\mathrm{emit}}=1.795, 89.8\%`$). `N=4` idealnie: `sequential` $3.775$ ($`94.4\%`$). `N=4` real (15 real.): $E_{\mathrm{emit}} = 2.435 \pm 0.011$ ($`\eta_{\mathrm{RT}} = 67.1\%`$). | Jednoczesne wyzwolenie więzi $1/3$ energii w stanie ciemnym $J=0$ ($`62.0\%`$). Naiwne sekwencyjne wyzwolenie bez odstrojenia pustego dimeru reabsorbuje $`50\%`$ drugiego fotonu ($`72.1\%`$). Emisja jest wyłącznie niekoherentna (stan Focka: $E_{\mathrm{emit,coh}} \leq 3\times 10^{-4}$). |

---

## Etap 1: Jawny model Cavity-Dimer QED i asymetria $\delta g$

Wykres: [r7_cavity_qed_asymmetry.png](r7_cavity_qed_asymmetry.png) | Skrypt: [r7_stage1_cavity_qed.py](r7_stage1_cavity_qed.py)

Hamiltonian wnęki: $H_{\mathrm{cav}} = \omega_c a^\dagger a + \sum_k g_k (\sigma_k^+ a + \sigma_k^- a^\dagger)$, gdzie $g_k = g_0 (1 + \delta g_k)$, $g_0 = 0.25$, $\kappa = 0.30$ (z fotonami termicznymi $`n_{\mathrm{th}}(\omega_c, T)`$), oraz słaby lokalny szum kubitów $\gamma_{1,\mathrm{loc}} = 0.006$, $\gamma_{\phi,\mathrm{loc}} = 0.018$. Dla `N=2` użyto dokładnego równania `global_full_secular` (`cluster_tol = 1e-6`, $N_{\mathrm{fock}}=4$, a dla $\Delta_c = -0.5, -1.0$ odpowiednio $N_{\mathrm{fock}}=5, 6$ z uwagi na wyższe $n_{\mathrm{th}}$), natomiast dla `N=4` zastosowano `global_unified` (`cluster_tol = 0.15`, $N_{\mathrm{fock}}=4$, ogon Focka $\leq 1.9\times 10^{-11}$).

### 1A. `N=2 + wnęka` przy $\Delta_c = 0$ (Local: 50 realizacji; Global KMS: 10 realizacji)

| $\delta g$ | Local $T=0.15$ Pas | Local $T=0.15$ AF | Local $\Delta W_{\mathrm{net,cons}}$ ($\sigma_{\mathrm{red}}$) | Global $T=0.00$ $\Delta W_{\mathrm{net,cons}}$ ($\sigma_{\mathrm{red}}$) | Global $T=0.15$ Pas | Global $T=0.15$ AF | Global $T=0.15$ $\Delta W_{\mathrm{net,cons}}$ ($\sigma_{\mathrm{red}}$) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | $1.5137 \pm 0.0387$ | $1.5463 \pm 0.0166$ | $+0.0326$ ($2.34\times$) | $+0.4500$ ($4.19\times$) | $1.1373 \pm 0.0687$ | $1.8254 \pm 0.0181$ | $+0.6881$ ($3.80\times$) |
| 2% | $1.5135 \pm 0.0390$ | $1.5464 \pm 0.0168$ | $+0.0328$ ($2.32\times$) | $+0.4504$ ($4.24\times$) | $1.1366 \pm 0.0718$ | $1.8255 \pm 0.0179$ | $+0.6889$ ($4.00\times$) |
| 5% | $1.5127 \pm 0.0397$ | $1.5459 \pm 0.0178$ | $+0.0332$ ($2.24\times$) | $+0.4505$ ($4.13\times$) | $1.1371 \pm 0.0770$ | $1.8248 \pm 0.0188$ | $+0.6878$ ($4.09\times$) |
| 10% | $1.5098 \pm 0.0419$ | $1.5437 \pm 0.0210$ | $+0.0339$ ($1.99\times$) | $+0.4495$ ($3.51\times$) | $1.1377 \pm 0.0884$ | $1.8215 \pm 0.0235$ | $+0.6838$ ($3.76\times$) |
| 15% | $1.5049 \pm 0.0459$ | $1.5396 \pm 0.0268$ | $+0.0347$ ($1.71\times$) | $+0.4472$ ($2.79\times$) | $1.1378 \pm 0.1020$ | $1.8155 \pm 0.0320$ | $+0.6777$ ($3.19\times$) |

### 1B. Sweep odstrojenia wnęki $\Delta_c = \omega_c - \omega_0$ przy $T=0.15$

Asymetria $(g_0 - g_1)/2$ sprzęga stan $|S, 0\rangle$ bezpośrednio do $|gg, 1\rangle$ z mianownikiem energetycznym $\Delta E = \Delta_c + 4J_{\mathrm{gap}}$. W punkcie $\Delta_c = -4J_{\mathrm{gap}} = -1.0$ zachodzi **przypadkowy rezonans Purcella**, który osłabia ochronę singletu (`Local ME` przechodzi na wynik ujemny: $-0.0068$ przy $`\delta g = 10\%`$ oraz $-0.0273$ przy $`\delta g = 15\%`$). Dla $\Delta_c > 0$ odstrojenie sumuje się z $+4J_{\mathrm{gap}}$ i dodatkowo tłumi przeciek ($W_{\mathrm{hold,AF}} = 1.8551$ w Global KMS przy $`\Delta_c = +1.0, \delta g = 10\%`$).

| $\Delta_c$ | Local $`\delta g=10\%`$ $\Delta W_{\mathrm{net,cons}}$ | Local $`\delta g=15\%`$ $\Delta W_{\mathrm{net,cons}}$ | Global $`\delta g=10\%`$ (Pas / AF / $\Delta W_{\mathrm{net,cons}}$) | Global $`\delta g=15\%`$ (Pas / AF / $\Delta W_{\mathrm{net,cons}}$) |
| ---: | :---: | :---: | :---: | :---: |
| $-1.0$ | $-0.0068$ | $-0.0273$ | $0.9875$ / $1.3427$ / $+0.3552$ | $0.9928$ / $1.2721$ / $+0.2793$ |
| $-0.5$ | $+0.0170$ | $+0.0040$ | $1.1132$ / $1.6828$ / $+0.5696$ | $1.1204$ / $1.6467$ / $+0.5263$ |
| $0.0$ | $+0.0432$ | $+0.0430$ | $1.1663$ / $1.8221$ / $+0.6558$ | $1.1721$ / $1.8151$ / $+0.6430$ |
| $+0.5$ | $+0.0284$ | $+0.0292$ | $0.7450$ / $1.8468$ / $+1.1018$ | $0.7599$ / $1.8442$ / $+1.0843$ |
| $+1.0$ | $+0.0105$ | $+0.0115$ | $0.7188$ / $1.8551$ / $+1.1363$ | $0.7269$ / $1.8541$ / $+1.1272$ |

*Uwaga metodologiczna:* Wszystkie wiersze `global*` spełniają II zasadę Spohna ($\min \Sigma = +0.0367$). Jedyne 5 ujemnych wartości $\Sigma$ w CSV ($\Sigma \in [-0.0182, -0.0144]$) to wiersze `local` ME przy $T=0.0$ z $+J_{\mathrm{gap}}$ — oczekiwany artefakt lokalnego równania Lindblada przy silnym sprzężeniu wewnętrznym, potwierdzający konieczność weryfikacji w Global KMS ME.

### 1C. Weryfikacja `N=4 + wnęka` ($T=0.15, \Delta_c=0, J_{\mathrm{gap}}=0.25$)

| $\delta g$ | Local ($n=10, N_f=5$) Pas / AF | Local $\Delta W_{\mathrm{net,cons}}$ ($\sigma_{\mathrm{red}}$) | Global unified ($n=3, N_f=4$) Pas / AF | Global $\Delta W_{\mathrm{net,cons}}$ ($\sigma_{\mathrm{red}}$) | Global ogon Focka |
| ---: | :---: | :---: | :---: | :---: | :---: |
| 0% | $3.0319$ / $3.1080$ | $+0.0761$ ($1.96\times$) | $3.4798 \pm 0.0871$ / $3.7138 \pm 0.0241$ | $+0.2340$ ($3.61\times$) | $2.1\times 10^{-12}$ |
| 5% | $3.0278$ / $3.1077$ | $+0.0799$ ($1.88\times$) | $3.4630 \pm 0.0933$ / $3.7175 \pm 0.0218$ | $+0.2545$ ($4.29\times$) | $1.8\times 10^{-12}$ |
| 10% | $3.0187$ / $3.1019$ | $+0.0832$ ($1.81\times$) | $3.4592 \pm 0.0904$ / $3.7138 \pm 0.0198$ | $+0.2546$ ($4.57\times$) | $3.0\times 10^{-12}$ |
| 15% | $3.0048$ / $3.0908$ | $+0.0860$ ($1.65\times$) | $3.4293 \pm 0.0803$ / $3.7028 \pm 0.0213$ | $+0.2735$ ($3.77\times$) | $1.9\times 10^{-11}$ |

---

## Etap 2: Podwójnie odporne sterowanie (`full_exchange`, $`\delta J = 5\%\text{--}30\%`$)

Wykres: [r7_jointly_robust_control.png](r7_jointly_robust_control.png) | Skrypt: [r7_stage2_jointly_robust.py](r7_stage2_jointly_robust.py)

Zaprojektowano metodą dyskretnego sprzężenia (Heun adjoint GRAPE na 13 punktach jednocześnie obejmujących $`\delta\omega \in [-3\%, +3\%]`$ i $`\delta J \in [-20\%, +20\%]`$, z ograniczeniem $`\Vert V(t)\Vert _{\mathrm{op}} \leq 4.0`$) impulsy ładowania ($`T_{\mathrm{charge}} = 3.60`$ vs $2.66$ w R6) oraz rozładowania ($`T_{\mathrm{dis}} = 4.40`$ vs $2.83$ w R6). Ewaluacja na tych samych 50 realizacjach sprzętu (`seed=5200`, $T=0.15$, szum $1/f$, $r=0.10$):

| $\delta J$ | R6 AF $W_{\mathrm{ext}} \pm \sigma$ ($\eta_{\mathrm{RT}}$) | R6 $\sigma_{\mathrm{red}}$ (vs R6p) | R7 AF $W_{\mathrm{ext}} \pm \sigma$ ($\eta_{\mathrm{RT}}$) | R7 Pas $W_{\mathrm{ext}} \pm \sigma$ ($\eta_{\mathrm{RT}}$) | R7 $\sigma_{\mathrm{red}}$ (vs R6p) | R7 $\sigma_{\mathrm{red}}$ (vs R7p) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5% | $2.426 \pm 0.033$ ($`66.9\%`$) | $2.97\times$ | $2.361 \pm 0.033$ ($`63.0\%`$) | $1.636 \pm 0.061$ ($`43.6\%`$) | **$2.96\times$** | $1.85\times$ |
| 10% | $2.406 \pm 0.043$ ($`66.5\%`$) | $2.34\times$ | $2.352 \pm 0.040$ ($`62.8\%`$) | $1.632 \pm 0.061$ ($`43.6\%`$) | **$2.50\times$** | $1.53\times$ |
| 15% | $2.373 \pm 0.063$ ($`65.8\%`$) | $1.72\times$ | $2.338 \pm 0.050$ ($`62.5\%`$) | $1.625 \pm 0.062$ ($`43.4\%`$) | **$2.16\times$** | $1.25\times$ |
| 20% | $2.327 \pm 0.095$ ($`64.8\%`$) | $1.32\times$ | $2.318 \pm 0.064$ ($`62.0\%`$) | $1.614 \pm 0.065$ ($`43.2\%`$) | **$1.95\times$** | $1.01\times$ |
| 25% | $2.269 \pm 0.137$ ($`63.5\%`$) | $1.11\times$ | **$2.289 \pm 0.085$** ($`61.4\%`$) | $1.600 \pm 0.071$ ($`42.9\%`$) | **$1.79\times$** | $0.84\times$ |
| 30% | $2.200 \pm 0.186$ ($`61.9\%`$) | $1.00\times$ | **$2.252 \pm 0.113$** ($`60.5\%`$) | $1.582 \pm 0.081$ ($`42.5\%`$) | **$1.65\times$** | $0.72\times$ |

- **Przesunięcie granicy szumu ładunkowego:** Względem bazowego `R6 Passive` granica $\delta J_{\mathrm{crit}}(\sigma_{\mathrm{red}} = 2.0\times)$ rośnie z **$`12.75\%`$ (R6)** do **$`18.83\%`$ (R7)**.
- **Kompromis z `R7 Passive`:** Optymalizator z dużą karą za wariancję (`lam_var = 8.0`) wypłaszczył rozrzut również w `R7 Passive` ($\sigma = 0.061\text{--}0.081$), ale kosztem utraty **$12.6\text{--}18.0\ \mathrm{pp}$ sprawności** względem `R7 AF-Dimer` ($`42.5\text{--}43.6\%`$ vs $`60.5\text{--}63.0\%`$).
- Wszystkie wiersze Etapu 2 zachowują $\Delta W_{\mathrm{net,cons}} \in [+0.3973, +0.4029]$, błąd I zasady $\leq 1.26\times 10^{-6}$ oraz błąd zbieżności kroku $\leq 2.55\times 10^{-7}$.

---

## Etap 3: Bezpracowy spust fazowy i ekstrakcja przez rezonator

Wykres: [r7_cavity_extraction.png](r7_cavity_extraction.png) | Skrypt: [r7_stage3_cavity_extraction.py](r7_stage3_cavity_extraction.py)

Impuls różnicowego odstrojenia $H_{\mathrm{trig}}(t) = (\Delta_{\mathrm{trig}}(t)/2)(\sigma_1^z - \sigma_2^z)$ komutuje z $H_B$ i przy rozsprzęgniętej wnęce obraca $|S\rangle \to |T_0\rangle$ praktycznie bez pracy ($|W_{\mathrm{trig}}| \leq 4.6\times 10^{-16}$ idealnie, $\leq 5.6\times 10^{-5}$ z szumem).

### 3A & 3B. Wyniki idealne (`g0 = 0.30`, $N_{\mathrm{fock}} = 5$)

| Konfiguracja | $\kappa$ | $W_{\mathrm{trig}}$ | $W_{\mathrm{cav,max}}$ (`incoh` / `coh`) | $E_{\mathrm{emit}}$ (% z $`E_B(0)`$) | $E_{B,\mathrm{end}}$ | Uwaga fizyczna |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `N=2` single | $0.05$ | $0.0$ | $1.6525$ ($1.6525$ / $0.0$) | $1.0467$ ($`52.3\%`$) | $0.9305$ | Silne sprzężenie ($g > \kappa$): pełny pik ergotropii we wnęce |
| `N=2` single | $0.20$ | $0.0$ | $0.8323$ ($0.8323$ / $0.0$) | $1.7954$ ($`89.8\%`$) | $0.1307$ | Szybka emisja poza wnękę |
| `N=4` simultaneous | $0.20$ | $0.0$ | $0.3440$ ($0.3440$ / $0.0$) | $2.4805$ ($`62.0\%`$) | $1.4502$ | ~1/3 populacji uwięzione w 4-kubitowym stanie ciemnym $J=0$ |
| `N=4` seq. (bez odstr.) | $0.20$ | $-4.7\times 10^{-17}$ | $0.8333$ ($0.8333$ / $0.0$) | $2.8820$ ($`72.1\%`$) | $1.0760$ | **Pułapka reabsorpcji:** pusty D1 przejmuje 50% drugiego fotonu |
| `N=4` seq. (+ odstr. D1) | $0.20$ | $+4.6\times 10^{-16}$ | $0.8333$ (suma pików: $1.5724$) | **$3.7748$ ($`94.4\%`$)** | $0.0317$ | Odstrojenie pustego D1 ($\Delta = 2.5$) usuwa reabsorpcję |
| `N=4` SC simultaneous | $0.05$ | $0.0$ | $1.4290$ ($1.4290$ / $0.0$) | $1.3590$ ($`34.0\%`$) | $1.5874$ | Diagnostyka silnego sprzężenia |
| `N=4` SC sequential | $0.05$ | $+2.0\times 10^{-16}$ | $1.6505$ (suma pików: $3.1117$) | $2.2569$ ($`56.4\%`$) | $1.0826$ | Diagnostyka silnego sprzężenia ($W_{\mathrm{ext,sw}} = +0.0915$) |

### 3C. Wyniki realistyczne `N=4` post-hold (15 realizacji, $`T=0.15, \delta\omega \pm 3\%, \delta g \pm 5\%, \kappa = 0.20`$)

| Protokół | $W_{\mathrm{trig}}$ | $W_{\mathrm{sw}}$ | $E_{\mathrm{emit}}$ ($E_{\mathrm{coh}}$ / $E_{\mathrm{inc}}$) | $W_{\mathrm{cav,peaks}}$ | $\eta_{\mathrm{RT,emit}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `simultaneous` | $-5.55\times 10^{-5}$ | $0.0000$ | $2.081 \pm 0.017$ ($0.0003$ / $2.080$) | $0.0005$ | $`57.4 \pm 0.7\%`$ |
| `sequential_nodetune` | $-2.41\times 10^{-5}$ | $-0.6256$ | $2.209 \pm 0.016$ ($0.0001$ / $2.209$) | $0.0014$ | $`60.9 \pm 0.7\%`$ |
| `sequential` (+ odstr. D1) | $-2.41\times 10^{-5}$ | $-0.5239$ | **$2.435 \pm 0.011$** ($0.0001$ / $2.435$) | $0.0014$ | **$`67.1 \pm 0.6\%`$** |
| **Ref.: R6 bezp. 2-kubit** | — | — | $W_{\mathrm{ext}} = 2.433$ | — | $`67.1\%`$ |

**Kluczowe zastrzeżenia termodynamiczne dla Etapu 3C:**
1. **Emisja Focka vs praca koherentna:** Z uwagi na symetrię $U(1)$ przejścia $|T_0, 0\rangle \to |gg, 1\rangle$, pierwszorzędowa składowa koherentna wynosi dokładnie $0$ w modelu idealnym ($\leq 3\times 10^{-4}$ z szumem). W trybie realistycznym ($\kappa = 0.20$) populacja jednofotonowa we wnęce pozostaje poniżej $0.5$, dlatego chwilowa ergotropia wewnątrz wnęki wynosi tylko $W_{\mathrm{cav,peaks}} = 0.0014$, mimo wyemitowania energii $E_{\mathrm{emit}} = 2.435$. Wykorzystanie jej jako pracy użytecznej wymaga albo silnego sprzężenia ($g > \kappa$, np. $\kappa = 0.05$, gdzie $W_{\mathrm{cav,max}} = 1.65$ na dimer), albo kolektora prostującego/ładowarki fotonowej na wyjściu.
2. **Praca przełączania `W_sw = -0.5239` w trybie realistycznym:** Rozbicie pojedynczej realizacji `sequential` daje `W_lock2_switch = -0.6191`, `W_det1_switch = +0.1064`, `W_park_switch = -0.0062`. Ujemny człon `W_lock2_switch` pochodzi z lokalnego rozpadu singletu dimeru 2 podczas działania tymczasowego potencjału `H_lock_2` w Local ME (nie wolno go traktować jako „darmowego zysku”). Gdyby konserwatywnie odjąć realny dodatni koszt odstrojenia pustego dimeru (`W_det1_switch = +0.1064`), sprawność emisji wynosi ok. $`64.2\%`$ zamiast $`67.1\%`$.

---

## Ograniczenia Rundy 7 i pliki wynikowe

- **Różne przybliżenia ME:** Dla `N=4 + wnęka` w Etapie 1C użyto `global_unified` (`cluster_tol=0.15`), a w Etapie 3C zastosowano `local` ME (przekłada się to na `W_lock2_switch < 0` przy włączonym `H_lock_2`). Pełna symulacja Global KMS całej fazy ekstrakcji `N=4 + wnęka` wykraczała poza budżet CPU.
- **Wybór wag optymalizacji w Etapie 2:** Duża kara za wariancję (`lam_var = 8.0`) znacząco obniżyła sprawność `R7 Passive`, przez co iloraz `R7 AF / R7 Passive` nie odzwierciedla samej przewagi przerwy $+J_{\mathrm{gap}}$ bez jednoczesnego uwzględnienia straty $\eta_{\mathrm{RT}}$ w gałęzi pasywnej.
- **Brak prostownika na wyjściu wnęki:** Etap 3 mierzy energię wyemitowaną ($E_{\mathrm{emit}}$) oraz chwilową ergotropię wnęki ($W_{\mathrm{cav}}$), lecz nie modeluje odbiornika zamieniającego niekoherentny strumień jednofotonowy w pracę makroskopową.

**Artefakty:** [sim_r7.py](sim_r7.py), [test_validator_round7.py](test_validator_round7.py), [plot_round7.py](plot_round7.py), [experiments_round7.csv](experiments_round7.csv), [r7_cavity_qed_asymmetry.png](r7_cavity_qed_asymmetry.png), [r7_jointly_robust_control.png](r7_jointly_robust_control.png), [r7_cavity_extraction.png](r7_cavity_extraction.png).
