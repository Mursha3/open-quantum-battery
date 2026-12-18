# Raport Badawczy — Runda 4: Bezlitosny Audyt Recenzencki („Referee Stress-Test”) Przerwy Dimerowej Heisenberga

> [!WARNING]
> **WERDYKT RECENZENTA: CZĘŚCIOWO PRZETRWAŁO**
>
> Test „złośliwego recenzenta” obnażył dwa poważne błędy naiwnej interpretacji z Rundy 3 oraz zdefiniował twarde granice, poza którymi mechanizm zawodzi — **ale sam fizyczny rdzeń efektu (antyferromagnetyczna przerwa dimerowa $+J_{\text{gap}}$ chroniąca ciemny singlet przed lokalnym defazowaniem) NIE TYLKO PRZETRWAŁ ścisłą termodynamikę, lecz wzmocnił się niemal 10-krotnie po przejściu do termodynamicznie spójnego równania globalnego.**

### Szybka mapa wyroku recenzenckiego: co UPADŁO (obalone), a co PRZETRWAŁO

| Twierdzenie poddane audytowi | Werdykt | Twardy dowód z obliczeń (Runda 4) |
| :--- | :---: | :--- |
| **Dokładny protokół ferromagnetyczny Rundy 3** ($J_{\text{eff}} \approx -0.66 < 0$) po wliczeniu pracy przełączania $W_{\text{ext}}$ | **OBALONE** | Zysk $\Delta W_{\text{hold}} \approx +0.057$ przy $r=0.10$ kosztuje aż **$W_{\text{ext}} = +0.516$** pracy przełączania ($\Delta W_{\text{net}} = \mathbf{-0.459}$; przy $r=0.50$: $\mathbf{-1.472}$)! Ferromagnetyczny znak przerwy jest termodynamicznie nieopłacalny przy każdym $r>0$. |
| **Antyferromagnetyczna przerwa dimerowa** ($0 < J_{\text{gap}} < \omega_0/4 = 0.50$, np. $J_{\text{gap}}=0.25$) z pełnym $W_{\text{ext}}$ i gładkimi rampami $\tau_{\text{ramp}} \in [0, 1.0]$ | **PRZETRWAŁO** | Ponieważ singlet jest najniższym stanem własnym $H_{\text{dim}}$ ($\langle H_{\text{dim}}\rangle_S = -3J$), a stany rozpadłe mają energię $\ge -J$, zachodzi **$W_{\text{ext}} \le 0$ dla wszystkich $r>0$**. Nawet pod regułą konserwatywną (bez kredytu za $W_{\text{ext}}<0$) $\Delta W_{\text{net,cons}} > 0$ w całym zakresie $r \in [0, 0.5]$, przy błędzie I zasady $< 3.8\times 10^{-8}$. |
| **Przetrwanie pod Global/Secular Master Equation** (Audyt 2: eliminacja pułapki Local ME przy $T=0$) | **PRZETRWAŁO I WZMOCNIŁO SIĘ** | Local ME jawnie **łamie II zasadę termodynamiki** dla $J \ge 0.50, r>0$ przez sztuczne grzanie $Q_{\text{deph}} > 0$ (do `+1.692`). Zarówno `Global Unified`, jak i `Global Full-Secular` ściśle spełniają $\dot{Q}(t) \le 0$ ($Q_{\text{deph}} \equiv 0$) i podnoszą $\Delta W_{\text{net,cons}}$ z `+0.051` do **`+0.466..+0.483`** przy $r=0.10, J=0.25$ (warunek: $J_{\text{gap}} \ge 0.10\text{--}0.25$ przy $r=0$). |
| **Tolerancja sprzętowa na wady $H_{\text{gap}}$: kryterium $\Delta W_{\text{net,cons}} > 0$** (Audyt 3, 50 realizacji) | **PRZETRWAŁO** | Dodatni bilans netto przetrwał w całym oknie $\Delta_{\text{gap}} \in [0.70, 1.30]$, $`\delta J_{\text{gap}} \le 10\%`$, $`J_{\text{cross}}/J_{\text{gap}} \le 20\%`$ oraz w teście łączonym (`+0.0251` Local, `+0.4602` Global przy $r=0.10$). **`pure_zz` OBALONE** (`-0.0047`, $0.99\times$), bo nie rozszczepia $\vert S\rangle \leftrightarrow \vert T_0\rangle$. |
| **Tolerancja sprzętowa: kryterium $\sigma_{\text{pas}}/\sigma_{\text{gap}} > 2\times$ na bezstronnym ansamblu** (Audyt 3, 50 realizacji) | **CZĘŚCIOWO PRZETRWAŁO / NIEOSIĄGNIĘTE CAŁKOWICIE** | Na 50 losowych jednorodnych realizacjach $`\delta\omega \in \pm 3\%`$ całkowita redukcja wariancji wynosi **`1.68x–1.70x`** (Local) i **`1.75x–1.83x`** (Global) — **poniżej $2\times$**! Powodem jest nieusuwalny rozrzut samej fazy ładowania $\sigma(W_{\text{end}}) = 0.0293$; $H_{\text{gap}}$ eliminuje $`>95\%`$ *dodatkowej* wariancji z fazy hold (i daje `3.5x–8.7x` dla najgorszych naprzemiennych odstrojeń `seed=3200`). |
| **Skalowanie $N=2, 4, 6$ i niezależność od topologii** (Audyt 4, 20 realizacji) | **PRZETRWAŁO TYLKO DLA DIMERÓW / ALL-TO-ALL** | **Dimery** skalują się ekstensywnie i stabilnie ($\Delta W_{\text{net,cons}}/N = +0.0066 \to +0.0092 \to +0.0096$ przy $r=0.10$, $\sigma_{\text{red}} \to 1.89\times$ dla $N=6$). **Łańcuch i pierścień UPADAJĄ przy $r=0.10$ dla $N \ge 4$** (`-0.019/N`, `-0.030/N` w Local ME), bo oddziaływania między-dimerowe niszczą własną strukturę singletów $\vert S\rangle^{\otimes N/2}$. |

---

## 1. Dyscyplina numeryczna i weryfikacja Pierwszej oraz Drugiej Zasady Termodynamiki

Wszystkie **310 zwalidowanych eksperymentów** zapisano w [experiments_round4.csv](experiments_round4.csv) przy użyciu silnika [sim_r4.py](sim_r4.py) oraz walidatora `validate_round4_thermo` w [validator.py](validator.py). Wszystkie 4 pakiety testów jednostkowych przeszły 100%: Runda 1 (`10/10`), Runda 2 (`6/6`), Runda 3 (`3/3`) i nowy [test_validator_round4.py](test_validator_round4.py) (`6/6`).

- **Pierwsza zasada termodynamiki w każdym punkcie:** $\Delta E_{\text{total}} \equiv \mathrm{Tr}(H_B (\rho_{\text{end}} - \rho_{\text{start}})) = W_{\text{ext}} + Q_{\text{total}}$, gdzie $`W_{\text{ext}} = \int_0^{\tau_{\text{hold}}} \mathrm{Tr}(\rho(t)\dot{H}(t))\,dt`$ (dla skoku: $`W_{\text{switch}} = \mathrm{Tr}(H_{\text{gap}}(\rho_{\text{start}} - \rho_{\text{end}}))`$), a $Q_{\text{total}} = Q_{\text{amp}} + Q_{\text{deph}}$ policzone kwadraturą Simpsona ze sprzężonych dysypatorów $\mathcal{L}^\dagger(H(t))$. Maksymalny błąd w całym CSV: **`max(first_law_err) = 3.77e-08`** ($>250\times$ lepiej niż próg `1e-5`).
- **Niezmienniczość cechowania (Gauge Invariance):** Przetestowana jawnie dla $H_{\text{gap}} \to H_{\text{gap}} + c I$ — zarówno $W_{\text{ext}}$, jak i $Q_{\text{total}}$ są niezmiennicze z dokładnością $> 10^{-6}$ (np. zastąpienie $`J_{\text{gap}}\vec{\sigma}_i\cdot\vec{\sigma}_j`$ projektorem trypletowym $`J_{\text{gap}}(\vec{\sigma}_i\cdot\vec{\sigma}_j + 3I)`$ zeruje osobno $`W_{\text{on}} = 0`$ na idealnym singlecie i daje identyczne $W_{\text{ext}}$!).
- **Podwójna metryka zysku netto (anty-kreatywna księgowość):** Oprócz odwracalnego $\Delta W_{\text{net}} = (W_{\text{hold}}(\text{gap}) - W_{\text{hold}}(\text{pas})) - W_{\text{ext}}$ raportujemy ściśle konserwatywne **$\Delta W_{\text{net,cons}} = \Delta W_{\text{hold}} - \max(0, W_{\text{ext}})$**, które **nie przyznaje baterii żadnego kredytu** z ujemnej pracy przełączania $W_{\text{ext}} < 0$ podczas wyłączania przerwy.

---

## 2. Audyt 1: Pełny bilans pracy przełączania i gładkich ramp

Badano $N=4$, $\tau_{\text{hold}}=6.0$, 5-elementowy ansambl odstrojeń z Rundy 3 (`seed=3200`, $`\delta\omega_i \in \pm 3\%\omega_0`$) oraz $`r \in \{0.0, 0.05, 0.10, 0.20, 0.50\}`$. Pełne wyniki: [audit1_switching.json](results_r4/audit1_switching.json).

![Audyty 1 i 2: Praca przełączania oraz Local vs Global ME](r4_switching_and_me_audit.png)

### Autopsja protokołu ferromagnetycznego Rundy 3 vs antyferromagnetyczne $+J_{\text{gap}}$ (skok i rampy)

| $r_{\text{leak}}$ | Protokół | $W_{\text{hold}}$ ($\sigma_{\text{red}}$) | $\Delta W_{\text{hold}}$ | $W_{\text{on}} \to W_{\text{off}}$ | **$W_{\text{ext}}$** | $\Delta W_{\text{net}}$ | **$\Delta W_{\text{net,cons}}$** | Błąd I zasady |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.00`** | Pasywny DFS ($J=0$) | `3.2345 ± 0.0848` | `0.0000` | `0 → 0` | `0.0000` | `0.0000` | `0.0000` | `2.9e-12` |
| | **Autopsja R3** ($J\approx -0.66$, $\tau_r=0.5$) | `3.3103` (`5.02x`) | `+0.0758` | `+3.27 → -3.26` | **`+0.0066`** | `+0.0692` | `+0.0692` | `1.3e-09` |
| | AFM kwencz $J_{\text{gap}}=0.10$ | `3.2463` (`1.10x`) | `+0.0118` | `-0.50 → +0.48` | `-0.0149` | `+0.0267` | `+0.0118` | `2.2e-12` |
| | **AFM kwencz $J_{\text{gap}}=0.25$** | `3.3016` (`3.53x`) | **`+0.0671`** | `-1.25 → +1.25` | `-0.0013` | `+0.0684` | **`+0.0671`** | `2.8e-12` |
| | AFM rampa $\tau_r=0.50$ ($J=0.25$) | `3.3000` (`3.40x`) | `+0.0655` | `-1.24 → +1.24` | `+0.0001` | `+0.0654` | **`+0.0654`** | `2.8e-09` |
| | AFM kwencz $J_{\text{gap}}=0.50$ | `3.3089` (`4.50x`) | `+0.0744` | `-2.50 → +2.50` | `+0.0007` | `+0.0738` | **`+0.0738`** | `1.4e-11` |
| **`0.10`** | Pasywny DFS ($J=0$) | `2.3024 ± 0.0723` | `0.0000` | `0 → 0` | `0.0000` | `0.0000` | `0.0000` | `9.1e-12` |
| | **Autopsja R3** ($J\approx -0.66$, $\tau_r=0.5$) | `2.3597` (`5.69x`) | `+0.0573` | `+3.11 → -2.60` | **`+0.5159`** | **`-0.4586`** | **`-0.4586`** | `3.8e-09` |
| | AFM kwencz $J_{\text{gap}}=0.05$ | `2.3030` (`0.99x`) | `+0.0006` | `-0.24 → +0.19` | `-0.0515` | `+0.0521` | `+0.0006` | `9.2e-12` |
| | **AFM kwencz $J_{\text{gap}}=0.25$** | `2.3538` (`4.09x`) | **`+0.0513`** | `-1.19 → +0.98` | **`-0.2125`** | `+0.2639` | **`+0.0513`** | `8.2e-12` |
| | AFM rampa $\tau_r=0.50$ ($J=0.25$) | `2.3529` (`3.91x`) | `+0.0505` | `-1.18 → +0.99` | `-0.1934` | `+0.2439` | **`+0.0505`** | `1.7e-09` |
| | AFM rampa $\tau_r=1.00$ ($J=0.25$) | `2.3512` (`3.60x`) | `+0.0488` | `-1.16 → +0.99` | `-0.1748` | `+0.2236` | **`+0.0488`** | `1.0e-09` |
| **`0.50`** | Pasywny DFS ($J=0$) | `0.3464 ± 0.0188` | `0.0000` | `0 → 0` | `0.0000` | `0.0000` | `0.0000` | `3.4e-11` |
| | **Autopsja R3** ($J\approx -0.66$, $\tau_r=0.5$) | `0.3637` (`5.49x`) | `+0.0173` | `+1.49 → 0.00` | **`+1.4893`** | **`-1.4720`** | **`-1.4720`** | `3.0e-09` |
| | **AFM kwencz $J_{\text{gap}}=0.25$** | `0.3622` (`8.65x`) | **`+0.0158`** | `-0.62 → -0.00` | **`-0.6156`** | `+0.6314` | **`+0.0158`** | `8.2e-11` |
| | AFM rampa $\tau_r=1.00$ ($J=0.25$) | `0.3624` (`8.65x`) | `+0.0160` | `-0.60 → -0.09` | `-0.5044` | `+0.5204` | **`+0.0160`** | `2.8e-09` |

### Dlaczego znak $J_{\text{gap}}$ całkowicie odwraca termodynamikę przełączania?
Na stanie singletowym $\vert S\rangle$ iloczyn spinowy ma wartość własną $\langle \vec{\sigma}_i\cdot\vec{\sigma}_j\rangle_S = -3$, a po częściowym rozpadzie lokalnym ($r > 0$) mieszanina ze stanami trypletowymi i $\vert gg\rangle$ podnosi tę średnią w kierunku $-1, +1$:
- Dla **$J_{\text{gap}} < 0$ (ferromagnetyk z Rundy 3)** włączenie oddziaływania w $t=0$ wymaga włożenia dodatniej pracy $W_{\text{on}} = -3 J_{\text{gap}} > 0$ (`+3.11` przy $r=0.10$), ale podczas wyłączania po rozpadzie część energii została utracona jako ciepło do otoczenia — odzyskujemy tylko $W_{\text{off}} = -2.60$, więc netto płacimy **$W_{\text{ext}} = +0.516$** (i aż **`+1.489`** przy $r=0.50$)!
- Dla **$J_{\text{gap}} > 0$ (antyferromagnetyk)** kolejność jest odwrotna: włączenie oddaje pracę ($W_{\text{on}} < 0$), a rozpad w fazie hold przenosi część ciężaru ku górnej gałęzi energetycznej, więc zamknięcie cyklu wyciąga pracę mechaniczną $W_{\text{ext}} < 0$! Nawet gdy konserwatywnie wyrzucimy tę korzyść ($W_{\text{ext}} < 0 \mapsto 0$), mechanizm $+J_{\text{gap}}$ zachowuje ściśle dodatni bilans dla wszystkich $\tau_{\text{ramp}} \in [0, 1.0]$.

---

## 3. Audyt 2: Pułapka termodynamiczna — Local ME vs Global (Secular) Master Equation

Aby wykluczyć termodynamiczną patologię lokalnego równania Lindblada przy $[H_{\text{gap}}, \sigma_k^z] \neq 0$ i przy $J_{\text{gap}} \sim \omega_0$, porównano bezpośrednio trzy solvery dla $T=0$:
1. **Local ME** (standardowe lokalne + kolektywne operatory skoku),
2. **Global Unified / Partial-Secular ME** (`cluster_tol = 0.15`, dokładnie zachowuje rozszczepienia przerwy $4 J_{\text{gap}} \ge 0.20$ przy odtworzeniu Local ME dla $J_{\text{gap}} = 0$),
3. **Global Full-Secular ME** (`cluster_tol = 10^{-6}`, ścisłe rozdzielenie częstości Bohra, gwarantuje $\dot{Q}(t) \le 0$ punkt po punkcie).

Pełne wyniki: [audit2_me.json](results_r4/audit2_me.json).

### Bezpośrednie porównanie Local ME vs Global ME ($N=4$, $\tau_{\text{hold}}=6.0$, 5 realizacji)

| $r_{\text{leak}}$ | $J_{\text{gap}}$ | Local: $\Delta W_{\text{net,c}}$ | Local: $Q_{\text{tot}}$ ($Q_{\text{deph}}$) | Global Unified: $\Delta W_{\text{net,c}}$ | Global Full-Secular: $\Delta W_{\text{net,c}}$ | Global Sec: $Q_{\text{tot}}$ / $\max\dot{Q}_+$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.00`** | `0.05` | `-0.0036` | `-0.163` (`0.000`) | **`-0.1043`** | **`-0.1456`** | `-0.205` / `0.0` |
| | `0.10` | `+0.0118` | `-0.154` (`0.000`) | `+0.0142` | **`-0.0325`** | `-0.150` / `0.0` |
| | `0.25` | `+0.0671` | `-0.135` (`0.000`) | **`+0.0675`** | **`+0.0200`** | `-0.133` / `0.0` |
| | `0.50` | `+0.0738` | `-0.132` (`0.000`) | **`+0.0739`** | **`+0.0269`** | `-0.131` / `0.0` |
| | `1.00` | `+0.0748` | `-0.132` (`0.000`) | **`+0.0748`** | **`+0.0277`** | `-0.131` / `0.0` |
| **`0.10`** | `0.05` | `+0.0006` | `-0.374` (**`+0.031`**) | **`+0.3363`** | **`+0.3227`** | `-0.360` / `0.0` |
| | `0.10` | `+0.0149` | `-0.325` (**`+0.061`**) | **`+0.4384`** | **`+0.4221`** | `-0.298` / `0.0` |
| | `0.25` | `+0.0513` | `-0.182` (**`+0.156`**) | **`+0.4828`** | **`+0.4657`** | `-0.247` / `0.0` |
| | `0.50` | `+0.0558` | **`+0.032`** (**`+0.313`**) ❌ | **`+0.5627`** | **`+0.5456`** | `-0.188` / `0.0` |
| | `1.00` | `+0.0578` | **`+0.457`** (**`+0.627`**) ❌ | **`+0.7106`** | **`+0.6936`** | `-0.204` / `0.0` |
| **`0.50`** | `0.10` | `+0.0134` | `-0.854` (**`+0.167`**) | **`+1.0049`** | **`+0.9949`** | `-0.785` / `0.0` |
| | `0.25` | `+0.0158` | `-0.477` (**`+0.422`**) | **`+1.0356`** | **`+1.0253`** | `-0.633` / `0.0` |
| | `0.50` | `+0.0161` | **`+0.140`** (**`+0.846`**) ❌ | **`+1.3357`** | **`+1.3268`** | `-0.397` / `0.0` |
| | `1.00` | `+0.0165` | **`+1.372`** (**`+1.692`**) ❌ | **`+1.8280`** | **`+1.8208`** | `-0.519` / `0.0` |

### Diagnostyka dodatkowa i brutalnie szczery komentarz
1. **Local ME rzeczywiście łamie II zasadę termodynamiki (ale nie w stronę „pompowania zysku”, lecz w stronę sztucznego *niszczenia* DFS):** Ponieważ lokalne defazowanie $\sigma_k^z$ nie komutuje z $H_{\text{gap}}$, wstrzykuje ono niefizyczne ciepło $Q_{\text{deph}} > 0$ w układzie o temperaturze otoczenia $T=0$ (do `+1.692` przy $r=0.50, J=1.00$, gdzie całkowite $Q = +1.372 > 0$!). Wbrew obawie recenzenta, ten błąd **zaniżał** przewagę przerwy zamiast ją zawyżać: $\sigma_k^z$ miesza $\vert S\rangle \leftrightarrow \vert T_0\rangle$ w Local ME i powoduje sztuczny wyciek z podprzestrzeni DFS.
2. **Global ME daje ~10× większy zysk przy $r > 0$ — z jednym ważnym zastrzeżeniem fizycznym:** Po przejściu do bazy własnej $H_B + H_{\text{gap}}$, czyste defazowanie $\sigma_k^z$ rzutowane na podprzestrzeń zerowej częstości Bohra ($Q_{\text{deph}} \equiv 0$) **przestaje sprzęgać $\vert S\rangle$ z $\vert T_0\rangle$**, co podbija $\Delta W_{\text{net,cons}}$ aż do `+0.466..+0.483` ($r=0.10, J=0.25$) i `+1.025..+1.036` ($r=0.50, J=0.25$) — i wynik ten utrzymuje się również po dodaniu diagnostycznego kanału relaksacji w dół z kąpieli $z$ (`zrel_diag`: `+0.486` dla $r=0.10$, `+1.068` dla $r=0.50$, bo przejście $\vert T_0\rangle \to \vert S\rangle$ jest energetycznie w dół!). **Uczciwe zastrzeżenie recenzenta:** ten ogromny skok z `+0.05` do `+0.48` zakłada gładką gęstość spektralną szumu $S_z(\omega)$, która ma małą wagę na częstości przerwy $\omega = 4 J_{\text{gap}}$ (brak silnego szumu $1/f$ powyżej $4J_{\text{gap}}$).
3. **Dolna granica na $J_{\text{gap}}$ przy $r=0$:** W Global ME przy słabym $J_{\text{gap}} = 0.05$ przy $r=0.0$ następuje przegrzanie/utrata DFS przez nierespektowanie kolektywnej degeneracji przez rozstrojenia (`net_c = -0.104` / `-0.146`), a `Full-Secular` wymaga $J_{\text{gap}} \ge 0.25$, by pobić degenerację przy $r=0$.

---

## 4. Audyt 3: Realistyczne wady sprzętowe samej przerwy $H_{\text{gap}}$ (50 realizacji)

Dla $N=4$, $\tau_{\text{hold}}=6.0$, $J_{\text{gap}} = 0.25$ i **50 niezależnych losowych realizacji** odstrojeń $`\delta\omega_i \in [-3\%, +3\%]\omega_0`$ (`seed=4300`) zbadano anizotropię XXZ, rozrzut kalibracji wiązań $\delta J_{\text{gap}}$, przesłuch między dimerami $J_{\text{cross}}$ oraz test łączony (plus kontrolę `Global Unified` na 10 realizacjach przy $r=0.10$). Pełne dane: [audit3_imperfections.json](results_r4/audit3_imperfections.json).

![Audyt 3: Wady sprzętowe przerwy Heisenberga](r4_gap_imperfections.png)

### Tabela tolerancji sprzętowej (50 realizacji, $`\delta\omega \in \pm 3\%`$, $J_{\text{gap}} = 0.25$)

| Oś zaburzeń | Parametr | $r=0.00$: $W_{\text{hold}}$ / $\Delta W_{\text{net,c}}$ / $\sigma_{\text{red}}$ | $r=0.10$: $W_{\text{hold}}$ / $\Delta W_{\text{net,c}}$ / $\sigma_{\text{red}}$ | Global ME ($r=0.10, 10\text{ r.}$): $\Delta W_{\text{net,c}}$ / $\sigma_{\text{red}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Pasywny hold ($J=0$)** | — | `3.2495 ± 0.0515` (`0.000` / `1.00x`) | `2.3191 ± 0.0369` (`0.000` / `1.00x`) | `2.3090 ± 0.0348` (`0.000` / `1.00x`) |
| **XXZ Anizotropia** | $\Delta_{\text{gap}}=0.70$ | `3.2938` / `+0.0443` / `1.70x` | `2.3491` / `+0.0301` / `1.68x` | `+0.4618` / `1.76x` |
| | $\Delta_{\text{gap}}=0.85$ | `3.2941` / `+0.0446` / `1.70x` | `2.3495` / `+0.0304` / `1.68x` | — |
| | $\Delta_{\text{gap}}=1.00$ | `3.2941` / `+0.0446` / `1.70x` | `2.3495` / `+0.0304` / `1.68x` | `+0.4650` / `1.77x` |
| | $\Delta_{\text{gap}}=1.15$ | `3.2938` / `+0.0443` / `1.69x` | `2.3492` / `+0.0301` / `1.68x` | — |
| | $\Delta_{\text{gap}}=1.30$ | `3.2934` / `+0.0436` / `1.69x` | `2.3486` / `+0.0295` / `1.68x` | `+0.4618` / `1.76x` |
| **Kontrole graniczne** | **`pure_zz`** ❌ | `3.2458` / **`-0.0038`** / **`0.99x`** | `2.3144` / **`-0.0047`** / **`0.99x`** | **`-0.0057`** / **`0.99x`** |
| | `pure_xx` ($0.25$) | `3.2821` / `+0.0305` (`W_ext>0`) / `1.25x` | `2.3527` / `+0.0336` / `1.37x` | `+0.4258` / `1.30x` |
| | `pure_xx` ($0.50$) | `3.3411` / `+0.0724` (`W_ext=+0.019`) / `1.74x` | `2.4097` / `+0.0907` / `1.74x` | — |
| **Rozrzut na dimerach** | $`\delta J_{\text{gap}}=5\%`$ | `3.2940` / `+0.0445` / `1.69x` | `2.3494` / `+0.0304` / `1.68x` | — |
| | $`\delta J_{\text{gap}}=10\%`$ | `3.2938` / `+0.0443` / `1.69x` | `2.3493` / `+0.0302` / `1.68x` | — |
| **Przesłuch $\Delta=1.00$** | $J_{\text{cross}}/J=0.10$ | `3.2941` / `+0.0446` / `1.69x` | `2.3486` / `+0.0295` / `1.68x` | — |
| | $J_{\text{cross}}/J=0.20$ | `3.2939` / `+0.0444` / `1.69x` | `2.3452` / `+0.0261` / `1.68x` | `+0.4629` / `1.75x` |
| **Przesłuch $\Delta=0.85$** | $J_{\text{cross}}/J=0.20$ | `3.2952` / `+0.0457` / `1.69x` | `2.3444` / `+0.0253` / `1.69x` | — |
| **STRES ŁĄCZNY** | $`\Delta=0.85, 10\%, 20\%`$ | `3.2950` / **`+0.0454`** / `1.68x` | `2.3441` / **`+0.0251`** / `1.68x` | **`+0.4602`** / `1.83x` |

### Dlaczego kryterium $\Delta W_{\text{net}} > 0$ przetrwało, a kryterium $\sigma_{\text{red}} > 2\times$ nie pękło całkowicie?
1. **Całkowita klęska `pure_zz` (`-0.0047`, `0.99x`):** Operator $\sigma_0^z \sigma_1^z$ przypisuje **identyczną wartość własną $-1$** zarówno singletowi $\vert S\rangle = \frac{\vert01\rangle - \vert10\rangle}{\sqrt{2}}$, jak i trypletowi $\vert T_0\rangle = \frac{\vert01\rangle + \vert10\rangle}{\sqrt{2}}$. Jedynym powodem otwarcia przerwy $S \leftrightarrow T_0$ jest część wymienna XX+YY ($2 J_{xy}$), stąd cała rodzina XXZ ($\Delta_{\text{gap}} \in [0.70, 1.30]$) zachowuje przerwę $2 J_{\text{gap}}(1 + \Delta_{\text{gap}}) > 0$ tak długo, jak długo $\Delta_{\text{gap}}$ utrzymuje $\vert S\rangle$ poniżej $\vert T_0\rangle$ i $\vert T_\pm\rangle$. Uwaga też na `pure_xx`: ma mniejszą redukcję `1.25x–1.37x` przy tym samym $J$ i łamie $[H_{\text{gap}}, H_B] = 0$ ($W_{\text{ext}} = +0.0021$ dla $0.25$ i $+0.0192$ dla $0.50$ przy $r=0$).
2. **Dlaczego $\sigma_{\text{passive}}/\sigma_{\text{gap}} = 1.68\text{--}1.83\times < 2.0\times$ na bezstronnym ansamblu `seed=4300`?** Bezpośredni pomiar fazy ładowania wykazał, że rozstrojenia $`\delta\omega \in \pm 3\%`$ tworzą już na samym końcu ładowania rozrzut początkowy **$\sigma(W_{\text{end}}) = 0.02925$** (przy $r=0.0$). Pasywny `hold` powiększa ten rozrzut do `0.0515`, a przerwa $H_{\text{gap}}$ blokuje praktycznie cały dryf w fazie `hold` (`0.0304`), redukując *dodatkową* wariancję o ponad $`95\%`$, lecz całkowity stosunek jest ograniczony od góry przez $0.0515 / 0.0293 \approx 1.76\times$! Powyżej $2\times$ (`3.5x–8.7x` w Audycie 1) redukcja wchodzi dopiero dla silniejszych lub naprzemiennych odstrojeń międzydimerowych (`seed=3200`).

---

## 5. Audyt 4: Skalowanie $N = 2, 4, 6$ i porównanie topologii przerwy

Wykonano pełne, dokładne symulacje `mesolve` ($2^6 = 64$ stany dla $N=6$) na 20 losowych realizacjach $`\delta\omega \in \pm 3\%`$ (`seed=4400`), porównując 4 topologie pod równym ekstensywnym budżetem normy operatorowej $`\Vert H_{\text{gap}}\Vert_{\text{op}} = 1.5\,N\cdot 0.25`$ (odpowiadającym `dimers` przy $J_{\text{gap}}=0.25$) oraz przy stałym sprzężeniu na wiązanie $J_{\text{gap}} = 0.15$. Pełne dane: [audit4_scaling.json](results_r4/audit4_scaling.json).

![Audyt 4: Skalowanie N=2,4,6 i porównanie topologii](r4_scaling_topologies.png)

### Skalowanie $N = 2, 4, 6$ ($\Delta W_{\text{net,cons}} / N$ oraz $\sigma_{\text{pas}}/\sigma_{\text{gap}}$, 20 realizacji)

| $N$ | $r$ | Pasywny $\sigma_{\text{pas}}$ | **Dimery** (EQ: $J=0.25$) | **Łańcuch 1D** (EQ) | **Pierścień** (EQ) | **All-to-all** (EQ) | Stałe wiązanie $J=0.15$ ($r=0.10$: Dim / Ch / Ring / All) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2`** | `0.0` | `0.0346` | `+0.0080/N` (`1.45x`) | `+0.0080/N` (`1.45x`) | `+0.0080/N` (`1.45x`) | `+0.0080/N` (`1.45x`) | — |
| **`4`** | `0.0` | `0.0449` | **`+0.0128/N`** (`1.67x`) | `+0.0093/N` (`1.42x`) | `+0.0087/N` (`1.47x`) | `+0.0127/N` (`1.66x`) | — |
| **`6`** | `0.0` | `0.0656` | **`+0.0127/N`** (`1.89x`) | `+0.0089/N` (`1.44x`) | `+0.0076/N` (`1.54x`) | `+0.0077/N` (`1.53x`) | — |
| **`2`** | `0.1` | `0.0261` | `+0.0066/N` (`1.52x`) | `+0.0066/N` (`1.52x`) | `+0.0066/N` (`1.52x`) | `+0.0066/N` (`1.52x`) | `+0.0044 / +0.0044 / +0.0044 / +0.0044` |
| **`4`** | `0.1` | `0.0325` | **`+0.0092/N`** (`1.73x`) | **`-0.0090/N`** (`1.53x`) ❌ | **`-0.0149/N`** (`1.65x`) ❌ | `+0.0088/N` (`1.69x`) | `+0.0060 / -0.0117 / -0.0149 / +0.0060` |
| **`6`** | `0.1` | `0.0474` | **`+0.0096/N`** (`1.89x`) | **`-0.0191/N`** (`1.61x`) ❌ | **`-0.0300/N`** (`1.76x`) ❌ | `+0.0047/N` (`1.60x`) | `+0.0064 / -0.0183 / -0.0297 / +0.0047` |

*Kontrola `Global Unified ME` dla $`N=2, 4`$ przy $`r=0.10`$ (5 realizacji):*
- $N=2$: wszystkie topologie dają $\Delta W_{\text{net,cons}}/N = \mathbf{+0.1060}$;
- $N=4$: `dimers` = **`+0.1204/N`**, `chain` = `+0.1118/N`, `ring` = `+0.0931/N`, `all_to_all` = `+0.1225/N`.

### Wyjaśnienie fizyczne selekcji topologii
1. **Dlaczego `dimers` wygrywają skalowanie, a `chain` i `ring` kolapsują przy $r=0.10$ w Local ME?** Bateria naładowana w stanie ciemnym ma strukturę iloczynu singletów dimerowych $\vert S\rangle^{\otimes N/2}$ (`singlet_fid` $= 0.85 \to 0.73 \to 0.64$ dla $N=2,4,6$). Zarówno `dimers`, jak i `all_to_all` (przez $`\sum_{i<j}\vec{\sigma}_i\cdot\vec{\sigma}_j = \frac{1}{2}(\vec{S}_{\text{tot}}^2 - 3N)`$) zachowują $\vert S\rangle^{\otimes N/2}$ jako dokładny stan własny, lecz pod stałą normą na kubit siła wiązania w `all_to_all` maleje jak $`1/N`$, co obniża zysk dla $N=6$ prawie o połowę (`+0.0047/N` vs `+0.0096/N`). Z kolei `chain` i `ring` wprowadzają oddziaływania *między* sąsiednimi dimerami, które mieszają pary singletów z innymi stanami $`S_{\text{tot}}=0`$ o silniejszym lokalnym wycieku i odwracają $\Delta W_{\text{net,cons}}/N$ na ujemne (`-0.0191`, `-0.0300` dla $N=6$, co potwierdzono też w kontroli idealnego $\vert S\rangle^{\otimes N/2}$: `-0.0271`, `-0.0439`).

---

## 6. Podsumowanie końcowe: Warunki, w których twierdzenie jest niepodważalne

Aby teza o bezkosztowej energetycznie stabilizacji baterii DFS przerwą Heisenberga obroniła się przed każdym recenzentem *PRL / PRX Quantum*, musi zostać sformułowana pod następującymi, **ściśle zweryfikowanymi w Rundzie 4 warunkami**:

1. **Znak i okno amplitudy:** Przerwa musi być **antyferromagnetyczna** ($J_{\text{gap}} > 0$, w oknie $0.25 \le J_{\text{gap}} < \omega_0/4 = 0.50$ poniżej przecięcia poziomów $\vert S\rangle \leftrightarrow \vert gg\rangle$), nigdy ferromagnetyczna jak w surowym wyniku optymalizatora z Rundy 3.
2. **Spójność termodynamiczna (Global ME + $W_{\text{ext}} \le 0$):** Zysk netto $\Delta W_{\text{net,cons}} > 0$ jest w pełni realny przy dokładnym wliczeniu $W_{\text{ext}}$ (zarówno dla skoku, jak i gładkich ramp $\tau_{\text{ramp}} \le 1.0$) i dodatkowo rośnie w termodynamicznie spójnym Global Secular ME ($`\max \dot{Q}_+ = 0`$) pod warunkiem małego lokalnego defazowania przy częstości przerwy $`4 J_{\text{gap}}`$.
3. **Topologia i wymiana XX+YY:** Przerwa musi zawierać człon wymienny $\sigma_x\sigma_x + \sigma_y\sigma_y$ ($\Delta_{\text{gap}} \in [0.70, 1.30]$, czyste ZZ nie działa) oraz mieć **topologię sparowaną (dimery lub all-to-all)** dopasowaną do stanu singletowego, co gwarantuje ekstensywne skalowanie $\Delta W_{\text{net,cons}}/N > 0$ aż do $N=6$.
4. **Uczciwe ujęcie redukcji wariancji:** Przerwa eliminuje praktycznie całą *dodatkową* wariancję powstającą podczas przechowywania `hold`, dając `3.5x–8.7x` redukcję w najgorszym scenariuszu naprzemiennych odstrojeń oraz `1.68x–1.89x` na bezstronnym jednorodnym ansamblu zaburzeń (ograniczonym przez rozrzut samej fazy ładowania).
