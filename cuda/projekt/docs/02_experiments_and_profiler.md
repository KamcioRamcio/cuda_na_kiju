# 02 — Eksperymenty i profilowanie

> Cel pliku: zamienić działający kernel w **rzetelne, powtarzalne liczby** i wyjaśnić je
> profilerem. Najpierw plan pomiarów (co, dlaczego, jak porównywalnie), potem profilowanie
> na obu architekturach (`ncu` lokalnie / `nvprof` na VDI) z mapowaniem metryk.
>
> Wymaga: gotowego kernela z `01` (wszystkie warianty PASS). Teoria liczb — w `03`.

---

## 1. Zasady rzetelnego pomiaru (przeczytaj zanim cokolwiek zmierzysz)

Pomiar GPU jest bezwartościowy, jeśli warunki nie są kontrolowane. Reguły:

1. **Ten sam `N` dla wszystkich wariantów.** Inaczej porównujesz różne ilości pracy, nie
   różne organizacje. `N=3072` (uzasadnienie w `00`, sekcja 4).
2. **Rozgrzewka + uśrednianie.** Pierwsze uruchomienie obejmuje JIT/alokacje. Kod robi
   warmup i uśrednia po `iters` (domyślnie 30) — patrz `runKernel` w `01`.
3. **Stabilny zegar GPU.** GPU Boost zmienia częstotliwość → szum. Jeśli masz uprawnienia:
   ```bash
   sudo nvidia-smi -pm 1                 # tryb persystencji
   sudo nvidia-smi -lgc <min>,<max>      # zablokuj zegar rdzenia (np. -lgc 1700,1700)
   # po pomiarach: sudo nvidia-smi -rgc
   ```
   Bez uprawnień: rób 3 powtórzenia i raportuj średnią + rozrzut.
4. **GPU tylko do pomiaru.** Zamknij przeglądarkę/grę/inny proces CUDA. Sprawdź `nvidia-smi`.
5. **Pomiar przez `cudaEvent`** (zegar GPU), nie `clock()` hosta — niezależny od OS i kopii.
6. **≥3 powtórzenia całej matrycy.** Akceptuj wynik, gdy rozrzut < kilka %.

**Pułapka:** termiczny throttling przy długiej serii. Obserwuj `nvidia-smi -q | grep -i
temp` i zegary. Spadek zegara w trakcie = odrzuć serię.

---

## 2. Matryca eksperymentów

Liczba wyników `W = TM·TN`, bloki `BS∈{16,32}`.

| Grupa | `(TM×TN)` | `W` | Po co |
|---|---|---|---|
| baza | 1×1 | 1 | punkt odniesienia |
| reuse 1D | 1×2, 2×1 | 2 | reuse w jednym kierunku; A-reuse vs B-reuse |
| reuse 2D | 2×2 | 4 | reuse w obu kierunkach (najlepsze CGMA/W) |
| rozszerzenie | 1×4, 4×1, 2×4, 4×2, 4×4 | 4–16 | pełna krzywa, znalezienie optimum i spadku |

Dla każdego wiersza: `BS=16` i `BS=32`. Pełna matryca = `9 konfiguracji × 2 BS = 18` przebiegów.

### 2.1 Uruchomienie całej matrycy

```bash
cd projekt/src
make local
./run_experiments.sh 3072 30 0 | tee wyniki_local.csv     # lokalnie (dev 0)
# na VDI:
make vdi
./run_experiments.sh 3072 30 0 | tee wyniki_vdi.csv
```

Plik CSV ma kolumny:
`device,N,BS,TM,TN,W,shared_bytes,ms,gflops,eff_GBps,cgma,verify`.

**Do sprawozdania:** oba CSV jako artefakty + tabele/wykresy z nich (sekcja 6).

### 2.2 Dobór `N` (kontrola nasycenia)

```bash
./mm -n=3072 -bs=32 -tm=1 -tn=1        # odczytaj "Czas/uruchomienie"
```
- Czas < ~5 ms → karta niedociążona, szum dominuje → zwiększ: `N=4096` lub `6144`
  (oba podzielne przez 128, więc działają dla wszystkich wariantów).
- Czas 10–100 ms → idealnie.

**Interpretacja:** chcemy, by każdy z 20 SM (GTX 1080) dostał dużo bloków, aby fazy
rozbiegu/wybiegu były pomijalne i mierzyć wydajność ustaloną, a nie narzut uruchomienia.

---

## 3. Co mierzymy i dlaczego (metryki pochodne)

| Metryka | Wzór | Co mówi |
|---|---|---|
| Czas `ms` | `cudaEvent`, uśredniony | surowy wynik |
| GFLOP/s | `2·N³ / (ms·1e6)` | przepustowość obliczeń (główna oś wykresów) |
| Efekt. pasmo | `(N³·(1/BM+1/BN)+N²)·4 / czas` | ile realnie ruszasz z PG (model) |
| CGMA teoret. | `2/(1/BM+1/BN)` | reuse: FLOP na słowo z PG |
| occupancy | z profilera | czy zasoby (rej./PW) nie dławią równoległości |

**Dlaczego GFLOP/s, nie czas:** liczba operacji `2·N³` jest stała dla wszystkich wariantów
(ten sam wynik C), więc GFLOP/s = uczciwa, znormalizowana oś. Czas pokazuj jako dane surowe.

---

## 4. Profilowanie — dwie architektury, dwa narzędzia

> **Kluczowa pułapka całego projektu:** `nvprof` **nie działa na Ampere (CC 8.6)** — czyli
> NIE na Twojej lokalnej RTX 3070 Ti. Lokalnie używasz `ncu`/`nsys`. `nvprof` użyjesz
> **na VDI** (GTX 1080, CC 6.1). Nazwy metryk są różne — mapowanie w sekcji 4.3.

### 4.1 Lokalnie (RTX 3070 Ti, CC 8.6) — Nsight Compute `ncu`

Profiluj **jedno** uruchomienie kernela (ustaw `-iters=1`), bo `ncu` serializuje i powtarza
kernel sam. Profiluj reprezentatywne warianty: `W∈{1,2,4}` × `BS∈{16,32}`.

```bash
# zestaw kluczowych sekcji (occupancy, pamięć, instrukcje):
ncu --set full -o rep_bs32_w1 ./mm -n=3072 -bs=32 -tm=1 -tn=1 -iters=1
ncu --set full -o rep_bs32_w4 ./mm -n=3072 -bs=32 -tm=2 -tn=2 -iters=1

# albo tylko wybrane metryki, szybciej:
ncu --metrics \
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__time_duration.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum,\
dram__bytes_read.sum,dram__bytes_write.sum \
./mm -n=3072 -bs=32 -tm=2 -tn=2 -iters=1
```

Otwórz `.ncu-rep` w GUI (`ncu-ui`) — sekcje „Occupancy”, „Memory Workload Analysis”,
„Compute Workload Analysis” dają gotowe wykresy do sprawozdania.

### 4.2 Na VDI (GTX 1080, CC 6.1) — `nvprof`

To są metryki wymagane wprost w `pr_requirements.md` / `VDI_config.md`:

```bash
nvprof --csv --log-file prof_bs32_w1.csv \
  --metrics achieved_occupancy,ipc,\
gld_transactions,gst_transactions,\
shared_load_transactions,shared_store_transactions,\
shared_load_transactions_per_request,\
gld_throughput,gst_throughput,\
dram_read_throughput,dram_write_throughput,\
dram_read_bytes,dram_write_bytes \
  ./mm -n=3072 -bs=32 -tm=1 -tn=1 -iters=1

# zwykły profil czasowy (timeline):
nvprof ./mm -n=3072 -bs=32 -tm=2 -tn=2 -iters=1
```

Powtórz dla `W∈{1,2,4}` × `BS∈{16,32}`. **To z tych liczb liczysz intensywność
arytmetyczną i potwierdzasz spadek occupancy** w sprawozdaniu.

### 4.3 Mapowanie metryk `nvprof` (CC 6.1) ↔ `ncu` (CC 8.6)

| Co chcesz wiedzieć | `nvprof` (VDI) | `ncu` (lokalnie) |
|---|---|---|
| Zajętość osiągnięta | `achieved_occupancy` | `sm__warps_active.avg.pct_of_peak_sustained_active` |
| Zajętość teoretyczna | `occupancy` (Visual Prof.) | sekcja „Occupancy” → Theoretical |
| Transakcje load global | `gld_transactions` | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` |
| Transakcje store global | `gst_transactions` | `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum` |
| Bajty DRAM odczyt | `dram_read_bytes` | `dram__bytes_read.sum` |
| Bajty DRAM zapis | `dram_write_bytes` | `dram__bytes_write.sum` |
| Konflikty banków PW | (brak wprost) | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` |
| Transakcje load shared | `shared_load_transactions` | `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` |
| Efektywność coalescingu | `gld_efficiency` | sekcja „Memory” → sectors/request |
| IPC | `ipc` | `sm__inst_executed.avg.per_cycle_active` |
| Przepustowość obl. | (z timeline) | `sm__throughput.avg.pct_of_peak_sustained_elapsed` |

**Pułapka:** nazwy `ncu` są długie i wersjonowane; jeśli któraś nie istnieje w Twojej
wersji, użyj `ncu --query-metrics | grep <fragment>`. Konfliktów banków `nvprof` na CC 6.1
wprost nie pokaże — wnioskujesz je z `shared_load_transactions_per_request` (>1 = konflikt).

---

## 5. Co którą metryką tłumaczysz (interpretacja)

| Zjawisko na krzywej GFLOP/s | Metryka która to potwierdza | Mechanizm |
|---|---|---|
| Wzrost przy `W` 1→2→4 | spadek `gld_transactions`/`dram_read_bytes`, wzrost CGMA | mniej redundantnych pobrań z PG |
| Plateau | `sm__throughput` blisko szczytu, occupancy jeszcze OK | limit obliczeń, nie pamięci |
| Spadek przy dużym `W` | spadek `achieved_occupancy`, spill (local mem) | za dużo rej./PW → mniej bloków/SM |
| `1×2` ≠ `2×1` | różnice `gld_efficiency`/transakcji | inny układ dostępu (C kolumnowo) |
| Wolniej mimo wysokiego CGMA | wzrost `shared_*_per_request` (konflikty banków) | serializacja dostępu do PW |

**Najważniejsze do sprawozdania:** połącz **każdy** charakterystyczny punkt krzywej z
**konkretną liczbą** z profilera. „GFLOP/s spadł, bo achieved_occupancy spadło z X% do Y%
przy wzroście rejestrów/wątek z R1 do R2” — to jest wymagana jakość wyjaśnienia.

---

## 6. Szablony tabel i wykresów do sprawozdania

### 6.1 Tabela główna (osobno dla `BS=16` i `BS=32`)

| `TM×TN` | `W` | PW/blok [B] | rej./wątek | czas [ms] | GFLOP/s | CGMA teor. | occupancy | gld_trans |
|---|---|---|---|---|---|---|---|---|
| 1×1 | 1 | | | | | `BS` | | |
| 1×2 | 2 | | | | | `4/3·BS` | | |
| 2×1 | 2 | | | | | `4/3·BS` | | |
| 2×2 | 4 | | | | | `2·BS` | | |
| 2×4 | 8 | | | | | … | | |
| 4×4 | 16 | | | | | `4·BS` | | |

(rej./wątek z `ncu`/`nvcc --ptxas-options=-v`; occupancy i gld_trans z profilera.)

### 6.2 Wykresy (minimum)

1. **GFLOP/s vs `W`** — dwie krzywe (`BS=16`, `BS=32`) na jednym wykresie. Główny wynik.
2. **achieved_occupancy vs `W`** — pokazuje, dlaczego krzywa GFLOP/s opada.
3. **gld_transactions (lub dram_read_bytes) vs `W`** — pokazuje malejącą redundancję pobrań.
4. (opcjonalnie) **CGMA teoret. vs zmierzona intensywność arytmetyczna** (FLOP/DRAM bajt).

Szybki wykres z CSV (Python/pandas+matplotlib) — przykład:
```python
import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv("wyniki_vdi.csv")
for bs in (16, 32):
    d = df[df.BS == bs].sort_values("W")
    plt.plot(d.W, d.gflops, marker="o", label=f"BS={bs}")
plt.xlabel("wyniki/wątek W"); plt.ylabel("GFLOP/s"); plt.legend(); plt.grid(True)
plt.savefig("gflops_vs_W.png", dpi=150)
```

---

## 7. Lista kontrolna etapu pomiarowo-profilerowego

- [ ] zegary stabilne / 3 powtórzenia z małym rozrzutem
- [ ] `wyniki_local.csv` (RTX 3070 Ti) i `wyniki_vdi.csv` (GTX 1080) zebrane
- [ ] czas kernela > ~5 ms (inaczej zwiększone `N`)
- [ ] `ncu` dla `W∈{1,2,4}`×`BS∈{16,32}` (lokalnie) — raporty zapisane
- [ ] `nvprof --csv` dla tych samych konfiguracji (VDI) — metryki z 4.2 zapisane
- [ ] tabele 6.1 wypełnione liczbami z profilera
- [ ] wykresy 6.2 wygenerowane
- [ ] każdy punkt krzywej GFLOP/s ma wyjaśnienie metryką (sekcja 5)

Gdy gotowe → `03_report_guide.md` (jak to wszystko opisać i policzyć teorię).
