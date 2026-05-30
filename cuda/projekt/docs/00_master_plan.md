# 00 — Master Plan projektu: Mnożenie macierzy na GPU (wzrost pracy na wątek)

> Przedmiot: Programowanie Równoległe (PR), lato 2026.
> Temat: zbadanie, czy zwiększenie liczby wyników obliczanych przez pojedynczy wątek
> (thread coarsening / register tiling) zwiększa efektywność mnożenia macierzy w CUDA.

Ten plik jest **mapą całego projektu**. Pozostałe pliki:

- `01_implementation_guide.md` — jak zmieniać kod, krok po kroku.
- `02_experiments_and_profiler.md` — co i jak mierzyć, jak profilować, jak interpretować.
- `03_report_guide.md` — co dokładnie napisać w sprawozdaniu.
- `04_multi_gpu_notes.md` — analiza środowiska 2-GPU (i dlaczego multi-GPU nie jest wymagane).
- `../src/` — gotowy, kompilowalny kod (kernel + weryfikacja + Makefile + skrypt).

---

## 1. Cel projektu w jednym zdaniu

Wziąć referencyjny, kafelkowany (tiled) kernel mnożenia macierzy z przykładów NVIDIA,
zmodyfikować go tak, aby **jeden wątek liczył więcej niż jeden element wyniku**, i
**zmierzyć oraz wyjaśnić** (teoria + profiler), jak liczba wyników na wątek wpływa na
prędkość obliczeń dla bloków `16×16` i `32×32`.

**Hipoteza projektu (z `pr_requirements.md`):** więcej wyników na wątek → ten sam fragment
wiersza A lub kolumny B jest wykorzystywany wielokrotnie → mniej pobrań z pamięci →
wyższe CGMA → potencjalnie szybsze obliczenia. Ale: rośnie zużycie rejestrów i pamięci
współdzielonej → spada zajętość (occupancy). Projekt ma znaleźć i wytłumaczyć ten kompromis.

---

## 2. Najważniejsze ustalenia środowiskowe (wpływają na WSZYSTKO)

| | **Maszyna lokalna (Twoja, Omarchy/Arch)** | **Maszyna docelowa (VDI / lab przez polluks→gpu)** |
|---|---|---|
| GPU | **GeForce RTX 3070 Ti** (GA104) | **2× GeForce GTX 1080** (GP104) |
| Architektura | Ampere | Pascal |
| Compute Capability | **8.6** | **6.1** |
| Sterownik | 595.71.05 (open kernel module) | — (CUDA Driver 12.2) |
| CUDA Toolkit | **brak `nvcc` — trzeba doinstalować** (`pacman -S cuda`) | 12.5 (zainstalowane) |
| Profiler | **Nsight Compute (`ncu`) + Nsight Systems (`nsys`)** | **`nvprof`** (oraz Visual Profiler) |
| SM | 48 | 20 |
| Max wątków/SM | 1536 | 2048 |
| Max bloków/SM | 16 | 32 |
| Pamięć współdz./blok | do 48 KB statycznie (do 100 KB opt-in) | **49152 B** |
| Pamięć współdz./SM | 100 KB (z 128 KB L1+shared) | **98304 B** |
| Rejestry/SM | 65536 | 65536 |
| Pamięć globalna | 8 GB GDDR6X (~608 GB/s) | 8 GB GDDR5X (~320 GB/s) |
| Szczyt FP32 | ~21,7 TFLOP/s | ~8,9 TFLOP/s |

**Trzy konsekwencje, o których nie wolno zapomnieć:**

1. **`nvprof` NIE działa na Ampere (CC 8.6).** Lokalnie profilujesz wyłącznie przez
   `ncu`/`nsys`. Nazwy metryk są INNE niż w `VDI_config.md`. Mapowanie nazw
   `nvprof ↔ ncu` jest w `02_experiments_and_profiler.md`.
2. **Wszystkie obliczenia teoretyczne** (limity pamięci współdzielonej, occupancy,
   CGMA, „ile wyników może policzyć wątek”) **rób dla karty docelowej GTX 1080 / CC 6.1**,
   bo to ona jest podstawą wymagań i tam padają finalne wyniki do sprawozdania.
3. **Karta lokalna ≠ docelowa.** Lokalnie tworzysz i odpluskwiasz kod oraz uczysz się
   profilowania; **liczby do sprawozdania zbierasz na GTX 1080.** Trendy będą podobne,
   ale wartości bezwzględne (czasy, occupancy) będą się różnić — i trzeba to napisać.

---

## 3. Mapowanie: wymaganie projektu → teoria z wykładów → konsekwencja w kodzie/eksperymencie

| Wymaganie z `pr_requirements.md` | Pojęcie z wykładu | Konsekwencja praktyczna |
|---|---|---|
| „każdy wątek oblicza co najmniej jeden wynik” → zbadać 2, 4, … wyników/wątek | Wzrost ilości pracy na wątek (wykład 2, „Wersja 5: 1wątek/Nwyników”) | Mikro-kafelek `TM×TN` w rejestrach; parametry kernela `TM`, `TN` |
| „minimalna liczba transakcji z pamięcią” | Łączenie dostępów (coalescing), transakcje 32/128 B | Ładowanie A i B do PW przez sąsiednie wątki (po `tx`) — patrz `01` |
| „maksymalna krotność użycia raz pobranych danych” | Pamięć współdzielona, CGMA, intensywność arytmetyczna | Trzymanie wczytanych fragmentów A/B w rejestrach i użycie ich `TN`/`TM` razy |
| „wielkość przesyłanych danych zależna od liczby wyników/wątek” | Model `2BS²/3BS²/4BS²` słów na krok | Wolumen PW = `(TM+TN)·BS²` słów — wyprowadzenie w `03` |
| „ile wyników może policzyć wątek dla 32×32 i 16×16” | Limit pamięci współdzielonej `49152/4/BS²` | Teoretyczne maksima: 36 (32×32), 576 (16×16) — sekcja 5 tu i w `03` |
| „dane zapewniające obciążenie karty przez cały czas” | Zajętość (occupancy), zrównoważenie SM | Dobór `N` nasycającego 20 SM — sekcja 4 tu i w `02` |
| „jednakowa wielkość danych dla różnej liczby wyników” | L2 (2 MB), porównywalność warunków | Stałe `N` dla wszystkich wariantów (ten sam zestaw danych) |
| „niejednorodność danych w teście poprawności” | Wykrywanie błędów organizacji dostępu | Dane zależne od indeksów, ze znakiem (`initMatrices` w kodzie) |
| „spadek zajętości przy dużym zużyciu PW” | Zasoby SM jako limit liczby bloków | Tabela occupancy vs `W` — `02`/`03` |
| część teoretyczna: rysunki dostępu do PG i PW + linie kodu | Coalescing, banki pamięci współdzielonej | Rysunki R1–R5 (lista w `03`), odniesienia do linii kernela |
| obliczenie CGMA + intensywności arytmetycznej z profilera | CGMA, FLOP/bajt, DRAM bytes | Wzory w `03`, metryki `dram_read_bytes`/`ncu` w `02` |

---

## 4. Wielkość instancji (dlaczego `N = 3072`)

Wymaganie: dane mają „obciążyć kartę przez cały czas obliczeń” i być **takie same**
dla wszystkich wariantów (porównywalność, ten sam ślad w L2).

Rozumowanie dla GTX 1080 (do uzasadnienia w sprawozdaniu):

- 20 SM, każdy może utrzymać do 2048 wątków → do **40 960 wątków rezydentnych**.
- Dla wariantu bazowego (1 wynik/wątek) potrzeba co najmniej tylu **wyników w locie**,
  najlepiej wielokrotności, by kolejka bloków nie wyczerpywała się przedwcześnie.
- `pr_requirements.md` wprost: 40 bloków × 1024 wątki = „co najmniej 256×160 wyników”.
  Aby przy 4 wynikach/wątek nadal nasycić kartę, tablica wynikowa musi być
  **wielokrotnie większa** niż ten minimalny próg.
- `N = 3072` daje `N² ≈ 9,4 mln` elementów C — ok. 230× więcej niż próg nasycenia,
  więc każdy z 20 SM dostaje setki bloków → karta jest obciążona przez cały czas,
  a fazy „rozbiegu/wybiegu” (mała równoległość na początku/końcu) są pomijalne.
- `3072 = 2¹⁰·3 = 1024·3`. Jest podzielne przez `16, 32, 64, 128` → pasuje do
  **wszystkich** kombinacji `BS∈{16,32}`, `TM,TN∈{1,2,4}` (największy kafelek bloku to
  `128×128`, a `3072/128 = 24`). To upraszcza kod (brak warunków brzegowych).
- Pamięć: 3 macierze `3072² · 4 B ≈ 113 MB` → mieszczą się w 8 GB obu kart.

> **Założenie (jawne):** jeśli na GTX 1080 `N=3072` okaże się zbyt krótkie (czas
> kernela < ~5 ms, duży szum), zwiększ do `N=4096` lub `6144` (oba podzielne przez 128).
> Najpierw zmierz czas — patrz `02`, sekcja „dobór N”.

---

## 5. Warianty do zaimplementowania i zbadania

Mikro-kafelek na wątek `TM×TN`, liczba wyników `W = TM·TN`. Bloki `BS×BS`, `BS∈{16,32}`.

**Zestaw obowiązkowy (rdzeń sprawozdania):**

| `W` | `(TM×TN)` | Sens |
|---|---|---|
| 1 | 1×1 | wariant bazowy (referencja) |
| 2 | 1×2 oraz 2×1 | reuse w jednym kierunku; porównanie „A-reuse” vs „B-reuse” |
| 4 | 2×2 | reuse w obu kierunkach (najlepsze CGMA/W) |

**Zestaw rozszerzony (dla wyższej oceny / pełniejszej krzywej):** `1×4`, `4×1`, `2×4`, `4×2`, `4×4`.

Dla obu rozmiarów bloku → co najmniej `3 warianty × 2 BS = 6` przebiegów obowiązkowych,
docelowo `9 × 2 = 18` przebiegów. Skrypt `run_experiments.sh` robi pełną matrycę.

**Teoretyczne maksimum wyników/wątek (limit pamięci współdzielonej 49152 B, słowo 4 B):**

- liczba kafelków danych `BS×BS` mieszczących się w PW = `49152 / 4 / BS²`,
- `BS=32`: `49152/4/1024 = 12` kafelków → po 6 z A i B → **36 wyników/wątek (6×6)**,
- `BS=16`: `49152/4/256 = 48` kafelków → po 24 z A i B → **576 wyników/wątek (24×24)**,
- ale przy takim zużyciu PW na SM zmieści się ~1 blok → **drastyczny spadek occupancy**.
  To jest pointa: istnieje optimum pośrednie, nie skrajne. (Liczbowo w `03`.)

---

## 6. Architektura pracy — etapy i warunki przejścia

Każdy etap ma: **cel → zmiany w kodzie → test poprawności → pomiar → artefakt →
warunek przejścia**. Szczegóły wykonawcze w `01` i `02`.

| Etap | Cel | Artefakt | Warunek przejścia (gate) |
|---|---|---|---|
| E0. Środowisko lokalne | zainstalować CUDA, ustalić parametry karty | log `deviceQuery`/`nvidia-smi`, `00`/`01` uzupełnione | `nvcc` kompiluje, kernel `W=1` daje PASS |
| E1. Baza referencyjna | działający tiled MM, poprawność na niejednorodnych danych | `mm` (`W=1`), wynik PASS dla `N=512 -check` | PASS + sensowny GFLOP/s |
| E2. Coarsening `TM×TN` | kernel parametryczny, warianty `W=2,4` | te same binarki, PASS dla każdego `W` | każdy wariant PASS przy `N=512 -check` |
| E3. Pomiary 1 GPU (lokalnie) | krzywa GFLOP/s vs `W` dla `BS=16/32` | `wyniki_local.csv` + wykres | trend powtarzalny (≥3 powtórzenia) |
| E4. Profilowanie (lokalnie, `ncu`) | occupancy, transakcje PG/PW, banki | raporty `.ncu-rep`, tabela metryk | metryki tłumaczą kształt krzywej |
| E5. Przeniesienie na VDI | kompilacja `sm_61`, te same eksperymenty | `wyniki_vdi.csv`, logi `nvprof` | PASS + dane do sprawozdania |
| E6. Profil na VDI (`nvprof`) | metryki CC 6.1 (achieved_occupancy, gld/shared transactions, dram bytes) | pliki `nvprof --csv`/`.prof` | komplet metryk z `pr_requirements` |
| E7. Sprawozdanie | teoria + rysunki + tabele + interpretacja | PDF/DOCX wg `03` | wszystkie sekcje wymagane obecne |

---

## 7. Decyzje architektoniczne (i ich uzasadnienie)

1. **Jeden parametryczny kernel `gemmCoarse<BS,TM,TN>` zamiast kilku osobnych.**
   Powód: identyczna logika dostępu do pamięci dla wszystkich wariantów → uczciwe
   porównanie (różni się tylko ilość pracy/wątek), mniej miejsca na błędy.
2. **`BK = BS` (głębokość kroku = bok bloku).** Powód: dokładnie odtwarza model z
   `pr_requirements` (`(TM+TN)·BS²` słów na krok) i utrzymuje proste, łączone ładowania.
3. **Reuse przez rejestry, nie przez podwójne odczyty z PW.** Każdy wątek wczytuje
   fragment A do `TM` rejestrów i fragment B do `TN` rejestrów, po czym robi `TM·TN`
   operacji MAD. To realizuje wymóg „krotność użycia raz pobranych danych”.
4. **Niejednorodne dane + weryfikacja wyrywkowa (`spot-check`) domyślnie, pełna (`-check`)
   na żądanie.** Powód: pełna referencja CPU dla `N=3072` trwa minuty; spot-check 512
   losowych elementów (każdy = pełny iloczyn skalarny na CPU) wykrywa błędy indeksowania
   przy znikomym koszcie. Pełną referencję uruchamiasz raz przy małym `N`.
5. **Pomiar przez `cudaEvent` z rozgrzewką i uśrednianiem po `iters`.** Powód: zegar GPU,
   niezależny od OS; rozgrzewka eliminuje koszt pierwszego uruchomienia (JIT, alokacje).
6. **Single-GPU.** Multi-GPU nie jest wymagane (patrz `04`); wymuszanie go dodałoby
   złożoność bez wartości dla tezy projektu.

---

## 8. Checklista wykonania (odhacz w trakcie)

**Środowisko**
- [ ] `sudo pacman -S cuda` (lokalnie); `nvcc --version` działa
- [ ] `nvidia-smi` pokazuje RTX 3070 Ti; zapisz log
- [ ] zbuduj i uruchom `deviceQuery` (z CUDA samples) — zapisz pełny log lokalnej karty
- [ ] dostęp do VDI sprawdzony (`ssh polluks` → `ssh gpu`), `nvprof` obecny

**Kod i poprawność**
- [ ] `make local` kompiluje bez ostrzeżeń
- [ ] `./mm -n=512 -bs=32 -tm=1 -tn=1 -check` → PASS
- [ ] `./mm -n=512 -bs=16 -tm=2 -tn=2 -check` → PASS
- [ ] każdy wariant z matrycy → PASS (spot-check) przy `N=3072`

**Pomiary (lokalnie, potem VDI)**
- [ ] `./run_experiments.sh 3072 30 0 > wyniki_local.csv`
- [ ] sprawdź, że czas kernela > ~5 ms (jeśli nie — zwiększ `N`)
- [ ] powtórz 3× → odchylenie < kilka %
- [ ] to samo na VDI: `make vdi` → `wyniki_vdi.csv`

**Profiler**
- [ ] lokalnie: `ncu` dla `W∈{1,2,4}`, `BS∈{16,32}` (metryki z `02`)
- [ ] VDI: `nvprof --metrics achieved_occupancy,ipc,gld_transactions,shared_load_transactions,...`
- [ ] zapisz wszystkie raporty (artefakty do sprawozdania)

**Sprawozdanie (wg `03`)**
- [ ] część teoretyczna + rysunki dostępu do PG/PW z odniesieniem do linii kodu
- [ ] CGMA teoretyczne dla każdego wariantu
- [ ] intensywność arytmetyczna z pomiarów profilera (FLOP / DRAM bytes)
- [ ] tabele i wykresy GFLOP/s vs `W` (dla `BS=16` i `32`)
- [ ] uzasadnienie wielkości instancji i konfiguracji uruchomień
- [ ] potwierdzenie przyczyn (occupancy, transakcje, banki) z profilera

---

## 9. Ryzyka i jak je ograniczyć

| Ryzyko | Skutek | Środek zaradczy |
|---|---|---|
| Mylenie metryk `nvprof` (CC 6.1) z `ncu` (CC 8.6) | błędne wnioski | tabela mapowania w `02`; liczby do raportu z VDI |
| GPU Boost / zmienny zegar | szum w czasach | `nvidia-smi -lgc`, rozgrzewka, uśrednianie, 3 powtórzenia |
| Za małe `N` | karta niedociążona, mylące trendy | zmierz czas; `N≥3072`, w razie potrzeby 4096/6144 |
| Jednorodne dane (A=1,B=0.01 jak w bazie) | test nie wykryje błędów indeksów | niejednorodne dane (już w kodzie) |
| Za duże `W` | spadek occupancy, wolniej | to oczekiwany wynik — pokaż go, nie „napraw” |
| Brak `cudaDeviceReset()` | niekompletny ślad w profilerze | jest w kodzie na końcu `main` |
| Termin | ocena ndst | start od E0 teraz; E1–E2 dają już PASS-owalny minimal |

---

## 10. Kolejność czytania pozostałych plików

1. `01_implementation_guide.md` — zacznij tu po instalacji CUDA.
2. `02_experiments_and_profiler.md` — gdy masz działający kernel.
3. `03_report_guide.md` — gdy masz wyniki i profile.
4. `04_multi_gpu_notes.md` — przeczytaj raz, by świadomie uzasadnić single-GPU.
