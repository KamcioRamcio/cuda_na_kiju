# 01 — Przewodnik implementacji (krok po kroku)

> Cel pliku: doprowadzić Cię od pustego środowiska do **działającego, poprawnego,
> parametrycznego kernela** mnożenia macierzy z konfigurowalną liczbą wyników na wątek.
> Każdy krok ma: **co robisz → dlaczego → jak sprawdzasz → co zachować do sprawozdania**.
>
> Zakłada się, że czytasz po `00_master_plan.md`. Pomiary i profiler są w `02`, teoria w `03`.

Legenda sekcji w tym pliku:

- **Pułapki** — typowe błędy, które dają zły wynik lub mylące pomiary.
- **Weryfikacja** — jak udowodnić, że krok się udał (a nie „wygląda na to, że działa”).
- **Do sprawozdania** — co z tego kroku przepisać/zrzucić do dokumentacji.
- **Interpretacja** — jak rozumieć to, co zobaczysz.

---

## ETAP 0 — Audyt i konfiguracja środowiska lokalnego

Cel: ustalić **dokładnie** z jaką kartą, sterownikiem, toolkitem i profilerem pracujesz,
zanim cokolwiek zmierzysz. Bez tego liczby z profilera są nieinterpretowalne.

### 0.1 Co już wiemy (ustalone wcześniej, do potwierdzenia)

| Parametr | Wartość lokalna (do potwierdzenia komendą) |
|---|---|
| GPU | GeForce RTX 3070 Ti (GA104, Ampere) |
| Compute Capability | 8.6 |
| Sterownik | 595.71.05 |
| Toolkit CUDA | **brak `nvcc` — do instalacji** |
| Profiler | Nsight Compute `ncu`, Nsight Systems `nsys` (nie `nvprof`!) |

> **Założenie (jawne):** powyższe wynika z `lspci`/`/proc/driver/nvidia/version` na Twojej
> maszynie. Komendy poniżej służą do **potwierdzenia** i uzupełnienia brakujących liczb
> (rozmiar PW na blok/SM, liczba rejestrów) bezpośrednio od sterownika, a nie z pamięci.

### 0.2 Instalacja CUDA Toolkit (Arch / Omarchy)

```bash
sudo pacman -S cuda            # instaluje nvcc do /opt/cuda/bin
# dodaj do PATH (jednorazowo w ~/.zshrc lub ~/.bashrc):
export PATH=/opt/cuda/bin:$PATH
export LD_LIBRARY_PATH=/opt/cuda/lib64:$LD_LIBRARY_PATH
```

**Dlaczego:** `nvcc` to kompilator urządzenia; bez niego nie zbudujesz kernela. Pakiet
`cuda` na Archu zawiera też `ncu`/`nsys` (Nsight). Sterownik masz już zainstalowany (stąd
działa `nvidia-smi`), więc instalujesz **tylko toolkit**, nie sterownik.

**Pułapki:**
- Wersja toolkitu musi być zgodna ze sterownikiem. Sterownik 595.x jest nowy → zwykle
  obsłuży toolkit z repo Archa. Jeśli `nvcc` zgłosi „unsupported GNU version” (zbyt nowy
  `gcc`), zainstaluj zgodny kompilator hosta i wskaż go: `nvcc -ccbin gcc-13 ...`.
- Po instalacji **otwórz nową powłokę** albo `source ~/.zshrc`, inaczej `PATH` się nie odświeży.

**Weryfikacja:**
```bash
nvcc --version          # musi wypisać "Cuda compilation tools, release XX.Y"
which ncu nsys          # ścieżki do profilerów
```

### 0.3 Potwierdzenie parametrów karty

```bash
nvidia-smi                              # nazwa karty, sterownik, pamięć, temperatura
nvidia-smi -q | grep -i -A3 "Clocks"    # zegary (ważne dla stabilności pomiarów)
```

Zbuduj `deviceQuery` z CUDA samples (najtwardsze źródło prawdy o limitach SM):
```bash
git clone https://github.com/NVIDIA/cuda-samples.git
cd cuda-samples/Samples/1_Utilities/deviceQuery
make
./deviceQuery | tee ~/deviceQuery_local.log
```

Z logu wynotuj i wpisz do tabeli w sprawozdaniu (dla **lokalnej** karty):
`Total amount of shared memory per block`, `... per multiprocessor`,
`Total number of registers available per block`, `Maximum number of threads per
multiprocessor`, `Multiprocessor count`, `Warp size`.

**Dlaczego:** te liczby wchodzą wprost do obliczeń occupancy i limitu „ile wyników/wątek”
(`03`). Nie zgaduj ich — odczytaj.

**Do sprawozdania:** pełny log `deviceQuery` (załącznik) + tabela porównawcza
lokalna (CC 8.6) vs docelowa (CC 6.1). Tabela docelowa — z `VDI_config.md`.

**Pułapka (kluczowa):** to NIE jest karta docelowa. Liczby lokalne służą do nauki i
odpluskwiania. **Finalne wartości do sprawozdania pochodzą z GTX 1080 (CC 6.1).** Patrz `00`, sekcja 2.

### 0.4 Dostęp do maszyny docelowej (VDI)

```bash
ssh polluks         # brama
ssh gpu             # węzeł z 2× GTX 1080
nvidia-smi          # potwierdź 2× GTX 1080, sterownik, CUDA
which nvprof nvcc   # nvprof MUSI być (CC 6.1 go wspiera)
```

**Do sprawozdania:** log `nvidia-smi` i `nvprof --version` z VDI. To dowód, gdzie padły wyniki.

---

## ETAP 1 — Analiza kodu bazowego (referencyjny tiled MM)

Cel: zrozumieć **co dokładnie** modyfikujesz, zanim zmodyfikujesz. Pracujesz na bazie
przykładu NVIDIA (`matrixMul.cu` / `kernel.cu` z materiałów) — kafelkowane MM z pamięcią
współdzieloną, **1 wynik na wątek**.

### 1.1 Anatomia programu bazowego

Każdy program CUDA do MM ma te same warstwy — zaznacz je w kodzie bazowym:

| Warstwa | Co robi | Linie do odnalezienia |
|---|---|---|
| Host alloc + init | `malloc`, wypełnienie A,B | przed kernelem |
| Host→Device | `cudaMemcpy(..., H2D)` dla A i B | przed kernelem |
| Konfiguracja | `dim3 block`, `dim3 grid` | tuż przed `<<<>>>` |
| Kernel | tiling: `__shared__`, pętla po K, `__syncthreads()` | `__global__` |
| Device→Host | `cudaMemcpy(..., D2H)` dla C | po kernelu |
| Weryfikacja | porównanie z referencją | po D2H |

**Mapowanie wątek→dane w bazie (1 wynik/wątek):**
`row = blockIdx.y*BS + threadIdx.y`, `col = blockIdx.x*BS + threadIdx.x`;
wątek liczy **jeden** `C[row][col]`, sumując po kafelkach `BS×BS` w pętli po K.

### 1.2 Dwa miejsca, które musisz zrozumieć „do dna”

1. **Łączenie dostępów (coalescing) przy ładowaniu do PW.** W bazie sąsiednie wątki
   (różne `threadIdx.x`) czytają **sąsiednie kolumny** A i B → jedna transakcja 128 B
   obsługuje cały warp. To jest warunek szybkości — Twoja modyfikacja **nie może go zepsuć**.
2. **Reuse przez pamięć współdzieloną.** Raz wczytany kafelek `BS×BS` jest użyty przez
   wszystkie `BS` wątków wiersza/kolumny. W bazie CGMA ≈ `BS`. Twój cel: podnieść reuse
   jeszcze wyżej, **dokładając reuse w rejestrach** (coarsening).

**Do sprawozdania:** rysunek R1 (dostęp do PG przy ładowaniu) i R2 (reuse z PW) z
odniesieniem do konkretnych linii bazy. Lista rysunków — w `03`.

**Pułapka:** w niektórych bazowych przykładach dane są jednorodne (`A=1.0`, `B=0.01`).
Przy takich danych **transpozycja indeksów daje ten sam wynik** i błąd przejdzie
niezauważony. Dlatego w naszym kodzie dane są niejednorodne (patrz 2.4).

---

## ETAP 2 — Projekt modyfikacji: register tiling (`TM×TN`)

Cel: przejść od „1 wątek = 1 wynik” do „1 wątek = `TM×TN` wyników”, **bez psucia
coalescingu** i **z maksymalnym reuse w rejestrach**.

### 2.1 Idea w jednym akapicie

Blok `BS×BS` wątków liczy **kafelek C o rozmiarze `BM×BN`**, gdzie `BM=BS·TM`, `BN=BS·TN`.
Każdy wątek dostaje `TM×TN` rozrzuconych (ze skokiem `BS`) komórek C i trzyma ich
akumulatory w rejestrach (`float acc[TM][TN]`). W pętli po K wątek wczytuje `TM` elementów
kolumny A i `TN` elementów wiersza B **do rejestrów**, po czym wykonuje `TM·TN` operacji
MAD. Dzięki temu każdy element A jest użyty `TN` razy, a każdy element B — `TM` razy,
**bez ponownego czytania z pamięci współdzielonej**.

### 2.2 Dlaczego skok `BS` (a nie sąsiednie komórki)

Wątek o `(tx,ty)` liczy komórki `C[ty + i·BS][tx + j·BS]` dla `i∈[0,TM)`, `j∈[0,TN)`.
**Powód:** przy zapisie i ładowaniu sąsiednie wątki (`tx`, `tx+1`) wciąż trafiają w
sąsiednie kolumny → **coalescing zachowany**. Gdyby wątek liczył przylegający blok
`TM×TN`, sąsiednie wątki skakałyby co `TN` kolumn i transakcje by się rozjechały.

### 2.3 Mapowanie wzorów z wymagań na kod

| Wielkość | Wzór | Miejsce w kodzie `matrixMul_coarse.cu` |
|---|---|---|
| wyniki/wątek | `W = TM·TN` | parametry szablonu `TM`,`TN` |
| kafelek bloku | `BM×BN = (BS·TM)×(BS·TN)` | `BM`,`BN` w kernelu |
| słowa PW na krok | `(TM+TN)·BS²` | `As[BM][BK]`+`Bs[BK][BN]`, `BK=BS` |
| bajty PW na blok | `(TM+TN)·BS²·4` | `shmemBytes` w `main` |
| CGMA teoret. | `2 / (1/BM + 1/BN)` | komentarz przy `cgma` |
| ruch globalny | `N³·(1/BM + 1/BN)` słów | `globalReadWords` |

> **Sanity-check wzoru CGMA:** `W=1` (1×1)→ `BS`; `W=2` (1×2)→ `4/3·BS`; `W=4` (2×2)→ `2·BS`.
> Rośnie z `W` — to jest cała teza projektu. Jeśli Twój wzór w kodzie nie rośnie z `W`,
> jest błędny (pierwsza wersja tego projektu miała tu błąd — patrz komentarz w kodzie).

### 2.4 Dane testowe — niejednorodne i ze znakiem

```c
aVal(i,j) = ((i*7 + j*3) % 13) - 6;    // [-6, 6]
bVal(i,j) = ((i*5 + j*11) % 17) - 8;   // [-8, 8]
```

**Dlaczego:** wartość zależy od **obu** indeksów i jest niesymetryczna → każdy błąd
organizacji dostępu (zamiana wiersza z kolumną, przesunięcie o 1, zła pętla) zmienia
wynik i zostaje wykryty przez weryfikację. Dane całkowite mieszczą się dokładnie w `float`,
więc referencja CPU jest jednoznaczna.

**Pułapka:** nie używaj `A=1, B=const`. Z takimi danymi `C[i][j]` jest stałe i błąd
indeksowania jest niewidoczny.

---

## ETAP 3 — Budowa i pierwszy poprawny przebieg

Cel: skompilować i udowodnić poprawność wariantu bazowego, potem wariantów `W>1`.

### 3.1 Kompilacja

```bash
cd projekt/src
make local        # -arch=sm_86 -O3 -std=c++14 -lineinfo  (lokalnie)
# na VDI później:  make vdi   (-arch=sm_61)
```

**Dlaczego `-lineinfo`:** pozwala profilerowi powiązać SASS z liniami źródła **bez**
spowolnienia (inaczej niż `-G`). **Nie używaj `-G`/`-g` do pomiarów** — wyłącza optymalizacje.

**Pułapka:** `-arch` musi pasować do karty. `sm_86` nie uruchomi się na GTX 1080 i
odwrotnie. Na VDI buduj `make vdi`. Do jednej binarki na obie karty: `make fat`.

**Weryfikacja kompilacji:** brak ostrzeżeń. Ostrzeżenie o spill rejestrów
(„registers are spilled to local memory”) przy dużym `W` jest **istotne** — zanotuj je,
to wyjaśnia spadek wydajności (patrz Interpretacja niżej).

### 3.2 Poprawność — najpierw małe `N` z pełną referencją

```bash
./mm -n=512 -bs=32 -tm=1 -tn=1 -check     # baza
./mm -n=512 -bs=32 -tm=1 -tn=2 -check
./mm -n=512 -bs=32 -tm=2 -tn=1 -check
./mm -n=512 -bs=16 -tm=2 -tn=2 -check
```

`-check` robi **pełne** porównanie z referencją CPU. `N=512` jest na tyle małe, że trwa
sekundy, a na tyle duże, że pokrywa wiele kafelków i kroków K.

**Weryfikacja:** każdy przebieg `Poprawnosc : PASS (0 bledow)`. Dopóki choć jeden wariant
nie jest PASS — **nie mierz czasów** (mierzyłbyś prędkość błędnego kodu).

**Pułapka:** próg `eps` jest luźny (`1e-2`), bo sumy są duże; ale dane całkowite → wynik
i tak powinien trafiać „co do liczby”. Dziesiątki/setki błędów = błąd indeksowania, nie
zaokrąglenie.

### 3.3 Poprawność przy docelowym `N` (wyrywkowo)

```bash
for cfg in "1 1" "1 2" "2 1" "2 2" "1 4" "4 1" "2 4" "4 2" "4 4"; do
  read tm tn <<< "$cfg"
  ./mm -n=3072 -bs=32 -tm=$tm -tn=$tn -spot=1024
  ./mm -n=3072 -bs=16 -tm=$tm -tn=$tn -spot=1024
done
```

`-spot=1024` liczy 1024 losowe elementy C pełnym iloczynem skalarnym na CPU — wykrywa
błędy indeksów przy znikomym koszcie (pełny `-check` dla `N=3072` to minuty).

**Do sprawozdania:** tabela „wariant → PASS/FAIL” dla wszystkich kombinacji jako dowód
poprawności przed pomiarami.

---

## ETAP 4 — Sanity przed pomiarami (krótka pętla diagnostyczna)

Zanim uruchomisz pełną matrycę (to robi `02`), wykonaj 3 szybkie kontrole:

1. **Czy czas jest mierzalny?** `./mm -n=3072 -bs=32 -tm=1 -tn=1` — jeśli `Czas/uruchomienie`
   < ~5 ms, karta jest niedociążona → zwiększ `N` (4096/6144). Patrz `02`.
2. **Czy CGMA rośnie z `W`?** Porównaj `cgma` dla `1×1`, `1×2`, `2×2` — musi rosnąć
   (`BS`, `4/3·BS`, `2·BS`). Jeśli nie — błąd we wzorze/parametrach.
3. **Czy PW mieści się w limicie?** Dla `BS=32`, `W` duże program sam odrzuci konfigurację
   (`shmemBytes > sharedMemPerBlock`). To oczekiwane — zanotuj, od którego `W` to następuje.

**Interpretacja (czego się spodziewać):**
- `W` z 1→2→4 zwykle **przyspiesza** (mniej pobrań z PG, więcej MAD na pobranie).
- Powyżej pewnego `W` przychodzi **spadek**: za dużo rejestrów/PW → mniej rezydentnych
  bloków → niższa occupancy → karta nie ukrywa opóźnień pamięci. To jest **wynik do
  pokazania**, nie błąd do naprawy.
- `1×2` vs `2×1` mogą się różnić — bo inaczej obciążają coalescing (układ kolumnowy
  C w pamięci). Różnicę interpretujesz w `03`.

---

## ETAP 5 — Lista kontrolna „kod gotowy do pomiarów”

- [ ] `make local` bez ostrzeżeń (lub spill zanotowany)
- [ ] wszystkie warianty PASS (`-check` dla `N=512`, spot dla `N=3072`)
- [ ] czas kernela > ~5 ms dla `N=3072` (inaczej zwiększ `N`)
- [ ] CGMA rośnie z `W` (sanity wzoru)
- [ ] zegary GPU stabilne / zablokowane (patrz `02`)
- [ ] `cudaDeviceReset()` na końcu `main` (jest — wymagane dla profilera)

Gdy wszystko odhaczone → przejdź do `02_experiments_and_profiler.md`.

---

## Najczęstsze błędy implementacyjne (i objaw)

| Błąd | Objaw | Diagnoza |
|---|---|---|
| Zamiana indeksu wiersz/kolumna przy ładowaniu | FAIL na niejednorodnych danych | sprawdź `As[r][tx]` vs `Bs[ty][c]` |
| Brak `__syncthreads()` po ładowaniu | losowe FAIL-e, niereprodukowalne | dodaj barierę przed pętlą po `k` |
| Brak drugiego `__syncthreads()` | FAIL przy >1 kroku K | bariera przed podmianą kafelka |
| Sąsiednie komórki zamiast skoku `BS` | PASS, ale wolno (zły coalescing) | wątek liczy `ty+i·BS`, nie `ty·TM+i` |
| `N` niepodzielne przez `BS·TM`/`BS·TN` | program odrzuca / błędne brzegi | użyj `N=3072` (dzieli 16,32,64,128) |
| `-G` przy pomiarach | absurdalnie wolno | używaj `-O3 -lineinfo` |
| Pomiar bez rozgrzewki | pierwszy run zawyżony | warmup jest w `runKernel` |
| Spill rejestrów przy dużym `W` | nagły spadek GFLOP/s | ostrzeżenie nvcc; to wynik, opisz go |
