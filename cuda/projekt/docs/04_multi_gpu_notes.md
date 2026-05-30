# 04 — Notatki o środowisku 2-GPU (i dlaczego multi-GPU nie jest wymagane)

> Cel pliku: świadomie uzasadnić, że projekt realizujesz na **jednej** karcie, oraz dać
> **gotową strategię** uruchomienia na obu GTX 1080 — gdybyś chciał ją pokazać dla wyższej
> oceny / jako rozszerzenie. To rozszerzenie **opcjonalne**: teza projektu (wpływ `W` na
> wydajność) nie potrzebuje drugiej karty.
>
> Maszyna docelowa (VDI): **2× GeForce GTX 1080** (CC 6.1). Patrz `VDI_config.md`.

---

## 1. Dlaczego multi-GPU NIE jest wymagane dla tego projektu

| Powód | Wyjaśnienie |
|---|---|
| Teza dotyczy **jednego SM/jednej karty** | Pytanie „jak `W` (wyniki/wątek) wpływa na CGMA, occupancy, wydajność” rozstrzyga się **wewnątrz jednej karty**. Druga karta nie dodaje tu żadnej informacji. |
| Porównywalność | Pomiar na 1 GPU jest czystszy: brak narzutu podziału, transferów P2P, synchronizacji — mniej zmiennych zakłócających krzywą GFLOP/s vs `W`. |
| Wymagania | `pr_requirements.md` mówi o liczbie wyników na wątek i metrykach jednego kernela; nie wymaga skalowania na wiele GPU. |
| Ryzyko | Multi-GPU dokłada klasę błędów (zła granica podziału, brak synchronizacji, fałszywe przyspieszenie z nakładania transferów) bez wartości dla tezy. |

**Wniosek do sprawozdania (1 akapit):** „Eksperymenty prowadzono na pojedynczej karcie
GTX 1080, ponieważ badana zależność (wpływ liczby wyników na wątek na CGMA i occupancy)
jest własnością pojedynczego multiprocesora i pojedynczej karty; podział na 2 GPU dodałby
narzut komunikacji i synchronizacji, zaciemniając badany efekt. Druga karta posłużyła
jedynie do potwierdzenia powtarzalności wyników na identycznym sprzęcie.”

> **Sensowne wykorzystanie 2. karty bez multi-GPU:** uruchom tę samą matrycę niezależnie
> na `dev=0` i `dev=1` (`./mm ... -dev=1`) i porównaj — to **kontrola powtarzalności
> sprzętowej**, prosta i wartościowa, bez kodu wielourządzeniowego.

---

## 2. Kiedy multi-GPU MA sens (a kiedy to pozoracja)

Dzielenie jednego MM na 2 GPU ma sens, gdy **problem nie mieści się na jednej karcie** lub
gdy liczy się **czas do wyniku** dużej macierzy. Dla naszego `N=3072` (≈113 MB na 3 macierze)
problem mieści się z zapasem w 8 GB — więc podział to **ćwiczenie demonstracyjne**, nie
konieczność. Nie udawaj 2 GPU na 1 karcie — to nie odda realnych kosztów transferu P2P.

---

## 3. Strategia podziału (gdy chcesz to pokazać): podział po wierszach C

Najprostszy poprawny podział `C = A·B`: **podziel C poziomo na pasy wierszy**.

- GPU0 liczy górną połowę `C[0:N/2, :]` → potrzebuje **górnej połowy A** (`A[0:N/2,:]`) i **całego B**.
- GPU1 liczy dolną połowę `C[N/2:N, :]` → potrzebuje **dolnej połowy A** i **całego B**.
- Brak zależności między pasami → **zero komunikacji w trakcie liczenia**. Synchronizacja
  tylko na końcu (zebranie wyników na host).

Dlaczego po wierszach, a nie kolumnach: układ wiersz-major w pamięci → pas wierszy A i C
to **ciągłe** bloki pamięci → proste, szybkie `cudaMemcpy`. B trzeba w całości na obu
kartach (powielenie), co przy `N=3072` to tylko ~38 MB/kartę — akceptowalne.

| Element | GPU0 | GPU1 |
|---|---|---|
| A | wiersze `0..N/2` | wiersze `N/2..N` |
| B | całe | całe |
| C | wiersze `0..N/2` | wiersze `N/2..N` |
| komunikacja w trakcie | brak | brak |

---

## 4. Szkielet kodu (host, 2 GPU, niezależne strumienie)

Pseudokod — rozszerzenie `main`, kernel `gemmCoarse` bez zmian (liczy podaną liczbę wierszy):

```c
int half = N / 2;                 // zakładamy N podzielne przez 2*BS*TM
for (int g = 0; g < 2; ++g) {
  cudaSetDevice(g);
  cudaStreamCreate(&stream[g]);
  cudaMalloc(&dA[g], half*N*sizeof(float));   // pas A dla tej karty
  cudaMalloc(&dB[g], N*N*sizeof(float));      // całe B (powielone)
  cudaMalloc(&dC[g], half*N*sizeof(float));   // pas wyniku
  // asynchroniczne kopie H2D na strumieniu g
  cudaMemcpyAsync(dA[g], hA + g*half*N, half*N*sizeof(float), H2D, stream[g]);
  cudaMemcpyAsync(dB[g], hB,            N*N*sizeof(float),     H2D, stream[g]);
}
for (int g = 0; g < 2; ++g) {
  cudaSetDevice(g);
  dim3 block(BS, BS);
  dim3 grid(N/(BS*TN), half/(BS*TM));         // siatka liczy 'half' wierszy
  gemmCoarse<BS,TM,TN><<<grid, block, 0, stream[g]>>>(dA[g], dB[g], dC[g], N);
  cudaMemcpyAsync(hC + g*half*N, dC[g], half*N*sizeof(float), D2H, stream[g]);
}
for (int g = 0; g < 2; ++g) { cudaSetDevice(g); cudaStreamSynchronize(stream[g]); }
```

**Kluczowe punkty:**
- `cudaSetDevice(g)` przed **każdą** operacją dotyczącą karty `g` — alokacją, kopią, launchem.
- Osobny `cudaStream` na kartę → kopie i obliczenia obu kart **nakładają się** w czasie.
- Kernel dostaje pełne `N` (szerokość B/C), ale siatka pokrywa tylko `half` wierszy →
  `blockRow` musi startować od 0 dla każdej karty (każda ma własny lokalny pas A i C).
- Synchronizacja **dopiero na końcu** — `cudaStreamSynchronize` dla obu, potem pomiar.

**Pomiar czasu dla 2 GPU:** użyj zegara hosta (`std::chrono`) wokół całego bloku
(kopie+kernele+zebranie), bo `cudaEvent` jest per-urządzenie. Mierzysz **czas do wyniku**
całej macierzy, w tym transfery — to uczciwa miara dla multi-GPU.

---

## 5. Pułapki multi-GPU

| Pułapka | Skutek | Środek |
|---|---|---|
| Brak `cudaSetDevice` przed operacją | operacja idzie na złą kartę / błąd | ustaw urządzenie przed każdą alokacją/kopią/launchem |
| Pomiar `cudaEvent` zamiast zegara hosta | mierzy tylko 1 kartę, ignoruje transfery | użyj `std::chrono` wokół całości |
| Pominięcie transferów w pomiarze | „przyspieszenie” fałszywie ~2× | wlicz H2D+D2H — to realny koszt |
| `N` niepodzielne przez `2·BS·TM` | zły podział, błędne brzegi | dobierz `N` (3072 dzieli się dobrze: 3072/2=1536=BS·TM·… ) |
| Oczekiwanie ~2× speedupu | rozczarowanie | transfery PCIe i powielenie B ograniczają zysk; dla małych `N` może być wolniej niż 1 GPU |
| Współdzielenie wskaźników między kartami | błąd dostępu | każda karta ma własne `dA/dB/dC` |

---

## 6. Czego się spodziewać (interpretacja do sprawozdania, jeśli to robisz)

- Dla `N=3072` przyspieszenie z 2 GPU będzie **wyraźnie poniżej 2×** (często 1,2–1,6×), bo
  dominują transfery PCIe (powielone całe B + kopie A/C) względem krótkiego liczenia.
- Zysk rośnie z `N` (więcej obliczeń na bajt transferu) — jeśli pokazujesz multi-GPU,
  zrób to dla większego `N` (np. 8192), gdzie liczenie przeważa nad komunikacją.
- **Najważniejszy wniosek:** podział danych jest poprawny i prosty (brak komunikacji w
   trakcie), ale opłacalność zależy od stosunku obliczenia/transfer — i to jest osobne
   pytanie niż badana w projekcie zależność `W`→wydajność.

---

## 7. Decyzja końcowa

Realizuj i raportuj projekt na **1 GPU** (GTX 1080, `dev=0`). Drugą kartę wykorzystaj
opcjonalnie do (a) kontroli powtarzalności (`-dev=1`) — zalecane, tanie, lub
(b) demonstracji podziału z sekcji 3–4 — tylko jeśli masz czas i chcesz wyższej oceny.
Single-GPU jest **świadomą, uzasadnioną decyzją**, nie uproszczeniem z konieczności.
