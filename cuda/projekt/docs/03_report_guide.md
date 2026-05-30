# 03 — Przewodnik po sprawozdaniu (teoria, obliczenia, struktura)

> Cel pliku: dać Ci **gotowy szkielet sprawozdania** plus **wyprowadzenia wszystkich
> wzorów i liczb**, których wymaga `pr_requirements.md`. Po każdej sekcji wiesz, co
> napisać, jaki rysunek wstawić i którą liczbę z `02` podstawić.
>
> Wszystkie obliczenia liczbowe robimy dla **karty docelowej GTX 1080 (CC 6.1)**, bo tam
> padają finalne wyniki. Lokalna RTX 3070 Ti służy do nauki/odpluskwiania (patrz `00`).

---

## 1. Struktura sprawozdania (sekcje wymagane)

1. **Cel i teza.** Co badamy: wpływ liczby wyników na wątek (`W`) na wydajność MM dla
   bloków `16×16` i `32×32`. Teza: rosnące `W` podnosi CGMA, ale po przekroczeniu progu
   zasobów (rejestry/PW) spada occupancy i wydajność maleje — istnieje optimum pośrednie.
2. **Środowisko.** Tabela porównawcza (lokalna CC 8.6 vs docelowa CC 6.1) z `00`. Logi
   `deviceQuery`/`nvidia-smi`/`nvprof --version` w załączniku. Wyraźnie: gdzie padły wyniki.
3. **Część teoretyczna** (sekcje 2–5 tego pliku): tiling, coalescing, banki, CGMA, occupancy,
   wyprowadzenie ile wyników/wątek mieści się w PW, z rysunkami i odniesieniem do linii kodu.
4. **Implementacja.** Opis kernela parametrycznego `gemmCoarse<BS,TM,TN>` (z `01`), mapowanie
   wzorów na kod, dane niejednorodne i metoda weryfikacji.
5. **Plan eksperymentów.** Matryca wariantów, uzasadnienie `N=3072`, zasady rzetelności (z `02`).
6. **Wyniki.** Tabele i wykresy GFLOP/s vs `W` (BS=16/32), tabele metryk profilera.
7. **Interpretacja.** Połączenie każdego punktu krzywej z metryką (occupancy, transakcje,
   banki, spill). CGMA teoret. vs intensywność zmierzona.
8. **Wnioski.** Gdzie jest optimum, dlaczego, jak różni się między BS=16 a 32 i między
   architekturami. Co potwierdziło tezę, co zaskoczyło.
9. **Załączniki.** Kod, CSV, raporty profilera, logi.

---

## 2. Teoria: kafelkowanie i dlaczego w ogóle pomaga

Naiwne MM: każdy `C[i][j]` to iloczyn skalarny wiersza A i kolumny B → `N` mnożeń i `2N`
odczytów z pamięci globalnej (PG) na wynik. **CGMA ≈ 1** (1 operacja MAD na ~1 słowo z PG).
PG jest setki razy wolniejsza od arytmetyki → kernel jest **memory-bound**, GPU stoi.

**Tiling (kafelkowanie):** blok wątków wczytuje kafelek A i kafelek B do **pamięci
współdzielonej (PW)** — szybkiej, on-chip — i liczy z niej. Raz pobrany z PG element jest
użyty przez wiele wątków. Dla kafelka `BS×BS`: **CGMA ≈ BS** (każde słowo z PG obsługuje
`BS` operacji). To przesuwa kernel w stronę compute-bound.

**Coarsening (nasz krok):** dokładamy reuse **w rejestrach**. Wątek wczytuje `TM` elementów
A i `TN` elementów B z PW do rejestrów i robi z nich `TM·TN` operacji MAD. Każdy element A
użyty `TN` razy, B — `TM` razy, **bez ponownego dostępu do PW**. CGMA rośnie dalej.

> Rysunek **R1**: trzy poziomy hierarchii (PG → PW → rejestry) i gdzie następuje reuse.
> Odnieś do linii kernela: ładowanie PG→PW (`As[r][tx]=...`, `Bs[ty][c]=...`),
> PW→rejestry (`aReg[i]=As[...]`, `bReg[j]=Bs[...]`), MAD (`acc[i][j]+=aReg[i]*bReg[j]`).

---

## 3. Teoria: dostęp do pamięci globalnej (coalescing)

Warp = 32 wątki wykonywane razem. Gdy 32 wątki warpa czytają **sąsiednie** słowa PG,
sprzęt łączy to w **jedną transakcję 128 B** (coalescing). Gdy dostępy są rozproszone —
wiele transakcji, marnowane pasmo.

W naszym ładowaniu sąsiednie wątki różnią się `tx` (`threadIdx.x`) i czytają **sąsiednie
kolumny**:
- `As[r][tx] = A[(blockRow+r)*N + (k0+tx)]` — `tx` indeksuje kolumnę A → sąsiednie wątki, sąsiednie słowa → **łączone**.
- `Bs[ty][c] = B[(k0+ty)*N + (blockCol+c)]`, `c = tx + j*BS` — to samo dla B.
- Zapis: `C[r*N + c]`, `c = blockCol + tx + j*BS` — sąsiednie `tx` → sąsiednie kolumny C → **łączony zapis**.

**To dlatego** wątek liczy komórki ze **skokiem `BS`** (`tx + j·BS`), a nie przyległy blok:
przyległy blok rozjechałby kolumny między wątkami i zepsuł coalescing.

> Rysunek **R2**: warp ładujący wiersz kafelka A/B z PG — pokaż, że 32 wątki = 1 transakcja.
> Metryka potwierdzająca: `gld_efficiency` ≈ 100%, niskie `gld_transactions/request`.

---

## 4. Teoria: pamięć współdzielona i banki

PW jest podzielona na **32 banki** (4-bajtowe słowa rozłożone cyklicznie). Jeśli wątki
warpa trafiają w **różne** banki — pełna przepustowość. Jeśli kilka trafia w **ten sam**
bank (różne słowa) — **konflikt banków**, dostęp serializuje się.

W naszym kernelu odczyt `Bs[k][tx + j*BS]`: dla ustalonego `k` sąsiednie `tx` trafiają w
sąsiednie kolumny `Bs` → sąsiednie banki → **bez konfliktu**. Odczyt `As[ty + i*BS][k]`:
sąsiednie `tx` mają to samo `As[...][k]` → **broadcast** (jeden bank, wszystkie wątki — to
sprzęt obsługuje bez kary). Stąd dostęp do PW jest tani.

> Rysunek **R3**: rozkład 32 banków i mapowanie `Bs[k][tx]` na banki (brak konfliktu).
> Metryka: `shared_load_transactions_per_request` ≈ 1 (>1 = konflikt). Na `ncu`:
> `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` ≈ 0.

---

## 5. Teoria liczbowa: CGMA, ruch danych, occupancy, limit wyników/wątek

### 5.1 Wolumen pamięci współdzielonej na krok

Blok `BS×BS` liczy kafelek C `BM×BN`, `BM=BS·TM`, `BN=BS·TN`, głębokość kroku `BK=BS`.
Na jeden krok pętli po K ładuje:
- A: `BM×BK = BS·TM × BS = TM·BS²` słów,
- B: `BK×BN = BS × BS·TN = TN·BS²` słów,
- **razem `(TM+TN)·BS²` słów = `(TM+TN)·BS²·4` bajtów.**

Sprawdzenie z modelem z wymagań:

| `(TM×TN)` | `W` | słowa PW/krok | dla `BS=32` [B] | dla `BS=16` [B] |
|---|---|---|---|---|
| 1×1 | 1 | `2·BS²` | 8 192 | 2 048 |
| 1×2 / 2×1 | 2 | `3·BS²` | 12 288 | 3 072 |
| 2×2 | 4 | `4·BS²` | 16 384 | 4 096 |
| 2×4 / 4×2 | 8 | `6·BS²` | 24 576 | 6 144 |
| 4×4 | 16 | `8·BS²` | 32 768 | 8 192 |

(zgadza się z modelem `2BS²/3BS²/4BS²` z `pr_requirements.md`).

### 5.2 CGMA (Compute to Global Memory Access)

Operacje: blok robi `2·BM·BN·N` FLOP na cały przebieg po K (mnożenie+dodawanie).
Pobrania z PG: `(BM+BN)·N` słów (cały wiersz kafelków A i kolumna kafelków B).

$$\text{CGMA} = \frac{2\,BM\,BN\,N}{(BM+BN)\,N} = \frac{2\,BM\,BN}{BM+BN} = \frac{2}{\tfrac{1}{BM}+\tfrac{1}{BN}}$$

Podstawiając `BM=BS·TM`, `BN=BS·TN`:

| `(TM×TN)` | CGMA | `BS=32` | `BS=16` |
|---|---|---|---|
| 1×1 | `BS` | 32 | 16 |
| 1×2, 2×1 | `4/3·BS` | 42,7 | 21,3 |
| 2×2 | `2·BS` | 64 | 32 |
| 2×4, 4×2 | `8/3·BS` | 85,3 | 42,7 |
| 4×4 | `4·BS` | 128 | 64 |

**Wniosek teoretyczny:** CGMA rośnie monotonicznie z `W`. Gdyby liczyła się tylko pamięć,
większe `W` zawsze byłoby lepsze. Że tak NIE jest — pokazuje occupancy (5.4).

### 5.3 Całkowity ruch z PG (do efektywnego pasma)

Macierz A czytana `N/BN` razy, B czytana `N/BM` razy:
$$\text{ruch} = N^3\left(\frac{1}{BM}+\frac{1}{BN}\right)\text{ słów} \;+\; N^2 \text{ (zapis C)}.$$
Im większy kafelek bloku (większe `W`), tym mniej redundantnych pobrań → mniej bajtów z PG.
To jest mierzalne: `dram_read_bytes` powinno **maleć** z `W`.

### 5.4 Occupancy — dlaczego duże `W` szkodzi (liczby dla GTX 1080, CC 6.1)

Limity SM (GTX 1080): **2048 wątków/SM**, **32 bloki/SM**, **65536 rejestrów/SM**,
**98304 B PW/SM**, **49152 B PW/blok**.

Liczba rezydentnych bloków = minimum z czterech limitów: wątki, bloki, rejestry, PW.

**BS=32 (blok = 1024 wątki):**

| `(TM×TN)` | PW/blok [B] | limit z wątków | limit z PW/SM | bloki rezydentne* | occupancy* |
|---|---|---|---|---|---|
| 1×1 | 8 192 | 2 | 12 | **2** | 2048/2048 = 100% |
| 1×2 | 12 288 | 2 | 8 | **2** | 100% |
| 2×2 | 16 384 | 2 | 6 | **2** | 100% (jeśli rej. ≤ 32/wątek) |
| 4×4 | 32 768 | 2 | 3 | **2** | 100% (jeśli rej. pozwolą) |

\* przy założeniu, że rejestry nie są wąskim gardłem. Tu jest pointa: przy `BS=32` blok
ma 1024 wątki, więc **i tak tylko 2 bloki/SM** (limit wątków). Ale `acc[TM][TN]` +
`aReg[TM]` + `bReg[TN]` rosną z `W` → przy dużym `W` **rejestry/wątek przekraczają 32**
(65536/2048), spada do **1 bloku/SM → occupancy 50%** i niżej. **To** jest mechanizm spadku.

**BS=16 (blok = 256 wątków):**

| `(TM×TN)` | PW/blok [B] | limit z wątków (2048/256=8) | limit z bloków (32) | limit z PW/SM | bloki rez.* |
|---|---|---|---|---|---|
| 1×1 | 2 048 | 8 | 32 | 48 | **8** → 100% |
| 2×2 | 4 096 | 8 | 32 | 24 | **8** → 100% |
| 4×4 | 8 192 | 8 | 32 | 12 | **8** → 100% (o ile rej. pozwolą) |

Przy `BS=16` PW rzadziej jest wąskim gardłem; ogranicza **liczba wątków/SM** i **rejestry**.
Dlatego krzywe `BS=16` i `BS=32` mogą mieć **różne** optimum `W` — to jeden z głównych
wniosków do omówienia.

> **Liczby rejestrów/wątek odczytaj realnie:** `nvcc --ptxas-options=-v -arch=sm_61 ...`
> wypisze „Used N registers” dla każdej instancji kernela. Wstaw do tabel — to domyka
> argument o spadku occupancy.

### 5.5 Maksymalna liczba wyników na wątek (limit PW)

Z limitu `49152 B`/blok i słowa 4 B: liczba kafelków `BS×BS` w PW = `49152/4/BS²`.
Połowa na A, połowa na B (kwadratowy mikro-kafelek `t×t`, `W=t²`):

- **BS=32:** `49152/4/1024 = 12` kafelków → po 6 → `t=6` → **W = 36 (6×6)**.
- **BS=16:** `49152/4/256 = 48` kafelków → po 24 → `t=24` → **W = 576 (24×24)**.

Ale przy takim `W` na SM zmieści się ~1 blok (a często tylko częściowo) → occupancy
dramatycznie spada i kernel **nie ma czym ukryć opóźnień**. **Teoretyczne maksimum z PW
nie jest praktycznym optimum** — to jest właśnie wniosek projektu.

> **Założenie:** powyższe zakłada kwadratowy mikro-kafelek i `BK=BS`. Dla prostokątnych
> (`TM≠TN`) limit liczysz z `(TM+TN)·BS²·4 ≤ 49152`.

---

## 6. Intensywność arytmetyczna z pomiarów (a nie tylko teoria)

CGMA z 5.2 to model. Z profilera policz **rzeczywistą** intensywność:
$$\text{AI} = \frac{2N^3}{\text{dram\_read\_bytes} + \text{dram\_write\_bytes}}\;[\text{FLOP/bajt}].$$
Porównaj AI zmierzone z CGMA teoretycznym (po przeliczeniu słów na bajty). Rozbieżność
tłumaczy cache L2 (część redundantnych pobrań trafia w L2, nie w DRAM) — warto to skomentować.

> Rysunek **R4**: CGMA teoret. vs AI zmierzone, w funkcji `W`. Pokazuje, że model i pomiar
> idą w tę samą stronę, a różnicę robi L2.

---

## 7. Lista rysunków i tabel (czego nie może zabraknąć)

**Rysunki:**
- R1 — hierarchia PG→PW→rejestry i miejsca reuse (z liniami kodu).
- R2 — coalescing przy ładowaniu A/B (warp = 1 transakcja).
- R3 — banki PW i brak konfliktu w `Bs[k][tx+j·BS]`.
- R4 — CGMA teoret. vs AI zmierzone vs `W`.
- R5 — mapowanie wątek→komórki C ze skokiem `BS` (dlaczego nie przyległy blok).

**Tabele:**
- T1 — środowisko (lokalne vs docelowe).
- T2 — warianty: `W`, PW/blok, CGMA teoret. (sekcje 5.1–5.2).
- T3 — wyniki BS=32 i T4 — wyniki BS=16 (czas, GFLOP/s, occupancy, transakcje) — z `02`.
- T5 — rejestry/wątek per wariant (z `ptxas -v`).

**Wykresy** (z `02`, sekcja 6.2): GFLOP/s vs `W`; occupancy vs `W`; dram_read_bytes vs `W`.

---

## 8. Jak napisać interpretację (wzorzec akapitu)

Dobry akapit łączy **obserwację → liczbę z profilera → mechanizm**:

> „Przy `BS=32` wydajność rośnie z `W=1` (X GFLOP/s) do `W=4` (Y GFLOP/s), bo CGMA rośnie
> z 32 do 64, a `dram_read_bytes` spada z A do B — mniej redundantnych pobrań z DRAM.
> Powyżej `W=4` wydajność spada do Z GFLOP/s: `ptxas` raportuje wzrost z R1 do R2
> rejestrów/wątek, przez co liczba rezydentnych bloków spada z 2 do 1, a
> `achieved_occupancy` z ~95% do ~48% — kernel traci zdolność ukrywania opóźnień pamięci.”

Powtórz ten wzorzec dla: początkowego wzrostu, optimum, spadku, różnicy `1×2` vs `2×1`,
różnicy `BS=16` vs `BS=32`, różnicy CC 6.1 vs CC 8.6.

---

## 9. Wnioski — co musi się znaleźć

1. **Czy coarsening pomaga?** Tak, do pewnego `W` (podaj optimum dla BS=16 i BS=32 z danych).
2. **Dlaczego przestaje pomagać?** Spadek occupancy przez rejestry/PW (poparte liczbami).
3. **Rola rozmiaru bloku.** `BS=32` szybciej uderza w limit wątków/SM; `BS=16` ma więcej
   zapasu na bloki, ale niższe CGMA bazowe — inne optimum.
4. **Teoria vs pomiar.** CGMA przewiduje kierunek; occupancy i L2 wyjaśniają odchylenia.
5. **Architektura.** Trendy podobne na CC 6.1 i 8.6, wartości bezwzględne różne (różne SM,
   pasmo, limity) — zaznacz, że liczby finalne są z GTX 1080.

> **Uwaga o danych wrażliwych:** brak — to projekt obliczeniowy. Wszystkie liczby do
> sprawozdania muszą pochodzić z faktycznych przebiegów (CSV + profiler), nie z tego pliku;
> tu są wzory i oczekiwane kierunki, które potwierdzasz pomiarem.
