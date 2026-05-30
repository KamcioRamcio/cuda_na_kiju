## Obliczenia współbieżne ogólnego przeznaczenia 

Karty Nvidia i środowisko CUDA Informatyka 2026 Opracował Rafał Walkowiak 

## Procesory kart graficznych i CUDA 

Dokumentacja: 

- CUDA_C_Programming_Guide 

- CUDA_C_Best_Practices_Guide 

- https://docs.nvidia.com/cuda/ 

Procesory kart graficznych i CUDA 

2 

## PKG – CUDA przegląd zagadnień 

- 

   - Pamięć współdzielona między wątkami – „ **pamięć globalna** ” (powolna) i  „ **pamięć współdzielona** ” (szybka) 

- Jednoczesna praca grup wątków (<32 watki) („ **wiązka wątków** ”) z tym samym rozkazem  (z innymi danymi) – problem „ **rozbieżności przetwarzania** ” - SIMT . 

- 

   - 

   - Współbieżna praca wątków grupy wątków na Multiprocesorze **blok wątków.** 

- 

   - Dostęp wprost (w kodzie) do **pamięci współdzielonej** dla wątków z **bloku wątków.** 

- 

   - Szybkie przełączanie grupy procesorów **(„osnowa”)** miedzy grupami **wiązkami wątków** . 

- 

   - Efektywna synchronizacja dla **bloku wątków** . 

- **Łączenie dostępów** (jeśli sąsiednie słowa pamięci) jednoczesne dostępy wiązki wątków do **pamięci globalnej** w **transakcje** (dla **wiązki** wątków) dostępy realizowane szybciej – efektywny dostęp do danych. 

- Szybki dostęp dla **wiązki wątków (odwołania jednoczesne)** do **pamięci współdzielonej** w przypadku odwołań do różnych **banków pamięci** (32 banki pamięci odpowiedzialne za dostęp do kolejnych 4 bajtowych słów pamięci współdzielonej) – efektywny dostęp do danych. 

- 

- Zrównoleglenie: 

- dostęp do **pamięci globalnej** dla **wiązek wątków** z 

- obliczenia realizowane przez inne **wiązki wątków** 

Efekt  to wiele **wiązek** obsługiwanych jednocześnie przez pamięć, wiele **wiązek** realizujących obliczeniach w **osnowach** . 

- System wykonawczy niejednorodny: **multiprocesory** , **multiprocesor** podzielony na **osnowy** , **osnowy** zbudowane z **rdzeni** (core) i **jednostek specjalnego przeznaczenia** (SFU). 

Procesory kart graficznych i CUDA 

3 

## Zasady ogólne: 

## Compute Unified Device Architecture (NVIDIA) - CUDA 

Sposób na programowanie PKG (GPU, karty graficzne): 

- model programowania i 

- środowisko dla programowania równoległego. 

- CUDA zawiera: 

- specyfikację architektury sprzętu, 

- język programowania, 

- interfejs języka dla aplikacji  czyli API – **runtime API** lub 

- device API. 

Procesory kart graficznych i CUDA 

4 

## Zasady ogólne: Cechy CUDA 

Dostęp wątków do pamięci: 

- wątek może realizować dostęp do dowolnej lokacji pamięci globalnej karty, (nowsze karty również do pamięci operacyjnej komputera dostępowego) 

>  . wątki bloku wątków mogą współdzielić dane w pamięci współdzielonej 

Niski nakład pracy wejścia użytkownika niezbędny dla poznania CUDA: 

 niewielkie rozszerzenie języka C, 

- brak wymagań na znajomość zagadnień graficznych. 

Umożliwia wykorzystanie systemów niejednorodnych - CPU + karta/y  graficzna (GPU)  o rozdzielonych/dzielonych  pamięciach (notacja: CPU -host, GPU – device). 

Procesory kart graficznych i CUDA 

5 

## Zasady ogólne:  Współpraca wątków 

## Znaczenie współpracy: 

- współdzielenie wyników pracy wątków w pamięci dzielonej z innymi  wątkami („pamięć globalna” i „pamięć współdzielona”) 

   - brak konieczności wielokrotnych obliczeń 

- korzystanie ze współdzielonej pamięci pozwala na: 

   - szybszy dostęp do danych (prędkość pamięci podręcznej lecz dostęp zarządzany wprost - w kodzie) 

   - obniżenie wymagań na przepustowość pamięci globalnej. 

- możliwość efektywnej współpracy (pamięć współdzielona, synchronizacja) w ramach grup wątków – **blokach wątków** realizujących niezależne zadanie. 

- ograniczenie możliwości współpracy w ramach dowolnie dużej grupy wątków - limit na wielkość **bloku wątków,** możliwe że inne bloki gridu (zbiór wątków obliczających funkcję) przetwarzane w kolejnych etapach. 

Procesory kart graficznych i CUDA 

6 

## Przetwarzanie w modelu CUDA 

Elementy struktury – sprzęt i oprogramowanie : 

~~_——————___~~ Multiprocesor (SM) – fragment struktury przetwarzającej  - składa się z wielu jednostek obliczeniowych:  rdzeni i  jednostek przetwarzających specjalnego przeznaczenia (SFU)  oraz pamięci współdzielonej. 

Osnowa (warp) – grupa jednostek wykonawczych(rdzenie i SFU) mogąca jednocześnie przetwarzać do 32 wątków. 

Kernel – funkcja – kod realizowany przez **bloki wątków** na multiprocesorach PKG (brak współbieżności kerneli w starszych kartach). 

**Blok wątków** – grupa (struktura 1,2,3 wymiarowa) wątków realizująca kernel na jednym multiprocesorze. 

Grid – jedno lub 2 wymiarowa struktura bloków wątków. 

Wiązka wątków – grupa wątków (max 32) – część **bloku wątków** , przetwarzana jednocześnie (jeśli to możliwe – dostępne zasoby) – wątki wiązki wykonują jednocześnie ten sam rozkaz (część wątków wiązki może oczekiwać na swoją kolej z innym rozkazem). 

Procesory kart graficznych i CUDA 

7 

## Przetwarzanie w modelu CUDA 

Wywołanie w kodzie komputera funkcji kernela umożliwia uruchomienie gridu składającego się z **bloków** wątków. Wątki tego samego **bloku** realizowane są na tym samym SM: 

- współpracują przez pamięć współdzieloną, 

- mogą się efektywnie synchronizować. 

Przetwarzanie **bloków wątków** jest przenośne i skalowalne  – przetwarzanie można realizować na różnych kartach scharakteryzowanych wymaganą **zgodnością obliczeniową** karty dla jakiej kompilacji dokonano – compute capability (CC). Zgodność obliczeniowa definiuje ograniczenia na konfigurację kodu i używane instrukcje. 

Kod przygotowany dla kart  graficznych starszych  jest zgodny z kartami nowszymi. Karty starsze – niższa wartość parametru  CC   - wymagają dla przygotowania  kodu wcześniejszych wersji oprogramowania CUDA (obsługujących posiadaną kartę). 

Procesory kart graficznych i CUDA 

8 

## GPU filozofia architektury (1) 

Każdy moduł przetwarzający (osnowa) jest procesorem wielowątkowym z wieloetapowym potokiem przetwarzania realizującym operacje stało, zmiennoprzecinkowe i logiczne oraz dostępy do pamięci dla przetwarzanych wątków. 

Przetwarzanie GPU jest skoncentrowane na obliczeniach i przepustowości, stosowana metodologia: przerwanie przetwarzania wiązki wątków na czas oczekiwania na dane, w tym czasie obliczana inna wiązka wątków. 

Przetwarzanie CPU jest zorientowane na redukcję opóźnienia i zapełnienie potoków przetwarzania, stosowana metodologia: dążenie do wysokich współczynników trafień i efektywnej predykcji rozgałęzień kodu, dynamiczna zmiana kolejności instrukcji. 

Procesory kart graficznych i CUDA 

9 

## GPU filozofia architektury (2) 

Stopień wykorzystania struktur logicznych układu scalonego przez jednostki funkcjonalne CPU i GPU. ALU- jednostki arytmetyczno-logiczne 

W GPU znacznie więcej - niż w CPU – zasobów (tranzystorów) jest wykorzystywanych do implementacji ALU, niż do sterowania przetwarzaniem  i dla . pamięci podręcznej Efekt:  wymaganie na większą niż w CPU przewidywalność w dostępie do danych i przepływie sterowania dla efektywnych programów. Wymaganie złagodzone dużą liczba wątków i prędkością przełączeń wiązek wątków. 

Procesory kart graficznych i CUDA 

10 

## Równoległość zadań a równoległość danych 

- Równoległość zadań 

   - Niezależne procesy z niewielką ilością komunikacji 

   - Łatwa do implementacji: 

- współczesne systemy operacyjne w komputerach z pamięcią 

- współdzieloną  + OpenMP 

- Równoległość danych (GPU) 

   - wiele jednostek danych na których realizowane mają być te same 

   - obliczenia, 

   - brak globalnych zależności między danymi w poszczególnych 

   - krokach obliczeń, (lokalne zależności) 

   - możliwość wykorzystania wielu jednostek przetwarzających 

- : konieczność 

- to często przeprojektowania tradycyjnych 

- algorytmów i ograniczenie zakresu zadań do podatnych obliczeń (zapewniających efektywność)  w tym rodzaju równoległości przetwarzania. 

Procesory kart graficznych i CUDA 

11 

## GPU - filozofia architektury (4) 

## CPU 

- szybkie pamięci podręczne (nadają się do algorytmów z ponownym wykorzystaniem 

- danych) 

   - wiele różnych procesów/wątków 

- wysoka efektywność przetwarzania  pojedynczego wątku (warunek - lokalność 

- dostępów do danych) 

## GPU - PKG 

   - wiele jednostek wykonawczych, 

- efektywny dostęp do pamięci urządzenia (pamięć globalna- opóźnienie, pamięć 

- współdzielona, pamięć podręczna) 

   - realizacja tego samego kodu na wielu elementach danych, 

- wysoka przepustowość przetwarzania dla wielu obliczeń równoległych (warunek – 

- jednakowe operacje dla wiązki wątków) 

Zatem: 

- CPU właściwe dla równoległości zadań 

- GPU właściwe dla równoległości danych 

Procesory kart graficznych i CUDA 

12 

## Szeregowanie przetwarzania na procesorach kart graficznych 

1. Każdy **blok** wątków zostanie przydzielony do przetwarzania na SM, potencjalnie więcej niż jeden **blok** ,  lecz liczba **bloków** ograniczona zasobami SM. 

2. SM realizuje obliczenia wiązek wątków pochodzących z przydzielonych **bloków wątków** , pozostałe wiązki **bloków** przydzielonych do SM oczekują na swoją kolej lub dane. 

3. Zwolnienie zasobów przydzielonych do **bloku** – rejestry, pamięć - następuje po zakończeniu przetwarzania **bloku** – daje możliwość przydziału zasobów do innego **bloku** i uruchomienia jego obliczeń. 

Procesory kart graficznych i CUDA 

13 

## Szeregowanie wątków w ramach bloków wątków  i jednostek osnów w SMP 

Przykładowa kolejność dotyczy przetwarzania dla jednego multiprocesora z jedną osnową, **wiązki** kolejno przetwarzane na rysunku są: 

**wiązka** 1 **bloku** 1, **wiązka** 1 **bloku** 2, **wiązka** 1 **bloku** 3, **wiązka** 2 **bloku** 3… TB1, W1 stall to  okres utknięcia (oczekiwanie na dane) **wiązki** W1 **bloku** B1 

Liczba jednocześnie przetwarzanych **wiązek** (każda składa się z <=32 wątków) na karcie jest zależna od zapotrzebowania (grid), liczby osnów w multiprocesorach oraz liczby multiprocesorów. 

Procesory kart graficznych i CUDA 

14 

## Kernel jest realizowany przez grid i wiązki wątków: 

– wszystkie wątki otrzymują ten sam kod 

– Każdy wątek  posiada unikalny w gridzie identyfikator  używany do obliczenia wykorzystywanego adresu pamięci i sterowania przebiegiem obliczeń. 

Wątki i ich 

**==> picture [208 x 12] intentionally omitted <==**

**----- Start of picture text -----**<br>
1 2 3 4 5 6 7 8<br>**----- End of picture text -----**<br>


## identyfikatory  - threadID 

… 

float x = input[threadID]; 

Przykład kodu kernela: 

float y = func(x); output[threadID] = y; 

… 

Procesory kart graficznych i CUDA 

15 

## Model pamięci karty – CUDA 

Możliwe dostępy do pamięci w ramach kodu: Kernel (wątki dla PKG) 

- R/W  rejestru w ramach wątku (lokalnie – szybki dostęp) 

- R/W pamięci prywatnej wątku (w pamięci globalnej  karty – powolny dostęp) 

- R/W pamięci współdzielonej w ramach **bloku wątków** (szybki dostęp) 

- 

   - R/W pamięci globalnej w ramach gridu (w pamięci globalnej  karty – powolny dostęp) 

- odczyt pamięci  wartości stałych  (constant) 

- w ramach gridu 

**Kod komputera dostępowego** (host) 

- R/W pamięci globalnej i pamięci stałych 

Procesory kart graficznych i CUDA 

16 

## Struktura pamięci systemu CPU-GPU 

Kod CPU zarządza pamięcią GPU - alokacja, zwolnienie, kopiowanie danych pomiędzy pamięciami: host do device oraz device do host. 

Procesory kart graficznych i CUDA 

17 

## Operacje na pamięci GPU – przygotowanie/obsługa danych przez proces CPU 

cudaMalloc(void ** pointer, size_t nbytes) cudaMemset(void * pointer, int value, size_t count) 

cudaFree(void* pointer) 

int n = 1024; int nbytes = 1024*sizeof(int); int *a_d; cudaMalloc( (void**)&a_d,  nbytes ); cudaMemset( a_d, 0, nbytes); 

//wskaźnik na obszar danych w GPU //alokacja danych w pamięci GPU //zerowanie obszaru pamięci karty 

//teraz możliwe przetwarzanie przy użyciu zaalokowanych danych – kod dla wątków cudaFree(a_d); 

//funkcje blokujące przetwarzanie kodu procesu CPU 

Procesory kart graficznych i CUDA 

18 

## Kopiowanie daych CPU - GPU 

**cudaMemcpy** ( void *dst, void *src, size_t nbytes, enum cudaMemcpyKind direction); 

# direction określa kierunek transferu danych 

• cudaMemcpyHostToDevice • cudaMemcpyDeviceToHost • cudaMemcpyDeviceToDevice 

Funkcja ta **blokuje** przetwarzanie wątku CPU, do momentu wykonania zadania. 

Procesory kart graficznych i CUDA 

19 

## Przykład kodu transferu danych 

## kod dla CPU 

int main(void) { 

float *a_h, *b_h;  // host data float *a_d, *b_d;  // device data int N = 14, nBytes, i ; nBytes = N*sizeof(float); a_h = (float *)malloc(nBytes); b_h = (float *)malloc(nBytes); cudaMalloc((void **) &a_d, nBytes); cudaMalloc((void **) &b_d, nBytes); for (i=0, i<N; i++) a_h[i] = 100.f + i; cudaMemcpy(a_d, a_h, nBytes, cudaMemcpyHostToDevice); 

cudaMemcpy(b_d, a_d, nBytes, cudaMemcpyDeviceToDevice); cudaMemcpy(b_h, b_d, nBytes, cudaMemcpyDeviceToHost); for (i=0; i< N; i++) assert( a_h[i] == b_h[i] ); 

free(a_h); free(b_h); cudaFree(a_d); cudaFree(b_d); return 0; } 

Host Device a_h a_d b_h b_d 

Procesory kart graficznych i CUDA 

20 

## Kwalifikatory funkcji CUDA 

Kernel określony za pomocą:            __global__ 

- Funkcja wywoływana w kodzie host i wykonywana w device, musi: 

   - zwracać void, posiadać stałą liczbę argumentów 

   - • argumenty automatycznie kopiowane z CPU do GPU 

- nie może: 

   - być rekursywna i 

   - odwoływać się do pamięci CPU (ograniczenie nieaktualne) 

Inne kwalifikatory: 

__device__ 

- Funkcja wywoływana w kodzie device i wykonywana w device. 

- __host__ 

- Funkcja wywoływana i realizowana na host 

Procesory kart graficznych i CUDA 

21 

## Wywołanie kernela - parametry konfiguracyjne 

## 1. Dla PKG (CUDA) występuje zmodyfikowana składnia wywołania funkcji 

nazwa_funkcji <<<dim3 opis_gridu , dim3 opis_ **bloku** >>> (parametry_kernela); 

2. Konfiguracja uruchomienia określona jest poprzez  „<<< >>>” 

3. opis_gridu – struktura oznacza: liczbę wymiarów i wielkość gridu (tj. rozmiary) podane w jednostkach **bloku** , max 2(3) wymiary – x,y,z liczba **bloków** .x * 

uruchomionych w grid wynosi opis_gridu opis_gridu.y 

4. opis_ **bloku** – struktura oznacza: liczbę wymiarów i wielkość **bloku** (tj. rozmiary) w wątkach, max 3 wymiary bloków – x,y,z liczba wątków na blok wynosi  zatem opis_ **bloku** .x * opis_ **bloku** .y * opis_ **bloku** .z 

5. Kompilator zamienia to wywołanie w blok kodu, który zostaje  skonfigurowany (ustalona struktura bloków i liczba wątków) i zostanie uruchomiony na PKG asynchronicznie względem obliczeń na CPU (sterowanie wraca do kodu CPUhost, mimo że obliczenia się nie zakończyły/nie rozpoczęły - czekają). 

Procesory kart graficznych i CUDA 

22 

## Wywołanie kernela - przykłady 

dim3 grid, block; 

grid.x = 2; grid.y = 4; block.x = 8; block.y = 16; nazwa_kernela<<<grid, block>>>(...); 

Nie określone wartości typu dim3 zostają automatycznie zainicjowane do wartości 1. dim3 grid(2,4), block(8,16);  // to samo za pomocą funkcji tworzącej uwaga na kolejność podawania rozmiarów w wymiarach - z,y,x !!! nazwa_kernela<<<grid, block>>>(...); // 8*128=1024 wątki 

nazwa_kernela<<<32,512>>>(...); 

// 1 wymiarowy grid - 32 **bloki** , jednowymiarowy **blok wątków** po 512 wątków 

Procesory kart graficznych i CUDA 

23 

## Zmienne automatyczne konfiguracji – wątek poznaje swój ID i określa swoją pracę 

Wszystkie funkcje __global__ i  __device__ mają dostęp do automatycznie zdefiniowanych zmiennych o następujących nazwach i typie : dim3 gridDim;         // ile **bloków** w wymiarze gridDim.x, gridDim.y dim3 blockDim;         // mówi ile wątków w wymiarze blockDim.x ... dim3 blockIdx;            //id bieżącego bloku - blockIdx.x <= gridDim.x-1 dim3 threadIdx ; //id bieżącego wątku - threadIdx.x <= blockDim.x-1 Nie można przyporządkowywać wartości zmiennych automatycznych i pobierać adresu, wykorzystywane są np. do adresowania pamięci i określania zakresu pracy dla wątku. 

Procesory kart graficznych i CUDA 

24 

## Zmienne automatyczne  konfiguracji przykłady 

# Dla **jednowymiarowego** gridu i **bloku** o parametrach: blockIdx.x, blockDim.x, threadIdx.x globalny identyfikator wątku wyliczony wg wzoru: 

- blockIdx.x*blockDim.x + threadIdx.x 

Liczba wątków dowolnego gridu: 

- gridDim.x *gridDim.y *gridDim.z*blockDim.x*blockDim.y*blockDim.z 

Procesory kart graficznych i CUDA 

25 

## Inkrementacja tablicy porównanie kodu CPU-GPU 

program CPU 

void inc_cpu(int *a, int N) 

{ 

int idx; 

program CUDA __global__ void inc_gpu(int *a, int N) { int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx < N)  a[idx] = a[idx] + 1; 

for (idx = 0; idx<N; idx++)                  //grid i **blok** jednowymiarowe bo takie dane a[idx] = a[idx] + 1; } } int main() 

int main() 

{ … 

inc_cpu(a, N); 

} 

{ … 

dim3 dimBlock (blocksize); 

dim3 dimGrid( ceil( N / (float)blocksize)  ); inc_gpu<<<dimGrid, dimBlock>>>(a, N); 

}     // „sufit” dla uzyskania wystarczającej liczby wątków 

Procesory kart graficznych i CUDA 

26 

## Określniki rodzaju zmiennych (kernel) 

__device__ Zmienne przechowywane w pamięci globalnej (duża pamięć, długi czas dostępu, buforowanie danych w pp od CC 2.0), alokowana przez cudaMalloc, dostępna dla wszystkich wątków, przez czas życia aplikacji. 

__shared__ 

Zmienne przechowywane w pamięci współdzielonej SM (krótki czas dostępu), dostępne przez wątki tego samego **bloku** , dostępne w czasie istnienia **bloku** , jedna kopia obiektu na **blok wątków** , rozmiar specyfikowany przy kompilacji lub w konfiguracji uruchomienia, synchronizacja (__syncthreads()) jest konieczna do uzyskania w wątku (jeśli będzie odczyt) obrazu zgodnego z operacjami zapisu wykonanymi przed synchronizacją w ramach innych wątków **bloku** , dane są niedostępne z poziomu CPU. 

Deklaracja zmiennej jako _volatile_ **zapewnia** dostępy do pamięci w kodzie (synchronizacja obrazów pamięć - wątek). 

Procesory kart graficznych i CUDA 

27 

## Określniki rodzaju zmiennych (kernel) 

__constant__ Globalne zmienne przechowywane w pamięci GPU, GPU odczyt, CPU API odczyt/zapis 

bez określnika 

Zmienne lokalne wątku (typy skalarne i wbudowane typy wektorowe) przechowywane w rejestrach lub w pamięci globalnej – ten obszar to – „local memory” (gdy się nie mieszczą – ograniczone zasoby SM). 

Procesory kart graficznych i CUDA 

28 

## Użycie pamięci współdzielonej 

## Rozmiar znany podczas kompilacji 

## Rozmiar znany przy wywołaniu 

__global__ void kernel(…) {  … __shared__ float sData[256]; … } int main(void) {… kernel<<<nBlocks,blockSize>>>(…); … } 

__global__ void kernel(…) {… extern __shared__ float sData[]; … } int main(void) {… int smBytes = blockSize*sizeof(float); kernel<<<nBlocks, blockSize, smBytes>>>(…); } 

Procesory kart graficznych i CUDA 

29 

## Architektury kart graficznych NVIDIA 

|**Nazwa architektury**|**Compute Capability**|
|---|---|
|Tesla(max CUDA 6)|1.0-1.3|
|Fermi(max CUDA 8)|2.0-2.1|
|Kepler|3.0-3.7|
|Maxwell|5.0 5.2 5.3|
|Pascal|6.1 6.2|
|Volta|7.0 7.2|
|Turing|7.5|
|Ampere|8.0 8.6|



Procesory kart graficznych i CUDA 

30 

## Pascal - Compute Capability 6.1 dostępny na laboratorium przez sieć 

- 20 SM – 128 rdzeni CUDA i 32 SFU, 4 układy szeregowania wiązek 

- Pp L1 i pamięć współdzielona konfigurowalne rozmiarem – suma wielkości 98304 B na SM 

- 96KB pamięci współdzielonej na SM – nasze karty bez L1 

- Pamięć podręczna L2 współdzielona dla wszystkich SM (dostęp do „pamięci globalnej” i „pamięci lokalnej”) – 2MB 

- • Pamięć globalna – 8 GB 

- Karta na laboratorium: pamięć współdzielona – 98304 B na SM/ 49152 B na blok wątków 

Pamięć globalna i współdzielona – organizacja logiczna dostępu jak w CC 3.X – łączenie dostępów wiązki do pamięci globalnej  i banki pamięci współdzielonej 

Procesory kart graficznych i CUDA 

31 

## NVIDIA GeForce GTX 1080 

CUDA Driver Version / Runtime Version CUDA Capability Major/Minor version number: Total amount of global memory: (020) Multiprocessors, (128) CUDA Cores/MP: GPU Max Clock rate: Memory Clock rate: Memory Bus Width: L2 Cache Size: Total amount of constant memory: Total amount of shared memory per block: Total shared memory per multiprocessor: Total number of registers available per block: Maximum number of threads per multiprocessor: Maximum number of threads per block: Max dimension size of a thread block (x,y,z): Max dimension size of a grid size (x,y,z): 

12.2 / 12.5 6.1 8112 MBytes 2560 CUDA Cores 1734 MHz (1.73 GHz) 5005 Mhz 256-bit 2097152 bytes 65536 bytes 49152 bytes 98304 bytes 65536 2048 1024 (1024, 1024, 64) (2147483647, 65535, 65535) 

Procesory kart graficznych i CUDA 

32 

## NVIDIA GeForce GTX 1080 

Concurrent copy and kernel execution:          Yes with 2 copy engine(s) 

Run time limit on kernels: No Integrated GPU sharing Host Memory: No Support host page-locked memory mapping: Yes Alignment requirement for Surfaces: Yes Device supports Unified Addressing (UVA): Yes Device supports Managed Memory: Yes Device supports Compute Preemption: Yes Supports Cooperative Kernel Launch: Yes Supports MultiDevice Co-op Kernel Launch: Yes 

Procesory kart graficznych i CUDA 

33 

## Nowe funkcje w klasach zgodności obliczeniowych 

|**CC**|**Wprowadzona funkcja**|
|---|---|
|Od 1.3|Obliczenia podwójnej precyzji|
|Od 1.0 – 2.0|Operacje atomowe na pamięci globalnej i współdzielonej|
|Od 2.0|Współbieżna realizacja kerneli na karcie (16 -128)|
|Od 3.0|Warp schuffle functions – funkcje wymiany wartości zmiennych<br>między wątkami wiązki|
|Od 3.0|Unified Memory - jednorodna adresacja danych w GPUs i CPU|
|Od 3.5|Dynamic parallelism – wielopoziomowa równoległość przetwarzania,<br>uruchamianie kerneli z poziomu device i/lub host|
|Od 6.0|Operacje atomowe na danych w pamięci globalnej i współdzielonej|
|Od 7.0|Rdzenie tensorowe|
|Od 7.0|Mieszanej precyzji funkcje wiązek dla tablic|



Procesory kart graficznych i CUDA 

34 

## Wartości parametrów technicznej specyfikacji CUDA  dla CC 3.5 do 8.7 

|**Opis wielkości**|**wartość**|
|---|---|
|Współbieżne kernele|16 -128|
|Max liczba wymiarowości gridu,**bloku**|3, 3|
|Max rozmiar gridu w wymiarze x,y,z|2exp31 -1, 65535, 65535|
|Max rozmiar**bloku**w wymiarze x,y,z|1024,1024,64|
|Max liczba wątków w**bloku**|1024|
|Max liczba**bloków**na SM|16, 32|
|Max liczba**wiązek**na SM|64,32,48|
|Max liczba wątków na SM|2048, 1024,1536|
|Liczba rejestrów na SM|64 K, 128K|
|Max liczba rejestrów na wątek|255|
|Max pamięci współdzielonej (PW) na SM, na**blok**|48 K – 164K|
|Liczba banków PW|32|



Procesory kart graficznych i CUDA 

35 

## Szeregowanie przetwarzania 

1. Poszczególne **bloki** wątków są rozdzielane do przetwarzania na SM, potencjalnie więcej niż jeden **blok** _w SM_ ,  lecz <= 32 **bloki** (równocześnie) 

2. SM realizuje **jednoczesne** obliczenia  dla wiązek, których liczba jest  ograniczona liczbą osnów – utworzonych z jednostek wykonawczych w SM:  128 ALU i 32 SFU, pozostałe wiązki  oczekują na swoją kolej (dostępne osnowy) lub dane. SM przetwarza wiązki przydzielonych **bloków** do końca. 

3. Zwolnienie zasobów SM przydzielonych do **bloku** – rejestry, pamięć - następuje po zakończeniu przetwarzania **bloku** – daje możliwość przetwarzania kolejnego **bloku** . 

Procesory kart graficznych i CUDA 

36 

## Zasady optymalizacji algorytmu dla  GPU (1) 

1. Algorytm oparty na niezależnej równoległości przetwarzania. 

2. Maksymalizacja intensywności obliczeń arytmetycznych. 

3. Miara intensywności  obliczeń to  współczynnik CGMA (Compute to Global Memory Access ratio) czyli liczba (niezbędnych) operacji na danych dzielona przez  liczbę umożliwiających  te operacje dostępów do pamięci globalnej (im większe tym lepiej) 

- Możliwe jest że ponowne obliczenia będą tańsze (szybsze) niż pobranie z pamięci, gdyż GPU dostarcza użytkownikowi przede wszystkim wiele ALU, a „nie koniecznie” szybkiej pamięci. 

- 4. Unikać kosztownych transferów do pamięci CPU-GPU. 

Procesory kart graficznych i CUDA 

37 

## Zasady optymalizacji algorytmu dla GPU (2) 

5. Minimalizacja użycia zasobów przez wątek dla umożliwienia wielu **blokom** wątków aktywności w ramach SM. 

   - Zapewnienie wystarczającej ilości pracy osnowom poprzez zapewnienie dużej liczby wiązek przydzielonych do SM 

6. Optymalizacja dostępów do danych do pamięci globalnej dla wykorzystania maksymalnej przepustowości pamięci (inna niż w CPU!) . 

7. Optymalizacja kodu dla maksymalizacji prędkości obliczeń (np. rozwijanie pętli – usuwanie instrukcji sterujących). 

Procesory kart graficznych i CUDA 

38 

## Optymalizacja dostępu do pamięci – zasady 

- Dostęp do pamięci globalnej wątków osnowy może być zrealizowany jako jedna transakcja z pamięcią czyli przesłanie ciągłego bloku danych magistralą danych (możliwe że w wielu kolejnych porcjach)  (dostępy łączone,  wym. „kow·uh· **lest”** ) 

- Coalesced vs. Non-coalesced – znaczne różnice w czasie dostępu, niełączone  dostępy  wymagają  wielu kolejnych transferów zamiast  1 

- • Unikanie konfliktów dostępu do tych samych banków w pamięci współdzielonej (dostępy równoczesne (czyli realizowane przez osnowę) powinny być obsługiwane przez różne banki pamięci współdzielonej – kolejne w pamięci współdzielonej  słowa 4 bajtowe  należą do różnych 32 banków. 

Procesory kart graficznych i CUDA 

39 

## Łączenie dostępów dla CC 5.0 

Dane pobierane z pamięci globalnej są buforowane w pamięci podręcznej L2 wspólnej  dla wszystkich SM. Żądania z wiązki są odwzorowane na linie pamięci podręcznej L2 (32 bajty) i zaspokajane z pamięci podręcznej  (transakcje 32 bajtowe)  lub globalnej transakcje 128 bajtowe. 

Procesory kart graficznych i CUDA 

40 

## Dostęp do pamięci globalnej równoległy odczyt/zapis  bloku danych 

**==> picture [150 x 132] intentionally omitted <==**

Blok wątków 32x32 Tablica np. 320x320 Wiązka 32 wątki Dostęp łączony – np. 32 sąsiednie słowa 4 bitowe 

**==> picture [361 x 299] intentionally omitted <==**

Procesory kart graficznych i CUDA 

41 

## Dostęp do pamięci globalnej równoległy odczyt/zapis  bloku danych 

**==> picture [150 x 132] intentionally omitted <==**

Blok wątków 32x32 Tablica np. 320x320 Wiązka 32 wątki Brak łączenia dostępu – np. 32 słowa 4 bitowe oddalone od siebie o  320 słowa wiersza 

**==> picture [361 x 299] intentionally omitted <==**

Procesory kart graficznych i CUDA 

42 

## Dostęp do pamięci globalnej równoległy odczyt/zapis  bloku danych 

**==> picture [139 x 96] intentionally omitted <==**

Blok wątków 8x8 Tablica np. 320x320 Wiązka 32 wątki Dostęp częściowo łączony – np. 4 paczki po 8 sąsiednich słów 4 bitowych. 

**==> picture [361 x 299] intentionally omitted <==**

Procesory kart graficznych i CUDA 

43 

## Dostęp do pamięci globalnej równoległy odczyt/zapis  bloku danych 

**==> picture [139 x 110] intentionally omitted <==**

Blok wątków 8x8 Tablica np. 320x320 Wiązka 32 wątki Dostęp częściowo łączony – 4 sąsiednie kolumny - np. 8 paczek po 4 sąsiednie słowa 4 bitowe. 

**==> picture [361 x 299] intentionally omitted <==**

Procesory kart graficznych i CUDA 

44 

## Zalety pamięci współdzielonej **bloku** wątków (w SM) 

- Około 2 rzędy wielkości szybszy czas dostępu do pamięci współdzielonej niż  czasu dostępu  do pamięci globalnej. 

- Możliwość  szybkiej współpracy wątków **bloku** (wymiana danych przy 

- użyciu pamięci współdzielonej) . 

- Użycie grupy  wątków do załadowania danych z PG do PW (jeden dostęp) i wykonanie obliczeń (wiele dostępów) na danych współdzielonych przez wszystkie „chętne” wątki **bloku** ;  mechanizm analogiczny do pamięci podręcznej,  lecz pamięć zarządzana dostępem  wprost w kodzie. 

- Użycie PW do zapobieżenia niepołączonym dostępom do PG 

   - Etapy pobrań  lub  zapisu przy użyciu  pamięci współdzielonej  realizowane dla „uporządkowania adresowania” nie dających się połączyć dostępów (np. wynikających z algorytmu). 

Procesory kart graficznych i CUDA 

45 

## Dostęp do pamięci współdzielonej równoległy odczyt/zapis  bloku danych 

**==> picture [150 x 132] intentionally omitted <==**

Blok wątków 32x32 Tablica np. 64x64 słowa 4 bajtowe Wiązka 32 wątki Dostęp bez konfliktów banków  – np. 32 sąsiednie słowa 4 bitowe pochodzą z różnych  banków pamięci 

**==> picture [298 x 299] intentionally omitted <==**

Procesory kart graficznych i CUDA 

46 

## Dostęp do pamięci współdzielonej równoległy odczyt/zapis  bloku danych 

**==> picture [139 x 96] intentionally omitted <==**

Blok wątków 8x8 Tablica np. 32x32 Wiązka 32 wątki 8 razy dostęp z poczwórnym konfliktem banków, ze względu na długość wiersza kolumna macierzy jest dostępna przez ten sam bank pamięci – 32 wątki obsługiwane przez 8 banków pamięci współdzielonej. 

**==> picture [255 x 199] intentionally omitted <==**

Procesory kart graficznych i CUDA 

47 

## Dostęp do pamięci współdzielonej równoległy odczyt/zapis  bloku danych 

**==> picture [139 x 96] intentionally omitted <==**

Blok wątków 8x8 Tablica np. 33x33 Wiązka 32 wątki ze względu na długość wiersza słowa w tej samej kolumnie i kolejnym wierszu pochodzą z kolejnych banków pamięci – 9 konfliktów (2,3 lub 4 wątki - dostęp do tego samego banku) 

**==> picture [255 x 199] intentionally omitted <==**

3,4,5,6,7,8,9,10 4,5,6,7,8,9,10,11 5,6,7,8,9,10,11,12 6,7,8,9,10,11,12,13 

Procesory kart graficznych i CUDA 

48 

## Dostęp do pamięci współdzielonej równoległy odczyt/zapis  bloku danych 

**==> picture [150 x 132] intentionally omitted <==**

**==> picture [298 x 299] intentionally omitted <==**

Blok wątków 32x32 Tablica np. 65x65 Wiązka 32 wątki Ze względu na rozmiar tablicy słowa tej samej kolumny i kolejnego wiersza pochodzą z kolejnego banku – 32 słowa z różnych 32 banków – brak konfliktów. 

Procesory kart graficznych i CUDA 

49 

## Dostęp do pamięci współdzielonej równoległy odczyt/zapis  bloku danych 

**==> picture [178 x 214] intentionally omitted <==**

**==> picture [139 x 96] intentionally omitted <==**

Blok wątków 8x8 Tablica np. 36x36 Wiązka 32 wątki Słowa z tej samej kolumny i kolejnego wiersza pochodzą z banków x oraz x+4 – mimo kolumnowego dostępu  do danych brak konfliktu banków 

|4<br>8<br>12<br>16<br>20<br>24<br>28<br>0|5<br>9<br>13<br>17<br>21<br>25<br>29<br>1|6<br>10<br>14<br>18<br>22<br>26<br>30<br>2|7<br>11<br>15<br>19<br>23<br>27<br>31<br>3|
|---|---|---|---|



Procesory kart graficznych i CUDA 

50 

Synchronizacja przetwarzania wątków w SM `void __syncthreads();` 

- **bloku** 

- synchronizacja wątków , 

- **bloku** 

- funkcja wprowadza w kod barierę dla wątków , 

- używana do zapobiegnięcia wyścigowi (dla wątków bloku)  w dostępie do pamięci współdzielonej i globalnej, 

- musi wystąpić w wykonywanym kodzie wszystkich wątków **bloku** , 

- niepotrzebna dla **bloków** <=  32 - pojedynczych wiązek wątków – synchronizowane automatycznie, gdyż są wykonywane przez osnowę, 

od CUDA ver. 9 dostępne rozszerzenie modelu programowania - Cooperative grups – pozwala na tworzenie grup wątków w ramach **bloku** , gridu i wielu gridów dla ich synchronizacji i współpracy (funkcje grupowe)   por. CUDA C++ Prog. Guide 

Procesory kart graficznych i CUDA 

51 

## Synchronizacja przetwarzania wątków w SM dla CC od 2.x 

```
int__syncthreads_count(intwyrazenie);
```

   - Realizuje zadania  __syncthreads() lecz dodatkowo zwraca wynik będącą liczbą wątków w ramach których wyrażenie zostało ocenione na <>0 ; inne warianty: 

- `int` __ `syncthreads_and(int wyrazenie);` 

- • wartość funkcji <> 0 gdy dla wszystkich wątków wyrażenie <>0 , 

```
int__syncthreads_or(intwyrazenie)
```

- wartość funkcji <> 0 gdy dla co najmniej jednego wątku wyrażenie <>0 

```
void__syncwarp(unsignedmask)
```

- bariera synchronizacyjna wątków wiązki (warp) wskazanych w masce (32 pola) za pomocą 1 

Procesory kart graficznych i CUDA 

52 

## Bariera pamięci 

Model programowania CUDA zakłada słaby model spójności pamięci powodujący że kolejność w jakiej obserwowane są zapisy danych w pamięci (PW, PG, PO-stałej lokacji, PG-innych device) przez wątki, nie konieczne jest kolejnością wystąpienia tych zapisów w kodzie. Wartości w pamięci podręcznej L1 (zapisane) nie muszą być spójne z wartościami L1 innych SM i L2. Spójność danych zapewnia operacja atomowa realizowana w oparciu o pp L2. 

Bariera pamięci porządkuje kolejność dostępów do pamięci - wpierw wykonane zostaną dostępy sprzed bariery - zarówno odczyty jak i zapisy. 

Bariera pamięci **nie** wymusza odczytów z  pamięci – wartości zmiennej mimo wystąpienia bariery mogą być pobierane z prywatnego obrazu zmiennej – wyniku wcześniejszego odczytu (pomaga deklaracja zmiennej z dyrektywą volatile). 

- `_threadfence_block(); _threadfence(); _threadfence_system();` dotyczą wszystkich pamięci, lecz są ograniczone zakresem działania odpowiednio do grup wątków: wątków bieżącego bloku, wątków  karty(device), wątków wszystkich  kart systemu. 

## Przykład użycia bariery pamięci: 

- poinformowanie o gotowości danych po barierze pamięci która następuje po udostępnieniu: 

- kolejność realizowanych operacji to: udostępnienie danych  - bariera pamięci – informacja o gotowości danych 

- w tym rozwiązaniu informacja o fakcie udostępnienia danych zostanie uwidoczniona dopiero po udostępnieniu tych danych. 

Procesory kart graficznych i CUDA 

53 

## Bariera pamięci – przykład 1 kod bez bariery 

```
__device__ intX=1,Y=2; //deklaracja zmiennej w PG
__device__ voidwriteXY(); //funkcja 1
{ X=10; Y=20;}
```

`__device__ void readXY(); //funkcja 2 { int B=Y; int A=X;}` Pytanie: B? A? 

Różne funkcje są realizowane przez dwa wątki jednokrotnie. Ze względu na brak wymuszenia wzajemnej kolejności odwołań do pamięci - A,B mogą mieć wartości dowolne z zakresu 1,2; 1,20; 10,2; 10,20; (wszystkie obrazy pamięci są możliwe, a kolejność dostępu do tych obrazów jest dowolna – brak bariery kolejnościowej na danych po ich deklaracji) 

Procesory kart graficznych i CUDA 

54 

## Bariera pamięci – przykład 2 

```
__device__ intX=1,Y=2;
```

```
__device__ voidwriteXY();//funkcja 1
```

```
{ X=10; __threadfence();Y=20;}
```

```
//wpierw zapis 10, a potem zapis 20
```

```
__device__ voidreadXY();//funkcja 2
```

`{ int B=Y; __threadfence(); int A=X;} //wpierw odczyt do B, a potem odczyt do A` Pytanie: B? A? 

X=1, Y=2, X=10,  Y=20,  kolejność zdarzeń zapisu B=Y, A=X kolejność zdarzeń odczytu 

Wszystkie  permutacje A(X), B(Y) są możliwe 2,1 2,10 20,10 oprócz 20,1 gdyż: 

- 20 jest widoczna po 10, 

- a 20 jest wcześniej czytana. 

Procesory kart graficznych i CUDA 

55 

## Bariera pamięci – przykład 2 

```
__device__ intX=1,Y=2;
```

```
__device__ voidwriteXY();
```

```
{ X=10; __threadfence();Y=20;}
```

```
//wpierw zapis 10, a potem zapis 20
```

```
__device__ voidreadXY();
```

`{ int B=Y; __threadfence(); int A=X;} //wpierw odczyt do B, a potem odczyt do A` Pytanie: B? A? 

- Możliwe obrazy pamięci X,Y to kolejno: 1,2; 10,2; 10,20; 

- Dostęp do obrazów pamięci jest realizowany ze względu na barierę kolejno do zmiennej Y  a potem do  zmiennej X: możliwe wyniki A(X), B(Y)  to  1,2; 10,2; 10,20; 

- Ze względu na to że Y=20 będzie widoczne nie wcześniej niż X=10, a w takiej kolejności zmienne są próbkowane, niemożliwe jest aby A,B było równe  1,20. 

Procesory kart graficznych i CUDA 

56 

## Bariera pamięci – przykład 3 

Jakie możliwe (i dlaczego) są wartości A i B dla wykonania wywołań writeXY() i readXY() poniższego kodu przez różne wątki na jednej karcie GPU/CUDA? 

__device__ int X=1,Y=2; 

__device__ void writeXY(); 

{ X=10; __threadfence(); Y=20;} 

__device__ void readXY(); 

{ int B=Y; 

int A=X;}   // nieznana kolejność odczytu wartości zmiennych Y i X 

Pytanie A? B? 

- // wpierw zapis 10 a potem zapis 20, możliwe obrazy pamięci X,Y to 1,2; 10,2; 10,20; 

//jaka kolejność odczytu ? 

//kolejność odczytu nieznana - brak bariery 

Ustalając wartość zmiennych   A i B można korzystać z dowolnego podanego powyżej obrazu pamięci  lub dowolnych 2 obrazów występujących po sobie (niekoniecznie bezpośrednio)   i dlatego A i B mogą być „dowolne” - 1,2; 1,20; 10,2; 10,20. 

Procesory kart graficznych i CUDA 

57 

## Równoczesność transmisji danych (HOST DEVICE)  i obliczeń (GPU, CPU) 

- Strumień (ang. stream) = sekwencja działań (funkcji) realizowanych przy użyciu GPU 

   - Operacje z różnych strumieni mogą być realizowane równocześnie  (warunek - dostępne zasoby). 

   - Identyfikator strumienia jest używany jako argument w asynchronicznych wywołań Cuda w kodzie CPU i uruchomień funkcji kernel. 

Procesory kart graficznych i CUDA 

58 

## Synchronizacja przetwarzania CPU GPU 

Wszystkie uruchomienia funkcji kernel są asynchroniczne: 

- sterowanie wraca natychmiast do kodu CPU, możliwe jest równoczesne przetwarzanie CPU i GPU 

- funkcja kernel jest realizowana  po zakończeniu wcześniejszych wywołań CUDA (w ramach tego samego strumienia wywołań) i po wywołaniach w strumieniu 0. 

## `cudaMemcpy();` 

- funkcja jest synchroniczna, sterowanie wraca do kodu CPU po jej zakończeniu, 

- kopiowanie jest realizowane po zakończeniu wszystkich wcześniejszych wywołań CUDA (w tym samym strumieniu - 0). 

## `cudaThreadSynchronize() ;` 

- przerywa przetwarzanie kodu CPU do momentu zakończenia wcześniejszych wywołań CUDA. 

Procesory kart graficznych i CUDA 

59 

## Kolejność działań podczas współpracy CPU-GPU 

- Kolejność funkcji w kodzie 1. cudaMemcpy(); 2. Funkcja1_nie_GPU; 3. Kernel1<<<>>>(); 4. Funkcja2_nie_GPU; 5. Kernel2<<<>>>(); 6. Funkcja3_nie_GPU; 7. cudaMemcpy(); 8. Funkcja4_nie_GPU; 9. Kernel3<<<>>>(); 10. Kernel4<<<>>>(); 11. Funkcja5_nie_GPU; 12. cudaThreadSynchronize() ; 13. cudaMemcpy(): 

Kolejność rozpoczęcia wykonania -pierwsza 

>1 – po zakończeniu 1 >2 – po zakończeniu 2 >2 

>4,3 – po 4 i po 3 >4 

>5,6 >7 

>8 >9 >8 

>10,11 

>12 - po 12 

Procesory kart graficznych i CUDA 

60 

## Kolejność działań w ramach współpracy CPU-GPU 

**==> picture [681 x 48] intentionally omitted <==**

**M C G** 

**C G C M C G G C CS M** 

M – synchroniczne przesłanie danych CPU_GPU C – obliczenia CPU 

G - obliczenia GPU (w „strumieniu” zerowym) CS – synchronizacja  CPU z obliczeniami na GPU 

Przykładowa kolejność specyfikacji  działań (zadań) w kodzie źródłowym uwzględniona w sekwencji liter, strzałki określają zależności kolejnościowe występujące przy wykonywaniu zadań. 

Procesory kart graficznych i CUDA 

61 

## Równoczesność transmisji danych (HOST DEVICE)  i obliczeń (GPU, CPU) 

- Wywołania asynchroniczne funkcji API i strumienie pozwalają na równoczesność komunikacji  i obliczeń 

   - Obliczenia CPU można wykonać jednocześnie z transferem danych (CPU-GPU lub  GPU-CPU) na wszystkich typach GPU jeśli transfer jest asynchroniczny np. Cuda MemcpyAsync 

   - Obliczenia GPU można wykonać jednocześnie z transferem danych pod warunkiem: 

      - na kartach z parametrem “Concurrent copy and execution” (od zgodności 

      - obliczeniowej>= 1.1), 

      - konieczny przydział operacji  do różnych strumieni (nie należy wykorzystywać strumienia  zerowego). 

Procesory kart graficznych i CUDA 

62 

Asynchroniczna komunikacja host-device Asynchroniczne wywołania transferu host-device zwracają sterowanie natychmiast do CPU 

cudaMemcpyAsync(dst, src, size, dir, stream); 

- wymagają pamięci o stałej lokacji danych (bez wirtualizacji, alokowanej za pomocą 

- cudaMallocHost), 

- możliwość równoczesnych obliczeń CPU  i przesyłu danych, 

- wzrost efektywności komunikacji poprzez wykorzystanie pamięci o stałej lokacji. 

## Przykład: 

_cudaMemcpyAsync(a_d, a_h, size, cudaMemcpyHostToDevice, 0); kernel<<<grid, block>>>(a_d); // liczy po komunikacji – strumień zerowy obliczenia_na_CPU();_ 

_cudaThreadSynchronize(); //oczekiwanie na koniec przetwarzania GPU_ Uwaga: 0 oznacza  strumień zerowy – ten sam w którym (domyślnie) uruchamiany jest kernel 

Procesory kart graficznych i CUDA 

63 

## Asynchroniczna komunikacja host-device 

```
cudaMemcpyAsync(dst, src, size, dir, stream);
```

- wymagają pamięci o stałej lokacji danych (bez wirtualizacji), 

- alokowanej za pomocą `cudaMallocHost(),` 

- • równoczesność obliczeń CPU  i przesyłu danych, 

- wzrost efektywności komunikacji poprzez wykorzystanie wprost pamięci o stałej lokacji. 

Procesory kart graficznych i CUDA 

64 

## Asynchroniczna komunikacja host-device 

Przykład: 

_`cudaMemcpyAsync(a_d, a_h, size, cudaMemcpyHostToDevice, 0); kernel<<<grid, block>>>(a_d);` //SEKWENCYJNIE Z cudaMemcpyAsync – STRUMIEŃ 0_ 

_`obliczenia_na_CPU();` //jednocześnie z kopiowaniem i jednocześnie kernelem_ _`cudaThreadSynchronize();` //oczekiwanie na koniec przetwarzania GPU_ 

Uwaga: 0 w _cudaMemcpyAsync_ oznacza  strumień zerowy – ten sam w którym domyślnie uruchamiany jest kernel 

Procesory kart graficznych i CUDA 

65 

## Zrównoleglenie przetwarzania funkcji kernel i transferu danych HOST-GPU 

Wymagana jest własność  “Concurrent copy and execute” pola deviceOverlap parametru  cudaDeviceProp. Kernel i funkcja transferu używać muszą różnych niezerowych strumieni. Przykład: 

```
cudaStreamCreate(&stream1);
cudaStreamCreate(&stream2);
```

> _`cudaMemcpyAsync(`_ _**`a_d`**_ _`, a_h, size,cudaMemcpyHostToDevice, stream1); kernel<<<grid, block,0,stream2>>>(inne_niz_`_ _**`a_d`**_ _`_dane);`_ 

UWAGA: aby ten sam wątek mógł wywołać i realizować kernel równocześnie z kopiowaniem - transfer musi być asynchroniczny (poza strumieniem 0). 

Procesory kart graficznych i CUDA 

66 

## Przykład: wieloetapowej komunikacji równoległej z przetwarzaniem GPU (i CPU) 

_`for (i=0; i<nStreams; i++) { offset= oblicz_offset(i); cudaMemcpyAsync(a_d+offset, a_h+offset, size, dir, stream[i]); kernel<<<nBlocks, nThreads, 0,  stream[i]>>>(a_d+offset);`_ 

_}_ 

czas 

Rysunek przedstawia przebieg sekwencyjnego  i równoległego  przetwarzania  – zielony transfer danych (CPU_GPU) i czerwone przetwarzanie na GPU – dolna część wykresu obrazuje sytuację w kodzie powyżej. Linie to powiązania kolejnościowe zadań. 

Procesory kart graficznych i CUDA 

67 

## Synchronizacja przetwarzania GPU/CPU 

Wywołania związane ze strumieniem i ze zdarzeniami. **Zdarzenie: sztuczny – pusty etap przetwarzania na GPU.** 

- Zdarzenie można wprowadzić do strumienia operacji GPU : `cudaEventRecord(event, stream)` 

- zdarzenie jest zarejestrowane (ang. record) gdy GPU wykona wcześniejsze w tym strumieniu zlecenia, 

- rejestracja zdarzenia oznacza przypisanie zdarzeniu  wartości  etykiety czasowej (GPU clocktick), użyteczne dla pomiaru czasu. 

- `cudaEventSynchronize(event)` 

   - funkcja blokady  wątku CPU do momentu zarejestrowania zdarzenia 

- `cudaEventQuery(event)` 

   - funkcja bada czy zdarzenie zostało zarejestrowane, 

   - zwraca cudaSuccess lub cudaErrorNotReady, 

   - nie blokuje przetwarzania wątku  CPU. 

Procesory kart graficznych i CUDA 

68 

## Synchronizacja GPU/CPU 

- Synchronizacje dotyczą bieżącego kontekstu przetwarzania GPU: 

- `cudaThreadSynchronize()` 

   - blokuje przetwarzanie wątku CPU do zakończenia wszystkich wcześniejszych wywołań CUDA z bieżącego wątku; 

```
cudaStreamSynchronize(stream)
```

- blokuje CPU do zakończenia wszystkich wywołań CUDA dla danego strumienia  (określonego parametrem); 

`cudaStreamQuery(stream` ) 

- bada czy strumień jest pusty 

- zwraca cudaSuccess lub cudaErrorNotReady, ... 

- nie blokuje wątku CPU; 

Procesory kart graficznych i CUDA 

69 

## Funkcje atomowego uaktualniania słów w pamięci 

Dotyczą słów 32 lub 64 bitowych w PG lub PW. 

Dostępność funkcji dla typów danych (int, float,double) i  zakresu wątków zależna od CC - Compute capability. 

Wymuszają dostępy do pamięci i atomowość zmiany lokacji. Nie wymuszają szerszej (poza funkcją) kolejności wykonania dostępów w ramach kodu wątku, np. gwarantowana przez funkcję bariery pamięci. Zakres obowiązywania niepodzielności dostępu dotyczy operacji wykonywanych przez wątki określonego w wariancie  funkcji zakresu: 

- zakres-systemu- wątki programu (wątki wielu GPU i CPU) - np. `atomicAdd_system` 

- zakres-jednej karty graficznej (wątki realizowane na tej samej karcie), np. `atomic_Add` 

- zakres **bloku** (wątki tego samego **bloku** ), np. `atomic_Add_block` . 

Procesory kart graficznych i CUDA 

70 

## Funkcje atomowego uaktualniania słów w pamięci 

## Funkcje arytmetyczne: 

add, sub, exch, min, max, inc, dec, CAS - compare and swap Funckje bitowe: and, or, xor Przykłady: 

`int atomicCAS(int* adres, int wzor, in nowa)` działanie: *adres = *adres==wzor ? nowa : *adres 

`float atomicAdd(float* adres, float wartosc)` działanie: *adres =  *adres+wartość 

`int atomicAnd(int* adres, int wartosc)` działanie: *adres =  *adres AND wartość 

Funkcje zwracają dotychczasową wartość - *adres 

Procesory kart graficznych i CUDA 

71 

## Zero-copy unified memory 

Jest to rodzaj pamięci zunifikowanej (dla CPU i GPU) dla Cuda Toolkit >2.2 i kart GPU CC>=1.2 - cudaproperty.canMapHostMemory =1 Pamięć CPU  (o stałej lokacji danych)  służy jako miejsce przechowywania danych udostępnianych programowi realizowanemu zarówno na CPU jak i GPU (zbędne są wywołania cudaMemcpy()). 

Model efektywny w przypadku fizycznie zintegrowanej (wspólnej) pamięci CPU i GPU. Model wygodny dla programisty - brak potrzeby transferów danych specyfikowanych wprost w kodzie. 

Efektywne rozwiązanie przy jednorazowym dostępie, kolejny dostęp stanowi narzut czasowy. Warto ręcznie zapisać  w pamięci globalnej GPU dane odczytane (po raz pierwszy) z CPU dla uniknięcia kolejnego kosztownego dostępu. 

Pozwala na zrównoleglenie transferu wynikającego z kodu kernela i przetwarzania kernela bez użycia strumieni przetwarzania. Por. Best practices guide,  CudaToolkit v11.6.2 rozdział 9.1 

Procesory kart graficznych i CUDA 

72 

## Zero-copy unified memory wersja 1 

```
cudaGetDeviceProperties(&deviceProp, idev);
```

```
#ifCUDART_VERSION>= 2020 // CUDA RunTimeversion > 2.2
if(deviceProp.canMapHostMemory)
```

```
{
```

```
a_UA= (float*) malloc(bytes + MEMORY_ALIGNMENT);
a = (float*) ALIGN_UP(a_UA, MEMORY_ALIGNMENT);
```

```
//zapewnienie alokacji danych w pełnych  stronach pamięci,
rozmiar i wyrównanie
```

```
cudaSetDevice(idev);
```

```
cudaHostRegister(a, bytes, cudaHostRegisterMapped);
```

```
// Zablokowanie realokacji używanego obszaru danych w CPU
cudaHostGetDevicePointer((void**)&d_a, (void*)a, 0);
// Uzyskanie adresu danych CPU widocznych z poziomu kodu GPU
vectorAddGPU<<<grid, block>>>(d_a, d_b, d_c, nelem);
//użycie danych w kernelu
```

- `} //por. simpleZeroCopy.cu w ramach Cuda samples` 

Procesory kart graficznych i CUDA 

73 

## Równoczesne przetwarzanie kerneli dostępne od SM 3.0 

**Compute Capability** 3.5 3.7 5.0 5.2 5.3 6.0 6.1 6.2 7.0 7.2 7.5 8.0 8.6 8.7 32 32 32 32 16 128 32 16 128 16 128 128 128 128 Maksymalna liczba gridów jednocześnie rezydujących w urządzeniu 

- Praca na konkretnym GPU realizowana jest w ramach przestrzeni procesów GPU nazywanej kontekstem przetwarzania. 

- Z każdym wątkiem CPU zazwyczaj związany jest inny kontekst przetwarzania, proces CPU może mieć wiele powiązanych kontekstów przetwarzania. 

- Przetwarzanie wielu kontekstów nie jest równoczesne, lecz z podziałem czasu (timesliced) i wymaga przełączania kontekstu (narzuty czasowe i pamięciowe) – nie jest polecane. 

- W ramach każdego kontekstu przetwarzania mogą wystąpić równoczesne przetwarzania kerneli przydzielonych do różnych strumieni (por. równoczesność pracy na GPU). 

Procesory kart graficznych i CUDA 

74 

