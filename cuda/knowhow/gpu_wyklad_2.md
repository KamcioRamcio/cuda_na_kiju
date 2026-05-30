Programowanie CUDA informacje praktycznie i przykłady problemów obliczeniowych Na podstawie materiałów NVIDIA Rafał Walkowiak 

## Podstawowe operacje na  urządzeniu GPU 

```
cudaSetDevice()
```

- Określenie GPU i ustanowienie „kontekstu” dla GPU wykorzystywanego przez wątek CPU.  Jest to  w  GPU analog obiektu proces (dla  CPU). Alokacje pamięci DEVICE  i uruchomienia kernela będą realizowane na wybranym urządzeniu, z nim związane są strumienie i zdarzenia. Domyślnie wybrane jest urządzenie o devID =0. 

- `cudaGetDevice(&devID)` 

- służy do sprawdzenia efektu wykonania cudaSetDevice(), zwraca ewentualnie błąd. 

```
cudaDeviceReset()
```

- usuwa „kontekst” GPU używany przez wątek, wywołanie **niezbędne do** . 

- **zakończenie profilowania** 

CUDA informacje praktycznie i przykłady 

2 

## Informacja o błędach przetwarzania CUDA 

Wszystkie wywołania funkcji CUDA (oprócz uruchomienia kernela) zwracają kod błędu typu `cudaError_t cudaError_t cudaGetLastError(void)` 

- Zwraca kod ostatniego błędu (braku błędu) – do wykorzystania dla wywołań asynchronicznych CUDA i wywołań kernela 

- `char* cudaGetErrorString(cudaError_t code)` 

- Zwraca zakończony zerem ciąg znaków opisujący błąd. 

- Użycie: 

```
printf(“%s\n”, cudaGetErrorString( cudaGetLastError()));
```

- Funkcje informacyjne o systemie i karcie: 

```
cudaGetDeviceCount(),cudaGetDeviceProperties()
```

CUDA informacje praktycznie i przykłady 

3 

## Błędy uruchomienia kernela 

- Uruchomienie kernela nie zwraca kodu błędu konfuguracji i błędu uruchomienia. 

• Pobieranie błędu **konfiguracji kernela -** Wywołanie **`cudaGetLastError()`** powinno być zrealizowane dla uzyskania informacji o **błędach przeduruchomieniowych** ( parametrów, konfiguracji uruchomienia). Dla zapewnienia, że błąd zwracany przez `cudaGetLastError()` po wywołaniu kernela nie pochodzi z wcześniejszych wywołań ważne jest wyzerowanie zmiennej błędu przez wywołanie `cudaGetLastError()` przed wywołaniem kernela. • - Pobieranie błędu **obliczeń kernela -** po synchronizacji / zakończeniu kernela Wywołanie kernela jest asynchroniczne względem przetwarzania CPU, w celu odczytu aktualnych danych o błędzie należy wywołanie zsynchronizować z CPU ( **`cudaDeviceSynchronize())`** i wywołać **`cudaGetLastError()`** , aby mieć pewność, że  wywołanie  kernela się zakończyło i pobierane informacje (błąd lub powodzenie) dotyczą wywołania kernela. 

CUDA informacje praktycznie i przykłady 

4 

## Pomiar czasu obliczeń kernela 

```
cudaEvent_tstart, stop;
```

```
error =
cudaEventCreate(&start);
```

```
error =
cudaEventCreate(&stop);
```

`error = cudaEventRecord(start, 0);` //zapisywanie zdarzenia  startowego w strumieniu `kernel<<<>>>>();` // uruchomienie kernela w strumieniu 0 

`error = cudaEventRecord(stop, 0);` //zapisywanie zdarzenia  końcowego w strumieniu `error = cudaEventSynchronize(stop);` //oczekiwanie na zakończenie 

`float msecTotal = 0.0f` ; 

```
error =
cudaEventElapsedTime(&msecTotal, start, stop);
```

//dla każdego wywołania CUDA warto wykonać test poprawności realizacji `if (error != cudaSuccess)` 

```
{fprintf(stderr, ”Błąd: %s)!\n“,cudaGetErrorString(error));exit(EXIT_FAILURE);
}
```

// usunięcie zdarzeń 

```
cudaEventDestroy(start);
```

```
cudaEventDestroy(stop);
```

Zwracane wartości start, stop są mierzone w  oparciu o zegar GPU  i dlatego rozdzielczość pomiaru jest niezależna od sprzętu (CPU) i systemu operacyjnego komputera  host. 

CUDA informacje praktycznie i przykłady 

5 

## Dostęp do elementów tablic 2 wymiary 

Tablica dwu wymiarowa: 

**==> picture [116 x 119] intentionally omitted <==**

Ze względu na lokację tablic wierszami,  pozycję: j-tego elementu w i-tym wierszu tablicy określamy wzorem: i*width+j 

width 

**==> picture [608 x 38] intentionally omitted <==**

Kolejne wiersze tablicy w przestrzeni adresowej pamięci karty a[wiersz][kolumna]=a[wiersz*długość_wiersza+kolumna] 

CUDA informacje praktycznie i przykłady 

6 

## Tworzenie wiązek z bloków wątków - przykład 

- załóżmy blok wątków o wymiarach 7 na 7 

- liczba wątków bloku wynosi 49 

- MAX liczba bloków na SM (cc 1.3) =  8 

- MAX liczba wątków na SM (cc 1.3) = 1024 

- 49 wątków to 2 wiązki 

- max zajętość  SM blokami  to 8 bloków (obowiązuje gdy nie brakuje innych zasobów) 

- 8 bloków  po 2 wiązki  to razem 16 wiązek 

## Wtedy: 

- zajętość SM wiązkami wynosi 16/32 =  50%, (teoretyczna – maksymalna), 

- zajętość SM wątkami  392/1024 = 38 % (teoretyczna – maksymalna), 

- teoretyczna zajętość ze względu na brak uwzględnienia zrównoważenia (rozmiar instancji) i dostępności zasobów, 

- W efekcie podczas przetwarzania może zabraknąć wątków gotowych do zapewnienia ciągłości obliczeń (gdy dużo dostępów do pamięci globalnej - małe CGMA) 

CUDA informacje praktycznie i przykłady 

7 

## Tworzenie wiązek z wątków bloku przykład nietypowy 

**==> picture [134 x 115] intentionally omitted <==**

2 wymiarowy blok wątków 7x7 

**==> picture [627 x 103] intentionally omitted <==**

**----- Start of picture text -----**<br>
4wątki<br>3 wątki  Niewykorzystane pozycje wiązki<br>wątki<br>**----- End of picture text -----**<br>


32 wątki 

17 wątków 

Przydział wątków bloku [7X7]  do wiązek. Niewykorzystane przez wątki pozycje wiązki powodują straty przepustowości obliczeń. 

Zarezerwowane jako osnowa 32 procesory wykonują tylko 17 zamiast 32 operacji jednocześnie. 

CUDA informacje praktycznie i przykłady 

8 

## Mnożenie macierzy 

Kolejne warianty procedur: 

1. Jeden blok wątków 

2. Wiele bloków wątków (1wątek/1wynik) 

3. Wykorzystanie pamięci współdzielonej (1w/1w) 

4. Zwiększenie ilości przetwarzania między synchronizacjami (1w/1w) 

5. Wzrost ilości pracy dla wątku (skalowanie w dół przetwarzania) (1wątek/Nwyników) 

6. Zrównoleglenie transferów danych host-GPU, GPUhost z przetwarzaniem GPU 

CUDA informacje praktycznie i przykłady 

9 

## Wyznaczanie elementu macierzy na podstawie adresu początku tablic 

A * 

B       = C 

**==> picture [115 x 99] intentionally omitted <==**

**==> picture [115 x 99] intentionally omitted <==**

**==> picture [116 x 99] intentionally omitted <==**

```
for (k=0, k<width,k++)
```

```
C
[i*width+j]+=A[i*width+k]*B[k*width+j];
```

- //czyli  C[i][j]=A[i][k]*B[k,j]; 

- kod obliczeń mnożenia macierzy dla jednego wątku gdy liczy on jeden wynik 

- width – wielkość każdego wymiaru każdej macierzy 

CUDA informacje praktycznie i przykłady 

10 

## Typowy 2 wymiarowy blok wątków 

8x8=64wątki=2wiązki    16x16=256 wątków=8wiązek 32x32=1024 wątki=32wiązki 

**==> picture [86 x 73] intentionally omitted <==**

**==> picture [135 x 129] intentionally omitted <==**

1 wiązka to 8 wartości `threadIdx.x <0,7> 1 wiązka to 4 wartości threadIdx.y np <0..3><4..7>` 

1 wiązka to 16 wartości `threadIdx.x <0,15>` 

```
1 wiązka to 2
wartości
threadIdx.y
np
<0..1><2..3>
```

Wiązka realizowana równocześnie to wiele wartości `threadIdx.x i niewiele wartości threadIdx.y` 

**==> picture [307 x 283] intentionally omitted <==**

1 wiązka to 32 wartości `threadIdx.x <0,31> 1 wiązka to 1 wartość threadIdx.y np 0,1,2,3..` 

CUDA informacje praktycznie i przykłady 

11 

## **Mnożenie macierzy  PKG wer.1- 1 blok** 

```
__global__ void MatrixMulKernel_1(float* Ad,float* Bd, float* Cd, int
WIDTH)
```

{ 

`int tx = threadIdx.x;` //nr kolumny liczonego elementu `int ty = threadIdx.y;` //nr wiersza liczonego elementu 

```
float C_local= 0;
for (int k = 0; k < WIDTH; ++k)
```

- { `float A_d_element = Ad[ty * WIDTH + k];` //wszystkie elementy wiersza ty po kolei `float B_d_element = Bd[k * WIDTH + tx];` //wszystkie elementy kolumny tx po kolei `C_local += A_d_element * B_d_element;` 

} 

`Cd[ty * WIDTH + tx] = C_local;` //zapis wyniku 

} 

- Obliczenia za pomocą jednego bloku wątków – tylko jeden SM karty wykorzystany 

- Potrzebne parametry automatyczne - tylko: threadIdx.x, threadIdx.y; blockIdx.x=blockIdx.y=0 

- – 

- Każdy wątek oblicza jeden element wyniku jeden blok więc  liczba wątków równa liczbie elementów macierzy (w zadaniu  na laboratorium wielkość macierzy dowolna gdyż dowolna jest liczba bloków). 

- Rozmiar bloku wątków równy rozmiarowi  macierzy lub więcej pracy (dodatkowa pętla po obliczanych elementach) dla każdego wątku (ilość pracy zależna od stosunku wielkości tablicy wynikowej i wielkości bloku) 

CUDA informacje praktycznie i przykłady 

12 

## Mnożenie macierzy – dostęp efektywny 

## Macierz i  blok wątków 32 x 32 

**==> picture [114 x 104] intentionally omitted <==**

**==> picture [114 x 113] intentionally omitted <==**

**==> picture [114 x 113] intentionally omitted <==**

C 

= 

**==> picture [114 x 104] intentionally omitted <==**

**==> picture [114 x 113] intentionally omitted <==**

**==> picture [114 x 126] intentionally omitted <==**

A 

**==> picture [114 x 104] intentionally omitted <==**

**==> picture [114 x 113] intentionally omitted <==**

**==> picture [129 x 113] intentionally omitted <==**

* B 

Dane jednego wątku 

Dane 32 wątków - 1 wiązka i 1 osnowa Obliczenia wiązki: Wiersz = `threadIdx.y Kolumna = threadIdx.x` 

Jednocześnie używane dane 1 wiązki A - jedna wartość B - 32 sąsiednie wartości 

A,B – pojedyncze transfery z pamięci 

CUDA informacje praktycznie i przykłady 

13 

## **Mnożenie macierzy  PKG wer.1** 

## // Położenie  zmiennych i jakość dostępu do danych w pg 

```
__global__ void MatrixMulKernel_1(float* Ad,float* Bd, float* Cd, int
WIDTH)
```

```
{int tx= threadIdx.x;intty = threadIdx.y;floatC_local= 0;
//rejestry, wątki wiązki liczą ten sam wiersz tablicy wynikowej
for (intk = 0; k< WIDTH; ++k)
```

`{ float A_d_element = Ad[ty * WIDTH+ k];` //  zazwyczaj jeden transfer – jednakowa wartość dla wszystkich wątków wiązki (jednakowe ty i k) // słabe wykorzystanie pojemności transferu 

```
float B_d_element = Bd[k * WIDTH+ tx];
```

// transfer  efektywny – dostępy są zazwyczaj  łączone gdyż sąsiednie lokacje pamięci (kolejne tx) // żądane przez ½  wiązki(wiązkę wątków) 

```
C_local+= A_d_element * B_d_element; //CGMA = 1 float/GMA
```

```
}
```

```
Cd[ty* WIDTH+ tx] = C_local; // jakość dostępu jak do Bd
```

} 

CUDA informacje praktycznie i przykłady 

14 

## **Mnożenie macierzy  PKG wer.1** 

// Położenie  zmiennych i jakość dostępu do danych w pg 

```
__global__ void MatrixMulKernel_1(float* Ad,
Cd, intWIDTH)
```

```
float* Bd, float*
```

- `{int tx = threadIdx.x;int ty = threadIdx.y;float C_local = 0;` 

- `//rejestry, wątki wiązki liczą ten sam wiersz tablicy wynikowej for (int k = 0; k < WIDTH; ++k)` 

   - `{ float A_d_element = Ad[ty * WIDTH+ k];` 

//  ??????? 

```
float B_d_element = Bd[k * WIDTH+ tx];
```

## // ??????? 

```
C_local+= A_d_element * B_d_element; //CGMA = 1 float/GMA
}
Cd[ty* WIDTH+ tx] = C_local; // jakość dostępu jak do Bd
```

} 

CUDA informacje praktycznie i przykłady 

15 

## Mnożenie macierzy – dostęp nieefektywny Macierz i  blok wątków 32 x 32 

**==> picture [114 x 104] intentionally omitted <==**

**==> picture [114 x 104] intentionally omitted <==**

**==> picture [114 x 104] intentionally omitted <==**

## Dane jednego wątku 

**==> picture [114 x 113] intentionally omitted <==**

**==> picture [114 x 113] intentionally omitted <==**

**==> picture [114 x 113] intentionally omitted <==**

Dane 32 wątków - 1 wiazka i 1 osnowa Obliczenia wiązki: Wiersz = `threadIdx.x Kolumna = threadIdx.y` 

**==> picture [114 x 113] intentionally omitted <==**

C 

= 

**==> picture [114 x 127] intentionally omitted <==**

A 

* 

**==> picture [125 x 113] intentionally omitted <==**

B 

Jednocześnie używane dane 1 wiązki A – 32 nie sąsiednie wartości B – 1 wartość A,B – 33 transfery danych z pamięci (sekwencyjnie) 

CUDA informacje praktycznie i przykłady 

16 

## **Mnożenie macierzy  PKG wer.1** 

// Położenie  zmiennych i jakość dostępu do danych w pg 

```
__global__ void MatrixMulKernel_1(float* Ad,float* Bd, float* Cd, int
WIDTH)
```

```
=
{int txthreadIdx.y;int ty = threadIdx.x;float C_local= 0;
//rejestry, wątki wiązki liczą tę samą kolumnę tablicy wynikowej
for (intk = 0; k< WIDTH; ++k)
```

`{ float A_d_element = Ad[ty * WIDTH + k];` //  dla wątków wiązki odczyt wartości z różnych wierszy – dostęp z odstępem - nieefektywny 

```
float B_d_element = Bd[k * WIDTH+ tx];
```

//  jednakowa wartość dla wszystkich wątków wiązki (jednakowe tx i k) – jeden transfer // słabe wykorzystanie pojemności transferu 

```
C_local+= A_d_element * B_d_element; //CGMA = 1 float/GMA
}
```

```
Cd[ty* WIDTH+ tx] = C_local; // jakość dostępu jak do Bd
```

} 

CUDA informacje praktycznie i przykłady 

17 

Uruchomienie przetwarzania MM ver.1- jeden blok wątków Parametry konfiguracji uruchomienia kernela 

- Jeden blok wątków równy wielkością tablicy wynikowej – watek oblicza jeden wynik 

```
dim3 wymiaryBloku(WIDTH, WIDTH);
dim3 wymiaryGridu(1, 1);
```

## Uruchomienie obliczeń 

- `<<<` 

- `MatrixMulKernel_1 wymiaryGridu, wymiaryBloku >>> (Ad,Bd,Cd,WIDTH);` 

```
rozmiar macierzy =
rozmiar bloku wątków (w każdym z wymiarów)
```

CUDA informacje praktycznie i przykłady 

18 

## Analiza ograniczenia prędkości obliczeń dla MM ver.1 

- Intensywność obliczeń arytmetycznych – współczynnik CGMA (compute to global memory access ratio) – stosunek liczby operacji do liczby dostępów do pamięci. 

- Dla mnożenia macierzy 2 operacje (+,*) przypadają na 2 dostępy do pamięci globalnej (pobranie operandów) – CGMA =2/2= 1 

- CGMA wyrażone w bajtach - 2 operacje/8  bajtów = ¼  FLOP/S 

- **Model przetwarzania:** 

- Po zakończeniu kroku obliczeń dla jednej wiązki (2 operacje (*,+) dla 32 watków ok. 4 cykli procesora) wiązka przechodzi do pobierania danych z pamięci globalnej. 

- Kolejna praca tej wiązki możliwa po odebraniu danych  rzędu 2* 100 cykli procesora (czas dostępu do pamięci globalnej). 

- Zatem przy CGMA=1 dla zapewnienia ciągłości obliczeń SM potrzeba 200/4 = 50 różnych wiązek realizujących obliczenia (efektywności obliczeń). (jest to niemożliwe – w tej wersji kodu  i CC=1.3 maksymalnie 512 watków (16 wiązek) z powodu 1 bloku wątków. 

CUDA informacje praktycznie i przykłady 

19 

## Uszeregowanie obliczeń i transferu danych z pamięcią globalną 

## 50 wiązek dla CGMA =1 

Obliczenia realizowane w sposób ciągły dzięki wystarczającej liczbie wiązek zapewniającej  ciągłość obliczeń 

## Czas dostępu do pamięci globalnej 

**==> picture [523 x 115] intentionally omitted <==**

Obliczenia realizowane z przerwami  ze względu na niewielką liczbę wiązek i długi czas dostępu do pamięci globalnej. Zaznaczono przerwę w obliczeniach z powodu braku danych do przetwarzania. 

CUDA informacje praktycznie i przykłady 

20 

## Efektywność - MM ver.1 

- Jeden blok - obliczenia wykonywane na jednym SM. 

- W każdej chwili obliczana jest maksymalnie tylko jedna wiązka  – 32 wątki (dla GTX260). Dla pozostałych wiązek możliwe jest pobieranie operandów z pamięci globalnej GPU. 

- Maksymalna liczba wątków na SM i  wielkość bloku wątków ograniczona przez parametry CC (zdolności obliczeniowej) i zasoby GPU (dla CC=1.3 max 16 wiązek w jednym bloku) . 

- Max  wydajność obliczeń  - obliczenia – 1 blok więc używamy tylko 1 SM • 1,4 *10[9] (częstotliwość rdzenia)   8  X  3 = ok **35  GFlops** 

- • 8 oznacza liczbę rdzeni w SM 

   - 3 oznacza liczbę instrukcji na cykl w przeliczeniu na liczbę rdzeni ((8+16)/8) 

- Max przepustowość pamięci karty: **112 GB/s** (GTX260) 

CUDA informacje praktycznie i przykłady 

21 

## Efektywność - MM ver.1 

- Teoretyczna maksymalna prędkość obliczeń kodu 35  Gflops 

- Teoretyczna maksymalna wydajność dostępu do pamięci 112 GB/s 

- CGMA=1 

- Jedna instrukcja wymaga średnio 4 bajty danych zatem 35 GFlops wymaga przepustowości pamięci = 140 GB/s 

- Możliwe zatem  niewielkie 140 GB/s > 112 GB/s ograniczenie maksymalnej „prędkości obliczeń jednego SM”  przepustowością dostępu do pamięci . 

- Brak pełnej  prędkości obliczeń SM  - jest ograniczona czasem dostępu do pamięci i zbyt małą liczbą wiązek (max 16  – 512 wątków) równolegle realizujących dostępy do pamięci (potrzeba  ok.100 wiązek) aby rdzenie były ciągle zajęte obliczeniami (CGMA =1) . 

- Efekt: Ograniczenie  „prędkości obliczeń karty”  wykorzystaniem tylko jednego SM, jednego bloku i dostępem do pg. 

CUDA informacje praktycznie i przykłady 

22 

## Mnożenie macierzy  - wiele **bloków** Określenie elementu macierzy obliczanego przez wątek aktualnego bloku 

- Kwadratowy **blok** wątków oblicza kwadratowy blok elementów macierzy wynikowej, każdy **wątek bloku** wyznacza jeden element podmacierzy wynikowej  o rozmiarze SUB_WIDTH= blockDim.x = blockDim.Y 

- Zakładamy, że rozmiar obliczanej macierzy WIDTH jest podzielny przez rozmiar  podmacierzy  SUB_WIDTH 

- Dla określenia lewego górnego elementu podmacierzy obliczanej przez blok potrzebne są parametry automatyczne środowiska - indeksy bloku blockID.x ,  blockID.y i wymiary bloku 

   - blockID.x* blockDim.x,  blockID.y* blockDim.y 

- Dla wyznaczenia elementu w ramach bloku potrzebne są indeksy : 

- wątków (w bloku) 

   - threadID.x, threadID.y 

- Indeksy obliczanych elementów  tablicy dla wątku to: 

   - blockID.x* blockDim.x + threadID.x, 

   - blockIDd.y* blockDim.y + threadID.y 

**==> picture [172 x 172] intentionally omitted <==**

**----- Start of picture text -----**<br>
0,0 0,1 0,2<br>1,0 1,1 1,2<br>2,0 2,1 2,2<br>**----- End of picture text -----**<br>


blockId.x* SUB_WIDTH, blockID.y* SUB_WIDTH threadID.y threadID.x 

- Zrzutowanie indeksów 2-wymiarowych na odwołania do elementów w macierzy  jednowymiarowej: 

   - (blockID.y* blockDim.y + threadID.y )* WIDTH + (blockID.x* blockDim.x + threadID.x ) 

CUDA informacje praktycznie i przykłady 

23 

## Mnożenie macierzy 

## wiele bloków 

- Każdy wątek oblicza jeden element wyniku – liczba wątków równa liczbie elementów macierzy. 

- Obliczenia za pomocą bloków wątków  o wielkości blockDim.x * blockDim.y 

- Liczba bloków równa (rozmiar_macierzy/ blockDim.x)[2  -] zależna od wielkości macierzy i wielkości bloku 

- Obliczenia mogą być wykonywane na wielu SM, gdyż różne bloki nie muszą być uruchomione w tym samym  SM. 

- Liczba jednocześnie przetwarzanych wiązek zależy od: 

   - liczby SM 

   - liczby bloków  - kolejny SM wymaga kolejnego bloku 

   - liczby aktywnych wiązek – im więcej wiązek  można przydzielić do SM  jednocześnie (ograniczenia zasobowe) tym większa możliwość ukrycia kosztu dostępu do pamięci – możliwość zachowania ciągłości obliczeń. 

CUDA informacje praktycznie i przykłady 

24 

```
__global__ void MatrixMulKernel_2(float* Ad,
float* Cd, int WIDTH)
{
```

## `float* Bd,` 

```
//wyznaczenie  indeksu wiersza/kolumny  obliczanego elementu tablicy Cd
int Row = +
blockId.y* blockDim.ythreadId.y;
intCol = blockId.x* blockDim.x+ threadId.x;
floatC_local= 0;
```

```
// wątki wiązki liczą wiersz wynikowy –jednocześnie czytają dane z sąsiednich kolumn B
for (int k = 0; k < WIDTH; ++k)
```

```
C_local+= A_d[Row][k] * B_d[k][Col];
```

```
// zapis wyniku
```

```
Cd[Row][Col] = C_local;
}
```

Jakość dostępów do pamięci globalnej analogiczna do wer.1 

MM wiele bloków 

CUDA informacje praktycznie i przykłady 

25 

## Mnożenie macierzy – wiele bloków Uruchomienie przetwarzania 

// parametry konfiguracji uruchomienia kernela `dim3 wymiaryBloku(SUB_WIDTH, SUB_WIDTH);` 

```
dim3 wymiaryGridu(sufit(WIDTH/ SUB_WIDTH), sufit(WIDTH/
SUB_WIDTH));
```

uwaga na liczbę wątków: 

- aby wątków  starczyło – dla określenia gridu funkcja (SUFIT) i 

- wszystkie realizowały właściwą pracę – test w kodzie „czy wątek ze swoimi współrzędnymi leży  w zakresie pracy do wykonania?” 

## // uruchomienie obliczeń 

```
MatrixMulKernel_2<<<wymiaryGridu, wymiaryBloku >>>
```

```
(Ad, Bd, Cd,WIDTH);
```

CUDA informacje praktycznie i przykłady 

26 

## Ograniczenia na poziom równoległości przetwarzania 

## Ograniczenia wydajnościowe: 

1. Wiele SM - poziom równoległości zależy od liczby **bloków** wątków przetwarzających grid. 

2. Dla jednego SM – poziom równoległości i efektywność obliczeń w ramach jednego SM zależy od liczby wiązek , które można równocześnie przydzielić do jednego SM. Jest ona ograniczona: 

   - liczbą bloków w SM – 8 – problemem są małe bloki 

   - liczba warps w SM – 32 - czyli max 1024 wątki (CC 1.3) 

   - wymaganiami na liczbę rejestrów bloku  wątków (wielkość bloku * liczba rejestrów potrzebnych wątkowi) 

3. Im więcej **bloków** tym większe zrównoważenie pracy SM. 4. Im więcej wątków jednocześnie w SM tym większe szanse zapewnienia ciągłości pracy jednostek wykonawczych. 

CUDA informacje praktycznie i przykłady 

27 

## Wydajność mnożenia macierzy wiele bloków 

## Różnice względem wersji z jednym blokiem: 

- Można wykorzystać potencjalnie wszystkie SM – wzrost maksymalnej prędkości obliczeń – wielkość wzrostu  zależna od liczby SM 

- Wiele bloków - większa maksymalna zajętość SM dla uruchomienia  – np. 4 bloki po 256 wątków to maksimum = 1024 watki na SM 

- Przykładowo dwukrotny (1024 zamiast 512) wzrost liczby wątków nie zapewni ciągłości obliczeń dla CGMA=1 – nadal dłużej trwa pobieranie danych z pg przez wiązkę niż obliczenia wszystkich wątków miedzy pobraniami. 

- Nasz cel zapewnienie pracy rdzeni bez przestojów – możliwy poprzez wzrost  CGMA (więcej pracy na dostęp do pg) 

- Wzrost CGMA gdy w algorytmie  liczba operacji arytmetycznych stała (złożoność), oznacza  zmniejszenie liczby dostępów do pamięci globalnej – użycie pamięci współdzielonej karty lub GPU z pamięcią podręczną 

CUDA informacje praktycznie i przykłady 

28 

## Mnożenie macierzy – etapy obliczeń i  lokalnego czasowo dostępu do pamięci podręcznej 

r x r 

C A                     B 

**==> picture [111 x 91] intentionally omitted <==**

**==> picture [111 x 91] intentionally omitted <==**

**==> picture [111 x 91] intentionally omitted <==**

for (int kk = k ; kk < k+r ; kk++) C[ii][jj] + = A[ii][kk] * B[kk][jj]; 

for (int jj = j ; jj < j+r ; jj++) for (int kk = k ; kk < k+r ; kk++) C[ii][jj] + = A[ii][kk] * B[kk][jj]; for ( int ii = i ; ii < i+r; ii++) for (int jj = j ; jj < j+r ; jj++) for (int kk = k ; kk < k+r ; kk++) rej pp pp C[ii][jj] + = A[ii][kk] * B[kk][jj]; lokalne czasowo dostępy  – każde słowo pobierane r razy z pp n/r=3  etapy  lokalnego czasowo dostępu do danych for (int k = 0 ; k < n ; k+=r) pp pp for ( int ii = i ; ii < i+r; ii++) for (int jj = j ; jj < j+r ; jj++) pp for (int kk = k ; kk < k+r ; kk++) pp 

n/r=3  etapy  lokalnego czasowo dostępu do danych for (int k = 0 ; k < n ; k+=r) for ( int ii = i ; ii < i+r; ii++) for (int jj = j ; jj < j+r ; jj++) for (int kk = k ; kk < k+r ; kk++) C[ii][jj] + = A[ii][kk] * B[kk][jj]; 

CUDA informacje praktycznie i przykłady 

29 

## Mnożenie macierzy – etapy obliczeń i  lokalnego czasowo dostępu do pamięci podręcznej 

## r x r 

**==> picture [261 x 16] intentionally omitted <==**

**----- Start of picture text -----**<br>
C A                     B<br>**----- End of picture text -----**<br>


**==> picture [111 x 91] intentionally omitted <==**

**==> picture [111 x 91] intentionally omitted <==**

**==> picture [241 x 91] intentionally omitted <==**

**==> picture [111 x 91] intentionally omitted <==**

**==> picture [111 x 91] intentionally omitted <==**

for (int kk = k ; kk < k+r ; kk++) C[ii][jj] + = A[ii][kk] * B[kk][jj]; 

for (int jj = j ; jj < j+r ; jj++) for (int kk = k ; kk < k+r ; kk++) C[ii][jj] + = A[ii][kk] * B[kk][jj]; 

for ( int ii = i ; ii < i+r; ii++) rej pw pw for (int jj = j ; jj < j+r ; jj++) for (int kk = k ; kk < k+r ; kk++) C[ii][jj] + = A[ii][kk] * B[kk][jj]; for (int k = 0 ; k < n ; k+=r) rej pw pw for ( int ii = i ; ii < i+r; ii++) pw for (int jj = j ; jj < j+r ; jj++) for (int kk = k ; kk < k+r ; kk++) pw C[ii][jj] + = A[ii][kk] * B[kk][jj]; CUDA informacje praktycznie i przykłady 30 

## MM – pamięć współdzielona bloku wątków 

- Zastosujemy analogiczne podejście, do tego które użyto w mnożeniu macierzy algorytmem zagnieżdżonych 6 pętli i optymalizacją wykorzystania pamięci podręcznej. Zamiast lokalności czasowej dostępu do pamięci podręcznej wykorzystujemy czasowo lokalnie dane w  pamięć współdzielonej. 

- Pobrania danych do pamięci współdzielonej realizują wątki kolektywnie przed obliczeniami.  Przeniesienia danych wejściowych z pamięci globalnej do pamięci współdzielonej należy dokonać wprost określając w wątkach tak dostępy, aby dzięki  ich efektywnemu łączeniu w transakcje minimalizować koszt tego transferu danych. 

- Konieczne są  synchronizacje: 

   - zakończenia pobrania  danych do pamięci współdzielonej – synchronizacja kończy etap pobierania danych przez blok wątków i 

   - zakończenia obliczeń na danych w pamięci współdzielonej - synchronizacja kończy etap obliczeń na danych wcześniej pobranych – dane nie będą więcej w ramach tego bloku potrzebne  i pozwala na przejście do kolejnego etapu pobierania danych nowych. 

CUDA informacje praktycznie i przykłady 

31 

## Cykliczne obliczenia w oparciu o dane pobierane kolektywnie do pamięci współdzielonej blok wątków BS*BS 

**==> picture [777 x 365] intentionally omitted <==**

**----- Start of picture text -----**<br>
Pobranie z<br>PG do PW<br>f. tablicy A<br>1wątek=1sł<br>Obliczenia<br>sync 1 wątek 2*BS  sync<br>Pobranie z  słów z PW<br>PG do PW<br>f. tablicy B<br>1wątek=1sł<br>Zapis wyniku<br>w PG<br>**----- End of picture text -----**<br>


CUDA informacje praktycznie i przykłady 

32 

## Mnożenie macierzy pamięć współdzielona 

```
global__ void MatrixMulKernel_3(float* Ad, float* Bd, float* Cd, int Width)
{
```

```
__shared__floatAds[SUB_WIDTH][SUB_WIDTH];
__shared__floatBds[SUB_WIDTH][SUB _WIDTH];
// określenie obliczanego przez wątek elementu macierzy (jak w poprzednim kodzie)
//tx, ty to identyfikatory wątków w ramach bloku, Rowi Col -analogicznie
For(int m = 0; m < WIDTH/SUB_WIDTH; ++m) {
Ads[ty][tx] = Ad[Row][m*SUB_WIDTH + tx];
//wątki wiązki przenoszą sąsiednie słowa
Bds[ty][tx] = Bd[m*SUB_WIDTH + ty][Col];
```

```
// wątki wiązki przenoszą sąsiednie słowa
__syncthreads();
```

```
for (int k = 0; k < SUB_WIDTH; ++k)
C_local+= Ads[ty][k] * Bds[k][tx];
//każdy wątek liczy inną parę  wiersz-kolumna
__syncthreads();
}
```

```
Cd[Row][Col] = C_local;
}
```

CUDA informacje praktycznie i przykłady 

33 

## MM pamięć współdzielona – etapy 

- Pobranie danych do pamięci współdzielonej bloku wątków – możliwość łączenia dostępów (przepisywanie bloków danych realizować można w wygodnej kolejności dla efektywności) 

- Synchronizacja każdego bloku wątków przed obliczeniami – oczekiwanie aż wątki bloku pobiorą kolektywnie dane 

- Każdy wątek wylicza wynik częściowy na podstawie danych w dostępnej mu pamięci współdzielonej. 

- Synchronizacja każdego bloku wątków przed wymianą danych w pamięci współdzielonej. 

- Kolejne kroki kolektywnego pobrania danych przez blok wątków do pamięci współdzielonej, a następnie uzupełnianie sum częściowych o wyniki mnożeń elementów z kolejno pobranych bloków. 

- Zapis wyników (każdy wątek jeden wynik) do pamięci (zapisy  łączone w transakcje- zapisy sąsiednich słów). 

CUDA informacje praktycznie i przykłady 

34 

## MM pamięć współdzielona - efektywność 

- Zysk – mniej pobrań z pamięci globalnej poprzez wielokrotne wykorzystanie danych dostępnych w pamięci podręcznej. 

- Strata  - obliczenia konkretnego **bloku** wątków nie mogą  być realizowane jednocześnie z pobieraniem danych dla tego **bloku** (synchronizacja miedzy etapami przetwarzania). 

- Im większy **blok** tym większa krotność wykorzystania raz pobranych do pamięci współdzielonej danych - CGMA (intensywność arytmetyczna)  wzrasta. 

- Im większy **blok** tym niższy stopień zrównoleglenia pobrań danych i obliczeń w ramach jednego SM, gdyż tylko różne **bloki** mogą realizować różne etapy obliczeń. 

CUDA informacje praktycznie i przykłady 

35 

## Mnożenie macierzy pamięć współdzielona 

## wyjaśnienia 

- wątki **bloku** wspólnie ładują podmacierze z pg do pamięci 

- współdzielonej 

- WĄTKI O SĄSIEDNICH ID  - wątki wiązki - ładują sąsiednie elementy z pamięci – dostępy do pg łączone 

- oczekiwanie na dane podmacierzy w pamięci współdzielonej – synchronizacja 

- oczekiwanie na koniec obliczeń  przed pobraniem nowych danych - synchronizacja 

CUDA informacje praktycznie i przykłady 

36 

## Mnożenie macierzy pamięć współdzielona 

## efektywność 

- Im większy blok ładowany do pamięć współdzielonej (SHM) tym mniej razy dane pobierane i mniejsze wymagania na przepustowość pamięci globalnej. 

- Dla tego kodu rozmiar bloku danych każdej macierzy ładowanej do pamięci współdzielonej jest równy rozmiarowi bloku wątków. 

- Rozmiar bloku wątków wpływa na wielkość potrzebnej pamięci SHM  i możliwości równoczesnego uruchamiania bloków w SM. 

- W wewnętrznej pętli każdy wątek bloku wykonuje BLOCK_SIZE operacji **MUL_ADD** i **dwa** pobrania danych macierzy wejściowej, zatem CGMA = BLOCK_SIZE 

- Ograniczeniem  na prędkość  tych obliczeń są: 

   - synchronizacja pracy wątków – w jednym  bloku wątków faza pobrań danych i faza obliczeń dla bloku wątków nie są równoległe, 

   - czas dostępu do pamięci globalnej, 

   - przepustowość pamięci globalnej. 

CUDA informacje praktycznie i przykłady 

37 

## Mnożenie macierzy – więcej równoległości 

## **Wersja 3** 

## **Wersja  4** 

Pętla po blokach macierzy { 

Ładowanie kolejnego bloku danych do pamięci współdzielonej A; Synchronizacja; Obliczenia na pw A; Synchronizacja; } 

Pobranie **pierwszego bloku danych** z pamięci  globalnej do A (do rejestrów wątków  lub pamięci  współdzielonej) Pętla po blokach 

{ 

Przepisanie danych z A do pamięci współdzielonej B; -- zwolnienie A Synchronizacja; 

Pobranie kolejnego bloku danych z pamięci  globalnej do A; Obliczenia na pamięci pw B; Synchronizacja; -- zwolnienie B } 

Wzrost liczby operacji i większe wymagania zasobowe, lecz inna synchronizacja umożliwiająca jednoczesność  obliczeń i pobrania danych dla wątków jednego **bloku** . . Przepisywanie danych w pw można zastąpić zamianą adresów obszarów z danymi 

CU.DA informacje praktycznie i przykłady 

38 

## Dalsze optymalizacje 

- #pragma unroll - rozwinięcie pętli zmniejsza liczbę operacji (obsługujące pętle). 

- Wzrost ilości pracy realizowanej przez wątek – obliczanie większej liczby wyników (w oparciu o częściowo te same dane w pamięci współdzielonej). 

- Obliczenia dla wielu tablic – danych do obliczeń na kartę równoczesne z obliczeniami dla poprzednio odebranych danych. 

- Ocena efektywności wprowadzonych rozwiązań: 

   - CUDA_Occupancy_Calculator.xls 

   - Nsight Compute profiler 

CUDA informacje praktycznie i przykłady 

39 

## Sterowanie realizacją instrukcji wątków wiązki  w osnowie 

- Problemem efektywnościowym związanym z rozgałęzieniami w kodzie kernela jest rozbieżność . 

- przetwarzania 

   - Tryb pracy osnowy – SIMT - ta sama instrukcja równocześnie. 

   - Załóżmy, że wg kodu - różne grupy wątków jednej wiązki wątków 

      - mają realizować inne ciągi instrukcji. 

   - Realizacja:  wiązka jest realizowana przez jedną osnowę w trybie SIMT dlatego różne ścieżki przetwarzania są pokonywane dla każdej grupy wątków sekwencyjnie – efektem jest spadek poziomu równoległości przetwarzania – spadek efektywności. 

CUDA informacje praktycznie i przykłady 

40 

## Sterowanie realizacją instrukcji wątków wiązki  w osnowie 

- Rozbieżność przetwarzania może się pojawić jako efekt wystąpienia w kodzie warunku uzależnionego od identyfikatora wątku np. : 

- if (threadIdx.x >BLOK_SIZE) 

może tworzyć dwie ścieżki realizacji kodu dla wątków jednej wiązki w ramach tej samej osnowy – problem efektywnościowy. 

- if (  threadIdx.x /32  >1) 

może powodować rozbieżność przetwarzania w ramach bloku, lecz nie powoduje rozbieżności przetwarzania w ramach wiązki (inna ścieżka przetwarzania dla wątków (0-31), inna ścieżka przetwarzania dla wątków  (32-N)  - rozbieżność ta nie stanowi problemu efektywnościowego. 

CUDA informacje praktycznie i przykłady 

41 

## Równoległa redukcja – opis zadania 

- Zadanie polega na scaleniu elementów wektora do jednej wartości. Przykładem redukcji równoległej może być wyznaczenie **sumy elementów** wektora danych dostępnego w pamięci współdzielonej systemu równoległego. 

- Przetwarzanie odbywa się na procesorach kart graficznych. 

- Dane wejściowe przechowywane są w pamięci globalnej. 

- Wyniki pośrednie przechowywane są w pamięci współdzielonej bloku wątków lub w pamięci globalnej. 

- Wynik obliczeń jest przekazywany do pamięci komputera 

- host. 

CUDA informacje praktycznie i przykłady 

42 

## Równoległa redukcja – etapy przetwarzania 

Efektywna synchronizacja dostępna tylko na poziomie oddzielnych **bloków** wątków wymaga podziału na kolejne etapy – wywołania kernela – pozwala to na efektywne przekazanie danych między blokami dostarczającymi dane i z nich korzystającymi. 

**==> picture [614 x 133] intentionally omitted <==**

Liczba bloków kernela zależna od liczby danych, stopnia scalania i poziomu równoległości  – każdy blok daje jeden wynik. Rysunek: 

- dwa uruchomienia kernela – bloki wątków jednego poziomu rysunku to grid jednego kernela 

- każdy blok wyznacza jeden wynik 

- wyniki wcześniejszego uruchomienia zapisane w pg danymi wejściowymi bloków kolejnego kernela 

CUDA informacje praktycznie i przykłady 

43 

## Równoległa redukcja – etapy przetwarzania 

1. Uruchomienie obliczeń w oparciu o niezbędną liczbę wątków wynikającą: 

   - z liczby sumowanych elementów i 

   - liczby operacji dodawania pierwszego etapu przypadających na jeden  wątek. 

2. Każdy blok wątków generuje jeden wynik w pamięci globalnej – sumę częściową liczb przydzielonych do bloku. 

3. Uruchomienie obliczeń w oparciu o niezbędną liczbę wątków wynikającą z liczby wyników poprzedniego etapu = liczbie bloków uruchomionych poprzednio i liczby sumowań przypadających na wątek – zakończenie i kolejne uruchomienie kernela stanowi  synchronizację całego przetwarzania. 

4. Konieczne powtarzanie procedury do uzyskania jednego wyniku globalnego. 

5. Ze względu na współdzielenie danych między wątkami tego samego bloku (na zasadzie producent-konsument) konieczna synchronizacja pracy wątków bloku po każdym etapie sumowania realizowanego przez blok wątków. 

6. Liczba wątków pracujących w kolejnych krokach spada logarytmicznie. Podstawa logarytmu jest zależna od liczby operacji dodawania realizowanych w każdym kroku przez pracujący wątek. 

CUDA informacje praktycznie i przykłady 

44 

## Równoległa redukcja - struktura przetwarzania 1 

**==> picture [546 x 242] intentionally omitted <==**

**----- Start of picture text -----**<br>
Pamięć globalna<br>0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15<br>0 2 4 6 8 10 12 14<br>0 4 8 12<br>0 8<br>**----- End of picture text -----**<br>


Rysunek: Jeden etap przetwarzania dla bloku 16 wątków, okręgi oznaczają 0 wątki, strzałki oznaczają pobrania danych z pamięci. 

- Każdy wątek zapisuje w pamięci współdzielonej wartość, a następnie, jeśli jest 

- odpowiedzialny za wygenerowanie wyniku - dodaje 

Zapis do pamięci globalnej 

- Problem: Kolejne wątki z wiązki nie uczestniczą w kolejnych etapach obliczeń – wiązka 

- zostaje uszeregowana do osnowy, lecz coraz mniej wątków wykonuje II obliczenia – utrata efektywności przetwarzania. 

- Wynik - pracy bloku (suma lokalna bloku) zapisany zostaje w pamięci globalnej dla 

- wykorzystania w kolejnym etapie sumowania przez nowy grid. 

- Rozbieżności można częściowo uniknąć dla bloków większych niż wiązka – struktura 2. 

CUDA informacje praktycznie i przykłady 

45 

## Równoległa redukcja - struktura przetwarzania 1 

**==> picture [546 x 290] intentionally omitted <==**

**----- Start of picture text -----**<br>
Pamięć globalna<br>0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15<br>0 2 4 6 8 10 12 14<br>0 4 8 12<br>0 8<br>0<br>**----- End of picture text -----**<br>


W jakiej odległości są liczące wątki? • ½,1/4, 1/8, 1/16 bloku, 

Załóżmy blok 512 wątków, ile potrzeba osnów do przetwarzania? Liczba osnów w etapach obliczeń jednego kernela od ostatniego: 1,2,4,8,16,16,16,16,16,16 – razem potrzebnych jest 111 osnów 

Zapis do pamięci globalnej 

CUDA informacje praktycznie i przykłady 

46 

## Równoległa redukcja - Struktura przetwarzania 2 

## Pamięć globalna 

0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 

0 1 2 3 

## Rysunek: Jeden etap przetwarzania dla bloku 16 wątków. 

0 1 

0 

- Każdy wątek zapisuje w pamięci współdzielonej wartość, a następnie, jeśli 

- jest odpowiedzialny za wygenerowanie wyniku realizuje operację sumowania. 

- Kolejne (wg id) wątki wiązki uczestniczą w obliczeniach, wiązki kończące 

- przetwarzanie przestają ubiegać się o procesor – dobrze - minimalizacja rozbieżności przetwarzania. 

## Zapis do pamięci globalnej 

- Wynik pracy bloku (suma lokalna bloku) zapisany zostaje w pamięci globalnej 

- dla wykorzystania w kolejnym etapie sumowania przez nowy grid. 

- Dlaczego źle: 

równoczesne dostępy (wiązki wątków) do oddalonych lokacji pamięci 

współdzielonej – możliwy konflikt dostępu do tych samych banków pamięci współdzielonej. (Pamięć globalna ? – dostępy oddalone) 

CUDA informacje praktycznie i przykłady 

47 

## Równoległa redukcja - Struktura przetwarzania 2 

Pamięć globalna 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 

0 1 2 3 0 1 0 

Zapis do pamięci globalnej 

W jakiej odległości są liczące wątki?  1,1,1,1 itd. Załóżmy blok 512 wątków, ile potrzeba osnów do przetwarzania? 

Liczba osnów w etapach obliczeń jednego kernela od ostatniego: 1,1,1,1,1,1,2,4,8,16 – razem potrzebnych jest 36 osnów 

CUDA informacje praktycznie i przykłady 

48 

## Równoległa redukcja - Struktura przetwarzania 3 

## Pamięć globalna 

czas 

**==> picture [596 x 326] intentionally omitted <==**

**----- Start of picture text -----**<br>
0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15<br>0 1 2 3 4 5 6 7<br>0 1 2 3<br>Rysunek: Jeden etap przetwarzania dla bloku 16 wątków –<br>przetwarzanie synchroniczne.<br>0 1<br>•<br> Każdy wątek zapisuje w pamięci współdzielonej wartość, a<br>0 realizuje operację  sumowania.<br>**----- End of picture text -----**<br>


Rysunek: Jeden etap przetwarzania dla bloku 16 wątków – przetwarzanie synchroniczne. 

- Każdy wątek zapisuje w pamięci współdzielonej wartość, a 

- następnie, jeśli jest odpowiedzialny za wygenerowanie wyniku - realizuje operację  sumowania. 

- Wątek zerowy realizuje 4 kroki sumowania. 

- Wątki wiązki odwołują się do sąsiednich danych w pamięci – 

- brak konfliktu banków pw, łączenie dostępów pg 

Zapis do pamięci globalnej 

- Grupa sumujących - sąsiednich wątków zmniejsza się 

- dwukrotnie w każdym kroku. 

CUDA informacje praktycznie i przykłady 

49 

## Równoległa redukcja - struktura przetwarzania 3 

## Pamięć globalna 

czas 

0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 0 1 2 3 Efektywność: Powyższa organizacja przetwarzania zapewnia: 0 1 • Przetwarzanie realizowane przez ciągły zakres ciągły zakres wątków bloku – > 32 wątki). 0 • Dostęp w jednym kroku pracy wątków do  kolejnych słów z 

• Przetwarzanie realizowane przez ciągły zakres ciągły zakres wątków bloku – ograniczenie rozbieżności przetwarzania wątków warpu (dla bloków > 32 wątki). 

- Dostęp w jednym kroku pracy wątków do  kolejnych słów z 

- pamięci: 

- globalnej – odczyt 

- • współdzielonej – odczyty i zapisy 

Zapis sumy bloku do pamięci globalnej 

- Pozwala na równoczesny dostęp do danych poprzez różne banki 

- pamięci współdzielonej. 

CUDA informacje praktycznie i przykłady 

50 

## Warianty struktury przetwarzania 

- Korzystanie z pamięci globalnej lub pamięci współdzielonej wątków do zapisu wyników pośrednich. 

- Realizacja sumowań pierwszego etapu przez wszystkie wątki bloku. 

- Realizacja wielu sumowań przez wątki bloku – na pierwszym lub wszystkich etapach przetwarzania. 

- Uwaga na warunki brzegowe obszaru danych w kodzie. 

- Przykładowe przygotowanie danych: 

   - mamy blok 17 liczb, 

   - wątek 3 razy sumuje w etapie to 

   - korzystne jest przygotowanie tablicy 64 liczb (17 wartości uzupełnione zerami na pozostałych polach) 

   - tablica ta zostanie zredukowana kolejno do 16, 4 i jednej wartości. 

CUDA informacje praktycznie i przykłady 

51 

## Przykładowy kod kernela scalenia wektora wg struktury pierwszej przetwarzania 

```
//sumowanie (w pamięci globalnej) przez blok wątków 2* blockDim.xelementów
__global__ void block_sum(float *dane,float *wyniki,const size_t
rozmiar_danych)
```

```
{
```

`unsigned int i = 2*(blockIdx.x * blockDim.x + threadIdx.x);` //identyfikator pierwszej wartości czytanej  zależny od  identyfikatora wątku i bloku (suma 2 kolejnych elementów) 

`for(unsigned int odstep =1; odstep< 2*blockDim.x; odstep *=2)` //odstęp między wartościami sumowanymi elementów 

```
{
```

`if (threadIdx.x % odstep ==0)` //wykluczenie wątków w kolejnych etapach co 2,4,8,16,32 … `if (i+odstep< rozmiar_danych)` 

//test rozmiaru danych, jeśli potrzebny 

```
dane[i] += dane[i+odstep];
```

```
__syncthreads();
```

//synchronizacja gotowości danych od sąsiedniego wątku - np. z innej osnowy `}` 

```
if(threadIdx.x== 0)// wątek 0 zapisuje wynik
{
```

```
wyniki[blockIdx.x] = dane[2*blockIdx.x* blockDim.x];
```

```
}
```

```
}
```

CUDA informacje praktycznie i przykłady 

52 

## Efektywność sumowania elementów wektora 16MB – 4B *4M elementy – GTX 260 

Instancja: 16MB – 4B *4M elementów – konieczne 3 uruchomienia kernela (512 wątków bloku) 

I uruchomienie kernela: Grid: 4K bloków, Blok: 512 wątków (2M wątków) II uruchomienie kernela: Grid: 4 bloki, Blok: 512 wątków (2K wątków) III uruchomienie kernela: 2 wątki (4 wątki) 

Metoda 3S pozwala na ponad krotne skrócenie czasu obliczeń w stosunku do 1G 

|**Wersja**<br>**Struktury**<br>**przetwarzania**|**Użyta**<br>**pamięć**|**Czas**<br>**obliczeń**<br>**ms**|**Przepustowość**<br>**Obliczeń**<br>**GB/s**|**Skrócenie czasu**<br>**przetwarzania**<br>**względem 1G o**|
|---|---|---|---|---|
|1G|G|13,6|1,17||
|1S|S|12,6|1,27|1,08|
|2G|G|9,2|1,74|1,48|
|2S|S|8,6|1,86|1,58|
|3G|G|brak|brak|brak|
|3S|S|3,1|5,16|4,39|



CUDA informacje praktycznie i przykłady 

53 

**==> picture [287 x 25] intentionally omitted <==**

**----- Start of picture text -----**<br>
CUDA informacje praktycznie i przykłady  ‘—_ _<br>Copyright &Lirense Ys<br>**----- End of picture text -----**<br>


54 

