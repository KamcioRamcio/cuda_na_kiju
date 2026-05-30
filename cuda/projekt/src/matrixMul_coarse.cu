/*
 * matrixMul_coarse.cu
 * ----------------------------------------------------------------------------
 * Mnożenie macierzy C = A * B na GPU z kafelkowaniem (tiling) w pamięci
 * współdzielonej ORAZ z konfigurowalną ilością pracy na wątek
 * (thread coarsening / register tiling).
 *
 * Jeden wątek liczy mikro-kafelek TM x TN elementów macierzy C.
 *   - liczba wyników na wątek  W = TM * TN
 *   - blok wątków ma rozmiar    BS x BS
 *   - blok liczy kafelek C o rozmiarze (BS*TM) x (BS*TN)
 *   - głębokość kroku           BK = BS
 *
 * Wolumeny danych ładowane do pamięci współdzielonej w jednym kroku:
 *   As : (BS*TM) x BK = TM * BS*BS  słów
 *   Bs : BK x (BS*TN) = TN * BS*BS  słów
 *   razem (TM+TN) * BS*BS słów  -> dla W=1: 2BS^2, W=2: 3BS^2, W=4(2x2): 4BS^2
 * co dokładnie odpowiada formułom z opisu projektu.
 *
 * Kompilacja (lokalnie RTX 3070 Ti, CC 8.6 oraz docelowo GTX 1080, CC 6.1):
 *   nvcc -O3 -arch=sm_86 matrixMul_coarse.cu -o mm        # lokalnie
 *   nvcc -O3 -arch=sm_61 matrixMul_coarse.cu -o mm        # na VDI (GTX 1080)
 * lub wieloarch: -gencode arch=compute_61,code=sm_61 -gencode arch=compute_86,code=sm_86
 *
 * Uruchomienie:
 *   ./mm -n=3072 -bs=32 -tm=1 -tn=1 -iters=30 -check
 *   ./mm -n=3072 -bs=32 -tm=1 -tn=2 -iters=30
 *   ./mm -n=3072 -bs=16 -tm=2 -tn=2 -iters=30 -csv
 *
 * Parametry:
 *   -n=N        rozmiar macierzy NxN (musi być podzielny przez BS*max(TM,TN); domyślnie 3072)
 *   -bs=BS      rozmiar boku bloku wątków (16 lub 32; domyślnie 32)
 *   -tm=TM      liczba wyników na wątek w pionie (1,2,4; domyślnie 1)
 *   -tn=TN      liczba wyników na wątek w poziomie (1,2,4; domyślnie 1)
 *   -iters=K    liczba powtórzeń kernela do uśrednienia czasu (domyślnie 30)
 *   -dev=D      numer karty GPU (cudaSetDevice; domyślnie 0)
 *   -check      pełna weryfikacja CPU (wolna; używaj dla małych N)
 *   -spot=M     weryfikacja wyrywkowa M losowych elementów (domyślnie 512)
 *   -csv        wypisz jeden wiersz CSV (do zbiorczego pliku wyników)
 *
 * Dane wejściowe są NIEJEDNORODNE (zależne od indeksów, ze znakiem), aby test
 * poprawności wykrywał błędy w organizacji dostępu do danych (transpozycje,
 * przesunięcia indeksów). Patrz funkcja initMatrix().
 * ----------------------------------------------------------------------------
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>

// ------------------------- obsługa błędów CUDA -----------------------------
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t _e = (call);                                                   \
    if (_e != cudaSuccess) {                                                   \
      fprintf(stderr, "Blad CUDA %s:%d -> %s\n", __FILE__, __LINE__,           \
              cudaGetErrorString(_e));                                         \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// ------------------------- jądro obliczeniowe ------------------------------
// BS  - bok bloku wątków (threadIdx.x, threadIdx.y w zakresie 0..BS-1)
// TM  - liczba wyników na wątek w pionie
// TN  - liczba wyników na wątek w poziomie
template <int BS, int TM, int TN>
__global__ void gemmCoarse(const float *__restrict__ A,
                           const float *__restrict__ B,
                           float *__restrict__ C, int N) {
  const int BK = BS;        // głębokość kroku
  const int BM = BS * TM;   // wysokość kafelka C liczonego przez blok
  const int BN = BS * TN;   // szerokość kafelka C liczonego przez blok

  __shared__ float As[BM][BK];
  __shared__ float Bs[BK][BN];

  const int tx = threadIdx.x;  // 0..BS-1
  const int ty = threadIdx.y;  // 0..BS-1

  const int blockRow = blockIdx.y * BM;  // wiersz lewego-górnego rogu kafelka C
  const int blockCol = blockIdx.x * BN;  // kolumna lewego-górnego rogu kafelka C

  // akumulatory wyników częściowych trzymane w REJESTRACH
  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

  // pętla po blokach (kafelkach) wzdłuż wymiaru K
  for (int k0 = 0; k0 < N; k0 += BK) {
    // --- kolektywne ładowanie A do pamięci współdzielonej ---
    // każdy z BS*BS wątków ładuje TM słów A (dostęp łączony po tx)
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int r = ty + i * BS;  // 0..BM-1
      As[r][tx] = A[(blockRow + r) * N + (k0 + tx)];
    }
    // --- kolektywne ładowanie B do pamięci współdzielonej ---
    // każdy wątek ładuje TN słów B (dostęp łączony po tx)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int c = tx + j * BS;  // 0..BN-1
      Bs[ty][c] = B[(k0 + ty) * N + (blockCol + c)];
    }
    __syncthreads();  // czekaj aż cały kafelek jest w pamięci współdzielonej

    // --- obliczenia na danych z pamięci współdzielonej ---
#pragma unroll
    for (int k = 0; k < BK; ++k) {
      // przeniesienie wielokrotnie używanych danych z PW do REJESTRÓW
      float aReg[TM];
      float bReg[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) aReg[i] = As[ty + i * BS][k];
#pragma unroll
      for (int j = 0; j < TN; ++j) bReg[j] = Bs[k][tx + j * BS];
      // każdy fragment A użyty TN razy, każdy fragment B użyty TM razy
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += aReg[i] * bReg[j];
    }
    __syncthreads();  // czekaj aż wszyscy skończą, zanim podmienimy kafelek
  }

  // --- zapis wyników do pamięci globalnej (zapisy łączone po tx) ---
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int r = blockRow + ty + i * BS;
      int c = blockCol + tx + j * BS;
      C[r * N + c] = acc[i][j];
    }
}

// ------------------------- dane niejednorodne ------------------------------
// Wartości zależne od indeksów, ze znakiem -> błędna organizacja dostępu
// (np. zamiana wiersza z kolumną) daje inny wynik i zostaje wykryta.
static inline float aVal(int i, int j) {
  return (float)(((i * 7 + j * 3) % 13) - 6);   // zakres [-6, 6]
}
static inline float bVal(int i, int j) {
  return (float)(((i * 5 + j * 11) % 17) - 8);  // zakres [-8, 8]
}

static void initMatrices(float *A, float *B, int N) {
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      A[(size_t)i * N + j] = aVal(i, j);
      B[(size_t)i * N + j] = bVal(i, j);
    }
}

// dokładny iloczyn skalarny wiersza i kolumny liczony na CPU (do spot-check)
static double cpuDot(int row, int col, int N) {
  double s = 0.0;
  for (int k = 0; k < N; ++k) s += (double)aVal(row, k) * (double)bVal(k, col);
  return s;
}

// ------------------------- parsowanie argumentów ---------------------------
static int getIntArg(int argc, char **argv, const char *key, int def) {
  for (int i = 1; i < argc; ++i) {
    if (strncmp(argv[i], key, strlen(key)) == 0) {
      const char *eq = strchr(argv[i], '=');
      if (eq) return atoi(eq + 1);
    }
  }
  return def;
}
static bool hasFlag(int argc, char **argv, const char *key) {
  for (int i = 1; i < argc; ++i)
    if (strcmp(argv[i], key) == 0 || strncmp(argv[i], key, strlen(key)) == 0)
      return true;
  return false;
}

// ------------------------- launcher zależny od BS,TM,TN --------------------
// makra ograniczają liczbę instancji szablonu do tych, których faktycznie używamy
template <int BS, int TM, int TN>
static float runKernel(const float *dA, const float *dB, float *dC, int N,
                       int iters) {
  dim3 block(BS, BS);
  dim3 grid(N / (BS * TN), N / (BS * TM));

  // rozgrzewka
  gemmCoarse<BS, TM, TN><<<grid, block>>>(dA, dB, dC, N);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  for (int it = 0; it < iters; ++it)
    gemmCoarse<BS, TM, TN><<<grid, block>>>(dA, dB, dC, N);
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaGetLastError());

  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return ms / iters;  // średni czas jednego uruchomienia [ms]
}

// dispatch: wybór instancji szablonu na podstawie wartości runtime
static float dispatch(int BS, int TM, int TN, const float *dA, const float *dB,
                      float *dC, int N, int iters) {
#define CASE(bs, tm, tn) \
  if (BS == bs && TM == tm && TN == tn) return runKernel<bs, tm, tn>(dA, dB, dC, N, iters);
  // BS = 32
  CASE(32, 1, 1) CASE(32, 1, 2) CASE(32, 2, 1) CASE(32, 2, 2)
  CASE(32, 1, 4) CASE(32, 4, 1) CASE(32, 2, 4) CASE(32, 4, 2) CASE(32, 4, 4)
  // BS = 16
  CASE(16, 1, 1) CASE(16, 1, 2) CASE(16, 2, 1) CASE(16, 2, 2)
  CASE(16, 1, 4) CASE(16, 4, 1) CASE(16, 2, 4) CASE(16, 4, 2) CASE(16, 4, 4)
#undef CASE
  fprintf(stderr, "Niewspierana kombinacja BS=%d TM=%d TN=%d. "
                  "Dodaj CASE() w dispatch().\n", BS, TM, TN);
  exit(EXIT_FAILURE);
}

// ------------------------- main --------------------------------------------
int main(int argc, char **argv) {
  int N     = getIntArg(argc, argv, "-n", 3072);
  int BS    = getIntArg(argc, argv, "-bs", 32);
  int TM    = getIntArg(argc, argv, "-tm", 1);
  int TN    = getIntArg(argc, argv, "-tn", 1);
  int iters = getIntArg(argc, argv, "-iters", 30);
  int dev   = getIntArg(argc, argv, "-dev", 0);
  int spotM = getIntArg(argc, argv, "-spot", 512);
  bool doCheck = hasFlag(argc, argv, "-check");
  bool csv     = hasFlag(argc, argv, "-csv");

  const int W = TM * TN;
  const int BM = BS * TM, BN = BS * TN;

  if (N % BM != 0 || N % BN != 0) {
    fprintf(stderr,
            "N=%d musi byc podzielne przez BS*TM=%d oraz BS*TN=%d. Popraw -n.\n",
            N, BM, BN);
    return EXIT_FAILURE;
  }

  CUDA_CHECK(cudaSetDevice(dev));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

  // sprawdzenie limitu pamięci współdzielonej na blok
  size_t shmemBytes = (size_t)(TM + TN) * BS * BS * sizeof(float);
  if (shmemBytes > prop.sharedMemPerBlock) {
    fprintf(stderr,
            "Zadanie %zu B pamieci wspoldzielonej > limit %zu B na blok (CC %d.%d).\n",
            shmemBytes, prop.sharedMemPerBlock, prop.major, prop.minor);
    return EXIT_FAILURE;
  }

  if (!csv) {
    printf("Karta: %s (CC %d.%d), SM=%d, shared/blok=%zu B\n", prop.name,
           prop.major, prop.minor, prop.multiProcessorCount,
           prop.sharedMemPerBlock);
    printf("N=%d  BS=%d  TM=%d  TN=%d  W=%d  shared/blok=%zu B  iters=%d\n", N,
           BS, TM, TN, W, shmemBytes, iters);
  }

  // alokacja i inicjalizacja
  size_t bytes = (size_t)N * N * sizeof(float);
  float *hA = (float *)malloc(bytes);
  float *hB = (float *)malloc(bytes);
  float *hC = (float *)malloc(bytes);
  if (!hA || !hB || !hC) { fprintf(stderr, "malloc host fail\n"); return 1; }
  initMatrices(hA, hB, N);

  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, bytes));
  CUDA_CHECK(cudaMalloc(&dB, bytes));
  CUDA_CHECK(cudaMalloc(&dC, bytes));
  CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));

  float msPerRun = dispatch(BS, TM, TN, dA, dB, dC, N, iters);

  CUDA_CHECK(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));

  // --- metryki wydajności ---
  double flops = 2.0 * (double)N * (double)N * (double)N;       // 2*N^3
  double gflops = (flops * 1.0e-9) / (msPerRun / 1000.0);
  // Ruch globalny (model teoretyczny). Kafelek C liczony przez blok ma rozmiar
  //   BM x BN, wiec macierz A jest czytana N/BN razy, a B czytana N/BM razy:
  //     A: N^3 / BN slow,  B: N^3 / BM slow  -> razem N^3*(1/BM + 1/BN)
  //   Im wiekszy kafelek na blok (wieksze W), tym mniej redundantnych pobran.
  double globalReadWords = (double)N * N * N * (1.0 / BM + 1.0 / BN);
  double globalBytes = (globalReadWords + (double)N * N) * sizeof(float); // +zapis C
  double effBW = globalBytes / (msPerRun / 1000.0) / 1e9;  // GB/s
  // CGMA teoretyczne = operacje arytmetyczne / dostepy do PG (w slowach)
  //   = 2*N^3 / (N^3*(1/BM+1/BN)) = 2 / (1/BM + 1/BN)
  //   W=1 -> BS ; W=2 (1x2) -> 4/3*BS ; W=4 (2x2) -> 2*BS
  double cgma = flops / globalReadWords;

  // --- weryfikacja poprawności ---
  int errors = 0;
  const float eps = 1e-2f;  // dane calkowite, ale sumy duze -> luzny prog
  if (doCheck) {
    // pelne porownanie z referencja CPU (wolne!)
    for (int i = 0; i < N && errors < 10; ++i)
      for (int j = 0; j < N; ++j) {
        double ref = cpuDot(i, j, N);
        double got = hC[(size_t)i * N + j];
        if (fabs(ref - got) > eps * (1.0 + fabs(ref))) {
          if (errors < 10)
            printf("  BLAD [%d,%d] gpu=%.1f ref=%.1f\n", i, j, got, ref);
          ++errors;
        }
      }
  } else {
    // weryfikacja wyrywkowa: spotM losowych elementow
    srand(12345);
    for (int s = 0; s < spotM; ++s) {
      int i = rand() % N, j = rand() % N;
      double ref = cpuDot(i, j, N);
      double got = hC[(size_t)i * N + j];
      if (fabs(ref - got) > eps * (1.0 + fabs(ref))) {
        if (errors < 10)
          printf("  BLAD [%d,%d] gpu=%.1f ref=%.1f\n", i, j, got, ref);
        ++errors;
      }
    }
  }
  const char *verdict = (errors == 0) ? "PASS" : "FAIL";

  if (csv) {
    // naglowek: device,N,BS,TM,TN,W,shared_bytes,ms,gflops,eff_GBps,cgma,verify
    printf("%s,%d,%d,%d,%d,%d,%zu,%.4f,%.2f,%.2f,%.2f,%s\n", prop.name, N, BS,
           TM, TN, W, shmemBytes, msPerRun, gflops, effBW, cgma, verdict);
  } else {
    printf("Czas/uruchomienie : %.4f ms\n", msPerRun);
    printf("Wydajnosc         : %.2f GFLOP/s\n", gflops);
    printf("Efekt. pasmo (mdl): %.2f GB/s\n", effBW);
    printf("CGMA teoret.      : %.2f FLOP/slowo globalne\n", cgma);
    printf("Poprawnosc        : %s (%d bledow)\n", verdict, errors);
  }

  free(hA); free(hB); free(hC);
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  CUDA_CHECK(cudaDeviceReset());  // wymagane do pelnego sladu w profilerze
  return (errors == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
