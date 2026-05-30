## **Uwagi dotyczące wykorzystania systemu GPU udostępnianego dla zajęć z PR studentów Informatyki w roku ak. 2024/25** 

## 1. DOSTĘP DO SYSTEMU I PLIKI 

Dostęp do maszyny z karta GPU odbywa się za pośrednictwem komputera polluks i konta studenckiego w systemie Instytutu Informatyki PP - tj. po zalogowaniu na polluks można przejść na maszynę z GPU wpisując: 

--logowanie 

puTTY polluks.cs.put.poznan.pl // windows 

ssh inf99999@polluks.cs.put.poznan.pl //linux 

ssh gpu (dane logowania takie same jak na polluks) //z polluksa na gpu 

Katalog domowy jest podmontowany po NFS-ie, więc nie ma potrzeby 

kopiowania plików z polluksa na maszynę z gpu. 

--przenoszenie plików do systemu  uruchomieniowego - komputer  polluks 

WinSCP 

lub  scp plik uzytkownik@polluks.cs.put.poznan.pl:/home/uzytkownik/katalog_docelowy 

## 2. DOSTĘPNE KARTY GPU I OPROGRAMOWANIE 

Na GPU dostępne są karty GPU o architekturze Pascal: 

"NVIDIA GeForce GTX 1080" - 2 sztuki 

CUDA Driver Version / Runtime Version          12.2 / 12.5 

CUDA Capability Major/Minor version number:    6.1 

Zainstalowana wersja systemu CUDA: 12.5 

## 3. KOMPILACJA I URUCHAMIANIE 

Proszę korzystać z udostępnionych plików przykładowych. Proszę dostosować do potrzeb udostępniony plik Makefile (jeśli konieczne). Kompilacja przy użyciu standardowego pliku Makefile pozwala na dostęp do narzędzi zainstalowanych i plików pomocniczych dostępnych w standardowych aplikacjach przykładowych. Uruchomienie przetwarzania odbywa się poprzez wskazanie ścieżki i nazwy pliku  np. ./kernel 

## 

zainstalowanego w /usr/local/cuda-12.5/bin/nvprof i dostępnego pod aliasem nvprof Praca z profilerem może odbywać się przy użyciu danych generowanych w kilku trybach: **Summary mode** - sumarycznie prezentowane podstawowe informacje uruchomienia uruchomienie: nvprof ./kernel 

**GPU-Trace mode** - śledzenie pracy karty 

uruchomienie: nvprof --print-gpu-trace ./kernel 

**API-Trace Mode** - śledzenie wywołań CUDA 

uruchomienie: nvprof --print-api-trace ./kernel 

**Event/metric Summary Mode** - prezentacja sumaryczna wskazanych zdarzeń  i miar efektywności 

uruchomienie: 

nvprof --query-events //poznanie dostęnych zdarzeń dla karty 

nvprof --query-metrics //poznanie dostęnych miar dla karty 

nvprof --events warps_launched,local_load --metrics ipc ./kernel //zbieranie informacji o wskazanych miarach i zdarzeniach 

nvprof --aggregate-mode off --metrics ipc ./kernel // informacje o miarach z rozbiciem na poszczególne multiprocesory 

## **Event/metric Trace Mode** 

uruchomienie: 

nvprof --metrics ipc --print-gpu-trace ./kernel // informacje o zdarzeniach z rozbiciem na poszczególne uruchomienia kernela 

## Generacja wyjscia 

- parametr --csv formacie csv  na potrzeby obróbki w Excel 

nvprof --csv ./kernel  &>  wyniki_z_prof 

- parametr --export-profile możliwym do załadowania w Visual profiler 

nvprof --export-profile timeline.prof ./kernel parametry_kernela 

- 

nvprof  --log-file plik_tekstowy   ./kernel 

nvprof --metrics all –events all ./kernel  &> wyniki "wyniki", (wywołanie może trwać długo gdyż wymaga wielokrotnego uruchomienia obliczeń dla zbierania kolejnych zakresów informacji;  kolejne uruchomienia ze względu na obce obciążenia mogą być realizowane w niejednakowych warunkach) lepszym rozwiązaniem jest zbieranie informacji o wybranych metrykach/ zdarzeniach. 

Użycie **VISUAL PROFILER** użyciu Nvidia profilera zbierającego informacje 

Uruchomienie przetwarzania w ramach nvprof ze zbieraniem do pliku timeline.prof  informacji o czasie przetwarzania funkcji CUDA do analiz w Visual Profiler nvprof  --export-profile timeline.prof ./kernel 

Uruchomienie przetwarzania w ramach nvprof ze zbieraniem do pliku informacji o wybranych miarach/zdarzeniach efektywności przetwarzania funkcji CUDA do analiz w Visual Profiler nvprof --metrics achieved_occupancy,ipc -o metrics1.prof ./kernel nvprof --events shared_load  -o shared_load.prof ./kernel 

metrykach informacje te będą dostępne w ramach widoków: Timeline View. Zasady prezentacji informacji w ramach tych widoków są opisane w CUDA_Profiler_Users_Guide.pdf 

Rysunek 1. 

Rysunek2 

Rys 3 

## **Uwagi pomocnicze do oceny efektywności przetwarzania przy użyciu programu profilera** 

capability = 6.1 badanej za pomocą Nvidia Profiler 

## PRĘDKOŚĆ PRZETWARZANIA 

Podstawową miarą jakości przetwarzania jest prędkość przetwarzania. Miarę tę można określić za pomocą ilorazu pracy niezbędnej do wykonania i czasu oczekiwania na wykonanie obliczeń (od uruchomienia obliczeń do uzyskania wyników). 

Gdy praca niezbędna do wykonania jest mierzona za pomocą wielkości  zbioru danych przetwarzanego w określony algorytmem sposób to miarą prędkości jest **przepustowość obliczeń** wyznaczana  w bajtach na sekundę (KB/s, MB/s itp.) 

Gdy praca niezbędna do wykonania jest mierzona za pomocą złożoności zastosowanego algorytmu wymagającego  liczby instrukcji zależnej od wielkości problemu to miarą prędkości jest prędkość przetwarzania  podawana w liczbie instrukcji na sekundę (przy przetwarzaniu wartości zmiennoprzecinkowych będzie to Flops /ang. FLoating-point Operations Per Second/ MFlops, GFlops - liczba operacji zmiennoprzecinkowych na sekundę). 

Przykład: Gdy mnożymy dwie macierze kwadratowe (o rozmiarach N*N) metodą 3 zagnieżdżonych pętli to złożoność wyrażona jest wzorem 2*N*N*N określającym liczbę niezbędnych do wykonania operacji dodawania i mnożenia. 

Oprócz  prędkości, która powinna być najmniejsza dla konkretnej wielkości instancji interesującą informacją o sposobie przetwarzania pozwalającą na ocenę jakości zastosowanego rozwiązania i jego ulepszenie są również miary  związane z jakością wykorzystania zasobu obliczeniowego ukierunkowane na ocenę zrównoważenia systemu obliczeniami i zapewnienie lokalności dostępu do używanych w wartości. Oceny te są miarami najczęściej fragmentarycznie oceniającymi  poszczególne aspekty przebiegu przetwarzania. Ocena wartości tych miar dla jakości przetwarzania wymaga wiedzy na temat ich znaczenia wynikającej ze zrozumienia sposobu działania systemu. 

OCENA POZIOMU ZRÓWNOLEGLENIA PRZETWARZANIA 

**achieved_occupancy** - pozwala określić wykorzystane przestrzeni wątków dostępnej w ramach multiprocesora,   max wartość 100% ; 

**sm_e�iciency** - procentowy udział czasu aktywności wiązek na multiprocesorze w czasie przetwazania kernela 

Brak pełnego wykorzystania przestrzeni wątków może (lecz nie musi) skutkować brakiem pracy dla elementów wykonawczych i niskim poziomem ich wykorzystania prowadzącym do niskiej prędkości obliczeń. 

Brak pracy dla multiprocesora  w trakcie obliczeń może świadczyć o braku zrównoważenia systemu obliczeniami (przyczyną może tutaj być niski poziom równoległości przetwarzania w implementacji lub mały rozmiar problemu powodujący ograniczoną równoległość na końcowych etapach przetwarzania, jeżeli te etapy  stanowią znaczący zakres czasu oczekiwania na wyniki). 

MIARY LICZBY INSTRUKCJI I PRĘDKOŚCI WYKONANIA INSTRUKCJI 

**ipc** - liczba instrukcji na cykl zegara procesora (wartość zależna od dostępności argumentów instrukcji  i typu wykonywanych instrukcji w kodzie) 

- liczba instrukcji dla zmiennych podwójnej precyzji wykonanych potrzebnie (zmienne double) 

- liczba instrukcji sp wykonanych potrzebnie 

- efektywność - stosunek faktycznej do szczytowej wydajności obliczeń dp 

- efektywność - stosunek faktycznej do szczytowej wydajności obliczeń sp 

Liczba instrukcji wykonanych dla konkretnej wielkości instancji świadczy o złożoności algorytmu i jakości implementacji. 

Efektywność <100% świadczy o możliwym zakresie wzrostu prędkości obliczeń, który będzie wynikał z: 

- lepszej jakości dostępu do danych 

- lepszego nasycenia obliczeniami dla większych instancji problemu lub 

-  większej liczby wątków - części wątków przetwarzanych lub  ubiegających się o przydział jednostek wykonawczych, a reszty uczestniczących w pobieraniu danych niezbędnych do obliczeń. 

MIARY OBCIĄŻENIA PAMIECI I JAKOŚCI WYKORZYSTANIA SYSTEMU PAMIĘCI 

**Miary dla pamięci globalnej** (pg) - (pg to obiekt poziomu logicznego pamięci, przesłania z pg obsługiwane przez L1,L2 lub RAM karty lub RAM CPU): 

**gld_transactions** - liczba przesłań danych z pg 

**gld_transactions_per_request** - średnia liczba przesłań z pg na żądanie pobrania pochodzące z wiązki 

**gst_transactions** - liczba przesłan danych do pg 

**gst_transactions_per_request** - średnia liczba przesłań do pg  na żądanie zapisu pochodzące z wiązki 

Wzrost liczby transakcji przypadających na żądanie dostępu do pg  świadczy o słabym łączeniu dostępów z różnych wątków wiązki w transakcje przesłania danych – brak efektywnego łączenia dostępów świadczy o rozproszonym położeniu danych żądanych przez wiązkę. 

**Miary dla pamięci współdzielonej** szybka pamięć multiprocesora przydzielona blokowi wątków na czas realizacji obliczeń): 

**shared_load_transactions** - liczba przesłań paczek danych z pw 

**shared_load_transactions_per_request** - średnia liczba transakcji na żądanie pobrania pochodzące z wiązki 

**shared_store_transactions** - liczba przesłań paczek danych do pw 

**shared_store_transactions_per_request** - średnia liczba transakcji na żądanie zapisu z wiązki do pw 

Wzrost liczby transakcji przypadających na żądanie dostępu do pw  świadczy o występowaniu konfliktów dostępu polegających na potrzebie dostarczania wymaganych jednocześnie danych do/z wiązki przez ten sam/te same bank/i pamięci. Różne banki pamięci obsługują równocześnie dostęp do danych sąsiednich w pamięci; przydział danych do banków jest cykliczny. Odczyt bez konfliktu dotyczy obsługi wątków przez różne banki pamięci. 

Miary jakości obsługi odwołań do pamięci globalnej realizowane przez kolejne **poziomy pamięci fizycznej** 

Pamięć podręczna L1 (tylko do odczytu)- pamięć prywatna multiprocesora (najbliższa pamięć dla wątku) 

**tex_cache_transactions** – liczba przesłań odczytu z pp L1 

**tex_cache_hit_rate** 

Pamięć podręczna L2 - pamięć podręczna karty (wspólna dla multiprocesorów), zapisy do pamieci globalnej są obsługiwane przez pamięć podręczną L2 

**l2_global_load_bytes** - bajty odczytane z L2 (niedostępne w L1) 

**l2_read_transactions** - przesłania odczytu skierowane do L2 

**l2_write_transactions** - przesłania zapisu skierowane do L2 

Pamięć RAM karty 

**dram_read_bytes** - całkowita liczba bajtów pobrana z RAM karty do pamięci podręcznej  L2 **dram_read_transactions** - liczba przesłań danych realizujących odczyty z RAM do ppL2 **dram_write_bytes** - całkowita liczba bajtów zapisana do RAM karty z pamięci podręcznej L2 **dram_write_transactions** - liczba przesłań danych realizujących zapisy do RAM z ppL2 

Pozostałe informacje o dostępnych miarach efektywności przetwarzania można znaleźć w CUDA_Profiler_Users_Guide 

Wybór potencjalnie przydatnych dla oceny efektywności zdarzeń przetwarzania kodu na karcie graficznej CC 6.1 Informacje uzyskane z nvprof za pomocą: nvprof --query-events 

gld_inst_32bit   Total number of 32-bit global load instructions that are executed by all the threads across all thread blocks. 

gst_inst_32bit   Total number of 32-bit global store instructions that are executed by all the threads across all thread blocks. 

increments per warp on a multiprocessor 

increments per warp on a multiprocessor. 

global_load increments per warp on a multiprocessor. 

increments per warp on a multiprocessor. 

divergent_branch Number of divergent branches within a warp. This counter will be incremented by one if at least one thread in a warp diverges (that is, follows a di�erent execution path) via a conditional branch. 

addresses for two or more shared memory load requests fall in the same memory bank. shared_st_bank_conflict Number of shared store bank conflict generated when the addresses for two or more shared memory store requests fall in the same memory bank. shared_ld_transactions Number of transactions for shared load accesses. Maximum transaction size in maxwell is 128 bytes, any warp accessing more that 128 bytes will cause multiple transactions for a shared load instruction. This also includes extra transactions caused by shared bank conflicts. 

shared_st_transactions Number of transactions for shared store accesses. Maximum transaction size in maxwell is 128 bytes, any warp accessing more that 128 bytes will cause multiple transactions for a shared store instruction. This also includes extra transactions caused by shared bank conflicts. 

W ramach dokumentacji udostępnianego środowiska dostępne są : 

1. plik źródłowy prostego kodu kernela uzytego do pomiaru czasu przetwarzania na GPU. 

2. plik zawierający informacje o kartach GPU dostępnych w komputerze (wybór karty za pomocą funkcji cudaSetDevice(0) - z parametrem 0 lib 1 

3. 

4. uruchomienia z parametrem --metrics all 

5. nvprof --queryevens 

6. która ma zostać zmodyfikowana przez studentów w celu wypełnienia  wymagań przygotowywanego projektu. 

