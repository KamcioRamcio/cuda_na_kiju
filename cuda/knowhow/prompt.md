Pracujesz jako senior CUDA/HPC engineer, technical researcher i autor dokumentacji technicznej. Używaj Plan Mode i najpierw stwórz plan działań, a dopiero potem wykonuj kolejne kroki. Twoim celem NIE jest tylko odpowiedzieć w czacie, ale przygotować 1 lub więcej bardzo dokładnych plików Markdown, które staną się kompletną instrukcją e2e do wykonania projektu z Programowania Równoległego na Kartach Graficznych.

# GŁÓWNY CEL
Masz przygotować pełny, praktyczny, krok-po-kroku opis:
1. jak zrozumieć wymagania projektu,
2. jak przeanalizować bazowy kod CUDA,
3. jak zaplanować modyfikacje,
4. jak wdrażać i testować kolejne warianty,
5. jak mierzyć wydajność i poprawność,
6. jak wykonać profilowanie,
7. jak interpretować wyniki,
8. jak przygotować sprawozdanie,
9. jak przejść od pracy lokalnej na 1 GPU do uruchomienia końcowego na maszynie z 2 GPU.

Efekt końcowy ma być tak dokładny, aby użytkownik mógł iść krok po kroku i jednocześnie rozumieć sens każdego działania, a nie tylko je mechanicznie odtwarzać.

# KONTEKST PLIKÓW I FOLDERÓW
Zakładaj następującą strukturę projektu:
- knowhow/
  - gpu_wyklad_1.md
  - gpu_wyklad_2.md
  - VDI_config.md
  - pr_requirements.md
- cuda_base/
  - bazowe pliki CUDA C, które będą modyfikowane

Plik:
- pr_requirements.md zawiera wymagania projektowe.
- VDI_config.md opisuje środowisko docelowe: maszynę wirtualną / zdalną z 2 GPU.
- pliki wykładowe zawierają teorię, praktykę CUDA, wzorce optymalizacji, sposób myślenia o pamięci, blokach, warpowaniu, CGMA, occupancy, profilerze itd.

# TWOJE ZADANIE
Masz bardzo dokładnie:
- przeczytać i przeanalizować wszystkie powyższe pliki,
- zsyntetyzować wymagania projektu,
- powiązać teorię z wykładów z wymaganiami projektowymi,
- przeanalizować środowisko lokalne i docelowe,
- zaproponować kolejność prac,
- wskazać co trzeba zmieniać w kodzie,
- wskazać jakie eksperymenty trzeba wykonać,
- wskazać jakie pomiary trzeba zebrać,
- wskazać jak napisać sprawozdanie.

# WAŻNE OGRANICZENIA I ZAŁOŻENIA
1. Najpierw będziemy pracować na mojej lokalnej maszynie z 1 GPU.
2. Mój system to Arch Linux, dokładniej Omarchy distro.
3. Masz samodzielnie ustalić:
   - jaka karta graficzna jest na moim lokalnym komputerze,
   - jaka wersja sterownika NVIDIA,
   - jaka wersja CUDA toolkit / nvcc / runtime,
   - jakie są podstawowe właściwości urządzenia,
   - jakie narzędzia profilujące są dostępne lokalnie.
4. Jeśli to możliwe i ma to sens techniczny, oceń czy da się sensownie zasymulować pracę 2 GPU na mojej pojedynczej karcie przez podział zasobów lub inne mechanizmy. Nie zakładaj tego z góry. Masz:
   - sprawdzić techniczną możliwość,
   - ocenić sensowność,
   - jasno napisać, czy to ma sens, czy nie,
   - jeśli nie ma sensu, wyjaśnić dlaczego i zaproponować lepszy sposób pracy lokalnej przed etapem 2-GPU.
5. Następnie trzeba przygotować plan przejścia na środowisko docelowe z 2 GPU opisane w VDI_config.md.
6. Projekt wymaga nie tylko zmian w kodzie, ale też:
   - badań wydajności,
   - wyników profilera,
   - dokładnego opisu podziału zadań,
   - dokładnego opisu wykorzystania pamięci,
   - opisu przepływu danych,
   - opisu cache / shared memory / global memory / pamięci GPU1 / pamięci GPU2 / buforów / transferów,
   - opisu poprawności,
   - opisu do sprawozdania.

# SPOSÓB PRACY — OBOWIĄZKOWY
Pracuj w następującej kolejności:

## ETAP 1 — Inwentaryzacja i analiza wejścia
- Przeczytaj wszystkie pliki z knowhow/.
- Zidentyfikuj:
  - cele projektu,
  - wymagane eksperymenty,
  - wymagane metryki,
  - wymagane elementy sprawozdania,
  - ograniczenia sprzętowe,
  - oczekiwane warianty implementacji.
- Zrób tabelę mapującą:
  - wymaganie projektowe -> fragment teorii / pojęcia z wykładów -> praktyczne konsekwencje w kodzie i eksperymentach.

## ETAP 2 — Audyt środowiska lokalnego
Na mojej lokalnej maszynie przygotuj bardzo konkretną checklistę i komendy do uruchomienia, aby ustalić:
- model GPU,
- compute capability,
- rozmiar pamięci,
- liczba SM,
- limity block/thread/shared memory/registers,
- wersja sterownika,
- wersja CUDA,
- wersja nvcc,
- dostępność nsys / ncu / nvprof / nvidia-smi,
- podstawowe informacje o kernelu/systemie/kompilatorze.

Jeżeli nie możesz sam wykonać komend w moim środowisku, to:
- podaj dokładne komendy,
- opisz czego oczekujesz w wynikach,
- opisz jak te wyniki wpłyną na dalsze decyzje projektowe.

## ETAP 3 — Analiza bazowego kodu z cuda_base/
Masz przeanalizować pliki bazowe i opisać:
- co robi bazowa implementacja,
- jaki wariant mnożenia macierzy realizuje,
- gdzie są granice odpowiedzialności host/device,
- gdzie są kopiowania pamięci,
- gdzie jest kernel,
- jak wygląda mapowanie thread/block -> dane,
- jaka jest obecna strategia pamięci,
- jakie są ograniczenia tej wersji,
- co trzeba zmienić, aby spełnić wymagania projektu.

Jeśli plików jest kilka, zrób mapę plików i odpowiedzialności.

## ETAP 4 — Architektura rozwiązania
Masz zaproponować sensowną architekturę pracy etapami:
- etap bazowy: działająca wersja referencyjna,
- etap optymalizacji dla 1 GPU,
- etap eksperymentów dla różnych block size,
- etap eksperymentów dla różnej liczby wyników liczonych przez wątek,
- etap badania użycia shared memory / registers / occupancy,
- etap profilowania,
- etap przygotowania pod 2 GPU,
- etap finalny na środowisku VDI.

Dla każdego etapu opisz:
- cel,
- zmiany w kodzie,
- testy poprawności,
- pomiary,
- artefakty do zapisania,
- ryzyka,
- warunek przejścia do kolejnego etapu.

## ETAP 5 — Warianty implementacyjne
Projekt dotyczy badania wzrostu ilości pracy na wątek w mnożeniu macierzy. Masz bardzo dokładnie opisać:
- wariant bazowy: 1 wynik / wątek,
- warianty rozszerzone: np. 2, 4, ewentualnie więcej wyników / wątek,
- warianty dla block size 16x16 i 32x32,
- wpływ tych wariantów na:
  - shared memory usage,
  - register pressure,
  - occupancy,
  - liczbę transferów z global memory,
  - reuse danych,
  - CGMA / arithmetic intensity,
  - możliwość nasycenia GPU pracą,
  - spodziewane bottlenecks.

Dla każdego wariantu koniecznie podaj:
- intuicję,
- model pamięci,
- mapowanie wątku do wyników,
- co trzymamy w rejestrach,
- co trzymamy w shared memory,
- jak wyglądają pobrania z global memory,
- jak wygląda synchronizacja,
- jakie są plusy/minusy,
- czego spodziewamy się w profilerze.

## ETAP 6 — Teoria do sprawozdania
Masz wytłumaczyć prostym, ale technicznie poprawnym językiem:
- czym jest warp,
- co daje coalescing,
- czym są bank conflicts,
- po co jest shared memory,
- czym jest occupancy,
- czym jest CGMA / arithmetic intensity,
- czym są rejestry a czym local memory,
- kiedy kernel jest memory-bound, a kiedy compute-bound,
- jak rozumieć throughput, FLOPS, GB/s, IPC,
- jak interpretować metryki z profilera.

Każde pojęcie ma być opisane:
- prosto,
- precyzyjnie,
- z odniesieniem do tego projektu,
- z praktycznym znaczeniem dla decyzji implementacyjnych,
- z sugestią jak to opisać w sprawozdaniu.

## ETAP 7 — Plan eksperymentów
Masz przygotować bardzo dokładny plan eksperymentów:
- jakie warianty kodu porównujemy,
- jakie rozmiary macierzy testujemy,
- jak dobrać rozmiary tak, aby:
  - obciążyć GPU,
  - nie zafałszować wyników,
  - zachować porównywalność między wariantami,
  - uwzględnić wymagania projektu.
- jak testować poprawność,
- jak powtarzać pomiary,
- jak ograniczyć szum pomiarowy,
- jak opisać tabelę wyników.

Podaj:
- gotową matrycę eksperymentów,
- kolejność uruchomień,
- jakie dane wejściowe generować,
- jakie wyniki zapisywać do csv/markdown,
- jakie wykresy/tabele warto mieć w sprawozdaniu.

## ETAP 8 — Profilowanie
Masz opisać:
- jakie narzędzia użyć lokalnie,
- jakie narzędzia są dostępne na VDI,
- jak wykonać profilowanie krok po kroku,
- jakie komendy uruchomić,
- które metryki są obowiązkowe,
- które są opcjonalne ale bardzo wartościowe.

Uwzględnij co najmniej:
- czas kernela,
- achieved occupancy,
- IPC,
- transakcje global load/store,
- transakcje shared load/store,
- bank conflicts,
- L2 / DRAM jeśli dostępne,
- divergent branches jeśli ma sens.

Dla każdej metryki napisz:
- co mierzy,
- dlaczego jest ważna,
- jakiej wartości/zmiany oczekujemy,
- jak interpretować wynik lepszy/gorszy,
- jak to połączyć z konstrukcją kodu.

## ETAP 9 — 2 GPU i środowisko docelowe
Na podstawie VDI_config.md oceń i opisz:
- co będzie można realnie uruchomić na 2 GPU,
- jak zorganizować eksperyment końcowy,
- czy warto robić wersję multi-GPU, czy tylko uruchamiać/testować warianty na 1 z 2 kart,
- jeżeli wersja multi-GPU ma sens, to:
  - zaproponuj strategię podziału macierzy / zadań,
  - opisz podział danych między GPU1 i GPU2,
  - opisz transfery host->GPU1/GPU2 i z powrotem,
  - opisz możliwą synchronizację,
  - opisz ryzyka i dodatkową złożoność,
  - oceń czy to jest wymagane przez projekt, czy tylko opcjonalne.
- jeżeli multi-GPU nie jest wymagane lub nieopłacalne, napisz to jasno i uzasadnij.

Bardzo ważne:
nie wymyślaj wersji 2-GPU “na siłę”. Najpierw oceń zgodność z wymaganiami projektu i opłacalność badawczą.

## ETAP 10 — Finalne deliverables
Na końcu masz wygenerować 1 lub więcej plików markdown. Preferowany podział:
1. 00_master_plan.md
   - roadmapa całego projektu,
   - kolejność prac,
   - decyzje architektoniczne,
   - ogólny plan eksperymentów,
   - checklista wykonania.
2. 01_implementation_guide.md
   - bardzo dokładny opis implementacyjny krok po kroku,
   - co zmieniać w kodzie,
   - w jakiej kolejności,
   - jak testować,
   - jakie błędy są typowe.
3. 02_experiments_and_profiler.md
   - plan eksperymentów,
   - komendy,
   - metryki,
   - sposób interpretacji,
   - wzory tabel i wykresów.
4. 03_report_guide.md
   - dokładnie co umieścić w sprawozdaniu,
   - przykładowa struktura rozdziałów,
   - lista rysunków,
   - lista tabel,
   - co napisać o pamięci, synchronizacji, occupancy, CGMA, profilerze,
   - jak argumentować decyzje.
5. opcjonalnie 04_multi_gpu_notes.md
   - tylko jeśli po analizie uznasz, że ma to sens.

Jeżeli uznasz, że lepsza jest inna struktura plików, możesz ją zaproponować, ale musi być logiczna i bardzo praktyczna.

# BARDZO WAŻNE WYMAGANIA CO DO JAKOŚCI ODPOWIEDZI
1. Nie dawaj ogólników.
2. Nie pomijaj “dlaczego”.
3. Każdy krok ma zawierać:
   - co zrobić,
   - po co,
   - jak sprawdzić, czy wyszło,
   - jakie artefakty zachować,
   - co wpisać do sprawozdania.
4. Gdy używasz pojęć technicznych, tłumacz je prostym językiem.
5. Gdy proponujesz eksperyment, uzasadnij jego sens.
6. Gdy proponujesz metrykę, powiedz jak ją interpretować.
7. Gdy proponujesz zmianę w kodzie, wyjaśnij wpływ na pamięć i wydajność.
8. Wskazuj zależności między teorią, implementacją i wynikami.
9. Jeżeli czegoś nie da się ustalić bez uruchomienia komend lokalnie, stwórz sekcję:
   - “Do uzupełnienia po uruchomieniu na lokalnej maszynie”
   i wpisz tam konkretne polecenia oraz sposób interpretacji wyniku.
10. Jeśli potrzebujesz przyjąć założenia, oznacz je jawnie jako założenia.

# FORMAT PRACY
- Najpierw pokaż plan wykonania analizy.
- Następnie przejdź przez analizę krok po kroku.
- Na końcu wygeneruj pliki Markdown.
- Każdy plik ma być gotowy do zapisania bez placeholderów typu TODO.
- Pisz po polsku.
- Styl: techniczny, jasny, uporządkowany, bardzo dokładny.
- Używaj tabel, checklist, sekcji “Pułapki”, “Weryfikacja”, “Do sprawozdania”, “Interpretacja”.
- Jeżeli analizujesz kod, cytuj konkretne fragmenty lub opisuj funkcje/sekcje plików.
- Jeżeli czegoś nie możesz zweryfikować, napisz to uczciwie i zaproponuj dokładny sposób weryfikacji.

# DODATKOWE WYMUSZENIA
- Nie kończ na samym opisie high-level.
- Musisz dać instrukcję wykonawczą.
- Musisz połączyć:
  teoria z wykładów + wymagania projektu + analiza kodu + środowisko lokalne + środowisko VDI + sprawozdanie.
- Priorytetem jest praktyczna użyteczność i pełność.

Zacznij od:
1. wypisania planu działań,
2. analizy wszystkich dostarczonych materiałów,
3. zaproponowania struktury plików wynikowych,
4. a potem wygeneruj finalne pliki markdown.