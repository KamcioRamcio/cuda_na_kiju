# Makefile dla projektu MM (thread coarsening / register tiling)
# ---------------------------------------------------------------
# Cele:
#   make            -> kompilacja dla architektury lokalnej (ARCH)
#   make local      -> RTX 3070 Ti (CC 8.6)
#   make vdi        -> GTX 1080    (CC 6.1)   [maszyna docelowa / lab]
#   make fat        -> jeden binarny plik dla obu architektur
#   make clean
#
# Zmienne:
#   ARCH  - kod architektury (np. sm_86, sm_61)
#   OPT   - flagi optymalizacji
#
# UWAGA: na Arch/Omarchy zainstaluj toolkit:  sudo pacman -S cuda
#        i upewnij sie, ze nvcc jest w PATH (/opt/cuda/bin).

NVCC   ?= nvcc
ARCH   ?= sm_86
OPT    ?= -O3
SRC    := matrixMul_coarse.cu
BIN    := mm

# -lineinfo: korelacja kodu zrodlowego z SASS w Nsight Compute (bez spowolnienia)
NVCCFLAGS := $(OPT) -std=c++14 -lineinfo

all: $(BIN)

$(BIN): $(SRC)
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $(SRC) -o $(BIN)

local:
	$(NVCC) $(NVCCFLAGS) -arch=sm_86 $(SRC) -o $(BIN)

vdi:
	$(NVCC) $(NVCCFLAGS) -arch=sm_61 $(SRC) -o $(BIN)

# pojedynczy binarny dzialajacy na obu kartach
fat:
	$(NVCC) $(OPT) -std=c++14 -lineinfo \
		-gencode arch=compute_61,code=sm_61 \
		-gencode arch=compute_86,code=sm_86 \
		-gencode arch=compute_86,code=compute_86 \
		$(SRC) -o $(BIN)

# wersja debug (kontrola poprawnosci, sprawdzanie indeksow)
debug:
	$(NVCC) -g -G -std=c++14 -arch=$(ARCH) $(SRC) -o $(BIN)_dbg

clean:
	rm -f $(BIN) $(BIN)_dbg

.PHONY: all local vdi fat debug clean
