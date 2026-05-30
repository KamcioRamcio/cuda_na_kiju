#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_experiments.sh
# Uruchamia pełną matrycę eksperymentów i zapisuje wyniki do pliku CSV.
#
# Użycie:
#   ./run_experiments.sh [N] [ITERS] [DEV] > wyniki.csv
# Przykład:
#   ./run_experiments.sh 3072 30 0 | tee wyniki_$(hostname).csv
#
# WAŻNE dla rzetelnych pomiarów:
#   - ustaw stały zegar GPU (jeśli masz uprawnienia), aby wyłączyć GPU Boost:
#       sudo nvidia-smi -pm 1
#       sudo nvidia-smi -lgc <min>,<max>    # zablokuj zegar rdzenia
#   - nie używaj GPU do niczego innego w trakcie pomiarów,
#   - ten sam N dla WSZYSTKICH wariantów (porównywalność, ten sam zestaw danych).
# ---------------------------------------------------------------------------
set -euo pipefail

N=${1:-3072}
ITERS=${2:-30}
DEV=${3:-0}
BIN=./mm

if [[ ! -x "$BIN" ]]; then
  echo "Brak binarki $BIN. Uruchom najpierw: make local  (lub make vdi)" >&2
  exit 1
fi

# nagłówek CSV
echo "device,N,BS,TM,TN,W,shared_bytes,ms,gflops,eff_GBps,cgma,verify"

# Matryca: (BS, TM, TN). W = TM*TN.
# Pełen przebieg: warianty 1x1, 1x2, 2x1, 2x2, 1x4, 4x1, 2x4, 4x2, 4x4 dla BS=16 i 32.
for BS in 32 16; do
  for cfg in "1 1" "1 2" "2 1" "2 2" "1 4" "4 1" "2 4" "4 2" "4 4"; do
    read -r TM TN <<< "$cfg"
    # uruchomienie z wypisem CSV; spot-check poprawności na 512 elementach
    $BIN -n=$N -bs=$BS -tm=$TM -tn=$TN -iters=$ITERS -dev=$DEV -csv || \
      echo "$(hostname),$N,$BS,$TM,$TN,$((TM*TN)),NA,NA,NA,NA,NA,RUN_FAIL"
  done
done
