#!/usr/bin/env bash
# Lanza un comando con las marcas de iap-dev-01 (decisión de Victor, 27 nov 2026):
#  - tope de memoria del proceso: 14 GB, sin swap, por cgroup de usuario (sin sudo)
#  - nice 19 y oom_score_adj 1000: si falta memoria, este proceso muere primero
#  - 6 hilos fijos; Hugging Face sin red (Gemma ya está copiada en el proyecto)
# Uso: scripts/lanzar.sh .venv/bin/python scripts/correr.py ...
set -euo pipefail
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
exec systemd-run --user --scope -q \
    -p MemoryMax=14000000000 -p MemorySwapMax=0 \
    nice -n 19 bash -c 'echo 1000 > /proc/self/oom_score_adj; exec "$@"' _ "$@"
