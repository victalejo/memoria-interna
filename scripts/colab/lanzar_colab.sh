#!/usr/bin/env bash
# Se ejecuta EN la VM de Colab. Equivale a scripts/lanzar.sh del servidor: fija las marcas de la plataforma
# (GPU esperada, hilos, cálculo determinista, sin red para Hugging Face) y ejecuta el comando.
# Uso: scripts/colab/lanzar_colab.sh .venv/bin/python scripts/correr.py ...
set -euo pipefail
export MEMORIA_PLATAFORMA=colab-gpu MEMORIA_DISPOSITIVO=cuda MEMORIA_GPU_ESPERADA="${MEMORIA_GPU_ESPERADA:-L4}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
exec "$@"
