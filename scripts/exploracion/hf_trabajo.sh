#!/usr/bin/env bash
# Se ejecuta EN el trabajo de Hugging Face, lanzado por hf_pares.sh. Prepara el entorno con las versiones fijadas, comprueba
# Gemma archivo a archivo contra la copia del Mac y corre cadena_pares.sh. Deja los resultados en el bucket, también si falla.
set -euo pipefail
cd "$(dirname "$0")/../.."; FASE="$1"; SAL="${EXP_SALIDA:-resultados/exploracion-examen-pares}"; FUERA="/bucket/salida-$FASE"
guardar() {
  mkdir -p "$SAL" "$FUERA"; [ -d .venv ] && uv pip freeze --python .venv/bin/python > "$SAL/freeze-$FASE.txt" 2> /dev/null || true
  (cd "$SAL" && find . -type f ! -name SHA256SUMS -exec sha256sum {} + | sort -k2) > /tmp/SHA256SUMS
  cp -r "$SAL/." "$FUERA/"; cp /tmp/SHA256SUMS "$FUERA/"
}
trap guardar EXIT
git config --global --add safe.directory "$PWD"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
REV="$(cat /bucket/gemma.revision)"; G=".cache/hf/hub/models--google--gemma-2-2b-it"
mkdir -p "$G/snapshots/$REV" "$G/refs"; printf %s "$REV" > "$G/refs/main"
( while read -r _ f; do cp "/gemma/$f" "$G/snapshots/$REV/$f"; done < /bucket/gemma.sha256; cd "$G/snapshots/$REV"; sha256sum -c /bucket/gemma.sha256 ) & PESOS=$!
uv venv --python 3.13 --seed .venv -q
uv pip install -q --python .venv/bin/python -r scripts/colab/requisitos.txt
uv pip install -q --python .venv/bin/python -e . --no-deps
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
HF_HUB_OFFLINE=0 .venv/bin/python scripts/colab/descargar_publicos.py
wait $PESOS
# Con límite, la cadena se corta un minuto antes que el trabajo para que dé tiempo a guardar lo hecho.
${EXP_LIMITE_MIN:+timeout -k 10 $((EXP_LIMITE_MIN * 60 - 60 - SECONDS))} scripts/exploracion/cadena_pares.sh "$FASE"
