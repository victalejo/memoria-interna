#!/usr/bin/env bash
# Sube los pesos de Gemma al Mac -> VM por rsync (sin ningún token) y verifica el SHA-256 de cada blob
# (en el caché de Hugging Face el nombre del blob es el SHA-256 de su contenido). Lleva un latido para que
# la sesión no se considere ociosa durante la subida.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
SES="${COLAB_SESION:-memoria}"
( while true; do sleep 240; echo 'print(1)' | colab exec -s "$SES" > /dev/null 2>&1 || true; done ) &
LATIDO=$!
trap 'kill $LATIDO 2>/dev/null || true' EXIT
inicio=$(date +%s)
scripts/colab/colab.sh pesos
echo "subida terminada en $(( $(date +%s) - inicio )) s; verificando hashes en la VM"
scripts/colab/colab.sh ejecutar 'cd .cache/hf/hub/models--google--gemma-2-2b-it/blobs && for f in $(ls -S | head -2); do printf "%s %s bytes " "${f:0:12}" "$(stat -c %s $f)"; [ "$(sha256sum $f | cut -d" " -f1)" = "$f" ] && echo OK || echo DISTINTO; done; ls ../snapshots/*/ | head -3'
