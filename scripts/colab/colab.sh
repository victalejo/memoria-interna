#!/usr/bin/env bash
# Ayudante de la sesión de Colab; se ejecuta en el Mac. Ninguna orden imprime tokens ni claves.
#   colab.sh nueva              crea la sesión (GPU L4 por defecto) y anota las unidades
#   colab.sh enviar             envía el código (con .git) y los resultados de referencia
#   colab.sh reanudar           envía los resultados oficiales ya traídos (para continuar en una VM nueva)
#   colab.sh pesos              envía los pesos de Gemma (rsync; sin ningún token)
#   colab.sh entorno            crea el entorno con las versiones fijadas del lock (torch con CUDA)
#   colab.sh ejecutar CMD...    ejecuta CMD en /content/memoria-interna (esperando)
#   colab.sh segundo-plano CMD  lo lanza con nohup y vuelve; salida en /content/segundo-plano.log
#   colab.sh traer              copia resultados/ y logs de la VM al Mac
#   colab.sh parar              trae, anota las unidades y detiene la sesión
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
SES="${COLAB_SESION:-memoria}"; GPU="${COLAB_GPU:-L4}"; KEY="$HOME/.ssh/colab_memoria"
RAIZ="$(cd "$(dirname "$0")/../.." && pwd)"; REMOTO=/content/memoria-interna
LOG_UNIDADES="$RAIZ/resultados/colab-unidades.log"
SSH_E="ssh -i $KEY -o IdentitiesOnly=yes -o ProxyCommand='colab ssh --proxy-mode -s $SES -i $KEY.pub' -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"

unidades() { mkdir -p "$(dirname "$LOG_UNIDADES")"; printf '%s | %s | %s\n' "$(date -u +%FT%TZ)" "$1" "$(colab usage 2>&1 | tr '\n' ' ')" >> "$LOG_UNIDADES"; }
remoto() { colab ssh -s "$SES" -- bash -lc "$*"; }

case "${1:-}" in
  nueva)
    colab new -s "$SES" --gpu "$GPU" 2>&1 | tail -3; unidades "nueva $GPU";;
  enviar)
    remoto "mkdir -p $REMOTO"
    # De resultados/ solo viaja el piloto de CPU (la referencia de regresión): nunca resultados oficiales, que una
    # tanda daría por hechos. Para reanudar una sesión nueva con resultados oficiales existe `reanudar`.
    rsync -a --include '/resultados/' --include '/resultados/piloto-cpu/' --include '/resultados/piloto-cpu/**' \
      --exclude '/resultados/*' --exclude '.venv' --exclude '.cache' --exclude '/memoria/' --exclude '__pycache__' \
      --exclude '.pytest_cache' --exclude '.coverage' --exclude '*.log' --exclude '/datos/' \
      -e "$SSH_E" "$RAIZ/" "root@$SES:$REMOTO/";;
  reanudar)
    # Envía también los resultados oficiales ya copiados al Mac, para continuar una cadena en una VM nueva.
    # Los de la puerta de reanudación no: cada VM nueva tiene que calcularlos.
    rsync -a --exclude 'piloto-cpu' --exclude '/reanudacion' --exclude '*.log' -e "$SSH_E" "$RAIZ/resultados/" "root@$SES:$REMOTO/resultados/";;
  pesos)
    M="$RAIZ/.cache/hf/hub/models--google--gemma-2-2b-it"; D="$REMOTO/.cache/hf/hub/models--google--gemma-2-2b-it"
    remoto "mkdir -p $D/blobs"
    # Los blobs del caché de HF son enlaces a otro sitio del caché (xet): -L copia su contenido real. Los enlaces de
    # snapshots/ (relativos a blobs/) se envían como enlaces.
    rsync -aL --partial --progress -e "$SSH_E" "$M/blobs/" "root@$SES:$D/blobs/"
    rsync -a -e "$SSH_E" "$M/snapshots" "$M/refs" "root@$SES:$D/";;
  entorno)
    remoto "git config --global --add safe.directory $REMOTO; cd $REMOTO && uv venv --python 3.13 --seed .venv -q && uv pip install -q --python .venv/bin/python -r scripts/colab/requisitos.txt && uv pip install -q --python .venv/bin/python -e . --no-deps && .venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())' && uv pip freeze --python .venv/bin/python > /content/freeze.txt && wc -l /content/freeze.txt";;
  ejecutar) shift; remoto "cd $REMOTO && $*";;
  segundo-plano) shift; remoto "cd $REMOTO && nohup setsid bash -c '$*' > /content/segundo-plano.log 2>&1 < /dev/null & echo lanzado";;
  traer)
    mkdir -p "$RAIZ/resultados"
    rsync -a -e "$SSH_E" "root@$SES:$REMOTO/resultados/" "$RAIZ/resultados/"
    rsync -a -e "$SSH_E" "root@$SES:/content/freeze.txt" "$RAIZ/resultados/colab-freeze.txt" 2>/dev/null || true;;
  parar)
    "$0" traer; unidades "antes de parar"; colab stop -s "$SES" 2>&1 | tail -1; unidades "parada";;
  *) sed -n 2,12p "$0"; exit 2;;
esac
