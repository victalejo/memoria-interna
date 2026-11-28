#!/usr/bin/env bash
# Vigila una cadena que corre en la VM de Colab (se ejecuta en el Mac): latido al kernel cada vuelta, un evento por
# cada bloque completo/detención/fin, y copia de los resultados al Mac al cerrar cada bloque. Termina con
# FIN, DETENIDA, alerta o si la sesión desaparece. Uso: vigilar.sh [conjunto] [líneas ya vistas]
export PATH="$HOME/.local/bin:$PATH"
SES="${COLAB_SESION:-memoria}"; CONJ="${1:-desarrollo}"; visto="${2:-0}"
cd "$(dirname "$0")/../.."

# macOS no trae `timeout`: ejecuta un comando con un límite de segundos y lo mata si se pasa (un `colab exec` o
# `colab ssh` puede quedarse colgado para siempre y dejar al vigilante ciego).
con_limite() { local s="$1"; shift; "$@" & local p=$!; local t=0; while kill -0 $p 2>/dev/null; do sleep 1; t=$((t+1)); [ $t -ge $s ] && { kill $p 2>/dev/null; pkill -P $p 2>/dev/null; sleep 2; kill -9 $p 2>/dev/null; pkill -9 -P $p 2>/dev/null; return 124; }; done; wait $p; }
while true; do
  echo 'print(1)' | con_limite 60 colab exec -s "$SES" > /dev/null 2>&1 || true   # latido: actividad de kernel
  out=$(con_limite 90 colab ssh -s "$SES" -- "cd /content/memoria-interna/resultados/$CONJ 2>/dev/null && { grep -aE 'completo|DETENIDA|^FIN|punto de revisi' cadena.log 2>/dev/null; echo @@ALERTA:\$(cat ALERTA.txt 2>/dev/null); }" 2>/dev/null) || { sleep 60; continue; }
  nuevas=$(echo "$out" | grep -v '^@@' | awk -v l="$visto" 'NR>l')
  if [ -n "$nuevas" ]; then
    echo "$nuevas"
    con_limite 600 scripts/colab/colab.sh traer > /dev/null 2>&1 || true
    printf '%s | evento\n' "$(date -u +%FT%TZ)" >> resultados/colab-unidades.log; colab usage 2>&1 | tr '\n' ' ' >> resultados/colab-unidades.log; echo >> resultados/colab-unidades.log
  fi
  visto=$(echo "$out" | grep -vc '^@@')
  echo "$nuevas" | grep -qE '^(FIN|DETENIDA)' && break
  echo "$out" | grep -q '^@@ALERTA:.\+' && { echo "ALERTA: $(echo "$out" | grep '^@@ALERTA:')"; break; }
  colab sessions 2>/dev/null | grep -q "$SES" || { echo "la sesión $SES ya no existe"; break; }
  sleep 150
done
