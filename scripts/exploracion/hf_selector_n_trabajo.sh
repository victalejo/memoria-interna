#!/usr/bin/env bash
# Se ejecuta EN el trabajo de Hugging Face, lanzado por hf_selector_n.sh.
#   entrenar      huellas, comparación por significado y `correr_selector_n.py entrenar`
#   diagnostico   con la elección ya confirmada en git: el diagnóstico una vez, las respuestas y el análisis
#   lista         la lista larga, sin entrenar nada: `correr_lista_larga.py` (lo lanza hf_lista_larga.sh)
#   mayor         Gemma 4 26B A4B con las 200 notas en el prompt: `correr_modelo_mayor.py`, que baja y comprueba sus pesos (lo lanza hf_modelo_mayor.sh)
# Cada archivo terminado se copia al bucket a los pocos segundos; un trabajo nuevo sigue desde lo copiado.
set -euo pipefail
cd "$(dirname "$0")/../.."; FASE="$1"; B="${BUCKET_MONTADO:-/bucket}"; SAL="${EXP_SALIDA:-resultados/exploracion-selector-n}"
export SELECTOR_TRABAJO="${SELECTOR_TRABAJO:-/pesos-n}"; LIMITE=$((INICIO + MINUTOS * 60 - 60))
[ $((INICIO - LANZADO)) -le 1800 ] || { echo "más de 30 minutos en cola: no se corre nada"; exit 1; }
mkdir -p "$SAL" "$SELECTOR_TRABAJO/pesos" "$B/salida-$FASE" "$B/pesos"
copiar() {  # lo que falte o tenga otro tamaño, sin lo que está a medio escribir
  (cd "$1" && find . -type f ! -name '*.tmp' ! -name SHA256SUMS) | while IFS= read -r f; do
    [ "$(stat -c %s "$1/$f")" = "$(stat -c %s "$2/$f" 2> /dev/null)" ] || { mkdir -p "$(dirname "$2/$f")"; cp --remove-destination "$1/$f" "$2/$f"; }
  done
}
a_bucket() { copiar "$SELECTOR_TRABAJO/pesos" "$B/pesos"; copiar "$SAL" "$B/salida-$FASE"; }  # los pesos primero: si está la nota, están sus pesos
sumas() { (cd "$1" && find . -type f ! -name SHA256SUMS ! -name '*.tmp' -exec sha256sum {} + | sort -k2); }
copiar "$B/salida-$FASE" "$SAL"; copiar "$B/pesos" "$SELECTOR_TRABAJO/pesos"
(while sleep 5; do a_bucket || echo "una copia al bucket falló; se repite"; done) & COPIA=$!
cerrar() {
  kill $COPIA 2> /dev/null || true; wait $COPIA 2> /dev/null || true
  uv pip freeze --python .venv/bin/python > "$SAL/freeze-$FASE.txt" 2> /dev/null || true
  for f in analisis.json RESULTADOS.md "freeze-$FASE.txt"; do [ ! -f "$SAL/$f" ] || cp --remove-destination "$SAL/$f" "$B/salida-$FASE/$f"; done
  a_bucket; sumas "$SAL" > /tmp/s; sumas "$SELECTOR_TRABAJO/pesos" > /tmp/p; cp /tmp/s "$B/salida-$FASE/SHA256SUMS"; cp /tmp/p "$B/pesos/SHA256SUMS"
  echo "copiado: $(wc -l < /tmp/s) resultados y $(wc -l < /tmp/p) pesos; $(($(date +%s) - INICIO)) s de máquina"
}
trap cerrar EXIT
paso() { echo "[$(($(date +%s) - INICIO)) s] $*"; }
git config --global --add safe.directory "$PWD"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
uv venv --python 3.13 --seed .venv -q
uv pip install -q --python .venv/bin/python -r scripts/colab/requisitos.txt
uv pip install -q --python .venv/bin/python -e . --no-deps
paso "entorno"; [ "$FASE" != lista ] || export EXP_MODELOS=solo-gemma
export MEMORIA_PLATAFORMA=colab-gpu MEMORIA_DISPOSITIVO=cuda MEMORIA_GPU_ESPERADA=A100 TOKENIZERS_PARALLELISM=false PYTHONPATH=src:scripts/exploracion
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=.venv/bin/python; N="scripts/exploracion/correr_selector_n.py"
if [ "$FASE" = mayor ]; then export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_HIGH_PERFORMANCE=1; else
  $P scripts/exploracion/hf_selector_n_modelos.py ${EXP_MODELOS:-} 2>&1 | grep -vE "Fetching|Downloading|Warning"
  paso "modelos"; export HF_HUB_OFFLINE=1
fi
correr() { timeout -k 10 $((LIMITE - $(date +%s))) $P -u "$N" "$@" 2>&1 | grep --line-buffered -vE "Loading|Fetching"; }
[ "$FASE" != lista ] || N=scripts/exploracion/correr_lista_larga.py
[ "$FASE" != mayor ] || N=scripts/exploracion/correr_modelo_mayor.py
case "$FASE" in
  entrenar)
    if [ ! -f "$SAL/significado.json" ]; then
      $P - "$SAL/significado.json" <<'Q'
import json, sys
sys.path.insert(0, "scripts/exploracion")
import entrenamiento_es_datos as ee, espanol_textos as et, pares_examen as pe, selectores as se
s = ee.por_significado(pe.leer(ee.DATOS), pe.leer(et.CANDIDATAS), se.QwenEmbedding("cuda" if se.torch.cuda.is_available() else "cpu").documentos)
print("por significado, contra el diagnóstico:", {c: x["con_diagnostico"] for c, x in s.items()}, flush=True)
nuevas = [y for x in s.values() for y in x["con_diagnostico"] if tuple(y[:2]) != ("pets-10", "lec171")]  # revisada: preguntan cosas distintas
if nuevas:
    sys.exit(f"textos que repiten el diagnóstico: {nuevas}")
json.dump(s, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
Q
    fi
    paso "significado"; c=0; correr entrenar --limite $LIMITE || c=$?;;
  diagnostico)
    c=0
    if [ "$(find "$SAL/diagnostico/posiciones" -name '*.jsonl' 2> /dev/null | wc -l)" -lt 3 ]; then correr diagnostico || c=$?; paso "diagnóstico $c"; fi
    if [ $c = 0 ]; then correr respuesta --max-minutos $(((LIMITE - $(date +%s)) / 60 - 1)) || c=$?; paso "respuesta $c"; fi
    if [ $c = 0 ]; then correr analizar > /dev/null || c=$?; fi;;
  lista)
    c=0; correr medir --max-minutos $(((LIMITE - $(date +%s)) / 60 - 1)) || c=$?; paso "medir $c"
    if [ $c = 0 ]; then correr analizar > /dev/null || c=$?; fi;;
  mayor)
    c=0; correr medir --limite $((LIMITE - 30)) || c=$?; paso "medir $c"  # 10: se acabó el tiempo; si solo falta la bis, se analiza lo que hay
    if [ $c = 0 ] || [ $c = 10 ]; then correr analizar > /dev/null || c=$?; fi;;
  *) echo "fase desconocida: $FASE"; exit 2;;
esac
paso "FIN $FASE $c"; exit $c
