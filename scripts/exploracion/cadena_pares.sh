#!/usr/bin/env bash
# Se ejecuta EN la VM de Colab. Tandas reanudables; se detiene ante cualquier fallo.
#   cadena_pares.sh seleccion    B en los pares aprobados y lista de 160 con su SHA-256
#   cadena_pares.sh examen       A y B-ajena (controles) y, si pasan, B, C, C-sin, E y E-sin
set -uo pipefail
cd "$(dirname "$0")/../.."
# lanzar_colab.sh espera una L4 si no se le dice otra; correr_pares.py comprueba que sea una de las declaradas.
MEMORIA_GPU_ESPERADA="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"; export MEMORIA_GPU_ESPERADA
SAL="${EXP_SALIDA:-resultados/exploracion-examen-pares}"; PROGRAMA="${EXP_PROGRAMA:-correr_pares.py}"; mkdir -p "$SAL"
nota() { echo "$*" | tee -a "$SAL/cadena.log"; }
paso() {  # 0 = completo; 10 = se acabó el reloj de la tanda y queda trabajo
  local c
  for _ in 1 2 3 4 5 6; do
    scripts/colab/lanzar_colab.sh .venv/bin/python "scripts/exploracion/$PROGRAMA" "$1"; c=$?
    [ $c = 0 ] && { nota "bloque $1 completo"; return; }
    [ $c = 10 ] || break
  done
  nota "DETENIDA: $1 terminó con código $c"; exit 1
}
case "${1:-}" in
  seleccion) paso seleccionar;;
  examen) paso controles; paso examen;;
  *) sed -n 3,4p "$0"; exit 2;;
esac
nota "FIN $1"
