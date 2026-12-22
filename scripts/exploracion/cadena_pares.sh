#!/usr/bin/env bash
# Se ejecuta EN la VM de Colab. Tandas reanudables; se detiene ante cualquier fallo.
#   cadena_pares.sh seleccion    B en los pares aprobados y lista de 160 con su SHA-256
#   cadena_pares.sh examen       A y B-ajena (controles) y, si pasan, B, C, C-sin, E y E-sin
set -uo pipefail
cd "$(dirname "$0")/../.."
export MEMORIA_GPU_ESPERADA=A100  # la declarada para este experimento; lanzar_colab.sh usa L4 si no se le dice otra
SAL=resultados/exploracion-examen-pares; mkdir -p "$SAL"
nota() { echo "$*" | tee -a "$SAL/cadena.log"; }
paso() {  # 0 = completo; 10 = se acabó el reloj de la tanda y queda trabajo
  local c
  for _ in 1 2 3 4 5 6; do
    scripts/colab/lanzar_colab.sh .venv/bin/python scripts/exploracion/correr_pares.py "$1"; c=$?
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
