#!/usr/bin/env bash
# Se ejecuta EN la VM de Colab. Tandas reanudables; se detiene ante cualquier fallo.
#   cadena_envoltorio.sh controles                    controles 1 a 4 (A, B, C-a, E-M0-a y E0-M0-a de paso)
#   cadena_envoltorio.sh estimar TARIFA GASTADAS      20 preguntas por tipo y proyección de unidades
#   cadena_envoltorio.sh resto                        todo lo demás
set -uo pipefail
cd "$(dirname "$0")/../.."
SAL=resultados/exploracion-envoltorio; mkdir -p "$SAL"
nota() { echo "$*" | tee -a "$SAL/cadena.log"; }
corre() { scripts/colab/lanzar_colab.sh .venv/bin/python scripts/exploracion/correr_envoltorio.py "$@"; }
paso() {  # 0 = completo; 10 = se acabó el reloj de la tanda y queda trabajo
  local c
  for _ in 1 2 3 4 5 6; do
    corre "$@"; c=$?
    [ $c = 0 ] && { nota "bloque $* completo"; return; }
    [ $c = 10 ] || break
  done
  nota "DETENIDA: $* terminó con código $c"; exit 1
}
case "${1:-}" in
  controles) paso tanda controles; paso verificar;;
  estimar) paso estimar --tarifa "$2" --gastadas "$3";;
  resto) for b in e e0 c t2 traza; do paso tanda "$b"; done;;
  *) sed -n 3,5p "$0"; exit 2;;
esac
nota "FIN $1"
