#!/usr/bin/env bash
# Sesión de Colab del examen de pares; se ejecuta en el Mac. Mismas órdenes que sesion.sh, salvo `enviar`: a la VM no
# viaja ninguna persona de PrefEval, y los controles y el examen se recalculan en cada VM.
#   sesion_pares.sh enviar | lanzar seleccion | lanzar examen | vigilar | traer | parar
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
export EXP_SALIDA=resultados/exploracion-examen-pares EXP_CADENA=cadena_pares.sh
if [ "${1:-}" != enviar ]; then exec scripts/exploracion/sesion.sh "$@"; fi
SES="${COLAB_SESION:-memoria}"; KEY="$HOME/.ssh/colab_memoria"; REMOTO=/content/memoria-interna
SSH_E="ssh -i $KEY -o IdentitiesOnly=yes -o ProxyCommand='colab ssh --proxy-mode -s $SES -i $KEY.pub' -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
[ -z "$(git status --porcelain -- scripts tests src config)" ] || { echo "hay código sin confirmar"; exit 1; }
scripts/colab/colab.sh enviar
colab ssh -s "$SES" -- bash -lc "mkdir -p $REMOTO/$EXP_SALIDA"
# De lo ya calculado solo viaja la selección cerrada.
for f in seleccion.json seleccion.sha256; do
  if [ -f "$EXP_SALIDA/$f" ]; then rsync -a -e "$SSH_E" "$EXP_SALIDA/$f" "root@$SES:$REMOTO/$EXP_SALIDA/"; fi
done
colab ssh -s "$SES" -- bash -lc "cd $REMOTO && ls datos 2>/dev/null; git log -1 --oneline"
