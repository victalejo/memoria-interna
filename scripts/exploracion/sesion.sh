#!/usr/bin/env bash
# Sesión de Colab del experimento del envoltorio; se ejecuta en el Mac. Usa scripts/colab/colab.sh para crear la VM
# (nueva, pesos, entorno). A la VM solo viajan d1 y d2, y de ella solo vuelve la carpeta del experimento.
#   sesion.sh enviar            código, d1 y d2 (con su huella) y lo ya calculado del experimento, si lo hay
#   sesion.sh lanzar FASE...    lanza cadena_envoltorio.sh y vuelve: el SSH queda libre para el vigilante
#   sesion.sh vigilar           latido, copia al Mac al cerrar cada bloque y aviso al terminar o detenerse
#   sesion.sh traer | parar
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
SES="${COLAB_SESION:-memoria}"; KEY="$HOME/.ssh/colab_memoria"; REMOTO=/content/memoria-interna
SAL="${EXP_SALIDA:-resultados/exploracion-envoltorio}"; CADENA="${EXP_CADENA:-cadena_envoltorio.sh}"  # sesion_pares.sh cambia las dos
SSH_E="ssh -i $KEY -o IdentitiesOnly=yes -o ProxyCommand='colab ssh --proxy-mode -s $SES -i $KEY.pub' -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
remoto() { colab ssh -s "$SES" -- bash -lc "$*"; }
unidades() { mkdir -p "$SAL"; printf '%s | %s | %s\n' "$(date -u +%FT%TZ)" "$1" "$(colab usage 2>&1 | tr '\n' ' ')" | tee -a "$SAL/unidades.log"; }
traer() { mkdir -p "$SAL"; rsync -a --exclude unidades.log -e "$SSH_E" "root@$SES:$REMOTO/$SAL/" "$SAL/"; }
# macOS no trae `timeout`; una llamada a Colab puede quedarse colgada y dejar ciego al vigilante
limite() { perl -e 'alarm shift; exec @ARGV' "$@"; }

case "${1:-}" in
  enviar)
    [ -z "$(git status --porcelain -- scripts tests src config)" ] || { echo "hay código sin confirmar"; exit 1; }
    scripts/colab/colab.sh enviar
    remoto "mkdir -p $REMOTO/datos/desarrollo $REMOTO/$SAL"
    rsync -a -e "$SSH_E" datos/desarrollo/d1.json datos/desarrollo/d2.json "root@$SES:$REMOTO/datos/desarrollo/"
    # Cada VM recalcula los controles: ni su resultado ni sus registros viajan.
    [ -d "$SAL" ] && rsync -a --exclude unidades.log --exclude controles.json --exclude /T1/A --exclude /T1/B \
      --exclude /T1/C-a --exclude /T1/E-M0-a --exclude /T1/E0-M0-a -e "$SSH_E" "$SAL/" "root@$SES:$REMOTO/$SAL/"
    remoto "cd $REMOTO && sha256sum datos/desarrollo/*.json && ls datos && git log -1 --oneline";;
  lanzar)
    shift; unidades "lanzamiento $*"
    # La redirección cubre todo el grupo: si el subshell heredara la salida del SSH, el canal quedaría abierto.
    remoto "( cd $REMOTO && exec setsid nohup scripts/exploracion/$CADENA $* ) > /content/envoltorio-$1.log 2>&1 < /dev/null & echo lanzado";;
  vigilar)
    visto=$( [ -f "$SAL/cadena.log" ] && wc -l < "$SAL/cadena.log" || echo 0 )
    while true; do
      echo 'print(1)' | limite 60 colab exec -s "$SES" > /dev/null 2>&1 || true
      if out=$(limite 90 colab ssh -s "$SES" -- "cat $REMOTO/$SAL/cadena.log 2>/dev/null; true" 2>/dev/null); then
        nuevas=$(echo "$out" | tail -n +$((visto + 1)))
        if [ -n "$nuevas" ]; then
          echo "$nuevas"; traer || echo "no se pudo copiar; se reintenta en la próxima vuelta"; unidades evento
          visto=$(echo "$out" | wc -l)
          echo "$nuevas" | grep -qE '^(FIN|DETENIDA)' && break
        fi
      elif ! colab sessions 2>/dev/null | grep -q "$SES"; then echo "la sesión $SES ya no existe"; break; fi
      sleep 60
    done;;
  traer) traer;;
  parar) traer; unidades "antes de parar"; colab stop -s "$SES" 2>&1 | tail -1; unidades "parada";;
  *) sed -n 4,7p "$0"; exit 2;;
esac
