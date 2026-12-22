#!/usr/bin/env bash
# Examen de pares en Hugging Face Jobs (L4). Se ejecuta en el Mac, con `hf auth login` ya hecho; ningún token pasa por el repo.
#   hf_pares.sh empaquetar DIR     paquete mínimo con el commit actual (sin datos ni resultados de PrefEval)
#   hf_pares.sh enviar DIR         crea el bucket privado si falta y sube el paquete
#   hf_pares.sh lanzar FASE MIN    seleccion | examen, con su límite de minutos; imprime el id del trabajo
#   hf_pares.sh traer FASE         copia los resultados y comprueba sus SHA-256
set -euo pipefail
cd "$(dirname "$0")/../.."
HF="$PWD/.venv/bin/hf"; RAIZ="$PWD"; SAL=resultados/exploracion-examen-pares; GEMMA=google/gemma-2-2b-it
bucket() { echo "$("$HF" auth whoami --format json | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("user") or d["name"])')/memoria-interna-pares"; }
case "${1:-}" in
  empaquetar)
    D="$2"; [ ! -e "$D/repo" ] || { echo "$D/repo ya existe"; exit 1; }; mkdir -p "$D"
    [ -z "$(git status --porcelain)" ] || { echo "hay cambios sin confirmar"; exit 1; }
    # Clon parcial de dos commits (HEAD y la etiqueta congelado): los identificadores son los reales, pero solo viaja el
    # contenido de las rutas de abajo. Pedir cualquier otro archivo falla, porque el origen deja de existir.
    export GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=uploadpack.allowFilter GIT_CONFIG_VALUE_0=true GIT_CONFIG_KEY_1=uploadpack.allowAnySHA1InWant GIT_CONFIG_VALUE_1=true
    git clone -q --no-checkout --depth 1 --filter=blob:none "file://$RAIZ" "$D/repo"
    cd "$D/repo"; git fetch -q --depth 1 --filter=blob:none origin refs/tags/congelado:refs/tags/congelado
    git sparse-checkout set --no-cone /src/ /config/ /scripts/ /tests/test_exploracion_pares.py /pyproject.toml /uv.lock /README.md \
      /resultados/colab-freeze.txt /resultados/desarrollo/estado/ "/$SAL/"
    git checkout -q; git show congelado:config/congelada.json > /dev/null
    git remote set-url origin file:///no-disponible; rm -f .git/logs/HEAD; rm -rf .git/logs .git/hooks
    (cd "$RAIZ/.cache/hf/hub/models--google--gemma-2-2b-it/snapshots/$(cat "$RAIZ/.cache/hf/hub/models--google--gemma-2-2b-it/refs/main")" && shasum -a 256 -- *) > "$D/gemma.sha256"
    cp "$RAIZ/.cache/hf/hub/models--google--gemma-2-2b-it/refs/main" "$D/gemma.revision"
    COPYFILE_DISABLE=1 tar czf "$D/repo.tgz" -C "$D" repo; du -h "$D/repo.tgz";;
  enviar)
    B="$(bucket)"; "$HF" buckets create "$B" --private --exist-ok
    for f in repo.tgz gemma.sha256 gemma.revision; do "$HF" buckets cp "$2/$f" "hf://buckets/$B/$f"; done;;
  lanzar)
    "$HF" jobs run --detach --quiet --name "pares-$2" --flavor l4x1 --timeout "${3}m" -v "hf://$GEMMA:/gemma:ro" -v "hf://buckets/$(bucket):/bucket:rw" \
      ghcr.io/astral-sh/uv:python3.13-bookworm bash -c "mkdir /trabajo && tar xzf /bucket/repo.tgz -C /trabajo && exec /trabajo/repo/scripts/exploracion/hf_trabajo.sh $2";;
  traer)
    D="$(mktemp -d)"; "$HF" buckets sync "hf://buckets/$(bucket)/salida-$2" "$D" > /dev/null
    (cd "$D" && shasum -a 256 -c SHA256SUMS --quiet) && echo "$(wc -l < "$D/SHA256SUMS") archivos con el mismo SHA-256"
    mkdir -p "$SAL"; rsync -a --exclude SHA256SUMS "$D/" "$SAL/";;
  *) sed -n 2,6p "$0"; exit 2;;
esac
