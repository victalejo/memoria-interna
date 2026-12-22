#!/usr/bin/env bash
# Examen de pares en Hugging Face Jobs (A100). Se ejecuta en el Mac, con `hf auth login` ya hecho; ningún token pasa por el repo.
#   hf_pares.sh empaquetar DIR     paquete mínimo con el commit actual (sin datos ni resultados de PrefEval)
#   hf_pares.sh enviar DIR         crea el bucket privado si falta y sube el paquete
#   hf_pares.sh lanzar FASE MIN    seleccion | examen, con su límite de minutos; imprime el id del trabajo
#   hf_pares.sh traer FASE         copia los resultados y comprueba sus SHA-256
set -euo pipefail
cd "$(dirname "$0")/../.."
HF="$PWD/.venv/bin/hf"; RAIZ="$PWD"; GEMMA=google/gemma-2-2b-it
SAL="${EXP_SALIDA:-resultados/exploracion-examen-pares}"; PROGRAMA="${EXP_PROGRAMA:-correr_pares.py}"  # hf_lectura.sh cambia las cuatro
PRUEBAS="${EXP_PRUEBAS:-tests/test_exploracion_pares.py}"; BUCKET="${EXP_BUCKET:-memoria-interna-pares}"
bucket() { echo "$("$HF" auth whoami --format json | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("user") or d["name"])')/$BUCKET"; }
case "${1:-}" in
  empaquetar)
    D="$2"; [ ! -e "$D/repo" ] || { echo "$D/repo ya existe"; exit 1; }; mkdir -p "$D"
    [ -z "$(git status --porcelain)" ] || { echo "hay cambios sin confirmar"; exit 1; }
    # Repo con dos commits (HEAD y la etiqueta congelado) y sus identificadores reales, pero solo con el contenido de RUTAS:
    # el resto de archivos, incluidos los resultados sobre personas de PrefEval, no está ni en el historial.
    RUTAS=(src config scripts "$PRUEBAS" pyproject.toml uv.lock README.md .gitignore resultados/colab-freeze.txt resultados/desarrollo/estado "$SAL")
    C="$(git rev-parse HEAD)"; K="$(git rev-parse 'congelado^{commit}')"
    for c in "$C" "$K"; do
      echo "$c"; git rev-parse "$c^{tree}"; git ls-tree -r -t "$c" | awk '$2 == "tree" {print $3}'; git ls-tree -r "$c" -- "${RUTAS[@]}" | awk '{print $3}'
    done | sort -u > "$D/objetos"
    git init -q "$D/repo"; git pack-objects -q "$D/repo/.git/objects/pack/pack" < "$D/objetos" > /dev/null
    cd "$D/repo"; printf '%s\n%s\n' "$C" "$K" | sort -u > .git/shallow; rm -rf .git/hooks
    git update-ref refs/tags/congelado "$K"; git update-ref --no-deref HEAD "$C"
    git sparse-checkout set --no-cone "${RUTAS[@]/#//}"; git checkout -q; rm -rf .git/logs
    git cat-file --batch-all-objects --batch-check='%(objectname)' | sort | cmp - "$D/objetos" || { echo "el paquete no lleva exactamente los objetos previstos"; exit 1; }
    (cd "$RAIZ/.cache/hf/hub/models--google--gemma-2-2b-it/snapshots/$(cat "$RAIZ/.cache/hf/hub/models--google--gemma-2-2b-it/refs/main")" && shasum -a 256 -- *) > "$D/gemma.sha256"
    cp "$RAIZ/.cache/hf/hub/models--google--gemma-2-2b-it/refs/main" "$D/gemma.revision"
    COPYFILE_DISABLE=1 tar czf "$D/repo.tgz" -C "$D" repo; du -h "$D/repo.tgz";;
  enviar)
    B="$(bucket)"; "$HF" buckets create "$B" --private --exist-ok
    for f in repo.tgz gemma.sha256 gemma.revision; do "$HF" buckets cp "$2/$f" "hf://buckets/$B/$f"; done;;
  lanzar)
    "$HF" jobs run --detach --quiet --name "${BUCKET#memoria-interna-}-$2" -e EXP_SALIDA="$SAL" -e EXP_PROGRAMA="$PROGRAMA" -e EXP_LIMITE_MIN="$3" --flavor a100-large --timeout "${3}m" -v "hf://$GEMMA:/gemma:ro" -v "hf://buckets/$(bucket):/bucket:rw" \
      ghcr.io/astral-sh/uv:python3.13-bookworm bash -c "mkdir /trabajo && tar xzf /bucket/repo.tgz -C /trabajo && exec /trabajo/repo/scripts/exploracion/hf_trabajo.sh $2";;
  traer)
    D="$(mktemp -d)"; "$HF" buckets sync "hf://buckets/$(bucket)/salida-$2" "$D" > /dev/null
    (cd "$D" && shasum -a 256 -c SHA256SUMS --quiet) && echo "$(wc -l < "$D/SHA256SUMS") archivos con el mismo SHA-256"
    mkdir -p "$SAL"; rsync -a --exclude SHA256SUMS "$D/" "$SAL/";;
  *) sed -n 2,6p "$0"; exit 2;;
esac
