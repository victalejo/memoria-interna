#!/usr/bin/env bash
# El selector N en Hugging Face Jobs (A100). Se ejecuta en el Mac, con `hf auth login` ya hecho; ningún token pasa por el repo ni por el paquete.
#   hf_selector_n.sh empaquetar DIR     paquete mínimo con el commit actual, sacado solo de git
#   hf_selector_n.sh enviar DIR         crea el bucket privado si falta y sube el paquete
#   hf_selector_n.sh lanzar FASE MIN    entrenar | diagnostico, con su límite de minutos; suelta el trabajo e imprime su id
#   hf_selector_n.sh traer FASE         copia resultados y pesos y comprueba sus SHA-256
set -euo pipefail
cd "$(dirname "$0")/../.."
HF="$PWD/.venv/bin/hf"; RAIZ="$PWD"; BUCKET="${EXP_BUCKET:-memoria-interna-selector-n}"; SAL="${EXP_SALIDA:-resultados/exploracion-selector-n}"  # hf_lista_larga.sh cambia las tres
PESOS="$RAIZ/../memoria-interna-pesos/${BUCKET#memoria-interna-}"; EXTRA="${EXP_EXTRA:-}"
bucket() { echo "$("$HF" auth whoami --format json | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("user") or d["name"])')/$BUCKET"; }
# Archivo por archivo: ni personas, ni los 160 pares del examen, ni las claves de las revisiones a ciegas, ni otros resultados.
archivos() {
  git ls-files -- src config scripts/colab scripts/correr.py scripts/veredicto.py 'scripts/exploracion/*.py' 'scripts/exploracion/*.sh' 'scripts/exploracion/*.json' \
    scripts/exploracion/entrenamiento_es pyproject.toml uv.lock README.md .gitignore resultados/colab-freeze.txt resultados/desarrollo/estado \
    resultados/exploracion-selector-3/partes.json resultados/exploracion-selector-4/partes.json resultados/exploracion-espanol/posiciones \
    resultados/exploracion-memoria-gemma4 'resultados/exploracion-diagnostico-lectura/seleccion.*' "$SAL" $EXTRA |
    grep -vE '^scripts/exploracion/(pares/|personas|correr_personas|duelo_largo/)|clave_ciegas|/ciegas\.'
}
case "${1:-}" in
  empaquetar)
    D="$2"; [ ! -e "$D/repo" ] || { echo "$D/repo ya existe"; exit 1; }; mkdir -p "$D"
    [ -z "$(git status --porcelain)" ] || { echo "hay cambios sin confirmar"; exit 1; }
    # Dos commits (HEAD y la etiqueta congelado) con sus identificadores reales, pero solo con el contenido de `archivos`: el resto no está ni en el historial.
    RUTAS=(); while IFS= read -r f; do RUTAS+=("$f"); done < <(archivos)
    C="$(git rev-parse HEAD)"; K="$(git rev-parse 'congelado^{commit}')"
    for c in "$C" "$K"; do
      echo "$c"; git rev-parse "$c^{tree}"; git ls-tree -r -t "$c" | awk '$2 == "tree" {print $3}'; git ls-tree -r "$c" -- "${RUTAS[@]}" | awk '{print $3}'
    done | sort -u > "$D/objetos"
    printf '%s\n' "${RUTAS[@]}" > "$D/archivos"
    git init -q "$D/repo"; git pack-objects -q "$D/repo/.git/objects/pack/pack" < "$D/objetos" > /dev/null
    cd "$D/repo"; printf '%s\n%s\n' "$C" "$K" | sort -u > .git/shallow; rm -rf .git/hooks
    git update-ref refs/tags/congelado "$K"; git update-ref --no-deref HEAD "$C"
    git sparse-checkout set --no-cone "${RUTAS[@]/#//}"; git checkout -q; rm -rf .git/logs
    git cat-file --batch-all-objects --batch-check='%(objectname)' | sort | cmp - "$D/objetos" || { echo "el paquete no lleva exactamente los objetos previstos"; exit 1; }
    git ls-files -t | awk '/^H/ {print substr($0, 3)}' | sort | cmp - <(sort "$D/archivos") || { echo "el paquete no lleva exactamente los archivos previstos"; exit 1; }
    COPYFILE_DISABLE=1 tar czf "$D/repo.tgz" -C "$D" repo; echo "$(wc -l < "$D/archivos") archivos de $C"; du -h "$D/repo.tgz";;
  enviar)
    B="$(bucket)"; "$HF" buckets create "$B" --private --exist-ok; "$HF" buckets cp "$2/repo.tgz" "hf://buckets/$B/repo.tgz";;
  lanzar)
    "$HF" jobs run --detach --quiet --name "${BUCKET#memoria-interna-}-$2" -e EXP_SALIDA="$SAL" -e MINUTOS="$3" -e LANZADO="$(date +%s)" --flavor a100-large --timeout "${3}m" -v "hf://buckets/$(bucket):/bucket:rw" \
      ghcr.io/astral-sh/uv:python3.13-bookworm bash -c "export INICIO=\$(date +%s); mkdir /trabajo && tar xzf /bucket/repo.tgz -C /trabajo && exec /trabajo/repo/scripts/exploracion/hf_selector_n_trabajo.sh $2";;
  traer)
    D="$(mktemp -d)"; B="hf://buckets/$(bucket)"; mkdir -p "$SAL"
    "$HF" buckets sync "$B/salida-$2" "$D/salida" > /dev/null; "$HF" buckets sync "$B/pesos" "$D/pesos" > /dev/null
    for x in salida pesos; do [ -s "$D/$x/SHA256SUMS" ] || { echo "$x: nada"; continue; }; (cd "$D/$x" && shasum -a 256 -c SHA256SUMS --quiet) && echo "$x: $(wc -l < "$D/$x/SHA256SUMS") archivos con el mismo SHA-256"; done
    rsync -a --exclude SHA256SUMS "$D/salida/" "$SAL/"; [ ! -s "$D/pesos/SHA256SUMS" ] || { mkdir -p "$PESOS"; rsync -a "$D/pesos/" "$PESOS/"; };;
  *) sed -n 2,6p "$0"; exit 2;;
esac
