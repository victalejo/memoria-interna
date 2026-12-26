"""Gemma 4 E4B y qwen3-embedding, directos de Hugging Face en la revisión fijada, con la huella de cada archivo.

  hf_selector_n_modelos.py anotar   en el Mac: pregunta las huellas a Hugging Face (no baja pesos) y las guarda en el repo
  hf_selector_n_modelos.py          en el trabajo: baja los dos modelos y compara archivo por archivo; 1 si alguno no coincide
  hf_selector_n_modelos.py solo-gemma   lo mismo, sin qwen3-embedding

La huella es la que usa git: SHA-256 en los archivos grandes y SHA-1 del objeto en los pequeños.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

AQUI = Path(__file__).resolve().parent
HUELLAS = AQUI / "huellas_selector_n.json"


def huella(ruta: Path, esperada: str) -> str:
    h = hashlib.sha256() if len(esperada) == 64 else hashlib.sha1(b"blob %d\0" % ruta.stat().st_size)
    with ruta.open("rb") as f:
        while parte := f.read(1 << 24):
            h.update(parte)
    return h.hexdigest()


def anotar(modelos) -> None:
    out = {}
    for nombre, revision in modelos:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{nombre}/tree/{revision}?recursive=true") as r:
            out[nombre] = {"revision": revision, "archivos": {x["path"]: x.get("lfs", {}).get("oid") or x["oid"] for x in json.load(r) if x["type"] == "file"}}
    HUELLAS.write_text(json.dumps(out, indent=1) + "\n")


def main() -> int:
    sys.path.insert(0, str(AQUI))
    import correr_leer as cl
    import selectores as se

    modelos = (cl.GEMMA4["e4b"], se.QWEN)
    if "anotar" in sys.argv:
        anotar(modelos)
        return 0
    from huggingface_hub import snapshot_download

    if "solo-gemma" in sys.argv:
        modelos = modelos[:1]
    guardadas, mal = json.loads(HUELLAS.read_text()), 0
    for (nombre, revision), extra in zip(modelos, ({}, {"cache_dir": se.CACHE})):
        x = guardadas[nombre]
        if x["revision"] != revision:
            raise RuntimeError(f"{nombre}: las huellas son de otra revisión")
        carpeta = Path(snapshot_download(nombre, revision=revision, **extra))
        with ThreadPoolExecutor(4) as hilos:
            malos = [a for a, bien in zip(x["archivos"], hilos.map(lambda a, c=carpeta, x=x: huella(c / a, x["archivos"][a]) == x["archivos"][a], x["archivos"])) if not bien]
        mal += len(malos)
        print(f"{nombre} {revision[:8]}: {len(x['archivos']) - len(malos)} de {len(x['archivos'])} archivos con su huella {malos or ''}", flush=True)
    return 1 if mal else 0


if __name__ == "__main__":
    sys.exit(main())
