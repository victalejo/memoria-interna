"""Congela la configuración: escribe config/congelada.json con lo elegido en desarrollo.

Después se confirma (`chore: configuración congelada`) y se etiqueta `congelado`. Se niega si hay cambios sin
confirmar en src/ o config/. La plataforma y las versiones salen de las corridas oficiales de desarrollo en GPU.
"""

import json
import sys
from pathlib import Path

from memoria_interna import congelar, limites, modelos

RAIZ = Path(__file__).resolve().parent.parent


def main() -> int:
    cfg = json.loads((RAIZ / "config" / "desarrollo.json").read_text())
    estados = sorted((RAIZ / "resultados" / "desarrollo" / "estado").glob("*.json"))
    plataformas = {json.dumps(json.loads(p.read_text())["plataforma"], sort_keys=True) for p in estados
                   if "plataforma" in json.loads(p.read_text())}
    if len(plataformas) != 1:
        raise RuntimeError(f"las corridas de desarrollo no comparten una sola plataforma: {len(plataformas)}")
    plataforma = json.loads(plataformas.pop())
    freeze = (RAIZ / "resultados" / "colab-freeze.txt").read_text()
    contenido = congelar.construir(cfg, freeze, plataforma, limites.ahora_utc(), modelos.GEMMA, modelos.GEMMA_REV)
    ruta = congelar.congelar(RAIZ, contenido)
    print("escrito", ruta)
    print(json.dumps({k: contenido[k] for k in ("plantilla", "c", "e", "plataforma")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
