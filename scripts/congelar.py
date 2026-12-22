"""Congela la configuración: escribe config/congelada.json con lo elegido en desarrollo.

Después se confirma (`chore: configuración congelada`) y se etiqueta `congelado`. Se niega si hay cambios sin
confirmar en lo guardado o si no hay una puerta de reanudación que pase. La plataforma y las versiones salen de la VM
donde pasó esa puerta (resultados/reanudacion/reanudacion.json).
"""

import json
import sys
from pathlib import Path

from memoria_interna import congelar, limites, modelos

RAIZ = Path(__file__).resolve().parent.parent


def main() -> int:
    cfg = json.loads((RAIZ / "config" / "desarrollo.json").read_text())
    plataforma, versiones = congelar.de_la_puerta(RAIZ)
    contenido = congelar.construir(cfg, congelar.como_freeze(versiones), plataforma, limites.ahora_utc(), modelos.GEMMA, modelos.GEMMA_REV)
    ruta = congelar.congelar(RAIZ, contenido)
    print("escrito", ruta)
    print(json.dumps({k: contenido[k] for k in ("plantilla", "c", "e", "plataforma", "versiones")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
