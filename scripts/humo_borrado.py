"""Humo del borrado de T3 con Gemma en una persona de DESARROLLO (nunca de prueba): E, C y D tras borrar 50 notas.

Comprueba que la ruta de la prueba (`fase="borrado"`) corre y que las notas borradas dejan de ayudar. No escribe en resultados/.
  python scripts/humo_borrado.py d1
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import memoria_interna  # noqa: F401
from memoria_interna import brazos, entorno, modelos
from memoria_interna.bloques import ConfigC, ConfigE, Trabajo
from memoria_interna.ejecucion import Ejecutor, items_de

RAIZ = Path(__file__).resolve().parent.parent
N = 60


def main(persona: str) -> int:
    if persona not in ("d1", "d2"):
        raise SystemExit("solo personas de desarrollo")
    cfg = json.loads((RAIZ / "config" / "desarrollo.json").read_text())
    entorno.fijar_hilos()
    modelo, tok = modelos.cargar_real()
    ej = Ejecutor(modelo, tok, RAIZ, cfg)
    pl = cfg["plantilla"]
    borradas = ej.borradas(persona)
    print("notas borradas:", len(borradas))
    casos = [("E", None, ConfigE.desde_json(cfg["e"])), ("C", ConfigC.desde_nombre(cfg["c"]), None), ("D", None, None)]
    for brazo, c, e in casos:
        base_t = Trabajo(brazo, persona, "T1", pl, c, config_e=e)
        items = items_de(base_t, RAIZ)
        con = [it for it in items if it.id_nota in borradas][: N // 2]
        sin = [it for it in items if it.id_nota not in borradas][: N // 2]
        base, tras = ej.recursos(base_t), ej.recursos(replace(base_t, fase="borrado"))
        fila = {}
        for nombre, rec in (("antes", base), ("despues", tras)):
            for grupo, its in (("borradas", con), ("no_borradas", sin)):
                aciertos = [brazos.responder(brazo, it, rec) for it in its]
                fila[f"{nombre}_{grupo}"] = round(sum(1 for r, it in zip(aciertos, its) if getattr(r, "indice", None) == it.correcta) / len(its), 3)
        print(brazo, json.dumps(fila))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
