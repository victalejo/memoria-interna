"""Medidas y lecturas del selector de notas, tal como se declararon en BITACORA.md antes de medir.

Cada par aporta la media de sus dos preguntas; se remuestrean pares (10.000 remuestreos, semilla 0).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import pares_examen as pe
import selectores as se
from envoltorio_analisis import _ic
from memoria_interna.estadistica import Medida, ic_bootstrap

CORTES = (1, 3, 10)
GEMMA = [f"gemma-c{c:02d}-{r}{x}" for c in se.CAPAS for r in se.RESUMENES for x in ("", "-centrado")]
SELECTORES = ["bge-base", "bge-base-prefijo", "arctic-l-v2", "qwen3-embedding", "qwen3-reranker", *GEMMA, "gemma-juez"]
GRUPOS = ("total", "sin palabras compartidas", "con palabras compartidas")
MINIMO_TOTAL, MINIMO_SIN = 85.0, 75.0
CENTRADO = "no vuelve a leer notas, pero cambia la media que se resta a todas"


def recalculo(nombre: str) -> str:
    if nombre in ("qwen3-reranker", "gemma-juez"):
        return "no: no guarda nada de las notas"
    return CENTRADO if nombre.endswith("-centrado") else "no"


def cargar(nombre: str, pares, salida: Path) -> dict[str, list[int]]:
    """Por par, el puesto de la nota correcta en cada persona."""
    regs = [json.loads(l) for l in (salida / "posiciones" / f"{nombre}.jsonl").read_text().splitlines()]
    x = {(r["persona"], r["par"]): r["puesto"] for r in regs}
    ids = sorted({r["par"] for r in regs})
    if len(x) != len(regs) or set(x) != {(p, i) for p in pe.PERSONAS for i in ids} or not set(ids) <= set(pares):
        raise ValueError(f"{nombre}: faltan o sobran preguntas")
    return {i: [x[p, i] for p in pe.PERSONAS] for i in ids}


def medir(puestos: dict[str, list[int]], ids) -> dict:
    x = np.array([puestos[i] for i in ids])
    return {"pares_n": len(ids), **{str(k): ic_bootstrap(Medida((x <= k).mean(axis=1), np.zeros(len(ids), dtype=int))) for k in CORTES}}


def analizar(puestos: dict[str, dict[str, list[int]]], comparte: dict[str, bool], acertados) -> dict:
    out = {}
    for s, x in puestos.items():
        out[s] = {}
        for nombre, base in (("todos", list(x)), ("B acierta", [i for i in x if i in acertados])):
            sin = [i for i in base if not comparte[i]]
            grupos = zip(GRUPOS, (base, sin, [i for i in base if comparte[i]]))
            out[s][nombre] = {g: medir(x, ids) for g, ids in grupos if ids}
    def tres(s, g):
        return 100 * out[s]["todos"][g]["3"][0]
    llegan = [s for s in out if tres(s, GRUPOS[0]) >= MINIMO_TOTAL and tres(s, GRUPOS[1]) >= MINIMO_SIN]
    completos = [s for s in out if len(puestos[s]) == len(comparte)]  # otra muestra no se compara
    mejor = max(completos, key=lambda s: tuple(out[s]["todos"][GRUPOS[0]][str(k)][0] for k in (3, 1, 10)))
    return {"selectores": out, "basta_sin_entrenar": bool(llegan), "llegan": llegan, "mejor": mejor,
            "incompletos": {s: len(x) for s, x in puestos.items() if len(x) < len(comparte)}}


def _tabla(r: dict, base: str) -> list[str]:
    L = ["| Selector | Preguntas | Puesto 1 | Entre 3 | Entre 10 |", "|---|---|---|---|---|"]
    return L + [f"| {s} | {2 * x[base][GRUPOS[0]]['pares_n']} | " + " | ".join(_ic(x[base][GRUPOS[0]][str(k)]) for k in CORTES) + " |" for s, x in r["selectores"].items()]


def _tabla_grupos(r: dict, base: str) -> list[str]:
    ns = [next(iter(r["selectores"].values()))[base][g]["pares_n"] for g in GRUPOS[1:]]
    L = [f"| Selector | Sin ({ns[0]} pares): puesto 1 | entre 3 | entre 10 | Con ({ns[1]} pares): puesto 1 | entre 3 | entre 10 |", "|---|---|---|---|---|---|---|"]
    return L + [f"| {s} | " + " | ".join(_ic(x[base][g][str(k)]) for g in GRUPOS[1:] for k in CORTES) + " |" for s, x in r["selectores"].items()]


def _seg(s: float) -> str:
    return f"{s:.1f} s" if s >= 1 else f"{1000 * s:.1f} ms"


def a_markdown(r: dict, tiempos: dict[str, dict], control: dict) -> str:
    m = r["selectores"][r["mejor"]]["todos"]
    L = ["# Selector de notas, paso 1: medir sin entrenar", "",
         "% de preguntas con la nota correcta arriba, entre las 200 de su memoria. Nada se entrenó ni se generaron respuestas. Pares de desarrollo: sirven para elegir, no para confirmar.", "",
         f"**Aviso:** se probaron {len(r['selectores'])} variantes sobre las mismas preguntas, así que el mejor número sale algo optimista. Con preguntas nuevas cabe esperar menos.", "",
         f"Control: bge-base sin prefijo trae las mismas 10 notas que C en {control['mismas_10']} de {control['preguntas']} preguntas ({control['mismo_orden']} en el mismo orden).", ""]
    if r["incompletos"]:
        L += [f"**Medidos en menos preguntas, por tiempo:** {', '.join(f'{s} ({2 * n})' for s, n in r['incompletos'].items())}. Es otra muestra: no compiten por el mejor de aquí.", ""]
    L += ["## Lecturas declaradas", "",
          f"- **«Basta sin entrenar»** (entre las 3 primeras: ≥ {MINIMO_TOTAL:.0f} % del total y ≥ {MINIMO_SIN:.0f} % sin palabras compartidas): "
          + (f"**sí**, llegan {', '.join(r['llegan'])}." if r["llegan"] else "**no**, no llega ninguno."),
          f"- **Mejor de aquí** (más preguntas entre las 3 primeras): {r['mejor']}, con {_ic(m[GRUPOS[0]]['3'])} del total y {_ic(m[GRUPOS[1]]['3'])} sin palabras compartidas."]
    for titulo, base in (("Las 320 preguntas", "todos"), ("Solo los pares en que B acertó", "B acierta")):
        L += ["", f"## {titulo}", "", *_tabla(r, base), "", "Según si alguna nota del par comparte palabras de contenido con la pregunta:", "", *_tabla_grupos(r, base)]
    L += ["", "## Tiempos en el Mac", "", "Mediana de una en una, con otras aplicaciones abiertas: orden de magnitud, no una medida fina.", "",
          "| Selector | Por pregunta, con 200 notas | Por nota nueva | ¿Una nota nueva obliga a recalcular las anteriores? |", "|---|---|---|---|"]
    L += [f"| {s} | {_seg(tiempos[s]['seg_por_pregunta'])} | {'–' if s in ('qwen3-reranker', 'gemma-juez') else _seg(tiempos[s]['seg_por_nota_nueva'])} | {recalculo(s)} |" for s in r["selectores"]]
    return "\n".join(L) + "\n"


def escribir(banco, salida: Path) -> int:
    control = json.loads((salida / "control.json").read_text())
    r = analizar({s: cargar(s, banco.pares, salida) for s in SELECTORES}, banco.comparte, banco.acertados)
    tiempos = {s: json.loads((salida / "tiempos" / f"{s}.json").read_text()) for s in SELECTORES}
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    md = a_markdown(r, tiempos, control)
    (salida / "RESULTADOS.md").write_text(md)
    print(md)
    return 0 if control["pasa"] else 3
