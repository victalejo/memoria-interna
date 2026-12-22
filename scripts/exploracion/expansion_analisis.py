"""Medidas y lecturas de la expansión al guardar, tal como se declararon en BITACORA.md antes de medir."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import selector_analisis as sa
from envoltorio_analisis import _d, diferencia
from correr_expansion import VARIANTES

BASES = (("todos", "Las 320 preguntas"), ("B acierta", "Solo los 123 pares en que B acertó"))


def diferencias(puestos: dict, comparte: dict[str, bool], acertados) -> dict:
    """Con expansión menos sin ella, en puntos: por par, la media de sus dos preguntas."""
    out = {}
    for sin, con in VARIANTES.items():
        out[con] = {}
        for base, _ in BASES:
            ids = [i for i in sorted(comparte) if base == "todos" or i in acertados]
            grupos = zip(sa.GRUPOS, (ids, [i for i in ids if not comparte[i]], [i for i in ids if comparte[i]]))
            out[con][base] = {}
            for g, ii in grupos:
                a, b = (np.array([puestos[s][i] for i in ii]) for s in (con, sin))
                out[con][base][g] = {str(k): diferencia((a <= k).mean(axis=1), (b <= k).mean(axis=1), np.zeros(len(ii), dtype=int)) for k in sa.CORTES}
    return out


def analizar(puestos: dict, comparte: dict[str, bool], acertados) -> dict:
    r = sa.analizar(puestos, comparte, acertados)
    r["llegan"] = [s for s in r["llegan"] if s in VARIANTES.values()]
    r["basta_sin_entrenar"] = bool(r["llegan"])
    return r | {"diferencias": diferencias(puestos, comparte, acertados)}


def a_markdown(r: dict, tiempos: dict, gen: dict, controles: dict, variantes: int) -> str:
    m = r["selectores"][r["mejor"]]["todos"]
    L = ["# Selector de notas, paso 2, parte A: expansión al guardar", "",
         "Gemma escribe 12 preguntas por nota al guardarla. Puntaje de una nota: el mayor coseno entre la pregunta y {la nota, sus 12 preguntas}. "
         "Nada se entrenó. Pares de desarrollo: sirven para elegir, no para confirmar.", "",
         f"**Aviso:** ya son {variantes} variantes sobre las mismas preguntas, así que el mejor número sale algo optimista. Con preguntas nuevas cabe esperar menos.", "",
         "Control: sin expansión, puestos distintos de los del paso 1 en " + " y ".join(f"{len(c['distintas'])} de {c['preguntas']} preguntas ({n})" for n, c in controles.items()) + ".", "",
         f"Preguntas generadas: {gen['preguntas']} para {gen['notas']} notas; {gen['notas_con_menos_de_12']} notas con menos de 12 (la que menos, {gen['minimo']}).", "",
         "## Lecturas declaradas", "",
         f"- **«Basta»** (entre las 3 primeras: ≥ {sa.MINIMO_TOTAL:.0f} % del total y ≥ {sa.MINIMO_SIN:.0f} % sin palabras compartidas): "
         + (f"**sí**, llega {', '.join(r['llegan'])}." if r["llegan"] else "**no**, no llega ninguna."),
         f"- **La marca, contando el paso 1:** {r['mejor']}, con {sa._ic(m[sa.GRUPOS[0]]['3'])} entre las 3 primeras del total y {sa._ic(m[sa.GRUPOS[1]]['3'])} sin palabras compartidas."]
    vista = {"selectores": {s: r["selectores"][s] for par in VARIANTES.items() for s in par}}
    for base, titulo in BASES:
        L += ["", f"## {titulo}", "", *sa._tabla(vista, base), "", "Según si alguna nota del par comparte palabras de contenido con la pregunta:", "", *sa._tabla_grupos(vista, base),
              "", "Con expansión menos sin ella, en puntos:", "", "| Variante | Grupo | Puesto 1 | Entre 3 | Entre 10 |", "|---|---|---|---|---|"]
        L += [f"| {s} | {g} | " + " | ".join(_d(x[base][g][str(k)]) for k in sa.CORTES) + " |" for s, x in r["diferencias"].items() for g in sa.GRUPOS]
    L += ["", f"## Tiempos en {gen['maquina']}", "", "Mediana de una en una. No son comparables con los del paso 1, que se midieron en el Mac; bge-base va en CPU. Una nota nueva no obliga a recalcular las anteriores.", "",
          "| Variante | Por pregunta, con 200 notas | Por nota nueva | De eso, generar | De eso, codificar |", "|---|---|---|---|---|"]
    L += [f"| {s} | " + " | ".join(sa._seg(tiempos[s][k]) for k in ("seg_por_pregunta", "seg_por_nota_nueva", "seg_generar", "seg_codificar")) + " |" for s in VARIANTES.values()]
    return "\n".join(L) + "\n"


def escribir(banco, salida: Path, paso_1: Path) -> int:
    puestos = {s: sa.cargar(s, banco.pares, paso_1) for s in sa.SELECTORES} | {s: sa.cargar(s, banco.pares, salida) for s in VARIANTES.values()}
    r = analizar(puestos, banco.comparte, banco.acertados)
    tiempos = {s: json.loads((salida / "tiempos" / f"{s}.json").read_text()) for s in VARIANTES.values()}
    gen, controles = (json.loads((salida / f"{n}.json").read_text()) for n in ("generacion", "control"))
    guardado = r | {"selectores": {s: x for s, x in r["selectores"].items() if s in (*VARIANTES, *VARIANTES.values())}}
    (salida / "analisis.json").write_text(json.dumps(guardado, indent=1, ensure_ascii=False))
    md = a_markdown(r, tiempos, gen, controles, len(puestos))
    (salida / "RESULTADOS.md").write_text(md)
    print(md)
    return 0 if r["basta_sin_entrenar"] else 1
