"""Métricas y lecturas del diagnóstico de lectura, tal como se declararon en BITACORA.md antes de correr.

La métrica es el % de pares con las dos mitades correctas; se remuestrean pares (10.000 remuestreos, semilla 0).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import lectura_preguntas as lp
import pares_examen as pe
from envoltorio_analisis import _d, _ic, diferencia, sube
from memoria_interna.estadistica import Medida, _pts, ic_bootstrap

TIPOS = ("A", "B", "C", "E-200", "E-50-azar", "E-10-azar", "E-1", "E-10-C", "E0-1-justo", "E0-1", "E0-10-C")
CURVA = {1: "E-1", 10: "E-10-azar", 50: "E-50-azar", 200: "E-200"}
UMBRAL = 10.0
LECTURAS = {
    "El filtro estropea la lectura": ("E0-1", "E-1"),
    "La multitud estorba": ("E-1", "E-200"),
    "Buscar fuera ayuda sin entrenar": ("E-10-C", "E-200"),
    "El mismo contenido se lee peor desde la memoria que como texto": ("C", "E-10-C"),
}
CON_LA_NOTA = ("C", "E-10-C", "E0-10-C")  # se reportan también solo donde C trae la nota exacta en las dos mitades
GRUPOS = ("ninguna nota comparte palabras con la pregunta", "alguna nota comparte palabras con la pregunta")


def cargar(salida: Path) -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    """(pares, por corrida: aciertos, opción elegida y log-probabilidades con forma [pares, 2 personas]). Falla si falta algo."""
    from correr_pares import Corrida, leer

    ids, out, traidas = sorted(pe.leer(salida / "seleccion.json")["preguntas"]), {}, {}
    for t in TIPOS:
        regs = [{r["par"]: r for r in leer(Corrida(t, p), salida)} for p in pe.PERSONAS]
        if any(sorted(r) != ids for r in regs):
            raise ValueError(f"{t}: no están los mismos {len(ids)} pares en las dos personas")
        out[t] = {k: np.array([[r[i][k] for r in regs] for i in ids]) for k in ("acierto", "elegido", "logprobs")}
        if t in ("C", "E-10-C", "E0-10-C"):
            traidas[t] = [[r[i]["recuperadas" if t == "C" else "notas"] for r in regs] for i in ids]
    if not traidas["C"] == traidas["E-10-C"] == traidas["E0-10-C"]:
        raise ValueError("E-10-C o E0-10-C no usaron las notas que trajo C")
    out["C"]["trae_la_nota"] = np.array([[i in notas for notas in fila] for i, fila in zip(ids, traidas["C"])])
    return ids, out


def _resumen(x: dict[str, dict[str, np.ndarray]]) -> dict:
    n = len(x["A"]["acierto"])
    estrato = np.zeros(n, dtype=int)  # los pares son la unidad; no hay estratos
    exacto = {t: v["acierto"].all(axis=1).astype(float) for t, v in x.items()}
    return {
        "pares_n": n,
        "pares": {t: ic_bootstrap(Medida(v, estrato)) for t, v in exacto.items()},
        "preguntas": {t: ic_bootstrap(Medida(v["acierto"].mean(axis=1), estrato)) for t, v in x.items()},
        "lecturas": {k: d | {"si": sube(d, UMBRAL)} for k, (a, b) in LECTURAS.items() for d in [diferencia(exacto[a], exacto[b], estrato)]},
        "desplazamiento": diferencia(exacto["B"], exacto["E0-1"], estrato),
        "c_trae_la_nota": _pts(float(x["C"]["trae_la_nota"].mean())),
    }


def con_la_nota(x: dict[str, dict[str, np.ndarray]]) -> dict:
    """C, E-10-C y E0-10-C solo en los pares en que C trae la nota exacta en las dos mitades."""
    ambas = x["C"]["trae_la_nota"].all(axis=1)
    n = int(ambas.sum())
    return {"pares_n": n, "pares": {t: ic_bootstrap(Medida(x[t]["acierto"][ambas].all(axis=1).astype(float), np.zeros(n, dtype=int))) for t in CON_LA_NOTA} if n else {}}


def analizar(x: dict[str, dict[str, np.ndarray]], comparte: np.ndarray) -> dict:
    """`comparte`: por par, si alguna de sus notas comparte palabras de contenido con la pregunta."""
    from correr_lectura import IGUAL_MIN, JUSTO

    a, igual = x["A"], float((x[JUSTO]["elegido"] == x["B"]["elegido"]).mean())
    grupos = {}
    for nombre, mascara in zip(GRUPOS, (~comparte, comparte)):
        grupos[nombre] = _resumen({t: {k: v[mascara] for k, v in d.items()} for t, d in x.items()}) if mascara.any() else None
    exactos = int(a["acierto"].all(axis=1).sum())
    return {"control": {"A": {"pares_exactos": exactos, "pasa": not exactos}, JUSTO: {
                "misma_opcion": _pts(igual), "dif_max": float(np.abs(x[JUSTO]["logprobs"] - x["B"]["logprobs"]).max()), "pasa": igual >= IGUAL_MIN}},
            "todos": _resumen(x), "con_la_nota": con_la_nota(x), "grupos": grupos}


def _tabla_lecturas(r: dict) -> list[str]:
    L = ["| Lectura | Diferencia | Valor | Resultado |", "|---|---|---|---|"]
    return L + [f"| {k} | {a} − {b} | {_d(r['lecturas'][k])} | {'sí' if r['lecturas'][k]['si'] else 'no demostrado'} |" for k, (a, b) in LECTURAS.items()]


def a_markdown(r: dict) -> str:
    t, c, nota = r["todos"], r["control"], r["con_la_nota"]
    justo = c["E0-1-justo"]
    L = ["# Diagnóstico de lectura", "", f"{t['pares_n']} pares. Azar: 6.25 % de los pares. Exploratorio: no cambia el veredicto «A medias».", ""]
    if malos := [k for k, v in c.items() if not v["pasa"]]:
        L += [f"**FALLA EL CONTROL en {', '.join(malos)}. Nada de lo que sigue vale.**", ""]
    L += [f"Control: A da {c['A']['pares_exactos']} pares exactos; E0-1-justo elige lo mismo que B en {justo['misma_opcion']:.1f} % de las preguntas "
          f"(diferencia máxima de log-probabilidad: {justo['dif_max']:.2g}).", "",
          "| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |", "|---|---|---|"]
    L += [f"| {k} | {_ic(t['pares'][k])} | {_ic(t['preguntas'][k])} |" for k in TIPOS]
    L += ["", "## Lecturas declaradas", "", *_tabla_lecturas(t), "", "Curva de E según las notas en memoria: "
          + "; ".join(f"{n}: {_ic(t['pares'][k])}" for n, k in CURVA.items()) + ".", "", "## Descriptivo, sin umbral", "",
          f"C trae la nota exacta en {t['c_trae_la_nota']:.1f} % de las preguntas.", "",
          f"Coste del desplazamiento, B − E0-1: {_d(t['desplazamiento'])}.", "",
          f"### Pares en que C trae la nota exacta en las dos mitades: {nota['pares_n']}", "", "| Corrida | Pares con las dos mitades correctas |", "|---|---|"]
    L += [f"| {k} | {_ic(v)} |" for k, v in nota["pares"].items()]
    for nombre, g in r["grupos"].items():
        L += ["", f"### Pares en que {nombre}", ""]
        if g is None:
            L.append("Ninguno.")
            continue
        L += [f"{g['pares_n']} pares. C trae la nota exacta en {g['c_trae_la_nota']:.1f} % de las preguntas.", "", "| Corrida | Pares con las dos mitades correctas |", "|---|---|"]
        L += [f"| {k} | {_ic(g['pares'][k])} |" for k in TIPOS]
        L += ["", "| Diferencia | Valor |", "|---|---|", *(f"| {a} − {b} | {_d(g['lecturas'][k])} |" for k, (a, b) in LECTURAS.items())]
    return "\n".join(L) + "\n"


def escribir(salida: Path) -> int:
    ids, x = cargar(salida)
    pares = {p["id"]: p for p in pe.leer(lp.CANDIDATAS)["pares"]}
    r = analizar(x, np.array([lp.comparte(pares[i]) for i in ids]))
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    (salida / "RESULTADOS.md").write_text(a_markdown(r))
    print(a_markdown(r))
    return 0 if all(c["pasa"] for c in r["control"].values()) else 3
