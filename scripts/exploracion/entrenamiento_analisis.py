"""Tablas y lecturas de la pieza entrenada, tal como se declararon en BITACORA.md antes de entrenar.

Cada pregunta vale el promedio de sus tres semillas; cada par del diagnóstico, la media de sus dos preguntas. Se remuestrean pares.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import correr_entrenamiento as en
import selector_analisis as sa
from envoltorio_analisis import _d, _ic, diferencia, sube
from memoria_interna.estadistica import Medida, ic_bootstrap

MARCA = "qwen3-embedding"
MINIMO_ENTRENAMIENTO = 85.0


def _pct(x: np.ndarray):
    return ic_bootstrap(Medida(x, np.zeros(len(x), dtype=int)))


def aciertos(por_semilla: Sequence[Mapping[str, Sequence[int]]], ids: Sequence[str], k: int) -> np.ndarray:
    """Por id, la fracción de sus puestos (dos por semilla) que quedan entre los k primeros."""
    return np.mean([[np.mean([r <= k for r in x[i]]) for i in ids] for x in por_semilla], axis=0)


def diagnostico(puestos: Mapping[str, Sequence[Mapping]], marca: Mapping, comparte: Mapping[str, bool]) -> dict:
    ids = sorted(comparte)
    grupos = dict(zip(sa.GRUPOS, (ids, [i for i in ids if not comparte[i]], [i for i in ids if comparte[i]])))
    out: dict = {}
    for s, xs in ({MARCA: [marca]} | dict(puestos)).items():
        out[s] = {g: {"pares_n": len(ii)} | {str(k): _pct(aciertos(xs, ii, k)) for k in sa.CORTES} for g, ii in grupos.items()}
        if s != MARCA:
            out[s]["diferencia"] = {g: {str(k): diferencia(aciertos(xs, ii, k), aciertos([marca], ii, k), np.zeros(len(ii), dtype=int)) for k in sa.CORTES} for g, ii in grupos.items()}
            out[s]["por_semilla"] = [{g: {str(k): 100 * float(aciertos([x], ii, k).mean()) for k in sa.CORTES} for g, ii in grupos.items()} for x in xs]
    return out


def lecturas(x: Mapping) -> dict:
    """Solo para la pieza sobre Gemma."""
    total, sin = sa.GRUPOS[:2]
    d = x["diferencia"]
    return {"mejora": sube(d[total]["3"]) and sube(d[sin]["3"]), "basta": 100 * x[total]["3"][0] >= sa.MINIMO_TOTAL and 100 * x[sin]["3"][0] >= sa.MINIMO_SIN}


def _validacion(regs: Mapping, base: str, n: int, clave: str, semillas) -> list[dict[str, list[int]]]:
    xs = [regs[en.nombre_de(base, n, s)][clave] for s in semillas]
    return [{i: [x[m][i] for m in x] for i in next(iter(x.values()))} for x in xs]


def curva(regs: Mapping, base: str, tamanos: Sequence[int], semillas: Sequence[int]) -> dict:
    out: dict = {"tamanos": {}}
    val = {n: _validacion(regs, base, n, "puestos_validacion", semillas) for n in tamanos}
    ids = sorted(val[tamanos[0]][0])
    for n in tamanos:
        rs = [regs[en.nombre_de(base, n, s)] for s in semillas]
        out["tamanos"][str(n)] = {"validacion": {str(k): _pct(aciertos(val[n], ids, k)) for k in sa.CORTES}, "mrr": float(np.mean([max(r["mrr_validacion"]) for r in rs])),
                                  "suma": {str(k): _pct(aciertos(_validacion(regs, base, n, "puestos_validacion_suma", semillas), ids, k)) for k in sa.CORTES},
                                  "entrenamiento_3": 100 * float(np.mean([aciertos([r["puestos_entrenamiento"]], sorted(r["puestos_entrenamiento"]), 3).mean() for r in rs])),
                                  "epocas": [r["epoca"] for r in rs], "perdida_final": [r["perdida"][r["epoca"]] for r in rs]}
    a, b = sorted(tamanos)[-1], sorted(tamanos)[-2]
    out["diferencia"] = diferencia(aciertos(val[a], ids, 3), aciertos(val[b], ids, 3), np.zeros(len(ids), dtype=int))
    out["lectura"] = "faltan datos" if sube(out["diferencia"]) else "falta modelo" if out["tamanos"][str(a)]["entrenamiento_3"] < MINIMO_ENTRENAMIENTO else "no generaliza"
    return out


def a_markdown(r: Mapping) -> str:
    e, dx, lec = r["eleccion"], r["diagnostico"], r["lecturas"]
    L = ["# Selector de notas, paso 2, parte B: pieza entrenada", "",
         "Pares de desarrollo, medidos una sola vez con la configuración ya elegida. **Límite:** entrenamiento, validación y diagnóstico los escribió Claude; "
         "un buen resultado no demuestra que funcione con notas de personas reales.", "", "## Lecturas declaradas (solo la pieza sobre Gemma)", "",
         f"- **«Mejora»** sobre la marca, en el total y sin palabras compartidas: **{'sí' if lec['mejora'] else 'no'}**.",
         f"- **«Basta»** (≥ {sa.MINIMO_TOTAL:.0f} % y ≥ {sa.MINIMO_SIN:.0f} %): **{'sí' if lec['basta'] else 'no'}**.",
         f"- **Curva:** **{r['curvas'][e['capa']]['lectura']}**.", "", "## Diagnóstico: 320 preguntas, promedio de tres semillas", "",
         "| Selector | Grupo | Puesto 1 | Entre 3 | Entre 10 |", "|---|---|---|---|---|"]
    L += [f"| {s} | {g} ({x[g]['pares_n']} pares) | " + " | ".join(_ic(x[g][str(k)]) for k in sa.CORTES) + " |" for s, x in dx.items() for g in sa.GRUPOS]
    L += ["", f"Diferencia contra la marca ({MARCA} sin entrenar), en puntos:", "", "| Selector | Grupo | Puesto 1 | Entre 3 | Entre 10 |", "|---|---|---|---|---|"]
    L += [f"| {s} | {g} | " + " | ".join(_d(x["diferencia"][g][str(k)]) for k in sa.CORTES) + " |" for s, x in dx.items() if "diferencia" in x for g in sa.GRUPOS]
    L += ["", "Entre las 3 primeras, por semilla (total / sin / con):", "", "| Selector | " + " | ".join(f"Semilla {s}" for s in e["semillas"]) + " |", "|---|" + "---|" * len(e["semillas"])]
    L += [f"| {s} | " + " | ".join(" / ".join(f"{y[g]['3']:.1f}" for g in sa.GRUPOS) for y in x["por_semilla"]) + " |" for s, x in dx.items() if "por_semilla" in x]
    L += ["", "## Elección, solo con la validación", "", f"Capa **{e['capa']}**. Épocas elegidas (desde 0): " + ", ".join(f"{n}: {k}" for n, k in e["epocas"].items()) + ".", "",
          "| Capa | Entre 3 | Promedio de 1/puesto |", "|---|---|---|"]
    L += [f"| {c} | {x['entre_3']} de {x['de']} ({100 * x['entre_3'] / x['de']:.1f} %) | {x['mrr']:.3f} |" for c, x in e["por_capa"].items()]
    L += ["", "## Curva, en la validación", "", "No se compara con el diagnóstico ni con los listones: las notas ajenas de la validación son más fáciles de descartar.", "",
          "| Base | Preguntas | Entre 3 | 1/puesto | Con la suma, entre 3 | Entre 3 en entrenamiento | Épocas |", "|---|---|---|---|---|---|---|"]
    L += [f"| {b} | {n} | {_ic(x['validacion']['3'])} | {x['mrr']:.3f} | {_ic(x['suma']['3'])} | {x['entrenamiento_3']:.1f} % | {', '.join(map(str, x['epocas']))} |" for b, c in r["curvas"].items() for n, x in c["tamanos"].items()]
    L += ["", *(f"- {b}, 500 menos 250, entre las 3 primeras: {_d(c['diferencia'])}." for b, c in r["curvas"].items()),
          "", "## Descartes del juez, por pregunta", "", "| Preguntas | Descartadas: mediana | p90 | Actúa el tope de 10 en | Llegaban, sin tope: mediana | p90 |", "|---|---|---|---|---|---|"]
    L += [f"| {n} | {x['descartadas_mediana']:.0f} | {x['descartadas_p90']:.0f} | {x['actua_el_tope']} | {x['llegaban_mediana']:.0f} | {x['llegaban_p90']:.0f} |" for n, x in r["descartes"].items()]
    return "\n".join(L) + "\n"


def escribir(banco, salida: Path, paso_1: Path) -> int:
    e, regs = json.loads((salida / "eleccion.json").read_text()), en.leer_registros(salida)
    neg = json.loads((salida / "negativos.json").read_text())
    marca = sa.cargar(MARCA, banco.pares, paso_1)
    puestos = {s: [sa.cargar(f"{s}-s{k}", banco.pares, salida / "diagnostico") for k in e["semillas"]] for s in en.SELECTORES}
    dx = diagnostico(puestos, marca, banco.comparte)
    r = {"eleccion": e, "diagnostico": dx, "lecturas": lecturas(dx["pieza-gemma"]), "curvas": {b: curva(regs, b, en.TAMANOS, e["semillas"]) for b in (e["capa"], en.REFERENCIA)},
         "descartes": {str(n): neg[str(n)]["resumen"] for n in en.TAMANOS}}
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    md = a_markdown(r)
    (salida / "RESULTADOS.md").write_text(md)
    print(md)
    return 0
