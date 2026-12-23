"""Tablas y lecturas de la lectura de notas largas, como se declararon en BITACORA.md antes de medir. Bootstrap de 10.000 por pares, semilla 0."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

import correr_duelo_largo as cdl
import correr_lectura as cl
import correr_lectura_larga as cll
import duelo_largo_analisis as dla
import pares_examen as pe
from envoltorio_analisis import _d, _ic, diferencia
from memoria_interna.estadistica import Medida, ic_bootstrap

UMBRAL = 80.0
NUEVAS = tuple(t for plan in (*cll.PLANES.values(), cll.CONTROL_9B) for ts in plan.values() for t in ts)
VIEJAS = {f"2b/{g}/{t}": f"{g}/{t}" for g in ("corta", "200", "1000") for t in ("B", "R")}  # ya medidas en el duelo largo
DIFERENCIAS = {"los 123 pares": [(f"9b/{g}/B", f"2b/{g}/B") for g in ("corta", "200", "1000")],
               "los 60 pares": [("9b/tema/B", "2b/tema/B"), *((f"{m}/tema/B", f"{m}/{otra}") for m in ("2b", "9b") for otra in ("200/B", "corta/B", "tema/R"))]}


def cargar(salida: Path, viejas: Path, ids: list[str], de_tema: list[str]) -> dict:
    x = {t: dla.cargar(salida, de_tema if "/tema/" in t else ids, (t,))[t] for t in NUEVAS}
    return x | {n: dla.cargar(viejas, ids, (v,))[v] for n, v in VIEJAS.items()}


def analizar(x: Mapping, ids: list[str], de_tema: list[str]) -> dict:
    en60 = np.isin(ids, de_tema)

    def medir(sel60: bool) -> dict:
        ac = {t: v["acierto"] if len(v["acierto"]) != len(ids) or not sel60 else v["acierto"][en60] for t, v in x.items() if sel60 or "/tema/" not in t}
        n = len(de_tema) if sel60 else len(ids)
        ceros, exacto = np.zeros(n, dtype=int), {t: a.all(axis=1).astype(float) for t, a in ac.items()}
        return {"pares_n": n, "correctos": {t: int(e.sum()) for t, e in exacto.items()}, "pares": {t: ic_bootstrap(Medida(e, ceros)) for t, e in exacto.items()},
                "preguntas": {t: ic_bootstrap(Medida(a.mean(axis=1), ceros)) for t, a in ac.items()},
                "diferencias": {f"{a} − {b}": diferencia(exacto[a], exacto[b], ceros) for a, b in DIFERENCIAS["los 60 pares" if sel60 else "los 123 pares"]}}

    r = {"los 123 pares": medir(False), "los 60 pares": medir(True)}
    mayor, tema = 100 * r["los 123 pares"]["pares"]["9b/200/B"][0], 100 * r["los 60 pares"]["pares"]["2b/tema/B"][0]
    return r | {"lecturas": {"un modelo mayor lo arregla": {"valor": mayor, "se_cumple": mayor >= UMBRAL}, "una nota de un solo tema lo arregla": {"valor": tema, "se_cumple": tema >= UMBRAL}}}


def a_markdown(r: Mapping) -> str:
    L = ["# Lectura de notas largas: ¿el modelo o el tipo de nota?", "", "Solo la nota exacta, como texto. B: nota entera. R: sin la frase original. Pares de desarrollo: no confirman nada.", ""]
    for g in ("los 123 pares", "los 60 pares"):
        x = r[g]
        L += [f"## {g.capitalize()}", "", "| Corrida | Pares correctos | Acierto por pregunta |", "|---|---|---|"]
        L += [f"| {t} | {_ic(x['pares'][t])} | {_ic(x['preguntas'][t])} |" for t in sorted(x["pares"])]
        L += ["", "| Diferencia pareada | Puntos |", "|---|---|"] + [f"| {n} | {_d(d)} |" for n, d in x["diferencias"].items()] + [""]
    L += ["## Lecturas declaradas (valor puntual, 80 % de los pares, 200 tokens)", ""]
    return "\n".join(L + [f"- «{n.capitalize()}»: {v['valor']:.1f} % → **{'se cumple' if v['se_cumple'] else 'no se cumple'}**." for n, v in r["lecturas"].items()]) + "\n"


def escribir(salida: Path) -> int:
    ids = sorted(pe.leer(cl.SALIDA / "seleccion.json")["preguntas"])
    de_tema = cll.elegidos(ids)
    r = json.loads(json.dumps(analizar(cargar(salida, cdl.SALIDA, ids, de_tema), ids, de_tema)))
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    (salida / "RESULTADOS.md").write_text(a_markdown(r))
    print(a_markdown(r))
    return 0
