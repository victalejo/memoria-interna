"""Validez, tablas y lecturas del examen final, tal como se declararon en BITACORA.md antes de abrirlo."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import correr_final as cf
import correr_pares as cp
import lectura_preguntas as lp
import pares_examen as pe
from correr_pares import Corrida, leer
from envoltorio_analisis import _d, _ic, diferencia
from memoria_interna.estadistica import Medida, ic_bootstrap

UTIL_MIN, LIMPIO_MAX, IGUAL_MIN, UMBRAL = 0.70, 0.15, 0.99, 10.0
NOMBRES = {"B": "B: nota exacta en el prompt", "C": "C: bge-base y prompt, congelado", "E": "E: memoria interna, congelada", "M": "M: D y memoria E0, sistema final",
           "P": "P: D y prompt", "Q": "Q: qwen3-embedding y prompt", "M-sin": "M-sin: M sin la nota exacta", cf.JUSTO: "E0-1-justo: nota exacta en memoria"}
LECTURAS = (("C", "Principal. ¿El sistema nuevo supera al buscador original con prompt?"), ("Q", "¿Supera a un buscador moderno sin entrenar?"),
            ("E", "¿Cuánto mejoró la memoria interna?"), ("P", "¿Memoria o prompt, con las mismas notas?"))
GRUPOS = ("todos", "con palabras compartidas", "sin palabras compartidas")
SELECTORES = {cf.PESOS: ("M", "P"), cf.QWEN: ("Q",)}


def cargar(salida: Path, ids: Sequence[str], diez: Mapping) -> dict[str, dict[str, np.ndarray]]:
    """Por corrida, acierto y opción elegida [pares, personas]. Se niega si falta algún registro o si se usaron otras notas."""
    out = {}
    for t in cf.TIPOS:
        regs = [{r["par"]: r for r in leer(Corrida(t, p), salida)} for p in pe.PERSONAS]
        if any(sorted(r) != sorted(ids) for r in regs) or any(len(leer(Corrida(t, p), salida)) != len(ids) for p in pe.PERSONAS):
            raise ValueError(f"{t}: no están los {len(ids)} pares una vez por persona")
        for p, r in zip(pe.PERSONAS, regs):
            for i in ids if t in ("M", "P", "Q", "M-sin") else ():
                lista = diez[cf.QWEN if t == "Q" else cf.PESOS][p, i]
                if r[i]["notas"] != [n for n in lista if t != "M-sin" or n != i][: cf.K]:
                    raise ValueError(f"{t} {p} {i}: no usó las notas del selector en su orden")
        out[t] = {k: np.array([[r[i][k] for r in regs] for i in ids]) for k in ("acierto", "elegido")}
    return out


def veredicto(d: Mapping) -> str:
    lo, hi = d["ic"]
    return "gana" if d["puntos"] >= UMBRAL and lo > 0 else "pierde" if d["puntos"] <= -UMBRAL and hi < 0 else "sin diferencia demostrada"


def _acierto(v: np.ndarray) -> dict:
    return {"n": int(v.size), "pct": round(100 * float(v.mean()), 1) if v.size else None}


def busqueda(x: Mapping, ids: Sequence[str], diez: Mapping, comparte: Mapping[str, bool]) -> dict:
    """Descriptivo: cuánto trae cada selector la nota exacta, y el acierto cuando la trae entre las 2 y cuando no."""
    con = np.array([comparte[i] for i in ids], dtype=bool)
    out = {}
    for nombre, tipos in SELECTORES.items():
        trae = {k: np.array([[i in diez[nombre][p, i][:k] for p in pe.PERSONAS] for i in ids]) for k in (1, cf.K)}
        out[nombre] = {}
        for g, m in zip(GRUPOS, (np.ones(len(ids), dtype=bool), con, ~con)):
            t = trae[cf.K][m]
            out[nombre][g] = {"pares_n": int(m.sum()),
                              "trae": {str(k): {"preguntas": _acierto(v[m])["pct"], "pares": _acierto(v[m].all(axis=1))["pct"]} for k, v in trae.items()},
                              "acierto": {c: {"con": _acierto(x[c]["acierto"][m][t]), "sin": _acierto(x[c]["acierto"][m][~t])} for c in tipos}}
    return out


def analizar(x: Mapping, ids: Sequence[str], diez: Mapping, comparte: Mapping[str, bool]) -> dict:
    ceros = np.zeros(len(ids), dtype=int)
    par = {t: v["acierto"].all(axis=1).astype(float) for t, v in x.items()}
    pregunta = {t: v["acierto"].mean(axis=1) for t, v in x.items()}
    igual = float((x[cf.JUSTO]["elegido"] == x["B"]["elegido"]).mean())
    validez = {"B": {"valor": float(par["B"].mean()), "pasa": bool(par["B"].mean() >= UTIL_MIN)}, "M-sin": {"valor": float(par["M-sin"].mean()), "pasa": bool(par["M-sin"].mean() <= LIMPIO_MAX)},
               cf.JUSTO: {"valor": igual, "pasa": igual >= IGUAL_MIN}}
    difs = {b: {"pares": diferencia(par["M"], par[b], ceros), "preguntas": diferencia(pregunta["M"], pregunta[b], ceros)} for b, _ in LECTURAS}
    return {"pares_n": len(ids), "comparten_palabras": sum(comparte[i] for i in ids), "vale": all(v["pasa"] for v in validez.values()), "validez": validez,
            "correctos": {t: int(v.sum()) for t, v in par.items()}, "pares": {t: ic_bootstrap(Medida(v, ceros)) for t, v in par.items()},
            "preguntas": {t: ic_bootstrap(Medida(v, ceros)) for t, v in pregunta.items()},
            "lecturas": {b: d | {"resultado": veredicto(d["pares"])} for b, d in difs.items()}, "busqueda": busqueda(x, ids, diez, comparte)}


def _a(v: Mapping) -> str:
    return "–" if v["pct"] is None else f"{v['pct']:.1f} % (n = {v['n']})"


def a_markdown(r: Mapping, referencia: Mapping) -> str:
    v, n = r["validez"], r["pares_n"]
    L = ["# Examen final: los 160 pares, una sola vez", "", "Sistema final: D-final-s0, sin palabras, sus 2 primeras notas, en memoria E0.", "", "## Validez", "", "| Condición | Valor | |", "|---|---|---|"]
    L += [f"| {c} | {100 * v[k]['valor']:.1f} % | {'pasa' if v[k]['pasa'] else '**FALLA**'} |" for k, c in (
        ("B", "B llega al 70 % de los pares"), ("M-sin", "M-sin da 15 % o menos"), (cf.JUSTO, "E0-1-justo elige lo mismo que B en el 99 % o más"))]
    L += ["", "El examen vale." if r["vale"] else "**El examen NO vale: no se lee nada de lo que sigue y no se repite.**"]
    L += ["", f"## Corridas: {n} pares, dos personas espejo", "", "| Corrida | Pares con las dos mitades correctas | Acierto por pregunta | Referencia, A100 (pares) |", "|---|---|---|---|"]
    L += [f"| {NOMBRES[t]} | {_ic(r['pares'][t])} ({r['correctos'][t]}) | {_ic(r['preguntas'][t])} | {f'{100 * referencia[t]:.1f} %' if t in referencia else '–'} |" for t in cf.TIPOS]
    L += ["", "## Lecturas declaradas", "", f"«Gana»: {UMBRAL:.0f} puntos o más con el intervalo por encima de 0; «pierde», lo contrario. **Son cuatro comparaciones, sin corregir.**", "",
          "| Comparación | Pares, en puntos | Acierto por pregunta | Resultado de M |", "|---|---|---|---|"]
    L += [f"| M − {b}. {q} | {_d(x['pares'])} | {_d(x['preguntas'])} | **{x['resultado']}** |" for b, q in LECTURAS for x in [r["lecturas"][b]]]
    L += ["", "## Descriptivo: la nota exacta", "", "| Selector | Pares | Puesto 1: preguntas / pares | Entre 2: preguntas / pares |", "|---|---|---|---|"]
    L += [f"| {s} | {g} ({y['pares_n']}) | " + " | ".join(f"{y['trae'][k]['preguntas']:.1f} % / {y['trae'][k]['pares']:.1f} %" for k in ("1", str(cf.K))) + " |" for s, x in r["busqueda"].items() for g, y in x.items() if y["pares_n"]]
    L += ["", "| Corrida | Pares | Acierto por pregunta con la exacta entre las 2 | Sin ella |", "|---|---|---|---|"]
    L += [f"| {c} | {g} | {_a(z['con'])} | {_a(z['sin'])} |" for x in r["busqueda"].values() for c in next(iter(x.values()))["acierto"] for g, y in x.items() for z in [y["acierto"][c]]]
    L += ["", "## Límites", "", "- Es la segunda vez que se usan estos pares: ya se corrieron con C y E.", "- Las preguntas y las notas las escribió Claude.",
          f"- La mayoría de las notas comparte palabras con su pregunta: en {r['comparten_palabras']} de los {n} pares, al menos una de las dos.", "- Los números de la A100 son solo referencia: las comparaciones son todas de esta corrida."]
    return "\n".join(L) + "\n"


def escribir(salida: Path) -> int:
    datos, reparto, _ = cf.CONJUNTOS["examen"].cargar()
    ids, por_id = sorted(reparto["preguntas"]), {p["id"]: p for p in datos["pares"]}
    diez = cf.leer_diez(salida / "posiciones")
    r = analizar(cargar(salida, ids, diez), ids, diez, {i: lp.comparte(por_id[i]) for i in ids})
    antes = json.loads((cp.SALIDA / "analisis.json").read_text())["metricas"]["pares"]
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    md = a_markdown(json.loads(json.dumps(r)), {t: antes[t][0] for t in ("B", "C", "E")})
    (salida / "RESULTADOS.md").write_text(md)
    print(md)
    return 0 if r["vale"] else 3
