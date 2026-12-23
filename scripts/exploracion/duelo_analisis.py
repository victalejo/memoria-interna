"""Tablas y lecturas del duelo, tal como se declararon en BITACORA.md antes de medir.

La métrica es el % de pares con las dos mitades correctas; se remuestrean pares (10.000 remuestreos, semilla 0).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

import correr_duelo as cd
import correr_lectura as cl
import duelo_tiempos as dt
import lectura_preguntas as lp
import pares_examen as pe
from correr_pares import Corrida, leer
from envoltorio_analisis import _d, _ic, diferencia
from memoria_interna.estadistica import Medida, _pts, ic_bootstrap

MARGEN = 10.0
REFERENCIAS, MEMORIAS = ("A", "B", cd.JUSTO), ("E", "E0")
TIPOS = (*REFERENCIAS, *(f"{b}-{k}" for k in cd.KS for b in ("P", *MEMORIAS)))


def cargar(salida: Path, ids: list[str], diez: Mapping) -> dict[str, dict[str, np.ndarray]]:
    """Por corrida: aciertos y elección [pares, 2 personas]. Falla si falta algo o si P, E y E0 no usaron las notas del selector en su orden."""
    out = {}
    for t in TIPOS:
        regs = [{r["par"]: r for r in leer(Corrida(t, p), salida)} for p in pe.PERSONAS]
        if any(sorted(r) != ids for r in regs):
            raise ValueError(f"{t}: no están los mismos {len(ids)} pares en las dos personas")
        if t not in REFERENCIAS and any(r[i]["notas"] != diez[p, i][: int(t.split("-")[1])] for p, r in zip(pe.PERSONAS, regs) for i in ids):
            raise ValueError(f"{t}: no usó las notas del selector en su orden")
        out[t] = {k: np.array([[r[i][k] for r in regs] for i in ids]) for k in ("acierto", "elegido")}
    return out


def lectura(d: Mapping) -> list[str]:
    """`d`: memoria − prompt, en puntos."""
    lo, hi = d["ic"]
    out = ["empata"] if -MARGEN <= lo and hi <= MARGEN else []
    out += ["pierde"] if hi < 0 else ["gana"] if lo > 0 else []
    return out or ["no demostrado"]


def resumen(x: Mapping, mascara: np.ndarray | None = None) -> dict:
    x = {t: {k: v if mascara is None else v[mascara] for k, v in y.items()} for t, y in x.items()}
    n = len(x["A"]["acierto"])
    if not n:
        return {"pares_n": 0}
    ceros, exacto = np.zeros(n, dtype=int), {t: v["acierto"].all(axis=1).astype(float) for t, v in x.items()}
    return {"pares_n": n, "pares": {t: ic_bootstrap(Medida(v, ceros)) for t, v in exacto.items()},
            "preguntas": {t: ic_bootstrap(Medida(v["acierto"].mean(axis=1), ceros)) for t, v in x.items()},
            "diferencias": {f"{b}-{k}": diferencia(exacto[f"{b}-{k}"], exacto[f"P-{k}"], ceros) for k in cd.KS for b in MEMORIAS},
            "misma_opcion": {f"{b}-{k}": _pts(float((x[f"{b}-{k}"]["elegido"] == x[f"P-{k}"]["elegido"]).mean())) for k in cd.KS for b in MEMORIAS}}


def mejor(x: Mapping, tipos) -> str:
    """Más pares correctos; si empatan, más preguntas; después, k menor; y si aún empatan, sin filtro."""
    return max(tipos, key=lambda t: (int(x[t]["acierto"].all(axis=1).sum()), int(x[t]["acierto"].sum()), -int(t.split("-")[1]), t.startswith("E0")))


def analizar(x: Mapping, ids: list[str], diez: Mapping, comparte: np.ndarray) -> dict:
    todos, grupos = resumen(x), {}
    for k in cd.KS:
        trae = np.array([all(i in diez[p, i][:k] for p in pe.PERSONAS) for i in ids])
        for nombre, m in (("en las dos mitades", trae), ("solo en una mitad o en ninguna", ~trae)):
            grupos[f"k = {k}: las notas traen la exacta {nombre}"] = resumen(x, m) | {"k": k}
    grupos |= {"ninguna nota del par comparte palabras con la pregunta": resumen(x, ~comparte), "alguna nota del par comparte palabras con la pregunta": resumen(x, comparte)}
    memorias = [f"{b}-{k}" for k in cd.KS for b in MEMORIAS]
    return {"todos": todos, "lecturas": {t: lectura(d) for t, d in todos["diferencias"].items()}, "grupos": grupos,
            "memoria_elegida": mejor(x, memorias), "prompt_elegido": mejor(x, [f"P-{k}" for k in cd.KS])}


def _tabla(g: Mapping, tipos=TIPOS) -> list[str]:
    ks = [k for k in cd.KS if f"P-{k}" in tipos]
    L = ["| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |", "|---|---|---|"]
    L += [f"| {t} | {_ic(g['pares'][t])} | {_ic(g['preguntas'][t])} |" for t in tipos]
    L += ["", "| Memoria − prompt | Diferencia en pares, puntos | Eligen lo mismo |", "|---|---|---|"]
    return L + [f"| {b}-{k} − P-{k} | {_d(g['diferencias'][f'{b}-{k}'])} | {g['misma_opcion'][f'{b}-{k}']:.1f} % |" for k in ks for b in MEMORIAS]


def tiempos_md(t: Mapping, s: Mapping) -> list[str]:
    def ms(x):
        return f"{x['mediana_ms']:.1f}"

    L = ["", "## Tiempo y tamaño (descriptivo)", "", f"{t['plataforma']['gpu']}, float32. Mediana de {dt.REPETICIONES} tras {dt.CALENTAMIENTO} de calentamiento, en ms hasta el primer token.", "",
         "| Tokens por nota | k | Prompt | Memoria en GPU | Memoria desde RAM | Ahorro en GPU | Ahorro desde RAM |", "|---|---|---|---|---|---|---|"]
    L += [f"| {f['largo']} | {f['k']} | {ms(f['prompt'])} | {ms(f['memoria_gpu'])} | {ms(f['memoria_ram'])} | {f['ahorro_memoria_gpu']:+.0f} % | {f['ahorro_memoria_ram']:+.0f} % |" for f in t["primer_token"]]
    for m, sitio in (("memoria_gpu", "en la GPU"), ("memoria_ram", "desde la RAM")):
        casos = [f"{f['largo']} tokens y k = {f['k']}" for f in t["primer_token"] if f[f"ahorro_{m}"] > dt.AHORRO]
        L += ["", f"Ahorra más del {dt.AHORRO:.0f} % {sitio}: {'; '.join(casos) or 'en ningún caso'}."]
    L += ["", "| Tokens de la nota | Guardarla, ms | MB |", "|---|---|---|"] + [f"| {g['tokens']} | {ms(g)} | {g['mb']:.1f} |" for g in t["guardar"]]
    return L + ["", f"El selector, igual en los dos lados: {ms(s['buscar'])} ms para la pregunta contra {s['notas']} notas ya codificadas."]


def a_markdown(r: Mapping) -> str:
    t = r["todos"]
    L = ["# Duelo: las mismas notas en el prompt o en la memoria interna", "", f"{t['pares_n']} pares de desarrollo: sirven para elegir configuración, no para confirmar. Azar: 6.25 % de los pares.", ""]
    if c := r.get("controles"):
        L += ["Controles: " + "; ".join(f"{k}, {100 * x['misma_opcion']:.1f} % de {x['preguntas']} iguales ({'pasa' if x['pasa'] else '**FALLA**'})" if "misma_opcion" in x else f"{k}, {'pasa' if x['pasa'] else '**FALLA**'}" for k, x in c.items()) + ".", ""]
    L += _tabla(t) + ["", "## Lecturas declaradas (seis comparaciones, sin corregir por ello)", "", "| Memoria − prompt | Diferencia | Lectura |", "|---|---|---|"]
    L += [f"| {k} − P-{k.split('-')[1]} | {_d(t['diferencias'][k])} | {' y '.join(v)} |" for k, v in r["lecturas"].items()]
    L += ["", f"- **Configuración de memoria elegida:** {r['memoria_elegida']}.", f"- **Mejor prompt:** P con k = {r['prompt_elegido'].split('-')[1]}.", "", "## Descriptivo, por grupos"]
    for nombre, g in r["grupos"].items():
        L += ["", f"### {nombre if 'k' in g else nombre.capitalize()} ({g['pares_n']} pares)", ""]
        if g["pares_n"]:
            L += _tabla(g, tuple(f"{b}-{g['k']}" for b in ("P", *MEMORIAS)) if "k" in g else TIPOS)
    if r.get("tiempos"):
        L += tiempos_md(r["tiempos"], r["selector"])
    return "\n".join(L) + "\n"


def escribir(salida: Path) -> int:
    ids, diez = sorted(pe.leer(cl.SALIDA / "seleccion.json")["preguntas"]), cd.notas_elegidas()
    pares = {p["id"]: p for p in pe.leer(lp.CANDIDATAS)["pares"]}
    r = analizar(cargar(salida, ids, diez), ids, diez, np.array([lp.comparte(pares[i]) for i in ids]))
    c = pe.leer(salida / "controles.json")
    r["controles"] = {k: c[k] for k in ("A", "B", cd.JUSTO, "P-1 contra B", "memorias")}
    r |= {n: pe.leer(salida / f"{n}.json") for n in ("tiempos", "selector") if (salida / f"{n}.json").exists()}
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    (salida / "RESULTADOS.md").write_text(a_markdown(r))
    print(a_markdown(r))
    return 0 if c["pasa"] else 3
