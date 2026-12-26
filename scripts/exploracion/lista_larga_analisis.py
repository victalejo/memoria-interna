"""Tablas y lecturas de la lista larga, tal como se declararon en BITACORA.md antes de medir."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import correr_lista_larga as ll
import espanol_analisis as esa
import pares_examen as pe
from envoltorio_analisis import _d, _ic, sube

MEJORA_MIN, BUSCAR_MIN, AGUANTA_MIN = 50.0, 5.0, -5.0
REF, REF_P = "M-N", "P-N"  # guardadas, de la misma GPU
RESPUESTAS = tuple(t for t in ll.TIPOS if t != "J")
CON_J = ("P-J2", "M-J2", "M-J1")
OTRAS = (("M-N10", "P-N10"), ("P-N10", "P-Q10"), ("P-N10", REF_P), ("M-J2", "P-J2"), ("M-J2", "M-J1"))


def puntos(v: np.ndarray) -> float:
    return 100 * float(v.all(axis=1).mean())


def comparar(aciertos: Mapping[str, np.ndarray]) -> dict:
    """`aciertos[corrida]`: [pares, personas]."""
    todos = np.ones(len(aciertos[REF]), dtype=bool)
    dif = lambda a, b: {u: y["dif"] for u, y in esa.comparar(aciertos[a], aciertos[b], todos, ("a", "b")).items()}  # noqa: E731
    return {"corridas": {t: {u: y["a"] for u, y in esa.comparar(v, v, todos, ("a", "b")).items()} for t, v in aciertos.items()},
            "contra_ref": {t: dif(t, REF) for t in aciertos if t != REF}, "otras": {f"{a} − {b}": dif(a, b) for a, b in OTRAS}}


def lecturas(aciertos: Mapping[str, np.ndarray], r: Mapping) -> dict:
    p = {t: round(puntos(v), 9) for t, v in aciertos.items()}

    def mejora(t: str) -> dict:
        d = r["contra_ref"][t]["pares"]
        return {"valor": f"{t} − {REF}: {_d(d)} puntos de pares; {t}, {p[t]:.1f} %", "pasa": sube(d) and p[t] >= MEJORA_MIN}

    mejor = max(("P-N10", "M-J2"), key=p.get)
    d10 = r["otras"]["M-N10 − P-N10"]["pares"]
    return {"La lista larga mejora": mejora("P-N10"), "Que elija Gemma mejora": mejora("M-J2"),
            "Hace falta buscar": {"valor": f"P-200, {p['P-200']:.1f} %; la mejor entre P-N10 y M-J2 es {mejor}, {p[mejor]:.1f} %: {p['P-200'] - p[mejor]:+.1f} puntos", "pasa": round(p[mejor] - p["P-200"], 9) > BUSCAR_MIN},
            "La memoria aguanta 10": {"valor": f"M-N10 − P-N10: {_d(d10)} puntos de pares", "pasa": round(d10["puntos"], 9) >= AGUANTA_MIN}}


def costo(regs: Sequence[Mapping], juez: Mapping[str, Mapping] | None) -> dict:
    """Por respuesta: tokens que pasan por el modelo, tokens que se leen de la memoria y tiempo. J, si se usó, va aparte y sumado."""
    con = [r["latencia_ms"] + (juez[r["item_id"]]["latencia_ms"] if juez else 0.0) for r in regs]
    return {"tokens_prompt": float(np.mean([r["tokens_prompt"] for r in regs])), "tokens_memoria": float(np.mean([r.get("tokens_memoria", 0) for r in regs])),
            "tokens_j": float(np.mean([juez[r["item_id"]]["tokens_prompt"] for r in regs])) if juez else 0.0,
            "ms": float(np.median([r["latencia_ms"] for r in regs])), "ms_con_j": float(np.median(con))}


def _matriz(regs: Sequence[Mapping], ids: Sequence[str], campo: str) -> np.ndarray:
    x = {(r["par"], r["persona"]): r[campo] for r in regs}
    if len(x) != len(regs) or set(x) != {(i, p) for i in ids for p in pe.PERSONAS}:
        raise ValueError("no están las mismas preguntas")
    return np.array([[x[i, p] for p in pe.PERSONAS] for i in ids], dtype=float)


def a_markdown(r: Mapping) -> str:
    n = r["pares_n"]
    L = ["# La lista larga: 10 notas, 2 elegidas por Gemma 4 o las 200", "", f"Los {n} pares están muy vistos: esto sirve para escoger el diseño, no para confirmarlo.", "", "## Lecturas declaradas", "", "| Lectura | Valor | |", "|---|---|---|"]
    L += [f"| {k}{' (informativa)' if k == 'La memoria aguanta 10' else ''} | {v['valor']} | **{'sí' if v['pasa'] else 'no'}** |" for k, v in r["lecturas"].items()]
    L += ["", "## Respuesta", "", f"{REF} y {REF_P} son las guardadas, de la misma GPU.", "", "| Corrida | Pares | Preguntas | Recibe la nota exacta |", "|---|---|---|---|"]
    L += [f"| {t} | {_ic(x['pares'])} | {_ic(x['preguntas'])} | {r['exacta'][t]} de {2 * n} |" for t, x in r["corridas"].items()]
    for titulo, clave in ((f"Contra {REF}", "contra_ref"), ("Otras, descriptivas", "otras")):
        L += ["", f"| {titulo}, en puntos | Pares | Preguntas |", "|---|---|---|"] + [f"| {t} | {_d(x['pares'])} | {_d(x['preguntas'])} |" for t, x in r[clave].items()]
    L += ["", "## Tokens y tiempo por respuesta", "", "Tokens, en promedio; tiempo, la mediana.", "", "| Corrida | En el prompt | Leídos de la memoria | De J | ms | ms con J |", "|---|---|---|---|---|---|"]
    L += [f"| {t} | {x['tokens_prompt']:.0f} | {x['tokens_memoria']:.0f} | {x['tokens_j']:.0f} | {x['ms']:.0f} | {x['ms_con_j']:.0f} |" for t, x in r["costo"].items()]
    if g := r.get("guardar_notas"):
        L += ["", f"Guardar las notas, aparte y una sola vez: {g['notas']} notas, {g['tokens']} tokens, {g['segundos']:.1f} s ({1000 * g['segundos'] / g['notas']:.0f} ms por nota)."]
    return "\n".join([*L, "", "Diferencias pareadas; bootstrap de 10.000 remuestreos por pares, semilla 0. Sin corregir por comparaciones múltiples."]) + "\n"


def escribir(salida: Path) -> dict:
    ids = sorted(ll.cm.es.cargar()[1]["preguntas"])
    regs = {t: ll.registros(t, salida) for t in RESPUESTAS} | {t: ll.registros(t, ll.GUARDADAS) for t in (REF, REF_P)}
    aciertos = {t: _matriz(x, ids, "acierto") for t, x in regs.items()}
    juez = {x["item_id"]: x for x in ll.registros("J", salida)}
    r = {"pares_n": len(ids)} | comparar(aciertos)
    r |= {"lecturas": lecturas(aciertos, r), "exacta": {t: int(_matriz(x, ids, "trae_la_nota").sum()) for t, x in regs.items()},
          "costo": {t: costo(x, juez if t in CON_J else None) for t, x in regs.items()}, "guardar_notas": json.loads((salida / "corrida.json").read_text())["guardar_notas"]}
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    (salida / "RESULTADOS.md").write_text(a_markdown(r))
    return r
