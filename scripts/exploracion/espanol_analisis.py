"""Controles, tablas y lecturas del español contra el inglés, tal como se declararon en BITACORA.md antes de medir."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import correr_espanol as es
import correr_final as cf
import espanol_textos as et
import pares_examen as pe
from correr_pares import Corrida, leer
from envoltorio_analisis import _d, _ic, diferencia
from final_analisis import GRUPOS, IGUAL_MIN, LIMPIO_MAX, NOMBRES
from memoria_interna.estadistica import Medida, ic_bootstrap

LEE_MIN, AGUANTA_MIN = 0.80, -5.0
PUESTOS = (1, 2, 3, 10)
IDIOMAS = ("es", "en")
SELECTORES = (cf.PESOS, cf.QWEN)


def cargar_respuestas(salida: Path, ids: Sequence[str], diez: Mapping) -> dict[str, dict[str, np.ndarray]]:
    """Por corrida: acierto, opción elegida y letra correcta, [pares, personas]. Se niega si falta algo o si se usaron otras notas."""
    out = {}
    for t in es.TIPOS:
        regs = [leer(Corrida(t, p), salida) for p in pe.PERSONAS]
        if any(sorted(r["par"] for r in x) != sorted(ids) for x in regs):
            raise ValueError(f"{t}: no están los {len(ids)} pares una vez por persona")
        regs = [{r["par"]: r for r in x} for x in regs]
        for p, r in zip(pe.PERSONAS, regs):
            for i in ids if t in ("M", "P", "Q", "M-sin") else ():
                if r[i]["notas"] != [n for n in diez[cf.QWEN if t == "Q" else cf.PESOS][p, i] if t != "M-sin" or n != i][: cf.K]:
                    raise ValueError(f"{t} {p} {i}: no usó las notas del selector en su orden")
        out[t] = {k: np.array([[r[i][k] for r in regs] for i in ids]) for k in ("acierto", "elegido", "correcta")}
    return out


def cargar_busqueda(diez: Mapping, ids: Sequence[str]) -> dict[str, dict[int, np.ndarray]]:
    """Por selector y k: ¿está la nota exacta entre las k primeras?, [pares, personas]."""
    if any(set(diez[s]) != {(p, i) for p in pe.PERSONAS for i in ids} for s in SELECTORES):
        raise ValueError("las búsquedas no son de los mismos pares")
    return {s: {k: np.array([[i in diez[s][p, i][:k] for p in pe.PERSONAS] for i in ids]) for k in PUESTOS} for s in SELECTORES}


def _valores(v: np.ndarray) -> dict[str, np.ndarray]:
    return {"preguntas": v.mean(axis=1), "pares": v.all(axis=1).astype(float)}


def comparar(a: np.ndarray, b: np.ndarray, m: np.ndarray, nombres=IDIOMAS) -> dict:
    """a y b son [pares, personas] de los mismos pares. Se remuestrean pares."""
    x, y, ceros = _valores(a[m]), _valores(b[m]), np.zeros(int(m.sum()), dtype=int)
    return {u: {nombres[0]: ic_bootstrap(Medida(x[u], ceros)), nombres[1]: ic_bootstrap(Medida(y[u], ceros)), "dif": diferencia(x[u], y[u], ceros)} for u in x}


def _grupos(comparte: Sequence[bool]) -> dict[str, np.ndarray]:
    con = np.array(comparte, dtype=bool)
    return dict(zip(GRUPOS, (np.ones(len(con), dtype=bool), con, ~con)))


def analizar(r: Mapping, b: Mapping, comparte_r: Sequence[bool], comparte_b: Sequence[bool]) -> dict:
    """`r[idioma]`, respuestas de los 123 pares; `b[idioma]`, búsquedas de los 160."""
    for t in es.TIPOS:
        if (r["es"][t]["correcta"] != r["en"][t]["correcta"]).any():
            raise ValueError(f"{t}: la letra correcta no es la misma en los dos idiomas")
    gr, gb = _grupos(comparte_r), _grupos(comparte_b)
    resp = {t: {g: comparar(r["es"][t]["acierto"], r["en"][t]["acierto"], m) for g, m in gr.items()} for t in es.TIPOS}
    busq = {s: {g: {str(k): comparar(b["es"][s][k], b["en"][s][k], m) for k in PUESTOS} for g, m in gb.items()} for s in SELECTORES}
    duelo = {g: {str(k): comparar(b["es"][cf.PESOS][k], b["es"][cf.QWEN][k], m, ("D", "qwen")) for k in PUESTOS} for g, m in gb.items()}
    igual = float((r["es"][cf.JUSTO]["elegido"] == r["es"]["B"]["elegido"]).mean())
    sin, lee = resp["M-sin"]["todos"]["pares"]["es"][0], resp["B"]["todos"]["pares"]["es"][0]
    aguanta, gana = busq[cf.PESOS]["todos"]["2"]["preguntas"]["dif"], duelo["todos"]["2"]["preguntas"]["dif"]
    return {"n": {"respuesta": {g: int(m.sum()) for g, m in gr.items()}, "seleccion": {g: int(m.sum()) for g, m in gb.items()}},
            "controles": {cf.JUSTO: {"valor": igual, "pasa": igual >= IGUAL_MIN}, "M-sin": {"valor": sin, "pasa": sin <= LIMPIO_MAX}},
            "lecturas": {"Gemma lee español": {"valor": f"B: {100 * lee:.1f} % de los pares", "pasa": lee >= LEE_MIN},
                         "El selector aguanta": {"valor": f"D, entre 2: {_d(aguanta)} puntos contra el inglés", "pasa": aguanta["puntos"] >= AGUANTA_MIN},
                         "Sigue ganando a qwen": {"valor": f"D − qwen, entre 2: {_d(gana)} puntos", "pasa": gana["ic"][0] > 0}},
            "respuesta": resp, "busqueda": busq, "d_menos_qwen": duelo}


def _fila(x: Mapping) -> str:
    return " | ".join(f"{_ic(x[u]['es'])} | {100 * x[u]['en'][0]:.1f} % | {_d(x[u]['dif'])}" for u in ("pares", "preguntas"))


def a_markdown(r: Mapping) -> str:
    c, n = r["controles"], r["n"]
    L = ["# El sistema final en español", "", "D-final-s0, sus 2 primeras notas y memoria E0, sin cambios. Solo cambian los textos de notas, preguntas y opciones; la plantilla sigue en inglés.", "",
         "## Controles", "", "| Condición | Valor | |", "|---|---|---|"]
    L += [f"| {t} | {100 * c[k]['valor']:.1f} % | {'pasa' if c[k]['pasa'] else '**FALLA**'} |" for k, t in ((cf.JUSTO, "E0-1-justo elige lo mismo que B en el 99 % o más"), ("M-sin", "M-sin da 15 % o menos de los pares"))]
    L += ["", "## Lecturas declaradas", "", "| Lectura | Valor | |", "|---|---|---|"] + [f"| {k} | {v['valor']} | **{'sí' if v['pasa'] else 'no'}** |" for k, v in r["lecturas"].items()]
    cab = "Pares, español | Pares, inglés | Diferencia | Preguntas, español | Preguntas, inglés | Diferencia |"
    L += ["", f"## Respuesta: {n['respuesta']['todos']} pares", "", "| Corrida | Pares | " + cab, "|" + "---|" * 8]
    L += [f"| {NOMBRES[t]} | {g} ({n['respuesta'][g]}) | {_fila(x)} |" for t, y in r["respuesta"].items() for g, x in y.items()]
    L += ["", f"## Selección: la nota exacta, {n['seleccion']['todos']} pares", "", "| Selector | Pares | Entre | " + cab, "|" + "---|" * 9]
    L += [f"| {s} | {g} ({n['seleccion'][g]}) | {k} | {_fila(x)} |" for s, y in r["busqueda"].items() for g, z in y.items() for k, x in z.items()]
    L += ["", "## D contra qwen3-embedding, en español", "", "| Pares | Entre | Preguntas | Pares |", "|---|---|---|---|"]
    L += [f"| {g} ({n['seleccion'][g]}) | {k} | {_d(x['preguntas']['dif'])} | {_d(x['pares']['dif'])} |" for g, z in r["d_menos_qwen"].items() for k, x in z.items()]
    L += ["", "Diferencias en puntos, pareadas; 10.000 remuestreos por pares, semilla 0. Las palabras compartidas se cuentan en español, y el inglés de cada grupo es el de esos mismos pares.", "",
          "## Límites", "", "- Los 123 pares se eligieron porque B los acertaba en inglés: que B baje algo en español es esperable, aunque con este segundo orden de opciones el inglés tampoco llega al 100 %.",
          "- La traducción la hizo Claude, igual que los textos en inglés; está por revisar a ciegas.", "- La plantilla del prompt y la instrucción de qwen3-embedding siguen en inglés.",
          "- Son los pares del diagnóstico, ya usados muchas veces en inglés."]
    return "\n".join(L) + "\n"


def escribir(salida: Path) -> int:
    datos, reparto, _ = es.cargar()
    ids, todos, por_id = sorted(reparto["preguntas"]), sorted(s["id"] for s in reparto["pares"]), {p["id"]: p for p in datos["pares"]}
    carpetas = {"es": salida, "en": cf.CONJUNTOS["ensayo"].salida}
    diez = {k: cf.leer_diez(c / "posiciones") for k, c in carpetas.items()}
    r = analizar({k: cargar_respuestas(c, ids, diez[k]) for k, c in carpetas.items()}, {k: cargar_busqueda(d, todos) for k, d in diez.items()},
                 [et.comparte(por_id[i]) for i in ids], [et.comparte(por_id[i]) for i in todos])
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    md = a_markdown(r)
    (salida / "RESULTADOS.md").write_text(md)
    print(md)
    return 0 if all(c["pasa"] for c in r["controles"].values()) else 3
