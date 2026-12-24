"""Tablas y lecturas del paso 4, tal como se declararon en BITACORA.md antes de entrenar.

Cada pregunta vale el promedio de sus dos memorias y sus tres semillas; se remuestrean preguntas (10.000 remuestreos, semilla 0).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import correr_cruzada as cc
import correr_duelo as cd
import correr_selector as cs
import correr_selector4 as c4
import entrenamiento_analisis as ea
import lectura_preguntas as lp
import pares_examen as pe
import selector_analisis as sa
from envoltorio_analisis import _d, _ic, diferencia, sube
from memoria_interna.estadistica import Medida, ic_bootstrap

CORTES = (1, 2, 3, 10)
LITERALES, DEDUCIR = "literales nuevas", "de deducir nuevas"
MAXIMA_PERDIDA_LITERAL, GANANCIA_PALABRAS, PERDIDA_PALABRAS = 5.0, 5.0, 2.0
COMPARACIONES = (("D", "C"), ("D", c4.MARCA), ("C", c4.MARCA), (c4.CON_PALABRAS, "D"), ("C+palabras", "C"), (c4.PALABRAS, c4.MARCA))


def grupos_de(d: c4.Todo) -> dict[str, list[str]]:
    """Las 600 de siempre no llevan clase: cuentan como literales las que comparten palabras con alguna de sus notas."""
    viejas, nuevas = (list(d.bloques[b].pares) for b in ("viejas", "nuevas"))
    lit, ded = ([i for i in nuevas if d.pares[i]["clase"] == c] for c in ("literal", "deducir"))
    con = [i for i in viejas if lp.comparte(d.pares[i])]
    return {"total": viejas + nuevas, "literales": con + lit, "de deducir": [i for i in viejas if i not in set(con)] + ded, "viejas": viejas, "nuevas": nuevas, LITERALES: lit, DEDUCIR: ded}


def por_pregunta(d: c4.Todo, semillas: Sequence[Mapping[int, Mapping]]) -> dict[str, np.ndarray]:
    """Por pregunta, sus puestos [semillas, memorias]."""
    return {i: np.array([[x[k][f"{b}/{m}"]["puestos"][j] for m in cc.MEMORIAS] for x in semillas]) for b, y in d.bloques.items() for k, p in enumerate(y.partes) for j, i in enumerate(p["preguntas"])}


def fraccion(x: Mapping[str, np.ndarray], ids: Sequence[str], k: int) -> np.ndarray:
    return np.array([(x[i] <= k).mean() for i in ids])


def analizar(d: c4.Todo, marca: Mapping, c: Mapping[int, Mapping], corridas: Mapping[tuple[int, int], Mapping]) -> dict:
    epocas, semillas, n = cc.elegir_epocas(corridas), sorted({s for _, s in corridas}), range(d.n_partes)
    pal = {p: c4.medir_palabras(d, p) for p in n}
    sel = {c4.MARCA: [marca], "C": [c[s] for s in semillas], "D": [{p: corridas[p, s]["medida"][str(epocas[p])] for p in n} for s in semillas], c4.PALABRAS: [pal]}
    sel |= {f"{b}+palabras": [{p: c4.con_palabras(d, p, x[p], pal[p]) for p in n} for x in sel[b]] for b in ("C", "D")}
    puestos, grupos = {s: por_pregunta(d, x) for s, x in sel.items()}, grupos_de(d)
    tabla = {s: {g: {str(k): ic_bootstrap(Medida(fraccion(x, ids, k), np.zeros(len(ids), dtype=int))) for k in CORTES} for g, ids in grupos.items()} for s, x in puestos.items()}
    difs = {f"{a} − {b}": {g: {str(k): diferencia(fraccion(puestos[a], ids, k), fraccion(puestos[b], ids, k), np.zeros(len(ids), dtype=int)) for k in CORTES} for g, ids in grupos.items()} for a, b in COMPARACIONES}
    detalle = {s: {"partes": [[100 * float(fraccion(x, [i for i in grupos["total"] if d.parte_de[i] == p], k).mean()) for k in CORTES] for p in n],
                   "semillas": [{g: [100 * float(np.mean([(x[i][j] <= k).mean() for i in ids])) for k in CORTES] for g, ids in grupos.items()} for j in range(len(sel[s]))]} for s, x in puestos.items()}
    curva = {}
    for e in sorted(int(x) for x in next(iter(corridas.values()))["medida"]):
        por = por_pregunta(d, [{p: corridas[p, s]["medida"][str(e)] for p in n} for s in semillas])
        curva[str(e)] = {g: [100 * float(fraccion(por, grupos[g], k).mean()) for k in CORTES] for g in ("total", LITERALES, DEDUCIR)}
        curva[str(e)] |= {"entrenamiento": [float(np.mean([r["entrenamiento"][str(e)][str(k)] for r in corridas.values()])) for k in cc.CORTES], "perdida": None if e == 0 else float(np.mean([r["perdida"][e - 1] for r in corridas.values()]))}
    gana, pierde = (difs[f"{c4.CON_PALABRAS} − D"][g][k]["puntos"] for g, k in ((LITERALES, "1"), (DEDUCIR, "3")))
    literal = difs[f"D − {c4.MARCA}"][LITERALES]["1"]["puntos"]
    lecturas = {"mas_datos_ayudan": sube(difs["D − C"]["total"]["3"]), "arregla_lo_literal": literal >= -MAXIMA_PERDIDA_LITERAL,
                "anadir_palabras": gana >= GANANCIA_PALABRAS and pierde >= -PERDIDA_PALABRAS, "epocas": epocas}
    return {"lecturas": lecturas, "preguntas_n": {g: len(x) for g, x in grupos.items()}, "selectores": tabla, "diferencias": difs, "detalle": detalle, "curva": curva}


# --- el sistema final en los pares del diagnóstico ---


def diagnostico(por_semilla: Mapping[str, Sequence[Mapping]], comparte: Mapping[str, bool]) -> dict:
    """`por_semilla[selector]`: por semilla, los puestos de cada par en las dos personas. Se remuestrean pares, como en los pasos anteriores."""
    ids = sorted(comparte)
    grupos = dict(zip(sa.GRUPOS, (ids, [i for i in ids if not comparte[i]], [i for i in ids if comparte[i]])))
    x = {s: {g: {k: ea.aciertos(y, ii, k) for k in CORTES} for g, ii in grupos.items()} for s, y in por_semilla.items()}
    difs = [(s, b) for s in x if s not in (c4.MARCA, "C") for b in (c4.MARCA, "C")]
    return {"pares_n": {g: len(ii) for g, ii in grupos.items()},
            "selectores": {s: {g: {str(k): ic_bootstrap(Medida(v, np.zeros(len(v), dtype=int))) for k, v in z.items()} for g, z in y.items()} for s, y in x.items()},
            "diferencias": {f"{a} − {b}": {g: {str(k): diferencia(x[a][g][k], x[b][g][k], np.zeros(len(ii), dtype=int)) for k in CORTES} for g, ii in grupos.items()} for a, b in difs}}


def respuesta(salida: Path, ids: Sequence[str], diez: Mapping, anterior: Path = cd.SALIDA) -> dict:
    """Las corridas nuevas y las del duelo corto, en los mismos pares."""
    def leer(t: str, s: Path) -> np.ndarray:
        regs = [{r["par"]: r for r in cd.leer(cd.Corrida(t, p), s)} for p in pe.PERSONAS]
        if any(sorted(r) != sorted(ids) for r in regs):
            raise ValueError(f"{t}: no están los mismos pares")
        if s == salida and t in ("P-2", "E0-2") and any(r[i]["notas"] != diez[p, i][:2] for p, r in zip(pe.PERSONAS, regs) for i in ids):
            raise ValueError(f"{t}: no usó las notas del selector en su orden")
        return np.array([[r[i]["acierto"] for r in regs] for i in ids], dtype=float)

    ceros = np.zeros(len(ids), dtype=int)
    x = {f"{t}{n}": leer(t, s) for t in ("P-2", "E0-2") for n, s in ((", sistema final", salida), (", duelo corto (C)", anterior))}
    par = {t: v.all(axis=1).astype(float) for t, v in x.items()}
    pares = [(f"{t}, sistema final", f"{t}, duelo corto (C)") for t in ("P-2", "E0-2")] + [("E0-2, sistema final", "P-2, sistema final")]
    trae = np.array([all(i in diez[p, i][:2] for p in pe.PERSONAS) for i in ids])
    return {"pares_n": len(ids), "traen_la_exacta": int(trae.sum()), "pares": {t: ic_bootstrap(Medida(v, ceros)) for t, v in par.items()},
            "preguntas": {t: ic_bootstrap(Medida(v.mean(axis=1), ceros)) for t, v in x.items()}, "diferencias": {f"{a} − {b}": diferencia(par[a], par[b], ceros) for a, b in pares}}


# --- texto ---


def _si(x: bool) -> str:
    return "**se cumple**" if x else "**no se cumple**"


def _tres(x) -> str:
    return " / ".join(f"{v:.1f}" for v in x)


def a_markdown(r: Mapping) -> str:
    lec, dif, cortes = r["lecturas"], r["diferencias"], [str(k) for k in CORTES]
    con = dif[f"{c4.CON_PALABRAS} − D"]
    L = ["# Selector de notas, paso 4: C entrenado con 1.260 preguntas (D)", "",
         "Validación cruzada de 5 partes por tema: 2.520 medidas por selector y semilla, cada una en temas que el modelo no vio. Las preguntas y las notas las escribió Claude.", "", "## Lecturas declaradas", "",
         f"- **«Más datos ayudan»** (D − C, entre 3, total): {_d(dif['D − C']['total']['3'])}. {_si(lec['mas_datos_ayudan'])}.",
         f"- **«D arregla lo literal»** (D − marca, puesto 1, literales nuevas; como mucho {MAXIMA_PERDIDA_LITERAL:.0f} puntos menos): {_d(dif[f'D − {c4.MARCA}'][LITERALES]['1'])}. {_si(lec['arregla_lo_literal'])}.",
         f"- **Añadir palabras** (contra D solo, {GANANCIA_PALABRAS:.0f} puntos o más en el puesto 1 de las literales nuevas y {PERDIDA_PALABRAS:.0f} o menos de pérdida entre 3 en las de deducir nuevas): "
         f"{_d(con[LITERALES]['1'])} y {_d(con[DEDUCIR]['3'])}. **{'Se añade' if lec['anadir_palabras'] else 'No se añade'}**.",
         f"- **Época de D en cada parte**, elegida con las otras cuatro: {', '.join(str(e) for e in lec['epocas'].values())}."]
    for g, n in r["preguntas_n"].items():
        L += ["", f"## {g.capitalize()}: {n} preguntas", "", "| Selector | Puesto 1 | Entre 2 | Entre 3 | Entre 10 |", "|---|---|---|---|---|"]
        L += [f"| {s} | " + " | ".join(_ic(x[g][k]) for k in cortes) + " |" for s, x in r["selectores"].items()]
        L += ["", "| Diferencia, en puntos | Puesto 1 | Entre 2 | Entre 3 | Entre 10 |", "|---|---|---|---|---|"]
        L += [f"| {a} | " + " | ".join(_d(x[g][k]) for k in cortes) + " |" for a, x in dif.items()]
    n = len(r["detalle"]["D"]["partes"])
    L += ["", "## Por parte: puesto 1 / entre 2 / entre 3 / entre 10, en %", "", "| Selector | " + " | ".join(f"Parte {k}" for k in range(n)) + " |", "|---|" + "---|" * n]
    L += [f"| {s} | " + " | ".join(_tres(p) for p in x["partes"]) + " |" for s, x in r["detalle"].items()]
    L += ["", "## Por semilla, total: puesto 1 / entre 2 / entre 3 / entre 10, en %", "", "| Selector | Semilla 0 | Semilla 1 | Semilla 2 |", "|---|---|---|---|"]
    L += [f"| {s} | " + " | ".join(_tres(y["total"]) for y in x["semillas"]) + " |" for s, x in r["detalle"].items() if len(x["semillas"]) > 1]
    L += ["", "## Curva de D por época: puesto 1 / entre 2 / entre 3 / entre 10, en %", "", "En entrenamiento se busca entre todas las notas de entrenamiento, no entre 200: no se compara con las otras columnas.", "",
          "| Época | Total | Literales nuevas | De deducir nuevas | Entrenamiento (1 / 3 / 10) | Pérdida |", "|---|---|---|---|---|---|"]
    L += [f"| {e} | {_tres(x['total'])} | {_tres(x[LITERALES])} | {_tres(x[DEDUCIR])} | {_tres(x['entrenamiento'])} | {'–' if x['perdida'] is None else format(x['perdida'], '.2f')} |" for e, x in r["curva"].items()]
    if dx := r.get("diagnostico"):
        L += ["", f"## Sistema final ({dx['sistema']}) en los pares del diagnóstico", "", "Desarrollo muy visto, medido una sola vez: no confirma nada."]
        for g, n in dx["pares_n"].items():
            L += ["", f"### {g.capitalize()}: {n} pares", "", "| Selector | Puesto 1 | Entre 2 | Entre 3 | Entre 10 |", "|---|---|---|---|---|"]
            L += [f"| {s} | " + " | ".join(_ic(x[g][k]) for k in cortes) + " |" for s, x in dx["selectores"].items()]
            L += [f"| {s} | " + " | ".join(_d(x[g][k]) for k in cortes) + " |" for s, x in dx["diferencias"].items()]
    if y := r.get("respuesta"):
        L += ["", f"## Respuesta con las 2 primeras notas de la semilla 0: {y['pares_n']} pares", "", f"Las dos notas traen la exacta en las dos mitades en {y['traen_la_exacta']} pares.", "", "| Corrida | Pares correctos | Acierto por pregunta |", "|---|---|---|"]
        L += [f"| {t} | {_ic(v)} | {_ic(y['preguntas'][t])} |" for t, v in y["pares"].items()]
        L += ["", "| Diferencia en pares | Puntos |", "|---|---|"] + [f"| {k} | {_d(v)} |" for k, v in y["diferencias"].items()]
    return "\n".join(L) + "\n"


def escribir(d: c4.Todo, salida: Path) -> int:
    def leer(n: str):
        return json.loads((salida / f"{n}.json").read_text())

    corridas = {(p, s): leer(f"corridas/D-p{p}-s{s}") for p in range(d.n_partes) for s in c4.SEMILLAS}
    r = analizar(d, c4.enteras(leer("marca")), {s: c4.enteras(x) for s, x in c4.enteras(leer("c")).items()}, corridas)
    if (salida / "diagnostico" / "posiciones").exists():
        eleccion, banco = leer("eleccion"), cs.cargar_banco()
        nombres = {"D": list(eleccion["sha256_pesos"])} | ({c4.CON_PALABRAS: [c4.sistema(c, True) for c in eleccion["sha256_pesos"]]} if eleccion["palabras"] else {})
        x = {c4.MARCA: [sa.cargar(c4.MARCA, banco.pares, cs.SALIDA)], "C": [sa.cargar(f"C-final-s{s}", banco.pares, cc.SALIDA / "diagnostico") for s in c4.SEMILLAS]} | {n: [sa.cargar(c, banco.pares, salida / "diagnostico") for c in cs_] for n, cs_ in nombres.items()}
        r["diagnostico"] = {"sistema": list(nombres)[-1]} | diagnostico(x, banco.comparte)
        if (salida / "respuesta" / "controles.json").exists():
            diez = cd.notas_elegidas(salida / "diagnostico" / "posiciones" / f"{c4.sistema('D-final-s0', eleccion['palabras'])}.jsonl")
            r["respuesta"] = respuesta(salida / "respuesta", sorted(pe.leer(cd.cl.SALIDA / "seleccion.json")["preguntas"]), diez)
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    md = a_markdown(json.loads(json.dumps(r)))
    (salida / "RESULTADOS.md").write_text(md)
    print(md)
    return 0
