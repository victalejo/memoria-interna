"""Tablas y lecturas del selector N, tal como se declararon en BITACORA.md antes de entrenar."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import correr_cruzada as cc
import correr_selector4 as c4
import correr_selector_n as cn
import espanol_analisis as esa
import pares_examen as pe
import selector4_analisis as s4
from envoltorio_analisis import _d, _ic, diferencia, sube
from memoria_interna.estadistica import Medida, ic_bootstrap

CORTES = (1, 2, 3)
MEJORA_MIN, AGUANTA_MIN = 50.0, -5.0
GUARDADA = "M-D guardada (L4)"


def _ceros(n: int) -> np.ndarray:
    return np.zeros(n, dtype=int)


def grupos_de(d: c4.Todo) -> dict[str, list[str]]:
    return {"total": d.ids_q, "literales": [i for i in d.ids_q if d.pares[i]["literal"]], "de deducir": [i for i in d.ids_q if not d.pares[i]["literal"]]}


def validacion(d: c4.Todo, marca: Mapping, corridas: Mapping[tuple[int, int], Mapping]) -> dict:
    """N, con la época que eligen las otras cuatro partes, contra qwen3-embedding. Cada pregunta vale el promedio de sus dos memorias."""
    epocas, partes = cc.elegir_epocas(corridas), range(d.n_partes)
    puestos = {cn.MARCA: s4.por_pregunta(d, [marca]), "N": s4.por_pregunta(d, [{p: corridas[p, 0]["medida"][str(epocas[p])] for p in partes}])}
    grupos = grupos_de(d)
    f = {s: {g: {k: s4.fraccion(x, ids, k) for k in CORTES} for g, ids in grupos.items()} for s, x in puestos.items()}
    curva = {}
    for e in sorted(int(x) for x in next(iter(corridas.values()))["medida"]):
        x = s4.por_pregunta(d, [{p: corridas[p, 0]["medida"][str(e)] for p in partes}])
        curva[str(e)] = {g: [100 * float(s4.fraccion(x, ids, k).mean()) for k in CORTES] for g, ids in grupos.items()}
    dif = {g: {str(k): diferencia(f["N"][g][k], f[cn.MARCA][g][k], _ceros(len(ids))) for k in CORTES} for g, ids in grupos.items()}
    return {"epocas": epocas, "preguntas_n": {g: len(x) for g, x in grupos.items()}, "diferencias": dif, "curva": curva,
            "selectores": {s: {g: {str(k): ic_bootstrap(Medida(v, _ceros(len(v)))) for k, v in y.items()} for g, y in x.items()} for s, x in f.items()},
            "lecturas": {"Aprende": {"valor": f"N − {cn.MARCA}, entre 2, en las {len(d.ids_q)} preguntas: {_d(dif['total']['2'])}", "pasa": sube(dif["total"]["2"])}}}


def diagnostico(por_selector: Mapping[str, Mapping[tuple[str, str], Sequence[str]]], ids: Sequence[str]) -> dict:
    """Con qué frecuencia viene la nota exacta entre las 2 primeras: por pregunta y en las dos mitades del par."""
    x = {s: np.array([[i in diez[p, i][: cn.cf.K] for p in pe.PERSONAS] for i in ids], dtype=float) for s, diez in por_selector.items()}
    todos = np.ones(len(ids), dtype=bool)
    return {"pares_n": len(ids), "selectores": {s: {"preguntas": int(v.sum()), "pares": int(v.all(axis=1).sum())} for s, v in x.items()},
            "diferencias": {f"{cn.FINAL} − {s}": {u: y["dif"] for u, y in esa.comparar(x[cn.FINAL], x[s], todos, ("a", "b")).items()} for s in (cn.cf.PESOS, cn.cf.QWEN)}}


def respuesta(aciertos: Mapping[str, np.ndarray]) -> dict:
    """`aciertos[corrida]`: [pares, personas]."""
    n = len(aciertos["M-N"])
    todos = np.ones(n, dtype=bool)
    una = {t: esa.comparar(v, v, todos, ("a", "b")) for t, v in aciertos.items()}
    dif = {f"{a} − {b}": {u: y["dif"] for u, y in esa.comparar(aciertos[a], aciertos[b], todos, ("a", "b")).items()} for a, b in (("M-N", "M-D"), ("M-N", "P-N"), ("P-N", "P-D"), ("M-N", "B")) if {a, b} <= set(aciertos)}
    mejora, aguanta, propia = dif["M-N − M-D"]["pares"], dif["M-N − P-N"]["pares"], 100 * float(aciertos["M-N"].all(axis=1).mean())
    duda = f"; cumple por el valor puntual, pero el intervalo llega a {aguanta['ic'][0]:+.1f}" if aguanta["puntos"] >= AGUANTA_MIN > aguanta["ic"][0] else ""
    return {"pares_n": n, "corridas": {t: {u: y["a"] for u, y in x.items()} for t, x in una.items()}, "diferencias": dif,
            "lecturas": {"El sistema mejora": {"valor": f"M-N − M-D: {_d(mejora)} puntos de pares; M-N, {propia:.1f} %", "pasa": sube(mejora) and round(propia, 9) >= MEJORA_MIN},
                         "La memoria aguanta": {"valor": f"M-N − P-N: {_d(aguanta)} puntos de pares{duda}", "pasa": round(aguanta["puntos"], 9) >= AGUANTA_MIN}}}


def _aciertos(tipo: str, salida: Path, ids: Sequence[str], de_n: Mapping | None) -> np.ndarray:
    regs = [{r["par"]: r for r in cn.cp.leer(cn.cp.Corrida(tipo, p), salida)} for p in pe.PERSONAS]
    if any(sorted(r) != sorted(ids) for r in regs):
        raise ValueError(f"{tipo}: no están los mismos pares")
    if de_n and any(r[i]["notas"] != list(de_n[p, i][: cn.cf.K]) for p, r in zip(pe.PERSONAS, regs) for i in ids):
        raise ValueError(f"{tipo}: no usó las notas de N en su orden")
    return np.array([[r[i]["acierto"] for r in regs] for i in ids], dtype=float)


def entre_maquinas(tipo: str, salida: Path) -> dict:
    """La misma corrida, guardada en la L4 y repetida en la A100: cuántas respuestas cambian."""
    import memoria4_analisis as ma

    l4, a100 = ([r for p in pe.PERSONAS for r in cn.cp.leer(cn.cp.Corrida(tipo, p), s)] for s in (cn.cm.SALIDA, salida))
    huecos = {n: sorted({r["hueco"] for r in x if "hueco" in r}) for n, x in (("l4", l4), ("a100", a100))}
    return {k: v for k, v in ma.acuerdo(l4, a100).items() if k != "desacuerdos"} | {"hueco": huecos}


def a_markdown(r: Mapping) -> str:
    L = ["# El selector N: la receta de D sobre Gemma 4 E4B, en español", "", "## Lecturas declaradas", "", "| Lectura | Valor | |", "|---|---|---|"]
    L += [f"| {k}{' (informativa)' if k == 'La memoria aguanta' else ''} | {v['valor']} | **{'sí' if v['pasa'] else 'no'}** |" for k, v in r["lecturas"].items()]
    if "respuesta" in r:
        L += ["", f"Se pasa a un examen nuevo: **{'sí' if r['examen_nuevo'] else 'no'}**."]
    L += ["", "## Validación cruzada: 5 partes por tema, semilla 0", "", f"Época elegida en cada parte con las otras cuatro: {', '.join(str(e) for e in r['epocas'].values())}."]
    for g, n in r["preguntas_n"].items():
        L += ["", f"### {g.capitalize()}: {n} preguntas", "", "| Selector | Puesto 1 | Entre 2 | Entre 3 |", "|---|---|---|---|"]
        L += [f"| {s} | " + " | ".join(_ic(x[g][str(k)]) for k in CORTES) + " |" for s, x in r["selectores"].items()]
        L += ["| Diferencia, en puntos | " + " | ".join(_d(r["diferencias"][g][str(k)]) for k in CORTES) + " |"]
    L += ["", "### Curva de N por época: puesto 1 / entre 2 / entre 3, en %", "", "| Época | " + " | ".join(g.capitalize() for g in r["preguntas_n"]) + " |", "|---|---|---|---|"]
    L += [f"| {e} | " + " | ".join(" / ".join(f"{v:.1f}" for v in x[g]) for g in r["preguntas_n"]) + " |" for e, x in r["curva"].items()]
    if dx := r.get("diagnostico"):
        n = dx["pares_n"]
        L += ["", f"## La nota exacta entre las 2 primeras, en los {n} pares del diagnóstico", "", "| Selector | Preguntas | Pares con la nota en las dos mitades |", "|---|---|---|"]
        L += [f"| {s} | {x['preguntas']} de {2 * n} ({50 * x['preguntas'] / n:.1f} %) | {x['pares']} de {n} ({100 * x['pares'] / n:.1f} %) |" for s, x in dx["selectores"].items()]
        L += ["", "| Diferencia, en puntos | Preguntas | Pares |", "|---|---|---|"] + [f"| {k} | {_d(x['preguntas'])} | {_d(x['pares'])} |" for k, x in dx["diferencias"].items()]
    if y := r.get("respuesta"):
        L += ["", f"## Respuesta en los {y['pares_n']} pares", "", "B, P-N, M-N y M-D son de esta corrida, en la A100. P-D, P-Q y la M-D guardada son de la prueba anterior, en la L4.", "", "| Corrida | Pares | Preguntas |", "|---|---|---|"]
        L += [f"| {t} | {_ic(x['pares'])} | {_ic(x['preguntas'])} |" for t, x in y["corridas"].items()]
        L += ["", "| Diferencia, en puntos | Pares | Preguntas |", "|---|---|---|"] + [f"| {k} | {_d(x['pares'])} | {_d(x['preguntas'])} |" for k, x in y["diferencias"].items()]
        L += [""] + [f"- {t}, L4 contra A100: cambian {m['preguntas'] - m['iguales']} de {m['preguntas']} respuestas (iguales, {100 * m['igual']:.1f} %)." for t, m in y.get("entre_maquinas", {}).items()]
    return "\n".join([*L, "", "Bootstrap de 10.000 remuestreos, semilla 0: por pregunta en la validación cruzada y por pares en los 123 pares. Sin corregir por comparaciones múltiples."]) + "\n"


def escribir(salida: Path) -> dict:
    """Lo que haya: la validación cruzada siempre; el diagnóstico y la respuesta, si ya están."""
    marca = c4.enteras(json.loads((salida / "marca.json").read_text()))
    r = validacion(cn.cargar_datos(), marca, cn.leer_corridas(salida))
    posiciones = salida / "diagnostico" / "posiciones"
    if (posiciones / f"{cn.FINAL}.jsonl").exists():
        ids = sorted(cn.cm.es.cargar()[1]["preguntas"])
        por = {f.stem: cn.cm.cd.notas_elegidas(f) for f in sorted(posiciones.glob("*.jsonl"))} | cn.cf.leer_diez(cn.cm.es.SALIDA / "posiciones")
        r["diagnostico"] = diagnostico(por, ids)
        if (salida / "respuesta" / "corrida.json").exists():
            de_n = por[cn.FINAL]
            x = {t: _aciertos(t, salida / "respuesta", ids, de_n if t.endswith("-N") else None) for t in cn.RESPUESTAS}
            x |= {t if t != "M-D" else GUARDADA: _aciertos(t, cn.cm.SALIDA, ids, None) for t in ("M-D", "P-D", "P-Q")}
            r["respuesta"] = respuesta(x) | {"entre_maquinas": {t: entre_maquinas(t, salida / "respuesta") for t in ("B", "M-D")}}
            r["lecturas"] |= r["respuesta"].pop("lecturas")
            r["examen_nuevo"] = all(r["lecturas"][k]["pasa"] for k in ("Aprende", "El sistema mejora"))
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    (salida / "RESULTADOS.md").write_text(a_markdown(r))
    return r
