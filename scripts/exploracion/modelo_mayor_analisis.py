"""Tablas y lecturas del modelo mayor, tal como se declararon en BITACORA.md antes de medir."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import correr_modelo_mayor as cmm
import espanol_analisis as esa
from envoltorio_analisis import _d, _ic
from lista_larga_analisis import _matriz, puntos

BASTA_MIN, BUSCAR_MIN, LETRAS_MIN = 80.0, 5.0, 0.5
GUARDADAS = ("B", "P-N10", "P-200")
E4B = "{} (E4B)".format


def _dif(a: np.ndarray, b: np.ndarray) -> dict:
    return {u: y["dif"] for u, y in esa.comparar(a, b, np.ones(len(a), dtype=bool), ("a", "b")).items()}


def lecturas(aciertos: Mapping[str, np.ndarray]) -> dict:
    p200, n10 = (round(puntos(aciertos[t]), 9) for t in ("P-200", "P-N10"))
    return {"Basta un modelo mayor": {"valor": f"P-200, {p200:.1f} % de los pares; se pedía {BASTA_MIN:.0f} %", "pasa": p200 >= BASTA_MIN},
            "Buscar todavía ayuda": {"valor": f"P-N10, {n10:.1f} %; P-200, {p200:.1f} %: {n10 - p200:+.1f} puntos", "pasa": round(n10 - p200, 9) > BUSCAR_MIN}}


def resumen(regs: Sequence[Mapping]) -> dict:
    return {"preguntas": len(regs), "tokens": float(np.mean([r["tokens_prompt"] for r in regs])), "ms": float(np.median([r["latencia_ms"] for r in regs])),
            "letras_bajo_0_5": sum(r["suma_letras"] < LETRAS_MIN for r in regs), "letras_min": min(r["suma_letras"] for r in regs)}


def entre_ordenes(una: Sequence[Mapping], bis: Sequence[Mapping]) -> dict:
    """Solo los pares con las dos mitades en la bis: si se acabó el tiempo, son menos."""
    a, b = ({(r["par"], r["persona"]): r for r in x} for x in (una, bis))
    ids = sorted({i for i, _ in b if all((i, p) in b for p in cmm.pe.PERSONAS)})
    claves = [(i, p) for i in ids for p in cmm.pe.PERSONAS]
    ac = {n: np.array([[x[i, p]["acierto"] for p in cmm.pe.PERSONAS] for i in ids], dtype=float) for n, x in (("una", a), ("bis", b))}
    return {"preguntas": len(claves), "cambian": sum(a[k]["elegido"] != b[k]["elegido"] for k in claves), "pares": len(ids),
            "pares_una": int(ac["una"].all(axis=1).sum()), "pares_bis": int(ac["bis"].all(axis=1).sum()), "diferencia": _dif(ac["bis"], ac["una"])}


def a_markdown(r: Mapping) -> str:
    n = r["pares_n"]
    L = ["# Un modelo mayor, con las 200 notas en el prompt", "", f"Gemma 4 26B A4B, sin memoria interna. Los {n} pares están muy vistos, se eligieron porque Gemma 2 2B los acertaba en inglés y sus textos son sintéticos: es una señal, no una confirmación.",
         "", "## Lecturas declaradas", "", "| Lectura | Valor | |", "|---|---|---|"]
    L += [f"| {k}{' (informativa)' if k == 'Buscar todavía ayuda' else ''} | {v['valor']} | **{'sí' if v['pasa'] else 'no'}** |" for k, v in r["lecturas"].items()]
    L += ["", "## Respuesta", "", "| Corrida | Pares | Preguntas |", "|---|---|---|"] + [f"| {t} | {_ic(x['pares'])} | {_ic(x['preguntas'])} |" for t, x in r["corridas"].items()]
    L += ["", "| Diferencia, en puntos | Pares | Preguntas |", "|---|---|---|"] + [f"| {t} | {_d(x['pares'])} | {_d(x['preguntas'])} |" for t, x in r["diferencias"].items()]
    if o := r.get("otro_orden"):
        L += ["", f"**Otro orden.** En P-200-bis cambian {o['cambian']} de {o['preguntas']} respuestas. Pares correctos: {o['pares_una']} con el primer orden y {o['pares_bis']} con el otro, de {o['pares']}; diferencia, {_d(o['diferencia']['pares'])} puntos."]
    L += ["", "## Tokens, tiempo y probabilidad de las letras", "", "Tokens, en promedio; tiempo, la mediana.", "", "| Corrida | Preguntas | Tokens | ms | A+B+C+D por debajo de 0,5 | La menor |", "|---|---|---|---|---|---|"]
    L += [f"| {t} | {x['preguntas']} | {x['tokens']:.0f} | {x['ms']:.0f} | {x['letras_bajo_0_5']} | {x['letras_min']:.3f} |" for t, x in r["costo"].items()]
    L += ["", f"Carga del modelo, ya bajado: {r['carga_s']:.0f} s. Pico de memoria de la GPU: {r['vram_pico_gb']:.1f} GB."]
    return "\n".join([*L, "", "Diferencias pareadas; bootstrap de 10.000 remuestreos por pares, semilla 0. Sin corregir por comparaciones múltiples."]) + "\n"


def escribir(salida: Path) -> dict:
    ids = sorted(cmm.cm.es.cargar()[1]["preguntas"])
    completas = [t for t in cmm.TIPOS if t != cmm.BIS]
    regs = {t: cmm.ll.registros(t, salida) for t in completas} | {E4B(t): cmm.ll.registros(t, cmm.ll.SALIDA) for t in GUARDADAS}
    x, corrida = {t: _matriz(v, ids, "acierto") for t, v in regs.items()}, json.loads((salida / "corrida.json").read_text())
    todos = np.ones(len(ids), dtype=bool)
    r = {"pares_n": len(ids), "lecturas": lecturas(x), "corridas": {t: {u: y["a"] for u, y in esa.comparar(v, v, todos, ("a", "b")).items()} for t, v in x.items()},
         "diferencias": {f"{t} − {E4B(t)}": _dif(x[t], x[E4B(t)]) for t in GUARDADAS} | {"P-N10 − P-200": _dif(x["P-N10"], x["P-200"]), "P-200 − B": _dif(x["P-200"], x["B"])},
         "carga_s": corrida["carga"]["segundos"], "vram_pico_gb": corrida["vram_pico_gb"]}
    bis = [y for p in cmm.pe.PERSONAS if (c := cmm.cp.Corrida(cmm.BIS, p)).ruta(salida).exists() for y in cmm.cp.leer(c, salida)]
    if len(bis) >= 2:  # las dos mitades de un par van seguidas
        r["otro_orden"] = entre_ordenes(regs["P-200"], bis)
        regs = regs | {cmm.BIS: bis}
    r["costo"] = {t: resumen(v) for t, v in regs.items()}
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    (salida / "RESULTADOS.md").write_text(a_markdown(r))
    return r
