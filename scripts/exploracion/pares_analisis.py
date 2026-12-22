"""Métricas y lecturas del examen de pares opuestos, tal como se declararon en BITACORA.md antes de correr.

La unidad es el par: se remuestrean pares, no preguntas (10.000 remuestreos, semilla 0).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import pares_examen as pe
from envoltorio_analisis import _d, _ic, baja, diferencia, sube
from memoria_interna.estadistica import Medida, _pts, ic_bootstrap

TIPOS = ("A", "B-ajena", "B", "C", "C-sin", "E", "E-sin")
AZAR = 100 / 16
ANULADO = "El examen se anula y no vale; las lecturas de abajo son solo informativas."
LIMPIO_MAX, UTIL_MIN, UMBRAL = 15.0, 70.0, 10.0


def cargar(salida: Path) -> dict[str, dict[str, np.ndarray]]:
    """Por tipo, aciertos y opción elegida con forma [pares, 2 personas], alineados por par. Falla si falta algo."""
    from correr_pares import Corrida, leer

    ids, out = None, {}
    for t in TIPOS:
        regs = [{r["par"]: r for r in leer(Corrida(t, p), salida)} for p in pe.PERSONAS]
        ids = ids or sorted(regs[0])
        if len(ids) != pe.ELEGIDOS or any(sorted(r) != ids for r in regs):
            raise ValueError(f"{t}: no están los mismos {pe.ELEGIDOS} pares en las dos personas")
        out[t] = {k: np.array([[r[i][k] for r in regs] for i in ids]) for k in ("acierto", "elegido")}
        if t == "C":  # ¿la nota exacta está entre las que trajo?
            out[t]["trae_la_nota"] = np.array([[i in r[i]["recuperadas"] for r in regs] for i in ids])
    return out


def recuperacion_de_c(c: dict[str, np.ndarray]) -> dict:
    """Descriptivo, sin umbral: preguntas en que C trae la nota exacta, y su acierto por pregunta cuando la trae y cuando no."""
    trae, acierto = c["trae_la_nota"], c["acierto"]
    grupos = {"la trae": acierto[trae], "no la trae": acierto[~trae]}
    return {"preguntas": trae.size, "trae": _pts(float(trae.mean())),
            "acierto": {k: {"n": v.size, "pct": _pts(float(v.mean())) if v.size else None} for k, v in grupos.items()}}


def analizar(x: dict[str, dict[str, np.ndarray]]) -> dict:
    un_estrato = np.zeros(len(x["A"]["acierto"]), dtype=int)  # los pares son la unidad; no hay estratos
    exacto = {t: v["acierto"].all(axis=1).astype(float) for t, v in x.items()}
    medidas = {"pares": exacto, "preguntas": {t: v["acierto"].mean(axis=1) for t, v in x.items()},
               "cambia": {t: (v["elegido"][:, 0] != v["elegido"][:, 1]).astype(float) for t, v in x.items()}}
    pct = {t: _pts(float(v.mean())) for t, v in exacto.items()}

    def dif(a, b):
        return diferencia(exacto[a], exacto[b], un_estrato)

    e_c = dif("E", "C")
    limpio = {t: pct[t] <= LIMPIO_MAX for t in ("E-sin", "C-sin")}
    util = pct["B"] >= UTIL_MIN
    return {
        "vale": util and all(limpio.values()),
        "metricas": {m: {t: ic_bootstrap(Medida(v, un_estrato)) for t, v in d.items()} for m, d in medidas.items()},
        "control_del_codigo": {t: {"pares": pct[t], "cambia": _pts(float(medidas["cambia"][t].mean())),
                                   "pasa": pct[t] == 0 and not medidas["cambia"][t].any()} for t in ("A", "B-ajena")},
        "limpio": {"pares": {t: pct[t] for t in limpio}, "si": all(limpio.values())},
        "util": {"pares": pct["B"], "si": util},
        "usa_la_nota": {t: d | {"si": sube(d, UMBRAL)} for t in ("E", "C") for d in [dif(t, f"{t}-sin")]},
        "recuperacion_de_c": recuperacion_de_c(x["C"]),
        "e_frente_a_c": e_c | {"resultado": "E gana" if sube(e_c, UMBRAL) else "E pierde" if baja(e_c, UMBRAL) else "sin diferencia demostrada"},
    }


def a_markdown(r: dict) -> str:
    si = lambda b: "sí" if b else "no"  # noqa: E731
    m = r["metricas"]
    L = ["# Examen de pares opuestos", "", f"{pe.ELEGIDOS} pares. Azar: {AZAR:.2f} % de los pares. Exploratorio: no cambia el veredicto «A medias».", ""]
    malos = [t for t, c in r["control_del_codigo"].items() if not c["pasa"]]
    if malos:
        L += [f"**HAY UN ERROR: falla el control del código en {', '.join(malos)}. Nada de lo que sigue vale.**", ""]
    if not r["limpio"]["si"]:
        L += [f"**El examen NO es limpio: las otras notas delatan la respuesta. {ANULADO}**", ""]
    if not r["util"]["si"]:
        L += [f"**El examen NO es útil: B queda por debajo del 70 % de los pares. {ANULADO}**", ""]
    L += ["| Corrida | Pares con las dos mitades correctas | Acierto por pregunta | Pares en que cambia la respuesta |", "|---|---|---|---|"]
    L += [f"| {t} | {_ic(m['pares'][t])} | {_ic(m['preguntas'][t])} | {_ic(m['cambia'][t])} |" for t in TIPOS]
    L += ["", "## Lecturas declaradas", "", "| Lectura | Valor | Resultado |", "|---|---|---|"]
    L += [f"| Control del código, {t}: 0 pares exactos y ninguna respuesta distinta | {c['pares']:.1f} %; {c['cambia']:.1f} % | {'pasa' if c['pasa'] else 'FALLA'} |"
          for t, c in r["control_del_codigo"].items()]
    L.append(f"| Examen limpio: E-sin y C-sin ≤ {LIMPIO_MAX:.0f} % | " + "; ".join(f"{t} {v:.1f} %" for t, v in r["limpio"]["pares"].items())
             + f" | {si(r['limpio']['si'])} |")
    L.append(f"| Examen útil: B ≥ {UTIL_MIN:.0f} % | {r['util']['pares']:.1f} % | {si(r['util']['si'])} |")
    L += [f"| {t} usa la nota: {t} − {t}-sin ≥ 10 | {_d(d)} | {'sí' if d['si'] else 'no demostrado'} |" for t, d in r["usa_la_nota"].items()]
    L.append(f"| E − C | {_d(r['e_frente_a_c'])} | {r['e_frente_a_c']['resultado']} |")
    c = r["recuperacion_de_c"]
    L += ["", "## Dato descriptivo, sin umbral", "", f"C recupera la nota exacta en {c['trae']:.1f} % de las {c['preguntas']} preguntas. Acierto de C por pregunta: "
          + "; ".join(f"cuando {k}, " + (f"{g['pct']:.1f} %" if g["n"] else "–") + f" (n = {g['n']})" for k, g in c["acierto"].items()) + "."]
    return "\n".join(L) + "\n"


def escribir(salida: Path) -> int:
    r = analizar(cargar(salida))
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    (salida / "RESULTADOS.md").write_text(a_markdown(r))
    print(a_markdown(r))
    return 0 if all(c["pasa"] for c in r["control_del_codigo"].values()) else 3
