"""Tablas y lecturas de la memoria interna en Gemma 4 E4B, tal como se declararon en BITACORA.md antes de medir."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import correr_memoria4 as cm
import espanol_analisis as ea
import pares_examen as pe
from correr_pares import Corrida, leer
from envoltorio_analisis import _d, _ic

IGUAL_MIN, AGUANTA_MIN = cm.IGUAL_MIN, -5.0
NOMBRES = {"B-guardada": "B, por el mismo camino que la medida guardada", "B": "B: la nota exacta en el prompt", "E0-1-justo": "E0-1-justo: la nota exacta en memoria",
           "O-P": "O-P: la exacta y un estorbo, en el prompt", "O-E0": "O-E0: la exacta y un estorbo, en memoria", "P-D": "P-D: las 2 de D-final-s0, en el prompt", "M-D": "M-D: las 2 de D-final-s0, en memoria",
           "P-Q": "P-Q: las 2 de qwen, en el prompt", "M-Q": "M-Q: las 2 de qwen, en memoria"}
CONTRASTES = (("E0-1-justo", "B"), ("O-E0", "O-P"), ("O-E0", "B"), ("O-P", "B"), ("M-D", "P-D"), ("M-Q", "P-Q"), ("M-D", "M-Q"), ("P-D", "P-Q"))


def acuerdo(b: Sequence[Mapping], x: Sequence[Mapping]) -> dict:
    """¿Eligen la misma opción? En cada desacuerdo, la probabilidad, entre las cuatro, de lo que elige cada una."""
    b, x = ({(r["par"], r["persona"]): r for r in y} for y in (b, x))
    if set(b) != set(x) or not b:
        raise ValueError("no son las mismas preguntas")
    difs, distintas = [], []
    for (par, persona), r in sorted(b.items()):
        s = x[par, persona]
        p, q = ([math.exp(v) for v in y["logprobs"]] for y in (r, s))
        difs.append(max(abs(u - v) for u, v in zip(p, q)))
        if r["elegido"] != s["elegido"]:
            e, f = r["elegido"], s["elegido"]
            distintas.append({"par": par, "persona": persona, "correcta": int(r["correcta"]), "elige_b": int(e), "elige_memoria": int(f), "p_b": [round(p[e], 4), round(p[f], 4)],
                              "p_memoria": [round(q[e], 4), round(q[f], 4)], "dif_max": round(difs[-1], 4)})
    return {"preguntas": len(b), "iguales": len(b) - len(distintas), "igual": 1 - len(distintas) / len(b), "dif_max": max(difs), "dif_mediana": float(np.median(difs)), "desacuerdos": distintas}


def _lista(m: Mapping, ids: Sequence[str]) -> list[dict]:
    return [{"par": i, "persona": p, **{k: m[k][a, j] for k in ("elegido", "correcta", "logprobs")}} for a, i in enumerate(ids) for j, p in enumerate(pe.PERSONAS)]


def analizar(m: Mapping[str, Mapping[str, np.ndarray]], ids: Sequence[str]) -> dict:
    """`m[corrida]`: acierto, elegido, correcta y latencia, [pares, personas]; logprobs, [pares, personas, 4]."""
    todos = np.ones(len(ids), dtype=bool)
    if any((x["correcta"] != m["B"]["correcta"]).any() for x in m.values()):
        raise ValueError("la letra correcta no es la misma en todas las corridas")
    dif = {f"{a} − {b}": ea.comparar(m[a]["acierto"], m[b]["acierto"], todos, (a, b)) for a, b in CONTRASTES if a in m and b in m}
    just = acuerdo(_lista(m["B"], ids), _lista(m["E0-1-justo"], ids))
    lecturas = {"La memoria funciona": {"valor": f"elige lo mismo que B en {just['iguales']} de {just['preguntas']} ({100 * just['igual']:.1f} %)", "pasa": just["igual"] >= IGUAL_MIN}}
    if "O-E0" in m:
        for nombre, contra in (("Aguanta dos notas", "O-P"), ("El estorbo ya no pesa", "B")):
            d = dif[f"O-E0 − {contra}"]["pares"]["dif"]
            pasa = round(d["puntos"], 9) >= AGUANTA_MIN
            duda = f"; cumple por el valor puntual, pero el intervalo llega a {d['ic'][0]:+.1f}: no descarta una pérdida mayor que 5" if pasa and d["ic"][0] < AGUANTA_MIN else ""
            lecturas[nombre] = {"valor": f"O-E0 − {contra}: {_d(d)} puntos de pares{duda}", "pasa": pasa}
    propia = {t: ea.comparar(x["acierto"], x["acierto"], todos, ("a", "b")) for t, x in m.items()}
    return {"n": len(ids), "lecturas": lecturas, "sigue_al_selector": all(lecturas.get(k, {"pasa": False})["pasa"] for k in ("La memoria funciona", "Aguanta dos notas")), "memoria_contra_b": just,
            "corridas": {t: {"pares": x["pares"]["a"], "preguntas": x["preguntas"]["a"], "ms": float(np.median(m[t]["latencia_ms"]))} for t, x in propia.items()}, "diferencias": dif}


def a_markdown(r: Mapping, costos: Mapping) -> str:
    j, me = r["memoria_contra_b"], costos["memoria"]
    L = ["# ¿Funciona la memoria interna en Gemma 4 E4B?", "", f"{r['n']} pares, {j['preguntas']} preguntas, todo en español. Gemma 4 E4B en bfloat16.", "", "## Lecturas declaradas", "", "| Lectura | Valor | |", "|---|---|---|"]
    L += [f"| {k}{' (informativa)' if k == 'El estorbo ya no pesa' else ''} | {v['valor']} | **{'sí' if v['pasa'] else 'no'}** |" for k, v in r["lecturas"].items()]
    L += ["", f"Se sigue al selector: **{'sí' if r['sigue_al_selector'] else 'no'}**.", "", "## Corridas", "", "| Corrida | Pares | Preguntas | Por respuesta (mediana) | Pico de memoria de la GPU |", "|---|---|---|---|---|"]
    L += [f"| {NOMBRES[t]} | {_ic(x['pares'])} | {_ic(x['preguntas'])} | {x['ms']:.0f} ms | {costos['vram'][t]:.1f} GB |" for t, x in r["corridas"].items()]
    L += ["", "## Diferencias pareadas", "", "| | Pares | Preguntas |", "|---|---|---|"] + [f"| {k} | {_d(x['pares']['dif'])} | {_d(x['preguntas']['dif'])} |" for k, x in r["diferencias"].items()]
    L += ["", "En puntos; 10.000 remuestreos por pares, semilla 0. Sin corregir por comparaciones múltiples.", "", "## La nota en memoria contra la nota en el prompt", "",
          f"Mayor diferencia de probabilidad en una opción: {100 * j['dif_max']:.1f} puntos; mediana, {100 * j['dif_mediana']:.2f}."]
    if j["desacuerdos"]:
        L += ["", "| Par | Persona | Correcta | Elige B | Elige la memoria | Probabilidad de las dos en B | En memoria | Mayor diferencia |", "|" + "---|" * 8]
        p = lambda v: " y ".join(f"{100 * z:.1f} %" for z in v)  # noqa: E731
        L += [f"| {d['par']} | {d['persona']} | {'ABCD'[d['correcta']]} | {'ABCD'[d['elige_b']]} | {'ABCD'[d['elige_memoria']]} | {p(d['p_b'])} | {p(d['p_memoria'])} | {100 * d['dif_max']:.1f} |" for d in j["desacuerdos"]]
    L += ["", "## Tamaño de la memoria", "", f"{me['bytes_por_token'] / 1024:.1f} KiB por token. Las {me['notas']} notas de las dos personas: {me['tokens']} tokens, {me['mb']:.0f} MB. Calculado con las capas, las cabezas y los tokens."]
    L += ["", "## Corridas incompletas", ""] + [f"- {NOMBRES[t]}: {n} de {j['preguntas']} preguntas. No entra en las tablas." for t, n in costos["incompletas"].items()] if costos.get("incompletas") else []
    return "\n".join(L) + "\n"


def matriz(salida: Path, tipo: str, ids: Sequence[str], diez: Mapping) -> dict[str, np.ndarray]:
    regs = [leer(Corrida(tipo, p), salida) for p in pe.PERSONAS]
    if any(sorted(r["par"] for r in x) != sorted(ids) for x in regs):
        raise ValueError(f"{tipo}: no están los {len(ids)} pares una vez por persona")
    regs = [{r["par"]: r for r in x} for x in regs]
    if any(r[i]["notas"] != cm.elegir_notas(tipo, i, *(diez[s][p, i] for s in (cm.cf.PESOS, cm.cf.QWEN))) for p, r in zip(pe.PERSONAS, regs) for i in ids):
        raise ValueError(f"{tipo}: no usó las notas previstas en su orden")
    return {k: np.array([[r[i][k] for r in regs] for i in ids]) for k in ("acierto", "elegido", "correcta", "logprobs", "latencia_ms")}


def tamano(datos: Mapping, reparto: Mapping, diez: Mapping) -> dict:
    """Bytes por token (llaves y valores de las capas propias, en bfloat16) y lo que ocupan todas las notas."""
    from transformers import AutoConfig, AutoTokenizer

    nombre, revision = cm.cl.GEMMA4["e4b"]
    c = AutoConfig.from_pretrained(nombre, revision=revision).text_config
    lector = cm.Lector(None, AutoTokenizer.from_pretrained(nombre, revision=revision), datos, reparto, diez)
    largos = [len(lector.ids_nota(p, n)) for p, t in lector.textos.items() for n in t]
    por_token = sum(2 * 2 * c.per_layer_config[i].num_key_value_heads * c.per_layer_config[i].head_dim for i in range(cm.mg.capas_propias(c)))
    return {"notas": len(largos), "tokens": sum(largos), "bytes_por_token": por_token, "mb": sum(largos) * por_token / 1e6}


def escribir(salida: Path) -> int:
    """Los picos salen de lo que imprimió la corrida: `corrida.json` se perdió con la sesión."""
    datos, reparto, diez, _ = cm.entrada()
    ids = sorted(reparto["preguntas"])
    hechas = {t: sum(len(leer(Corrida(t, p), salida)) for p in pe.PERSONAS if Corrida(t, p).ruta(salida).exists()) for t in cm.TIPOS}
    incompletas = {t: n for t, n in hechas.items() if n != 2 * len(ids)}
    r = analizar({t: matriz(salida, t, ids, diez) for t in cm.TIPOS if t not in incompletas}, ids)
    picos = {t: float(gb) for t, gb in re.findall(r"^(\S+): completa; pico de VRAM ([\d.]+) GB", (salida / "corrida.txt").read_text(), re.M)}
    costos = {"vram": picos, "memoria": tamano(datos, reparto, diez), "incompletas": incompletas}
    (salida / "analisis.json").write_text(json.dumps(r | {"costos": costos}, indent=1, ensure_ascii=False))
    md = a_markdown(r, costos)
    (salida / "RESULTADOS.md").write_text(md)
    print(md)
    return 0
