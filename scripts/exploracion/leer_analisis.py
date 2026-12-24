"""Control, tablas y lecturas de las cuatro salidas, tal como se declararon en BITACORA.md antes de medir."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import correr_espanol as es
import correr_final as cf
import correr_leer as cl
import espanol_analisis as ea
import pares_examen as pe
from correr_pares import Corrida, leer
from envoltorio_analisis import _d, _ic
from memoria_interna.plantillas import LETRAS

LEE_MIN, AGUANTA_MIN = 0.80, -5.0
SALIDAS_ES = {"L1": ("L1",), "L2": ("L2",), "L3": ("L3-es",), "L4": ("L4-es",)}  # lo que se lee como «lee español»
NOMBRES = {"L1": "L1: Gemma 2 2B, todo en español", "L2": "L2: Gemma 2 2B, textos traducidos por opus-mt", "L3-es": "L3: Gemma 4 E2B, todo en español",
           "L3-en": "L3: Gemma 4 E2B, todo en inglés", "L4-es": "L4: Gemma 4 E4B, todo en español", "L4-en": "L4: Gemma 4 E4B, todo en inglés"}
SEMILLA, REVISAR = 20261224, 40
BASES = ("español", "inglés")


def matriz(salida: Path, tipo: str, ids: Sequence[str], diez: Mapping | None = None) -> dict[str, np.ndarray]:
    """Acierto, letra correcta y lo demás, [pares, personas]. Se niega si falta algo o si se usaron otras notas."""
    regs = [leer(Corrida(tipo, p), salida) for p in pe.PERSONAS]
    if any(sorted(r["par"] for r in x) != sorted(ids) for x in regs):
        raise ValueError(f"{tipo}: no están los {len(ids)} pares una vez por persona")
    regs = [{r["par"]: r for r in x} for x in regs]
    if diez is not None and any(r[i]["notas"] != list(diez[p, i][: cf.K]) for p, r in zip(pe.PERSONAS, regs) for i in ids):
        raise ValueError(f"{tipo}: no usó las notas del selector en su orden")
    campos = [k for k in ("acierto", "correcta", "suma_letras", "mayor_es_letra", "latencia_ms") if k in regs[0][ids[0]]]
    return {k: np.array([[r[i][k] for r in regs] for i in ids]) for k in campos}


def contra(x: np.ndarray, bases: Mapping[str, np.ndarray]) -> dict:
    todos = np.ones(len(x), dtype=bool)
    return {b: ea.comparar(x, y, todos, ("salida", "base")) for b, y in bases.items()}


def analizar(con: Mapping, sin: Mapping, base: Mapping, sistema: Mapping, base_sistema: Mapping, busqueda: Mapping, base_busqueda: Mapping) -> dict:
    """`con` y `sin`, por salida; `base[idioma]`, el B ya medido; `sistema[M|P|Q]` y `busqueda[selector][k]`, solo de L2, con sus bases por idioma."""
    for s, x in con.items():
        if any((x["correcta"] != b["correcta"]).any() for b in base.values()):
            raise ValueError(f"{s}: la letra correcta no es la de la base")
    lectura = {s: contra(x["acierto"], {b: base[b]["acierto"] for b in BASES}) for s, x in con.items()}
    pares = {s: float(x["acierto"].all(axis=1).mean()) for s, x in con.items()}
    control = {s: {"pares_correctos": int(x["acierto"].all(axis=1).sum()), "pasa": not x["acierto"].all(axis=1).any()} for s, x in sin.items()}
    busq = {s: {str(k): contra(busqueda[s][k], {b: base_busqueda[b][s][k] for b in BASES}) for k in ea.PUESTOS} for s in ea.SELECTORES}
    lee = {k: max(pares[s] for s in ss) >= LEE_MIN for k, ss in SALIDAS_ES.items()}
    d = busq[cf.PESOS]["2"]["inglés"]["preguntas"]["dif"]
    lecturas = {f"{k} lee español": {"valor": f"{100 * pares[SALIDAS_ES[k][0]]:.1f} % de los pares", "pasa": v} for k, v in lee.items()}
    lecturas["Traducir basta"] = {"valor": f"L2 {'lee' if lee['L2'] else 'no lee'} español; D, entre 2: {_d(d)} puntos contra el inglés", "pasa": lee["L2"] and d["puntos"] >= AGUANTA_MIN}
    return {"n": {"respuesta": len(con["L1"]["acierto"]), "seleccion": len(busqueda[cf.PESOS][1])}, "control": control, "lecturas": lecturas, "alguna_lee": any(lee.values()), "lectura": lectura,
            "idioma": {s: ea.comparar(con[f"{s}-es"]["acierto"], con[f"{s}-en"]["acierto"], np.ones(len(con["L1"]["acierto"]), dtype=bool)) for s in ("L3", "L4")},
            "sistema": {t: contra(sistema[t], {b: base_sistema[b][t] for b in BASES}) for t in cl.SISTEMA}, "busqueda": busq,
            "letras": {s: {"media": float(x["suma_letras"].mean()), "minimo": float(x["suma_letras"].min()), "mayor_es_letra": float(x["mayor_es_letra"].mean())} for s, x in con.items()},
            "ms": {s: float(np.median(x["latencia_ms"])) for s, x in con.items()}}


def _fila(x: Mapping) -> str:
    e, i = x["español"], x["inglés"]
    return " | ".join([_ic(e["pares"]["salida"]), _d(e["pares"]["dif"]), _d(i["pares"]["dif"]), f"{100 * e['preguntas']['salida'][0]:.1f} %", _d(e["preguntas"]["dif"]), _d(i["preguntas"]["dif"])])


def a_markdown(r: Mapping, costos: Mapping) -> str:
    cab = "Pares | Contra la base en español | Contra el inglés | Preguntas | Contra la base en español | Contra el inglés |"
    L = ["# ¿Qué arregla la lectura en español?", "", "Solo la nota exacta en el prompt, sin memoria interna. La base es Gemma 2 2B con textos en español y plantilla en inglés; el inglés, Gemma 2 2B con todo en inglés.", "",
         "## Control: sin ninguna nota, 0 pares correctos", "", "| Salida | Pares correctos | |", "|---|---|---|"]
    L += [f"| {NOMBRES[s]} | {c['pares_correctos']} | {'pasa' if c['pasa'] else '**FALLA**'} |" for s, c in r["control"].items()]
    L += ["", "## Lecturas declaradas", "", "| Lectura | Valor | |", "|---|---|---|"] + [f"| {k} | {v['valor']} | **{'sí' if v['pasa'] else 'no'}** |" for k, v in r["lecturas"].items()]
    L += [] if r["alguna_lee"] else ["", "**Ninguna salida llega al 80 % de los pares.**"]
    L += ["", f"## Lectura: {r['n']['respuesta']} pares", "", "| Salida | " + cab, "|" + "---|" * 7] + [f"| {NOMBRES[s]} | {_fila(x)} |" for s, x in r["lectura"].items()]
    L += ["", "Español − inglés dentro de cada Gemma 4: " + "; ".join(f"{s}, {_d(x['pares']['dif'])} puntos de pares y {_d(x['preguntas']['dif'])} de preguntas" for s, x in r["idioma"].items()) + "."]
    L += ["", "## L2, el sistema entero con los textos traducidos", "", f"### Respuesta: {r['n']['respuesta']} pares", "", "| Corrida | " + cab, "|" + "---|" * 7]
    L += [f"| {t} | {_fila(x)} |" for t, x in r["sistema"].items()]
    L += ["", f"### Selección: la nota exacta, {r['n']['seleccion']} pares", "", "| Selector | Entre | " + cab, "|" + "---|" * 8] + [f"| {s} | {k} | {_fila(x)} |" for s, y in r["busqueda"].items() for k, x in y.items()]
    L += ["", "## ¿Se lee la respuesta en el token de la letra?", "", "Probabilidad que suman A, B, C y D sobre todo el vocabulario, con la nota.", "", "| Salida | Media | Mínimo | El token más probable es una de las cuatro |", "|---|---|---|---|"]
    L += [f"| {NOMBRES[s]} | {100 * x['media']:.2f} % | {100 * x['minimo']:.2f} % | {100 * x['mayor_es_letra']:.1f} % |" for s, x in r["letras"].items()]
    L += ["", "## Tiempo y memoria", "", "| Salida | Por respuesta (mediana) | Pico de memoria de la GPU |", "|---|---|---|"] + [f"| {NOMBRES[s]} | {ms:.0f} ms | {costos['vram'][cl.LECTURAS[s][0]]:.1f} GB |" for s, ms in r["ms"].items()]
    t = costos["traductor"]
    L += ["", f"Traducir, texto por texto: una nota, {t['nota_ms']:.0f} ms; una pregunta con sus cuatro opciones, {t['pregunta_ms']:.0f} ms (medianas). Búsqueda en haz de {t['haces']}; pico de {t['vram']:.1f} GB.", "",
          "Diferencias en puntos, pareadas; 10.000 remuestreos por pares, semilla 0.", "", "## Límites", "",
          "- Los 123 pares se eligieron porque Gemma 2 2B los acertaba en inglés: eso la favorece frente a Gemma 4.",
          "- Los textos en español salieron del inglés: devolverlos al inglés puede ser más fácil que traducir a una persona real.",
          "- Son pares de desarrollo muy vistos, y varias comparaciones sin corregir.",
          "- Gemma 2 corre en float32 y Gemma 4 en bfloat16: los tiempos y la memoria no comparan solo los modelos."]
    return "\n".join(L) + "\n"


def para_revisar(espanol: Mapping, traducidas: Mapping, ids: Sequence[str]) -> str:
    """40 pares al azar: el texto en español al lado de lo que dio el traductor, sin tocar."""
    a, b = ({p["id"]: p for p in d["pares"]} for d in (espanol, traducidas))
    L = ["# Traducciones para revisar", "", f"{REVISAR} pares al azar, semilla {SEMILLA}. Salida de opus-mt-es-en sin corregir. ¿Dice lo mismo?", ""]
    celda = lambda t: t.replace("|", "\\|").replace("\n", " ")  # noqa: E731
    for i in random.Random(f"{SEMILLA}:traductor").sample(sorted(ids), REVISAR):
        filas = [("Pregunta", "pregunta", None), *((f"Opción {x}", "opciones", k) for k, x in enumerate(LETRAS)), ("Nota 1", "nota_x", None), ("Nota 2", "nota_y", None)]
        L += [f"## {i}", "", "| | Español | Traductor |", "|---|---|---|"]
        L += [f"| {n} | {celda(a[i][c] if k is None else a[i][c][k])} | {celda(b[i][c] if k is None else b[i][c][k])} |" for n, c, k in filas] + [""]
    return "\n".join(L).rstrip() + "\n"


def costos_de(salida: Path) -> dict:
    x = {n: json.loads((salida / f"{n}.json").read_text()) for n in ("traductor", "gemma2", *cl.GEMMA4)}
    t = x["traductor"]
    return {"vram": {n: x[n]["vram_pico_lectura_gb"] for n in ("gemma2", *cl.GEMMA4)},
            "traductor": {"nota_ms": 1000 * float(np.median(t["segundos"]["nota"])), "pregunta_ms": 1000 * float(np.median(t["segundos"]["pregunta_con_opciones"])), "haces": t["haces"], "vram": t["vram_pico_gb"]}}


def escribir(salida: Path) -> int:
    datos, reparto, _ = es.cargar()
    ids, todos = sorted(reparto["preguntas"]), sorted(s["id"] for s in reparto["pares"])
    bases = {"español": es.SALIDA, "inglés": cf.CONJUNTOS["ensayo"].salida}
    diez = {b: cf.leer_diez(c / "posiciones") for b, c in (bases | {"L2": salida / "L2"}).items()}
    de = {"M": cf.PESOS, "P": cf.PESOS, "Q": cf.QWEN}
    r = analizar(*({s: matriz(salida, f"{s}/{x}", ids) for s in cl.LECTURAS} for x in (cl.CON, cl.SIN)), {b: matriz(c, "B", ids) for b, c in bases.items()},
                 {t: matriz(salida / "L2", t, ids, diez["L2"][de[t]])["acierto"] for t in cl.SISTEMA},
                 {b: {t: matriz(c, t, ids, diez[b][de[t]])["acierto"] for t in cl.SISTEMA} for b, c in bases.items()},
                 ea.cargar_busqueda(diez["L2"], todos), {b: ea.cargar_busqueda(diez[b], todos) for b in bases})
    costos = costos_de(salida)
    (salida / "analisis.json").write_text(json.dumps(r | {"costos": costos}, indent=1, ensure_ascii=False))
    (salida / "revisar_traduccion.md").write_text(para_revisar(datos, cl.traducidos(), todos))
    md = a_markdown(r, costos)
    (salida / "RESULTADOS.md").write_text(md)
    print(md)
    return 0 if all(c["pasa"] for c in r["control"].values()) else 3
