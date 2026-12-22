"""Tablas y lecturas del paso 3, tal como se declararon en BITACORA.md antes de medir.

Cada pregunta vale el promedio de sus dos memorias y sus tres semillas; se remuestrean preguntas (10.000 remuestreos, semilla 0).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import correr_cruzada as cc
import correr_selector as cs
import entrenamiento_analisis as ea
import lectura_preguntas as lp
import selector_analisis as sa
from envoltorio_analisis import _d, _ic, diferencia, sube
from memoria_interna.estadistica import Medida, ic_bootstrap

GRUPOS = ("total", "sin palabras compartidas")
MINIMO_GANANCIA, MAXIMA_PERDIDA = 10.0, 5.0
SIN_ENTRENAR_C = "C sin entrenar"


def por_pregunta(d: cc.Datos, semillas: Sequence[Mapping[int, Mapping]]) -> dict[str, np.ndarray]:
    """Por pregunta, sus puestos [semillas, memorias]. `semillas[s][parte]`: lo que da `medir_parte`."""
    return {i: np.array([[x[k][m]["puestos"][j] for m in cc.MEMORIAS] for x in semillas]) for k, p in enumerate(d.partes) for j, i in enumerate(p["preguntas"])}


def resumen(x: Mapping[str, np.ndarray], marca: Mapping[str, np.ndarray], grupos: Mapping[str, Sequence[str]]) -> dict:
    out: dict = {}
    for g, ids in grupos.items():
        ceros, out[g] = np.zeros(len(ids), dtype=int), {"preguntas_n": len(ids)}
        for k in cc.CORTES:
            a, b = (np.array([(y[i] <= k).mean() for i in ids]) for y in (x, marca))
            out[g][str(k)], out[g][f"dif_{k}"] = ic_bootstrap(Medida(a, ceros)), diferencia(a, b, ceros)
    return out


def analizar(d: cc.Datos, marca: Mapping[int, Mapping], corridas: Mapping[str, Mapping], cascada: Mapping[int, Mapping], cascada_brazo: Mapping) -> dict:
    epocas = {b: cc.elegir_epocas(x) for b, x in corridas.items()}
    semillas = sorted({s for _, s in next(iter(corridas.values()))})
    n = len(d.partes)
    selectores = {cc.MARCA: [marca], SIN_ENTRENAR_C: [{p: corridas["C"][p, semillas[0]]["medida"]["0"] for p in range(n)}]}
    selectores |= {b: [{p: x[p, s]["medida"][str(epocas[b][p])] for p in range(n)} for s in semillas] for b, x in corridas.items()}
    selectores |= {cc.CASCADA: [cascada], cc.CASCADA_BRAZO: [cascada_brazo["semillas"][str(s)] for s in semillas]}
    puestos = {s: por_pregunta(d, x) for s, x in selectores.items()}
    sin = [i for i in d.parte_de if not lp.comparte(d.pares[i])]
    grupos = {GRUPOS[0]: list(d.parte_de), GRUPOS[1]: sin}
    tabla = {s: resumen(x, puestos[cc.MARCA], grupos) for s, x in puestos.items()}
    detalle = {s: {"partes": [[100 * float(np.mean([(x[i] <= k).mean() for i in p["preguntas"]])) for k in cc.CORTES] for p in d.partes],
                   "semillas": [{g: [100 * float(np.mean([(x[i][j] <= k).mean() for i in ids])) for k in cc.CORTES] for g, ids in grupos.items()} for j in range(len(selectores[s]))]}
               for s, x in puestos.items()}
    curvas = {b: {e: {"medida": [100 * float(np.mean([r <= k for y in x.values() for m in y["medida"][e].values() for r in m["puestos"]])) for k in cc.CORTES],
                      "entrenamiento": [float(np.mean([y["entrenamiento"][e][str(k)] for y in x.values()])) for k in cc.CORTES],
                      "perdida": None if e == "0" else float(np.mean([y["perdida"][int(e) - 1] for y in x.values()]))} for e in next(iter(x.values()))["medida"]} for b, x in corridas.items()}
    mejor = cc.mejor_brazo(corridas, epocas)
    mejora = {s: sube(tabla[s][GRUPOS[0]]["dif_3"]) for s in (*sorted(corridas), cc.CASCADA)}
    lecturas = {"mejora": mejora, "mejor": mejor, "epocas": epocas, "seguir_entrenando": mejora[mejor] and tabla[mejor][GRUPOS[0]]["dif_3"]["puntos"] >= MINIMO_GANANCIA}
    return {"lecturas": lecturas, "selectores": tabla, "detalle": detalle, "curvas": curvas, "cascada_sobre": cascada_brazo["brazo"]}


def dano(por_semilla: Sequence[Mapping], marca: Mapping, comparte: Mapping[str, bool]) -> dict:
    """El diagnóstico, con las mismas cuentas que el paso 2. «No rompe lo literal»: con palabras compartidas pierde como mucho 5 puntos."""
    dx = ea.diagnostico({"brazo": por_semilla}, marca, comparte)
    return {"tabla": dx, "no_rompe_lo_literal": dx["brazo"]["diferencia"][sa.GRUPOS[2]]["3"]["puntos"] >= -MAXIMA_PERDIDA}


def _si(x: bool) -> str:
    return "**sí**" if x else "**no**"


def a_markdown(r: Mapping, eleccion: Mapping | None = None) -> str:
    lec, t = r["lecturas"], r["selectores"]
    L = ["# Selector de notas, paso 3: validación cruzada por tema", "",
         "600 preguntas en 5 partes por tema, cada una medida con modelos que no vieron sus temas: 1.200 medidas por selector y semilla. Las preguntas y las notas las escribió Claude: "
         "un buen resultado no demuestra que funcione con notas de personas reales.", "", "## Lecturas declaradas (entre las 3 primeras)", "",
         "- **«Mejora»** sobre qwen3-embedding sin entrenar, en cuatro comparaciones: " + "; ".join(f"{s}, {_si(x)}" for s, x in lec["mejora"].items()) + ".",
         f"- **Mejor brazo entrenado:** {lec['mejor']}.",
         f"- **«Vale la pena seguir entrenando»** (el mejor brazo mejora y suma {MINIMO_GANANCIA:.0f} puntos o más): {_si(lec['seguir_entrenando'])}."]
    if r.get("dano"):
        L += [f"- **«No rompe lo literal»** en el diagnóstico: {_si(r['dano']['no_rompe_lo_literal'])}."]
    for g in GRUPOS:
        L += ["", f"## {g.capitalize()}: {t[cc.MARCA][g]['preguntas_n']} preguntas", "", "| Selector | Puesto 1 | Entre 3 | Entre 10 | Contra la marca, entre 1 | entre 3 | entre 10 |", "|---|---|---|---|---|---|---|"]
        L += [f"| {s} | " + " | ".join(_ic(x[g][str(k)]) for k in cc.CORTES) + " | " + (" | ".join(_d(x[g][f"dif_{k}"]) for k in cc.CORTES) if s != cc.MARCA else "– | – | –") + " |" for s, x in t.items()]
    L += ["", f"`{cc.CASCADA_BRAZO}` es descriptiva: la misma cascada sobre el brazo {r['cascada_sobre']}. `{SIN_ENTRENAR_C}` son los vectores de C en la época 0."]
    n = len(r["detalle"][cc.MARCA]["partes"])
    L += ["", "## Por parte: puesto 1 / entre 3 / entre 10, en %", "", "| Selector | " + " | ".join(f"Parte {k}" for k in range(n)) + " |", "|---|" + "---|" * n]
    L += [f"| {s} | " + " | ".join(" / ".join(f"{v:.1f}" for v in p) for p in x["partes"]) + " |" for s, x in r["detalle"].items()]
    varias = {s: x["semillas"] for s, x in r["detalle"].items() if len(x["semillas"]) > 1}
    m = len(next(iter(varias.values())))
    L += ["", "## Por semilla: puesto 1 / entre 3 / entre 10, en %", "", "| Selector | Grupo | " + " | ".join(f"Semilla {k}" for k in range(m)) + " |", "|---|---|" + "---|" * m]
    L += [f"| {s} | {g} | " + " | ".join(" / ".join(f"{v:.1f}" for v in y[g]) for y in x) + " |" for s, x in varias.items() for g in GRUPOS]
    L += ["", "## Épocas elegidas, cada una con las otras cuatro partes", "", "| Brazo | " + " | ".join(f"Parte {k}" for k in range(n)) + " |", "|---|" + "---|" * n]
    L += [f"| {b} | " + " | ".join(str(e) for e in x.values()) + " |" for b, x in lec["epocas"].items()]
    L += ["", "## Curva por época, promedio de partes y semillas: puesto 1 / entre 3 / entre 10, en %", "",
          "En entrenamiento se busca entre las 960 notas de entrenamiento, no entre 200: las dos columnas no se comparan entre sí.", "", "| Brazo | Época | Medida | Entrenamiento | Pérdida |", "|---|---|---|---|---|"]
    L += [f"| {b} | {e} | " + " | ".join(" / ".join(f"{v:.1f}" for v in y[c]) for c in ("medida", "entrenamiento")) + f" | {'–' if y['perdida'] is None else format(y['perdida'], '.2f')} |" for b, x in r["curvas"].items() for e, y in x.items()]
    if r.get("dano"):
        L += ["", f"## Control de daño: el brazo {eleccion['brazo']} con las 600 preguntas, época {eleccion['epoca']}, en los pares del diagnóstico", "", "Desarrollo, medido una sola vez: no confirma nada.", "",
              "| Selector | Grupo | Puesto 1 | Entre 3 | Entre 10 |", "|---|---|---|---|---|"]
        dx = r["dano"]["tabla"]
        L += [f"| {s} | {g} ({x[g]['pares_n']} pares) | " + " | ".join(_ic(x[g][str(k)]) for k in cc.CORTES) + " |" for s, x in dx.items() for g in sa.GRUPOS]
        L += [f"| diferencia | {g} | " + " | ".join(_d(dx["brazo"]["diferencia"][g][str(k)]) for k in cc.CORTES) + " |" for g in sa.GRUPOS]
        L += ["", "Entre las 3 primeras, por semilla (total / sin / con): " + "; ".join(" / ".join(f"{y[g]['3']:.1f}" for g in sa.GRUPOS) for y in dx["brazo"]["por_semilla"]) + "."]
    return "\n".join(L) + "\n"


def _enteras(x: Mapping) -> dict:
    return {int(k): v for k, v in x.items()}


def escribir(d: cc.Datos, salida: Path) -> int:
    def leer(n):
        return json.loads((salida / f"{n}.json").read_text())

    cb = leer(cc.CASCADA_BRAZO)
    cb["semillas"] = {s: _enteras(x) for s, x in cb["semillas"].items()}
    r = analizar(d, _enteras(leer("marca")), {b: cc.leer_corridas(salida, b) for b in cc.BRAZOS}, _enteras(leer(cc.CASCADA)), cb)
    eleccion = None
    if (salida / "diagnostico").exists():
        eleccion, banco = leer("eleccion"), cs.cargar_banco()
        r["dano"] = dano([sa.cargar(c, banco.pares, salida / "diagnostico") for c in eleccion["sha256_pesos"]], sa.cargar(cc.MARCA, banco.pares, cs.SALIDA), banco.comparte)
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    md = a_markdown(json.loads(json.dumps(r)), eleccion)
    (salida / "RESULTADOS.md").write_text(md)
    print(md)
    return 0
