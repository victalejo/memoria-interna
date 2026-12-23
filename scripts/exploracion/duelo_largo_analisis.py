"""Tablas y lecturas del duelo con notas largas, tal como se declararon en BITACORA.md antes de medir.

La métrica es el % de pares con las dos mitades correctas; se remuestrean pares (10.000 remuestreos, semilla 0).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

import correr_duelo as cd
import correr_duelo_largo as cdl
import correr_lectura as cl
import duelo_analisis as da
import duelo_compresion as dc
import duelo_largo_datos as dl
import duelo_largo_tiempos as dt
import pares_examen as pe
from correr_pares import Corrida, leer
from envoltorio_analisis import _d, _ic, diferencia
from memoria_interna.estadistica import Medida, _pts, ic_bootstrap

AGUANTE, B_MINIMO, AHORRO = -5.0, 60.0, 20.0
COMPRIMIDAS = ("E0-16", "E0-8")
TIPOS = tuple(t for plan in (cdl.CONTROLES, cdl.EXAMEN) for ts in plan.values() for t in ts)


def cargar(salida: Path, ids: list[str], tipos=TIPOS) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for t in tipos:
        regs = [{r["par"]: r for r in leer(Corrida(t, p), salida)} for p in pe.PERSONAS]
        if any(sorted(r) != ids for r in regs):
            raise ValueError(f"{t}: no están los mismos {len(ids)} pares en las dos personas")
        out[t] = {k: np.array([[r[i][k] for r in regs] for i in ids]) for k in ("acierto", "elegido")} | {"notas": [[r[i].get("notas") for r in regs] for i in ids]}
    return out


def comprobar_notas(x: Mapping) -> None:
    """P y las tres memorias recibieron las mismas notas en el mismo orden."""
    for g in cdl.LARGOS:
        for k in cdl.KS:
            if any(x[f"{g}/{b}-{k}"]["notas"] != x[f"{g}/P-{k}"]["notas"] for b in cdl.BITS):
                raise ValueError(f"{g}, k = {k}: las corridas no usaron las mismas notas en el mismo orden")


def lectura_compresion(d: Mapping) -> list[str]:
    lo, hi = d["ic"]
    return (["aguanta"] if lo > AGUANTE else []) + (["pierde"] if hi < 0 else []) or ["no demostrado"]


def analizar(x: Mapping, ids: list[str], plan: Mapping) -> dict:
    n = len(ids)
    ceros = np.zeros(n, dtype=int)
    exacto = {t: v["acierto"].all(axis=1).astype(float) for t, v in x.items()}

    def dif(a, b):
        return diferencia(exacto[a], exacto[b], ceros)

    def grupos(tipos, valor):
        v = np.array([valor(i) for i in ids])
        return {t: {int(g): {"pares_n": int((v == g).sum()), "pares": _pts(float(exacto[t][v == g].mean())), "preguntas": _pts(float(x[t]["acierto"][v == g].mean()))} for g in np.unique(v)} for t in tipos}

    r = {"pares_n": n, "pares": {t: ic_bootstrap(Medida(v, ceros)) for t, v in exacto.items()}, "preguntas": {t: ic_bootstrap(Medida(v["acierto"].mean(axis=1), ceros)) for t, v in x.items()}}
    r["contra_prompt"] = {f"{g}, k = {k}": dif(f"{g}/E0-{k}", f"{g}/P-{k}") for g in cdl.LARGOS for k in cdl.KS}
    r["misma_opcion"] = {f"{g}, k = {k}": _pts(float((x[f"{g}/E0-{k}"]["elegido"] == x[f"{g}/P-{k}"]["elegido"]).mean())) for g in cdl.LARGOS for k in cdl.KS}
    r["compresion"] = {f"{g}, k = {k}, {b}": dif(f"{g}/{b}-{k}", f"{g}/E0-{k}") for g in cdl.LARGOS for k in cdl.KS for b in COMPRIMIDAS}
    r["misma_opcion_compresion"] = {f"{g}, k = {k}, {b}": _pts(float((x[f"{g}/{b}-{k}"]["elegido"] == x[f"{g}/E0-{k}"]["elegido"]).mean())) for g in cdl.LARGOS for k in cdl.KS for b in COMPRIMIDAS}
    r["lecturas_prompt"] = {t: da.lectura(d) for t, d in r["contra_prompt"].items()}
    r["lecturas_compresion"] = {t: lectura_compresion(d) for t, d in r["compresion"].items()}
    r["lee_mal"] = [g for g in cdl.LARGOS if 100 * exacto[f"{g}/B"].mean() < B_MINIMO]
    r["por_puesto"] = {k: grupos([f"{g}/{b}-{k}" for g in cdl.LARGOS for b in ("P", "E0")], lambda i, k=k: plan["puestos"][str(k)][i]) for k in cdl.KS}
    r["por_tercio"] = {g: grupos([f"{g}/B", *(f"{g}/{b}-{k}" for k in cdl.KS for b in ("P", "E0"))], lambda i, g=g: dl.tercio(plan["notas"][i][g][0])) for g in map(str, dl.LARGOS)}
    r["orden"] = {}
    for k in cdl.KS:
        inv, ant = f"orden/P-{k}", f"anterior/P-{k}"
        mejor = max((ant, inv), key=lambda t: (int(exacto[t].sum()), int(x[t]["acierto"].sum())))  # si empatan en todo, el del duelo anterior
        r["orden"][k] = {"inverso_menos_anterior": dif(inv, ant), "mejor": "inverso" if mejor == inv else "anterior", "memoria_menos_mejor": dif(f"anterior/E0-{k}", mejor)}
    return r


def tiempos_md(t: Mapping) -> list[str]:
    nombres = {"prompt": "Prompt entero", **{f"cache_{c}": f"Caché: {n}" for c, n in zip(dt.CASOS, ("mismas notas y orden", "solo la primera", "ninguna"))},
               **{f"memoria_{b}_{s}": f"E0 {b} bits, {d}" for s, d in (("gpu", "GPU"), ("ram", "RAM")) for b in dc.FORMATOS}}
    filas = t["primer_token"]
    L = ["", "## Tiempo hasta el primer token (descriptivo)", "", f"{t['plataforma']['gpu']}. Mediana de 20 tras 3 de calentamiento, en ms; entre paréntesis, ahorro frente al prompt entero.", "",
         "| Forma | " + " | ".join(f"{f['largo']} tokens, k = {f['k']}" for f in filas) + " |", "|---|" + "---|" * len(filas)]
    for n, titulo in nombres.items():
        L.append(f"| {titulo} | " + " | ".join(f"{f['ms'][n]['mediana_ms']:.0f}" + ("" if n == "prompt" else f" ({100 * (1 - f['ms'][n]['mediana_ms'] / f['ms']['prompt']['mediana_ms']):+.0f} %)") for f in filas) + " |")
    L += ["", "| Nota | Texto, bytes | MB en 32 bits | MB en 16 | MB en 8, con escalas | Guardarla, ms |", "|---|---|---|---|---|---|"]
    return L + [f"| {s['tokens']} tokens | {s['bytes_texto']} | " + " | ".join(f"{s['mb'][str(b)]:.1f}" for b in dc.FORMATOS) + f" | {s['guardar']['mediana_ms']:.0f} |" for s in t["tamanos"]]


def a_markdown(r: Mapping) -> str:
    L = ["# Duelo con notas largas: memoria interna, prompt, compresión y caché", "", f"{r['pares_n']} pares de desarrollo: no confirman nada. Azar: 6.25 % de los pares.", ""]
    if c := r.get("controles"):
        L += ["| Control | Resultado | |", "|---|---|---|"]
        for n, x in c.items():
            v = f"{100 * x['misma_opcion']:.1f} % de {x['preguntas']} iguales" if "misma_opcion" in x else f"{x['memorias']} memorias, {x['con_kv_repetidas']} con K/V repetidas" if "memorias" in x else \
                f"{x['pares_correctos']} pares correctos de {x['pares']}" if "pares" in x else f"{100 * x['pares_correctos']:.1f} % de los pares"
            L.append(f"| {n} | {v} | {'pasa' if x['pasa'] else '**FALLA**'} |")
    L += [f"\n**Con notas de largo {g}, B baja del {B_MINIMO:.0f} %: Gemma ya lee mal el texto y la comparación informa poco.**" for g in r["lee_mal"]]
    for m, titulo in (("pares", "% de pares con las dos mitades correctas"), ("preguntas", "% de acierto por pregunta")):
        L += ["", f"## {titulo}", "", "| Corrida | " + " | ".join(cdl.LARGOS) + " |", "|---|" + "---|" * len(cdl.LARGOS)]
        L += [f"| {t} | " + " | ".join(_ic(r[m][f"{g}/{t}"]) for g in cdl.LARGOS) + " |" for t in (*cdl.REFERENCIAS, *(f"{b}-{k}" for k in cdl.KS for b in ("P", *cdl.BITS)))]
    L += ["", "## E0 contra el prompt (seis comparaciones, sin corregir por ello)", "", "| Notas | E0 − P, puntos | Lectura | Eligen lo mismo |", "|---|---|---|---|"]
    L += [f"| {t} | {_d(d)} | {' y '.join(r['lecturas_prompt'][t])} | {r['misma_opcion'][t]:.1f} % |" for t, d in r["contra_prompt"].items()]
    L += ["", "## Compresión contra E0 (doce comparaciones, sin corregir por ello)", "", "| Notas | Diferencia, puntos | Lectura | Eligen lo mismo |", "|---|---|---|---|"]
    L += [f"| {t} | {_d(d)} | {' y '.join(r['lecturas_compresion'][t])} | {r['misma_opcion_compresion'][t]:.1f} % |" for t, d in r["compresion"].items()]
    L += ["", "## Orden de las notas en el prompt (notas del duelo anterior; descriptivo)", "", "Elegir el mejor orden después de verlo favorece al prompt.", "",
          "| k | P de más a menos | P inverso | Inverso − anterior | E0 | Mejor orden | E0 − mejor orden |", "|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {_ic(r['pares'][f'anterior/P-{k}'])} | {_ic(r['pares'][f'orden/P-{k}'])} | {_d(o['inverso_menos_anterior'])} | {_ic(r['pares'][f'anterior/E0-{k}'])} | {o['mejor']} | {_d(o['memoria_menos_mejor'])} |" for k, o in r["orden"].items()]
    L += ["", "## Según el puesto de la nota exacta (descriptivo, % de pares)", ""]
    for k, ts in r["por_puesto"].items():
        ps = list(next(iter(ts.values())).items())
        L += [f"| k = {k} | " + " | ".join(f"puesto {int(p) + 1} ({v['pares_n']} pares)" for p, v in ps) + " |", "|---|" + "---|" * len(ps)]
        L += [f"| {t} | " + " | ".join(f"{v['pares']:.1f}" for v in g.values()) + " |" for t, g in ts.items()] + [""]
    L += ["## Según el tercio de la nota en que cae la frase clave (descriptivo, % de pares)", ""]
    for g, ts in r["por_tercio"].items():
        ps = list(next(iter(ts.values())).items())
        L += [f"| {g} tokens | " + " | ".join(f"tercio {int(p) + 1} ({v['pares_n']} pares)" for p, v in ps) + " |", "|---|" + "---|" * len(ps)]
        L += [f"| {t} | " + " | ".join(f"{v['pares']:.1f}" for v in x.values()) + " |" for t, x in ts.items()] + [""]
    return "\n".join(L + (tiempos_md(r["tiempos"]) if r.get("tiempos") else [])) + "\n"


def escribir(salida: Path) -> int:
    ids = sorted(pe.leer(cl.SALIDA / "seleccion.json")["preguntas"])
    x = cargar(salida, ids)
    comprobar_notas(x)
    x |= {f"anterior/{t}": v for t, v in cargar(cd.SALIDA, ids, [f"{b}-{k}" for b in ("P", "E0") for k in cdl.KS]).items()}
    r = analizar(x, ids, pe.leer(dl.PLAN)) | {"controles": pe.leer(salida / "controles.json")["controles"]}
    if (salida / "tiempos.json").exists():
        r["tiempos"] = pe.leer(salida / "tiempos.json")
    r = json.loads(json.dumps(r))
    (salida / "analisis.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    (salida / "RESULTADOS.md").write_text(a_markdown(r))
    print(a_markdown(r))
    return 0
