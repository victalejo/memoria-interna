"""Tablas y lecturas del experimento del envoltorio, tal como se declararon en BITACORA.md antes de correr.

«Sí» = llega al umbral y el intervalo excluye el cero; si no, «no demostrado». Bootstrap pareado del proyecto
(10.000 remuestreos dentro de cada persona, semilla 0). Exploratorio: no elige ninguna configuración.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from memoria_interna.analisis import analisis_t2
from memoria_interna.estadistica import Medida, _pts, bootstrap_pareado, ic_bootstrap
from envoltorio_traza import COLUMNAS

MEMORIAS, CONDS = ("M0", "M1", "M2"), "abcde"


def diferencia(a: np.ndarray, b: np.ndarray, estratos: np.ndarray) -> dict:
    """a − b en puntos con su intervalo. Admite valores que no son 0/1 (diferencias de diferencias)."""
    d, lo, hi = bootstrap_pareado(Medida(np.asarray(a, float), estratos), Medida(np.asarray(b, float), estratos))
    return {"puntos": _pts(d), "ic": (_pts(lo), _pts(hi))}


def sube(d: dict, umbral: float = 0.0) -> bool:
    return d["ic"][0] > 0 and d["puntos"] >= umbral


def baja(d: dict, umbral: float = 0.0) -> bool:
    return d["ic"][1] < 0 and d["puntos"] <= -umbral


def lecturas(x: dict[str, np.ndarray], estratos: np.ndarray) -> dict:
    """`x`: aciertos de T1 por tipo de corrida, alineados pregunta a pregunta."""
    def dif(a, b):
        return diferencia(x[a], x[b], estratos)

    def aporte(m):
        return x[f"E-{m}-a"] - x[f"E-{m}-b"]

    origen = {}
    for nombre, pre in (("E-M0", "E-M0"), ("C", "C")):
        partes = {"nota exacta (a − b)": dif(f"{pre}-a", f"{pre}-b"), "notas del mismo tema (b − c)": dif(f"{pre}-b", f"{pre}-c"),
                  "efecto genérico de tener notas (e − A)": dif(f"{pre}-e", "A")}
        origen[nombre] = {k: d | {"si": sube(d, 10)} for k, d in partes.items()}
    ajena = dif("B-ajena", "A")
    m1, m2 = (diferencia(aporte(m), aporte("M0"), estratos) for m in ("M1", "M2"))
    generico = dif("E-M1-e", "E-M0-e")
    e0 = dif("E0-M1-a", "E0-M0-a")
    return {
        "origen": origen,
        "examen premia tener cualquier nota (B-ajena − A)": ajena | {"si": sube(ajena, 10)},
        "PRINCIPAL aporte(M1) − aporte(M0)": m1 | {"si": sube(m1)},
        "aporte(M2) − aporte(M0)": m2 | {"si": sube(m2), "empeora": baja(m2)},
        "el cierre lleva información (M1 mejora y M2 empeora)": {"si": sube(m1) and baja(m2)},
        "parte del efecto genérico venía del prefijo (e(M1) − e(M0) ≤ −5)": generico | {"si": baja(generico, 5)},
        "las copias explican parte de la caída de E0 (E0-a(M1) − E0-a(M0) ≥ 10)": e0 | {"si": sube(e0, 10)},
        "aportes": {m: diferencia(x[f"E-{m}-a"], x[f"E-{m}-b"], estratos) for m in MEMORIAS},
    }


def resumen_traza(regs: list[dict], estratos: np.ndarray) -> dict:
    """Media entre preguntas de la fracción (suma sobre filas y cabezas) de huecos y de atención a la memoria, total y por capa."""
    def fracciones(clave, capas=slice(None)):
        s = np.array([np.sum([c[clave] for c in r["capas"][capas]], axis=0) for r in regs])
        return s[:, 1:] / s[:, :1]

    nombres = COLUMNAS[1:]
    out = {"proporcion_de_tokens": dict(zip(nombres, np.mean([r["proporciones"][1:] for r in regs], axis=0).tolist())), "por_capa": []}
    for clave in ("huecos", "atencion"):
        out[clave] = dict(zip(nombres, fracciones(clave).mean(0).tolist()))
    for i, c in enumerate(regs[0]["capas"]):
        fila = {"capa": c["capa"]}
        for clave in ("huecos", "atencion"):
            fila[clave] = dict(zip(nombres, fracciones(clave, slice(i, i + 1)).mean(0).tolist()))
        fila["copias"] = sum(r["capas"][i]["copias"] for r in regs) / sum(r["capas"][i]["lecturas"] for r in regs)
        out["por_capa"].append(fila)
    copias, lecturas_ = (sum(c[k] for r in regs for c in r["capas"]) for k in ("copias", "lecturas"))
    out["copias_del_mismo_token_del_prefijo"] = {"veces": copias, "de": lecturas_, "fraccion": copias / lecturas_}
    acierto = np.array([float(r["acierto"]) for r in regs])
    out["acierto_segun_la_nota_correcta"] = {}
    for clave in ("huecos", "atencion"):  # corte en la mediana: alta = estrictamente por encima
        f = fracciones(clave)[:, 0]
        corte = float(np.median(f))
        grupos = {}
        for nombre, sel in (("alta", f > corte), ("baja", f <= corte)):
            grupos[nombre] = {"n": int(sel.sum())} | ({"acierto": ic_bootstrap(Medida(acierto[sel], estratos[sel]))} if sel.any() else {})
        out["acierto_segun_la_nota_correcta"][clave] = {"mediana": corte, **grupos}
    return out


def cargar(salida: Path, cfg: dict) -> tuple[dict, dict, dict]:
    """(T1 por tipo, T2 por tipo, traza por memoria), alineados por pregunta. Falla si algo está incompleto."""
    from correr_envoltorio import BLOQUES, Corrida, leer, oficiales

    t1, t2, traza = {}, {}, {}
    for c in (c for b in BLOQUES.values() for c in b):
        destino = traza if c.brazo == "traza" else t1 if c.examen == "T1" else t2
        destino.setdefault(c.memoria if c.brazo == "traza" else c.tipo, []).extend(leer(c, salida))
    for tipo in ("C", "E", "E0"):  # M0 en T2 ya está en los oficiales
        t2[tipo if tipo == "C" else f"{tipo}-M0-a"] = [r for p in ("d1", "d2") for r in oficiales(Corrida(tipo, p, "T2"), cfg)]
    for grupo, n in ((t1, 400), (t2, 800), (traza, 400)):
        ids = [r["item_id"] for r in next(iter(grupo.values()))]
        for tipo, regs in grupo.items():
            if len(set(ids)) != n or [r["item_id"] for r in regs] != ids:
                raise ValueError(f"{tipo}: {len(regs)} registros; se esperaban las mismas {n} preguntas en el mismo orden")
    for m, regs in traza.items():  # control 3, además, en todas las preguntas
        if [r["logprobs"] for r in regs] != [r["logprobs"] for r in t1[f"E-{m}-a"]]:
            raise ValueError(f"la traza de {m} no dio las mismas log-probabilidades que la corrida normal")
    return t1, t2, traza


def analizar(t1: dict, t2: dict, traza: dict) -> dict:
    est = np.array([r["persona"] for r in t1["A"]])
    x = {k: np.array([float(r["acierto"]) for r in v]) for k, v in t1.items()}
    est2 = np.array([r["persona"] for r in t2["C"]])
    x2 = {k: np.array([float(r["acierto"]) for r in v]) for k, v in t2.items()}
    auc = analisis_t2(t2)
    return {
        "t1": {k: {"acierto": ic_bootstrap(Medida(v, est)), "por_persona": {p: float(v[est == p].mean()) for p in np.unique(est)}} for k, v in x.items()},
        "e_menos_c_t1": {f"{m}-{c}": diferencia(x[f"E-{m}-{c}"], x[f"C-{c}"], est) for m in MEMORIAS for c in CONDS},
        "t2": {k: {"acierto": ic_bootstrap(Medida(v, est2)), "auc": auc[k]["auc"], "auc_ic": auc[k]["ic"],
                   "si_guardada": auc[k]["si_guardada"], "si_nunca": auc[k]["si_no_guardada"]} for k, v in x2.items()},
        "e_menos_c_t2": {m: diferencia(x2[f"E-{m}-a"], x2["C"], est2) for m in MEMORIAS},
        "lecturas": lecturas(x, est),
        "traza": {m: resumen_traza(traza[m], est) for m in MEMORIAS},
    }


def _p(x) -> str:
    return f"{100 * x:.1f}"


def _ic(t) -> str:
    return f"{_p(t[0])} % [{_p(t[1])}; {_p(t[2])}]"


def _d(d) -> str:
    return f"{d['puntos']:+.1f} [{d['ic'][0]:+.1f}; {d['ic'][1]:+.1f}]"


def a_markdown(r: dict) -> str:
    L = ["# Envoltorio: resultados exploratorios (d1 y d2)", "", "No elige ninguna configuración ni cambia el veredicto del punto 4.", "",
         "## T1 por condición (400 preguntas)", "", "| Corrida | " + " | ".join(CONDS) + " |", "|---|" + "---|" * 5]
    for nombre in ("E-M0", "E-M1", "E-M2", "E0-M0", "E0-M1", "E0-M2", "C"):
        L.append(f"| {nombre} | " + " | ".join(_ic(r["t1"][f"{nombre}-{c}"]["acierto"]) if f"{nombre}-{c}" in r["t1"] else "–" for c in CONDS) + " |")
    L += ["", "a: todas las propias; b: sin la nota exacta; c: sin su tema; d: las de la otra persona; e: d sin el tema.", ""]
    L += [f"- {b}: {_ic(r['t1'][b]['acierto'])}" for b in ("A", "B", "B-ajena")]
    L += ["", "E − C en T1, en puntos:", "", "| | " + " | ".join(CONDS) + " |", "|---|" + "---|" * 5]
    L += [f"| {m} | " + " | ".join(_d(r["e_menos_c_t1"][f"{m}-{c}"]) for c in CONDS) + " |" for m in MEMORIAS]
    L += ["", "## T2 (800 enunciados, condición a)", "", "| Corrida | Acierto | AUC | «sí» guardada | «sí» nunca |", "|---|---|---|---|---|"]
    L += [f"| {k} | {_ic(v['acierto'])} | {v['auc']:.3f} [{v['auc_ic'][0]:.3f}; {v['auc_ic'][1]:.3f}] | {_p(v['si_guardada'])} % | {_p(v['si_nunca'])} % |"
          for k, v in sorted(r["t2"].items())]
    L += ["", "E − C en T2: " + "; ".join(f"{m} {_d(d)}" for m, d in r["e_menos_c_t2"].items()), "", "## Lecturas declaradas", "",
          "| Lectura | Puntos | Resultado |", "|---|---|---|"]
    lec = r["lecturas"]
    filas = [(f"{b}: {k}", d) for b, g in lec["origen"].items() for k, d in g.items()] + [(k, d) for k, d in lec.items() if k not in ("origen", "aportes")]
    for k, d in filas:
        L.append(f"| {k} | {_d(d) if 'ic' in d else '–'} | {'sí' if d['si'] else 'no demostrado'}{'; empeora' if d.get('empeora') else ''} |")
    L += ["", "Aporte de la nota exacta (a − b) en E: " + "; ".join(f"{m} {_d(d)}" for m, d in lec["aportes"].items()), "",
          "## Traza de E (condición a, filas de la pregunta)", "", "Porcentaje de tokens / huecos / atención a la memoria.", "",
          "| | " + " | ".join(COLUMNAS[1:]) + " | 4 copias del mismo token del prefijo |", "|---|" + "---|" * 5]
    for m, t in r["traza"].items():
        c = t["copias_del_mismo_token_del_prefijo"]
        L.append(f"| {m} | " + " | ".join(f"{_p(t['proporcion_de_tokens'][g])} / {_p(t['huecos'][g])} / {_p(t['atencion'][g])}" for g in COLUMNAS[1:])
                 + f" | {c['veces']} de {c['de']} ({_p(c['fraccion'])} %) |")
    L += ["", "¿El filtro trae la nota correcta? Acierto de E según la fracción que va a ella (corte en la mediana):", "",
          "| | Medida | Mediana | Alta | Baja |", "|---|---|---|---|---|"]
    for m, t in r["traza"].items():
        for clave, g in t["acierto_segun_la_nota_correcta"].items():
            L.append(f"| {m} | {clave} | {_p(g['mediana'])} % | " + " | ".join(
                f"{_ic(g[x]['acierto'])} (n = {g[x]['n']})" if "acierto" in g[x] else "n = 0" for x in ("alta", "baja")) + " |")
    for m, t in r["traza"].items():
        L += ["", f"Por capa, {m} (huecos / atención, %):", "", "| Capa | " + " | ".join(COLUMNAS[1:]) + " | copias |", "|---|" + "---|" * 5]
        L += [f"| {f['capa']} | " + " | ".join(f"{_p(f['huecos'][g])} / {_p(f['atencion'][g])}" for g in COLUMNAS[1:]) + f" | {_p(f['copias'])} |"
              for f in t["por_capa"]]
    return "\n".join(L) + "\n"


def escribir(salida: Path, cfg: dict) -> int:
    r = analizar(*cargar(salida, cfg))
    (salida / "analisis.json").write_text(json.dumps(r, indent=1))
    (salida / "RESULTADOS.md").write_text(a_markdown(r))
    print(a_markdown(r))
    return 0
