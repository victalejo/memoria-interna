"""Análisis secundarios declarados el 2026-11-28 (BITACORA.md): se reportan, no deciden el veredicto.

(a) T2 sin sesgo: AUC del margen logp(sí) − logp(no) entre enunciados guardados y nunca guardados.
(b) Premisa de la apuesta: en C, ¿la nota correcta está entre las recuperadas?
(c) Fuga de T1: acierto de cada brazo según A acierte o falle.
(d) Sesgo de letra: letra correcta y letra elegida por brazo.

Declarados el 2026-11-29, antes de la prueba:
(b) ampliado: acierto de A, B, C y E según C trajo o no la nota correcta.
(e) Complementariedad de E y C en T1 sobre las mismas preguntas.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from memoria_interna.estadistica import N_BOOTSTRAP, SEMILLA_BOOTSTRAP, Medida, ic_bootstrap

LETRAS = ("A", "B", "C", "D")


def auc(positivos, negativos) -> float:
    """P(positivo > negativo) con los empates valiendo 0,5."""
    neg = np.sort(np.asarray(negativos, dtype=float))
    pos = np.asarray(positivos, dtype=float)
    menor = np.searchsorted(neg, pos, side="left")
    menor_o_igual = np.searchsorted(neg, pos, side="right")
    return float((menor + 0.5 * (menor_o_igual - menor)).sum() / (len(pos) * len(neg)))


def _margen(r: dict) -> float:
    return r["logprobs"][0] - r["logprobs"][1]


def _grupos_auc(regs: list[dict]):
    """Márgenes por (persona, clase): clase 0 = guardado (correcta 0), 1 = nunca guardado."""
    g: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in regs:
        g[(r["persona"], r["correcta"])].append(_margen(r))
    return {k: np.asarray(v) for k, v in g.items()}


def auc_puntual(regs: list[dict]) -> float:
    """AUC del margen sí − no (guardado contra nunca guardado), estimación puntual sobre todas las personas."""
    pos = [_margen(r) for r in regs if r["correcta"] == 0]
    neg = [_margen(r) for r in regs if r["correcta"] == 1]
    return auc(pos, neg)


def auc_con_ic(regs: list[dict], n_boot: int = N_BOOTSTRAP, semilla: int = SEMILLA_BOOTSTRAP):
    g = _grupos_auc(regs)
    pos_g = [v for (p, c), v in sorted(g.items()) if c == 0]
    neg_g = [v for (p, c), v in sorted(g.items()) if c == 1]
    estimacion = auc(np.concatenate(pos_g), np.concatenate(neg_g))
    rng = np.random.default_rng(semilla)
    muestras = np.empty(n_boot)
    for b in range(n_boot):
        pos = np.concatenate([v[rng.integers(0, len(v), len(v))] for v in pos_g])
        neg = np.concatenate([v[rng.integers(0, len(v), len(v))] for v in neg_g])
        muestras[b] = auc(pos, neg)
    lo, hi = np.percentile(muestras, [2.5, 97.5])
    return estimacion, float(lo), float(hi)


def analisis_t2(regs_por_brazo: dict[str, list[dict]], n_boot: int = N_BOOTSTRAP) -> dict:
    out = {}
    for brazo, regs in regs_por_brazo.items():
        guardadas = [r for r in regs if r["correcta"] == 0]
        nunca = [r for r in regs if r["correcta"] == 1]
        a, lo, hi = auc_con_ic(regs, n_boot)
        si = lambda rs: float(np.mean([r["elegido"] == 0 for r in rs]))  # noqa: E731
        out[brazo] = {"auc": a, "ic": (lo, hi), "si_guardada": si(guardadas), "si_no_guardada": si(nunca),
                      "n_guardada": len(guardadas), "n_no_guardada": len(nunca)}
    return out


def _resumen(regs: list[dict], n_boot: int) -> dict:
    if not regs:
        return {"n": 0, "acierto": None, "ic": None}
    m = Medida(np.array([1.0 if r["acierto"] else 0.0 for r in regs]), np.array([r["persona"] for r in regs]))
    acc, lo, hi = ic_bootstrap(m, n_boot)
    return {"n": len(regs), "acierto": acc, "ic": (lo, hi)}


def _id_nota(item_id: str) -> str:
    return item_id.split(":", 2)[2]  # "d1:T1:tema:13" -> "tema:13"


def premisa_c(regs_c_t1: list[dict], recuperadas: dict | None, n_boot: int = N_BOOTSTRAP) -> dict:
    """En T1: % de preguntas donde la nota correcta está entre las recuperadas y acierto según eso."""
    trajo, no_trajo = [], []
    for r in regs_c_t1:
        if "recuperadas" in r:
            rec = r["recuperadas"]
        elif recuperadas is not None and r["item_id"] in recuperadas:
            rec = recuperadas[r["item_id"]]
        else:
            raise ValueError(f"no hay notas recuperadas para {r['item_id']}")
        (trajo if _id_nota(r["item_id"]) in rec else no_trajo).append(r)
    n = len(regs_c_t1)
    marca = Medida(np.array([1.0] * len(trajo) + [0.0] * len(no_trajo)),
                   np.array([r["persona"] for r in trajo + no_trajo]))
    _, lo, hi = ic_bootstrap(marca, n_boot)
    return {"n": n, "pct_trajo": len(trajo) / n, "ic_pct_trajo": (lo, hi),
            "trajo": _resumen(trajo, n_boot), "no_trajo": _resumen(no_trajo, n_boot)}


def premisa_por_brazo(t1_por_brazo: dict[str, list[dict]], regs_c_t1: list[dict], n_boot: int = N_BOOTSTRAP) -> dict:
    """(b) ampliado: acierto en T1 de cada brazo según C trajo o no la nota correcta en esa misma pregunta."""
    trajo = {r["item_id"]: _id_nota(r["item_id"]) in r["recuperadas"] for r in regs_c_t1}
    return {b: {"trajo": _resumen([r for r in regs if trajo[r["item_id"]]], n_boot),
                "no_trajo": _resumen([r for r in regs if not trajo[r["item_id"]]], n_boot)}
            for b, regs in t1_por_brazo.items()}


def complementariedad(regs_a: list[dict], regs_b: list[dict]) -> dict:
    """(e) Aciertos cruzados de dos brazos (a = E, b = C) en las mismas preguntas: conteos, total y por persona."""
    if [r["item_id"] for r in regs_a] != [r["item_id"] for r in regs_b]:
        raise ValueError("los dos brazos no tienen las mismas preguntas")

    def cruce(pares):
        c = Counter((bool(x["acierto"]), bool(y["acierto"])) for x, y in pares)
        n = len(pares)
        return {"n": n, "ambos": c[True, True], "solo_a": c[True, False], "solo_b": c[False, True],
                "ninguno": c[False, False], "al_menos_uno": (n - c[False, False]) / n}

    pares = list(zip(regs_a, regs_b))
    personas = sorted({x["persona"] for x, _ in pares})
    return {"total": cruce(pares), "por_persona": {p: cruce([q for q in pares if q[0]["persona"] == p]) for p in personas}}


def fuga_t1(regs_por_brazo: dict[str, list[dict]], n_boot: int = N_BOOTSTRAP) -> dict:
    a = {r["item_id"]: r["acierto"] for r in regs_por_brazo["A"]}
    out = {}
    for brazo, regs in regs_por_brazo.items():
        if brazo == "A":
            continue
        out[brazo] = {"A_acierta": _resumen([r for r in regs if a[r["item_id"]]], n_boot),
                      "A_falla": _resumen([r for r in regs if not a[r["item_id"]]], n_boot)}
    return out


def sesgo_letra(regs_por_brazo: dict[str, list[dict]]) -> dict:
    primero = next(iter(regs_por_brazo.values()))
    correcta = Counter(LETRAS[r["correcta"]] for r in primero)
    elegida, pct = {}, {}
    for brazo, regs in regs_por_brazo.items():
        c = Counter(LETRAS[r["elegido"]] for r in regs)
        elegida[brazo] = {l: c.get(l, 0) for l in LETRAS}
        pct[brazo] = {l: 100 * c.get(l, 0) / len(regs) for l in LETRAS}
    return {"correcta": {l: correcta.get(l, 0) for l in LETRAS}, "elegida": elegida, "porcentaje_elegida": pct}


def analisis_completo(t1: dict[str, list[dict]], t2: dict[str, list[dict]], recuperadas_c: dict | None,
                      n_boot: int = N_BOOTSTRAP) -> dict:
    """`t1`/`t2`: brazo -> registros ordenados por ítem. `recuperadas_c`: ver `premisa_c`."""
    out = {"t2": analisis_t2(t2, n_boot), "fuga": fuga_t1(t1, n_boot), "letra": sesgo_letra(t1)}
    out["premisa_c"] = premisa_c(t1["C"], recuperadas_c, n_boot) if "C" in t1 else None
    return out


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f} %"


def _celda(r: dict) -> str:
    return f"{r['n']} | {_pct(r['acierto'])} | " + ("-" if r["ic"] is None else f"[{_pct(r['ic'][0])}, {_pct(r['ic'][1])}]")


def a_markdown(a: dict, titulo: str = "Análisis secundarios (no deciden el veredicto)") -> str:
    L = [f"## {titulo}", "", "### (a) T2 sin sesgo: AUC del margen logp(sí) − logp(no), guardados contra nunca guardados", "",
         "| Brazo | AUC | IC 95 % | «sí» si la nota existe | «sí» si nunca se guardó | n guardadas / nunca |", "|---|---|---|---|---|---|"]
    for b, x in a["t2"].items():
        L.append(f"| {b} | {x['auc']:.3f} | [{x['ic'][0]:.3f}, {x['ic'][1]:.3f}] | {_pct(x['si_guardada'])} | "
                 f"{_pct(x['si_no_guardada'])} | {x['n_guardada']} / {x['n_no_guardada']} |")
    L += ["", "> C2 tiene dos condiciones (enmienda del 29 nov: exactitud de E en T2 ≥ C − 5 puntos y AUC de E ≥ AUC de C − 0,05). Un brazo que dice «sí» casi siempre queda cerca "
          "del 50 % de exactitud en T2 aunque su AUC sea alto; por eso la exactitud sola es fácil de cumplir cuando C está casi en el azar y la segunda condición mira el AUC.", ""]
    p = a.get("premisa_c")
    if p:
        L += ["### (b) Premisa de la apuesta: ¿la nota correcta está entre las recuperadas por C? (T1)", "",
              f"- La nota correcta estaba entre las recuperadas en el **{_pct(p['pct_trajo'])}** de {p['n']} preguntas "
              f"(IC [{_pct(p['ic_pct_trajo'][0])}, {_pct(p['ic_pct_trajo'][1])}]).", "",
              "| C | n | Acierto | IC 95 % |", "|---|---|---|---|",
              f"| la trajo | {_celda(p['trajo'])} |", f"| no la trajo | {_celda(p['no_trajo'])} |", ""]
    L += ["### (c) Fuga de T1: acierto según A acierte o falle", "", "| Brazo | A acierta: n | acierto | IC 95 % | A falla: n | acierto | IC 95 % |", "|---|---|---|---|---|---|---|"]
    for b, x in a["fuga"].items():
        L.append(f"| {b} | {_celda(x['A_acierta'])} | {_celda(x['A_falla'])} |")
    s = a["letra"]
    L += ["", "### (d) Sesgo de letra en T1 (la posición de la correcta sí se barajó, balanceada: n/4 por letra y persona)", "",
          "| | A | B | C | D |", "|---|---|---|---|---|",
          "| letra correcta (n) | " + " | ".join(str(s["correcta"][l]) for l in ("A", "B", "C", "D")) + " |"]
    for b, pc in s["porcentaje_elegida"].items():
        L.append(f"| elegida por {b} | " + " | ".join(f"{pc[l]:.1f} %" for l in ("A", "B", "C", "D")) + " |")
    return "\n".join(L) + "\n"
