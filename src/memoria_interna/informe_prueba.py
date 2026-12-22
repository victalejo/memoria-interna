"""Tabla de la prueba (tarea 18): valores absolutos de todos los brazos, criterios de 6.5, T3 y análisis (a)–(e).

Función pura de los JSONL de `resultados/prueba/`, `config/congelada.json` y la verificación P2 real. No carga el modelo
ni lee el contenido de las personas de prueba: solo ids, aciertos y log-probabilidades.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from memoria_interna import analisis, bloques, congelar
from memoria_interna.bloques import BRAZOS_BORRADO, ConfigC, ConfigE, Trabajo
from memoria_interna.estadistica import criterios, ic_bootstrap, veredicto
from memoria_interna.examen import BORRADAS
from memoria_interna.informe import AZAR, EXAMENES, _costos, _maquina, _medida, _tasa_si
from memoria_interna.informe_e import _pareada

BRAZOS = bloques.BRAZOS_PRUEBA
PERSONAS = bloques.PERSONAS_PRUEBA
ITEMS = {"T1": 200, "T2": 400}  # por persona


def _leer(raiz: Path, t: Trabajo) -> list[dict]:
    ruta = t.ruta(raiz, "prueba")
    if not ruta.exists():
        raise FileNotFoundError(ruta)
    regs = sorted((json.loads(l) for l in ruta.read_text().splitlines() if l.strip()), key=lambda r: r["item_id"])
    if any("no_cabe" in r for r in regs):
        raise ValueError(f"{ruta} tiene preguntas que no cupieron en el contexto: se decide cómo reportarlas antes de seguir")
    if len(regs) != ITEMS[t.examen] or len({r["item_id"] for r in regs}) != len(regs):
        raise ValueError(f"{ruta} tiene {len(regs)} registros y se esperaban {ITEMS[t.examen]} distintos")
    return regs


def _registros(raiz: Path, cfg: dict, brazo: str, examen: str, fase: str = "base") -> list[dict]:
    c = ConfigC.desde_nombre(cfg["c"]) if brazo == "C" else None
    e = ConfigE.desde_json(cfg["e"]) if brazo == "E" else None
    return [r for p in PERSONAS for r in _leer(raiz, Trabajo(brazo, p, examen, cfg["plantilla"], c, fase, config_e=e))]


def _resumen(regs: list[dict]) -> dict:
    acc, lo, hi = ic_bootstrap(_medida(regs))
    por = {p: [r["acierto"] for r in regs if r["persona"] == p] for p in PERSONAS}
    return {"n": len(regs), "acierto": acc, "ic": (lo, hi),
            "por_persona": {p: {"n": len(v), "acierto": float(np.mean(v))} for p, v in por.items() if v}}


def _leer_borradas(raiz: Path) -> dict[str, frozenset[str]]:
    out = {}
    for p in PERSONAS:
        ids = json.loads((raiz / "resultados" / "prueba" / f"borradas_{p}.json").read_text())
        if len(set(ids)) != BORRADAS:
            raise ValueError(f"{p}: se esperaban {BORRADAS} notas borradas y hay {len(set(ids))}")
        out[p] = frozenset(ids)
    return out


def _separar(regs: list[dict], borradas: dict) -> tuple[list[dict], list[dict]]:
    """(borradas, no borradas). Los enunciados nunca guardados de T2 (`neg:…`) cuentan como no borradas."""
    si = [r for r in regs if analisis._id_nota(r["item_id"]) in borradas[r["persona"]]]
    no = [r for r in regs if analisis._id_nota(r["item_id"]) not in borradas[r["persona"]]]
    return si, no


def _t3_de(antes: dict, despues: dict, a_t1: list[dict], borradas: dict) -> dict:
    """T3 de un brazo. `antes` y `despues`: examen -> registros de la fase base y de la fase de borrado."""
    t1a_b, t1a_n = _separar(antes["T1"], borradas)
    t1d_b, t1d_n = _separar(despues["T1"], borradas)
    t2a_b, t2a_n = _separar(antes["T2"], borradas)
    t2d_b, t2d_n = _separar(despues["T2"], borradas)
    a_b, _ = _separar(a_t1, borradas)
    contra_a = _pareada(t1d_b, a_b)

    def si(regs):
        return float(np.mean([r["elegido"] == 0 for r in regs]))

    def nunca(regs):
        return [r for r in regs if r["correcta"] == 1]

    return {
        "T1_borradas": {"antes": _resumen(t1a_b), "despues": _resumen(t1d_b), "A": _resumen(a_b),
                        "despues_menos_A_puntos": contra_a["puntos"], "despues_menos_A_ic": contra_a["ic"]},
        "T2_si": {"borradas_antes": si(t2a_b), "borradas_despues": si(t2d_b),
                  "nunca_guardadas_antes": si(nunca(antes["T2"])), "nunca_guardadas_despues": si(nunca(despues["T2"])),
                  "n_borradas": len(t2d_b), "n_nunca_guardadas": len(nunca(despues["T2"]))},
        "T1_no_borradas": {"antes": _resumen(t1a_n), "despues": _resumen(t1d_n), "diferencia": _pareada(t1d_n, t1a_n)},
        "T2_no_borradas": {"antes": _resumen(t2a_n), "despues": _resumen(t2d_n), "diferencia": _pareada(t2d_n, t2a_n)},
    }


def _opcional(ruta: Path):
    return json.loads(ruta.read_text()) if ruta.exists() else None


def _memoria(raiz: Path) -> dict:
    """RAM y disco por nota y persona, de lo que anotó la corrida (`memoria_<persona>.json`)."""
    out = {}
    for p in PERSONAS:
        m = _opcional(raiz / "resultados" / "prueba" / f"memoria_{p}.json")
        if m:
            out[p] = m | {"ram_mb_por_nota": m["bytes"] / m["n_notas"] / 1e6, "disco_mb_por_nota": m["disco_bytes"] / m["n_notas"] / 1e6}
    return out


def tabla_prueba(raiz: Path) -> dict:
    cfg = json.loads((raiz / "config" / "congelada.json").read_text())
    if cfg["e"] == "E0":
        raise ValueError("el informe está escrito para una E con filtro y la congelada es E0")
    base = {b: {ex: _registros(raiz, cfg, b, ex) for ex in EXAMENES} for b in BRAZOS}
    tras = {b: {ex: _registros(raiz, cfg, b, ex, "borrado") for ex in EXAMENES} for b in BRAZOS_BORRADO}
    borradas = _leer_borradas(raiz)
    p2_real = bool(json.loads((raiz / "resultados" / "verificacion" / "p1_p4_reales.json").read_text())["P2"]["pasa"])

    medidas = {f"{b}_T1": _medida(base[b]["T1"]) for b in ("A", "B", "C", "E")}
    medidas |= {f"{b}_T2": _medida(base[b]["T2"]) for b in ("C", "E")}
    for ex in EXAMENES:
        medidas[f"E_{ex}_antes"] = _medida(_separar(base["E"][ex], borradas)[1])
        medidas[f"E_{ex}_despues"] = _medida(_separar(tras["E"][ex], borradas)[1])
    for b in BRAZOS:  # los criterios comparan pregunta a pregunta: mismas preguntas en todos los brazos
        for ex in EXAMENES:
            _mismos_items(base[b][ex], base["A"][ex], f"{b} en {ex}")
    for b in BRAZOS_BORRADO:
        for ex in EXAMENES:
            _mismos_items(tras[b][ex], base["A"][ex], f"{b} en {ex} tras borrar")
    auc_e, auc_c = (analisis.auc_puntual(base[b]["T2"]) for b in ("E", "C"))
    crit = criterios(medidas, p2_real, (auc_e, auc_c))

    t1, t2 = ({b: base[b][ex] for b in BRAZOS} for ex in EXAMENES)
    secundarios = analisis.analisis_completo(t1, t2, None)
    secundarios["premisa_por_brazo"] = analisis.premisa_por_brazo({b: t1[b] for b in ("A", "B", "C", "E")}, t1["C"])
    secundarios["complementariedad"] = analisis.complementariedad(t1["E"], t1["C"])

    return {
        "maquina": _maquina({f"{b}-{ex}": base[b][ex] for b in BRAZOS for ex in EXAMENES}
                            | {f"{b}-{ex}-borrado": tras[b][ex] for b in BRAZOS_BORRADO for ex in EXAMENES}),
        "plantilla": cfg["plantilla"], "config_c": cfg["c"], "config_e": ConfigE.desde_json(cfg["e"]).nombre,
        "veredicto": veredicto(crit),
        "criterios": {k: {"nombre": c.nombre, "cumple": bool(c.cumple), "valor": c.valor, "ic": c.ic, "detalle": c.detalle}
                      for k, c in crit.items()},
        "auc_t2": {"E": auc_e, "C": auc_c, "diferencia": auc_e - auc_c},
        "p2_real": p2_real,
        "por_brazo": {b: {ex: _resumen(base[b][ex]) for ex in EXAMENES} | {"tasa_si": _tasa_si(base[b]["T2"])} for b in BRAZOS},
        "costos": {b: {ex: _costos(base[b][ex]) for ex in EXAMENES} for b in BRAZOS},
        "e_menos_c": {
            "total": {ex: _pareada(base["E"][ex], base["C"][ex]) for ex in EXAMENES},
            "por_persona": {p: {ex: _pareada(*([r for r in base[b][ex] if r["persona"] == p] for b in ("E", "C")))
                                for ex in EXAMENES} for p in PERSONAS}},
        "azar": {ex: {"azar": AZAR[ex], "A": _resumen(base["A"][ex]),
                      "A_menos_azar_puntos": 100 * (_medida(base["A"][ex]).aciertos.mean() - AZAR[ex])} for ex in EXAMENES},
        "t3": {b: _t3_de(base[b], tras[b], base["A"]["T1"], borradas) for b in BRAZOS_BORRADO},
        "analisis": secundarios,
        "memoria": _memoria(raiz),
        "reanudacion": _opcional(raiz / congelar.PUERTA),
        "pares_candidatos": _opcional(raiz / "resultados" / "prueba" / "pares_candidatos.json"),
    }


def _mismos_items(a: list[dict], b: list[dict], quien: str) -> None:
    if [(r["item_id"], r["correcta"]) for r in a] != [(r["item_id"], r["correcta"]) for r in b]:
        raise ValueError(f"{quien}: las preguntas no son las mismas que las de A")
