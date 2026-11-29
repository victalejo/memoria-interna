"""Ajuste del filtro E en desarrollo (tarea 15): etapas, 3 mejores por T1 y selección final.

Las reglas están en BITACORA.md (2026-11-29, fea2e15): las etapas se deciden con T1; T2 se mide solo para las 3 mejores y E0.
"""

from __future__ import annotations

import json
from pathlib import Path

from memoria_interna import analisis, bloques, seleccion
from memoria_interna.bloques import ConfigE, Trabajo

PERSONAS = bloques.PERSONAS_DESARROLLO
N_T1, N_T2 = 400, 800


def _regs(raiz: Path, t: Trabajo) -> list[dict]:
    ruta = t.ruta(raiz, "desarrollo")
    return [json.loads(l) for l in ruta.read_text().splitlines() if l.strip()]


def registros_e(raiz: Path, plantilla: str, c: ConfigE, examen: str) -> list[dict]:
    regs = [r for p in PERSONAS for r in _regs(raiz, Trabajo("E", p, examen, plantilla, config_e=c))]
    esperado = N_T1 if examen == "T1" else N_T2
    if len(regs) != esperado:
        raise RuntimeError(f"E {c.nombre} en {examen} tiene {len(regs)} registros y se esperaban {esperado}")
    return regs


def registros_brazo(raiz: Path, plantilla: str, brazo: str, examen: str, config_c=None) -> list[dict]:
    regs = [r for p in PERSONAS for r in _regs(raiz, Trabajo(brazo, p, examen, plantilla, config_c))]
    esperado = N_T1 if examen == "T1" else N_T2
    if len(regs) != esperado:
        raise RuntimeError(f"{brazo} en {examen} tiene {len(regs)} registros y se esperaban {esperado}")
    return regs


def exactitud(regs: list[dict]) -> float:
    return sum(1 for r in regs if r["acierto"]) / len(regs)


def _fila(c: ConfigE, etapa: str, t1: float) -> dict:
    return {"nombre": c.nombre, "config": c.a_json(), "etapa": etapa, "n_capas": c.n_capas, "t1": t1}


def _mejor(pool: list[tuple[ConfigE, float]]) -> ConfigE:
    return seleccion.mejor_de_etapa([(c, c.k, c.n_capas, t1) for c, t1 in pool])


def leer_ajuste(raiz: Path) -> dict:
    ruta = raiz / "resultados" / "desarrollo" / "ajuste_e.json"
    return json.loads(ruta.read_text()) if ruta.exists() else {"filas": []}


def guardar_ajuste(raiz: Path, ajuste: dict) -> None:
    ruta = raiz / "resultados" / "desarrollo" / "ajuste_e.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(ajuste, indent=1, default=list))


def _t1(raiz: Path, plantilla: str, c: ConfigE) -> float:
    return exactitud(registros_e(raiz, plantilla, c, "T1"))


def aplicar_etapa(que: str, raiz: Path, cfg: dict) -> dict:
    """Decide una etapa con T1 y devuelve los cambios para `config/desarrollo.json`. Escribe `ajuste_e.json`."""
    plantilla = cfg["plantilla"]
    ajuste = leer_ajuste(raiz)
    filas = {f["nombre"]: f for f in ajuste["filas"]}

    def registrar(configs, etapa):
        pool = []
        for c in configs:
            t1 = _t1(raiz, plantilla, c)
            filas[c.nombre] = _fila(c, etapa, t1)
            pool.append((c, t1))
        return pool

    if que == "e_s1":
        pool = registrar(bloques.configs_e_etapa1(), "1")
        mejor = _mejor(pool)
        cambios = {"e_k": mejor.k, "e_mejor_s1": mejor.a_json()}
    elif que == "e_s2":
        previa = ConfigE.desde_json(cfg["e_mejor_s1"])
        pool = [(previa, filas[previa.nombre]["t1"])] + registrar(bloques.configs_e_etapa2(cfg["e_k"]), "2")
        mejor = _mejor(pool)
        cambios = {"e_mejor_s2": mejor.a_json()}
    elif que == "e_s3":
        previa = ConfigE.desde_json(cfg["e_mejor_s2"])
        pool = [(previa, filas[previa.nombre]["t1"])] + registrar(bloques.configs_e_etapa3(previa), "3")
        mejor = _mejor(pool)
        todas = [(ConfigE.desde_json(f["config"]), f["t1"]) for f in filas.values()]
        top3 = []
        for _ in range(min(3, len(todas))):
            ganadora = _mejor(todas)
            top3.append(ganadora)
            todas = [(c, t) for c, t in todas if c != ganadora]
        cambios = {"e_mejor_s3": mejor.a_json(), "e_top3": [c.a_json() for c in top3]}
        ajuste["top3"] = [c.nombre for c in top3]
    else:
        raise ValueError(f"etapa desconocida: {que!r}")
    ajuste["filas"] = list(filas.values())
    ajuste[f"mejor_{que}"] = mejor.nombre
    guardar_ajuste(raiz, ajuste)
    return cambios


def candidatas_t2(raiz: Path, cfg: dict) -> tuple[list[seleccion.CandidataE], dict]:
    """Las 3 mejores por T1 y E0, con T2 y AUC; y la referencia de C (la elegida) en T2."""
    plantilla = cfg["plantilla"]
    cands = []
    for d in cfg["e_top3"]:
        c = ConfigE.desde_json(d)
        t2 = registros_e(raiz, plantilla, c, "T2")
        cands.append(seleccion.CandidataE(c.nombre, c.k, c.n_capas, _t1(raiz, plantilla, c), exactitud(t2), analisis.auc_puntual(t2)))
    e0_t1, e0_t2 = registros_brazo(raiz, plantilla, "E0", "T1"), registros_brazo(raiz, plantilla, "E0", "T2")
    cands.append(seleccion.CandidataE("E0", None, bloques.N_CAPAS, exactitud(e0_t1), exactitud(e0_t2), analisis.auc_puntual(e0_t2)))
    c = bloques.ConfigC.desde_nombre(cfg["c"])
    c_t2 = registros_brazo(raiz, plantilla, "C", "T2", c)
    return cands, {"t2": exactitud(c_t2), "auc": analisis.auc_puntual(c_t2), "nombre": cfg["c"]}


def elegir_final(raiz: Path, cfg: dict) -> dict:
    cands, c = candidatas_t2(raiz, cfg)
    elegida, traza = seleccion.elegir_e(cands, c["t2"], c["auc"])
    traza["referencia_c"] |= {"nombre": c["nombre"]}
    ajuste = leer_ajuste(raiz)
    ajuste["seleccion"] = traza
    guardar_ajuste(raiz, ajuste)
    if elegida.nombre == "E0":
        return {"e": "E0", "e_traza_ganadora": traza["ganadora"]}
    top = {ConfigE.desde_json(d).nombre: d for d in cfg["e_top3"]}
    return {"e": top[elegida.nombre], "e_traza_ganadora": traza["ganadora"]}
