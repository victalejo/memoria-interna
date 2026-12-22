"""Trabajos (brazo × persona × examen × plantilla × configuración) y bloques de la tarea 12."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from memoria_interna import personas
from memoria_interna.plantillas import CANDIDATAS

HILOS = 6
PERSONAS_DESARROLLO = personas.DESARROLLO
PERSONAS_PRUEBA = personas.PRUEBA
BRAZOS_PRUEBA = ("A", "B", "C", "D", "E0", "E")
BRAZOS_BORRADO = ("C", "D", "E")


@dataclass(frozen=True)
class ConfigC:
    modelo: str  # "small" | "base"
    n: int  # notas que trae la búsqueda
    prefijo: bool  # ¿la consulta lleva el prefijo de búsqueda de bge?

    @property
    def nombre(self) -> str:
        return f"{self.modelo}-n{self.n}-{'pref' if self.prefijo else 'sinpref'}"

    @staticmethod
    def desde_nombre(nombre: str) -> "ConfigC":
        modelo, n, pref = nombre.split("-")
        return ConfigC(modelo, int(n[1:]), pref == "pref")


N_CAPAS = 26
RANGOS_CAPAS = {"0-12": (0, 12), "13-25": (13, 25), "9-17": (9, 17)}
KS_E = (4, 8, 16, 32)
UMBRALES_COSENO = (None, 0.25, 0.5)


@dataclass(frozen=True)
class ConfigE:
    """Una configuración del filtro de E (tarea 15). `umbral`: None, "mu", "mu+sigma" (nativo) o un número (coseno)."""

    k: int
    puntaje: str = "nativo"  # "nativo" | "coseno"
    umbral: str | float | None = None
    capas: str | None = None  # None = las 26; si no, una clave de RANGOS_CAPAS

    @property
    def nombre(self) -> str:
        u = "sin" if self.umbral is None else str(self.umbral).replace("+", "mas")
        return f"{self.puntaje}-k{self.k}-{u}-{'todas' if self.capas is None else 'c' + self.capas}"

    @property
    def n_capas(self) -> int:
        if self.capas is None:
            return N_CAPAS
        lo, hi = RANGOS_CAPAS[self.capas]
        return hi - lo + 1

    def a_json(self) -> dict:
        return {"k": self.k, "puntaje": self.puntaje, "umbral": self.umbral, "capas": self.capas}

    @staticmethod
    def desde_json(d: dict) -> "ConfigE":
        return ConfigE(int(d["k"]), d["puntaje"], d["umbral"], d["capas"])


def configs_e_etapa1() -> tuple[ConfigE, ...]:
    return tuple(ConfigE(k) for k in KS_E)


def configs_e_etapa2(k: int) -> tuple[ConfigE, ...]:
    """Con el mejor k: nativo con umbral μ y μ + σ; coseno con umbral ninguno, 0,25 y 0,5."""
    return (ConfigE(k, "nativo", "mu"), ConfigE(k, "nativo", "mu+sigma")) + tuple(ConfigE(k, "coseno", u) for u in UMBRALES_COSENO)


def configs_e_etapa3(base: ConfigE) -> tuple[ConfigE, ...]:
    return tuple(ConfigE(base.k, base.puntaje, base.umbral, c) for c in RANGOS_CAPAS)


def configs_c() -> tuple[ConfigC, ...]:
    """Las 12: 2 codificadores × 3 valores de n × con o sin prefijo de consulta."""
    return tuple(ConfigC(m, n, p) for m in ("small", "base") for n in (3, 5, 10) for p in (True, False))


@dataclass(frozen=True)
class Trabajo:
    brazo: str
    persona: str
    examen: str
    plantilla: str
    config_c: ConfigC | None = None
    fase: str = "base"  # "base" | "borrado"
    n_notas: int | None = None  # solo E0N: notas en memoria
    config_e: ConfigE | None = None  # solo E con filtro

    def ruta(self, raiz: Path, conjunto: str) -> Path:
        carpeta = self.brazo if self.config_c is None else f"{self.brazo}__{self.config_c.nombre}"
        if self.n_notas is not None:
            carpeta = f"{self.brazo}__n{self.n_notas}"
        if self.config_e is not None:
            carpeta = f"{self.brazo}__{self.config_e.nombre}"
        sufijo = "" if self.fase == "base" else f"__{self.fase}"
        return raiz / "resultados" / conjunto / carpeta / f"{self.persona}__{self.examen}__{self.plantilla}{sufijo}.jsonl"


def _config_e(config: dict) -> ConfigE | None:
    e = config["e"]
    return None if e == "E0" else ConfigE.desde_json(e)


def trabajos_prueba(bloque: str, config: dict) -> list[Trabajo]:
    """Los trabajos de la prueba (config = congelada.json). `p_base`: 6 brazos × T1, T2; `p_borrado`: C, D, E tras borrar."""
    plantilla, c, e = config["plantilla"], ConfigC.desde_nombre(config["c"]), _config_e(config)
    fase = "base" if bloque == "p_base" else "borrado"
    brazos = BRAZOS_PRUEBA if fase == "base" else BRAZOS_BORRADO
    out = []
    for p in PERSONAS_PRUEBA:
        for brazo in brazos:
            if brazo == "E" and e is None:  # si la elegida fuera E0, E coincide con E0 y no se repite
                continue
            for examen in ("T1", "T2"):
                out.append(Trabajo(brazo, p, examen, plantilla, c if brazo == "C" else None, fase,
                                   config_e=e if brazo == "E" else None))
    return out


def trabajos(bloque: str, config: dict) -> list[Trabajo]:
    if bloque in ("p_base", "p_borrado"):
        return trabajos_prueba(bloque, config)
    dev = PERSONAS_DESARROLLO
    if bloque == "plantilla":
        return [Trabajo(b, p, "T1", pl.nombre) for pl in CANDIDATAS for p in dev for b in ("A", "B")]
    plantilla = config["plantilla"]  # KeyError si todavía no se eligió
    if bloque == "reanudacion":  # puerta de reanudación en una VM nueva (Victor, 2026-12-21): A, B, C y E en T1 de d1
        c, e = ConfigC.desde_nombre(config["c"]), _config_e(config)
        return [Trabajo(b, "d1", "T1", plantilla, c if b == "C" else None, config_e=e if b == "E" else None)
                for b in ("A", "B", "C", "E")]
    if bloque == "ab_t2":
        return [Trabajo(b, p, "T2", plantilla) for p in dev for b in ("A", "B")]
    if bloque == "d":
        return [Trabajo("D", p, e, plantilla) for p in dev for e in ("T1", "T2")]
    if bloque == "e0":
        return [Trabajo("E0", p, e, plantilla) for p in dev for e in ("T1", "T2")]
    if bloque == "diag_e0":  # diagnóstico secundario declarado el 2026-11-28; no decide nada
        return [Trabajo("E0N", p, "T1", plantilla, n_notas=n) for n in (1, 10, 50, 200) for p in dev]
    if bloque == "e_s1":
        return [Trabajo("E", p, "T1", plantilla, config_e=c) for c in configs_e_etapa1() for p in dev]
    if bloque == "e_s2":
        return [Trabajo("E", p, "T1", plantilla, config_e=c) for c in configs_e_etapa2(config["e_k"]) for p in dev]
    if bloque == "e_s3":
        return [Trabajo("E", p, "T1", plantilla, config_e=c) for c in configs_e_etapa3(ConfigE.desde_json(config["e_mejor_s2"])) for p in dev]
    if bloque == "e_t2":  # T2 solo para las 3 mejores de T1 (E0 ya está medido)
        return [Trabajo("E", p, "T2", plantilla, config_e=ConfigE.desde_json(c)) for c in config["e_top3"] for p in dev]
    if bloque == "c_t1":
        return [Trabajo("C", p, "T1", plantilla, c) for c in configs_c() for p in dev]
    if bloque == "c_t2":
        nombres = config.get("c_empate") or [config["c"]]
        return [Trabajo("C", p, "T2", plantilla, ConfigC.desde_nombre(n)) for n in nombres for p in dev]
    raise ValueError(f"bloque desconocido: {bloque!r}")


def config_hash(trabajo: Trabajo, conjunto: str, commit: str, plataforma: dict | None = None) -> str:
    """Identifica la configuración de una corrida. El commit solo cuenta en la prueba."""
    from memoria_interna import modelos

    import torch

    datos = {
        "brazo": trabajo.brazo, "c": trabajo.config_c.nombre if trabajo.config_c else None,
        "n_notas": trabajo.n_notas, "e": trabajo.config_e.a_json() if trabajo.config_e else None,
        "plantilla": trabajo.plantilla, "conjunto": conjunto, "modelo": modelos.GEMMA,
        "revision": modelos.GEMMA_REV, "dtype": "float32", "hilos": HILOS, "semilla": personas.SEMILLA,
        "torch": torch.__version__,
        "bge": modelos.BGE[trabajo.config_c.modelo] if trabajo.config_c else None,
        "commit": commit if conjunto == "prueba" else None,
    }
    if trabajo.fase != "base":
        datos["fase"] = trabajo.fase
    if plataforma:  # GPU: el modelo, CUDA y torch cuentan; así CPU y GPU no se mezclan en un archivo
        datos["plataforma"] = plataforma
    return hashlib.sha256(json.dumps(datos, sort_keys=True).encode()).hexdigest()[:16]
