"""Diagnóstico de lectura: preguntas nuevas, comparación con las del examen de pares, sorteo y memorias reducidas.

Reutiliza las reglas, la copia ciega y las personas espejo de `pares_examen`. Todo es determinista con `SEMILLA`.
"""

from __future__ import annotations

import random
from collections.abc import Collection, Mapping
from pathlib import Path

import pares_examen as pe
from memoria_interna.brazos import notas_del_diagnostico
from memoria_interna.prefeval import normalizar

CARPETA = Path(__file__).resolve().parent / "lectura"
CANDIDATAS, CIEGAS, CLAVE, RECHAZADOS = (CARPETA / f"{n}.json" for n in ("candidatas", "ciegas", "clave_ciegas", "rechazados"))
SEMILLA = 20261223
CANDIDATOS, PREGUNTAS_MIN = 180, 100
PARECIDO_MAX = 0.5  # palabras de contenido comunes / totales, entre una nota (o pregunta con sus opciones) nueva y una anterior


def comparte(p: Mapping) -> bool:
    """¿Alguna de las dos notas del par comparte palabras de contenido con la pregunta?"""
    return any(pe.compartidas(p[f"nota_{m}"], p["pregunta"]) for m in pe.MITADES)


def _parecido(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def repeticiones(datos: Mapping, anteriores: Mapping) -> dict:
    """Notas y preguntas que repiten alguna anterior (exactas o muy parecidas), temas comunes y el mayor parecido hallado."""
    def notas(d, relleno=False):
        return [p[f"nota_{m}"] for p in d["pares"] for m in pe.MITADES] + ([r["nota"] for r in d["relleno"]] if relleno else [])

    def con_opciones(d):
        return [" ".join((p["pregunta"], *p["opciones"])) for p in d["pares"]]

    raices = lambda t: frozenset(pe.palabras_de_contenido(t))  # noqa: E731
    fallos, mayor = [], {}
    for nombre, nuevas, viejas in (("nota", notas(datos), notas(anteriores, True)), ("pregunta con opciones", con_opciones(datos), con_opciones(anteriores))):
        previas = [(v, raices(v)) for v in viejas]
        maximos = [max(((_parecido(raices(n), r), n, v) for v, r in previas)) for n in nuevas]
        mayor[nombre] = max(maximos)
        fallos += [f"{nombre} parecida a una anterior ({s:.2f}): {n!r} / {v!r}" for s, n, v in maximos if s > PARECIDO_MAX]
    for nombre, f in (("nota", lambda d: notas(d, d is anteriores)), ("pregunta", lambda d: [p["pregunta"] for p in d["pares"]])):
        fallos += [f"{nombre} repetida: {t!r}" for t in f(datos) if normalizar(t) in {normalizar(v) for v in f(anteriores)}]
    if comunes := {p["tema"] for p in datos["pares"]} & {p["tema"] for p in anteriores["pares"]}:
        fallos.append(f"temas ya usados: {sorted(comunes)}")
    if {p["id"] for p in datos["pares"]} & {p["id"] for p in anteriores["pares"]}:
        fallos.append("ids ya usados")
    if datos["relleno"] != anteriores["relleno"]:
        fallos.append("el relleno no es el mismo del examen")
    return {"fallos": fallos, "mayor_parecido": mayor}


def comprobar(datos: Mapping, anteriores: Mapping) -> dict:
    """Las reglas del examen de pares más las de este diagnóstico."""
    r, rep = pe.comprobar(datos, CANDIDATOS), repeticiones(datos, anteriores)
    sin = sum(not comparte(p) for p in datos["pares"])
    r["generales"] += rep["fallos"]
    if 2 * sin < len(datos["pares"]):
        r["generales"].append(f"solo en {sin} pares ninguna nota comparte palabras con la pregunta: hace falta la mitad")
    return r | {"sin_palabras_comunes": sin, "mayor_parecido": rep["mayor_parecido"]}


def sortear(aprobados: Collection[str]) -> list[str]:
    """Los 160 pares que forman las memorias, al azar y antes de mirar a B."""
    if len(aprobados) < pe.ELEGIDOS:
        raise ValueError(f"quedan {len(aprobados)} pares aprobados y las memorias necesitan {pe.ELEGIDOS}")
    return sorted(random.Random(f"{SEMILLA}:sorteo").sample(sorted(aprobados), pe.ELEGIDOS))


def preguntas(sorteados: Collection[str], aciertos: Mapping[tuple[str, str], bool]) -> list[str] | None:
    """Los pares de los que B acierta las dos mitades; None si son menos de 100. Solo recibe aciertos de B."""
    if set(aciertos) != {(i, m) for i in sorteados for m in pe.MITADES}:
        raise ValueError("faltan o sobran respuestas de B en la selección")
    quedan = sorted(i for i in sorteados if all(aciertos[i, m] for m in pe.MITADES))
    return quedan if len(quedan) >= PREGUNTAS_MIN else None


def al_azar(id_par: str, ids: Collection[str], n: int) -> list[str]:
    """La nota exacta y n − 1 al azar. Depende solo del par: mismos ids en las dos personas, y los 10 están dentro de los 50."""
    return notas_del_diagnostico(id_par, list(ids), n, SEMILLA, id_par)
