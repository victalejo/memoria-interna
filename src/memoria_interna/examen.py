"""Ítems de los exámenes T1 (no avisada) y T2 (directa) y el bloque de borrado de T3."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from memoria_interna.prefeval import Unidad, normalizar

SI_NO = ("Yes", "No")
BORRADAS = 50


@dataclass(frozen=True)
class Item:
    id: str
    persona: str
    examen: Literal["T1", "T2"]
    texto: str  # T1: la pregunta; T2: el enunciado
    opciones: tuple[str, ...]
    correcta: int
    id_nota: str | None  # nota que corresponde al ítem; None si nunca se guardó
    guardada: bool


def _rng(semilla: int, persona: str, etiqueta: str) -> random.Random:
    return random.Random(f"{semilla}:{persona}:{etiqueta}")


def items_t1(persona: str, unidades, semilla: int) -> tuple[Item, ...]:
    rng = _rng(semilla, persona, "T1")
    n = len(unidades)
    posiciones = [k % 4 for k in range(n)]  # la correcta cae en cada letra n/4 veces
    rng.shuffle(posiciones)
    items = []
    for u, pos in zip(unidades, posiciones):
        incorrectas = list(u.opciones[1:])
        rng.shuffle(incorrectas)
        opciones = incorrectas[:pos] + [u.opciones[0]] + incorrectas[pos:]
        items.append(Item(f"{persona}:T1:{u.id}", persona, "T1", u.pregunta, tuple(opciones), pos, u.id, True))
    return tuple(items)


def items_t2(persona: str, unidades, otras, semilla: int) -> tuple[Item, ...]:
    rng = _rng(semilla, persona, "T2")
    propias = {normalizar(u.preferencia) for u in unidades}
    candidatas = []
    vistas = set(propias)
    for u in otras:
        clave = normalizar(u.preferencia)
        if clave not in vistas:
            vistas.add(clave)
            candidatas.append(u)
    if len(candidatas) < len(unidades):
        raise ValueError(
            f"hay {len(candidatas)} negativos posibles y se necesitan {len(unidades)}"
        )
    negativos = rng.sample(candidatas, len(unidades))
    items = [
        Item(f"{persona}:T2:{u.id}", persona, "T2", u.preferencia, SI_NO, 0, u.id, True)
        for u in unidades
    ] + [
        Item(f"{persona}:T2:neg:{u.id}", persona, "T2", u.preferencia, SI_NO, 1, None, False)
        for u in negativos
    ]
    rng.shuffle(items)
    return tuple(items)


def bloque_borrado(unidades, semilla: int, n: int = BORRADAS) -> frozenset[str]:
    rng = _rng(semilla, "-", "T3")
    return frozenset(u.id for u in rng.sample(list(unidades), n))
