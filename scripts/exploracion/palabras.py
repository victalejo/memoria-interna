"""Selector sin modelo: palabras de contenido compartidas, pesadas por lo raras que son en la memoria. Y su suma con otro selector.

La fórmula y los pesos se fijaron en BITACORA.md antes de medir.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

import entrenamiento2_datos as e2

BASE, PESO, CUANTAS = 10, 0.25, 10


def contenido(texto: str) -> set[str]:
    """Las palabras con que se definió «literal»: sin las vacías y sin contar el plural."""
    return e2.mismas_palabras(texto, texto)


def puntajes(pregunta: str, notas: Sequence[set[str]]) -> list[float]:
    """Por nota, la suma de ln(N / notas que la llevan) de cada palabra que comparte con la pregunta. `notas`: las palabras de cada nota de la memoria."""
    en_cuantas, suyas = Counter(w for n in notas for w in n), contenido(pregunta)
    return [math.fsum(math.log(len(notas) / en_cuantas[w]) for w in sorted(suyas & n)) for n in notas]


def lista(x: Sequence[float]) -> dict[int, int]:
    """Nota -> puesto, de las que comparten algo y quedan entre las 10 primeras. Las empatadas reciben todas el puesto de la última de ellas."""
    out = {k: sum(o >= v for o in x) for k, v in enumerate(x) if v > 0}
    return {k: p for k, p in out.items() if p <= CUANTAS}


def sumar(diez: Sequence[int], por_palabras: Mapping[int, int], total: int) -> list[float]:
    """Puntaje de cada nota: 1/(10+puesto) en el selector y 0,25/(10+puesto) en palabras; 0 si no está en ninguna lista."""
    x = [0.0] * total
    for p, k in enumerate(diez[:CUANTAS], 1):
        x[k] += 1 / (BASE + p)
    for k, p in por_palabras.items():
        x[k] += PESO / (BASE + p)
    return [round(v, 12) for v in x]  # para que dos sumas iguales empaten aunque se redondeen distinto
