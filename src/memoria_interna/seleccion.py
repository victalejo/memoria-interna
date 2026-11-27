"""Reglas de selección fijadas antes de correr nada (BITACORA.md, 27 nov 2026).

- Plantilla: la de mayor exactitud de B en T1 de desarrollo (d1 + d2); empate: la primera de CANDIDATAS.
- Configuración de C (12): mayor exactitud en T1 de desarrollo; empate exacto: mayor exactitud en T2
  entre las empatadas; empate otra vez: menor n, luego bge-small antes que bge-base, luego sin prefijo.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from memoria_interna.plantillas import CANDIDATAS


def _exactitud(registros: Sequence[dict]) -> float:
    return sum(1 for r in registros if r.get("acierto")) / len(registros)


def elegir_plantilla(resultados: Mapping[str, Sequence[dict]]) -> str:
    orden = [p.nombre for p in CANDIDATAS]
    return max(orden, key=lambda n: (_exactitud(resultados[n]), -orden.index(n)))


def _desempate(nombre: str) -> tuple[int, int, int]:
    modelo, n, pref = nombre.split("-")
    return int(n[1:]), 0 if modelo == "small" else 1, 0 if pref == "sinpref" else 1


def elegir_c(t1: Mapping[str, Sequence[dict]], t2: Mapping[str, Sequence[dict]] | None):
    """(elegida, empatadas). Si hay empate en T1 y falta T2 de las empatadas: (None, empatadas)."""
    acc1 = {n: _exactitud(r) for n, r in t1.items()}
    mejor = max(acc1.values())
    top = [n for n in t1 if acc1[n] == mejor]
    if len(top) == 1:
        return top[0], []
    if t2 is None or any(n not in t2 for n in top):
        return None, top
    acc2 = {n: _exactitud(t2[n]) for n in top}
    mejor2 = max(acc2.values())
    return min((n for n in top if acc2[n] == mejor2), key=_desempate), []
