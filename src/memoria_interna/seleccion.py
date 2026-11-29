"""Reglas de selección fijadas antes de correr nada (BITACORA.md, 27 nov 2026).

- Plantilla: la de mayor exactitud de B en T1 de desarrollo (d1 + d2); empate: la primera de CANDIDATAS.
- Configuración de C (12): mayor exactitud en T1 de desarrollo; empate exacto: mayor exactitud en T2
  entre las empatadas; empate otra vez: menor n, luego bge-small antes que bge-base, luego sin prefijo.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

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


def mejor_de_etapa(pool: Sequence[tuple[object, int, int, float]]):
    """Mejor de un grupo de configuraciones por T1: `pool` = (config, k, n_capas, t1) en el orden en que están listadas.

    Mayor T1; las que quedan dentro de 0,5 puntos de la mejor empatan: menor `k`, luego menos capas, y por último el
    orden de la lista (la más simple primero). Es la misma regla de desempate que la selección final de E.
    """
    mejor = max(round(100 * t1, 9) for *_, t1 in pool)
    empatadas = [(i, p) for i, p in enumerate(pool) if mejor - round(100 * p[3], 9) <= 0.5]
    return min(empatadas, key=lambda ip: (ip[1][1], ip[1][2], ip[0]))[1][0]


# --- Selección de E (BITACORA.md: daf0d5f, 2026-11-29, con la enmienda de C2 del mismo día) ----------------------
#
# «Entre las que cumplen en desarrollo las dos condiciones de C2 (exactitud de T2 ≥ C − 5 puntos y AUC de T2 ≥
# AUC de C − 0,05), la de mayor T1. Si ninguna las cumple, la de mayor T1. Empate dentro de 0,5 puntos: menor `k`,
# luego menos capas. E0 compite como candidata. Las etapas se deciden con T1; T2 se mide solo para las 3 mejores y E0.»

MARGEN_EXACTITUD_C2_PUNTOS = 5.0
MARGEN_AUC_C2 = 0.05
EMPATE_T1_PUNTOS = 0.5
K_E0 = 10**9  # E0 no filtra: para el desempate es el de mayor k


@dataclass(frozen=True)
class CandidataE:
    nombre: str
    k: int | None  # None = E0 (sin filtro)
    n_capas: int
    t1: float  # exactitud en T1 de desarrollo (fracción)
    t2: float  # exactitud en T2 de desarrollo (fracción)
    auc_t2: float

    @property
    def k_orden(self) -> int:
        return K_E0 if self.k is None else self.k


def _pts(x: float) -> float:
    return round(100.0 * x, 9)


def cumple_c2(c: CandidataE, c_t2: float, c_auc: float) -> tuple[bool, bool]:
    """(i) exactitud de E en T2 ≥ exactitud de C − 5 puntos; (ii) AUC de E ≥ AUC de C − 0,05 (en el borde exacto cumple)."""
    return (_pts(c.t2 - c_t2) >= -MARGEN_EXACTITUD_C2_PUNTOS, round(c.auc_t2 - c_auc, 9) >= -MARGEN_AUC_C2)


def elegir_e(candidatas: Sequence[CandidataE], c_t2: float, c_auc: float) -> tuple[CandidataE, dict]:
    """(elegida, traza). `candidatas` son las 3 mejores de T1 más E0; todas con T2 y AUC medidos."""
    if not candidatas:
        raise ValueError("elegir_e necesita al menos una candidata")
    if len({c.nombre for c in candidatas}) != len(candidatas):
        raise ValueError("nombres de candidata repetidos")
    filas = []
    for c in candidatas:
        i, ii = cumple_c2(c, c_t2, c_auc)
        filas.append({"nombre": c.nombre, "k": c.k, "n_capas": c.n_capas, "t1_pts": _pts(c.t1), "t2_pts": _pts(c.t2),
                      "auc_t2": c.auc_t2, "dif_exactitud_t2_pts": _pts(c.t2 - c_t2), "dif_auc_t2": round(c.auc_t2 - c_auc, 9),
                      "cumple_i": i, "cumple_ii": ii, "cumple_c2": i and ii})
    cumplen = [c for c, f in zip(candidatas, filas) if f["cumple_c2"]]
    grupo = cumplen or list(candidatas)
    mejor_t1 = max(_pts(c.t1) for c in grupo)
    finalistas = [c for c in grupo if mejor_t1 - _pts(c.t1) <= EMPATE_T1_PUNTOS]
    ganadora = min(finalistas, key=lambda c: (c.k_orden, c.n_capas, c.nombre))
    traza = {
        "referencia_c": {"t2_pts": _pts(c_t2), "auc_t2": c_auc},
        "candidatas": filas,
        "cumplen_c2": [c.nombre for c in cumplen],
        "regla": "entre las que cumplen C2" if cumplen else "ninguna cumple C2: la de mayor T1",
        "mejor_t1_pts": mejor_t1,
        "empatadas_en_t1": [c.nombre for c in finalistas],
        "ganadora": ganadora.nombre,
        "motivo": (f"mayor T1 ({mejor_t1:.1f} puntos)" if len(finalistas) == 1 else
                   f"empate dentro de {EMPATE_T1_PUNTOS} puntos entre {', '.join(c.nombre for c in finalistas)}: menor k, luego menos capas"),
    }
    return ganadora, traza
