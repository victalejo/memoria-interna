"""Exactitud, intervalos por bootstrap pareado, criterios de la sección 6.5 y veredicto.

Los criterios y el veredicto siguen el diseño con las decisiones de Victor del 27 nov 2026
(ver BITACORA.md, filas 13 y 14). Se escribieron antes de ver ningún número de prueba.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_BOOTSTRAP = 10_000
SEMILLA_BOOTSTRAP = 0


@dataclass(frozen=True)
class Medida:
    """Aciertos (1 o 0) por ítem y la persona de cada ítem. Alineada ítem a ítem entre brazos."""

    aciertos: np.ndarray
    estratos: np.ndarray

    def __post_init__(self) -> None:
        if len(self.aciertos) != len(self.estratos):
            raise ValueError("aciertos y estratos tienen largos distintos")


@dataclass(frozen=True)
class Criterio:
    nombre: str
    cumple: bool
    valor: float  # en puntos porcentuales
    ic: tuple[float, float] | None = None  # intervalo al 95 %, en puntos
    detalle: str = ""


def exactitud(aciertos) -> float:
    return float(np.mean(aciertos))


def _indices(estratos: np.ndarray, n: int, rng: np.random.Generator):
    """Por persona, `n` remuestreos de sus ítems (con reemplazo)."""
    for e in np.unique(estratos):
        posiciones = np.flatnonzero(estratos == e)
        yield posiciones, posiciones[rng.integers(0, len(posiciones), size=(n, len(posiciones)))]


def _percentiles(muestras: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(muestras, [2.5, 97.5])
    return float(lo), float(hi)


def ic_bootstrap(m: Medida, n: int = N_BOOTSTRAP, semilla: int = SEMILLA_BOOTSTRAP):
    """(exactitud, límite inferior, límite superior), remuestreando dentro de cada persona."""
    rng = np.random.default_rng(semilla)
    suma = np.zeros(n)
    for _, idx in _indices(m.estratos, n, rng):
        suma += m.aciertos[idx].sum(axis=1)
    lo, hi = _percentiles(suma / len(m.aciertos))
    return exactitud(m.aciertos), lo, hi


def bootstrap_pareado(a: Medida, b: Medida, n: int = N_BOOTSTRAP, semilla: int = SEMILLA_BOOTSTRAP):
    """(a − b, inferior, superior) con los mismos ítems remuestreados en ambas medidas."""
    if len(a.aciertos) != len(b.aciertos) or not np.array_equal(a.estratos, b.estratos):
        raise ValueError("las dos medidas deben ser de los mismos ítems y personas")
    dif = a.aciertos - b.aciertos
    rng = np.random.default_rng(semilla)
    suma = np.zeros(n)
    for _, idx in _indices(a.estratos, n, rng):
        suma += dif[idx].sum(axis=1)
    lo, hi = _percentiles(suma / len(dif))
    return float(dif.mean()), lo, hi


def _pts(x: float) -> float:
    return round(100.0 * x, 9)


def _diferencia(nombre: str, a: Medida, b: Medida) -> tuple[float, tuple[float, float]]:
    d, lo, hi = bootstrap_pareado(a, b)
    return _pts(d), (_pts(lo), _pts(hi))


def criterios(m: dict[str, Medida], p2_real: bool, auc_t2: tuple[float, float]) -> dict[str, Criterio]:
    """Criterios de 6.5 sobre medidas alineadas de la prueba.

    Claves de `m`: A_T1, B_T1, C_T1, E_T1, C_T2, E_T2 y, para C3, las medidas de E en las notas
    no borradas antes y después de borrar: E_T1_antes, E_T1_despues, E_T2_antes, E_T2_despues.

    `auc_t2` = (AUC de E, AUC de C) en T2 (estimaciones puntuales del análisis (a)). C2 lleva dos condiciones, enmienda
    aprobada el 2026-11-29: (i) exactitud de E ≥ C − 5 puntos y (ii) AUC de E ≥ AUC de C − 0,05. Se cumple si se cumplen
    ambas; la segunda solo puede endurecer el veredicto.
    """
    out: dict[str, Criterio] = {}
    d, ic = _diferencia("V0", m["B_T1"], m["A_T1"])
    out["V0"] = Criterio("V0 el examen sirve", d >= 20, d, ic, "B − A en T1 ≥ 20 puntos")
    d, ic = _diferencia("V1", m["B_T1"], m["C_T1"])
    out["V1"] = Criterio("V1 hay espacio", d >= 10, d, ic, "B − C en T1 ≥ 10 puntos")
    d, ic = _diferencia("ventaja", m["E_T1"], m["C_T1"])
    out["ventaja"] = Criterio(
        "ventaja demostrada", d >= 10 and ic[0] > 0, d, ic, "E − C en T1 ≥ 10 puntos y el intervalo excluye el cero"
    )
    d, ic = _diferencia("C2", m["E_T2"], m["C_T2"])
    out["C2_exactitud"] = Criterio("C2 (i) exactitud en T2", d >= -5, d, ic, "exactitud de E ≥ exactitud de C − 5 puntos en T2")
    auc_e, auc_c = auc_t2
    dif_auc = round(auc_e - auc_c, 9)  # evita que el borde exacto (−0,05) caiga por error de coma flotante
    out["C2_auc"] = Criterio("C2 (ii) AUC en T2", dif_auc >= -0.05, dif_auc, None, "AUC de E ≥ AUC de C − 0,05 en T2")
    out["C2"] = Criterio(
        "C2 no pierde en lo directo", out["C2_exactitud"].cumple and out["C2_auc"].cumple, d, ic,
        "(i) exactitud de E ≥ C − 5 puntos y (ii) AUC de E ≥ AUC de C − 0,05, ambas en T2",
    )
    peor, fallos = 0.0, []
    for examen in ("T1", "T2"):
        d, ic = _diferencia("C3", m[f"E_{examen}_despues"], m[f"E_{examen}_antes"])
        peor = min(peor, d)
        if d <= -2 and ic[1] < 0:
            fallos.append(f"{examen}: {d:+.1f} puntos, intervalo {ic}")
    out["C3"] = Criterio(
        "C3 borrar borra",
        bool(p2_real) and not fallos,
        peor,
        None,
        "P2 real " + ("pasa" if p2_real else "NO pasa") + "; notas no borradas: "
        + ("sin bajas de 2 puntos o más con intervalo que excluya el cero" if not fallos else "; ".join(fallos)),
    )
    return out


def _plano(c: dict) -> dict:
    """Acepta Criterio o valores planos (bool, y diff_e_c en puntos)."""
    if all(isinstance(v, Criterio) for v in c.values()):
        plano = {k: v.cumple for k, v in c.items()}
        plano["diff_e_c"] = c["ventaja"].valor
        return plano
    return dict(c)


def veredicto(c: dict) -> str:
    """Veredicto de 6.5 con las reglas de Victor del 27 nov 2026, en este orden."""
    c = _plano(c)
    if not c["V0"]:
        return "Detenido: V0"
    if not c["C3"] or c["diff_e_c"] <= -10:
        return "No seguir"
    if c["ventaja"]:
        resultado = "Seguir" if c["C2"] else "A medias"
    else:
        resultado = "A medias" if c["C2"] else "No seguir"
    if not c["V1"] and resultado == "Seguir":
        resultado = "A medias"  # sin espacio, el máximo es A medias
    return resultado
