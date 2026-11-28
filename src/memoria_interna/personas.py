"""Reparto de las 1.000 unidades de PrefEval en 5 personas de 200, y el candado de la prueba."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from memoria_interna.prefeval import TEMAS, Unidad, normalizar

SEMILLA = 20261127
DESARROLLO = ("d1", "d2")
PRUEBA = ("p1", "p2", "p3")
TAMANO = 200
TOTAL = 1000
_CUOTA_DESARROLLO = TAMANO * len(DESARROLLO)


class PruebaCerrada(RuntimeError):
    """Se intentó abrir una persona de prueba antes de congelar la configuración."""


def _claves(u: Unidad) -> tuple[str, str]:
    return normalizar(u.preferencia), normalizar(u.pregunta)


def _componentes(unidades) -> list[list[int]]:
    """Grupos de unidades que comparten texto de preferencia o de pregunta."""
    padre = list(range(len(unidades)))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    vistos: dict[tuple[str, str], int] = {}
    for i, u in enumerate(unidades):
        for tipo, texto in zip("pq", _claves(u)):
            if (tipo, texto) in vistos:
                padre[raiz(i)] = raiz(vistos[(tipo, texto)])
            else:
                vistos[(tipo, texto)] = i
    grupos: dict[int, list[int]] = {}
    for i in range(len(unidades)):
        grupos.setdefault(raiz(i), []).append(i)
    return list(grupos.values())


def _cuotas(por_tema: Counter, libres: dict[str, list[int]], total: int) -> dict[str, int]:
    n = sum(por_tema.values())
    ideal = {t: total * por_tema[t] / n for t in TEMAS}
    cuota = {t: min(int(ideal[t]), len(libres[t])) for t in TEMAS}
    while sum(cuota.values()) < total:
        candidatos = [t for t in TEMAS if cuota[t] < len(libres[t])]
        if not candidatos:
            raise ValueError("no hay unidades libres suficientes para desarrollo")
        mejor = max(candidatos, key=lambda t: (ideal[t] - cuota[t], -TEMAS.index(t)))
        cuota[mejor] += 1
    return cuota


def _repartir_en(por_tema: dict[str, list[int]], nombres: tuple[str, ...]) -> dict[str, list[int]]:
    """Reparto cíclico: en cada tema las personas difieren como mucho en 1."""
    salida = {n: [] for n in nombres}
    k = 0
    for tema in TEMAS:
        for idx in por_tema.get(tema, []):
            salida[nombres[k % len(nombres)]].append(idx)
            k += 1
    return salida


def _reparar(asignado: dict[str, list[int]], unidades) -> None:
    """Deshace repeticiones dentro de una persona intercambiando con otra del mismo tema."""
    claves = [_claves(u) for u in unidades]

    def sin(nombre, quitar):
        return (
            Counter(claves[i][0] for i in asignado[nombre] if i != quitar),
            Counter(claves[i][1] for i in asignado[nombre] if i != quitar),
        )

    for _ in range(10 * len(unidades)):
        conflicto = None
        for nombre, lista in asignado.items():
            vp, vq = set(), set()
            for idx in lista:
                if claves[idx][0] in vp or claves[idx][1] in vq:
                    conflicto = (nombre, idx)
                    break
                vp.add(claves[idx][0])
                vq.add(claves[idx][1])
            if conflicto:
                break
        if conflicto is None:
            return
        nombre, idx = conflicto
        for otro in asignado:
            if otro == nombre:
                continue
            pa, qa = sin(nombre, idx)
            for cand in asignado[otro]:
                if unidades[cand].tema != unidades[idx].tema:
                    continue
                po, qo = sin(otro, cand)
                if (
                    claves[idx][0] not in po and claves[idx][1] not in qo
                    and claves[cand][0] not in pa and claves[cand][1] not in qa
                ):
                    asignado[nombre][asignado[nombre].index(idx)] = cand
                    asignado[otro][asignado[otro].index(cand)] = idx
                    break
            else:
                continue
            break
        else:
            raise RuntimeError(f"no pude deshacer la repetición de {unidades[idx].id}")
    raise RuntimeError("la reparación del reparto no terminó")


def repartir(unidades, semilla: int = SEMILLA) -> dict[str, tuple[Unidad, ...]]:
    if len(unidades) != TOTAL:
        raise ValueError(f"se esperaban {TOTAL} unidades y hay {len(unidades)}")
    rng = random.Random(semilla)
    forzadas = {i for g in _componentes(unidades) if len(g) > 1 for i in g}
    por_tema: dict[str, list[int]] = {t: [] for t in TEMAS}
    for i, u in enumerate(unidades):
        por_tema[u.tema].append(i)
    libres = {t: [i for i in por_tema[t] if i not in forzadas] for t in TEMAS}
    for t in TEMAS:
        rng.shuffle(libres[t])
    cuota = _cuotas(Counter({t: len(v) for t, v in por_tema.items()}), libres, _CUOTA_DESARROLLO)
    dev = {t: libres[t][: cuota[t]] for t in TEMAS}
    elegidas = {i for v in dev.values() for i in v}
    prueba = {t: [i for i in por_tema[t] if i not in elegidas] for t in TEMAS}
    for t in TEMAS:
        rng.shuffle(prueba[t])
    asignado = _repartir_en(dev, DESARROLLO) | _repartir_en(prueba, PRUEBA)
    for conjunto in (DESARROLLO, PRUEBA):
        _reparar({n: asignado[n] for n in conjunto}, unidades)
    reparto = {n: tuple(unidades[i] for i in idx) for n, idx in asignado.items()}
    validar_reparto(reparto, unidades)
    return reparto


def validar_reparto(reparto, unidades) -> None:
    """Falla con ValueError si se rompe alguna regla del reparto."""
    if set(reparto) != set(DESARROLLO) | set(PRUEBA):
        raise ValueError("faltan o sobran personas")
    for nombre, us in reparto.items():
        if len(us) != TAMANO:
            raise ValueError(f"{nombre} tiene {len(us)} unidades")
        if len({normalizar(u.preferencia) for u in us}) != TAMANO:
            raise ValueError(f"{nombre} repite una preferencia")
        if len({normalizar(u.pregunta) for u in us}) != TAMANO:
            raise ValueError(f"{nombre} repite una pregunta")
    ids = sorted(u.id for us in reparto.values() for u in us)
    if ids != sorted(u.id for u in unidades):
        raise ValueError("las personas no son una partición de las unidades")
    conteo = Counter(normalizar(u.preferencia) for u in unidades)
    for i, tipo in ((0, "preferencia"), (1, "pregunta")):
        dev = {_claves(u)[i] for n in DESARROLLO for u in reparto[n]}
        prueba = {_claves(u)[i] for n in PRUEBA for u in reparto[n]}
        if dev & prueba:
            raise ValueError(f"una {tipo} cruza entre desarrollo y prueba")
    if any(conteo[_claves(u)[0]] > 1 for n in DESARROLLO for u in reparto[n]):
        raise ValueError("una preferencia repetida cayó en desarrollo")
    for tema in TEMAS:
        for conjunto in (DESARROLLO, PRUEBA):
            cuentas = [sum(u.tema == tema for u in reparto[n]) for n in conjunto]
            if max(cuentas) - min(cuentas) > 2:
                raise ValueError(f"el tema {tema} está desparejo: {cuentas}")


def _ruta(raiz: Path, nombre: str) -> Path:
    if nombre in DESARROLLO:
        return raiz / "datos" / "desarrollo" / f"{nombre}.json"
    if nombre in PRUEBA:
        return raiz / "datos" / "prueba" / f"{nombre}.json"
    raise ValueError(f"persona desconocida: {nombre!r}")


def guardar_reparto(reparto, raiz: Path) -> dict[str, str]:
    """Escribe una persona por archivo y devuelve el SHA-256 de cada uno."""
    hashes = {}
    for nombre, us in reparto.items():
        ruta = _ruta(raiz, nombre)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        contenido = json.dumps([asdict(u) for u in us], ensure_ascii=False, indent=0).encode()
        ruta.write_bytes(contenido)
        hashes[nombre] = hashlib.sha256(contenido).hexdigest()
    return hashes


def comparar_hashes(nuevos: dict[str, str], esperados: dict[str, str]) -> None:
    """Falla si el reparto regenerado no es idéntico, persona por persona, al guardado en la configuración."""
    malos = [n for n in sorted(set(nuevos) | set(esperados)) if nuevos.get(n) != esperados.get(n)]
    if malos:
        raise ValueError(f"el reparto regenerado difiere del guardado en: {', '.join(malos)}")


def cargar_persona(nombre: str, raiz: Path) -> tuple[Unidad, ...]:
    ruta = _ruta(raiz, nombre)
    if nombre in PRUEBA and not (raiz / "config" / "congelada.json").exists():
        raise PruebaCerrada(
            f"{nombre} es de prueba y la configuración no está congelada (config/congelada.json)"
        )
    crudo = json.loads(ruta.read_text(encoding="utf-8"))
    return tuple(Unidad(**{**c, "opciones": tuple(c["opciones"])}) for c in crudo)
