"""Marcas de ejecución en iap-dev-01: hilos fijos, prioridad baja, OOM y tope de memoria."""

from __future__ import annotations

import os
from pathlib import Path

from memoria_interna.limites import PresupuestoExcedido

HILOS = 6
OOM_ADJ_MINIMO = 800
NICE_MINIMO = 10
MEMORY_MAX_BYTES = 14_000_000_000


def fijar_hilos(hilos: int = HILOS) -> None:
    import torch

    torch.set_num_threads(hilos)


def _cgroup_propio() -> Path:
    for linea in Path("/proc/self/cgroup").read_text().splitlines():
        if linea.startswith("0::"):
            return Path("/sys/fs/cgroup") / linea[3:].lstrip("/")
    raise RuntimeError("no encuentro el cgroup v2 del proceso")


def _leer_limite(archivo: Path) -> int | None:
    try:
        texto = archivo.read_text().strip()
    except OSError:
        return None
    return None if texto == "max" else int(texto)


def marcas_actuales() -> dict:
    import torch

    cg = _cgroup_propio()
    return {
        "oom_score_adj": int(Path("/proc/self/oom_score_adj").read_text()),
        "nice": os.nice(0),
        "hilos_torch": torch.get_num_threads(),
        "memory_max": _leer_limite(cg / "memory.max"),
        "swap_max": _leer_limite(cg / "memory.swap.max"),
    }


def comprobar_marcas() -> dict:
    """Falla en voz alta si alguna marca no está aplicada. Devuelve las marcas leídas."""
    m = marcas_actuales()
    fallos = []
    if m["oom_score_adj"] < OOM_ADJ_MINIMO:
        fallos.append(f"oom_score_adj={m['oom_score_adj']} (se pide ≥ {OOM_ADJ_MINIMO})")
    if m["nice"] < NICE_MINIMO:
        fallos.append(f"nice={m['nice']} (se pide ≥ {NICE_MINIMO})")
    if m["hilos_torch"] != HILOS:
        fallos.append(f"hilos de torch={m['hilos_torch']} (se piden {HILOS})")
    if m["memory_max"] is None or m["memory_max"] > MEMORY_MAX_BYTES:
        fallos.append(f"memory.max={m['memory_max']} (se pide ≤ {MEMORY_MAX_BYTES})")
    if m["swap_max"] != 0:
        fallos.append(f"memory.swap.max={m['swap_max']} (se pide 0, sin swap)")
    if fallos:
        raise PresupuestoExcedido("marcas del servidor sin aplicar: " + "; ".join(fallos))
    return m
