"""Puerta de regresión CPU ↔ GPU (declarada el 2026-11-28, antes de cualquier número de GPU).

Para cada ítem: margen de CPU = diferencia entre las dos mayores log-probabilidades de sus opciones (en T2,
|logp(sí) − logp(no)|). Si el margen de CPU supera 0,05, la opción elegida en GPU debe ser la misma: **un solo
desacuerdo es fallo**. Los cambios de opción con margen ≤ 0,05 se reportan y no fallan. Se reporta la
diferencia máxima de log-probabilidad entre las dos plataformas.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

MARGEN_MINIMO = 0.05


def margen(logprobs: list[float]) -> float:
    s = sorted(logprobs, reverse=True)
    return s[0] - s[1]


def _leer(ruta: Path) -> dict[str, dict]:
    filas = (json.loads(l) for l in ruta.read_text().splitlines() if l.strip())
    return {f["item_id"]: f for f in filas if "no_cabe" not in f}


def _clave_brazo(trabajo) -> str:
    return trabajo.brazo if trabajo.config_c is None else f"{trabajo.brazo}__{trabajo.config_c.nombre}"


def comparar_archivos(cpu: Path, gpu: Path) -> dict:
    a, b = _leer(cpu), _leer(gpu)
    comunes = sorted(set(a) & set(b))
    fallos, cambios, dif_max = [], [], 0.0
    for i in comunes:
        m = round(margen(a[i]["logprobs"]), 9)  # sin ruido de coma flotante justo en el borde de 0,05
        dif_max = max(dif_max, max(abs(x - y) for x, y in zip(a[i]["logprobs"], b[i]["logprobs"])))
        if a[i]["elegido"] != b[i]["elegido"]:
            registro = {"item_id": i, "margen_cpu": m, "elegido_cpu": a[i]["elegido"], "elegido_gpu": b[i]["elegido"]}
            (fallos if m > MARGEN_MINIMO else cambios).append(registro)
    return {"n_comparados": len(comunes), "max_dif_logprob": dif_max, "fallos": fallos, "cambios_bajo_margen": cambios,
            "solo_cpu": len(set(a) - set(b)), "solo_gpu": len(set(b) - set(a))}


def comparar(trabajos, raiz: Path, conjunto_gpu: str, conjunto_cpu: str) -> dict:
    total = {"n_comparados": 0, "max_dif_logprob": 0.0, "fallos": [], "cambios_bajo_margen": [], "solo_cpu": 0,
             "solo_gpu": 0, "sin_referencia": [], "por_brazo": {}}
    por_brazo = defaultdict(lambda: {"n_comparados": 0, "max_dif_logprob": 0.0, "fallos": 0, "cambios_bajo_margen": 0})
    for t in trabajos:
        ruta_gpu, ruta_cpu = t.ruta(raiz, conjunto_gpu), t.ruta(raiz, conjunto_cpu)
        if not ruta_gpu.exists():
            raise FileNotFoundError(ruta_gpu)
        if not ruta_cpu.exists():
            total["sin_referencia"].append(str(ruta_gpu.relative_to(raiz)))
            continue
        r = comparar_archivos(ruta_cpu, ruta_gpu)
        for clave in ("fallos", "cambios_bajo_margen"):
            total[clave] += [dict(x, archivo=str(ruta_gpu.relative_to(raiz))) for x in r[clave]]
        total["n_comparados"] += r["n_comparados"]
        total["max_dif_logprob"] = max(total["max_dif_logprob"], r["max_dif_logprob"])
        total["solo_cpu"] += r["solo_cpu"]
        total["solo_gpu"] += r["solo_gpu"]
        b = por_brazo[_clave_brazo(t)]
        b["n_comparados"] += r["n_comparados"]
        b["max_dif_logprob"] = max(b["max_dif_logprob"], r["max_dif_logprob"])
        b["fallos"] += len(r["fallos"])
        b["cambios_bajo_margen"] += len(r["cambios_bajo_margen"])
    total["por_brazo"] = {k: dict(v, pasa=v["fallos"] == 0) for k, v in por_brazo.items()}
    total["pasa"] = not total["fallos"]
    return total


def comparar_selecciones(gpu: dict, cpu: dict) -> dict:
    """Selecciones de plantilla y de C derivadas en GPU frente a las del piloto de CPU. Manda la GPU."""
    out = {k: {"gpu": gpu.get(k), "cpu": cpu.get(k)} for k in ("plantilla", "c")}
    out["cambio"] = any(v["gpu"] != v["cpu"] for v in out.values())
    return out


def a_markdown(r: dict, bloque: str) -> str:
    L = [f"## Regresión CPU ↔ GPU: bloque `{bloque}` — **{'PASA' if r['pasa'] else 'FALLA'}**", "",
         f"Regla: si el margen de CPU supera {MARGEN_MINIMO:.2f} (entre las dos mayores log-probabilidades), la opción "
         f"elegida en GPU debe ser la misma; un solo desacuerdo es fallo.", "",
         f"- Ítems comparados: {r['n_comparados']}; diferencia máxima de log-probabilidad: {r['max_dif_logprob']:.3g}.",
         f"- Desacuerdos con margen de CPU > {MARGEN_MINIMO:.2f} (fallos): {len(r['fallos'])}.",
         f"- Cambios de opción con margen ≤ {MARGEN_MINIMO:.2f} (solo se reportan): {len(r['cambios_bajo_margen'])}.",
         f"- Ítems solo en CPU: {r['solo_cpu']}; solo en GPU: {r['solo_gpu']}; archivos sin referencia de CPU: {len(r['sin_referencia'])}.", "",
         "| Brazo | Ítems | Dif. máx. logp | Fallos | Cambios bajo margen |", "|---|---|---|---|---|"]
    for k, v in sorted(r["por_brazo"].items()):
        L.append(f"| {k} | {v['n_comparados']} | {v['max_dif_logprob']:.3g} | {v['fallos']} | {v['cambios_bajo_margen']} |")
    for f in r["fallos"][:20]:
        L.append(f"\n- FALLO {f['archivo']} {f['item_id']}: margen CPU {f['margen_cpu']:.3f}, CPU eligió {f['elegido_cpu']}, GPU {f['elegido_gpu']}")
    return "\n".join(L) + "\n"
