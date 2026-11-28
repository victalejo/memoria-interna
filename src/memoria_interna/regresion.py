"""Puerta de regresión CPU ↔ GPU (declarada el 2026-11-28, antes de cualquier número de GPU).

Para cada ítem: margen de CPU = diferencia entre las dos mayores log-probabilidades de sus opciones (en T2,
|logp(sí) − logp(no)|). Si el margen de CPU supera 0,05, la opción elegida en GPU debe ser la misma: **un solo
desacuerdo es fallo**. Los cambios de opción con margen ≤ 0,05 se reportan y no fallan. Se reporta la
diferencia máxima de log-probabilidad entre las dos plataformas.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

MARGEN_MINIMO = 0.05
# Si casi todas las diferencias CPU-GPU son exactamente 0, se está comparando el piloto consigo mismo.
MINIMO_PARA_SOSPECHAR = 50
FRACCION_CERO_SOSPECHOSA = 0.5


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
    fallos, cambios, dif_max, difs = [], [], 0.0, []
    incompletos = misma_config = 0
    for i in comunes:
        m = round(margen(a[i]["logprobs"]), 9)  # sin ruido de coma flotante justo en el borde de 0,05
        d = max(abs(x - y) for x, y in zip(a[i]["logprobs"], b[i]["logprobs"]))
        difs.append(d)
        dif_max = max(dif_max, d)
        incompletos += not (b[i].get("gpu") and b[i].get("hora"))
        misma_config += a[i].get("config") == b[i].get("config")
        if a[i]["elegido"] != b[i]["elegido"]:
            registro = {"item_id": i, "margen_cpu": m, "elegido_cpu": a[i]["elegido"], "elegido_gpu": b[i]["elegido"]}
            (fallos if m > MARGEN_MINIMO else cambios).append(registro)
    return {"n_comparados": len(comunes), "max_dif_logprob": dif_max, "fallos": fallos, "cambios_bajo_margen": cambios,
            "solo_cpu": len(set(a) - set(b)), "solo_gpu": len(set(b) - set(a)), "difs": difs,
            "gpu_incompletos": incompletos, "misma_config": misma_config}


def _estadisticas(difs: list[float]) -> dict:
    n = len(difs)
    if n == 0:
        return {"n": 0, "exactamente_cero": 0, "fraccion_cero": 0.0, "mediana": 0.0, "p95": 0.0, "maximo": 0.0}
    ceros = sum(1 for d in difs if d == 0.0)
    orden = sorted(difs)
    return {"n": n, "exactamente_cero": ceros, "fraccion_cero": ceros / n, "mediana": statistics.median(difs),
            "p95": orden[min(n - 1, int(0.95 * n))], "maximo": orden[-1]}


def comparar(trabajos, raiz: Path, conjunto_gpu: str, conjunto_cpu: str) -> dict:
    total = {"n_comparados": 0, "max_dif_logprob": 0.0, "fallos": [], "cambios_bajo_margen": [], "solo_cpu": 0,
             "solo_gpu": 0, "sin_referencia": [], "por_brazo": {}, "registros_gpu_incompletos": 0,
             "misma_configuracion": 0}
    todas, difs_brazo = [], defaultdict(list)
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
        total["registros_gpu_incompletos"] += r["gpu_incompletos"]
        total["misma_configuracion"] += r["misma_config"]
        todas += r["difs"]
        difs_brazo[_clave_brazo(t)] += r["difs"]
        b = por_brazo[_clave_brazo(t)]
        b["n_comparados"] += r["n_comparados"]
        b["max_dif_logprob"] = max(b["max_dif_logprob"], r["max_dif_logprob"])
        b["fallos"] += len(r["fallos"])
        b["cambios_bajo_margen"] += len(r["cambios_bajo_margen"])
    total["por_brazo"] = {k: dict(v, pasa=v["fallos"] == 0, **_estadisticas(difs_brazo[k])) for k, v in por_brazo.items()}
    total["dif"] = _estadisticas(todas)
    total["sospecha_mismo_origen"] = bool(
        total["dif"]["n"] >= MINIMO_PARA_SOSPECHAR and total["dif"]["fraccion_cero"] > FRACCION_CERO_SOSPECHOSA
    )
    total["pasa"] = bool(
        not total["fallos"] and not total["sospecha_mismo_origen"] and total["registros_gpu_incompletos"] == 0
        and total["misma_configuracion"] == 0
    )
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
         f"- Ítems comparados: {r['n_comparados']}. Diferencia de log-probabilidad CPU↔GPU por ítem (máximo entre sus opciones): "
         f"exactamente 0 en {r['dif']['exactamente_cero']} ({100 * r['dif']['fraccion_cero']:.2f} %); mediana {r['dif']['mediana']:.3g}; "
         f"p95 {r['dif']['p95']:.3g}; máxima {r['dif']['maximo']:.3g}.",
         f"- Comprobaciones de origen: sospecha de comparar el piloto consigo mismo: "
         f"{'SÍ' if r['sospecha_mismo_origen'] else 'no'}; registros de GPU sin modelo de GPU u hora: "
         f"{r['registros_gpu_incompletos']}; ítems con la misma configuración en CPU y GPU: {r['misma_configuracion']}.",
         f"- Desacuerdos con margen de CPU > {MARGEN_MINIMO:.2f} (fallos): {len(r['fallos'])}.",
         f"- Cambios de opción con margen ≤ {MARGEN_MINIMO:.2f} (solo se reportan): {len(r['cambios_bajo_margen'])}.",
         f"- Ítems solo en CPU: {r['solo_cpu']}; solo en GPU: {r['solo_gpu']}; archivos sin referencia de CPU: {len(r['sin_referencia'])}.", "",
         "| Brazo | Ítems | Exactamente 0 | Mediana | Dif. máx. logp | Fallos | Cambios bajo margen |", "|---|---|---|---|---|---|---|"]
    for k, v in sorted(r["por_brazo"].items()):
        L.append(f"| {k} | {v['n_comparados']} | {v['exactamente_cero']} | {v['mediana']:.3g} | {v['max_dif_logprob']:.3g} | "
                 f"{v['fallos']} | {v['cambios_bajo_margen']} |")
    for f in r["fallos"][:20]:
        L.append(f"\n- FALLO {f['archivo']} {f['item_id']}: margen CPU {f['margen_cpu']:.3f}, CPU eligió {f['elegido_cpu']}, GPU {f['elegido_gpu']}")
    return "\n".join(L) + "\n"
