"""Puerta de reanudación (Victor, 2026-12-21, declarada antes de correrla): ¿la VM nueva reproduce lo oficial?

A, B, C y la E elegida, en T1 de d1, contra los archivos oficiales de `resultados/desarrollo/`: la misma opción en todas
las preguntas y ninguna diferencia de log-probabilidad mayor que 1e-4. Además, la GPU, CUDA, torch y las cinco versiones
tienen que ser las oficiales de desarrollo. Un solo incumplimiento es fallo.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from memoria_interna import congelar
from memoria_interna.entorno import PAQUETES

TOLERANCIA = 1e-4
ITEMS = 200


def oficial(raiz: Path) -> tuple[dict, dict]:
    """(plataforma, versiones) de desarrollo, leídas del commit y no del disco: `traer` puede haber pisado los archivos."""
    estados = congelar._git(raiz, "ls-tree", "-r", "--name-only", "HEAD", "--", "resultados/desarrollo/estado").split()
    plataformas = [json.loads(congelar._git(raiz, "show", f"HEAD:{e}"))["plataforma"] for e in estados]
    distintas = {tuple(p.get(k) for k in congelar.CLAVES_PLATAFORMA) for p in plataformas}
    if len(distintas) != 1:
        raise ValueError(f"las corridas de desarrollo no comparten una sola plataforma: {distintas}")
    freeze = congelar._git(raiz, "show", "HEAD:resultados/colab-freeze.txt")
    return plataformas[0], {p: congelar.version_de(freeze, p) for p in PAQUETES}


def con_maquina(r: dict, referencia: tuple[dict, dict], plataforma: dict, versiones: dict) -> dict:
    """Añade al resultado la comparación de la máquina; la puerta solo pasa si las dos partes pasan."""
    difs = congelar.diferencias_de_maquina(*referencia, plataforma, versiones)
    return r | {"plataforma": plataforma, "versiones": versiones, "diferencias_de_maquina": difs, "pasa": r["pasa"] and not difs}


def _leer(ruta: Path) -> dict[str, dict]:
    regs = [json.loads(l) for l in ruta.read_text().splitlines() if l.strip()]
    out = {r["item_id"]: r for r in regs}
    if len(regs) != ITEMS or len(out) != ITEMS:
        raise ValueError(f"{ruta} tiene {len(regs)} registros y se esperaban {ITEMS} distintos")
    return out


def _diferencia(a: list[float], b: list[float]) -> float:
    difs = [abs(x - y) for x, y in zip(a, b, strict=True)]
    return math.inf if any(math.isnan(d) for d in difs) else max(difs)  # `max` se salta los nan en silencio


def comparar(trabajos, raiz: Path) -> dict:
    por_brazo = {}
    for t in trabajos:
        oficial, nuevo = _leer(t.ruta(raiz, "desarrollo")), _leer(t.ruta(raiz, "reanudacion"))
        if set(oficial) != set(nuevo):
            raise ValueError(f"{t.brazo}: las preguntas no son las mismas que las oficiales")
        difs = {i: _diferencia(oficial[i]["logprobs"], nuevo[i]["logprobs"]) for i in oficial}
        distintas = sorted(i for i in oficial if oficial[i]["elegido"] != nuevo[i]["elegido"])
        superan = sorted(i for i, d in difs.items() if d > TOLERANCIA)
        # comparar un archivo consigo mismo daría 0 en todo: lo nuevo tiene que haberse calculado después
        recientes = min(r["hora"] for r in nuevo.values()) > max(r["hora"] for r in oficial.values())
        por_brazo[t.brazo] = {
            "n": len(oficial), "misma_opcion": len(oficial) - len(distintas), "dif_max": max(difs.values()),
            "identicos_bit_a_bit": sum(d == 0.0 for d in difs.values()), "opcion_distinta": distintas,
            "superan_tolerancia": superan, "calculado_despues": recientes,
            "gpu": sorted({str(r.get("gpu")) for r in nuevo.values()}),
            "pasa": not distintas and not superan and recientes,
        }
    return {"tolerancia": TOLERANCIA, "por_brazo": por_brazo,
            "pasa": bool(por_brazo) and all(b["pasa"] for b in por_brazo.values())}


def a_markdown(r: dict) -> str:
    L = [f"## Puerta de reanudación: **{'PASA' if r['pasa'] else 'FALLA'}**", "",
         f"T1 de d1 contra los archivos oficiales. Regla: misma opción y diferencia de log-probabilidad ≤ {r['tolerancia']:g} en todas.", "",
         "| Brazo | Preguntas | Misma opción | Diferencia máxima | Idénticas bit a bit | Superan la tolerancia | GPU | Resultado |",
         "|---|---|---|---|---|---|---|---|"]
    for b, x in r["por_brazo"].items():
        L.append(f"| {b} | {x['n']} | {x['misma_opcion']} | {x['dif_max']:.3g} | {x['identicos_bit_a_bit']} | {len(x['superan_tolerancia'])} | "
                 f"{', '.join(x['gpu'])} | {'pasa' if x['pasa'] else 'FALLA'}{'' if x['calculado_despues'] else ' (no es un cálculo nuevo)'} |")
    if "versiones" in r:
        p = r["plataforma"]
        L += ["", f"Máquina: {p.get('gpu')}, CUDA {p.get('cuda')}, torch {p.get('torch')}; "
              + ", ".join(f"{k} {v}" for k, v in r["versiones"].items()) + f". VM `{r.get('vm')}`. "
              + ("Igual a la oficial de desarrollo." if not r["diferencias_de_maquina"]
                 else "**DIFIERE** de la oficial: " + "; ".join(r["diferencias_de_maquina"]) + ".")]
    return "\n".join(L) + "\n"
