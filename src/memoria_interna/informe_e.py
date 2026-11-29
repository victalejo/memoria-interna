"""Tabla del punto 3 de revisión: ajuste del filtro E en desarrollo, antes de congelar."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from memoria_interna import analisis, bloques
from memoria_interna.bloques import ConfigE, Trabajo
from memoria_interna.estadistica import bootstrap_pareado
from memoria_interna.informe import (
    LETRAS, PERSONAS, _celda, _costos, _leer, _maquina, _medida, _pct, _resumen, _tasa_si,
)


def _regs_e(raiz: Path, plantilla: str, c: ConfigE | None, examen: str) -> list[dict]:
    brazo = "E0" if c is None else "E"
    out: list[dict] = []
    for p in PERSONAS:
        out += _leer(Trabajo(brazo, p, examen, plantilla, config_e=c), raiz)
    return out


def _regs(raiz: Path, brazo: str, examen: str, plantilla: str, config_c: str | None = None) -> list[dict]:
    c = bloques.ConfigC.desde_nombre(config_c) if config_c else None
    out: list[dict] = []
    for p in PERSONAS:
        out += _leer(Trabajo(brazo, p, examen, plantilla, c), raiz)
    return out


def _letras(regs: list[dict]) -> dict:
    return {LETRAS[k]: sum(1 for r in regs if r["elegido"] == k) / len(regs) for k in range(4)}


def _pareada(a: list[dict], b: list[dict]) -> dict:
    if [r["item_id"] for r in a] != [r["item_id"] for r in b]:
        raise ValueError("las dos series no tienen los mismos ítems")
    d, lo, hi = bootstrap_pareado(_medida(a), _medida(b))
    return {"puntos": 100 * d, "ic": (100 * lo, 100 * hi), "n": len(a)}


def tabla_ajuste_e(raiz: Path, cfg: dict) -> dict:
    from memoria_interna import ajuste_e

    plantilla, c_nombre = cfg["plantilla"], cfg["c"]
    ajuste = ajuste_e.leer_ajuste(raiz)
    if "seleccion" not in ajuste:
        raise RuntimeError("falta la selección final de E (correr `seleccionar e`)")
    refs = {(b, e): _regs(raiz, b, e, plantilla, c_nombre if b == "C" else None)
            for b in ("A", "B", "C", "D", "E0") for e in ("T1", "T2")}
    todos = {**{f"{b}-{e}": r for (b, e), r in refs.items()}}
    configs = [ConfigE.desde_json(f["config"]) for f in ajuste["filas"]]
    t1_e = {c.nombre: _regs_e(raiz, plantilla, c, "T1") for c in configs}
    top3 = [ConfigE.desde_json(d) for d in cfg["e_top3"]]
    t2_e = {c.nombre: _regs_e(raiz, plantilla, c, "T2") for c in top3}
    t: dict = {"maquina": _maquina({**todos, **t1_e, **t2_e}), "plantilla": plantilla, "config_c": c_nombre,
               "mu": cfg.get("e_mu"), "sigma": cfg.get("e_sigma"), "elegida": cfg["e"] if cfg["e"] == "E0" else ConfigE.desde_json(cfg["e"]).nombre}
    t["referencias"] = {f"{b}": {e: _resumen(refs[(b, e)]) for e in ("T1", "T2")} for b in ("A", "B", "C", "D", "E0")}
    auc_c, lo_c, hi_c = analisis.auc_con_ic(refs[("C", "T2")])
    t["auc_c"] = {"auc": auc_c, "ic": (lo_c, hi_c)}
    t["configuraciones"] = []
    for f, c in zip(ajuste["filas"], configs):
        regs = t1_e[c.nombre]
        t["configuraciones"].append({
            "nombre": c.nombre, "etapa": f["etapa"], "k": c.k, "puntaje": c.puntaje, "umbral": c.umbral, "capas": c.capas,
            "n_capas": c.n_capas, "T1": _resumen(regs), "letra_elegida_t1": _letras(regs),
            "latencia_s": _costos(regs)["latencia_s_media"], "top3": c.nombre in t2_e,
        })
    e0_t1 = refs[("E0", "T1")]
    t["e0"] = {"T1": _resumen(e0_t1), "letra_elegida_t1": _letras(e0_t1), "latencia_s": _costos(e0_t1)["latencia_s_media"]}
    t["t2"] = []
    for nombre, regs in list(t2_e.items()) + [("E0", refs[("E0", "T2")])]:
        a, lo, hi = analisis.auc_con_ic(regs)
        t["t2"].append({"nombre": nombre, "T2": _resumen(regs), "auc": a, "auc_ic": (lo, hi), "tasa_si": _tasa_si(regs)})
    t["seleccion"] = ajuste["seleccion"]
    t["pareadas"] = {}
    for nombre in list(t2_e) + ["E0"]:
        t1 = t1_e.get(nombre, e0_t1)
        t2 = t2_e.get(nombre, refs[("E0", "T2")])
        t["pareadas"][nombre] = {"T1": _pareada(t1, refs[("C", "T1")]), "T2": _pareada(t2, refs[("C", "T2")])}
    return t


def a_markdown_ajuste_e(t: dict) -> str:
    L = ["# Punto 3 de revisión: ajuste del filtro E en desarrollo (antes de congelar)", "",
         f"Máquina: **{t['maquina']}**. Plantilla `{t['plantilla']}`. C de referencia `{t['config_c']}`. Umbrales calibrados: "
         f"μ = {t['mu']:.4f}, σ = {t['sigma']:.4f}. IC 95 % por bootstrap (10.000 remuestreos dentro de cada persona, semilla 0). "
         f"**E elegida por la regla: `{t['elegida']}`.**", "",
         "## Todas las configuraciones en T1 (d1 + d2, 400 preguntas)", "",
         "| Etapa | Configuración | k | Puntaje | Umbral | Capas | n | Acierto T1 | IC 95 % | Por persona | letra elegida (A/B/C/D) | Latencia s | T2 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in t["configuraciones"]:
        r, le = c["T1"], c["letra_elegida_t1"]
        letras = " / ".join(f"{100 * le[l]:.0f} %" for l in LETRAS)
        L.append(f"| {c['etapa']} | `{c['nombre']}`{' ★' if c['nombre'] == t['elegida'] else ''} | {c['k']} | {c['puntaje']} | {c['umbral'] or 'ninguno'} | "
                 f"{c['capas'] or 'todas'} ({c['n_capas']}) | {_celda(r)} | {letras} | {c['latencia_s']:.2f} | {'sí' if c['top3'] else '–'} |")
    e0, le = t["e0"], t["e0"]["letra_elegida_t1"]
    L.append(f"| – | `E0` (sin filtro){' ★' if t['elegida'] == 'E0' else ''} | – | – | – | todas (26) | {_celda(e0['T1'])} | "
             + " / ".join(f"{100 * le[l]:.0f} %" for l in LETRAS) + f" | {e0['latencia_s']:.2f} | sí |")
    ref = t["referencias"]
    L += ["", "Referencias en los mismos ítems (T1 / T2): " + "; ".join(
        f"{b} {_pct(ref[b]['T1']['acierto'])} / {_pct(ref[b]['T2']['acierto'])}" for b in ("A", "B", "C", "D", "E0")) + ".", "",
        "## T2, AUC y tasa de «sí» de las 3 mejores y de E0", "",
        "| Configuración | n | Acierto T2 | IC 95 % | Por persona | AUC | IC 95 % | «sí» si la nota existe | «sí» si nunca se guardó |", "|---|---|---|---|---|---|---|---|---|"]
    for r in t["t2"]:
        s = r["tasa_si"]
        L.append(f"| `{r['nombre']}` | {_celda(r['T2'])} | {r['auc']:.3f} | [{r['auc_ic'][0]:.3f}, {r['auc_ic'][1]:.3f}] | "
                 f"{_pct(s['si_cuando_guardada'])} | {_pct(s['si_cuando_no_guardada'])} |")
    a = t["auc_c"]
    L.append(f"| C `{t['config_c']}` (referencia) | {ref['C']['T2']['n']} | {_pct(ref['C']['T2']['acierto'])} | "
             f"[{_pct(ref['C']['T2']['ic'][0])}, {_pct(ref['C']['T2']['ic'][1])}] | – | {a['auc']:.3f} | [{a['ic'][0]:.3f}, {a['ic'][1]:.3f}] | – | – |")
    s = t["seleccion"]
    L += ["", "## Traza de la regla de selección y C2 en sus dos partes", "",
          "Regla (BITACORA.md, `daf0d5f` + corrección del 29 nov): entre las que cumplen en desarrollo (i) exactitud de T2 ≥ C − 5 puntos y "
          "(ii) AUC de T2 ≥ AUC de C − 0,05, la de mayor T1; si ninguna cumple, la de mayor T1; empate dentro de 0,5 puntos: menor k, luego "
          "menos capas; E0 compite.", "",
          f"C de referencia: exactitud T2 {s['referencia_c']['t2_pts']:.1f} %, AUC {s['referencia_c']['auc_t2']:.3f}.", "",
          "| Candidata | k | Capas | T1 | T2 | AUC T2 | (i) T2 − C (puntos) | (ii) AUC − AUC de C | C2 |", "|---|---|---|---|---|---|---|---|---|"]
    for f in s["candidatas"]:
        L.append(f"| `{f['nombre']}` | {f['k'] if f['k'] is not None else '–'} | {f['n_capas']} | {f['t1_pts']:.1f} | {f['t2_pts']:.1f} | "
                 f"{f['auc_t2']:.3f} | {f['dif_exactitud_t2_pts']:+.1f} {'✓' if f['cumple_i'] else '✗'} | {f['dif_auc_t2']:+.3f} "
                 f"{'✓' if f['cumple_ii'] else '✗'} | {'**cumple**' if f['cumple_c2'] else 'no cumple'} |")
    L += ["", f"- Cumplen C2: {', '.join(f'`{n}`' for n in s['cumplen_c2']) or 'ninguna'}. Regla aplicada: {s['regla']}.",
          f"- Mayor T1 del grupo: {s['mejor_t1_pts']:.1f} puntos; empatadas dentro de 0,5: {', '.join(f'`{n}`' for n in s['empatadas_en_t1'])}.",
          f"- **Gana `{s['ganadora']}`**: {s['motivo']}.", "",
          "## E − C pareado (puntos porcentuales)", "", "| Candidata | Examen | n | Puntos | IC 95 % |", "|---|---|---|---|---|"]
    for nombre, ex in t["pareadas"].items():
        for e, r in ex.items():
            L.append(f"| `{nombre}` | {e} | {r['n']} | {r['puntos']:+.1f} | [{r['ic'][0]:+.1f}, {r['ic'][1]:+.1f}] |")
    L += [""]
    return "\n".join(L) + "\n"
