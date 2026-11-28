"""Tabla de desarrollo A–D: siempre valores absolutos, con intervalo al 95 % por bootstrap."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from memoria_interna import bloques
from memoria_interna.estadistica import Medida, bootstrap_pareado, ic_bootstrap
from memoria_interna.plantillas import CANDIDATAS

MAQUINA = "iap-dev-01 (CPU, float32, 6 hilos)"
PERSONAS = ("d1", "d2")
EXAMENES = ("T1", "T2")
AZAR = {"T1": 0.25, "T2": 0.50}


def _leer(trabajo: bloques.Trabajo, raiz: Path) -> list[dict]:
    ruta = trabajo.ruta(raiz, "desarrollo")
    if not ruta.exists():
        raise FileNotFoundError(ruta)
    filas = (json.loads(l) for l in ruta.read_text().splitlines() if l.strip())
    return sorted(filas, key=lambda r: r["item_id"])


def _registros(raiz: Path, brazo: str, examen: str, plantilla: str, config: str | None = None) -> list[dict]:
    c = bloques.ConfigC.desde_nombre(config) if config else None
    out: list[dict] = []
    for p in PERSONAS:
        out += _leer(bloques.Trabajo(brazo, p, examen, plantilla, c), raiz)
    return out


def _medida(regs: list[dict]) -> Medida:
    return Medida(np.array([1.0 if r["acierto"] else 0.0 for r in regs]), np.array([r["persona"] for r in regs]))


def _resumen(regs: list[dict]) -> dict:
    acc, lo, hi = ic_bootstrap(_medida(regs))
    por = {}
    for p in PERSONAS:
        propios = [r["acierto"] for r in regs if r["persona"] == p]
        if propios:
            por[p] = {"n": len(propios), "acierto": float(np.mean(propios))}
    return {"n": len(regs), "acierto": acc, "ic": (lo, hi), "por_persona": por}


def _tasa_si(regs: list[dict]) -> dict:
    def si(rs):
        return float(np.mean([r["elegido"] == 0 for r in rs])) if rs else None

    return {
        "total": si(regs),
        "si_cuando_guardada": si([r for r in regs if r["correcta"] == 0]),
        "si_cuando_no_guardada": si([r for r in regs if r["correcta"] == 1]),
    }


def _costos(regs: list[dict]) -> dict:
    lat = [r["latencia_ms"] / 1000 for r in regs]
    proc = [r["tokens_procesados"] for r in regs if "tokens_procesados" in r]
    return {
        "n": len(regs),
        "tokens_prompt_media": float(np.mean([r["tokens_prompt"] for r in regs])),
        "tokens_procesados_media": float(np.mean(proc)) if proc else None,
        "latencia_s_media": float(np.mean(lat)),
        "latencia_s_mediana": float(np.median(lat)),
    }


def tabla_desarrollo(raiz: Path, plantilla: str, config_c: str, reglas: list | None = None) -> dict:
    datos: dict[tuple[str, str], list[dict]] = {}
    for brazo in ("A", "B", "D"):
        for e in EXAMENES:
            datos[(brazo, e)] = _registros(raiz, brazo, e, plantilla)
    for e in EXAMENES:
        datos[("C", e)] = _registros(raiz, "C", e, plantilla, config_c)
    for e in EXAMENES:
        referencia = [r["item_id"] for r in datos[("A", e)]]
        for brazo in ("B", "C", "D"):
            if [r["item_id"] for r in datos[(brazo, e)]] != referencia:
                raise ValueError(f"los brazos A y {brazo} no tienen los mismos ítems en {e}")
    t: dict = {"maquina": MAQUINA, "plantilla": plantilla, "config_c": config_c, "reglas": reglas}
    t["plantillas"] = [  # todas las candidatas con A y B en T1, no solo la ganadora
        {"nombre": p.nombre, "elegida": p.nombre == plantilla,
         "A": _resumen(_registros(raiz, "A", "T1", p.nombre)), "B": _resumen(_registros(raiz, "B", "T1", p.nombre))}
        for p in CANDIDATAS
    ]
    t["por_brazo"] = {b: {e: _resumen(datos[(b, e)]) for e in EXAMENES} for b in ("A", "B", "C", "D")}
    t["azar"] = {}
    for e in EXAMENES:
        r = t["por_brazo"]["A"][e]
        t["azar"][e] = {
            "azar": AZAR[e], "acierto_A": r["acierto"], "ic": r["ic"], "n": r["n"],
            "ic_incluye_el_azar": bool(r["ic"][0] <= AZAR[e] <= r["ic"][1]),
        }
    t["tasa_si_t2"] = {b: _tasa_si(datos[(b, "T2")]) for b in ("A", "B", "C", "D")}
    t["pareadas"] = {}
    for otro in ("A", "C"):
        t["pareadas"][f"B-{otro}"] = {}
        for e in EXAMENES:
            d, lo, hi = bootstrap_pareado(_medida(datos[("B", e)]), _medida(datos[(otro, e)]))
            t["pareadas"][f"B-{otro}"][e] = {"puntos": 100 * d, "ic": (100 * lo, 100 * hi), "n": len(datos[("B", e)])}
    t["configuraciones_c"] = []
    for c in bloques.configs_c():
        fila = {"nombre": c.nombre, "elegida": c.nombre == config_c,
                "T1": _resumen(_registros(raiz, "C", "T1", plantilla, c.nombre)), "T2": None}
        try:
            fila["T2"] = _resumen(_registros(raiz, "C", "T2", plantilla, c.nombre))
        except FileNotFoundError:
            pass
        t["configuraciones_c"].append(fila)
    todos = {b: [r for e in EXAMENES for r in datos[(b, e)]] for b in ("A", "B", "C", "D")}
    t["costos"] = {b: _costos(rs) for b, rs in todos.items()}
    d_regs = [r for r in todos["D"] if r.get("nota_en_ventana") is not None]
    t["d_ventana"] = {
        # por examen: mezclar T1 y T2 infla «dentro» (en T2 D dice «sí» a todo)
        e: {
            "dentro": _resumen([r for r in d_regs if r["examen"] == e and r["nota_en_ventana"]]),
            "fuera": _resumen([r for r in d_regs if r["examen"] == e and not r["nota_en_ventana"]]),
        }
        for e in EXAMENES
    } | {
        "aviso_t3": (
            "Al borrar 50 notas el prefijo de D pierde ~1.100 tokens y vuelve a caber en la ventana de "
            "4.096: el antes/después de D en T3 mezcla dos efectos (hay menos notas y las notas más "
            "viejas pasan a verse en las capas deslizantes)."
        ),
    }
    return t


PLAN = "docs/2026-11-27-plan-implementacion.md"
REGLA_PLANTILLA = (
    "Gana la plantilla con mayor exactitud de B en T1 de desarrollo (d1 + d2, 400 ítems). "
    "Empate: la primera de las cuatro candidatas."
)
REGLA_C = (
    "Gana la configuración de C (de las 12) con mayor exactitud en T1 de desarrollo (d1 + d2, 400 ítems). "
    "Empate exacto: se corre T2 de las empatadas y gana la mayor. Empate otra vez: menor n, luego bge-small "
    "antes que bge-base, luego sin prefijo de consulta."
)


def _git(raiz: Path, *args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=raiz).stdout


def _donde_quedo(raiz: Path, git, texto: str, ruta: str, donde: str) -> dict | None:
    """Primer commit (el más viejo) cuyo cambio introduce `texto` en `ruta`."""
    filas = [l for l in git(raiz, "log", "--format=%h %cI", f"-S{texto}", "--", ruta).splitlines() if l.strip()]
    if not filas:
        return None
    h, fecha = filas[-1].split(" ", 1)
    return {"donde": donde, "hash": h, "fecha": fecha}


def _regla_e_del_plan(raiz: Path) -> str:
    """Las etapas de la búsqueda y la regla de selección de E, literales como están en el plan."""
    lineas = (raiz / PLAN).read_text(encoding="utf-8").splitlines()
    ini = next(i for i, l in enumerate(lineas) if l.startswith("Búsqueda por etapas"))
    fin = next(i for i, l in enumerate(lineas) if l.startswith("Regla de selección, fija desde ahora"))
    return "\n".join(l for l in lineas[ini : fin + 1] if l.strip())


def reglas_de_seleccion(raiz: Path, git=None) -> list[dict]:
    """Reglas de plantilla, C y E con el commit donde quedó escrita cada una (el más viejo que la contiene)."""
    git = git or _git
    seleccion = "src/memoria_interna/seleccion.py"
    cs = [
        _donde_quedo(raiz, git, "Gana la de mayor exactitud de B", PLAN, "plan"),
        _donde_quedo(raiz, git, "def elegir_plantilla", seleccion, "código (seleccion.py)"),
        _donde_quedo(raiz, git, "Regla de la plantilla (`elegir_plantilla`)", "BITACORA.md", "bitácora"),
    ]
    cc = [
        _donde_quedo(raiz, git, "empate, mayor T2", PLAN, "plan"),
        _donde_quedo(raiz, git, "def elegir_c", seleccion, "código (seleccion.py)"),
        _donde_quedo(raiz, git, "Las 12 configuraciones de C (tercer factor", "BITACORA.md", "bitácora"),
    ]
    ce = [_donde_quedo(raiz, git, "Regla de selección, fija desde ahora", PLAN, "plan")]
    quitar = lambda xs: [x for x in xs if x]  # noqa: E731
    return [
        {"que": "plantilla", "regla": REGLA_PLANTILLA, "commits": quitar(cs)},
        {"que": "C", "regla": REGLA_C, "commits": quitar(cc)},
        {"que": "E", "regla": _regla_e_del_plan(raiz), "commits": quitar(ce)},
    ]


def _pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def _celda(r: dict) -> str:
    pp = " · ".join(f"{p} {_pct(v['acierto'])} (n={v['n']})" for p, v in r["por_persona"].items())
    return f"{r['n']} | {_pct(r['acierto'])} | [{_pct(r['ic'][0])}, {_pct(r['ic'][1])}] | {pp}"


def a_markdown(t: dict) -> str:
    L = [
        "# Tabla de desarrollo A–D",
        "",
        f"Máquina: **{t['maquina']}**. Plantilla: `{t['plantilla']}`. Configuración de C elegida: "
        f"`{t['config_c']}`. Personas de desarrollo d1 y d2. IC 95 % por bootstrap (10.000 remuestreos "
        "dentro de cada persona, semilla 0).",
        "",
        "## Elección de plantilla (A y B en T1 de desarrollo, las 4 candidatas; la elegida marcada con ★)",
        "",
        "| Plantilla | n | A | IC 95 % A | B | IC 95 % B | B por persona |",
        "|---|---|---|---|---|---|---|",
        *[
            f"| {'★ ' if p['elegida'] else ''}{p['nombre']} | {p['B']['n']} | {_pct(p['A']['acierto'])} | "
            f"[{_pct(p['A']['ic'][0])}, {_pct(p['A']['ic'][1])}] | {_pct(p['B']['acierto'])} | "
            f"[{_pct(p['B']['ic'][0])}, {_pct(p['B']['ic'][1])}] | "
            + " · ".join(f"{k} {_pct(v['acierto'])}" for k, v in p["B"]["por_persona"].items()) + " |"
            for p in t["plantillas"]
        ],
        "",
        "## Acierto por brazo y examen",
        "",
        "| Brazo | Examen | n | Acierto | IC 95 % | Por persona |",
        "|---|---|---|---|---|---|",
    ]
    for b, ex in t["por_brazo"].items():
        for e, r in ex.items():
            L.append(f"| {b} | {e} | {_celda(r)} |")
    L += ["", "## A frente al azar", ""]
    for e, a in t["azar"].items():
        incluye = "incluye" if a["ic_incluye_el_azar"] else "no incluye"
        L.append(
            f"- {e}: A = {_pct(a['acierto_A'])} (n={a['n']}), IC [{_pct(a['ic'][0])}, {_pct(a['ic'][1])}]; "
            f"azar = {_pct(a['azar'])}; el IC {incluye} el azar."
        )
    L += ["", "## Tasa de «sí» en T2", "", "| Brazo | Total | Si la nota existe | Si nunca se guardó |", "|---|---|---|---|"]
    for b, s in t["tasa_si_t2"].items():
        L.append(f"| {b} | {_pct(s['total'])} | {_pct(s['si_cuando_guardada'])} | {_pct(s['si_cuando_no_guardada'])} |")
    L += ["", "## Diferencias pareadas (puntos porcentuales)", "",
          "| Diferencia | Examen | n | Puntos | IC 95 % |", "|---|---|---|---|---|"]
    for par, ex in t["pareadas"].items():
        for e, r in ex.items():
            L.append(f"| {par} | {e} | {r['n']} | {r['puntos']:+.1f} | [{r['ic'][0]:+.1f}, {r['ic'][1]:+.1f}] |")
    L += ["", "## Las 12 configuraciones de C (la elegida marcada con ★)", "",
          "| Configuración | n T1 | T1 | IC T1 | Por persona T1 | T2 |", "|---|---|---|---|---|---|"]
    for c in t["configuraciones_c"]:
        t2 = "no corrida" if not c["T2"] else f"{_pct(c['T2']['acierto'])} (n={c['T2']['n']})"
        marca = "★ " if c["elegida"] else ""
        L.append(f"| {marca}{c['nombre']} | {_celda(c['T1'])} | {t2} |")
    L += ["", f"## Tokens de prompt y latencia (medidos en {t['maquina']})", "",
          "| Brazo | n | Tokens de prompt (media) | Tokens procesados (media) | Latencia s (media / mediana) |",
          "|---|---|---|---|---|"]
    for b, c in t["costos"].items():
        proc = "-" if c["tokens_procesados_media"] is None else f"{c['tokens_procesados_media']:.0f}"
        L.append(
            f"| {b} | {c['n']} | {c['tokens_prompt_media']:.0f} | {proc} | "
            f"{c['latencia_s_media']:.2f} / {c['latencia_s_mediana']:.2f} |"
        )
    w = t["d_ventana"]
    L += ["", "## D según la nota esté dentro o fuera de la ventana deslizante", "",
          "| Examen | Nota | n | Acierto | IC 95 % | Por persona |", "|---|---|---|---|---|---|"]
    for e in EXAMENES:
        for k in ("dentro", "fuera"):
            L.append(f"| {e} | {k} | {_celda(w[e][k])} |")
    L += ["", f"> {w['aviso_t3']}", ""]
    if t.get("reglas"):
        L += ["## Reglas de selección (fijadas antes de ver resultados; commit = donde quedó escrita)", ""]
        nombres = {"plantilla": "Plantilla", "C": "C", "E": "E"}
        for r in t["reglas"]:
            L += [f"### {nombres[r['que']]}", "", *[f"> {l}" for l in r["regla"].splitlines()], ""]
            L += [f"- {c['donde']}: commit `{c['hash']}` ({c['fecha']})" for c in r["commits"]] + [""]
    return "\n".join(L)
