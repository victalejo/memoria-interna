"""Tabla de desarrollo A–D: siempre valores absolutos, con intervalo al 95 % por bootstrap."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from memoria_interna import analisis, bloques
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


def _maquina(datos: dict) -> str:
    """Etiqueta de la máquina donde se midió, sacada de los propios registros (campo `gpu` si existe)."""
    gpus = {r["gpu"] for regs in datos.values() for r in regs if r.get("gpu")}
    if len(gpus) > 1:
        raise ValueError(f"los registros mezclan GPU distintas: {sorted(gpus)}")
    return f"Colab ({gpus.pop()}, float32)" if gpus else MAQUINA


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
    t: dict = {"maquina": _maquina(datos), "plantilla": plantilla, "config_c": config_c, "reglas": reglas}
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


def _recuperadas_c(raiz: Path, config_c: str) -> dict | None:
    ruta = raiz / "resultados" / "desarrollo" / f"C__{config_c}" / "recuperadas.json"
    return json.loads(ruta.read_text()) if ruta.exists() else None


def tabla_e0(raiz: Path, plantilla: str, config_c: str) -> dict:
    """P1–P4 reales con sus controles, E0 en desarrollo, E0 − C y E0 − D pareados y los análisis secundarios."""
    ruta = raiz / "resultados" / "verificacion" / "p1_p4_reales.json"
    if not ruta.exists():
        raise FileNotFoundError(ruta)
    datos = {}
    for brazo, cfg in (("A", None), ("B", None), ("C", config_c), ("D", None), ("E0", None)):
        for e in EXAMENES:
            datos[(brazo, e)] = _registros(raiz, brazo, e, plantilla, cfg)
    for e in EXAMENES:
        referencia = [r["item_id"] for r in datos[("A", e)]]
        for brazo in ("B", "C", "D", "E0"):
            if [r["item_id"] for r in datos[(brazo, e)]] != referencia:
                raise ValueError(f"los brazos A y {brazo} no tienen los mismos ítems en {e}")
    t: dict = {"maquina": _maquina(datos), "plantilla": plantilla, "config_c": config_c,
               "p1_p4": json.loads(ruta.read_text())}
    t["e0"] = {e: _resumen(datos[("E0", e)]) for e in EXAMENES}
    t["tasa_si_t2"] = {b: _tasa_si(datos[(b, "T2")]) for b in ("A", "B", "C", "D", "E0")}
    t["pareadas"] = {}
    for otro in ("C", "D"):
        t["pareadas"][f"E0-{otro}"] = {}
        for e in EXAMENES:
            d, lo, hi = bootstrap_pareado(_medida(datos[("E0", e)]), _medida(datos[(otro, e)]))
            t["pareadas"][f"E0-{otro}"][e] = {"puntos": 100 * d, "ic": (100 * lo, 100 * hi), "n": len(datos[("E0", e)])}
    t["costos"] = {b: _costos([r for e in EXAMENES for r in datos[(b, e)]]) for b in ("A", "B", "C", "D", "E0")}
    brazos_ = ("A", "B", "C", "D", "E0")
    t["analisis"] = analisis.analisis_completo(
        {b: datos[(b, "T1")] for b in brazos_}, {b: datos[(b, "T2")] for b in brazos_}, _recuperadas_c(raiz, config_c)
    )
    return t


def a_markdown_e0(t: dict) -> str:
    p = t["p1_p4"]
    L = ["# P1–P4 reales y E0 en desarrollo", "",
         f"Máquina: **{t['maquina']}**. Plantilla: `{t['plantilla']}`. C de referencia: `{t['config_c']}`. "
         "IC 95 % por bootstrap (10.000 remuestreos dentro de cada persona, semilla 0).", "",
         f"## P1–P4 reales (d1, {p['n_items']} ítems; tolerancia de P2–P4 {p['tolerancia']:.2f}, de P1 {p.get('tolerancia_p1', p['tolerancia']):g}, d prompt-entero/caché = "
         f"{p['d_prompt_vs_cache']:.2g})", "",
         f"Resultado: **{'PASAN' if p['pasa'] else 'NO PASAN'}**; controles negativos "
         f"{'detectados todos' if p['controles_detectados'] else 'NO TODOS detectados (ver abajo)'}.", ""]
    L += [f"- **P1** {'pasa' if p['P1']['pasa'] else 'NO PASA'}: diferencia honesta máxima {p['P1']['dif_honesta_max']:.3g}; "
          f"misma opción {p['P1']['misma_opcion']}."]
    for nombre, c in p["P1"]["controles"].items():
        L.append(f"  - control {nombre}: supera la tolerancia en {c['items_sobre_tolerancia']}/{c['n']} ítems "
                 f"(mediana {c['mediana_dif']:.3g}, {c['razon_mediana_sobre_honesta']:.3g}× la honesta): "
                 f"{'detectado' if c['detectado'] else 'NO detectado'}.")
    L += [f"- **P2** {'pasa' if p['P2']['pasa'] else 'NO PASA'}: tensores {'iguales' if p['P2']['tensores_iguales'] else 'DISTINTOS'}, "
          f"logits iguales bit a bit {p['P2']['logits_iguales_bit_a_bit']}, repetible {p['P2']['repetible']}.",
          f"  - control ({p['P2']['control']['descripcion']}): logits distintos {p['P2']['control']['logits_distintos']}: "
          f"{'detectado' if p['P2']['control']['detectado'] else 'NO detectado'}.",
          f"- **P3** {'pasa' if p['P3']['pasa'] else 'NO PASA'}: memoria vacía igual a la original bit a bit {p['P3']['iguales_bit_a_bit']}.",
          f"  - control (con una nota en memoria): logits distintos {p['P3']['control']['logits_distintos']}, supera la tolerancia en "
          f"{p['P3']['control']['items_sobre_tolerancia']}/{p['P3']['control']['n']}: "
          f"{'detectado' if p['P3']['control']['detectado'] else 'NO detectado'}.",
          f"- **P4** {'pasa' if p['P4']['pasa'] else 'NO PASA'}: filtro neutro igual a E0 bit a bit {p['P4']['iguales_bit_a_bit']} "
          f"(memoria de {p['P4']['tokens_en_memoria']} tokens), E0 repetible {p['P4']['repetible']}.",
          f"  - control ({p['P4']['control']['descripcion']}): logits distintos {p['P4']['control']['logits_distintos']}: "
          f"{'detectado' if p['P4']['control']['detectado'] else 'NO detectado'}.", ""]
    L += ["## E0 en desarrollo", "", "| Examen | n | Acierto | IC 95 % | Por persona |", "|---|---|---|---|---|"]
    for e, r in t["e0"].items():
        L.append(f"| {e} | {_celda(r)} |")
    L += ["", "## Diferencias pareadas (puntos porcentuales)", "", "| Diferencia | Examen | n | Puntos | IC 95 % |", "|---|---|---|---|---|"]
    for par, ex in t["pareadas"].items():
        for e, r in ex.items():
            L.append(f"| {par} | {e} | {r['n']} | {r['puntos']:+.1f} | [{r['ic'][0]:+.1f}, {r['ic'][1]:+.1f}] |")
    L += ["", "## Tasa de «sí» en T2", "", "| Brazo | Total | Si la nota existe | Si nunca se guardó |", "|---|---|---|---|"]
    for b, s in t["tasa_si_t2"].items():
        L.append(f"| {b} | {_pct(s['total'])} | {_pct(s['si_cuando_guardada'])} | {_pct(s['si_cuando_no_guardada'])} |")
    L += ["", f"## Tokens de prompt y latencia (medidos en {t['maquina']})", "",
          "| Brazo | n | Tokens de prompt (media) | Tokens procesados (media) | Latencia s (media / mediana) |", "|---|---|---|---|---|"]
    for b, c in t["costos"].items():
        proc = "-" if c["tokens_procesados_media"] is None else f"{c['tokens_procesados_media']:.0f}"
        L.append(f"| {b} | {c['n']} | {c['tokens_prompt_media']:.0f} | {proc} | {c['latencia_s_media']:.2f} / {c['latencia_s_mediana']:.2f} |")
    L += [""]
    return "\n".join(L) + "\n" + analisis.a_markdown(t["analisis"], "Análisis secundarios (A–D y E0; no deciden el veredicto)")


from memoria_interna.verificacion import TOLERANCIA_P1  # noqa: E402  (la comprobación «1 nota = B» usa la tolerancia de P1)

NS_DIAGNOSTICO = (1, 10, 50, 200)
LETRAS = ("A", "B", "C", "D")


def _t1_diag(raiz: Path, brazo: str, plantilla: str, n: int | None = None) -> list[dict]:
    out: list[dict] = []
    for p in PERSONAS:
        out += _leer(bloques.Trabajo(brazo, p, "T1", plantilla, n_notas=n), raiz)
    return out


def tabla_diagnostico_e0(raiz: Path, plantilla: str) -> dict:
    """Diagnóstico secundario de E0 (declarado el 2026-11-28): T1 con 1, 10, 50 y 200 notas en memoria, la correcta
    siempre incluida. Solo desarrollo; no decide el veredicto ni la selección de E."""
    por_n = {n: _t1_diag(raiz, "E0N", plantilla, n) for n in NS_DIAGNOSTICO}
    refs = {b: _t1_diag(raiz, b, plantilla) for b in ("A", "B", "E0")}
    ids = [r["item_id"] for r in refs["A"]]
    for nombre, regs in list(por_n.items()) + list(refs.items()):
        if [r["item_id"] for r in regs] != ids:
            raise ValueError(f"{nombre}: no tiene los mismos ítems que A en T1")
    t: dict = {"maquina": _maquina({**{f"n{n}": r for n, r in por_n.items()}, **refs}), "plantilla": plantilla}
    t["por_n"] = []
    for n, regs in por_n.items():
        cuenta = {LETRAS[k]: sum(1 for r in regs if r["elegido"] == k) for k in range(4)}
        t["por_n"].append({"n_notas": n, "resumen": _resumen(regs), "letra_elegida": cuenta,
                           "notas_en_memoria_media": float(np.mean([r.get("memoria_notas", 0) for r in regs]))})
    t["referencias"] = {b: _resumen(regs) for b, regs in refs.items()}
    uno, b = por_n[1], refs["B"]
    con_margen = misma = dentro = 0
    dif_max = 0.0
    for r1, rb in zip(uno, b):
        d = max(abs(x - y) for x, y in zip(r1["logprobs"], rb["logprobs"]))
        dif_max = max(dif_max, d)
        dentro += d <= TOLERANCIA_P1
        if round(sorted(rb["logprobs"], reverse=True)[0] - sorted(rb["logprobs"], reverse=True)[1], 9) > TOLERANCIA_P1:
            con_margen += 1
            misma += r1["elegido"] == rb["elegido"]
    t["n1_contra_b"] = {"items": len(uno), "items_con_margen": con_margen, "misma_opcion": misma,
                        "dif_logprob_max": dif_max, "tolerancia": TOLERANCIA_P1,
                        "superan_tolerancia": len(uno) - int(dentro)}
    t["n200_contra_e0"] = {
        "items": len(ids),
        "identicos_bit_a_bit": sum(1 for r2, r0 in zip(por_n[200], refs["E0"])
                                   if r2["logprobs"] == r0["logprobs"] and r2["elegido"] == r0["elegido"]),
    }
    return t


def a_markdown_diagnostico(t: dict) -> str:
    L = ["# Diagnóstico secundario de E0: notas en memoria (T1, desarrollo)", "",
         f"Máquina: **{t['maquina']}**. Plantilla: `{t['plantilla']}`. E0 = memoria entera, **sin filtro**. En cada pregunta la "
         "memoria incluye siempre la nota correcta; las demás, al azar con semilla y anidadas. Es descriptivo: **no decide el "
         "veredicto ni la selección de E**. IC 95 % por bootstrap (10.000 remuestreos dentro de cada persona, semilla 0).", "",
         "## Acierto por número de notas en memoria", "",
         "| Notas | n | Acierto | IC 95 % | Por persona | letra elegida (A / B / C / D) |", "|---|---|---|---|---|---|"]
    for r in t["por_n"]:
        res, c = r["resumen"], r["letra_elegida"]
        letras = " / ".join(f"{100 * c[l] / res['n']:.0f} %" for l in LETRAS)
        etiqueta = "1 nota" if r["n_notas"] == 1 else f"{r['n_notas']} notas"
        L.append(f"| {etiqueta} | {_celda(res)} | {letras} |")
    L += ["", "Referencias en los mismos ítems: " + "; ".join(
        f"{b} {_pct(v['acierto'])} (IC [{_pct(v['ic'][0])}, {_pct(v['ic'][1])}])" for b, v in t["referencias"].items()) + ".", ""]
    u = t["n1_contra_b"]
    L += ["## Comprobaciones del mecanismo", "",
          f"- **1 nota contra B** (es P1): misma opción en {u['misma_opcion']} de {u['items_con_margen']} ítems con margen de B > {u['tolerancia']:g}; "
          f"diferencia máxima de log-probabilidad {u['dif_logprob_max']:.3g}; **{u['superan_tolerancia']} de {u['items']} ítems superan la tolerancia de P1 ({u['tolerancia']:g})**"
          f"{' → LA COMPROBACIÓN FALLA' if u['superan_tolerancia'] or u['misma_opcion'] != u['items_con_margen'] else ''}.",
          f"- **200 notas contra E0 de T1**: idénticos bit a bit en {t['n200_contra_e0']['identicos_bit_a_bit']} de {t['n200_contra_e0']['items']} ítems "
          "(comprueba que el mecanismo de subconjuntos no cambia nada con la memoria entera).", ""]
    return "\n".join(L) + "\n"
