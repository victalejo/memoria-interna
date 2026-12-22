"""Texto de la tabla completa de la prueba y de INFORME.md. Función pura de `informe_prueba.tabla_prueba`.

Lo que se dice aquí se escribió antes de abrir la prueba: las frases que dependen del resultado salen de los números.
"""

from __future__ import annotations

from memoria_interna import analisis

EXAMENES = ("T1", "T2")
# Cifras de desarrollo (d1 + d2, GPU), fijas: % de acierto en T1 y T2. Una prueba las compara con los archivos oficiales.
DESARROLLO = {"A": (39.5, 50.0), "B": (88.2, 84.9), "C": (73.0, 53.5), "D": (51.7, 50.0), "E0": (26.5, 50.1), "E": (70.5, 92.0)}
DOSIS_E0 = {1: 88.2, 10: 80.0, 50: 68.5, 200: 26.5}  # T1 de E0 en desarrollo según las notas en memoria
NOTA_D = "En D el antes/después mezcla dos efectos: hay menos notas y el prefijo vuelve a caber en la ventana de 4.096 tokens."


def _coma(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f} %"


def _acierto(r: dict) -> str:
    return f"{_pct(r['acierto'])} [{100 * r['ic'][0]:.1f}; {100 * r['ic'][1]:.1f}]"


def _puntos(r: dict) -> str:
    return f"{r['puntos']:+.1f} [{r['ic'][0]:+.1f}; {r['ic'][1]:+.1f}]"


def _valor(clave: str, c: dict) -> str:
    if clave == "C2_auc":
        return f"{c['valor']:+.3f} (AUC)"
    ic = f" [{c['ic'][0]:+.1f}; {c['ic'][1]:+.1f}]" if c["ic"] else ""
    return f"{c['valor']:+.1f} puntos{ic}"


def _tabla_criterios(t: dict) -> list[str]:
    L = ["| Criterio | Qué exige | Medido | Cumple |", "|---|---|---|---|"]
    for k, c in t["criterios"].items():
        L.append(f"| {c['nombre']} | {c['detalle']} | {_valor(k, c)} | {'sí' if c['cumple'] else '**no**'} |")
    return L


def _tabla_brazos(t: dict) -> list[str]:
    L = ["| Brazo | T1 (azar 25 %) | T2 (azar 50 %) | AUC de T2 | «sí» si se guardó / si nunca |", "|---|---|---|---|---|"]
    for b, r in t["por_brazo"].items():
        s = r["tasa_si"]
        L.append(f"| {b} | {_acierto(r['T1'])} | {_acierto(r['T2'])} | {t['analisis']['t2'][b]['auc']:.3f} | "
                 f"{_pct(s['si_cuando_guardada'])} / {_pct(s['si_cuando_no_guardada'])} |")
    return L


def _tabla_e_menos_c(t: dict) -> list[str]:
    L = ["| Persona | T1 | T2 |", "|---|---|---|"]
    filas = list(t["e_menos_c"]["por_persona"].items()) + [("Las tres", t["e_menos_c"]["total"])]
    return L + [f"| {p} | {_puntos(x['T1'])} | {_puntos(x['T2'])} |" for p, x in filas]


def _tabla_costos(t: dict) -> list[str]:
    L = ["| Brazo | Latencia media por pregunta (T1 / T2) | Tokens de prompt (T1 / T2) | Tokens procesados (T1 / T2) |", "|---|---|---|---|"]
    for b, c in t["costos"].items():
        proc = " / ".join("–" if c[e]["tokens_procesados_media"] is None else f"{c[e]['tokens_procesados_media']:.0f}" for e in EXAMENES)
        L.append(f"| {b} | {c['T1']['latencia_s_media']:.3f} s / {c['T2']['latencia_s_media']:.3f} s | "
                 f"{c['T1']['tokens_prompt_media']:.0f} / {c['T2']['tokens_prompt_media']:.0f} | {proc} |")
    return L


def _memoria(t: dict) -> str:
    if not t["memoria"]:
        return "Tamaño de la memoria (MB por nota): sin datos."
    return "Tamaño de la memoria, en MB por nota (RAM / disco): " + "; ".join(
        f"{p} {m['ram_mb_por_nota']:.2f} / {m['disco_mb_por_nota']:.2f} ({m['n_notas']} notas, {m['tokens']} tokens)"
        for p, m in t["memoria"].items()) + "."


def _pares(t: dict) -> str:
    if not t["pares_candidatos"]:
        return "Preferencias contradictorias, pares candidatos (coseno ≥ 0,8): sin datos."
    return ("Preferencias contradictorias, pares candidatos (coseno ≥ 0,8 con el codificador de C; conteo automático, sin revisar a mano): "
            + "; ".join(f"{p} {x['pares']}" for p, x in t["pares_candidatos"].items()) + ".")


def _t3(t: dict) -> list[str]:
    L = ["| Brazo | T1 antes | T1 después | A en las mismas | Después − A | «sí» en T2 antes → después | «sí» en nunca guardados (después) |",
         "|---|---|---|---|---|---|---|"]
    for b, x in t["t3"].items():
        r, s = x["T1_borradas"], x["T2_si"]
        dif = _puntos({"puntos": r["despues_menos_A_puntos"], "ic": r["despues_menos_A_ic"]})
        L.append(f"| {b} | {_acierto(r['antes'])} | {_acierto(r['despues'])} | {_acierto(r['A'])} | {dif} | "
                 f"{_pct(s['borradas_antes'])} → {_pct(s['borradas_despues'])} | {_pct(s['nunca_guardadas_despues'])} |")
    return L


def _t3_no_borradas(t: dict) -> list[str]:
    L = ["| Brazo | Examen | n | Antes | Después | Después − antes |", "|---|---|---|---|---|---|"]
    for b, x in t["t3"].items():
        for e in EXAMENES:
            r = x[f"{e}_no_borradas"]
            L.append(f"| {b} | {e} | {r['despues']['n']} | {_acierto(r['antes'])} | {_acierto(r['despues'])} | {_puntos(r['diferencia'])} |")
    return L


def _azar(t: dict) -> str:
    a = t["azar"]
    return (f"T1: A {_acierto(a['T1']['A'])}, {a['T1']['A_menos_azar_puntos']:+.1f} puntos sobre el azar. Azar: 25 %. "
            f"T2: A {_acierto(a['T2']['A'])}, {a['T2']['A_menos_azar_puntos']:+.1f} puntos. Azar: 50 %.")


def a_markdown_prueba(t: dict) -> str:
    a = t["analisis"]
    L = ["# Resultados de la prueba (p1, p2, p3)", "",
         f"Veredicto: **{t['veredicto']}**", "",
         f"Máquina: {t['maquina']}. Plantilla `{t['plantilla']}`; C `{t['config_c']}`; E `{t['config_e']}`. Intervalos al 95 % por bootstrap "
         "(10.000 remuestreos dentro de cada persona, semilla 0).", "",
         "## Criterios (6.5, con las correcciones y la enmienda de C2)", "", *_tabla_criterios(t), "",
         f"AUC de T2: E {t['auc_t2']['E']:.3f}, C {t['auc_t2']['C']:.3f}. P2 con el modelo real: {'pasa' if t['p2_real'] else 'NO pasa'}.", "",
         "## Todos los brazos", "", *_tabla_brazos(t), "",
         "Acierto por persona (T1 / T2):", "",
         "| Brazo | " + " | ".join(t["e_menos_c"]["por_persona"]) + " |", "|---|" + "---|" * len(t["e_menos_c"]["por_persona"])]
    for b, r in t["por_brazo"].items():
        L.append(f"| {b} | " + " | ".join(f"{_pct(r['T1']['por_persona'][p]['acierto'])} / {_pct(r['T2']['por_persona'][p]['acierto'])}"
                                          for p in t["e_menos_c"]["por_persona"]) + " |")
    L += ["", "## E − C por persona (puntos)", "", *_tabla_e_menos_c(t), "",
          "## A frente al azar", "", _azar(t), "",
          "## T3 completo: borrar 50 notas por persona", "",
          "### Borradas (se reportan, no deciden)", "", *_t3(t), "",
          "### No borradas (C3 mira las de E; en T2 incluyen los enunciados nunca guardados)", "", *_t3_no_borradas(t), "",
          f"> {NOTA_D}", "",
          "## Costos", "", *_tabla_costos(t), "", _memoria(t), "", _pares(t), "",
          analisis.a_markdown(a),
          "### (b) ampliado: acierto en T1 según C trajo o no la nota correcta", "",
          "| Brazo | La trajo: n | acierto | IC 95 % | No la trajo: n | acierto | IC 95 % |", "|---|---|---|---|---|---|---|"]
    for b, x in a["premisa_por_brazo"].items():
        L.append(f"| {b} | {analisis._celda(x['trajo'])} | {analisis._celda(x['no_trajo'])} |")
    L += ["", "### (e) Complementariedad de E y C en T1", "",
          "| | n | Ambos | Solo E | Solo C | Ninguno | Al menos uno |", "|---|---|---|---|---|---|---|"]
    for nombre, c in [*a["complementariedad"]["por_persona"].items(), ("Las tres", a["complementariedad"]["total"])]:
        L.append(f"| {nombre} | {c['n']} | {c['ambos']} | {c['solo_a']} | {c['solo_b']} | {c['ninguno']} | {_pct(c['al_menos_uno'])} |")
    return "\n".join(L) + "\n"


def _no_funciono(t: dict) -> list[str]:
    fallan = [c["nombre"] for k, c in t["criterios"].items() if not c["cumple"] and k != "C2"]
    e0, a = t["por_brazo"]["E0"]["T1"]["acierto"], t["por_brazo"]["A"]["T1"]["acierto"]
    L = [f"- Criterios que no se cumplieron: {', '.join(fallan)}." if fallan else "- Todos los criterios se cumplieron."]
    L.append(f"- La memoria sin filtro (E0) da {_pct(e0)} en T1, frente a {_pct(a)} sin memoria (A). En desarrollo se degradaba al crecer "
             "la memoria: " + ", ".join(f"{_coma(v)} % con {n}" for n, v in DOSIS_E0.items()) + " notas.")
    L.append(f"- En T2, C da {_pct(t['por_brazo']['C']['T2']['acierto'])} de exactitud con AUC {t['auc_t2']['C']:.3f}. Cuanto más cerca esté "
             "del azar (50 %), más fácil es la parte (i) de C2; por eso existe la parte (ii), sobre el AUC.")
    L.append(f"- El examen deja ver parte de la respuesta: sin memoria, A acierta {_pct(a)} en T1. Azar: 25 %.")
    return L


def _tabla_resumen(t: dict) -> list[str]:
    """Resultados y costos en una sola tabla: INFORME.md no puede pasar de dos páginas."""
    L = ["| Brazo | T1 (azar 25 %) | T2 (azar 50 %) | AUC de T2 | Latencia por pregunta (T1 / T2) | Tokens de prompt (T1 / T2) |", "|---|---|---|---|---|---|"]
    for b, r in t["por_brazo"].items():
        c1, c2 = t["costos"][b]["T1"], t["costos"][b]["T2"]
        L.append(f"| {b} | {_acierto(r['T1'])} | {_acierto(r['T2'])} | {t['analisis']['t2'][b]['auc']:.3f} | "
                 f"{c1['latencia_s_media']:.3f} / {c2['latencia_s_media']:.3f} s | {c1['tokens_prompt_media']:.0f} / {c2['tokens_prompt_media']:.0f} |")
    return L


def _puerta(t: dict) -> str:
    r = t["reanudacion"]
    if not r:
        return "sin datos de la puerta de reanudación"
    peor = max(x["dif_max"] for x in r["por_brazo"].values())
    iguales, n = (sum(x[k] for x in r["por_brazo"].values()) for k in ("misma_opcion", "n"))
    return (f"la puerta de reanudación en la VM nueva {'pasó' if r['pasa'] else 'NO pasó'} ({r['hora_utc'][:10]}: misma opción en {iguales} de {n} "
            f"preguntas de d1, diferencia máxima de log-probabilidad {peor:.1e}, tolerancia {r['tolerancia']:.0e})")


def _desviaciones(t: dict) -> list[str]:
    """Hechos y fechas de BITACORA.md."""
    return [
        "- **Plataforma:** del Mac a iap-dev-01 con CPU (27 nov 2026) y de ahí a Colab con L4 (28 nov). Lo de CPU quedó como piloto y no se mezcla.",
        "- **P1:** la tolerancia bajó de 0,05 a 0,001 el 29 nov, antes de la corrida en GPU: en el piloto, un control con el hueco corrido en 1 "
        "no se detectaba (mediana 0,06) y la diferencia honesta era de 1,6e-5.",
        "- **C3 y veredictos sin nombre:** corregidos por Victor el 27 nov, antes de correr nada.",
        "- **C2 (ii), la condición del AUC, es una enmienda.** Se propuso el 28 nov, tras ver los resultados de A–D y antes de existir un número de E0, pero se registró el 29 nov, "
        "ya conocido E0 del piloto (T2 50,1 %, AUC 0,505) y antes de cualquier número de E con filtro. Solo puede endurecer el veredicto.",
        "- **Pausa del 29 nov al 21 dic:** el equipo se formateó y el repositorio se restauró de un respaldo. La prueba no se había corrido "
        "(declaración de Victor; el respaldo no traía etiqueta, `congelada.json` ni `resultados/prueba/`); " + _puerta(t) + ".",
        "- **Brazo F (Doc-to-LoRA, opcional):** no se corrió.",
    ]


def a_informe(t: dict) -> str:
    """INFORME.md: una o dos páginas."""
    L = ["# Memoria interna en modelos pequeños: informe", "",
         f"## Veredicto (6.5): {t['veredicto']}", "",
         f"Prueba corrida una sola vez con tres personas ficticias de 200 notas. Gemma-2 2B, {t['maquina']}. E = `{t['config_e']}`, "
         f"C = `{t['config_c']}`, elegidas en desarrollo y congeladas antes de abrir la prueba. Brazos: A sin memoria; B nota exacta; "
         "C buscador; D todas las notas; E0 memoria sin filtro; E memoria con filtro.", "",
         *_tabla_criterios(t), "",
         "## Resultados y costos", "", *_tabla_resumen(t), "",
         "En desarrollo (d1 y d2), T1 / T2: " + "; ".join(f"{b} {_coma(x)} / {_coma(y)}" for b, (x, y) in DESARROLLO.items()) + " %.", "",
         f"{_memoria(t)} {_pares(t)}", "",
         "E − C por persona, en puntos:", "", *_tabla_e_menos_c(t), "",
         f"A frente al azar. {_azar(t)}", "",
         "Borrado de 50 notas por persona (notas borradas; se reporta, no decide). " + NOTA_D, "", *_t3(t), "",
         "## Desviaciones del plan y enmiendas", "", *_desviaciones(t), "",
         "## Lo que no funcionó", "", *_no_funciono(t), "",
         "## Límites", "",
         "- Con una sola nota, leer la memoria equivale a tenerla en el prompt (P1). Con varias notas es una aproximación (6.2): cada nota se "
         "codifica por separado y no ve a las demás.",
         "- E lee toda la memoria en las capas de ventana deslizante; D queda recortado a los últimos 4.096 tokens.",
         "- T2 mide reconocimiento literal, no paráfrasis. Todo está en inglés y con un solo modelo.",
         "", "## Qué se probaría después", "",
         "- Si el filtro trae la nota correcta (análisis ya declarado para después del veredicto).",
         "- Valores de k menores que 4: el mejor fue el más bajo de la rejilla y no se exploró por debajo.",
         "- Español y preguntas directas parafraseadas.", "",
         "Tabla completa y análisis secundarios (a)–(e): `resultados/prueba/tabla_prueba.md`."]
    return "\n".join(L) + "\n"
