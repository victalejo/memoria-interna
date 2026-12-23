"""Preguntas nuevas para el selector (BITACORA.md, 2026-12-23): 660, que se suman a las 600 de `entrenamiento/` sin cambiarlas.

  entrenamiento_2/fuente/literales/<tema>.txt  8 preguntas por cada uno de los 30 temas de siempre y de los 15 nuevos;
                                               las dos notas comparten alguna palabra de contenido con la pregunta
  entrenamiento_2/fuente/deducir/<tema>.txt    20 preguntas por cada tema nuevo; casi ninguna comparte palabras

El formato de cada línea es el de `entrenamiento_datos.py`.

  entrenamiento2_datos.py            comprueba y escribe los archivos de `entrenamiento_2/`; 1 si hay fallos
  entrenamiento2_datos.py --vectores además compara por significado, con qwen3-embedding (en la GPU de Colab)

Contra el examen, que está cerrado, solo se cuentan choques: ningún texto ni id suyo sale de aquí.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import entrenamiento_datos as ed
import lectura_preguntas as lp
import pares_examen as pe

CARPETA = Path(__file__).resolve().parent / "entrenamiento_2"
FUENTE = CARPETA / "fuente"
DATOS, CIEGAS, CLAVE, INFORME = (CARPETA / f"{n}.json" for n in ("preguntas", "ciegas", "clave_ciegas", "comprobacion"))
TRAMPAS_NO = CARPETA / "trampas_descartadas.txt"  # «pregunta nota»: comparten la palabra, pero a mano se vio que la nota sí serviría
SEMILLA = 20261226
CLASES = {"literales": "literal", "deducir": "deducir"}
N_TEMAS_NUEVOS, POR_TEMA = 15, {"literal": 8, "deducir": 20}
SIN_MIN = 18  # de las 20 de deducir de cada tema
PALABRAS, MAX_MOLDE, MIN_TRAMPA, N_CIEGAS = (6, 25), 0.30, 0.50, 40
MOLDE = re.compile(r", (and|but) ")


def leer_fuente(carpeta: Path = FUENTE) -> dict:
    """Todas las preguntas nuevas. Los ids no chocan con los 600: «pets-lit-01», «weddings-ded-01»."""
    pares = []
    for sub, clase in CLASES.items():
        for p in ed.leer_fuente(carpeta / sub)["pares"]:
            pares.append({k: v for k, v in p.items() if k != "parte"} | {"id": f"{p['tema']}-{clase[:3]}-{p['id'][-2:]}", "clase": clase})
    return {"pares": pares, "relleno": []}


def _singular(palabra: str) -> str:
    return palabra[:-1] if len(palabra) > 3 and palabra.endswith("s") and not palabra.endswith("ss") else palabra


def mismas_palabras(a: str, b: str) -> set[str]:
    """Palabras de contenido que están en los dos textos, salvo el plural. Más estricto que `pe.compartidas`, que junta «star» con «staring»."""
    x, y = ({_singular(w) for w in re.findall(r"[^\W_]+", s.lower().replace("’", "'")) if w not in pe._VACIAS and len(w) > 2} for s in (a, b))
    return x & y


def descartadas(ruta: Path = TRAMPAS_NO) -> set[tuple[str, str]]:
    return {tuple(l.split()) for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()} if ruta.exists() else set()


def trampas(pares, no: set[tuple[str, str]] = frozenset()) -> dict[str, dict]:
    """pregunta literal -> nota de OTRA pregunta que comparte con ella una palabra que también comparten sus dos notas.
    Se prefiere una nota de otro tema: es más seguro que no sirva para responderla."""
    notas = [(p["id"], p["tema"], m, p[f"nota_{m}"]) for p in pares for m in pe.MITADES]
    out = {}
    for p in (p for p in pares if p["clase"] == "literal"):
        propias = mismas_palabras(p["nota_x"], p["pregunta"]) & mismas_palabras(p["nota_y"], p["pregunta"])
        cand = []
        for i, tema, m, texto in notas:
            if i != p["id"] and (p["id"], f"{i}/{m}") not in no and (c := mismas_palabras(texto, p["pregunta"]) & propias):
                cand.append((tema == p["tema"], -len(c), f"{i}/{m}", sorted(c)))
        if cand:
            mismo, _, i, c = min(cand)
            out[p["id"]] = {"nota": i, "palabras": c, "mismo_tema": mismo}
    return out


def fallos_del_par(p: Mapping) -> list[str]:
    """Las reglas de siempre, con otro largo de nota y la de la clase."""
    f = [x for x in pe.fallos_del_par(p) if not re.fullmatch(r"nota [xy]: \d+ palabras", x)]
    for m in pe.MITADES:
        if not PALABRAS[0] <= (n := len(p[f"nota_{m}"].split())) <= PALABRAS[1]:
            f.append(f"nota {m}: {n} palabras")
        if p["clase"] == "literal" and not pe.compartidas(p[f"nota_{m}"], p["pregunta"]):
            f.append(f"nota {m}: no comparte nada con la pregunta")
    return f


def comprobar(datos: Mapping, viejas: Mapping, examen: Mapping, diagnostico: Mapping, no: set = frozenset()) -> dict:
    pares, temas_viejos = datos["pares"], {p["tema"] for p in viejas["pares"]}
    por_par = {p["id"]: f for p in pares if (f := fallos_del_par(p))}
    cuenta, temas = Counter((p["tema"], p["clase"]) for p in pares), {p["tema"] for p in pares}
    nuevos, generales = temas - temas_viejos, []
    if len(nuevos) != N_TEMAS_NUEVOS or not temas_viejos <= temas:
        generales.append(f"{len(nuevos)} temas nuevos y {len(temas & temas_viejos)} de siempre")
    esperado = {(t, "literal"): POR_TEMA["literal"] for t in temas} | {(t, "deducir"): POR_TEMA["deducir"] for t in nuevos}
    if mal := {f"{t} {c}": n for (t, c), n in (cuenta | {k: cuenta[k] for k in esperado}).items() if n != esperado.get((t, c), 0)}:
        generales.append(f"cantidades: {mal}")
    sin = {t: sum(not lp.comparte(p) for p in pares if p["tema"] == t and p["clase"] == "deducir") for t in sorted(nuevos)}
    if mal := {t: n for t, n in sin.items() if n < SIN_MIN}:
        generales.append(f"de deducir con demasiadas palabras compartidas: {mal}")
    notas = [p[f"nota_{m}"] for p in pares for m in pe.MITADES]
    molde = sum(bool(MOLDE.search(n)) for n in notas) / max(len(notas), 1)
    if molde > MAX_MOLDE:
        generales.append(f"molde repetido en {molde:.1%} de las notas")
    tr, literales = trampas(pares, no), sum(p["clase"] == "literal" for p in pares)
    if len(tr) < MIN_TRAMPA * literales:
        generales.append(f"solo {len(tr)} trampas en {literales} literales")
    dentro, con_600, con_diag, con_examen, mias = [], [], [], {}, set()
    propios, de_v, de_d, de_e = (ed.textos(x) for x in (datos, viejas, diagnostico, examen))
    for clase, maximo in ed.MAXIMOS.items():
        n = propios[clase]
        dentro += [(clase, n[i][0], n[j][0], s, n[i][1], n[j][1]) for i, j, s in ed.choques(n, None, maximo)]
        con_600 += [(clase, n[i][0], de_v[clase][j][0], s, n[i][1], de_v[clase][j][1]) for i, j, s in ed.choques(n, de_v[clase], maximo)]
        con_diag += [(clase, n[i][0], de_d[clase][j][0], s, n[i][1], de_d[clase][j][1]) for i, j, s in ed.choques(n, de_d[clase], maximo)]
        ce = ed.choques(n, de_e[clase], maximo)
        con_examen[clase] = len(ce)
        mias |= {(clase, n[i][0]) for i, _, _ in ce}
    largos = sorted(len(n.split()) for n in notas)
    return {"pares": len(pares), "con_las_anteriores": len(pares) + len(viejas["pares"]), "clases": dict(Counter(p["clase"] for p in pares)), "temas": len(temas), "temas_nuevos": sorted(nuevos),
            "deducir_sin_palabras_comunes": sin, "molde": round(molde, 4), "palabras_por_nota": [largos[0], largos[len(largos) // 2], largos[-1]] if largos else [],
            "trampas": len(tr), "trampas_de_otro_tema": sum(not t["mismo_tema"] for t in tr.values()), "por_par": por_par, "generales": generales,
            "dentro": dentro, "con_las_600": con_600, "con_diagnostico": con_diag, "choques_con_examen": con_examen, "mias_con_examen": sorted(mias)}


def pasa(r: Mapping) -> bool:
    return not (r["por_par"] or r["generales"] or r["dentro"] or r["con_las_600"] or r["con_diagnostico"] or any(r["choques_con_examen"].values()))


def por_significado(datos: Mapping, viejas: Mapping, examen: Mapping, diagnostico: Mapping, codificar) -> dict:
    """La comprobación de siempre y, además, contra las 600: el diagnóstico de esa segunda pasada son ellas."""
    r = ed.por_significado(datos, examen, diagnostico, codificar)
    return r | {"con_las_600": ed.por_significado(datos, {"pares": [], "relleno": []} | {"pares": viejas["pares"][:1]}, viejas, codificar)["diagnostico"]}


def copia_ciega(datos: Mapping) -> tuple[list[dict], dict]:
    """40 literales y 40 de deducir al azar, mezcladas, con sus dos notas y sus opciones en orden sorteado; la clave va aparte."""
    rng = random.Random(f"{SEMILLA}:ciegas")
    elegidas = [p for c in POR_TEMA for p in rng.sample(sorted((p for p in datos["pares"] if p["clase"] == c), key=lambda p: p["id"]), N_CIEGAS)]
    rng.shuffle(elegidas)
    entradas, clave = [], {}
    for n, p in zip(rng.sample(range(16**5, 16**6), len(elegidas)), elegidas):
        notas, ops = rng.sample(pe.MITADES, 2), rng.sample(range(4), 4)
        entradas.append({"id": f"{n:x}", "pregunta": p["pregunta"], "nota_1": p[f"nota_{notas[0]}"], "nota_2": p[f"nota_{notas[1]}"],
                         "opciones": {l: p["opciones"][i] for l, i in zip(pe.LETRAS, ops)}})
        clave[f"{n:x}"] = {"pregunta": p["id"], "clase": p["clase"], **{f"nota_{k + 1}": pe.LETRAS[ops.index(p[f"correcta_{m}"])] for k, m in enumerate(notas)}}
    return entradas, clave


def main() -> int:
    datos, viejas, examen, diagnostico = leer_fuente(), pe.leer(ed.DATOS), pe.leer(pe.CANDIDATAS), pe.leer(lp.CANDIDATAS)
    no = descartadas()
    r = comprobar(datos, viejas, examen, diagnostico, no)
    bien = pasa(r)
    if "--vectores" in sys.argv:
        import selectores as se

        r["significado"] = por_significado(datos, viejas, examen, diagnostico, se.QwenEmbedding("cuda" if se.torch.cuda.is_available() else "cpu").documentos)
        s = r["significado"]
        bien = bien and not (s["dentro"] or s["con_las_600"] or s["diagnostico"] or any(s["examen"].values()))
    print(json.dumps(r, indent=1, ensure_ascii=False))
    if not bien:
        return 1
    tr = trampas(datos["pares"], no)
    datos = datos | {"pares": [p | ({"trampa": tr.get(p["id"])} if p["clase"] == "literal" else {}) for p in datos["pares"]]}
    ciegas, clave = copia_ciega(datos)
    for ruta, x in ((DATOS, datos), (CIEGAS, ciegas), (CLAVE, clave), *([(INFORME, r)] if "significado" in r else [])):
        ruta.write_text(pe.volcar(x), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
