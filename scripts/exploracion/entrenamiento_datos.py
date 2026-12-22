"""Preguntas para entrenar y validar un selector: lectura, comprobaciones, reparto por tema, memorias de validación y copia ciega.

Las preguntas se escriben en `entrenamiento/fuente/<tema>.txt`, una por línea:
  pregunta | nota x | nota y | correcta de x | correcta de y | otra opción | otra opción
`ajenas.txt` lleva las notas ajenas de la validación, una por línea.

  entrenamiento_datos.py            comprueba y escribe los archivos de `entrenamiento/`; 1 si hay fallos
  entrenamiento_datos.py --vectores además compara por significado, con qwen3-embedding

Contra el examen, que está cerrado, solo se cuentan choques: ningún texto ni id suyo sale de aquí.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import lectura_preguntas as lp
import pares_examen as pe
from memoria_interna.prefeval import normalizar

CARPETA = Path(__file__).resolve().parent / "entrenamiento"
FUENTE = CARPETA / "fuente"
DATOS, MEMORIAS, CIEGAS, CLAVE, INFORME = (CARPETA / f"{n}.json" for n in ("preguntas", "memorias_validacion", "ciegas", "clave_ciegas", "comprobacion"))
SEMILLA = 20261225
VALIDACION = ("pets", "health", "crafts", "paperwork", "caring_for_elders")
N_TRAIN, N_VAL, POR_TEMA, N_AJENAS, N_CIEGAS = 500, 100, 20, 100, 60
SIN_MIN = 0.70  # fracción mínima de preguntas en que ninguna nota comparte palabras de contenido con ellas
MAX_NOTA, MAX_CON_OPCIONES, MAX_PREGUNTA = 0.5, 0.5, 0.6  # palabras de contenido comunes / totales
MAX_COSENO = 0.90  # qwen3-embedding, los dos textos como documento


def leer_fuente(carpeta: Path = FUENTE) -> dict:
    preguntas = []
    for ruta in sorted(carpeta.glob("*.txt")):
        if ruta.stem == "ajenas":
            continue
        for k, linea in enumerate(l for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()):
            campos = [c.strip() for c in linea.split("|")]
            if len(campos) != 7:
                raise ValueError(f"{ruta.name}, pregunta {k + 1}: {len(campos)} campos")
            q, x, y, *ops = campos
            preguntas.append({"id": f"{ruta.stem}-{k + 1:02d}", "tema": ruta.stem, "parte": "validacion" if ruta.stem in VALIDACION else "entrenamiento",
                              "pregunta": q, "opciones": ops, "nota_x": x, "nota_y": y, "correcta_x": 0, "correcta_y": 1})
    ajenas = carpeta / "ajenas.txt"
    notas = [l.strip() for l in ajenas.read_text(encoding="utf-8").splitlines() if l.strip()] if ajenas.exists() else []
    return {"pares": preguntas, "relleno": [{"id": f"ajena-{k + 1:03d}", "nota": n} for k, n in enumerate(notas)]}


def textos(d: Mapping) -> dict[str, list[tuple[str, str]]]:
    """(id, texto) de las notas, las preguntas con sus opciones y las preguntas solas."""
    return {"nota": [(p["id"], p[f"nota_{m}"]) for p in d["pares"] for m in pe.MITADES] + [(r["id"], r["nota"]) for r in d["relleno"]],
            "pregunta con opciones": [(p["id"], " ".join((p["pregunta"], *p["opciones"]))) for p in d["pares"]],
            "pregunta": [(p["id"], p["pregunta"]) for p in d["pares"]]}


MAXIMOS = {"nota": MAX_NOTA, "pregunta con opciones": MAX_CON_OPCIONES, "pregunta": MAX_PREGUNTA}


def choques(nuevos: Sequence[tuple[str, str]], viejos: Sequence[tuple[str, str]] | None, maximo: float) -> list[tuple[int, int, float]]:
    """(i, j, parecido) de los textos repetidos o que pasan del máximo. Sin `viejos`, dentro del propio conjunto."""
    def previa(ts):
        return [(normalizar(t), frozenset(pe.palabras_de_contenido(t))) for _, t in ts]

    a = previa(nuevos)
    b = a if viejos is None else previa(viejos)
    out = []
    for i, (t, r) in enumerate(a):
        for j in range(i + 1 if viejos is None else 0, len(b)):
            s = 1.0 if t == b[j][0] else lp._parecido(r, b[j][1])
            if s > maximo or t == b[j][0]:
                out.append((i, j, round(s, 2)))
    return out


def por_significado(datos: Mapping, examen: Mapping, diagnostico: Mapping, codificar) -> dict:
    """Los mismos choques, con el coseno de un buscador. `codificar(textos)` devuelve vectores normalizados."""
    out = {"dentro": [], "diagnostico": [], "examen": Counter(), "mias_con_examen": set()}
    for clase in ("nota", "pregunta con opciones"):
        n, d, e = (textos(x)[clase] for x in (datos, diagnostico, examen))
        vn, vd, ve = (codificar([t for _, t in x]) for x in (n, d, e))
        propio = (vn @ vn.T).triu(1)
        out["dentro"] += [(clase, n[i][0], n[j][0], n[i][1], n[j][1]) for i, j in (propio > MAX_COSENO).nonzero().tolist()]
        out["diagnostico"] += [(clase, n[i][0], d[j][0], n[i][1], d[j][1]) for i, j in (vn @ vd.T > MAX_COSENO).nonzero().tolist()]
        con_e = (vn @ ve.T > MAX_COSENO).nonzero().tolist()
        out["examen"][clase] = len(con_e)
        out["mias_con_examen"] |= {(clase, n[i][0]) for i, _ in con_e}
    return out | {"examen": dict(out["examen"]), "mias_con_examen": sorted(out["mias_con_examen"])}


def comprobar(datos: Mapping, examen: Mapping, diagnostico: Mapping) -> dict:
    pares = datos["pares"]
    por_par = {p["id"]: f for p in pares if (f := pe.fallos_del_par(p))}
    por_par |= {r["id"]: f for r in datos["relleno"] if (f := pe.fallos_de_nota(r["nota"]))}
    generales, partes, temas = [], Counter(p["parte"] for p in pares), Counter(p["tema"] for p in pares)
    if (partes["entrenamiento"], partes["validacion"], len(datos["relleno"])) != (N_TRAIN, N_VAL, N_AJENAS):
        generales.append(f"{partes['entrenamiento']} de entrenamiento, {partes['validacion']} de validación y {len(datos['relleno'])} notas ajenas")
    if set(temas.values()) != {POR_TEMA}:
        generales.append(f"temas sin {POR_TEMA} preguntas: { {t: n for t, n in temas.items() if n != POR_TEMA} }")
    if {p["tema"] for p in pares if p["parte"] == "validacion"} & {p["tema"] for p in pares if p["parte"] == "entrenamiento"}:
        generales.append("hay temas en las dos partes")
    sin = {parte: sum(not lp.comparte(p) for p in pares if p["parte"] == parte) for parte in partes}
    if any(sin[k] < SIN_MIN * partes[k] for k in partes):
        generales.append(f"pocas preguntas sin palabras compartidas: {sin}")
    dentro, con_diag, con_examen, mias = [], [], {}, set()
    propios, de_d, de_e = textos(datos), textos(diagnostico), textos(examen)
    for clase, maximo in MAXIMOS.items():
        n = propios[clase]
        dentro += [(clase, n[i][0], n[j][0], s, n[i][1], n[j][1]) for i, j, s in choques(n, None, maximo)]
        con_diag += [(clase, n[i][0], de_d[clase][j][0], s, n[i][1], de_d[clase][j][1]) for i, j, s in choques(n, de_d[clase], maximo)]
        ce = choques(n, de_e[clase], maximo)
        con_examen[clase] = len(ce)
        mias |= {(clase, n[i][0]) for i, _, _ in ce}
    return {"pares": len(pares), "partes": dict(partes), "temas": len(temas), "ajenas": len(datos["relleno"]), "sin_palabras_comunes": sin, "por_par": por_par, "generales": generales,
            "dentro": dentro, "con_diagnostico": con_diag, "choques_con_examen": con_examen, "mias_con_examen": sorted(mias)}


def pasa(r: Mapping) -> bool:
    return not (r["por_par"] or r["generales"] or r["dentro"] or r["con_diagnostico"] or any(r["choques_con_examen"].values()))


def memorias(datos: Mapping) -> dict:
    """Dos memorias de 200 notas: la nota x o y de cada pregunta de validación (la otra lleva la contraria) y las 100 ajenas, barajadas igual."""
    rng = random.Random(f"{SEMILLA}:memorias")
    val = sorted(p["id"] for p in datos["pares"] if p["parte"] == "validacion")
    a_x = set(rng.sample(val, len(val) // 2))  # la mitad de las preguntas pone su nota x en la memoria 1
    orden = val + [r["id"] for r in datos["relleno"]]
    rng.shuffle(orden)
    return {"orden": orden, "memoria-1": {i: "x" if i in a_x else "y" for i in val}, "memoria-2": {i: "y" if i in a_x else "x" for i in val}}


def notas_de_memoria(datos: Mapping, mem: Mapping, nombre: str) -> list[tuple[str, str]]:
    por_id, ajenas = {p["id"]: p for p in datos["pares"]}, {r["id"]: r["nota"] for r in datos["relleno"]}
    return [(i, por_id[i][f"nota_{mem[nombre][i]}"] if i in mem[nombre] else ajenas[i]) for i in mem["orden"]]


def subconjuntos(datos: Mapping, tamanos: Sequence[int] = (125, 250, 500)) -> dict[int, list[str]]:
    """Para la curva: cada uno contiene al anterior y todos llevan los 25 temas en partes iguales."""
    rng, temas = random.Random(f"{SEMILLA}:curva"), {}
    for p in datos["pares"]:
        if p["parte"] == "entrenamiento":
            temas.setdefault(p["tema"], []).append(p["id"])
    barajados = {t: rng.sample(ids, len(ids)) for t, ids in sorted(temas.items())}
    return {n: sorted(i for ids in barajados.values() for i in ids[: n // len(barajados)]) for n in tamanos}


def copia_ciega(datos: Mapping) -> tuple[list[dict], dict]:
    """60 preguntas al azar con sus dos notas y sus opciones, en orden sorteado; la clave va aparte."""
    rng = random.Random(f"{SEMILLA}:ciegas")
    elegidas = rng.sample(sorted(datos["pares"], key=lambda p: p["id"]), N_CIEGAS)
    entradas, clave = [], {}
    for n, p in zip(rng.sample(range(16**5, 16**6), N_CIEGAS), elegidas):
        notas, ops = rng.sample(pe.MITADES, 2), rng.sample(range(4), 4)
        entradas.append({"id": f"{n:x}", "pregunta": p["pregunta"], "nota_1": p[f"nota_{notas[0]}"], "nota_2": p[f"nota_{notas[1]}"],
                         "opciones": {l: p["opciones"][i] for l, i in zip(pe.LETRAS, ops)}})
        clave[f"{n:x}"] = {"pregunta": p["id"], **{f"nota_{k + 1}": pe.LETRAS[ops.index(p[f"correcta_{m}"])] for k, m in enumerate(notas)}}
    return entradas, clave


def main() -> int:
    datos, examen, diagnostico = leer_fuente(), pe.leer(pe.CANDIDATAS), pe.leer(lp.CANDIDATAS)
    r = comprobar(datos, examen, diagnostico)
    bien = pasa(r)
    if "--vectores" in sys.argv:
        import selectores as se

        r["significado"] = por_significado(datos, examen, diagnostico, se.QwenEmbedding("cuda" if se.torch.cuda.is_available() else "cpu").documentos)
        s = r["significado"]
        bien = bien and not (s["dentro"] or s["diagnostico"] or any(s["examen"].values()))
    print(json.dumps(r, indent=1, ensure_ascii=False))
    if not bien:
        return 1
    ciegas, clave = copia_ciega(datos)
    for ruta, x in ((DATOS, datos), (MEMORIAS, memorias(datos)), (CIEGAS, ciegas), (CLAVE, clave), *([(INFORME, r)] if "significado" in r else [])):
        ruta.write_text(pe.volcar(x), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
