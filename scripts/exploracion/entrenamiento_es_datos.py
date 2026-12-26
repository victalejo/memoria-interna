"""Las 1.260 preguntas de entrenamiento en español (BITACORA.md, 2026-12-26): lectura, comprobaciones, literales y copia ciega.

`entrenamiento_es/fuente/{viejas,literales,deducir}/<tema>.txt` lleva, por línea, «pregunta | nota x | nota y», en el orden de la fuente en
inglés; `ajenas.txt`, una nota por línea. Los identificadores, los temas y el orden son los del inglés: solo cambian los textos.

  entrenamiento_es_datos.py            comprueba y escribe los archivos de `entrenamiento_es/`; 1 si hay fallos
  entrenamiento_es_datos.py --vectores compara además por significado, con qwen3-embedding (en Colab)

No lee los 160 pares del examen final.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import entrenamiento2_datos as e2
import entrenamiento_datos as ed
import espanol_textos as et
import pares_examen as pe
from memoria_interna.prefeval import normalizar

CARPETA = Path(__file__).resolve().parent / "entrenamiento_es"
FUENTE = CARPETA / "fuente"
DATOS, CLAVE, INFORME, CIEGAS = CARPETA / "preguntas.json", CARPETA / "clave_ciegas.json", CARPETA / "comprobacion.json", CARPETA / "ciegas.md"
SEMILLA, N_CIEGAS = 20261225, 60
PALABRAS_NOTA = (4, 32)
MAX_NOTA, MAX_PREGUNTA, MAX_COSENO = 0.5, 0.6, 0.90


def _lineas(ruta: Path) -> list[str]:
    return [l.strip() for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]


def leer_fuente(viejas: Mapping, nuevas: Mapping, carpeta: Path = FUENTE) -> dict:
    """{viejas, nuevas, relleno}, con los identificadores del inglés. Falla si un archivo no tiene las líneas de su fuente."""
    out: dict = {"viejas": [], "nuevas": []}
    for bloque, pares in (("viejas", viejas["pares"]), ("nuevas", nuevas["pares"])):
        archivos: dict[tuple[str, str], list[str]] = {}
        for p in pares:
            sub = "viejas" if bloque == "viejas" else {v: k for k, v in e2.CLASES.items()}[p["clase"]]
            clave = (sub, p["tema"])
            if clave not in archivos:
                archivos[clave] = _lineas(carpeta / sub / f"{p['tema']}.txt")
                if len(archivos[clave]) != (n := sum(q["tema"] == p["tema"] and q.get("clase") == p.get("clase") for q in pares)):
                    raise ValueError(f"{sub}/{p['tema']}: {len(archivos[clave])} líneas y en inglés hay {n}")
            campos = [c.strip() for c in archivos[clave][int(p["id"][-2:]) - 1].split("|")]
            if len(campos) != 3:
                raise ValueError(f"{p['id']}: {len(campos)} campos")
            q = {"id": p["id"], "tema": p["tema"], **dict(zip(("pregunta", "nota_x", "nota_y"), campos))}
            out[bloque].append(q | {"literal": et.comparte(q)} | ({"clase_en_ingles": p["clase"]} if "clase" in p else {}))
    ajenas = _lineas(carpeta / "ajenas.txt")
    if len(ajenas) != len(viejas["relleno"]):
        raise ValueError(f"{len(ajenas)} notas ajenas")
    return out | {"relleno": [{"id": r["id"], "nota": t} for r, t in zip(viejas["relleno"], ajenas)]}


def _notas(pares: Sequence[Mapping], relleno: Sequence[Mapping]) -> list[tuple[str, str]]:
    return [(f"{p['id']}/{m}", p[f"nota_{m}"]) for p in pares for m in pe.MITADES] + [(r["id"], r["nota"]) for r in relleno]


def textos(d: Mapping) -> dict[str, list[tuple[str, str]]]:
    pares = [*d["viejas"], *d["nuevas"]]
    return {"nota": _notas(pares, d["relleno"]), "pregunta": [(p["id"], p["pregunta"]) for p in pares]}


def textos_diagnostico(x: Mapping) -> dict[str, list[tuple[str, str]]]:
    return {"nota": _notas(x["pares"], x["relleno"]), "pregunta": [(p["id"], p["pregunta"]) for p in x["pares"]]}


def parecidos(a: Sequence[tuple[str, str]], b: Sequence[tuple[str, str]] | None, maximo: float) -> list[tuple[str, str, float]]:
    """Textos repetidos o con demasiadas raíces en común. Sin `b`, dentro de `a`. Con dos o menos raíces solo cuenta la repetición exacta."""
    def previa(ts):
        return [(i, normalizar(t), frozenset(et.palabras_de_contenido(t))) for i, t in ts]

    x, out = previa(a), []
    y = x if b is None else previa(b)
    for k, (i, t, r) in enumerate(x):
        for j, u, s in y[k + 1 :] if b is None else y:
            v = 1.0 if t == u else len(r & s) / len(r | s) if min(len(r), len(s)) > 2 else 0.0
            if v > maximo:
                out.append((i, j, round(v, 2)))
    return out


def fallos_de_forma(d: Mapping, ingles: Mapping[str, Mapping]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for p in (*d["viejas"], *d["nuevas"]):
        f, q = [], p["pregunta"]
        if not (q.startswith("¿") and q.endswith("?")) or q.count("?") != 1:
            f.append("pregunta sin sus signos")
        f += ["sin traducir" for k in ("pregunta", "nota_x", "nota_y") if p[k] == ingles[p["id"]][k]]
        if f:
            out[p["id"]] = f
    for i, t in textos(d)["nota"]:
        n = len(t.split())
        if not PALABRAS_NOTA[0] <= n <= PALABRAS_NOTA[1] or not t.endswith(".") or re.search(r"[.!?]\s", t):
            out.setdefault(i, []).append(f"no es una sola frase de {PALABRAS_NOTA[0]} a {PALABRAS_NOTA[1]} palabras ({n})")
    return out


def comprobar(d: Mapping, ingles: Mapping[str, Mapping], diagnostico: Mapping) -> dict:
    propios, otros = textos(d), textos_diagnostico(diagnostico)
    maximos = {"nota": MAX_NOTA, "pregunta": MAX_PREGUNTA}
    exactas = {c: [t for t, n in Counter(normalizar(t) for _, t in propios[c]).items() if n > 1] for c in maximos}
    pares = [*d["viejas"], *d["nuevas"]]
    antes = {i: p.get("clase") == "literal" if "clase" in p else e2.lp.comparte(p) for i, p in ingles.items()}
    return {"preguntas": len(pares), "ajenas": len(d["relleno"]), "forma": fallos_de_forma(d, ingles), "repetidas": exactas,
            "parecidas_dentro": {c: parecidos(propios[c], None, m) for c, m in maximos.items()},
            "parecidas_con_diagnostico": {c: parecidos(propios[c], otros[c], m) for c, m in maximos.items()},
            "literales": {"en_espanol": sum(p["literal"] for p in pares), "en_ingles": sum(antes.values()), "en_los_dos": sum(p["literal"] and antes[p["id"]] for p in pares)}}


def pasa(r: Mapping) -> bool:
    return not (r["forma"] or any(r["repetidas"].values()) or any(r["parecidas_dentro"].values()) or any(r["parecidas_con_diagnostico"].values()))


def por_significado(d: Mapping, diagnostico: Mapping, codificar) -> dict:
    """Pares de textos con coseno mayor que el máximo, dentro y contra el diagnóstico."""
    out, propios, otros = {}, textos(d), textos_diagnostico(diagnostico)
    for c in propios:
        a, b = (codificar([t for _, t in x[c]]) for x in (propios, otros))
        s, z = (a @ a.T).triu(1), a @ b.T
        out[c] = {"dentro": [(propios[c][i][0], propios[c][j][0], round(float(s[i, j]), 3)) for i, j in (s > MAX_COSENO).nonzero().tolist()],
                  "con_diagnostico": [(propios[c][i][0], otros[c][j][0], round(float(z[i, j]), 3)) for i, j in (z > MAX_COSENO).nonzero().tolist()]}
    return out


def copia_ciega(d: Mapping) -> tuple[str, dict]:
    """60 preguntas al azar con sus dos notas en orden sorteado, sin decir de dónde salen; la clave va aparte."""
    rng, clave = random.Random(f"{SEMILLA}:ciegas"), {}
    L = ["# Revisión a ciegas de las preguntas de entrenamiento en español", "", "En cada caso: ¿suena natural?, ¿la nota 1 ayuda a responder la pregunta?, ¿y la nota 2?, ¿alguna regala la respuesta?", ""]
    pares = sorted((*d["viejas"], *d["nuevas"]), key=lambda p: p["id"])
    for n, p in enumerate(rng.sample(pares, N_CIEGAS), 1):
        orden = rng.sample(pe.MITADES, 2)
        L += [f"## Caso {n:02d}", "", p["pregunta"], ""] + [x for k, m in enumerate(orden, 1) for x in (f"Nota {k}: «{p[f'nota_{m}']}»", "")]
        clave[f"caso {n:02d}"] = {"pregunta": p["id"], "literal": p["literal"], "nota 1": orden[0], "nota 2": orden[1]}
    return "\n".join(L).rstrip() + "\n", clave


def main() -> int:
    viejas, nuevas, diagnostico = pe.leer(ed.DATOS), pe.leer(e2.DATOS), pe.leer(et.CANDIDATAS)
    ingles = {p["id"]: p for x in (viejas, nuevas) for p in x["pares"]}
    d = leer_fuente(viejas, nuevas)
    r = comprobar(d, ingles, diagnostico)
    bien = pasa(r)
    if "--vectores" in sys.argv:
        import selectores as se

        r["significado"] = por_significado(d, diagnostico, se.QwenEmbedding("cuda" if se.torch.cuda.is_available() else "cpu").documentos)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    DATOS.write_text(pe.volcar(d), encoding="utf-8")
    INFORME.write_text(pe.volcar(r), encoding="utf-8")
    ciegas, clave = copia_ciega(d)
    CIEGAS.write_text(ciegas, encoding="utf-8")
    CLAVE.write_text(pe.volcar(clave), encoding="utf-8")
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
