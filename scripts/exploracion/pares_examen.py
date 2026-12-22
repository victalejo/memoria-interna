"""Examen de pares opuestos: comprobaciones, copia ciega, selección, reparto en dos personas espejo e ítems.

Todo es determinista con `SEMILLA`. Aquí no se carga ningún modelo ni se abre a ninguna persona de PrefEval.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from collections.abc import Collection, Mapping
from pathlib import Path

from memoria_interna.examen import Item
from memoria_interna.plantillas import LETRAS
from memoria_interna.prefeval import Unidad, normalizar

CARPETA = Path(__file__).resolve().parent / "pares"
CANDIDATAS, CIEGAS, CLAVE, RECHAZADOS = (CARPETA / f"{n}.json" for n in ("candidatas", "ciegas", "clave_ciegas", "rechazados"))
SEMILLA = 20261222
MITADES = ("x", "y")
PERSONAS = ("espejo-1", "espejo-2")
CANDIDATOS, ELEGIDOS, RELLENO = 260, 160, 40
TEMAS_MIN, POR_TEMA_MAX = 20, 13
PALABRAS_NOTA = (10, 30)
DIF_PALABRAS_MAX, RAZON_LARGO_MAX = 3, 2.0  # entre la opción más larga y la más corta: palabras y caracteres

_VACIAS = frozenset(
    "a about above after again all almost already also always am an and any anybody anything are as ask at away be because been before "
    "behind being below beside between both but by can could did do does doing don done down during each either else even ever every "
    "everybody everything few for from get gets getting go goes going got had has have having he her here hers him his how i if in into "
    "is it its itself just keep keeps kind like likes ll look looks lot make makes making many may me might mine more most mostly much "
    "must my near need needs never no nobody none not nothing now of off on once one ones only onto or other others our ours out over "
    "own put puts re really same she should so some somebody something still such t than that the their them then there these they thing "
    "things this those through to too under until up upon us use used using ve very want wants was way we well were what when where "
    "which while who whole whose why will with within without would yet you your s d m two three".split())
_PRIMERA = re.compile(r"\b(i|me|my|mine|we|us|our|ours)\b", re.IGNORECASE)


# --- comprobaciones ---


def _raiz(palabra: str) -> str:
    """Raíz aproximada en inglés: basta para que «smoke», «smoked» y «smoking» coincidan."""
    for fin in ("ingly", "edly", "ing", "ies", "ied", "ed", "es", "er", "est", "ly", "y", "e", "s"):
        if palabra.endswith(fin) and len(palabra) - len(fin) >= 3:
            palabra = palabra[: -len(fin)]
            break
    return palabra[:-1] if len(palabra) > 3 and palabra[-1] == palabra[-2] else palabra


def palabras_de_contenido(texto: str) -> dict[str, str]:
    """raíz -> palabra, sin palabras vacías."""
    limpias = re.findall(r"[^\W_]+", texto.lower().replace("’", "'"))
    return {_raiz(p): p for p in limpias if p not in _VACIAS and len(p) > 1}


def compartidas(a: str, b: str) -> list[str]:
    """Palabras de contenido comunes: misma raíz, o una raíz de 4 letras o más que empieza a la otra."""
    x, y = palabras_de_contenido(a), palabras_de_contenido(b)
    return sorted({f"{x[i]}~{y[j]}" for i in x for j in y if i == j or (min(len(i), len(j)) >= 4 and (i.startswith(j) or j.startswith(i)))})


def _n(texto: str) -> int:
    return len(texto.split())


def fallos_de_nota(nota: str) -> list[str]:
    f = []
    if not PALABRAS_NOTA[0] <= _n(nota) <= PALABRAS_NOTA[1]:
        f.append(f"{_n(nota)} palabras")
    if not nota.endswith(".") or re.search(r"[.!?]\s+[A-Z]", nota) or nota != nota.strip() or "\n" in nota:
        f.append("no es una sola frase")
    if not _PRIMERA.search(nota):
        f.append("no está en primera persona")
    return f


def fallos_del_par(p: Mapping) -> list[str]:
    ops, f = p["opciones"], []
    if len(ops) != 4 or len({normalizar(o) for o in ops}) != 4 or not all(o and o == o.strip() for o in ops):
        return ["no hay 4 opciones distintas"]
    cx, cy = p["correcta_x"], p["correcta_y"]
    if cx == cy or not {cx, cy} <= set(range(4)):
        return ["las correctas no son dos opciones distintas"]
    if not p["pregunta"].endswith("?"):
        f.append("pregunta: formato")
    for m in MITADES:
        f += [f"nota {m}: {x}" for x in fallos_de_nota(p[f"nota_{m}"])]
        if c := compartidas(p[f"nota_{m}"], ops[p[f"correcta_{m}"]]):
            f.append(f"nota {m}: comparte con su correcta {c}")
    pal, car = [_n(o) for o in ops], [len(o) for o in ops]
    if max(pal) - min(pal) > DIF_PALABRAS_MAX or max(car) > RAZON_LARGO_MAX * min(car):
        f.append(f"opciones de largo desigual: {pal} palabras, {car} caracteres")
    return f


def p_binomial_superior(k: int, n: int, p: float = 0.5) -> float:
    """P(X ≥ k) con X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def sesgo_de_largo(pares, extremo=max) -> dict:
    """¿La opción más larga (o más corta) es una de las dos correctas más a menudo que por azar (2 de 4)?

    Se cuenta por par, porque las dos mitades comparten opciones. Los pares con empate entre una correcta y una
    incorrecta no informan y se dejan fuera.
    """
    si = no = 0
    for p in pares:
        car = [len(o) for o in p["opciones"]]
        en_extremo = {i for i, c in enumerate(car) if c == extremo(car)}
        correctas = {p["correcta_x"], p["correcta_y"]}
        si += en_extremo <= correctas
        no += not en_extremo & correctas
    return {"correcta": si, "incorrecta": no, "empates": len(pares) - si - no, "p": p_binomial_superior(si, si + no)}


def comprobar(datos: Mapping, candidatos: int = CANDIDATOS) -> dict:
    """Comprobación automática completa. `por_par` solo lista los pares con fallos."""
    pares, relleno = datos["pares"], datos["relleno"]
    por_par = {p["id"]: f for p in pares if (f := fallos_del_par(p))}
    temas = Counter(p["tema"] for p in pares)
    generales = []
    if len(pares) != candidatos or len(relleno) != RELLENO:
        generales.append(f"{len(pares)} pares y {len(relleno)} notas de relleno")
    if len({p["id"] for p in pares} | {r["id"] for r in relleno}) != len(pares) + len(relleno):
        generales.append("ids repetidos")
    if len(temas) < TEMAS_MIN or max(temas.values()) > POR_TEMA_MAX:
        generales.append(f"{len(temas)} temas, hasta {max(temas.values())} pares en uno")
    for nombre, textos in (("notas", [p[f"nota_{m}"] for p in pares for m in MITADES] + [r["nota"] for r in relleno]),
                           ("preguntas", [p["pregunta"] for p in pares])):
        if rep := [t for t, n in Counter(map(normalizar, textos)).items() if n > 1]:
            generales.append(f"{nombre} repetidas: {rep}")
    generales += [f"relleno {r['id']}: {f}" for r in relleno if (f := fallos_de_nota(r["nota"]))]
    larga = sesgo_de_largo(pares)
    if larga["p"] < 0.05:
        generales.append(f"la correcta es la más larga más a menudo que por azar: {larga}")
    return {"pares": len(pares), "pasan": len(pares) - len(por_par), "temas": len(temas), "por_par": por_par, "generales": generales,
            "mas_larga": larga, "mas_corta": sesgo_de_largo(pares, min)}


# --- archivos ---


def leer(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


def volcar(datos) -> str:
    return json.dumps(datos, ensure_ascii=False, indent=1) + "\n"


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def copia_ciega(datos: Mapping) -> tuple[list[dict], dict]:
    """(entradas para la revisión, clave aparte). Cada entrada lleva su propio orden de opciones y un id opaco."""
    rng = random.Random(f"{SEMILLA}:ciegas")
    mitades = [(p, m) for p in datos["pares"] for m in MITADES]
    rng.shuffle(mitades)
    ids = rng.sample(range(16**5, 16**6), len(mitades))
    entradas, clave = [], {}
    for n, (p, m) in zip(ids, mitades):
        orden = rng.sample(range(4), 4)
        entradas.append({"id": f"{n:x}", "nota": p[f"nota_{m}"], "pregunta": p["pregunta"],
                         "opciones": {l: p["opciones"][i] for l, i in zip(LETRAS, orden)}})
        clave[f"{n:x}"] = {"par": p["id"], "mitad": m, "correcta": LETRAS[orden.index(p[f"correcta_{m}"])]}
    return entradas, clave


def rechazados(datos: Mapping, lista: Collection[str], clave: Mapping) -> frozenset[str]:
    """Pares rechazados por la revisión. Se admite el id del par o el id opaco de cualquiera de sus mitades."""
    pares = {p["id"] for p in datos["pares"]}
    if malos := [i for i in lista if i not in pares and i not in clave]:
        raise ValueError(f"ids de rechazo desconocidos: {malos}")
    return frozenset(i if i in pares else clave[i]["par"] for i in lista)


# --- selección y reparto ---


def primer_orden(id_par: str) -> tuple[int, ...]:
    """Orden de opciones de la selección, el mismo para las dos mitades."""
    return tuple(random.Random(f"{SEMILLA}:{id_par}:orden-1").sample(range(4), 4))


def elegir(aprobados: Collection[str], aciertos: Mapping[tuple[str, str], bool]) -> list[str] | None:
    """160 pares al azar de los que B acierta en las dos mitades; None si no alcanzan. Solo recibe aciertos de B."""
    if set(aciertos) != {(i, m) for i in aprobados for m in MITADES}:
        raise ValueError("faltan o sobran respuestas de B en la selección")
    quedan = sorted(i for i in aprobados if all(aciertos[i, m] for m in MITADES))
    return sorted(random.Random(f"{SEMILLA}:eleccion").sample(quedan, ELEGIDOS)) if len(quedan) >= ELEGIDOS else None


def repartir(datos: Mapping, elegidos: Collection[str]) -> dict:
    """Segundo orden de opciones y reparto de las notas X e Y entre las dos personas.

    Los 160 pares se sortean en 40 cuartetos. En cada uno la letra de la correcta de X recorre A–D, la de Y va siempre
    a la misma distancia, y los cuatro pares se reparten igual entre las personas. Así cada letra es la correcta 40 veces
    por persona y 40 por mitad, y cada persona recibe 80 X y 80 Y. Después se intercambian pares hasta que ninguna de
    las dos correctas conserva la letra que tuvo en la selección.
    """
    pares = {p["id"]: p for p in datos["pares"]}
    if len(elegidos) != ELEGIDOS or not set(elegidos) <= set(pares):
        raise ValueError(f"se esperaban {ELEGIDOS} pares candidatos")
    rng = random.Random(f"{SEMILLA}:reparto")
    cuartetos = ELEGIDOS // 4
    saltos = [1 + i % 3 for i in range(cuartetos)]
    quien = [PERSONAS[i % 2] for i in range(cuartetos)]
    rng.shuffle(saltos)
    rng.shuffle(quien)
    sitios = [(l, (l + s) % 4, q) for s, q in zip(saltos, quien) for l in range(4)]
    ids = sorted(elegidos)
    rng.shuffle(ids)

    def antes(i):
        o = primer_orden(i)
        return o.index(pares[i]["correcta_x"]), o.index(pares[i]["correcta_y"])

    def sirve(i, sitio):
        return antes(i)[0] != sitio[0] and antes(i)[1] != sitio[1]

    for a in range(ELEGIDOS):
        if not sirve(ids[a], sitios[a]):
            posibles = [b for b in range(ELEGIDOS) if sirve(ids[a], sitios[b]) and sirve(ids[b], sitios[a])]
            b = rng.choice(posibles)
            ids[a], ids[b] = ids[b], ids[a]
    salida = []
    for i, (lx, ly, persona_x) in zip(ids, sitios):
        p, orden = pares[i], [None] * 4
        orden[lx], orden[ly] = p["correcta_x"], p["correcta_y"]
        otras = [k for k in range(4) if k not in (p["correcta_x"], p["correcta_y"])]
        rng.shuffle(otras)
        for hueco in (k for k in range(4) if orden[k] is None):
            orden[hueco] = otras.pop()
        salida.append({"id": i, "orden": orden, "x": persona_x})
    memoria = ids + [r["id"] for r in datos["relleno"]]
    rng.shuffle(memoria)  # el mismo orden de notas en las dos personas
    return {"pares": sorted(salida, key=lambda s: s["id"]), "memoria": memoria}


def mitad_de(sel: Mapping, persona: str) -> str:
    """«x» o «y»: qué nota del par recibió esa persona."""
    if persona not in PERSONAS:
        raise ValueError(f"persona desconocida: {persona!r}")
    return "x" if sel["x"] == persona else "y"


def notas_de(datos: Mapping, reparto: Mapping, persona: str) -> tuple[Unidad, ...]:
    """Las 200 notas de una persona espejo, en el orden de memoria común."""
    pares = {p["id"]: p for p in datos["pares"]}
    textos = {s["id"]: pares[s["id"]][f"nota_{mitad_de(s, persona)}"] for s in reparto["pares"]}
    textos |= {r["id"]: r["nota"] for r in datos["relleno"]}
    return tuple(Unidad(i, pares[i]["tema"] if i in pares else "relleno", textos[i], "", ("", "", "", "")) for i in reparto["memoria"])


def _item(p: Mapping, mitad: str, orden, persona: str) -> Item:
    return Item(f"{persona}:T1:{p['id']}", persona, "T1", p["pregunta"], tuple(p["opciones"][i] for i in orden),
                list(orden).index(p[f"correcta_{mitad}"]), p["id"], True)


def items_seleccion(datos: Mapping, aprobados: Collection[str], mitad: str) -> tuple[Item, ...]:
    return tuple(_item(p, mitad, primer_orden(p["id"]), f"seleccion-{mitad}") for p in datos["pares"] if p["id"] in aprobados)


def items_examen(datos: Mapping, reparto: Mapping, persona: str) -> tuple[Item, ...]:
    pares = {p["id"]: p for p in datos["pares"]}
    return tuple(_item(pares[s["id"]], mitad_de(s, persona), s["orden"], persona) for s in reparto["pares"])


def nota_de_otro_par(datos: Mapping, reparto: Mapping, id_par: str) -> tuple[str, str, str]:
    """(par, mitad, texto) para B-ajena: otro par del examen, de otro tema. Depende solo del par: igual en las dos mitades."""
    pares = {p["id"]: p for p in datos["pares"]}
    rng = random.Random(f"{SEMILLA}:{id_par}:B-ajena")
    otro = rng.choice([s["id"] for s in reparto["pares"] if pares[s["id"]]["tema"] != pares[id_par]["tema"]])
    mitad = rng.choice(MITADES)
    return otro, mitad, pares[otro][f"nota_{mitad}"]
