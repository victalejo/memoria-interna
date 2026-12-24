"""El banco del diagnóstico en español: carga, palabras compartidas en español, comprobaciones y copia ciega.

Mismos identificadores, mismos índices de opciones y mismo reparto que en inglés: solo cambian los textos.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import pares_examen as pe
from memoria_interna.plantillas import LETRAS
from memoria_interna.prefeval import normalizar

CARPETA = Path(__file__).resolve().parent / "espanol"
CANDIDATAS, CIEGAS, CLAVE = CARPETA / "candidatas.json", CARPETA / "ciegas.md", CARPETA / "clave_ciegas.json"
SEMILLA, PARES_CIEGOS = 20261224, 40
PALABRAS_NOTA = (6, 32)

_VACIAS = frozenset(
    "a al algo alguien algun alguna algunas alguno algunos alla alli ahi ahora antes apenas aqui asi aun aunque bien cada casi como con contra cosa cosas cual cuales "
    "cualquier cualquiera cuando cuanto da dan dar das de debajo deberia debo deja dejan dejar dejo del demas dentro desde despues donde dos durante e el ella ellas ellos en encanta "
    "encantan encantaria encima entre entero entera era eran eres es esa esas ese eso esos esta estaba estan estar estas este esto estos estoy estuviera estuvieran fue fueran fuera "
    "gusta gustan gustaria ha haber habia hace hacen hacer haga hago han hasta hay he hizo iba igual incluso ir la las le les lo los mas me mejor menos mi mia mientras mio mis "
    "misma mismas mismo mismos mucha muchas mucho muchos muy nada nadie necesita necesito ni ningun ninguna ninguno no nos nosotros nuestra nuestras nuestro nuestros nunca o otra otras otro "
    "otros para pero pone poner pongo por porque pueda puede pueden puedo pues que quede quedan queda quedar quien quiera quiere quieren quiero sacar se sea sean ser si sido siempre sigue sin sobre solo "
    "somos son soy su sus tal tambien tampoco tan tanto te tener tenga tengo tiene tienen toca toda todas todavia todo todos tres tu tus un una unas uno unos usar uso va van vez vive vivo voy "
    "vuelta y ya yo".split())
_FINALES = tuple(sorted((
    "amientos imientos amiento imiento aciones iciones acion icion mente adores edores idores adora edora idora ador edor idor andolo iendo ando yendo aron ieron aba aban abas "
    "ados adas idos idas ado ada ido ida aria arian eria erian iria irian ara aran are ase aste iste ito ita itos itas ico ica icos icas illo illa illos illas ismo ista istas "
    "ar er ir arme erme irme arse erse irse arla arlo arles aria ia ian io ie ien en an as es os a e o s").split(), key=len, reverse=True))


def sin_tildes(texto: str) -> str:
    """Quita tildes y diéresis; la ñ se queda, que distingue palabras."""
    return "".join(c if c in "ñÑ" else unicodedata.normalize("NFD", c)[0] for c in unicodedata.normalize("NFC", texto))


def raiz(palabra: str) -> str:
    """Raíz aproximada en español: basta para que «cocina», «cocinar» y «cocinas» coincidan."""
    for fin in _FINALES:
        if palabra.endswith(fin) and len(palabra) - len(fin) >= 3:
            return palabra[: -len(fin)]
    return palabra


def palabras_de_contenido(texto: str) -> dict[str, str]:
    limpias = re.findall(r"[^\W_]+", sin_tildes(texto.lower()))
    return {raiz(p): p for p in limpias if p not in _VACIAS and len(p) > 1}


def compartidas(a: str, b: str) -> list[str]:
    """La regla del inglés: misma raíz, o una raíz de 4 letras o más que empieza a la otra."""
    x, y = palabras_de_contenido(a), palabras_de_contenido(b)
    return sorted({f"{x[i]}~{y[j]}" for i in x for j in y if i == j or (min(len(i), len(j)) >= 4 and (i.startswith(j) or j.startswith(i)))})


def comparte(p: Mapping) -> bool:
    """¿Alguna de las dos notas del par comparte palabras de contenido con la pregunta?"""
    return any(compartidas(p[f"nota_{m}"], p["pregunta"]) for m in pe.MITADES)


def comprobar(datos: Mapping, ingles: Mapping) -> list[str]:
    """Fallos: estructura distinta de la del inglés, notas que nombran su opción correcta, textos vacíos, sin traducir o repetidos."""
    f = []
    if [p["id"] for p in datos["pares"]] != [p["id"] for p in ingles["pares"]] or [r["id"] for r in datos["relleno"]] != [r["id"] for r in ingles["relleno"]]:
        return ["los identificadores o su orden no son los del inglés"]
    for p, q in zip(datos["pares"], ingles["pares"]):
        if any(p[k] != q[k] for k in ("tema", "correcta_x", "correcta_y")) or len(p["opciones"]) != 4 or len({normalizar(o) for o in p["opciones"]}) != 4:
            f.append(f"{p['id']}: estructura distinta")
            continue
        if not (p["pregunta"].startswith("¿") and p["pregunta"].endswith("?")):
            f.append(f"{p['id']}: pregunta sin signos")
        for m in pe.MITADES:
            if c := compartidas(p[f"nota_{m}"], p["opciones"][p[f"correcta_{m}"]]):
                f.append(f"{p['id']}: la nota {m} comparte con su correcta {c}")
        f += [f"{p['id']}: sin traducir" for k in ("pregunta", "nota_x", "nota_y") if p[k] == q[k]]
    notas = [(p["id"], p[f"nota_{m}"]) for p in datos["pares"] for m in pe.MITADES] + [(r["id"], r["nota"]) for r in datos["relleno"]]
    for i, t in notas:
        if not PALABRAS_NOTA[0] <= len(t.split()) <= PALABRAS_NOTA[1] or not t.endswith(".") or re.search(r"[.!?]\s", t) or t != t.strip():
            f.append(f"{i}: la nota no es una sola frase de {PALABRAS_NOTA[0]} a {PALABRAS_NOTA[1]} palabras")
    f += [f"repetida: {t}" for t, n in Counter(normalizar(t) for _, t in notas).items() if n > 1]
    return f


def copia_ciega(datos: Mapping, ids: Sequence[str]) -> tuple[str, dict]:
    """40 pares al azar para leer, y su clave aparte. Las opciones y las dos notas van en un orden propio."""
    rng = random.Random(f"{SEMILLA}:ciegas")
    por_id, clave = {p["id"]: p for p in datos["pares"]}, {}
    L = ["# Revisión a ciegas del español", "", "En cada caso: ¿suena natural?, ¿qué opción escogería usted si solo supiera la nota 1?, ¿y si solo supiera la nota 2?", ""]
    for n, i in enumerate(rng.sample(sorted(ids), PARES_CIEGOS), 1):
        p, orden, notas = por_id[i], rng.sample(range(4), 4), rng.sample(pe.MITADES, 2)
        L += [f"## Caso {n:02d}", "", p["pregunta"], ""] + [f"- {l}. {p['opciones'][k]}" for l, k in zip(LETRAS, orden)] + [""]
        L += [x for j, m in enumerate(notas, 1) for x in (f"Nota {j}: «{p[f'nota_{m}']}»", "")]
        clave[f"caso {n:02d}"] = {"par": i} | {f"nota {j}": {"mitad": m, "correcta": LETRAS[orden.index(p[f"correcta_{m}"])]} for j, m in enumerate(notas, 1)}
    return "\n".join(L).rstrip() + "\n", clave
