"""Notas largas del segundo duelo (BITACORA.md, 2026-12-23): relleno, posición de la frase clave y puesto de la nota exacta.

  duelo_largo_datos.py comprobar   comprueba el banco de 300 frases y el plan guardado (1 si algo falla)
  duelo_largo_datos.py plan        escribe duelo_largo/plan.json con el tokenizador de Gemma; no carga el modelo

El relleno se fija por par y por papel de la nota (0: la exacta; 1 y 2: las otras), así que es el mismo en las dos mitades, en todas las
corridas y con k = 2 y 3. Una frase no se usa en un par si comparte palabras de contenido con su pregunta u opciones, o si se vetó a mano.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_duelo as cd  # noqa: E402
import correr_lectura as cl  # noqa: E402
import lectura_preguntas as lp  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import plantillas  # noqa: E402

CARPETA = Path(__file__).resolve().parent / "duelo_largo"
RELLENO, PLAN = CARPETA / "relleno.json", CARPETA / "plan.json"
SEMILLA, FRASES, LARGOS, KS, PAPELES = 20261223, 300, (200, 1000), (2, 3), 3
PARECIDO_MAX = 0.5

_TIEMPO = r"fog|storm|thunder|hail|sleet|wind|gust|rain|umbrella|blizzard|avalanche|barometer|thermometer|weathervane|icicle|lightning|froze|sunburn|puddle"
_ANIMAL = (r"goose|swan|gull|cow|donkey|horse|boar|fox|tortoise|bulldog|dog|squirrel|magpie|pigeon|crow|heron|parrot|hamster|sparrow|cormorant|rooster|starling|owl|kangaroo|"
           r"lizard|hedgehog|wasp|moth|seal|crab|jellyfish|beetle|ladybug|snail|tadpole|bat\b|mouse")
_CUERPO = r"wrist|ankle|knee|ears?\b|sling|crutch|stretcher|surgeon|dent|stung|tooth|teeth|molar|elbow|shin|glasses|echo|muscle|scar\b|thumb|toe|nose|cough|hospital|doctor|nurse|splinter|foghorn|birthmark|freckle|blood|finger|head\b"
_AGUA = r"ferry|harbor|barge|tugboat|pontoon|canal|pier|buoy|jetty|regatta|mooring|sandbank|tide|estuary|shipwreck|anchor|sail"
_VEHICULO = _AGUA + r"|tram\b|trams|\bbus\b|\bvan\b|taxi|truck|helicopter|plane|caravan|bicycle|pram|chairlift|railway|train|airport"
_ALTURA = r"elevator|escalator|stair|balcony|roof|attic|basement|floors?\b|rooms\b|ladder"
# revisión a mano: par -> frases que podrían pesar en su respuesta aunque no compartan palabras con ella
A_MANO: Mapping[str, str] = {
    "lec005": r"radio|taxes", "lec015": _TIEMPO + r"|volcano", "lec016": r"glacier|camp\b|croatia|finland|oslo", "lec018": r"camp|hike|expedition|suitcase",
    "lec029": r"beach|sunburn|jellyfish|pier|sandbank|roof|balcony|" + _ANIMAL, "lec030": r"trombone|trampoline|stilts|puppet", "lec032": r"blackout|electricity",
    "lec041": r"glacier|canal|jellyfish|gorge|naples|snow", "lec044": r"camera|tripod|picture", "lec045": _VEHICULO, "lec046": _ANIMAL + r"|hospital", "lec052": r"raincoat|mitten|shoe",
    "lec054": _ANIMAL, "lec056": _ALTURA, "lec058": _ALTURA + r"|squeak|noise|radiator|echo", "lec059": r"unlock|door|hinge|varnish|wrench", "lec062": r"funeral|chapel",
    "lec064": r"strike|judge", "lec068": r"judge|court|doctor", "lec070": r"wrench|plumber|electric", "lec074": r"funeral|joke|wedding|love", "lec080": r"funeral|joke|laugh|giggl|hiccup",
    "lec082": _TIEMPO + r"|compass|lost|signpost|directions|wrong|sandwich", "lec088": r"parrot|surname|whisper|radio|joke", "lec102": r"lost|found", "lec103": _AGUA,
    "lec105": r"eclipse|sun", "lec108": r"chapel|church|hymn|bell|christening", "lec112": r"trampoline|stilts|ladder", "lec124": _ANIMAL, "lec145": r"sneeze|snor|pyjamas|slept|asleep",
    "lec149": r"hammock|pillow|slept|asleep|snor", "lec150": _CUERPO, "lec152": r"camp|tent|monastery|expedition|hermit|pilgrimage|nun\b", "lec154": _ANIMAL, "lec155": r"wasp|stung|moth|beetle|insect",
    "lec160": _ANIMAL, "lec161": _ANIMAL, "lec164": r"electricity|blackout|dark|parking|" + _ANIMAL, "lec170": r"whale|seal|heron", "lec171": r"dog|snor|squeak|loud|trombone", "lec175": r"antique|clock",
}


def banco() -> list[str]:
    return pe.leer(RELLENO)["frases"]


def _palabras(t: str) -> frozenset[str]:
    return frozenset(pe.palabras_de_contenido(t))


def usables(par: Mapping, frases: Sequence[str]) -> list[int]:
    """Frases sin palabras de contenido comunes con la pregunta ni sus opciones, y sin veto a mano."""
    contra, veto = " ".join((par["pregunta"], *par["opciones"])), re.compile(rf"\b(?:{A_MANO.get(par['id'], '(?!)')})", re.IGNORECASE)
    return [i for i, f in enumerate(frases) if not pe.compartidas(f, contra) and not veto.search(f)]


def fallos_del_banco(frases: Sequence[str], notas: Sequence[str]) -> list[str]:
    out, vistas = [], [(n, _palabras(n)) for n in notas]
    if len(frases) != FRASES:
        out.append(f"hay {len(frases)} frases y se esperaban {FRASES}")
    for f in frases:
        w = _palabras(f)
        out += [f"sin primera persona: {f}"] * (not pe._PRIMERA.search(f))
        out += [f"repetida o casi igual: {f} / {g}" for g, v in vistas if f == g or len(w & v) / max(1, len(w | v)) > PARECIDO_MAX]
        vistas.append((f, w))
    return out


def texto(clave: str | None, frases: Sequence[str], relleno: Mapping | None) -> str:
    """La nota alargada. Sin relleno, la original; sin clave, solo el relleno (R)."""
    if relleno is None:
        return clave
    r = [frases[i] for i in relleno["frases"]]
    return " ".join(r if clave is None else [*r[: relleno["sitio"]], clave, *r[relleno["sitio"]:]])


def tercio(relleno: Mapping) -> int:
    """0, 1 o 2: en qué tercio de la nota cae la frase clave."""
    return min(2, 3 * relleno["sitio"] // (len(relleno["frases"]) + 1))


def claves(datos: Mapping, reparto: Mapping, diez: Mapping, id_par: str) -> list[tuple[list[str], list[str]]]:
    """Por persona: ids [exacta, primera ajena, segunda ajena] y sus textos originales."""
    out = []
    for p in pe.PERSONAS:
        textos = {u.id: u.preferencia for u in pe.notas_de(datos, reparto, p)}
        ids = [id_par, *[i for i in diez[p, id_par] if i != id_par][: PAPELES - 1]]
        out.append((ids, [textos[i] for i in ids]))
    return out


def puestos(ids: Sequence[str]) -> dict[str, dict[str, int]]:
    """k -> par -> puesto de la nota exacta, repartido por igual."""
    out = {}
    for k in KS:
        orden = sorted(ids)
        random.Random(f"{SEMILLA}:puesto:{k}").shuffle(orden)
        out[str(k)] = {i: n % k for n, i in enumerate(orden)}
    return out


def en_orden(papeles: Sequence, k: int, puesto: int) -> list:
    """Las k primeras (la exacta va la 0), con la exacta en su puesto y las demás en el orden del selector."""
    otras = list(papeles[1:k])
    return [*otras[:puesto], papeles[0], *otras[puesto:]]


def hacer_plan(datos: Mapping, reparto: Mapping, diez: Mapping, frases: Sequence[str], contar) -> dict:
    """`contar(texto)`: tokens de la nota con su envoltorio. Se añaden frases hasta llegar al largo en la mitad más larga."""
    pares, plan = {p["id"]: p for p in datos["pares"]}, {}
    for i in sorted(reparto["preguntas"]):
        c, libres = claves(datos, reparto, diez, i), usables(pares[i], frases)
        random.Random(f"{SEMILLA}:relleno:{i}").shuffle(libres)
        plan[i] = {}
        for largo in LARGOS:
            quedan, plan[i][str(largo)] = iter(libres), []
            for papel in range(PAPELES):
                larga = max((t[papel] for _, t in c), key=contar)
                r = {"frases": [], "sitio": 0}
                while contar(texto(larga, frases, r)) < largo:
                    f = next(quedan, None)
                    if f is None:
                        raise ValueError(f"{i}: con {len(libres)} frases usables no alcanza para {PAPELES} notas de {largo} tokens")
                    r["frases"].append(f)
                r["sitio"] = random.Random(f"{SEMILLA}:sitio:{i}:{largo}:{papel}").randint(0, len(r["frases"]))
                plan[i][str(largo)].append(r)
    return {"semilla": SEMILLA, "relleno": pe.sha256(RELLENO), "puestos": puestos(reparto["preguntas"]), "notas": plan}


def fallos_del_plan(plan: Mapping, datos: Mapping, reparto: Mapping, frases: Sequence[str]) -> list[str]:
    pares, out = {p["id"]: p for p in datos["pares"]}, []
    if set(plan["notas"]) != set(reparto["preguntas"]) or plan["relleno"] != pe.sha256(RELLENO) or plan["puestos"] != puestos(reparto["preguntas"]):
        out.append("los pares, el banco o los puestos no son los del plan")
    for i, por_largo in plan["notas"].items():
        buenas = set(usables(pares[i], frases))
        for largo, notas in por_largo.items():
            usadas = [f for n in notas for f in n["frases"]]
            if len(usadas) != len(set(usadas)) or not set(usadas) <= buenas or any(not 0 <= n["sitio"] <= len(n["frases"]) for n in notas) or len(notas) != PAPELES:
                out.append(f"{i} {largo}: frases repetidas entre notas, vetadas o sitio imposible")
    return out


def entradas() -> tuple[dict, dict, dict]:
    return pe.leer(lp.CANDIDATAS), pe.leer(cl.SALIDA / "seleccion.json"), cd.notas_elegidas()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["comprobar", "plan"])
    (datos, reparto, diez), frases = entradas(), banco()
    if ap.parse_args().orden == "plan":
        from memoria_interna import modelos
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(modelos.GEMMA, revision=modelos.GEMMA_REV)
        PLAN.write_text(pe.volcar(hacer_plan(datos, reparto, diez, frases, lambda t: len(tok(plantillas.nota(t), add_special_tokens=False)["input_ids"]))))
    notas = [n for p in datos["pares"] for n in (p["nota_x"], p["nota_y"])] + [r["nota"] for r in datos["relleno"]]
    fallos = fallos_del_banco(frases, notas) + fallos_del_plan(pe.leer(PLAN), datos, reparto, frases)
    print("\n".join(fallos) or "banco y plan: sin fallos")
    return bool(fallos)


if __name__ == "__main__":
    sys.exit(main())
