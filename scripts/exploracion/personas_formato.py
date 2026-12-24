"""Lectura y validación de la plantilla de una persona. Ningún mensaje lleva textos: solo números de línea, nota y pregunta."""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import espanol_textos as et
from memoria_interna.plantillas import LETRAS
from memoria_interna.prefeval import normalizar

NOTAS, PREGUNTAS = (60, 80), 35  # fuera de aquí solo se avisa
SEMILLA = 20261224
_NOTA, _PREGUNTA = re.compile(r"(\d{1,3})\s*[.)]\s*(.*)"), re.compile(r"pregunta\s+(\d{1,3})\s*[:.]?\s*(.*)", re.IGNORECASE)
_OPCION, _CAMPO = re.compile(r"([ABCD])\s*[).]\s*(.*)", re.IGNORECASE), re.compile(r"(correcta|nota)\s*:\s*(.*)", re.IGNORECASE)


@dataclass(frozen=True)
class Pregunta:
    numero: int
    texto: str
    opciones: tuple[str, ...]
    correcta: int
    nota: int


@dataclass(frozen=True)
class Persona:
    notas: dict[int, str]
    preguntas: tuple[Pregunta, ...]


def leer(contenido: bytes) -> tuple[Persona | None, list[str], list[str]]:
    """(persona, fallos, avisos). Con algún fallo no hay persona."""
    try:
        texto = contenido.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None, ["el archivo no está en UTF-8: hay que guardarlo como texto sin formato (UTF-8)"], []
    fallos: list[str] = []
    notas: dict[int, str] = {}
    crudas: dict[int, dict] = {}
    seccion, actual = None, None
    for n, linea in enumerate(texto.splitlines(), 1):
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        if linea.rstrip(":").upper() in ("NOTAS", "PREGUNTAS"):
            seccion = linea.rstrip(":").upper()
        elif seccion == "NOTAS" and (m := _NOTA.fullmatch(linea)):
            k = int(m[1])
            if k in notas:
                fallos.append(f"línea {n}: la nota {k} ya estaba")
            notas[k] = m[2].strip()
        elif seccion == "PREGUNTAS" and (m := _PREGUNTA.fullmatch(linea)):
            k = int(m[1])
            if k in crudas:
                fallos.append(f"línea {n}: la pregunta {k} ya estaba")
            actual = crudas[k] = {"texto": m[2].strip()}
        elif seccion == "PREGUNTAS" and actual is not None and (m := _OPCION.fullmatch(linea) or _CAMPO.fullmatch(linea)):
            campo = m[1].upper() if len(m[1]) == 1 else m[1].lower()
            if campo in actual:
                fallos.append(f"línea {n}: ese renglón está repetido en su pregunta")
            actual[campo] = m[2].strip()
        else:
            fallos.append(f"línea {n}: no se entiende; ¿una nota partida en dos renglones o un número borrado?")
    notas = {k: t for k, t in notas.items() if t}
    preguntas = []
    for k, c in crudas.items():
        if not any(c.values()):
            continue
        malos = [x for x in ("texto", *LETRAS, "correcta", "nota") if not c.get(x)]
        if malos:
            fallos.append(f"pregunta {k}: falta {', '.join(malos)}")
            continue
        letra, nota = c["correcta"].strip(" .)").upper(), c["nota"].strip(" .")
        if letra not in LETRAS:
            fallos.append(f"pregunta {k}: la correcta tiene que ser A, B, C o D")
        elif not nota.isascii() or not nota.isdigit() or int(nota) not in notas:
            fallos.append(f"pregunta {k}: su nota tiene que ser el número de una nota escrita")
        elif len({normalizar(c[x]) for x in LETRAS}) != 4:
            fallos.append(f"pregunta {k}: hay opciones repetidas")
        else:
            preguntas.append(Pregunta(k, c["texto"], tuple(c[x] for x in LETRAS), LETRAS.index(letra), int(nota)))
    fallos += [f"faltan las {s}" for s, x in (("notas", notas), ("preguntas", crudas and (preguntas or fallos))) if not x]
    if repetidas := [k for k, t in notas.items() if Counter(map(normalizar, notas.values()))[normalizar(t)] > 1]:
        fallos.append(f"notas iguales entre sí: {', '.join(map(str, repetidas))}")
    if fallos:
        return None, fallos, []
    p = Persona(notas, tuple(preguntas))
    return p, [], avisos(p)


def avisos(p: Persona) -> list[str]:
    """No impiden medir: son cosas que conviene que la persona revise."""
    a = []
    if not NOTAS[0] <= len(p.notas) <= NOTAS[1]:
        a.append(f"hay {len(p.notas)} notas; se piden unas 70")
    if len(p.preguntas) != PREGUNTAS:
        a.append(f"hay {len(p.preguntas)} preguntas; se piden {PREGUNTAS}")
    a += [f"nota {k}: quizá tiene más de un dato" for k, t in p.notas.items() if len(t.split()) > 32 or re.search(r"[.!?;]\s+\S", t)]
    for q in p.preguntas:
        if c := et.compartidas(p.notas[q.nota], q.opciones[q.correcta]):
            a.append(f"pregunta {q.numero}: la opción correcta repite {len(c)} palabra(s) de su nota")
        largos = [len(o) for o in q.opciones]
        if largos[q.correcta] > 2 * max(x for i, x in enumerate(largos) if i != q.correcta):
            a.append(f"pregunta {q.numero}: la opción correcta es mucho más larga que las otras")
    a += [f"nota {n}: la usan {v} preguntas" for n, v in Counter(q.nota for q in p.preguntas).items() if v > 1]
    return a


def leer_archivo(ruta: Path) -> tuple[Persona | None, list[str], list[str]]:
    return leer(ruta.read_bytes()) if ruta.is_file() else (None, ["no está el archivo plantilla.txt"], [])


def comparte(p: Persona, q: Pregunta) -> bool:
    return bool(et.compartidas(p.notas[q.nota], q.texto))


def ordenes(p: Persona) -> dict[int, tuple[int, ...]]:
    """Orden de opciones de cada pregunta: la letra de la correcta recorre A–D por igual, sin depender de quien escribió."""
    rng = random.Random(f"{SEMILLA}:orden")
    letras = [i % 4 for i in range(len(p.preguntas))]
    rng.shuffle(letras)
    out = {}
    for q, letra in zip(p.preguntas, letras):
        orden = [k for k in range(4) if k != q.correcta]
        rng.shuffle(orden)
        orden.insert(letra, q.correcta)
        out[q.numero] = tuple(orden)
    return out
