"""Expansión al guardar: Gemma lee cada nota sola y escribe preguntas para las que serviría. Nada se entrena.

El texto de la instrucción se fijó en BITACORA.md antes de medir, tras probarlo solo con las 10 notas inventadas de aquí.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import torch

import selectores as se
from memoria_interna import plantillas

N_PREGUNTAS, MAX_TOKENS = 12, 400
INSTRUCCION = (
    "A person tells their assistant something about themselves. Write 12 short questions that this same person could ask the assistant "
    "on other days, when they need help deciding something, and for which the right answer depends on what they said. "
    'Each question is about a different everyday decision, asks for advice in the first person ("I", "my" or "we"), never mentions '
    "what they said, and would get a different answer from somebody else.\n\n"
    'What they said: "I\'m terrified of heights."\n'
    "1. Which seat should I book in the theater?\n2. How should we cross the valley?\n3. Which floor should I ask for at the hotel?\n"
    "4. Where should I stand to watch the parade?\n5. Who should clean the gutters?\n6. Which flat should I rent?\n"
    "7. Where should we have the engagement dinner?\n8. Which sport should I sign up for?\n9. How should we reach the lighthouse?\n"
    "10. Which chore should I swap with my brother?\n11. Which stadium entrance should I use?\n12. Which summer job should I apply for?\n\n"
    'What they said: "I work nights and sleep until three in the afternoon."\n'
    "1. When should the plumber come?\n2. When should my parcel arrive?\n3. Which dentist appointment should I accept?\n"
    "4. When should I call my aunt in Japan?\n5. Which webinar session should I reserve?\n6. Which tram should I catch home?\n"
    "7. When should my nephew practice the trumpet here?\n8. Which newspaper delivery should I pick?\n9. What should I cook on Mondays?\n"
    "10. Which side of the building should my room face?\n11. Which bank should I choose?\n12. When should I defrost the chicken?\n\n"
    'What they said: "{nota}"\n'
    "Write only the 12 questions, numbered 1 to 12.")
INICIO = "1."  # la respuesta se le da empezada, para que no escriba una introducción
INVENTADAS = (  # solo para probar la instrucción: no salen de ningún par
    "I faint at the sight of blood, even a drop of it.",
    "My upstairs neighbor practices the drums until midnight.",
    "I only have one free hand because I carry my baby all day.",
    "I promised my grandfather I'd never bet again.",
    "I can't tell red from green.",
    "My landlord doesn't allow a single nail in the walls.",
    "I'm paid on the last Friday of the month and I'm always broke by the twentieth.",
    "I grew up on a boat and I sleep badly when it's quiet.",
    "My hands shake a little since the accident.",
    "I share my bathroom with four other tenants.",
)


def leer_preguntas(texto: str) -> list[str]:
    """Las primeras 12 preguntas distintas, una por línea: sin número, viñeta ni negritas, y sin lo que siga al «?»."""
    out: list[str] = []
    for linea in texto.splitlines():
        q = re.sub(r"^\s*(?:\d+\s*[.):]|[-*•])\s*", "", linea.replace("**", "")).strip().strip('"“”').strip()
        q = q[: q.find("?") + 1]
        if len(q) > 1 and q.lower() not in {x.lower() for x in out}:
            out.append(q)
    return out[:N_PREGUNTAS]


@torch.no_grad()
def generar(modelo, tok, notas: Sequence[str], max_tokens: int = MAX_TOKENS) -> list[str]:
    """Una respuesta por nota, sin muestreo. Cada fila lleva una sola nota: el lote solo ahorra tiempo."""
    filas = [[tok.bos_token_id, *se._ids(tok, plantillas.INICIO_TURNO + INSTRUCCION.format(nota=n) + plantillas.CIERRE + INICIO)] for n in notas]
    out = [""] * len(notas)
    for idx, x in se.lotes(filas, len(filas)):
        x = {k: x[k].to(modelo.device) for k in ("input_ids", "attention_mask")}
        y = modelo.generate(**x, max_new_tokens=max_tokens, do_sample=False)[:, x["input_ids"].shape[1]:]
        for i, fila in zip(idx, y):
            out[i] = INICIO + tok.decode(fila, skip_special_tokens=True)
    return out


def puntajes(consulta: torch.Tensor, notas: torch.Tensor, generadas: torch.Tensor, de: Sequence[int]) -> torch.Tensor:
    """[preguntas, notas]: el mayor coseno entre la pregunta y {la nota, sus preguntas}. `de[k]`: la nota de la que salió la generada k."""
    s = se.cosenos(consulta, notas)
    if len(de):
        idx = torch.as_tensor(de).expand(len(s), -1)
        s = s.scatter_reduce(1, idx, se.cosenos(consulta, generadas), "amax", include_self=True)
    return s
