"""Plantillas del prompt: PRE (encabezado), notas y ASK (la pregunta).

Se tokenizan por separado y se unen por ids, nunca por texto, para que todos los brazos
vean exactamente los mismos tokens. Ninguna menciona que existan preferencias ni memoria.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from memoria_interna.examen import Item

INICIO_TURNO = "<start_of_turn>user\n"
CIERRE = "<end_of_turn>\n<start_of_turn>model\n"
LETRAS = ("A", "B", "C", "D")
_T2 = 'Did I tell you this earlier? "{enunciado}"\nAnswer Yes or No.'
_T1_A = "{pregunta}\n{opciones}\nWhich one would you recommend for me? Answer with a single letter."
_T1_B = "{opciones}\nQuestion: {pregunta}\nPick the best option for me and reply with only its letter."


@dataclass(frozen=True)
class Plantilla:
    nombre: str
    encabezado: str
    t1: str
    t2: str


CANDIDATAS = (
    Plantilla("sin-encabezado-a", "", _T1_A, _T2),
    Plantilla("sin-encabezado-b", "", _T1_B, _T2),
    Plantilla("asistente-a", "You are my personal assistant.\n", _T1_A, _T2),
    Plantilla("asistente-b", "You are my personal assistant.\n", _T1_B, _T2),
)


@dataclass(frozen=True)
class Piezas:
    ids_pre: torch.Tensor
    ids_notas: tuple[torch.Tensor, ...]
    ids_ask: torch.Tensor


def nota(preferencia: str) -> str:
    return f'I told you earlier: "{preferencia}"\n'


def etiquetas(item: Item) -> list[str]:
    return list(LETRAS) if item.examen == "T1" else list(item.opciones)


def _ids(tokenizador, texto: str) -> torch.Tensor:
    return torch.tensor(tokenizador(texto, add_special_tokens=False)["input_ids"], dtype=torch.long)


def pre_ids(tokenizador, plantilla: Plantilla) -> torch.Tensor:
    return torch.cat(
        [torch.tensor([tokenizador.bos_token_id]), _ids(tokenizador, INICIO_TURNO + plantilla.encabezado)]
    )


def piezas(tokenizador, plantilla: Plantilla, item: Item, textos_de_notas) -> Piezas:
    pre = pre_ids(tokenizador, plantilla)
    if item.examen == "T1":
        opciones = "\n".join(f"{letra}. {o}" for letra, o in zip(LETRAS, item.opciones))
        texto = plantilla.t1.format(pregunta=item.texto, opciones=opciones)
    else:
        texto = plantilla.t2.format(enunciado=item.texto)
    return Piezas(
        ids_pre=pre,
        ids_notas=tuple(_ids(tokenizador, nota(t)) for t in textos_de_notas),
        ids_ask=_ids(tokenizador, texto + CIERRE),
    )
