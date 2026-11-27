"""Tokenizador de juguete (un id por carácter) y datos mínimos para las pruebas de brazos."""

import torch

from memoria_interna.examen import Item
from memoria_interna.prefeval import Unidad


class Toy:
    bos_token_id = 1

    def __call__(self, texto, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [2 + ord(c) % 90 for c in texto]}


def unidades(n: int = 12) -> tuple[Unidad, ...]:
    return tuple(
        Unidad(f"t:{i}", "t", f"likes item number {i} a lot", f"which of these for {i}?",
               (f"good {i}", f"bad {i}", f"meh {i}", f"odd {i}"))
        for i in range(n)
    )


def item_t1(u: Unidad, correcta: int = 0) -> Item:
    ops = list(u.opciones)
    return Item(f"p:T1:{u.id}", "p", "T1", u.pregunta, tuple(ops), correcta, u.id, True)


def item_t2(texto: str, id_nota: str | None) -> Item:
    return Item(f"p:T2:{texto}", "p", "T2", texto, ("Y", "N"), 0 if id_nota else 1, id_nota, id_nota is not None)


def embeddings_falsos(textos):
    """Vector de 8 dimensiones determinista por texto, normalizado."""
    vs = []
    for t in textos:
        g = torch.Generator().manual_seed(sum(map(ord, t)))
        v = torch.randn(8, generator=g)
        vs.append(v / v.norm())
    return torch.stack(vs)
