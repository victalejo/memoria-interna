"""Puntuación por logits del siguiente token sobre las opciones; sin generar texto."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def ids_de_opciones(tokenizador, etiquetas: Sequence[str]) -> list[int]:
    ids = []
    for e in etiquetas:
        trozos = tokenizador(e, add_special_tokens=False)["input_ids"]
        if len(trozos) != 1:
            raise ValueError(f"la etiqueta {e!r} ocupa {len(trozos)} tokens y se necesita 1")
        ids.append(trozos[0])
    return ids


def elegir(logits_ultimo: torch.Tensor, ids: Sequence[int]) -> tuple[int, list[float]]:
    """Índice de la opción más probable (el menor si hay empate) y su log-probabilidad
    normalizada solo sobre las opciones."""
    # los pasos finales van en CPU y en float64: igual en cualquier dispositivo (MPS no tiene float64)
    lp = torch.log_softmax(logits_ultimo[list(ids)].detach().cpu().double(), dim=-1)
    return int(torch.argmax(lp).item()), lp.tolist()
