"""Guardar una nota (una pasada) y leer la memoria al procesar una pregunta."""

from __future__ import annotations

import torch
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from memoria_interna import atencion
from memoria_interna.almacen import Almacen


def posiciones(largo_pre: int, largo_ask: int, hueco: int) -> torch.Tensor:
    """Posiciones de `PRE + ASK`: ASK empieza después del hueco que ocupan las notas."""
    pre = torch.arange(largo_pre)
    ask = torch.arange(largo_ask) + largo_pre + hueco
    return torch.cat([pre, ask]).unsqueeze(0)


def codificar_nota(
    modelo, ids_pre: torch.Tensor, ids_nota: torch.Tensor
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Pasa `PRE + nota` una vez y devuelve llaves y valores del tramo de la nota, por capa."""
    dispositivo = next(modelo.parameters()).device
    ids = torch.cat([ids_pre, ids_nota]).unsqueeze(0).to(dispositivo)
    ctx = atencion.Contexto(modo="grabar", almacen=None)
    with torch.no_grad(), atencion.usar(ctx):
        modelo(input_ids=ids, use_cache=False)
    n_pre = len(ids_pre)
    capas = range(modelo.config.num_hidden_layers)
    llaves = tuple(ctx.grabado[i][0][:, n_pre:, :].clone() for i in capas)
    valores = tuple(ctx.grabado[i][1][:, n_pre:, :].clone() for i in capas)
    return llaves, valores


def _mascaras_contiguas(modelo, ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Máscaras nativas calculadas con posiciones contiguas.

    Un salto en `position_ids` lo toma `transformers` por secuencias empaquetadas y
    separaría PRE de ASK; por eso las máscaras se construyen aparte y se pasan hechas.
    """
    embeddings = modelo.get_input_embeddings()(ids)
    argumentos = {
        "config": modelo.config,
        "inputs_embeds": embeddings,
        "attention_mask": None,
        "cache": None,
        "position_ids": torch.arange(ids.shape[1], device=ids.device).unsqueeze(0),
    }
    return {
        "full_attention": create_causal_mask(**argumentos),
        "sliding_attention": create_sliding_window_causal_mask(**argumentos),
    }


def _validar(modelo, almacen: Almacen) -> None:
    if modelo.config._attn_implementation != atencion.NOMBRE:
        raise ValueError(
            f"el modelo no usa la atención {atencion.NOMBRE!r}: la memoria se ignoraría"
        )
    p = next(modelo.parameters())
    k = almacen.llaves[0]
    if k.dtype != p.dtype or k.device != p.device:
        raise ValueError(
            f"el almacén ({k.dtype}, {k.device}) no coincide con el modelo ({p.dtype}, {p.device}): "
            "revisa dtype y dispositivo"
        )


def logits_con_memoria(
    modelo,
    ids_pre: torch.Tensor,
    ids_ask: torch.Tensor,
    almacen: Almacen,
    filtro: atencion.Filtro | None = None,
    capas: frozenset[int] | None = None,
) -> torch.Tensor:
    """Logits `[len(ask), vocab]` de la pregunta leyendo los recuerdos del almacén."""
    _validar(modelo, almacen)
    dispositivo = next(modelo.parameters()).device
    ids = torch.cat([ids_pre, ids_ask]).unsqueeze(0).to(dispositivo)
    pos = posiciones(len(ids_pre), len(ids_ask), almacen.hueco).to(dispositivo)
    ctx = atencion.Contexto(modo="leer", almacen=almacen, filtro=filtro, capas=capas)
    with torch.no_grad(), atencion.usar(ctx):
        salida = modelo(
            input_ids=ids,
            position_ids=pos,
            attention_mask=_mascaras_contiguas(modelo, ids),
            use_cache=False,
        )
    if ctx.llamadas != modelo.config.num_hidden_layers:
        raise RuntimeError(f"la atención registrada se llamó {ctx.llamadas} veces")
    return salida.logits[0, len(ids_pre):]
