"""Función de atención "memoria", registrada en `transformers`.

Con memoria vacía repite las operaciones de `eager_attention_forward`.
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import nn
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.modeling_utils import AttentionInterface
from transformers.models.gemma2.modeling_gemma2 import repeat_kv

NOMBRE = "memoria"


@dataclass(frozen=True)
class Filtro:
    k: int
    umbral: float | None
    puntaje: Literal["nativo", "coseno"]


@dataclass
class Contexto:
    modo: Literal["leer", "grabar"]
    almacen: object
    filtro: Filtro | None = None
    capas: frozenset[int] | None = None
    llamadas: int = 0
    grabado: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


_activo: contextvars.ContextVar[Contexto | None] = contextvars.ContextVar(
    "contexto_memoria", default=None
)


@contextlib.contextmanager
def usar(ctx: Contexto):
    token = _activo.set(ctx)
    try:
        yield ctx
    finally:
        _activo.reset(token)


def atencion_memoria(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    softcap: float | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    ctx = _activo.get()
    if ctx is not None:
        ctx.llamadas += 1
    if scaling is None:
        scaling = module.head_dim**-0.5

    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    pesos = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if softcap is not None:
        pesos = torch.tanh(pesos / softcap) * softcap
    if attention_mask is not None:
        pesos = pesos + attention_mask
    pesos = nn.functional.softmax(pesos, dim=-1, dtype=torch.float32).to(query.dtype)
    salida = torch.matmul(pesos, value_states).transpose(1, 2).contiguous()
    return salida, pesos


def registrar() -> None:
    """Registra la función y su máscara (idempotente)."""
    AttentionInterface.register(NOMBRE, atencion_memoria)
    AttentionMaskInterface.register(NOMBRE, eager_mask)
