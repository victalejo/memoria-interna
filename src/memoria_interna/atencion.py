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


def _dtype_softmax(dtype: torch.dtype) -> torch.dtype:
    """float32 para float16, bfloat16 y float32 (igual que la atención original); float64 queda en float64."""
    return torch.float64 if dtype == torch.float64 else torch.float32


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

    if ctx is not None and ctx.modo == "grabar":
        ctx.grabado[module.layer_idx] = (key[0].detach().clone(), value[0].detach().clone())

    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    pesos = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if softcap is not None:
        pesos = torch.tanh(pesos / softcap) * softcap
    if attention_mask is not None:
        pesos = pesos + attention_mask

    if ctx is not None and ctx.modo == "leer" and ctx.almacen.total_tokens() > 0:
        # La memoria se lee sin máscara causal ni ventana: son recuerdos, no contexto.
        capa = module.layer_idx
        k_mem = repeat_kv(ctx.almacen.llaves[capa].unsqueeze(0), module.num_key_value_groups)
        v_mem = repeat_kv(ctx.almacen.valores[capa].unsqueeze(0), module.num_key_value_groups)
        s_mem = torch.matmul(query, k_mem.transpose(2, 3)) * scaling
        if softcap is not None:
            s_mem = torch.tanh(s_mem / softcap) * softcap
        # Las filas de PRE no leen la memoria: en el prompt original no ven las notas.
        es_pre = torch.arange(query.shape[2], device=query.device) < ctx.almacen.largo_pre
        s_mem = s_mem.masked_fill(es_pre[None, None, :, None], torch.finfo(s_mem.dtype).min)
        pesos = torch.cat([s_mem, pesos], dim=-1)
        value_states = torch.cat([v_mem, value_states], dim=2)

    pesos = nn.functional.softmax(pesos, dim=-1, dtype=_dtype_softmax(query.dtype)).to(query.dtype)
    salida = torch.matmul(pesos, value_states).transpose(1, 2).contiguous()
    return salida, pesos


def registrar() -> None:
    """Registra la función y su máscara (idempotente)."""
    AttentionInterface.register(NOMBRE, atencion_memoria)
    AttentionMaskInterface.register(NOMBRE, eager_mask)
