"""Función de atención "memoria", registrada en `transformers`.

Con memoria vacía repite las operaciones de `eager_attention_forward`.
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.modeling_utils import AttentionInterface
from transformers.models.gemma2.modeling_gemma2 import repeat_kv

if TYPE_CHECKING:
    from memoria_interna.almacen import Almacen

NOMBRE = "memoria"


@dataclass(frozen=True)
class Filtro:
    k: int
    umbral: float | None
    puntaje: Literal["nativo", "coseno"]
    capas: frozenset[int] | None = None  # capas que leen memoria (None = todas)


@dataclass
class Contexto:
    modo: Literal["leer", "grabar"]
    almacen: "Almacen | None"
    filtro: Filtro | None = None
    capas: frozenset[int] | None = None
    llamadas: int = 0
    estadisticas: dict | None = None  # si no es None: acumula n, suma y suma de cuadrados del puntaje nativo de memoria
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


def _seleccion(
    filtro: Filtro, s_mem: torch.Tensor, query: torch.Tensor, k_mem: torch.Tensor
) -> torch.Tensor:
    """Máscara booleana `[1, cabezas, consultas, memoria]` de los recuerdos que se conservan."""
    if filtro.puntaje == "coseno":
        puntaje = nn.functional.normalize(query, dim=-1) @ nn.functional.normalize(
            k_mem, dim=-1
        ).transpose(2, 3)
    else:
        puntaje = s_mem
    k = min(filtro.k, puntaje.shape[-1])
    indices = puntaje.topk(k, dim=-1).indices
    conserva = torch.zeros_like(puntaje, dtype=torch.bool).scatter_(-1, indices, True)
    if filtro.umbral is not None:
        conserva &= puntaje >= filtro.umbral
    return conserva


def _leer_memoria(ctx, module, query, largo_clave, scaling, softcap):
    """Logits y valores de los recuerdos para esta capa, o None si no se lee memoria."""
    if ctx is None or ctx.modo != "leer" or ctx.almacen.total_tokens() == 0:
        return None
    capa = module.layer_idx
    if ctx.capas is not None and capa not in ctx.capas:
        return None
    if largo_clave != query.shape[2] or query.shape[2] <= ctx.almacen.largo_pre:
        raise RuntimeError(
            "la memoria no se puede leer con caché de generación: la consulta tiene "
            f"{query.shape[2]} filas y la clave {largo_clave}; usa use_cache=False"
        )
    grupos = module.num_key_value_groups
    k_mem = repeat_kv(ctx.almacen.llaves[capa].unsqueeze(0), grupos)
    v_mem = repeat_kv(ctx.almacen.valores[capa].unsqueeze(0), grupos)
    s_mem = torch.matmul(query, k_mem.transpose(2, 3)) * scaling
    if softcap is not None:
        s_mem = torch.tanh(s_mem / softcap) * softcap
    es_pre = torch.arange(query.shape[2], device=query.device) < ctx.almacen.largo_pre
    if ctx.estadisticas is not None:  # calibración de los umbrales μ y σ: solo filas de la pregunta, antes de filtrar
        v = s_mem[:, :, ~es_pre, :].double()
        e = ctx.estadisticas
        e["n"] = e.get("n", 0) + v.numel()
        e["suma"] = e.get("suma", 0.0) + float(v.sum())
        e["suma_cuadrados"] = e.get("suma_cuadrados", 0.0) + float((v * v).sum())
    bloqueado = torch.finfo(s_mem.dtype).min
    if ctx.filtro is not None:
        conserva = _seleccion(ctx.filtro, s_mem, query, k_mem)
        s_mem = s_mem.masked_fill(~conserva, bloqueado)
    # Las filas de PRE no leen la memoria: en el prompt original no ven las notas.
    s_mem = s_mem.masked_fill(es_pre[None, None, :, None], bloqueado)
    return s_mem, v_mem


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

    memoria = _leer_memoria(ctx, module, query, key.shape[2], scaling, softcap)
    if memoria is not None:
        s_mem, v_mem = memoria
        pesos = torch.cat([s_mem, pesos], dim=-1)
        value_states = torch.cat([v_mem, value_states], dim=2)

    pesos = nn.functional.softmax(pesos, dim=-1, dtype=_dtype_softmax(query.dtype)).to(query.dtype)
    salida = torch.matmul(pesos, value_states).transpose(1, 2).contiguous()
    return salida, pesos


def registrar() -> None:
    """Registra la función y su máscara (idempotente)."""
    AttentionInterface.register(NOMBRE, atencion_memoria)
    AttentionMaskInterface.register(NOMBRE, eager_mask)
