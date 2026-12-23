"""K/V guardadas en 32, 16 u 8 bits. En 8, enteros con una escala por capa, cabeza y token, para K y V por separado."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from memoria_interna.almacen import Almacen, Nota

FORMATOS = (32, 16, 8)
KV = tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]
Guardado = tuple[tuple[tuple[torch.Tensor, ...], ...], ...]  # [K o V][capa] -> tensores que se guardan


def comprimir(kv: KV, bits: int) -> Guardado:
    def uno(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if bits == 32:
            return (t,)
        if bits == 16:
            return (t.to(torch.bfloat16),)
        if bits != 8:
            raise ValueError(f"formato desconocido: {bits}")
        escala = (t.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(torch.finfo(t.dtype).tiny)  # [cabezas, tokens, 1]
        return (t / escala).round().clamp(-127, 127).to(torch.int8), escala

    return tuple(tuple(uno(t) for t in x) for x in kv)


def descomprimir(g: Guardado, dispositivo, dtype: torch.dtype = torch.float32) -> KV:
    def uno(partes: tuple[torch.Tensor, ...]) -> torch.Tensor:
        t, *escala = (p.to(dispositivo) for p in partes)
        return t.to(dtype) * escala[0] if escala else t.to(dtype)

    return tuple(tuple(uno(p) for p in x) for x in g)


def en_ram(g: Guardado) -> Guardado:
    return tuple(tuple(tuple(t.cpu() for t in p) for p in x) for x in g)


def bytes_de(g: Guardado) -> int:
    """Incluye las escalas."""
    return sum(t.numel() * t.element_size() for x in g for p in x for t in p)


def juntar(kvs: Sequence[KV], ids: Sequence[str], largo_pre: int) -> Almacen:
    """Las notas, en ese orden, con el hueco de la más larga."""
    notas, inicio = [], 0
    for i, kv in zip(ids, kvs, strict=True):
        n = kv[0][0].shape[1]
        notas.append(Nota(i, inicio, inicio + n))
        inicio += n
    llaves, valores = (tuple(torch.cat(capas, dim=1) for capas in zip(*(kv[x] for kv in kvs), strict=True)) for x in (0, 1))
    return Almacen(llaves, valores, tuple(notas), largo_pre, max(n.fin - n.inicio for n in notas))
