"""Almacén inmutable de recuerdos: llaves y valores de atención por capa."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Nota:
    id: str
    inicio: int  # rango [inicio, fin) dentro del almacén, en tokens
    fin: int


@dataclass(frozen=True)
class Almacen:
    """Por capa, tensores `[cabezas_kv, tokens, dim_cabeza]`."""

    llaves: tuple[torch.Tensor, ...]
    valores: tuple[torch.Tensor, ...]
    notas: tuple[Nota, ...]
    largo_pre: int
    hueco: int

    @staticmethod
    def vacio(modelo, largo_pre: int) -> "Almacen":
        cfg = modelo.config
        p = next(modelo.parameters())
        forma = (cfg.num_key_value_heads, 0, cfg.head_dim)
        vacio = tuple(
            torch.empty(forma, dtype=p.dtype, device=p.device)
            for _ in range(cfg.num_hidden_layers)
        )
        return Almacen(vacio, vacio, (), largo_pre, 0)

    def total_tokens(self) -> int:
        return int(self.llaves[0].shape[1])

    def con_nota(
        self,
        id: str,
        llaves: tuple[torch.Tensor, ...],
        valores: tuple[torch.Tensor, ...],
    ) -> "Almacen":
        """Devuelve un almacén nuevo con la nota añadida al final; no modifica este."""
        if any(n.id == id for n in self.notas):
            raise ValueError(f"la nota {id!r} ya está en el almacén")
        if len(llaves) != len(self.llaves) or len(valores) != len(self.valores):
            raise ValueError("faltan capas en la nota")
        n = int(llaves[0].shape[1])
        inicio = self.total_tokens()
        return Almacen(
            llaves=tuple(torch.cat([a, b], dim=1) for a, b in zip(self.llaves, llaves)),
            valores=tuple(torch.cat([a, b], dim=1) for a, b in zip(self.valores, valores)),
            notas=self.notas + (Nota(id, inicio, inicio + n),),
            largo_pre=self.largo_pre,
            hueco=max(self.hueco, n),
        )
