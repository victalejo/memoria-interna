"""Almacén inmutable de recuerdos: llaves y valores de atención por capa."""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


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
        if n == 0:
            raise ValueError("la nota está vacía")
        for capa, (k, v) in enumerate(zip(llaves, valores)):
            if k.shape[1] != n or v.shape[1] != n:
                raise ValueError(
                    f"capa {capa}: la nota tiene {tuple(k.shape)} llaves y {tuple(v.shape)} "
                    f"valores, y se esperaban {n} tokens en todas las capas"
                )
        inicio = self.total_tokens()
        return Almacen(
            llaves=tuple(torch.cat([a, b], dim=1) for a, b in zip(self.llaves, llaves)),
            valores=tuple(torch.cat([a, b], dim=1) for a, b in zip(self.valores, valores)),
            notas=self.notas + (Nota(id, inicio, inicio + n),),
            largo_pre=self.largo_pre,
            hueco=max(self.hueco, n),
        )

    def sin_notas(self, ids: Collection[str]) -> "Almacen":
        """Devuelve un almacén sin esas notas; nada más cambia. KeyError si falta alguna."""
        ids = set(ids)
        desconocidas = ids - {n.id for n in self.notas}
        if desconocidas:
            raise KeyError(sorted(desconocidas))
        quedan = [n for n in self.notas if n.id not in ids]
        trozos = [torch.arange(n.inicio, n.fin) for n in quedan]
        indice = torch.cat(trozos) if trozos else torch.arange(0)
        indice = indice.to(self.llaves[0].device)
        notas, inicio = [], 0
        for n in quedan:
            largo = n.fin - n.inicio
            notas.append(Nota(n.id, inicio, inicio + largo))
            inicio += largo
        return Almacen(
            llaves=tuple(k.index_select(1, indice) for k in self.llaves),
            valores=tuple(v.index_select(1, indice) for v in self.valores),
            notas=tuple(notas),
            largo_pre=self.largo_pre,
            hueco=max((n.fin - n.inicio for n in notas), default=0),
        )

    def guardar(self, carpeta: Path) -> None:
        """`kv.safetensors` con los tensores e `indice.json` con las notas."""
        carpeta.mkdir(parents=True, exist_ok=True)
        tensores = {f"k{i}": k.contiguous() for i, k in enumerate(self.llaves)}
        tensores |= {f"v{i}": v.contiguous() for i, v in enumerate(self.valores)}
        save_file(tensores, str(carpeta / "kv.safetensors"))
        indice = {
            "largo_pre": self.largo_pre,
            "hueco": self.hueco,
            "notas": [[n.id, n.inicio, n.fin] for n in self.notas],
        }
        (carpeta / "indice.json").write_text(json.dumps(indice), encoding="utf-8")

    @staticmethod
    def cargar(carpeta: Path, dispositivo: str) -> "Almacen":
        tensores = load_file(str(carpeta / "kv.safetensors"), device=dispositivo)
        indice = json.loads((carpeta / "indice.json").read_text(encoding="utf-8"))
        capas = len(tensores) // 2
        return Almacen(
            llaves=tuple(tensores[f"k{i}"] for i in range(capas)),
            valores=tuple(tensores[f"v{i}"] for i in range(capas)),
            notas=tuple(Nota(i, a, b) for i, a, b in indice["notas"]),
            largo_pre=indice["largo_pre"],
            hueco=indice["hueco"],
        )
