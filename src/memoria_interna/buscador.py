"""Brazo C: búsqueda por similitud (coseno exacto) sobre las notas de una persona."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

import torch

PREFIJO_BGE = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class Buscador:
    vectores: torch.Tensor  # [N, d], normalizados
    ids: tuple[str, ...]

    @staticmethod
    def construir(codificar: Callable[[Sequence[str]], torch.Tensor], notas: Mapping[str, str]) -> "Buscador":
        ids = tuple(notas)
        v = codificar([notas[i] for i in ids])
        return Buscador(torch.nn.functional.normalize(v.float(), dim=-1), ids)

    def buscar(self, vector_consulta: torch.Tensor, n: int) -> tuple[str, ...]:
        """Los `n` ids más parecidos, el más parecido primero."""
        q = torch.nn.functional.normalize(vector_consulta.float(), dim=-1)
        sims = self.vectores @ q
        orden = torch.argsort(sims, descending=True, stable=True)[: min(n, len(self.ids))]
        return tuple(self.ids[i] for i in orden.tolist())

    def sin(self, ids: Collection[str]) -> "Buscador":
        quedan = [i for i, x in enumerate(self.ids) if x not in set(ids)]
        return Buscador(self.vectores[quedan], tuple(self.ids[i] for i in quedan))


class CodificadorBge:
    """bge-small / bge-base con `transformers`: vector CLS normalizado, en CPU."""

    def __init__(self, nombre: str, revision: str, prefijo_consulta: bool) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(nombre, revision=revision)
        self.modelo = AutoModel.from_pretrained(nombre, revision=revision, dtype=torch.float32).eval()
        self.prefijo_consulta = prefijo_consulta

    def _codificar(self, textos: Sequence[str]) -> torch.Tensor:
        salidas = []
        with torch.no_grad():
            for i in range(0, len(textos), 32):
                lote = self.tok(list(textos[i : i + 32]), padding=True, truncation=True,
                                max_length=256, return_tensors="pt")
                cls = self.modelo(**lote).last_hidden_state[:, 0]
                salidas.append(torch.nn.functional.normalize(cls, dim=-1))
        return torch.cat(salidas)

    def documentos(self, textos: Sequence[str]) -> torch.Tensor:
        return self._codificar(textos)

    def consulta(self, textos: Sequence[str]) -> torch.Tensor:
        if self.prefijo_consulta:
            textos = [PREFIJO_BGE + t for t in textos]
        return self._codificar(textos)
