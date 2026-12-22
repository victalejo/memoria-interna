"""Traza de lo que E lee de la memoria. Solo observa: envuelve las funciones congeladas y devuelve su salida intacta."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
from transformers.modeling_utils import AttentionInterface

from memoria_interna import atencion
from memoria_interna.almacen import Almacen
from envoltorio_memoria import CLASES, PREFIJO

COLUMNAS = ("total", "nota", *CLASES)


@dataclass
class Traza:
    """Por capa: huecos y atención a la memoria que van a la nota correcta y a cada clase, sobre las filas de la pregunta."""

    grupos: torch.Tensor  # [memoria, 5]: total, nota correcta, prefijo, contenido, cierre
    codigo: torch.Tensor  # [memoria]: identifica (posición, token) del prefijo; −1 en lo demás
    largo_pre: int
    capas: list[dict] = field(default_factory=list)

    def anotar(self, capa: int, conserva: torch.Tensor, pesos: torch.Tensor) -> None:
        c = conserva[0, :, self.largo_pre:]  # [cabezas, filas, memoria]
        w = pesos[0, :, self.largo_pre:, : c.shape[-1]].double()
        por_fila = c.sum(-1)
        k = int(por_fila[0, 0])
        if not bool((por_fila == k).all()):
            raise RuntimeError("el filtro no dejó el mismo número de recuerdos en todas las filas")
        cod = self.codigo[c.nonzero()[:, 2]].reshape(*por_fila.shape, k)
        copias = (cod[..., 0] >= 0) & (cod == cod[..., :1]).all(-1)
        self.capas.append({
            "capa": capa, "k": k, "lecturas": por_fila.numel(), "copias": int(copias.sum()),
            "huecos": (c.sum((0, 1)).double() @ self.grupos).tolist(), "atencion": (w.sum((0, 1)) @ self.grupos).tolist(),
        })


def preparar(al: Almacen, clases: Mapping[str, torch.Tensor], ids: Mapping[str, list[int]], id_nota: str) -> Traza:
    """`clases` e `ids` son los de las columnas que quedan en `al`, en su orden."""
    dispositivo = al.llaves[0].device
    grupos = torch.zeros(al.total_tokens(), len(COLUMNAS), dtype=torch.float64)
    codigo = torch.full((al.total_tokens(),), -1)
    grupos[:, 0] = 1
    vistos: dict[tuple[int, int], int] = {}
    for n in al.notas:
        c = clases[n.id]
        if len(c) != n.fin - n.inicio or len(ids[n.id]) != len(c):
            raise ValueError(f"{n.id}: clases o ids no corresponden a sus columnas")
        grupos[torch.arange(n.inicio, n.fin), 2 + c] = 1
        if n.id == id_nota:
            grupos[n.inicio:n.fin, 1] = 1
        for j in range(len(c)):
            if c[j] == PREFIJO:
                codigo[n.inicio + j] = vistos.setdefault((j, ids[n.id][j]), len(vistos))
    return Traza(grupos.to(dispositivo), codigo.to(dispositivo), al.largo_pre)


@contextlib.contextmanager
def trazar(traza: Traza):
    """Mientras dura, cada capa que lee memoria con filtro queda anotada en `traza`."""
    seleccion, visto = atencion._seleccion, {}

    def con_seleccion(*args):
        visto["conserva"] = seleccion(*args)
        return visto["conserva"]

    def con_atencion(module, *args, **kwargs):
        visto.clear()
        salida, pesos = atencion.atencion_memoria(module, *args, **kwargs)
        if "conserva" in visto:
            traza.anotar(module.layer_idx, visto["conserva"], pesos)
        return salida, pesos

    atencion._seleccion = con_seleccion
    AttentionInterface.register(atencion.NOMBRE, con_atencion)
    try:
        yield traza
    finally:
        atencion._seleccion = seleccion
        atencion.registrar()


def proporciones(traza: Traza) -> list[float]:
    """Parte de los tokens de la memoria que es de cada grupo: lo que tocaría por azar."""
    s = traza.grupos.sum(0)
    return (s / s[0]).tolist()
