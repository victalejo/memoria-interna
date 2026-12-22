"""Memorias M0, M1 y M2 y condiciones a–e del experimento exploratorio del envoltorio.

Solo se quitan columnas o notas de K/V ya codificadas con el envoltorio completo; nada se vuelve a codificar. El hueco
queda fijo en el de M0 de la persona de la pregunta: `Almacen.sin_notas` lo recalcula y aquí se repone siempre.
"""

from __future__ import annotations

import random
from collections.abc import Collection, Mapping
from dataclasses import replace

import torch

from memoria_interna import plantillas
from memoria_interna.almacen import Almacen, Nota

PREFIJO, CONTENIDO, CIERRE = 0, 1, 2
CLASES = ("prefijo", "contenido", "cierre")
APERTURA = 'I told you earlier: "'
QUITAR = {"M0": frozenset(), "M1": frozenset({PREFIJO}), "M2": frozenset({PREFIJO, CIERRE})}
CONDICIONES = ("a", "b", "c", "d", "e")


def tema(id_nota: str) -> str:
    return id_nota.rsplit(":", 1)[0]


def clasificar(tokenizador, texto: str) -> tuple[list[int], torch.Tensor]:
    """(ids, clase de cada token) de una nota, con los offsets del tokenizador.

    Un token que mezcla contenido y cierre («."») cuenta como cierre. Uno que mezcla la comilla de apertura con el
    contenido cuenta como prefijo si del contenido solo lleva comillas («""»); si llevara algo más, es un error.
    """
    completo = plantillas.nota(texto)
    ini, fin = len(APERTURA), len(APERTURA) + len(texto)
    if completo[:ini] != APERTURA or completo[ini:fin] != texto:
        raise ValueError("la plantilla de la nota no es la esperada")
    s = tokenizador(completo, add_special_tokens=False, return_offsets_mapping=True)
    clases = []
    for a, b in s["offset_mapping"]:
        if b > fin:
            clases.append(CIERRE)
        elif a >= ini:
            clases.append(CONTENIDO)
        elif b <= ini or not completo[ini:b].strip('"'):
            clases.append(PREFIJO)
        else:
            raise ValueError(f"token mixto de prefijo y contenido: {completo[a:b]!r}")
    if clases != sorted(clases) or set(clases) != {PREFIJO, CONTENIDO, CIERRE}:
        raise ValueError("la nota no tiene prefijo, contenido y cierre en ese orden")
    return list(s["input_ids"]), torch.tensor(clases)


def recortar(al: Almacen, clases: Mapping[str, torch.Tensor], quitar: Collection[int]) -> Almacen:
    """Quita de cada nota las columnas de esas clases. El hueco y lo que queda no cambian."""
    indices, notas, inicio = [], [], 0
    for n in al.notas:
        c = clases[n.id]
        if len(c) != n.fin - n.inicio:
            raise ValueError(f"{n.id}: {len(c)} clases para {n.fin - n.inicio} tokens")
        quedan = torch.tensor([i for i, x in enumerate(c.tolist()) if x not in quitar], dtype=torch.long)
        if len(quedan) == 0:
            raise ValueError(f"{n.id} se queda sin tokens")
        indices.append(quedan + n.inicio)
        notas.append(Nota(n.id, inicio, inicio + len(quedan)))
        inicio += len(quedan)
    indice = torch.cat(indices).to(al.llaves[0].device)
    return Almacen(tuple(k.index_select(1, indice) for k in al.llaves), tuple(v.index_select(1, indice) for v in al.valores),
                   tuple(notas), al.largo_pre, al.hueco)


def clases_recortadas(clases: torch.Tensor, quitar: Collection[int]) -> torch.Tensor:
    return torch.tensor([x for x in clases.tolist() if x not in quitar])


def quitadas(condicion: str, id_nota: str, propias: Collection[str], ajenas: Collection[str]) -> tuple[str, frozenset[str]]:
    """("propia" | "ajena", ids que se quitan de esa memoria) para una pregunta."""
    if condicion not in CONDICIONES:
        raise ValueError(f"condición desconocida: {condicion!r}")
    if id_nota not in propias or id_nota in ajenas:
        raise ValueError(f"{id_nota} no es una nota de la persona de la pregunta")
    origen, notas = ("ajena", ajenas) if condicion in "de" else ("propia", propias)
    if condicion in "ad":
        return origen, frozenset()
    if condicion == "b":
        return origen, frozenset({id_nota})
    return origen, frozenset(i for i in notas if tema(i) == tema(id_nota))


def sin_notas_con_hueco(al: Almacen, ids: Collection[str], hueco: int) -> Almacen:
    return replace(al.sin_notas(ids) if ids else al, hueco=hueco)


def nota_ajena(item_id: str, id_nota: str, ajenas: Collection[str], semilla: int) -> str:
    """Una nota al azar de la otra persona y de otro tema; depende solo de la semilla y de la pregunta."""
    posibles = sorted(i for i in ajenas if tema(i) != tema(id_nota))
    return random.Random(f"{semilla}:{item_id}:B-ajena").choice(posibles)


def mas_largas(al: Almacen, hueco: int) -> list[str]:
    return [n.id for n in al.notas if n.fin - n.inicio > hueco]


def diferencias_del_prefijo(al: Almacen, clases: Mapping[str, torch.Tensor], ids: Mapping[str, list[int]]) -> list[dict]:
    """Control 4, por capa: cuánto difieren entre notas las K/V del mismo token del prefijo en la misma posición.

    Absoluta: máximo sobre los elementos de (máximo − mínimo entre notas), o sea, la mayor diferencia entre dos notas.
    Relativa: esa diferencia dividida por el mayor valor absoluto de esas mismas K (o V) en la capa.
    """
    grupos: dict[tuple[int, int], list[int]] = {}
    for n in al.notas:
        for j in range(int((clases[n.id] == PREFIJO).sum())):
            grupos.setdefault((j, ids[n.id][j]), []).append(n.inicio + j)
    grupos = {k: v for k, v in grupos.items() if len(v) > 1}
    salida = []
    for capa, par in enumerate(zip(al.llaves, al.valores)):
        fila = {"capa": capa}
        for nombre, t in zip(("k", "v"), par):
            difs, mayor, iguales = [], 0.0, True
            for columnas in grupos.values():
                x = t[:, columnas, :]
                difs.append(float((x.amax(1) - x.amin(1)).max()))
                mayor = max(mayor, float(x.abs().max()))
                iguales &= bool((x == x[:, :1]).all())
            fila |= {f"{nombre}_abs": max(difs), f"{nombre}_rel": max(difs) / mayor if mayor else 0.0, f"{nombre}_identicas": iguales}
        salida.append(fila)
    return salida
