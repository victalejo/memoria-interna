"""Los seis brazos: A sin memoria, B nota exacta, C buscador, D todas las notas,
E0 memoria sin filtro y E memoria con filtro. Mismo modelo, mismas plantillas."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace

import torch
from transformers import DynamicCache

from memoria_interna import plantillas, puntuacion
from memoria_interna.almacen import Almacen
from memoria_interna.atencion import Filtro
from memoria_interna.buscador import Buscador
from memoria_interna.examen import Item
from memoria_interna.lectura import construir_almacen, logits_con_memoria

BRAZOS = ("A", "B", "C", "D", "E0", "E")
MARGEN_ASK = 400  # tokens que se reservan para la pregunta al decidir si D cabe


@dataclass(frozen=True)
class NoCabe:
    motivo: str
    tokens: int


@dataclass(frozen=True)
class PrefijoD:
    cache: DynamicCache
    n_tokens: int


@dataclass(frozen=True)
class Respuesta:
    indice: int
    logprobs: tuple[float, ...]
    tokens_prompt: int  # tokens que ve el modelo como contexto (en D incluye las notas)
    tokens_procesados: int  # tokens que realmente pasan por el modelo en esta pregunta
    latencia_ms: float


@dataclass(frozen=True)
class Recursos:
    modelo: object
    tokenizador: object
    plantilla: plantillas.Plantilla
    textos: Mapping[str, str]  # id de nota -> texto de la preferencia, solo las vigentes
    semilla: int
    ids_pre: torch.Tensor
    n_notas_c: int = 5
    consulta: Callable | None = None
    buscador: Buscador | None = None
    almacen: Almacen | None = None
    filtro: Filtro | None = None
    prefijo_d: PrefijoD | NoCabe | None = None
    trozo_prefijo: int = 512
    _memo_opciones: dict = field(default_factory=dict, compare=False, repr=False)

    def ids_opciones(self, item: Item) -> list[int]:
        et = tuple(plantillas.etiquetas(item))
        if et not in self._memo_opciones:
            self._memo_opciones[et] = puntuacion.ids_de_opciones(self.tokenizador, et)
        return self._memo_opciones[et]

    def sin_notas(self, ids: Collection[str]) -> "Recursos":
        """Los mismos recursos tras borrar notas: todas las estructuras pierden esas notas."""
        quitar = set(ids)
        textos = {i: t for i, t in self.textos.items() if i not in quitar}
        return replace(
            self,
            textos=textos,
            buscador=self.buscador.sin(quitar) if self.buscador else None,
            almacen=self.almacen.sin_notas(quitar) if self.almacen else None,
            prefijo_d=(
                _prefijo(self.modelo, self.tokenizador, self.ids_pre, textos, self.trozo_prefijo)
                if self.prefijo_d is not None else None
            ),
        )


def _ids_nota(tokenizador, texto: str) -> torch.Tensor:
    return torch.tensor(tokenizador(plantillas.nota(texto), add_special_tokens=False)["input_ids"])


def construir_prefijo_d(modelo, ids_pre, ids_notas, trozo: int = 512) -> PrefijoD | NoCabe:
    """Caché nativa de `PRE + todas las notas`, calculada por trozos para no gastar RAM."""
    ids = torch.cat([ids_pre, *ids_notas]) if ids_notas else ids_pre
    contexto = modelo.config.max_position_embeddings
    if len(ids) + MARGEN_ASK > contexto:
        return NoCabe(f"{len(ids)} tokens de notas + {MARGEN_ASK} de pregunta superan el contexto de {contexto}", len(ids))
    cache = DynamicCache(config=modelo.config)
    with torch.no_grad():
        for i in range(0, len(ids), trozo):
            modelo(input_ids=ids[i : i + trozo][None], cache=cache, use_cache=True, logits_to_keep=1)
    return PrefijoD(cache, len(ids))


def _prefijo(modelo, tokenizador, ids_pre, textos, trozo):
    return construir_prefijo_d(modelo, ids_pre, [_ids_nota(tokenizador, t) for t in textos.values()], trozo)


def preparar(
    modelo, tokenizador, plantilla, unidades, *, brazos: set[str], semilla: int,
    codificar_docs=None, codificar_consulta=None, n_notas_c: int = 5,
    filtro: Filtro | None = None, trozo_prefijo: int = 512,
) -> Recursos:
    """Construye solo lo que necesitan los brazos pedidos (la memoria cuesta una pasada por nota)."""
    textos = {u.id: u.preferencia for u in unidades}
    ids_pre = plantillas.pre_ids(tokenizador, plantilla)
    buscador = Buscador.construir(codificar_docs, textos) if "C" in brazos else None
    almacen = None
    if brazos & {"E0", "E"}:
        almacen = construir_almacen(modelo, ids_pre, {i: _ids_nota(tokenizador, t) for i, t in textos.items()})
    prefijo = _prefijo(modelo, tokenizador, ids_pre, textos, trozo_prefijo) if "D" in brazos else None
    return Recursos(modelo, tokenizador, plantilla, textos, semilla, ids_pre, n_notas_c,
                    codificar_consulta, buscador, almacen, filtro, prefijo, trozo_prefijo)


def _textos_de(brazo: str, item: Item, rec: Recursos) -> list[str]:
    if brazo == "A":
        return []
    if brazo == "B":
        if item.id_nota in rec.textos:
            return [rec.textos[item.id_nota]]
        azar = random.Random(f"{rec.semilla}:{item.id}:B")
        return [rec.textos[azar.choice(sorted(rec.textos))]]
    ids = rec.buscador.buscar(rec.consulta([item.texto])[0], rec.n_notas_c)
    return [rec.textos[i] for i in reversed(ids)]  # la más parecida, junto a la pregunta


def ids_prompt(brazo: str, item: Item, rec: Recursos) -> torch.Tensor:
    """Prompt completo de A, B y C: PRE + notas + ASK."""
    p = plantillas.piezas(rec.tokenizador, rec.plantilla, item, _textos_de(brazo, item, rec))
    return torch.cat([p.ids_pre, *p.ids_notas, p.ids_ask])


def _calcular(brazo: str, item: Item, rec: Recursos) -> tuple[torch.Tensor, int, int]:
    m = rec.modelo
    with torch.no_grad():
        if brazo in ("A", "B", "C"):
            ids = ids_prompt(brazo, item, rec)
            logits = m(input_ids=ids[None], use_cache=False, logits_to_keep=1).logits[0, -1]
            return logits, len(ids), len(ids)
        p = plantillas.piezas(rec.tokenizador, rec.plantilla, item, [])
        if brazo == "D":
            cache = copy.deepcopy(rec.prefijo_d.cache)
            logits = m(input_ids=p.ids_ask[None], cache=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
            return logits, rec.prefijo_d.n_tokens + len(p.ids_ask), len(p.ids_ask)
        filtro = None
        if brazo == "E":
            if rec.filtro is None:
                raise ValueError("el brazo E necesita un filtro configurado")
            filtro = rec.filtro
        logits = logits_con_memoria(m, p.ids_pre, p.ids_ask, rec.almacen, filtro, solo_ultimo=True)[-1]
        n = len(p.ids_pre) + len(p.ids_ask)
        return logits, n, n


def logits_ultimo(brazo: str, item: Item, rec: Recursos) -> torch.Tensor:
    return _calcular(brazo, item, rec)[0]


def responder(brazo: str, item: Item, rec: Recursos) -> Respuesta | NoCabe:
    if brazo not in BRAZOS:
        raise ValueError(f"brazo desconocido: {brazo!r}")
    if brazo == "D" and isinstance(rec.prefijo_d, NoCabe):
        return rec.prefijo_d
    t0 = time.perf_counter()
    logits, n_prompt, n_proc = _calcular(brazo, item, rec)
    indice, lp = puntuacion.elegir(logits, rec.ids_opciones(item))
    return Respuesta(indice, tuple(lp), n_prompt, n_proc, (time.perf_counter() - t0) * 1000)
