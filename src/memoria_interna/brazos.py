"""Los seis brazos: A sin memoria, B nota exacta, C buscador, D todas las notas,
E0 memoria sin filtro y E memoria con filtro. Mismo modelo, mismas plantillas."""

from __future__ import annotations

import contextlib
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

BRAZOS = ("A", "B", "C", "D", "E0", "E", "E0N")  # E0N: diagnóstico secundario de E0 (n notas en memoria)
MARGEN_ASK = 400  # tokens que se reservan para la pregunta al decidir si D cabe


@dataclass(frozen=True)
class NoCabe:
    motivo: str
    tokens: int


@dataclass(frozen=True)
class PrefijoD:
    """Caché nativa de `PRE + todas las notas`, y dónde cae cada nota dentro de ella.

    La caché se usa sin copiarla: cada capa crea tensores nuevos al añadir la pregunta
    (`torch.cat`), y un hook devuelve la capa a sus tensores originales apenas termina su
    atención. Así nunca hay más de una capa extendida a la vez, en vez de dos cachés completas.
    """

    cache: DynamicCache
    n_tokens: int
    posiciones: Mapping[str, tuple[int, int]] = field(default_factory=dict)  # id -> [inicio, fin)
    instantanea: tuple = ()  # (keys, values, cumulative_length) por capa; referencias, sin copiar

    def _restaurar(self, capa: int) -> None:
        k, v, largo = self.instantanea[capa]
        layer = self.cache.layers[capa]
        layer.keys, layer.values = k, v
        if largo is not None:
            layer.cumulative_length = largo

    @contextlib.contextmanager
    def usar(self, modelo):
        hooks = [
            c.self_attn.register_forward_hook(lambda m, a, o, i=i: self._restaurar(i))
            for i, c in enumerate(modelo.model.layers)
        ]
        try:
            yield self.cache
        finally:
            for h in hooks:
                h.remove()
            for i in range(len(self.instantanea)):
                self._restaurar(i)


@dataclass(frozen=True)
class Respuesta:
    indice: int
    logprobs: tuple[float, ...]
    tokens_prompt: int  # tokens que ve el modelo como contexto (en D incluye las notas)
    tokens_procesados: int  # tokens que realmente pasan por el modelo en esta pregunta
    latencia_ms: float
    recuperadas: tuple[str, ...] | None = None  # solo C: ids de las notas que trajo, la más parecida primero
    memoria_notas: int | None = None  # solo E0N: cuántas notas había en la memoria de esta pregunta
    posicion_nota: int | None = None  # solo D: primer token de la nota del ítem dentro del prefijo
    nota_en_ventana: bool | None = None  # solo D: ¿la ve entera la última posición de la pregunta?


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
    n_memoria: int | None = None  # solo E0N: notas que se dejan en memoria (la correcta siempre incluida)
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


def _en(modelo, ids: torch.Tensor) -> torch.Tensor:
    """Ids con la dimensión de lote, en el dispositivo del modelo."""
    return ids[None].to(next(modelo.parameters()).device)


def _ids_nota(tokenizador, texto: str) -> torch.Tensor:
    return torch.tensor(tokenizador(plantillas.nota(texto), add_special_tokens=False)["input_ids"])


def construir_prefijo_d(modelo, ids_pre, ids_notas, trozo: int = 512) -> PrefijoD | NoCabe:
    """Caché nativa de `PRE + todas las notas`, calculada por trozos para no gastar RAM.

    `ids_notas` es un mapa id -> ids (o una lista, y entonces los ids son 0, 1, 2...).
    """
    if not isinstance(ids_notas, Mapping):
        ids_notas = {str(i): t for i, t in enumerate(ids_notas)}
    ids = torch.cat([ids_pre, *ids_notas.values()]) if ids_notas else ids_pre
    posiciones, inicio = {}, len(ids_pre)
    for id_, t in ids_notas.items():
        posiciones[id_] = (inicio, inicio + len(t))
        inicio += len(t)
    contexto = modelo.config.max_position_embeddings
    if len(ids) + MARGEN_ASK > contexto:
        return NoCabe(f"{len(ids)} tokens de notas + {MARGEN_ASK} de pregunta superan el contexto de {contexto}", len(ids))
    cache = DynamicCache(config=modelo.config)
    with torch.no_grad():
        for i in range(0, len(ids), trozo):
            modelo(input_ids=_en(modelo, ids[i : i + trozo]), cache=cache, use_cache=True, logits_to_keep=1)
    instantanea = tuple(
        (l.keys, l.values, getattr(l, "cumulative_length", None)) for l in cache.layers
    )
    return PrefijoD(cache, len(ids), posiciones, instantanea)


def _prefijo(modelo, tokenizador, ids_pre, textos, trozo):
    return construir_prefijo_d(modelo, ids_pre, {i: _ids_nota(tokenizador, t) for i, t in textos.items()}, trozo)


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


def notas_del_diagnostico(id_nota: str, ids: list[str], n: int, semilla: int, id_item: str) -> list[str]:
    """Notas de la memoria del diagnóstico de E0: la correcta y `n − 1` más al azar con semilla.

    El orden al azar depende solo de la semilla y del ítem, así que los conjuntos son anidados: las de n = 10 son
    las primeras de las de n = 50. Con `n` mayor que las notas disponibles se devuelven todas.
    """
    otras = [i for i in ids if i != id_nota]
    random.Random(f"{semilla}:{id_item}:E0N").shuffle(otras)
    return [id_nota] + otras[: max(n - 1, 0)]


def _recuperadas(item: Item, rec: Recursos) -> tuple[str, ...]:
    return rec.buscador.buscar(rec.consulta([item.texto])[0], rec.n_notas_c)


def _textos_de(brazo: str, item: Item, rec: Recursos) -> list[str]:
    if brazo == "A":
        return []
    if brazo == "B":
        if item.id_nota in rec.textos:
            return [rec.textos[item.id_nota]]
        azar = random.Random(f"{rec.semilla}:{item.id}:B")
        return [rec.textos[azar.choice(sorted(rec.textos))]]
    return [rec.textos[i] for i in reversed(_recuperadas(item, rec))]  # la más parecida, junto a la pregunta


def ids_prompt(brazo: str, item: Item, rec: Recursos) -> torch.Tensor:
    """Prompt completo de A, B y C: PRE + notas + ASK."""
    p = plantillas.piezas(rec.tokenizador, rec.plantilla, item, _textos_de(brazo, item, rec))
    return torch.cat([p.ids_pre, *p.ids_notas, p.ids_ask])


def _calcular(brazo: str, item: Item, rec: Recursos) -> tuple[torch.Tensor, int, int, dict]:
    m = rec.modelo
    with torch.no_grad():
        if brazo in ("A", "B", "C"):
            ids = ids_prompt(brazo, item, rec)
            logits = m(input_ids=_en(m, ids), use_cache=False, logits_to_keep=1).logits[0, -1]
            extra = {"recuperadas": _recuperadas(item, rec)} if brazo == "C" else {}
            return logits, len(ids), len(ids), extra
        p = plantillas.piezas(rec.tokenizador, rec.plantilla, item, [])
        if brazo == "D":
            pref = rec.prefijo_d
            with pref.usar(m) as cache:
                logits = m(input_ids=_en(m, p.ids_ask), cache=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
            extra = {}
            if item.id_nota in pref.posiciones:
                inicio = pref.posiciones[item.id_nota][0]
                ultima = pref.n_tokens + len(p.ids_ask) - 1  # posición de la última pregunta
                extra = {"posicion_nota": inicio,
                         "nota_en_ventana": inicio >= ultima - m.config.sliding_window + 1}
            return logits, pref.n_tokens + len(p.ids_ask), len(p.ids_ask), extra
        filtro, almacen, extra = None, rec.almacen, {}
        if brazo == "E":
            if rec.filtro is None:
                raise ValueError("el brazo E necesita un filtro configurado")
            filtro = rec.filtro
        if brazo == "E0N":
            todas = [x.id for x in almacen.notas]
            if item.id_nota not in todas:
                raise ValueError(f"E0N necesita la nota correcta del ítem {item.id} en la memoria")
            if rec.n_memoria < len(todas):
                conservar = set(notas_del_diagnostico(item.id_nota, todas, rec.n_memoria, rec.semilla, item.id))
                almacen = almacen.sin_notas(set(todas) - conservar)
            extra = {"memoria_notas": len(almacen.notas)}
        logits = logits_con_memoria(m, p.ids_pre, p.ids_ask, almacen, filtro, solo_ultimo=True)[-1]
        n = len(p.ids_pre) + len(p.ids_ask)
        return logits, n, n, extra


def acumular_puntajes_de_memoria(item: Item, rec: Recursos, acum: dict) -> None:
    """Suma al acumulador los puntajes nativos de memoria de esta pregunta con E0 (calibración de μ y σ del ajuste de E)."""
    p = plantillas.piezas(rec.tokenizador, rec.plantilla, item, [])
    logits_con_memoria(rec.modelo, p.ids_pre, p.ids_ask, rec.almacen, None, solo_ultimo=True, estadisticas=acum)


def media_y_desviacion(acum: dict) -> tuple[float, float]:
    n = acum["n"]
    media = acum["suma"] / n
    return media, max(acum["suma_cuadrados"] / n - media * media, 0.0) ** 0.5


def logits_ultimo(brazo: str, item: Item, rec: Recursos) -> torch.Tensor:
    return _calcular(brazo, item, rec)[0]


def responder(brazo: str, item: Item, rec: Recursos) -> Respuesta | NoCabe:
    if brazo not in BRAZOS:
        raise ValueError(f"brazo desconocido: {brazo!r}")
    if brazo == "D" and isinstance(rec.prefijo_d, NoCabe):
        return rec.prefijo_d
    t0 = time.perf_counter()
    logits, n_prompt, n_proc, extra = _calcular(brazo, item, rec)
    if not torch.isfinite(logits).all():
        raise FloatingPointError(f"logits no finitos en {brazo} para {item.id}")
    indice, lp = puntuacion.elegir(logits, rec.ids_opciones(item))
    return Respuesta(indice, tuple(lp), n_prompt, n_proc, (time.perf_counter() - t0) * 1000, **extra)
