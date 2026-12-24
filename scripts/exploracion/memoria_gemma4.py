"""Guardar y leer notas en la memoria interna de Gemma 4. La atención es la congelada (`atencion.atencion_memoria`), sin cambios.

Lo propio de Gemma 4: solo las primeras capas crean llaves y valores. Las demás reutilizan los de la última capa propia de su
tipo (deslizante o completa), así que leen también la memoria de esa capa. Se guarda un tensor por capa propia, una sola vez.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import torch

from memoria_interna import atencion
from memoria_interna.almacen import Almacen, Nota
from memoria_interna.lectura import _mascaras_contiguas, posiciones


def modelo_de_texto(modelo):
    """La parte de texto, tanto en el modelo con imagen y audio como en el que solo tiene texto."""
    return getattr(modelo.model, "language_model", modelo.model)


def activar(modelo):
    """Pone la atención con memoria en la parte de texto. Sin memoria hace las operaciones de `eager`."""
    atencion.registrar()
    config = modelo_de_texto(modelo).config
    modelo.set_attn_implementation(atencion.NOMBRE if config is modelo.config else {"text_config": atencion.NOMBRE})
    _exigir_atencion(modelo)
    return modelo


def _exigir_atencion(modelo) -> None:
    if modelo_de_texto(modelo).config._attn_implementation != atencion.NOMBRE:
        raise ValueError(f"el modelo no usa la atención {atencion.NOMBRE!r}: la memoria se ignoraría")


def capas_propias(config) -> int:
    return config.num_hidden_layers - config.num_kv_shared_layers


def fuentes(config) -> tuple[int, ...]:
    """Para cada capa, la capa propia cuyas llaves y valores usa: ella misma o la última de su tipo."""
    propias = capas_propias(config)
    ultima = {tipo: i for i, tipo in enumerate(config.layer_types[:propias])}
    return tuple(i if i < propias else ultima[tipo] for i, tipo in enumerate(config.layer_types))


def _pasar(modelo, ids: torch.Tensor, pos: torch.Tensor, ctx: atencion.Contexto) -> torch.Tensor:
    """Logits de la última fila. `logits_to_keep` va como tensor: con un entero, las capas que reutilizan solo recibirían las últimas filas."""
    _exigir_atencion(modelo)
    texto = modelo_de_texto(modelo)
    ids = ids[None].to(texto.device)
    with torch.no_grad(), atencion.usar(ctx):
        logits = modelo(input_ids=ids, position_ids=pos.to(ids.device), attention_mask=_mascaras_contiguas(texto, ids), use_cache=False,
                        logits_to_keep=torch.tensor([ids.shape[1] - 1], device=ids.device)).logits
    if ctx.llamadas != texto.config.num_hidden_layers:
        raise RuntimeError(f"la atención registrada se llamó {ctx.llamadas} veces y hay {texto.config.num_hidden_layers} capas")
    return logits[0, -1]


def vacio(modelo, largo_pre: int) -> Almacen:
    texto = modelo_de_texto(modelo)
    nada = tuple(torch.empty((1, 0, 1), dtype=texto.dtype, device=texto.device) for _ in range(capas_propias(texto.config)))
    return Almacen(nada, nada, (), largo_pre, 0)


def codificar_nota(modelo, ids_pre: torch.Tensor, ids_nota: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Pasa `PRE + nota` una vez y devuelve las llaves y los valores de la nota, solo de las capas propias."""
    ctx, n = atencion.Contexto(modo="grabar", almacen=None), len(ids_pre)
    _pasar(modelo, torch.cat([ids_pre, ids_nota]), posiciones(n, len(ids_nota), 0), ctx)
    capas = range(capas_propias(modelo_de_texto(modelo).config))
    return tuple(ctx.grabado[i][0][:, n:].clone() for i in capas), tuple(ctx.grabado[i][1][:, n:].clone() for i in capas)


def construir(modelo, ids_pre: torch.Tensor, ids_por_nota: Mapping[str, torch.Tensor]) -> Almacen:
    """Una pasada por nota, cada una por separado. El hueco es el largo de la nota más larga."""
    if not ids_por_nota:
        raise ValueError("no hay notas que guardar")
    partes = [codificar_nota(modelo, ids_pre, ids) for ids in ids_por_nota.values()]
    notas, inicio = [], 0
    for id_, ids in ids_por_nota.items():
        notas.append(Nota(id_, inicio, inicio + len(ids)))
        inicio += len(ids)
    llaves, valores = (tuple(torch.cat(capa, dim=1) for capa in zip(*(p[j] for p in partes))) for j in (0, 1))
    return Almacen(llaves, valores, tuple(notas), len(ids_pre), max(n.fin - n.inicio for n in notas))


def logits_con_memoria(modelo, ids_pre: torch.Tensor, ids_ask: torch.Tensor, almacen: Almacen | None) -> torch.Tensor:
    """Logits de la última fila de `PRE + ASK`, leyendo las notas del almacén. Con `None`, el modelo sin memoria."""
    texto = modelo_de_texto(modelo)
    if almacen is None:
        almacen = vacio(modelo, len(ids_pre))
    if len(almacen.llaves) != capas_propias(texto.config) or almacen.largo_pre != len(ids_pre):
        raise ValueError("el almacén no es de este modelo o de este encabezado")
    if almacen.llaves[0].dtype != texto.dtype or almacen.llaves[0].device != texto.device:
        raise ValueError("el almacén no tiene el dtype o el dispositivo del modelo")
    f = fuentes(texto.config)  # referencias a los mismos tensores: no se copia nada
    visto = replace(almacen, llaves=tuple(almacen.llaves[i] for i in f), valores=tuple(almacen.valores[i] for i in f))
    return _pasar(modelo, torch.cat([ids_pre, ids_ask]), posiciones(len(ids_pre), len(ids_ask), almacen.hueco), atencion.Contexto(modo="leer", almacen=visto))


def bytes_por_token(almacen: Almacen) -> float:
    return sum(t.numel() * t.element_size() for t in (*almacen.llaves, *almacen.valores)) / almacen.total_tokens()
