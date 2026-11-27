"""P4 y comportamiento del filtro top-k por cabeza."""

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from memoria_interna import atencion
from memoria_interna.almacen import Almacen
from memoria_interna.atencion import Filtro
from memoria_interna.lectura import codificar_nota, logits_con_memoria
from memoria_interna.modelos import modelo_diminuto


def _ids(n: int, semilla: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(semilla)
    return torch.randint(0, 128, (n,), generator=g)


PRE, ASK = _ids(5, 1), _ids(20, 3)


def _almacen(modelo) -> Almacen:
    a = Almacen.vacio(modelo, len(PRE))
    for i, (n, s) in enumerate([(7, 11), (15, 12), (9, 13)]):
        a = a.con_nota(f"n{i}", *codificar_nota(modelo, PRE, _ids(n, s)))
    return a


@pytest.mark.parametrize("puntaje", ["nativo", "coseno"])
@pytest.mark.parametrize("extra", [0, 5])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_p4_filtro_neutro(dtype, puntaje, extra):
    modelo = modelo_diminuto(dtype, semilla=0)
    almacen = _almacen(modelo)
    e0 = logits_con_memoria(modelo, PRE, ASK, almacen)
    filtro = Filtro(k=almacen.total_tokens() + extra, umbral=None, puntaje=puntaje)
    assert torch.equal(logits_con_memoria(modelo, PRE, ASK, almacen, filtro), e0)


def _llamar_directo(filtro: Filtro, tokens_mem: int = 10, largo_pre: int = 2):
    """Llama a la función de atención con tensores sintéticos de una sola capa."""
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 4, 6, 16, dtype=torch.float64, generator=g)
    k = torch.randn(1, 2, 6, 16, dtype=torch.float64, generator=g)
    v = torch.randn(1, 2, 6, 16, dtype=torch.float64, generator=g)
    km = torch.randn(2, tokens_mem, 16, dtype=torch.float64, generator=g)
    vm = torch.randn(2, tokens_mem, 16, dtype=torch.float64, generator=g)
    almacen = Almacen((km,), (vm,), (), largo_pre, tokens_mem)
    mascara = torch.triu(torch.full((6, 6), torch.finfo(q.dtype).min, dtype=q.dtype), 1)[None, None]
    modulo = SimpleNamespace(layer_idx=0, num_key_value_groups=2, head_dim=16)
    ctx = atencion.Contexto(modo="leer", almacen=almacen, filtro=filtro)
    with atencion.usar(ctx):
        _, pesos = atencion.atencion_memoria(modulo, q, k, v, mascara, scaling=0.25, softcap=50.0)
    return pesos[..., :tokens_mem]  # [1, cabezas, tokens_de_consulta, memoria]


@pytest.mark.parametrize("puntaje", ["nativo", "coseno"])
def test_k1_deja_un_solo_recuerdo_por_cabeza_y_token(puntaje):
    pesos = _llamar_directo(Filtro(k=1, umbral=None, puntaje=puntaje), largo_pre=2)
    por_fila = (pesos[:, :, 2:, :] > 0).sum(dim=-1)  # filas de ASK
    assert (por_fila == 1).all()


def test_k3_deja_a_lo_sumo_tres():
    pesos = _llamar_directo(Filtro(k=3, umbral=None, puntaje="nativo"))
    assert ((pesos[:, :, 2:, :] > 0).sum(dim=-1) == 3).all()


def test_umbral_inalcanzable_equivale_a_memoria_vacia():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    almacen = _almacen(modelo)
    vacia = dataclasses.replace(Almacen.vacio(modelo, len(PRE)), hueco=almacen.hueco)
    esperado = logits_con_memoria(modelo, PRE, ASK, vacia)
    filtro = Filtro(k=8, umbral=1e9, puntaje="nativo")
    obtenido = logits_con_memoria(modelo, PRE, ASK, almacen, filtro)
    assert (obtenido - esperado).abs().max().item() < 1e-9


def test_capas_vacias_equivale_a_memoria_vacia():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    almacen = _almacen(modelo)
    vacia = dataclasses.replace(Almacen.vacio(modelo, len(PRE)), hueco=almacen.hueco)
    esperado = logits_con_memoria(modelo, PRE, ASK, vacia)
    obtenido = logits_con_memoria(modelo, PRE, ASK, almacen, None, frozenset())
    assert (obtenido - esperado).abs().max().item() < 1e-9


def test_capas_restringidas_cambian_el_resultado():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    almacen = _almacen(modelo)
    todas = logits_con_memoria(modelo, PRE, ASK, almacen)
    algunas = logits_con_memoria(modelo, PRE, ASK, almacen, None, frozenset({0, 1}))
    assert (todas - algunas).abs().max().item() > 1e-6
