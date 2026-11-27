"""P1: con una sola nota y sin filtro, leer de memoria = tener la nota en el prompt."""

import dataclasses

import pytest
import torch

from memoria_interna.almacen import Almacen
from memoria_interna.lectura import codificar_nota, logits_con_memoria, posiciones
from memoria_interna.modelos import modelo_diminuto

TOLERANCIA = {torch.float64: 1e-9, torch.float32: 1e-4}
FACTOR_CONTROL = 100  # un control que debe fallar tiene que superar 100 veces la tolerancia


def _ids(n: int, semilla: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(semilla)
    return torch.randint(0, 128, (n,), generator=g)


def _referencia(dtype, pre, nota, ask) -> torch.Tensor:
    """Logits de ASK con la nota escrita en el prompt.

    float32: modelo original (atención "eager"). float64: la misma función registrada,
    sin contexto, porque la original hace el softmax en float32 y eso fija un suelo
    de ~1e-6 que el modelo diminuto amplifica (ver BITACORA).
    """
    modelo = modelo_diminuto(dtype, semilla=0, con_memoria=dtype == torch.float64)
    with torch.no_grad():
        todo = torch.cat([pre, nota, ask]).unsqueeze(0)
        return modelo(todo).logits[0, len(pre) + len(nota):]


def _almacen_con(modelo, pre, nota, id_="n1") -> Almacen:
    llaves, valores = codificar_nota(modelo, pre, nota)
    return Almacen.vacio(modelo, len(pre)).con_nota(id_, llaves, valores)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_p1_paridad_una_nota(dtype):
    pre, nota, ask = _ids(5, 1), _ids(12, 2), _ids(20, 3)
    modelo = modelo_diminuto(dtype, semilla=0)
    almacen = _almacen_con(modelo, pre, nota)
    with torch.no_grad():
        obtenido = logits_con_memoria(modelo, pre, ask, almacen)
    esperado = _referencia(dtype, pre, nota, ask)
    assert obtenido.shape == esperado.shape == (20, 128)
    assert (obtenido - esperado).abs().max().item() < TOLERANCIA[dtype]


def test_p1_float64_contra_el_original_dentro_del_suelo_de_softmax_fp32():
    pre, nota, ask = _ids(5, 1), _ids(12, 2), _ids(20, 3)
    modelo = modelo_diminuto(torch.float64, semilla=0)
    almacen = _almacen_con(modelo, pre, nota)
    original = modelo_diminuto(torch.float64, semilla=0, con_memoria=False)
    with torch.no_grad():
        esperado = original(torch.cat([pre, nota, ask]).unsqueeze(0)).logits[0, 17:]
        obtenido = logits_con_memoria(modelo, pre, ask, almacen)
    assert (obtenido - esperado).abs().max().item() < 1e-4  # medido ~2e-6


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_p1_falla_con_hueco_corrido(dtype):
    pre, nota, ask = _ids(5, 1), _ids(12, 2), _ids(20, 3)
    modelo = modelo_diminuto(dtype, semilla=0)
    almacen = _almacen_con(modelo, pre, nota)
    corrido = dataclasses.replace(almacen, hueco=almacen.hueco + 1)
    with torch.no_grad():
        obtenido = logits_con_memoria(modelo, pre, ask, corrido)
    esperado = _referencia(dtype, pre, nota, ask)
    assert (obtenido - esperado).abs().max().item() > FACTOR_CONTROL * TOLERANCIA[dtype]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_p1_falla_con_nota_recortada(dtype):
    pre, nota, ask = _ids(5, 1), _ids(12, 2), _ids(20, 3)
    modelo = modelo_diminuto(dtype, semilla=0)
    almacen = _almacen_con(modelo, pre, nota[:-1])
    with torch.no_grad():
        obtenido = logits_con_memoria(modelo, pre, ask, almacen)
    esperado = _referencia(dtype, pre, nota, ask)
    assert (obtenido - esperado).abs().max().item() > FACTOR_CONTROL * TOLERANCIA[dtype]


def test_codificar_nota_devuelve_un_tensor_por_capa():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    llaves, valores = codificar_nota(modelo, _ids(5, 1), _ids(12, 2))
    assert len(llaves) == len(valores) == 4
    for k, v in zip(llaves, valores):
        assert k.shape == v.shape == (2, 12, 16)


def test_con_nota_lleva_las_cuentas_y_no_muta_el_original():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    pre = _ids(5, 1)
    vacio = Almacen.vacio(modelo, len(pre))
    a = vacio.con_nota("n1", *codificar_nota(modelo, pre, _ids(7, 2)))
    b = a.con_nota("n2", *codificar_nota(modelo, pre, _ids(15, 3)))
    assert vacio.total_tokens() == 0 and vacio.notas == ()
    assert a.total_tokens() == 7 and a.hueco == 7
    assert b.total_tokens() == 22 and b.hueco == 15
    assert [(n.id, n.inicio, n.fin) for n in b.notas] == [("n1", 0, 7), ("n2", 7, 22)]


def test_posiciones_dejan_el_hueco_entre_pre_y_ask():
    p = posiciones(largo_pre=3, largo_ask=2, hueco=4)
    assert p.tolist() == [[0, 1, 2, 7, 8]]


def test_leer_con_un_modelo_sin_la_atencion_registrada_lanza_error():
    eager = modelo_diminuto(torch.float64, semilla=0, con_memoria=False)
    memoria = modelo_diminuto(torch.float64, semilla=0)
    almacen = _almacen_con(memoria, _ids(5, 1), _ids(12, 2))
    with pytest.raises(ValueError, match="atención"):
        logits_con_memoria(eager, _ids(5, 1), _ids(20, 3), almacen)


def test_leer_con_otro_dtype_lanza_error_claro():
    f64 = modelo_diminuto(torch.float64, semilla=0)
    f32 = modelo_diminuto(torch.float32, semilla=0)
    almacen = _almacen_con(f64, _ids(5, 1), _ids(12, 2))
    with pytest.raises(ValueError, match="dtype"):
        logits_con_memoria(f32, _ids(5, 1), _ids(20, 3), almacen)
