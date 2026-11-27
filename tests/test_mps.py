"""P1 a P4 con el modelo diminuto en MPS (donde van las corridas reales)."""

import dataclasses

import pytest
import torch

from memoria_interna import atencion
from memoria_interna.almacen import Almacen
from memoria_interna.atencion import Filtro
from memoria_interna.lectura import codificar_nota, logits_con_memoria
from memoria_interna.modelos import modelo_diminuto

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="sin MPS")

DTYPES = [torch.float32, torch.float16]
TOL = {torch.float32: 1e-4, torch.float16: 1e-2}  # medido en MPS: 4,5e-6 y 0,0
FACTOR_CONTROL = 100


def _ids(n: int, semilla: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(semilla)
    return torch.randint(0, 128, (n,), generator=g)


def _modelo(dtype, con_memoria=True):
    return modelo_diminuto(dtype, semilla=0, con_memoria=con_memoria).to("mps")


PRE, NOTA, ASK = _ids(5, 1), _ids(12, 2), _ids(20, 3)
NOTAS = {"n1": _ids(7, 11), "n2": _ids(15, 12), "n3": _ids(9, 13)}


def _con(modelo, notas: dict[str, torch.Tensor]) -> Almacen:
    a = Almacen.vacio(modelo, len(PRE))
    for i, n in notas.items():
        a = a.con_nota(i, *codificar_nota(modelo, PRE, n))
    return a


def _referencia(dtype) -> torch.Tensor:
    original = _modelo(dtype, con_memoria=False)
    with torch.no_grad():
        return original(torch.cat([PRE, NOTA, ASK]).unsqueeze(0).to("mps")).logits[0, 17:]


@pytest.mark.parametrize("dtype", DTYPES)
def test_p1_paridad_mps(dtype):
    modelo = _modelo(dtype)
    obtenido = logits_con_memoria(modelo, PRE, ASK, _con(modelo, {"n": NOTA}))
    assert torch.isfinite(obtenido).all()
    assert (obtenido.float() - _referencia(dtype).float()).abs().max().item() < TOL[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
def test_p1_controles_fallan_en_mps(dtype):
    modelo = _modelo(dtype)
    almacen = _con(modelo, {"n": NOTA})
    ref = _referencia(dtype).float()
    corrido = dataclasses.replace(almacen, hueco=almacen.hueco + 1)
    recortada = _con(modelo, {"n": NOTA[:-1]})
    for malo in (corrido, recortada):
        obtenido = logits_con_memoria(modelo, PRE, ASK, malo).float()
        assert (obtenido - ref).abs().max().item() > FACTOR_CONTROL * TOL[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
def test_p2_borrado_mps_bit_a_bit(dtype):
    modelo = _modelo(dtype)
    sin = _con(modelo, NOTAS).sin_notas({"n2"})
    desde_cero = _con(modelo, {"n1": NOTAS["n1"], "n3": NOTAS["n3"]})
    assert all(torch.equal(a, b) for a, b in zip(sin.llaves + sin.valores, desde_cero.llaves + desde_cero.valores))
    assert torch.equal(
        logits_con_memoria(modelo, PRE, ASK, sin), logits_con_memoria(modelo, PRE, ASK, desde_cero)
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_p3_memoria_vacia_mps(dtype):
    original, modelo = _modelo(dtype, con_memoria=False), _modelo(dtype)
    x = _ids(30, 1).unsqueeze(0).to("mps")
    ctx = atencion.Contexto(modo="leer", almacen=Almacen.vacio(modelo, 0))
    with torch.no_grad(), atencion.usar(ctx):
        obtenido = modelo(x).logits
        esperado = original(x).logits
    assert ctx.llamadas == 4
    assert torch.equal(obtenido, esperado)  # medido 0,0 en MPS


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("puntaje", ["nativo", "coseno"])
@pytest.mark.parametrize("extra", [0, 5])
def test_p4_filtro_neutro_mps_bit_a_bit(dtype, puntaje, extra):
    modelo = _modelo(dtype)
    almacen = _con(modelo, NOTAS)
    e0 = logits_con_memoria(modelo, PRE, ASK, almacen)
    filtro = Filtro(k=almacen.total_tokens() + extra, umbral=None, puntaje=puntaje)
    assert torch.equal(logits_con_memoria(modelo, PRE, ASK, almacen, filtro), e0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_mps_es_repetible_con_la_misma_entrada(dtype):
    # Condición para exigir bit a bit en P2 y P4 reales (decisión 17 de Victor).
    modelo = _modelo(dtype)
    almacen = _con(modelo, NOTAS)
    assert torch.equal(
        logits_con_memoria(modelo, PRE, ASK, almacen), logits_con_memoria(modelo, PRE, ASK, almacen)
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_guardar_y_cargar_en_mps(tmp_path, dtype):
    modelo = _modelo(dtype)
    almacen = _con(modelo, NOTAS)
    almacen.guardar(tmp_path / "p")
    leido = Almacen.cargar(tmp_path / "p", "mps")
    assert all(torch.equal(a, b) for a, b in zip(almacen.llaves, leido.llaves))
    assert leido.llaves[0].device.type == "mps"
