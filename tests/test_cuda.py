"""P1 a P4 con el modelo diminuto en CUDA (Colab). Se salta sin GPU.

Los casos de "igual bit a bit" son datos: si los bits no se repiten en CUDA, P2 y P4 usan la tolerancia
de P1 (decisión previa de Victor). Las pruebas con tolerancia pasan en cualquier caso."""

import dataclasses

import pytest
import torch

from memoria_interna import atencion
from memoria_interna.almacen import Almacen
from memoria_interna.atencion import Filtro
from memoria_interna.lectura import codificar_nota, logits_con_memoria
from memoria_interna.modelos import modelo_diminuto

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="sin CUDA")

if torch.cuda.is_available():  # las mismas marcas de cálculo que en producción
    from memoria_interna import entorno

    entorno.configurar_gpu()

DTYPES = [torch.float32, torch.float64]
TOL = {torch.float32: 1e-4, torch.float64: 1e-4}  # float64 contra la original: suelo del softmax en fp32 (~3e-6)
FACTOR_CONTROL = 100


def _ids(n: int, semilla: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(semilla)
    return torch.randint(0, 128, (n,), generator=g)


def _modelo(dtype, con_memoria=True):
    return modelo_diminuto(dtype, semilla=0, con_memoria=con_memoria).to("cuda")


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
        return original(torch.cat([PRE, NOTA, ASK]).unsqueeze(0).to("cuda")).logits[0, 17:]


@pytest.mark.parametrize("dtype", DTYPES)
def test_p1_paridad_cuda(dtype):
    modelo = _modelo(dtype)
    obtenido = logits_con_memoria(modelo, PRE, ASK, _con(modelo, {"n": NOTA}))
    assert torch.isfinite(obtenido).all()
    assert (obtenido.float() - _referencia(dtype).float()).abs().max().item() < TOL[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
def test_p1_controles_fallan_en_cuda(dtype):
    modelo = _modelo(dtype)
    almacen = _con(modelo, {"n": NOTA})
    ref = _referencia(dtype).float()
    corrido = dataclasses.replace(almacen, hueco=almacen.hueco + 1)
    recortada = _con(modelo, {"n": NOTA[:-1]})
    for malo in (corrido, recortada):
        obtenido = logits_con_memoria(modelo, PRE, ASK, malo).float()
        assert (obtenido - ref).abs().max().item() > FACTOR_CONTROL * TOL[dtype]


def _dif(a, b) -> float:
    return (a.float() - b.float()).abs().max().item()


def _sin_y_desde_cero(modelo):
    sin = _con(modelo, NOTAS).sin_notas({"n2"})
    return sin, _con(modelo, {"n1": NOTAS["n1"], "n3": NOTAS["n3"]})


@pytest.mark.parametrize("dtype", DTYPES)
def test_p2_borrado_cuda_con_tolerancia(dtype):
    modelo = _modelo(dtype)
    sin, desde_cero = _sin_y_desde_cero(modelo)
    assert sin.notas == desde_cero.notas and sin.hueco == desde_cero.hueco
    assert max(_dif(a, b) for a, b in zip(sin.llaves + sin.valores, desde_cero.llaves + desde_cero.valores)) <= TOL[dtype]
    assert _dif(logits_con_memoria(modelo, PRE, ASK, sin), logits_con_memoria(modelo, PRE, ASK, desde_cero)) <= TOL[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
def test_p2_borrado_cuda_bit_a_bit(dtype):
    modelo = _modelo(dtype)
    sin, desde_cero = _sin_y_desde_cero(modelo)
    assert all(torch.equal(a, b) for a, b in zip(sin.llaves + sin.valores, desde_cero.llaves + desde_cero.valores))
    assert torch.equal(logits_con_memoria(modelo, PRE, ASK, sin), logits_con_memoria(modelo, PRE, ASK, desde_cero))


def _vacia_y_original(dtype):
    original, modelo = _modelo(dtype, con_memoria=False), _modelo(dtype)
    x = _ids(30, 1).unsqueeze(0).to("cuda")
    ctx = atencion.Contexto(modo="leer", almacen=Almacen.vacio(modelo, 0))
    with torch.no_grad(), atencion.usar(ctx):
        obtenido, esperado = modelo(x).logits, original(x).logits
    assert ctx.llamadas == 4  # la función registrada sí se activó
    return obtenido, esperado


@pytest.mark.parametrize("dtype", DTYPES)
def test_p3_memoria_vacia_cuda_con_tolerancia(dtype):
    obtenido, esperado = _vacia_y_original(dtype)
    assert _dif(obtenido, esperado) <= TOL[dtype]


@pytest.mark.parametrize("dtype", [torch.float32])
def test_p3_memoria_vacia_cuda_bit_a_bit(dtype):
    obtenido, esperado = _vacia_y_original(dtype)
    assert torch.equal(obtenido, esperado)


def _neutro_y_e0(modelo, puntaje, extra):
    almacen = _con(modelo, NOTAS)
    e0 = logits_con_memoria(modelo, PRE, ASK, almacen)
    filtro = Filtro(k=almacen.total_tokens() + extra, umbral=None, puntaje=puntaje)
    return logits_con_memoria(modelo, PRE, ASK, almacen, filtro), e0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("puntaje", ["nativo", "coseno"])
@pytest.mark.parametrize("extra", [0, 5])
def test_p4_filtro_neutro_cuda_con_tolerancia(dtype, puntaje, extra):
    e, e0 = _neutro_y_e0(_modelo(dtype), puntaje, extra)
    assert _dif(e, e0) <= TOL[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("puntaje", ["nativo", "coseno"])
@pytest.mark.parametrize("extra", [0, 5])
def test_p4_filtro_neutro_cuda_bit_a_bit(dtype, puntaje, extra):
    e, e0 = _neutro_y_e0(_modelo(dtype), puntaje, extra)
    assert torch.equal(e, e0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_es_repetible_con_la_misma_entrada(dtype):
    # Si esto falla, P2 y P4 reales van con la tolerancia de P1 (decisión previa de Victor).
    modelo = _modelo(dtype)
    almacen = _con(modelo, NOTAS)
    assert torch.equal(
        logits_con_memoria(modelo, PRE, ASK, almacen), logits_con_memoria(modelo, PRE, ASK, almacen)
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_guardar_y_cargar_en_cuda(tmp_path, dtype):
    modelo = _modelo(dtype)
    almacen = _con(modelo, NOTAS)
    almacen.guardar(tmp_path / "p")
    leido = Almacen.cargar(tmp_path / "p", "cuda")
    assert all(torch.equal(a, b) for a, b in zip(almacen.llaves, leido.llaves))
    assert leido.llaves[0].device.type == "cuda"
