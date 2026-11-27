"""P3: sin recuerdos, la atención registrada da lo mismo que la original."""

import pytest
import torch

from memoria_interna import atencion
from memoria_interna.almacen import Almacen
from memoria_interna.modelos import modelo_diminuto

# float64 contra la original: suelo del softmax en float32 de la original (~3e-6 medido).
TOLERANCIA = {
    torch.float64: 1e-4,
    torch.float32: 1e-4,
    torch.float16: 1e-3,
    torch.bfloat16: 1e-3,
}


def _ids(n: int, semilla: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(semilla)
    return torch.randint(0, 128, (1, n), generator=g)


def test_los_dos_modelos_tienen_los_mismos_pesos():
    a = modelo_diminuto(torch.float64, semilla=0, con_memoria=False)
    b = modelo_diminuto(torch.float64, semilla=0, con_memoria=True)
    for (na, pa), (nb, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert na == nb
        assert torch.equal(pa, pb), na


def _vacia_contra_original(dtype):
    referencia = modelo_diminuto(dtype, semilla=0, con_memoria=False)  # atención "eager" original
    con_memoria = modelo_diminuto(dtype, semilla=0, con_memoria=True)
    ids = _ids(30)
    with torch.no_grad():
        esperado = referencia(ids).logits
        ctx = atencion.Contexto(modo="leer", almacen=Almacen.vacio(con_memoria, largo_pre=0))
        with atencion.usar(ctx):
            obtenido = con_memoria(ids).logits
    assert ctx.llamadas == 4  # una por capa: la función registrada sí se activó
    assert torch.isfinite(obtenido).all()
    return (esperado - obtenido).abs().max().item()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_p3_memoria_vacia_contra_la_atencion_original(dtype):
    # Misma secuencia de operaciones que la original: se exige igualdad exacta (medido 0,0).
    # Con tolerancia de 1e-3 una mutación (softmax en half) no se detectaba.
    assert _vacia_contra_original(dtype) == 0.0


def test_p3_float64_contra_la_original_dentro_del_suelo_de_softmax_fp32():
    # La original hace el softmax en float32 aunque el modelo sea float64; la nuestra
    # lo hace en float64. Diferencia medida: ~3e-6 (ver BITACORA).
    assert _vacia_contra_original(torch.float64) < TOLERANCIA[torch.float64]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_softmax_en_float32_para_precisiones_bajas(dtype):
    assert atencion._dtype_softmax(dtype) == torch.float32


def test_softmax_en_float64_solo_para_float64():
    assert atencion._dtype_softmax(torch.float64) == torch.float64


def test_sin_contexto_activo_la_funcion_no_falla():
    modelo = modelo_diminuto(torch.float64, semilla=0, con_memoria=True)
    with torch.no_grad():
        logits = modelo(_ids(10)).logits
    assert torch.isfinite(logits).all()
