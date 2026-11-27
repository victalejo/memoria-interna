"""P3: sin recuerdos, la atención registrada da lo mismo que la original."""

import pytest
import torch

from memoria_interna import atencion
from memoria_interna.almacen import Almacen
from memoria_interna.modelos import modelo_diminuto

TOLERANCIA = {torch.float64: 1e-9, torch.float32: 1e-4}


def _ids(n: int, semilla: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(semilla)
    return torch.randint(0, 128, (1, n), generator=g)


def test_los_dos_modelos_tienen_los_mismos_pesos():
    a = modelo_diminuto(torch.float64, semilla=0, con_memoria=False)
    b = modelo_diminuto(torch.float64, semilla=0, con_memoria=True)
    for (na, pa), (nb, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert na == nb
        assert torch.equal(pa, pb), na


def test_p3_float64_contra_el_original_dentro_del_suelo_de_softmax_fp32():
    # La original hace el softmax en float32 aunque el modelo sea float64.
    referencia = modelo_diminuto(torch.float64, semilla=0, con_memoria=False)
    con_memoria = modelo_diminuto(torch.float64, semilla=0, con_memoria=True)
    ids = _ids(30)
    with torch.no_grad():
        esperado = referencia(ids).logits
        ctx = atencion.Contexto(modo="leer", almacen=Almacen.vacio(con_memoria, largo_pre=0))
        with atencion.usar(ctx):
            obtenido = con_memoria(ids).logits
    assert (esperado - obtenido).abs().max().item() < 1e-4


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_p3_memoria_vacia(dtype):
    # float32: contra el original. float64: contra la misma función sin contexto.
    referencia = modelo_diminuto(dtype, semilla=0, con_memoria=dtype == torch.float64)
    con_memoria = modelo_diminuto(dtype, semilla=0, con_memoria=True)
    ids = _ids(30)
    with torch.no_grad():
        esperado = referencia(ids).logits
        ctx = atencion.Contexto(modo="leer", almacen=Almacen.vacio(con_memoria, largo_pre=0))
        with atencion.usar(ctx):
            obtenido = con_memoria(ids).logits
    assert (esperado - obtenido).abs().max().item() < TOLERANCIA[dtype]
    assert ctx.llamadas == 4  # una por capa: la función registrada sí se activó


def test_sin_contexto_activo_la_funcion_no_falla():
    modelo = modelo_diminuto(torch.float64, semilla=0, con_memoria=True)
    with torch.no_grad():
        logits = modelo(_ids(10)).logits
    assert torch.isfinite(logits).all()
