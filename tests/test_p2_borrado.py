"""P2: borrar una nota deja el almacén idéntico a uno construido sin ella."""

import pytest
import torch

from memoria_interna.almacen import Almacen
from memoria_interna.lectura import codificar_nota, logits_con_memoria
from memoria_interna.modelos import modelo_diminuto


def _ids(n: int, semilla: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(semilla)
    return torch.randint(0, 128, (n,), generator=g)


PRE = _ids(5, 1)
NOTAS = {"n1": _ids(7, 11), "n2": _ids(15, 12), "n3": _ids(9, 13)}


def _construir(modelo, ids: list[str]) -> Almacen:
    almacen = Almacen.vacio(modelo, len(PRE))
    for i in ids:
        almacen = almacen.con_nota(i, *codificar_nota(modelo, PRE, NOTAS[i]))
    return almacen


def _iguales(a: Almacen, b: Almacen) -> bool:
    return (
        a.notas == b.notas
        and a.hueco == b.hueco
        and a.largo_pre == b.largo_pre
        and all(torch.equal(x, y) for x, y in zip(a.llaves, b.llaves))
        and all(torch.equal(x, y) for x, y in zip(a.valores, b.valores))
    )


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_p2_borrado_exacto(dtype):
    modelo = modelo_diminuto(dtype, semilla=0)
    completo = _construir(modelo, ["n1", "n2", "n3"])
    sin_n2 = completo.sin_notas({"n2"})
    desde_cero = _construir(modelo, ["n1", "n3"])
    assert _iguales(sin_n2, desde_cero)
    ask = _ids(20, 3)
    assert torch.equal(
        logits_con_memoria(modelo, PRE, ask, sin_n2),
        logits_con_memoria(modelo, PRE, ask, desde_cero),
    )


def test_borrar_no_muta_el_original():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    completo = _construir(modelo, ["n1", "n2"])
    antes = completo.total_tokens()
    completo.sin_notas({"n1"})
    assert completo.total_tokens() == antes == 22


def test_borrar_la_nota_mas_larga_ajusta_el_hueco():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    completo = _construir(modelo, ["n1", "n2", "n3"])
    assert completo.hueco == 15
    assert completo.sin_notas({"n2"}).hueco == 9
    assert completo.sin_notas({"n1", "n2", "n3"}).hueco == 0


def test_borrar_id_inexistente_lanza_KeyError():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    with pytest.raises(KeyError):
        _construir(modelo, ["n1"]).sin_notas({"nada"})


@pytest.mark.parametrize("ids", [["n1", "n2", "n3"], []])
def test_guardar_y_cargar_conserva_bits(tmp_path, ids):
    modelo = modelo_diminuto(torch.float64, semilla=0)
    almacen = _construir(modelo, ids)
    almacen.guardar(tmp_path / "persona")
    leido = Almacen.cargar(tmp_path / "persona", "cpu")
    assert _iguales(almacen, leido)
