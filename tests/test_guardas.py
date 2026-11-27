"""Fallos que antes eran silenciosos y ahora son ruidosos, y comportamiento con ventana pequeña."""

from types import SimpleNamespace

import pytest
import torch

from memoria_interna import atencion
from memoria_interna.almacen import Almacen
from memoria_interna.lectura import codificar_nota, logits_con_memoria
from memoria_interna.modelos import modelo_diminuto


def _ids(n: int, semilla: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(semilla)
    return torch.randint(0, 128, (n,), generator=g)


def _tensores(modelo, tokens: int):
    forma = (2, tokens, 16)
    t = torch.zeros(forma, dtype=torch.float64)
    return tuple(t.clone() for _ in range(modelo.config.num_hidden_layers))


# --- con_nota verifica todas las capas ---------------------------------------------

def test_con_nota_rechaza_una_capa_con_otro_largo():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    llaves = list(_tensores(modelo, 6))
    llaves[2] = torch.zeros((2, 5, 16), dtype=torch.float64)
    with pytest.raises(ValueError, match="capa 2"):
        Almacen.vacio(modelo, 3).con_nota("n", tuple(llaves), _tensores(modelo, 6))


def test_con_nota_rechaza_valores_con_otro_largo_que_las_llaves():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    valores = list(_tensores(modelo, 6))
    valores[3] = torch.zeros((2, 7, 16), dtype=torch.float64)
    with pytest.raises(ValueError, match="capa 3"):
        Almacen.vacio(modelo, 3).con_nota("n", _tensores(modelo, 6), tuple(valores))


def test_con_nota_rechaza_una_nota_vacia():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    with pytest.raises(ValueError, match="vacía"):
        Almacen.vacio(modelo, 3).con_nota("n", _tensores(modelo, 0), _tensores(modelo, 0))


# --- caché con memoria no vacía ----------------------------------------------------

def _almacen(modelo) -> Almacen:
    pre = _ids(5, 1)
    return Almacen.vacio(modelo, len(pre)).con_nota("n", *codificar_nota(modelo, pre, _ids(12, 2)))


def test_paso_con_cache_y_memoria_no_vacia_lanza_error():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    almacen = _almacen(modelo)
    ctx = atencion.Contexto(modo="leer", almacen=almacen)
    with torch.no_grad(), atencion.usar(ctx):
        primero = modelo(input_ids=_ids(25, 3).unsqueeze(0), use_cache=True)
        cache = getattr(primero, "past_key_values", None) or primero.cache
        with pytest.raises(RuntimeError, match="caché"):
            modelo(input_ids=_ids(1, 4).unsqueeze(0), cache=cache, use_cache=True)


def test_paso_con_cache_y_memoria_vacia_sigue_funcionando():
    modelo = modelo_diminuto(torch.float64, semilla=0)
    vacia = Almacen.vacio(modelo, 5)
    ctx = atencion.Contexto(modo="leer", almacen=vacia)
    with torch.no_grad(), atencion.usar(ctx):
        primero = modelo(input_ids=_ids(25, 3).unsqueeze(0), use_cache=True)
        cache = getattr(primero, "past_key_values", None) or primero.cache
        segundo = modelo(input_ids=_ids(1, 4).unsqueeze(0), cache=cache, use_cache=True)
    assert torch.isfinite(segundo.logits).all()


# --- ventana deslizante pequeña ----------------------------------------------------

def test_la_memoria_no_se_recorta_por_la_ventana_en_la_funcion():
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 4, 6, 16, dtype=torch.float64, generator=g)
    k = torch.randn(1, 2, 6, 16, dtype=torch.float64, generator=g)
    v = torch.randn(1, 2, 6, 16, dtype=torch.float64, generator=g)
    km = torch.randn(2, 10, 16, dtype=torch.float64, generator=g)
    almacen = Almacen((km,), (km.clone(),), (), 2, 10)
    mascara = torch.triu(torch.full((6, 6), torch.finfo(q.dtype).min, dtype=q.dtype), 1)[None, None]
    modulo = SimpleNamespace(layer_idx=0, num_key_value_groups=2, head_dim=16)
    ctx = atencion.Contexto(modo="leer", almacen=almacen)
    with atencion.usar(ctx):
        _, pesos = atencion.atencion_memoria(
            modulo, q, k, v, mascara, scaling=0.25, softcap=50.0, sliding_window=4
        )
    # Todas las filas de ASK ven los 10 recuerdos aunque la ventana sea de 4.
    assert (pesos[:, :, 2:, :10] > 0).all()


def test_con_ventana_pequena_la_memoria_difiere_de_las_notas_en_el_prompt():
    # Propiedad del mecanismo, decidida el 27 nov: en las capas de ventana deslizante la
    # memoria se lee entera; con las notas en el prompt, la ventana las recorta. P1 solo
    # vale cuando PRE + nota + ASK caben en la ventana.
    pre, nota, ask = _ids(5, 1), _ids(12, 2), _ids(20, 3)
    modelo = modelo_diminuto(torch.float64, semilla=0, ventana=8)
    original = modelo_diminuto(torch.float64, semilla=0, con_memoria=False, ventana=8)
    almacen = Almacen.vacio(modelo, len(pre)).con_nota("n", *codificar_nota(modelo, pre, nota))
    with torch.no_grad():
        con_memoria = logits_con_memoria(modelo, pre, ask, almacen)
        en_prompt = original(torch.cat([pre, nota, ask]).unsqueeze(0)).logits[0, 17:]
    assert (con_memoria - en_prompt).abs().max().item() > 1e-2


def test_con_ventana_grande_vuelve_la_paridad():
    pre, nota, ask = _ids(5, 1), _ids(12, 2), _ids(20, 3)
    modelo = modelo_diminuto(torch.float64, semilla=0, ventana=64)
    ref = modelo_diminuto(torch.float64, semilla=0, ventana=64)
    almacen = Almacen.vacio(modelo, len(pre)).con_nota("n", *codificar_nota(modelo, pre, nota))
    with torch.no_grad():
        a = logits_con_memoria(modelo, pre, ask, almacen)
        b = ref(torch.cat([pre, nota, ask]).unsqueeze(0)).logits[0, 17:]
    assert (a - b).abs().max().item() < 1e-9
