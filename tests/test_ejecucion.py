import json

import pytest
import torch

from memoria_interna import brazos, ejecucion, personas
from memoria_interna.bloques import Trabajo
from memoria_interna.atencion import Filtro
from memoria_interna.modelos import modelo_diminuto
from tests.test_personas import sinteticas
from tests.toy import Toy

PL = "asistente-a"


@pytest.fixture(scope="module")
def raiz(tmp_path_factory):
    r = tmp_path_factory.mktemp("proyecto")
    personas.guardar_reparto(personas.repartir(sinteticas(), personas.SEMILLA), r)
    (r / "config").mkdir()
    (r / "config" / "congelada.json").write_text("{}")  # solo para poder leer las de prueba en este test
    return r


@pytest.fixture(scope="module")
def ej(raiz):
    return ejecucion.Ejecutor(modelo_diminuto(torch.float32, 0), Toy(), raiz)


def test_items_de_t1_y_t2_tienen_200_y_400(raiz):
    assert len(ejecucion.items_de(Trabajo("A", "d1", "T1", PL), raiz)) == 200
    t2 = ejecucion.items_de(Trabajo("A", "d1", "T2", PL), raiz)
    assert len(t2) == 400 and sum(i.guardada for i in t2) == 200


def test_los_negativos_de_t2_de_desarrollo_salen_solo_de_la_otra_persona_de_desarrollo(raiz):
    d2 = {u.preferencia for u in ejecucion.unidades_de("d2", raiz)}
    t2 = ejecucion.items_de(Trabajo("A", "d1", "T2", PL), raiz)
    assert {i.texto for i in t2 if not i.guardada} <= d2


def test_recursos_a_y_b_no_cuestan_memoria_extra(ej):
    rec = ej.para("A", "d1", PL)
    assert rec.almacen is None and rec.prefijo_d is None and len(rec.textos) == 200
    assert ej.para("B", "d1", PL).textos == rec.textos


def test_d_que_no_cabe_se_informa_en_vez_de_fallar(ej):
    rec = ej.para("D", "d1", PL)
    assert isinstance(rec.prefijo_d, brazos.NoCabe)


@pytest.fixture()
def ej_chico(raiz, monkeypatch):
    """Ejecutor con 10 notas por persona, para que construir la memoria sea rápido."""
    from tests.toy import unidades

    monkeypatch.setattr(ejecucion, "unidades_de", lambda persona, r: unidades(10))
    return ejecucion.Ejecutor(modelo_diminuto(torch.float32, 0), Toy(), raiz)


def test_el_almacen_se_construye_una_vez_se_guarda_y_se_carga_igual(ej_chico, raiz):
    a = ej_chico.almacen("d1", PL)
    assert (raiz / "memoria" / f"d1__{PL}" / "kv.safetensors").exists()
    b = ej_chico.almacen("d1", PL)
    assert a.notas == b.notas and all(torch.equal(x, y) for x, y in zip(a.llaves, b.llaves))
    assert len(a.notas) == 10


def test_e0_y_e_usan_la_memoria_de_la_persona(ej_chico):
    rec = ej_chico.para("E", "d1", PL, filtro=Filtro(8, None, "nativo"), filtro_nombre="k8")
    assert len(rec.almacen.notas) == 10 and rec.filtro.k == 8
    assert ej_chico.para("E0", "d1", PL).filtro is None


def test_cambiar_de_persona_libera_los_recursos_pesados_de_la_anterior(ej_chico):
    ej_chico.para("E0", "d1", PL)
    ej_chico.para("E0", "d2", PL)
    assert not any(k[0] in ("D", "E", "E0") and k[1] == "d1" for k in ej_chico._cache)
    assert any(k[0] == "E0" and k[1] == "d2" for k in ej_chico._cache)


def test_calcular_recuperadas_es_determinista_y_coincide_con_la_busqueda_del_brazo_c(raiz, tmp_path):
    from memoria_interna.buscador import Buscador
    from tests.toy import embeddings_falsos

    class Cod:
        documentos = staticmethod(embeddings_falsos)
        consulta = staticmethod(embeddings_falsos)

    out = ejecucion.calcular_recuperadas(raiz, PL, 5, Cod())
    assert len(out) == 400 and all(len(v) == 5 for v in out.values())
    assert out == ejecucion.calcular_recuperadas(raiz, PL, 5, Cod())
    us = ejecucion.unidades_de("d1", raiz)
    item = ejecucion.items_de(Trabajo("A", "d1", "T1", PL), raiz)[7]
    b = Buscador.construir(embeddings_falsos, {u.id: u.preferencia for u in us})
    assert out[item.id] == list(b.buscar(embeddings_falsos([item.texto])[0], 5))
    ruta = ejecucion.guardar_recuperadas(raiz, "base-n10-sinpref", out)
    assert ruta.name == "recuperadas.json" and json.loads(ruta.read_text()) == out
