import pytest
import torch

from memoria_interna import ejecucion, personas, verificacion
from memoria_interna.modelos import modelo_diminuto
from tests.test_personas import sinteticas
from tests.toy import Toy, item_t1, item_t2, unidades

PL = "asistente-a"
US = unidades(30)


@pytest.fixture(scope="module")
def entorno(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("p")
    # ventana grande: con el tokenizador de juguete la pregunta mide ~165 tokens y la ventana de 64 del
    # diminuto dejaría la nota fuera en el prompt pero no en la memoria (propiedad documentada de E)
    modelo = modelo_diminuto(torch.float32, 0, ventana=2048)
    original = ejecucion.unidades_de
    ejecucion.unidades_de = lambda persona, r: US
    ej = ejecucion.Ejecutor(modelo, Toy(), raiz)
    items = [item_t1(US[i]) for i in range(10)] + [item_t2(US[i].preferencia, US[i].id) for i in range(10, 20)]
    yield modelo, ej, items
    ejecucion.unidades_de = original


def test_p1_a_p4_pasan_con_el_modelo_diminuto_y_los_controles_se_detectan(entorno):
    modelo, ej, items = entorno
    r = verificacion.verificar_p1_p4(modelo, Toy(), ej, "d1", PL, items, n_p2=12, borradas=3, items_p2_p4=3)
    assert r["tolerancia"] >= 0.05
    for p in ("P1", "P2", "P3", "P4"):
        assert r[p]["pasa"], (p, r[p])
    assert r["pasa"] is True
    c = r["P1"]["controles"]
    assert c["hueco_corrido_en_1"]["detectado"] and c["nota_con_un_token_menos"]["detectado"]
    # con pesos aleatorios, cambiar de nota mueve menos las log-probabilidades; el protocolo real exige 18 de 20
    assert c["nota_de_otro_item"]["items_sobre_tolerancia"] >= 12
    assert r["P2"]["control"]["detectado"] and r["P3"]["control"]["detectado"] and r["P4"]["control"]["detectado"]
    assert isinstance(r["controles_detectados"], bool)


def test_p1_reporta_la_mayor_diferencia_honesta_y_la_razon_con_cada_control(entorno):
    modelo, ej, items = entorno
    r = verificacion.verificar_p1_p4(modelo, Toy(), ej, "d1", PL, items, n_p2=12, borradas=3, items_p2_p4=3)
    assert r["P1"]["dif_honesta_max"] < 0.05
    for c in r["P1"]["controles"].values():
        assert c["razon_mediana_sobre_honesta"] > 1.0 and c["items_sobre_tolerancia"] >= 0


def test_un_p1_roto_hace_que_no_pase(entorno, monkeypatch):
    modelo, ej, items = entorno
    # si la lectura de memoria ignorara el hueco, la honesta seguiría pasando; rompemos la nota guardada
    original = verificacion._una_nota

    def mala(modelo_, pre, ids):
        return original(modelo_, pre, ids[:-1])

    monkeypatch.setattr(verificacion, "_una_nota", mala)
    r = verificacion.verificar_p1_p4(modelo, Toy(), ej, "d1", PL, items, n_p2=12, borradas=3, items_p2_p4=3)
    assert r["P1"]["pasa"] is False and r["pasa"] is False


def test_el_resultado_es_serializable_a_json(entorno):
    import json

    modelo, ej, items = entorno
    r = verificacion.verificar_p1_p4(modelo, Toy(), ej, "d1", PL, items, n_p2=12, borradas=3, items_p2_p4=3)
    assert json.loads(json.dumps(r))["pasa"] == r["pasa"]


def test_p1_usa_la_tolerancia_endurecida_de_0_001(entorno):
    modelo, ej, items = entorno
    r = verificacion.verificar_p1_p4(modelo, Toy(), ej, "d1", PL, items, n_p2=12, borradas=3, items_p2_p4=3)
    assert verificacion.TOLERANCIA_P1 == 0.001 and r["tolerancia_p1"] == 0.001
    assert r["P1"]["dif_honesta_max"] <= 0.001
    assert "con margen > tol" in r["P1"]["misma_opcion"]
