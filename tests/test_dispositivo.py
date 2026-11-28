"""Todo el recorrido de los brazos con el modelo en otro dispositivo (MPS aquí; CUDA en Colab)."""

import pytest
import torch

from memoria_interna import brazos, modelos, plantillas
from memoria_interna.atencion import Filtro
from memoria_interna.modelos import modelo_diminuto
from tests.toy import Toy, embeddings_falsos, item_t1, item_t2, unidades

OTRO = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else None)
pytestmark = pytest.mark.skipif(OTRO is None, reason="no hay un segundo dispositivo (MPS o CUDA)")

TOK = Toy()
PL = plantillas.CANDIDATAS[2]
US = unidades(12)


def _rec(dispositivo: str):
    modelo = modelo_diminuto(torch.float32, semilla=0, dispositivo=dispositivo)
    return brazos.preparar(
        modelo, TOK, PL, US, brazos={"A", "B", "C", "D", "E0", "E"}, semilla=3,
        codificar_docs=embeddings_falsos, codificar_consulta=embeddings_falsos, n_notas_c=3,
        filtro=Filtro(k=8, umbral=None, puntaje="nativo"), trozo_prefijo=50,
    )


def test_modelo_diminuto_acepta_dispositivo():
    assert next(modelo_diminuto(torch.float32, dispositivo=OTRO).parameters()).device.type == OTRO


def test_el_dispositivo_por_defecto_sale_del_entorno(monkeypatch):
    monkeypatch.delenv("MEMORIA_DISPOSITIVO", raising=False)
    assert modelos.dispositivo_por_defecto() == "cpu"
    monkeypatch.setenv("MEMORIA_DISPOSITIVO", "cuda")
    assert modelos.dispositivo_por_defecto() == "cuda"


@pytest.mark.parametrize("brazo", ["A", "B", "C", "D", "E0", "E"])
def test_cada_brazo_corre_en_el_otro_dispositivo_y_se_parece_a_la_cpu(brazo):
    cpu, otro = _rec("cpu"), _rec(OTRO)
    for it in (item_t1(US[2]), item_t2(US[3].preferencia, US[3].id)):
        a = brazos.logits_ultimo(brazo, it, cpu)
        b = brazos.logits_ultimo(brazo, it, otro)
        assert b.device.type == OTRO
        assert (a - b.cpu()).abs().max().item() < 1e-3, (brazo, it.id)


def test_responder_funciona_y_la_memoria_cargada_va_al_dispositivo_del_modelo(tmp_path):
    rec = _rec(OTRO)
    r = brazos.responder("E0", item_t1(US[1]), rec)
    assert 0 <= r.indice < 4
    rec.almacen.guardar(tmp_path / "m")
    from memoria_interna.ejecucion import dispositivo_de

    assert dispositivo_de(rec.modelo) == OTRO
