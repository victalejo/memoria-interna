import json

import pytest
import torch

from memoria_interna import brazos, evaluar, plantillas
from memoria_interna.limites import Reloj
from memoria_interna.modelos import modelo_diminuto
from tests.toy import Toy, item_t1, unidades

US = unidades(12)
ITEMS = tuple(item_t1(u) for u in US)


@pytest.fixture(scope="module")
def rec():
    return brazos.preparar(modelo_diminuto(torch.float32, 0), Toy(), plantillas.CANDIDATAS[0], US,
                           brazos={"A"}, semilla=1)


def _lineas(ruta):
    return [json.loads(l) for l in ruta.read_text().splitlines()]


def test_una_tanda_completa_escribe_un_registro_por_item(tmp_path, rec):
    salida = tmp_path / "A.jsonl"
    r = evaluar.correr_tanda("A", ITEMS, rec, salida, max_minutos=5, config_hash="h1")
    assert (r.hechos, r.nuevos, r.restantes, r.agotado) == (12, 12, 0, False)
    reg = _lineas(salida)
    assert [x["item_id"] for x in reg] == [i.id for i in ITEMS]
    x = reg[0]
    assert {"brazo", "fase", "persona", "examen", "elegido", "correcta", "acierto", "logprobs",
            "tokens_prompt", "tokens_procesados", "latencia_ms", "config"} <= set(x)
    assert x["config"] == "h1" and x["acierto"] == (x["elegido"] == x["correcta"])


def test_se_detiene_al_agotar_el_reloj_y_deja_el_archivo_consistente(tmp_path, rec):
    salida = tmp_path / "A.jsonl"
    t = [0.0]

    def ahora():
        t[0] += 30.0  # cada consulta al reloj avanza 30 s
        return t[0]

    r = evaluar.correr_tanda("A", ITEMS, rec, salida, max_minutos=2, config_hash="h", reloj=Reloj(2, ahora=ahora))
    assert r.agotado and 0 < r.nuevos < 12 and r.restantes == 12 - r.nuevos
    assert len(_lineas(salida)) == r.nuevos


def test_reanudar_no_repite_items_y_termina(tmp_path, rec):
    salida = tmp_path / "A.jsonl"
    evaluar.correr_tanda("A", ITEMS[:5], rec, salida, max_minutos=5, config_hash="h")
    r = evaluar.correr_tanda("A", ITEMS, rec, salida, max_minutos=5, config_hash="h")
    assert (r.nuevos, r.hechos, r.restantes) == (7, 12, 0)
    ids = [x["item_id"] for x in _lineas(salida)]
    assert len(ids) == len(set(ids)) == 12


def test_una_ultima_linea_truncada_se_descarta_al_reanudar(tmp_path, rec):
    salida = tmp_path / "A.jsonl"
    evaluar.correr_tanda("A", ITEMS[:4], rec, salida, max_minutos=5, config_hash="h")
    with salida.open("ab") as f:
        f.write(b'{"item_id": "p:T1:t:4", "brazo": "A", "eleg')  # corte a mitad de escritura
    r = evaluar.correr_tanda("A", ITEMS, rec, salida, max_minutos=5, config_hash="h")
    assert r.hechos == 12 and r.nuevos == 8
    ids = [x["item_id"] for x in _lineas(salida)]
    assert len(ids) == len(set(ids)) == 12


def test_no_se_mezclan_configuraciones_en_el_mismo_archivo(tmp_path, rec):
    salida = tmp_path / "A.jsonl"
    evaluar.correr_tanda("A", ITEMS[:3], rec, salida, max_minutos=5, config_hash="h1")
    with pytest.raises(ValueError, match="configuración"):
        evaluar.correr_tanda("A", ITEMS, rec, salida, max_minutos=5, config_hash="h2")


def test_max_minutos_mayor_que_30_lanza_error(tmp_path, rec):
    with pytest.raises(ValueError):
        evaluar.correr_tanda("A", ITEMS, rec, tmp_path / "A.jsonl", max_minutos=31, config_hash="h")


def test_d_que_no_cabe_se_registra_como_no_cabe(tmp_path):
    us = unidades(60)
    r_ = brazos.preparar(modelo_diminuto(torch.float32, 0), Toy(), plantillas.CANDIDATAS[0], us,
                         brazos={"D"}, semilla=1)
    salida = tmp_path / "D.jsonl"
    r = evaluar.correr_tanda("D", tuple(item_t1(u) for u in us[:3]), r_, salida, max_minutos=5, config_hash="h")
    assert r.no_cabe == 3
    assert all("no_cabe" in x for x in _lineas(salida))
