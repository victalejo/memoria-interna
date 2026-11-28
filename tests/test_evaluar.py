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


def test_si_el_pico_anonimo_pasa_el_tope_la_tanda_para_con_error_y_deja_el_archivo_consistente(tmp_path, rec):
    from memoria_interna.limites import PresupuestoExcedido

    salida = tmp_path / "A.jsonl"
    with pytest.raises(PresupuestoExcedido, match="anónima"):
        evaluar.correr_tanda("A", ITEMS, rec, salida, max_minutos=5, config_hash="h", tope_anon_gb=0.001)
    assert len(_lineas(salida)) == 1  # el primer ítem quedó escrito entero; los demás no se corrieron


def test_un_logit_no_finito_para_la_tanda(tmp_path, rec, monkeypatch):
    def rota(*a, **k):
        return torch.full((1, 1, 128), float("nan"))

    monkeypatch.setattr(rec.modelo, "forward", lambda *a, **k: type("S", (), {"logits": rota()})())
    with pytest.raises(FloatingPointError):
        evaluar.correr_tanda("A", ITEMS, rec, tmp_path / "A.jsonl", max_minutos=5, config_hash="h")


def test_el_umbral_por_defecto_de_la_tanda_es_el_de_alerta_de_13_gb():
    import inspect

    from memoria_interna import limites

    por_defecto = inspect.signature(evaluar.correr_tanda).parameters["tope_anon_gb"].default
    assert por_defecto == limites.ALERTA_ANON_GB == 13.0


def test_un_pico_anonimo_de_13_5_gb_para_la_tanda_con_el_umbral_por_defecto(tmp_path, rec, monkeypatch):
    from memoria_interna import limites

    monkeypatch.setattr(limites, "ram_anonima_gb", lambda: 13.5)
    with pytest.raises(limites.PresupuestoExcedido, match="anónima"):
        evaluar.correr_tanda("A", ITEMS, rec, tmp_path / "A.jsonl", max_minutos=5, config_hash="h")


def test_la_tanda_de_c_escribe_las_notas_recuperadas(tmp_path):
    from tests.toy import embeddings_falsos

    rc = brazos.preparar(modelo_diminuto(torch.float32, 0), Toy(), plantillas.CANDIDATAS[0], US, brazos={"C"},
                         semilla=1, codificar_docs=embeddings_falsos, codificar_consulta=embeddings_falsos, n_notas_c=3)
    salida = tmp_path / "C.jsonl"
    evaluar.correr_tanda("C", ITEMS[:4], rc, salida, max_minutos=5, config_hash="h")
    reg = _lineas(salida)
    assert all(len(x["recuperadas"]) == 3 for x in reg)


def test_cada_registro_lleva_el_modelo_de_gpu_si_se_da(tmp_path, rec):
    salida = tmp_path / "A.jsonl"
    evaluar.correr_tanda("A", ITEMS[:3], rec, salida, max_minutos=5, config_hash="h", gpu="NVIDIA L4")
    assert all(x["gpu"] == "NVIDIA L4" for x in _lineas(salida))
    salida2 = tmp_path / "B.jsonl"
    evaluar.correr_tanda("A", ITEMS[:3], rec, salida2, max_minutos=5, config_hash="h")
    assert all("gpu" not in x for x in _lineas(salida2))


def test_un_pico_de_vram_sobre_el_tope_para_la_tanda(tmp_path, rec, monkeypatch):
    from memoria_interna import limites

    monkeypatch.setattr(limites, "vram_pico_gb", lambda: 22.0)
    with pytest.raises(limites.PresupuestoExcedido, match="VRAM"):
        evaluar.correr_tanda("A", ITEMS, rec, tmp_path / "A.jsonl", max_minutos=5, config_hash="h")


# --- el avance de un archivo solo cuenta si sus registros son de esta configuración ---------------

def test_avance_cuenta_las_lineas_de_un_archivo_de_la_misma_configuracion(tmp_path, rec):
    salida = tmp_path / "A.jsonl"
    assert evaluar.avance(salida, "h") == 0  # no existe: nada hecho
    evaluar.correr_tanda("A", ITEMS[:5], rec, salida, max_minutos=5, config_hash="h")
    assert evaluar.avance(salida, "h") == 5


def test_avance_rechaza_un_archivo_de_otra_configuracion_en_vez_de_darlo_por_hecho(tmp_path, rec):
    salida = tmp_path / "A.jsonl"
    evaluar.correr_tanda("A", ITEMS[:5], rec, salida, max_minutos=5, config_hash="cpu")
    with pytest.raises(ValueError, match="otra configuración"):
        evaluar.avance(salida, "gpu")


def test_avance_ignora_una_ultima_linea_truncada(tmp_path):
    salida = tmp_path / "A.jsonl"
    salida.write_text('{"item_id": "a", "config": "h"}\n{"item_id": "b", "config"')
    assert evaluar.avance(salida, "h") == 1


def test_cada_registro_lleva_la_hora_de_calculo_en_utc(tmp_path, rec):
    import re

    salida = tmp_path / "A.jsonl"
    evaluar.correr_tanda("A", ITEMS[:3], rec, salida, max_minutos=5, config_hash="h")
    for x in _lineas(salida):
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", x["hora"]), x["hora"]
