import json

import pytest

from memoria_interna import cadena, reanudacion
from memoria_interna.bloques import trabajos

CFG = {"plantilla": "asistente-a", "c": "base-n10-sinpref", "e": {"k": 4, "puntaje": "coseno", "umbral": None, "capas": "0-12"}}
TS = trabajos("reanudacion", CFG)


def _escribir(raiz, conjunto, hora, cambio=None):
    for t in TS:
        ruta = t.ruta(raiz, conjunto)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        filas = [{"item_id": f"d1:T1:u{i}", "elegido": i % 4, "logprobs": [-1.0, -2.0, -3.0, -4.0], "hora": hora, "gpu": "NVIDIA L4"}
                 for i in range(200)]
        if cambio and t.brazo == cambio[0]:
            cambio[1](filas)
        ruta.write_text("\n".join(json.dumps(f) for f in filas) + "\n")


def _comparar(raiz, cambio=None, hora="2026-12-22T00:00:00Z"):
    _escribir(raiz, "desarrollo", "2026-11-29T00:00:00Z")
    _escribir(raiz, "reanudacion", hora, cambio)
    return reanudacion.comparar(TS, raiz)


def _sumar(d):
    return lambda filas: filas[7]["logprobs"].__setitem__(2, -3.0 + d)


def test_los_trabajos_son_a_b_c_y_la_e_elegida_en_t1_de_d1():
    assert [(t.brazo, t.persona, t.examen) for t in TS] == [(b, "d1", "T1") for b in ("A", "B", "C", "E")]
    assert TS[2].config_c.nombre == "base-n10-sinpref" and TS[3].config_e.nombre == "coseno-k4-sin-c0-12"


def test_pasa_dentro_de_la_tolerancia(tmp_path):
    r = _comparar(tmp_path, ("E", _sumar(0.9e-4)))
    assert r["pasa"] and r["por_brazo"]["E"]["identicos_bit_a_bit"] == 199 and "PASA" in reanudacion.a_markdown(r)


@pytest.mark.parametrize("d", [1.1e-4, float("nan")])
def test_una_sola_diferencia_mayor_es_fallo(tmp_path, d):
    r = _comparar(tmp_path, ("C", _sumar(d)))
    assert not r["pasa"] and r["por_brazo"]["C"]["superan_tolerancia"] == ["d1:T1:u7"] and r["por_brazo"]["A"]["pasa"]
    assert "FALLA" in reanudacion.a_markdown(r)


def test_una_opcion_distinta_es_fallo_aunque_los_numeros_coincidan(tmp_path):
    r = _comparar(tmp_path, ("B", lambda filas: filas[0].__setitem__("elegido", 3)))
    assert not r["pasa"] and r["por_brazo"]["B"]["opcion_distinta"] == ["d1:T1:u0"]


def test_comparar_lo_oficial_consigo_mismo_es_fallo(tmp_path):
    r = _comparar(tmp_path, hora="2026-11-29T00:00:00Z")
    assert not r["pasa"] and "no es un cálculo nuevo" in reanudacion.a_markdown(r)


def test_faltan_preguntas_es_error(tmp_path):
    with pytest.raises(ValueError, match="200"):
        _comparar(tmp_path, ("A", lambda filas: filas.pop()))


def test_la_cadena_de_reanudacion_para_en_revision():
    et = [(e.tipo, e.nombre) for e in cadena.ETAPAS["gpu-reanudacion"]]
    assert et[:2] == [("tanda", "reanudacion"), ("verificar", "reanudacion")] and et[-1][0] == "revision" and len(et) == 3
