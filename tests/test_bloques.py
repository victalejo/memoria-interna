import json

import pytest

from memoria_interna import bloques, plantillas, seleccion
from memoria_interna.bloques import ConfigC, Trabajo


def test_hay_12_configuraciones_de_c_y_se_nombran_distinto():
    cs = bloques.configs_c()
    assert len(cs) == 12 and len({c.nombre for c in cs}) == 12
    assert {c.modelo for c in cs} == {"small", "base"}
    assert {c.n for c in cs} == {3, 5, 10}
    assert {c.prefijo for c in cs} == {True, False}


def test_bloque_plantilla_son_16_trabajos_a_y_b_t1_cuatro_plantillas_dos_personas():
    ts = bloques.trabajos("plantilla", {})
    assert len(ts) == 16
    assert {t.brazo for t in ts} == {"A", "B"} and {t.examen for t in ts} == {"T1"}
    assert {t.persona for t in ts} == {"d1", "d2"}
    assert {t.plantilla for t in ts} == {p.nombre for p in plantillas.CANDIDATAS}


def test_los_bloques_siguientes_exigen_la_plantilla_elegida():
    with pytest.raises(KeyError, match="plantilla"):
        bloques.trabajos("ab_t2", {})
    ts = bloques.trabajos("ab_t2", {"plantilla": "asistente-a"})
    assert len(ts) == 4 and {t.examen for t in ts} == {"T2"} and {t.plantilla for t in ts} == {"asistente-a"}


def test_bloque_d_son_4_trabajos_y_c_t1_son_24():
    cfg = {"plantilla": "asistente-a"}
    assert len(bloques.trabajos("d", cfg)) == 4
    ts = bloques.trabajos("c_t1", cfg)
    assert len(ts) == 24 and {t.examen for t in ts} == {"T1"} and len({t.config_c.nombre for t in ts}) == 12


def test_c_t2_corre_la_elegida_o_las_empatadas():
    cfg = {"plantilla": "asistente-a", "c": "small-n5-pref"}
    assert {t.config_c.nombre for t in bloques.trabajos("c_t2", cfg)} == {"small-n5-pref"}
    cfg = {"plantilla": "asistente-a", "c_empate": ["small-n3-pref", "base-n3-pref"]}
    assert {t.config_c.nombre for t in bloques.trabajos("c_t2", cfg)} == {"small-n3-pref", "base-n3-pref"}


def test_rutas_estables_y_distintas(tmp_path):
    ts = bloques.trabajos("c_t1", {"plantilla": "asistente-a"})
    rutas = {t.ruta(tmp_path, "desarrollo") for t in ts}
    assert len(rutas) == 24
    assert all(r.suffix == ".jsonl" and "desarrollo" in r.parts for r in rutas)


def test_config_hash_no_incluye_el_commit_en_desarrollo_y_si_en_prueba():
    t = Trabajo("A", "d1", "T1", "asistente-a")
    assert bloques.config_hash(t, "desarrollo", "abc") == bloques.config_hash(t, "desarrollo", "xyz")
    assert bloques.config_hash(t, "prueba", "abc") != bloques.config_hash(t, "prueba", "xyz")
    assert bloques.config_hash(t, "desarrollo", "a") != bloques.config_hash(Trabajo("B", "d1", "T1", "asistente-a"), "desarrollo", "a")


# --- reglas de selección ----------------------------------------------------------------

def reg(aciertos):
    return [{"acierto": bool(a)} for a in aciertos]


def test_plantilla_gana_la_de_mayor_exactitud_de_b_y_el_empate_va_al_orden_de_candidatas():
    res = {"sin-encabezado-a": reg([1] * 60 + [0] * 40), "sin-encabezado-b": reg([1] * 70 + [0] * 30),
           "asistente-a": reg([1] * 70 + [0] * 30), "asistente-b": reg([1] * 50 + [0] * 50)}
    assert seleccion.elegir_plantilla(res) == "sin-encabezado-b"


def test_c_elige_la_de_mayor_t1():
    t1 = {"small-n3-pref": reg([1] * 55 + [0] * 45), "base-n5-sinpref": reg([1] * 61 + [0] * 39)}
    assert seleccion.elegir_c(t1, None) == ("base-n5-sinpref", [])


def test_c_empate_en_t1_pide_t2_y_con_t2_decide_el_mayor():
    t1 = {"small-n3-pref": reg([1] * 60 + [0] * 40), "base-n3-pref": reg([1] * 60 + [0] * 40),
          "small-n5-pref": reg([1] * 50 + [0] * 50)}
    elegida, empatadas = seleccion.elegir_c(t1, None)
    assert elegida is None and empatadas == ["small-n3-pref", "base-n3-pref"]
    t2 = {"small-n3-pref": reg([1] * 70 + [0] * 30), "base-n3-pref": reg([1] * 75 + [0] * 25)}
    assert seleccion.elegir_c(t1, t2) == ("base-n3-pref", [])


def test_c_empate_tambien_en_t2_desempata_menor_n_luego_small_luego_sin_prefijo():
    mismo = reg([1] * 60 + [0] * 40)
    t1 = {nombre: mismo for nombre in ("base-n10-pref", "small-n5-pref", "small-n5-sinpref", "base-n5-sinpref")}
    t2 = {nombre: mismo for nombre in t1}
    assert seleccion.elegir_c(t1, t2)[0] == "small-n5-sinpref"
    t1 = {nombre: mismo for nombre in ("base-n3-sinpref", "small-n3-pref", "small-n10-sinpref")}
    assert seleccion.elegir_c(t1, {n: mismo for n in t1})[0] == "small-n3-pref"


def test_bloque_e0_son_4_trabajos_e0_por_persona_y_examen_con_la_plantilla_elegida():
    ts = bloques.trabajos("e0", {"plantilla": "asistente-a"})
    assert len(ts) == 4 and {t.brazo for t in ts} == {"E0"} and {t.persona for t in ts} == {"d1", "d2"}
    assert {t.examen for t in ts} == {"T1", "T2"} and {t.plantilla for t in ts} == {"asistente-a"}
    assert all(t.config_c is None for t in ts)


def test_el_hash_distingue_cpu_de_gpu_y_un_tipo_de_gpu_de_otro():
    t = Trabajo("A", "d1", "T1", "asistente-a")
    cpu = bloques.config_hash(t, "desarrollo", "x")
    l4 = bloques.config_hash(t, "desarrollo", "x", {"plataforma": "colab-gpu", "gpu": "NVIDIA L4", "cuda": "13.2"})
    a100 = bloques.config_hash(t, "desarrollo", "x", {"plataforma": "colab-gpu", "gpu": "NVIDIA A100", "cuda": "13.2"})
    assert len({cpu, l4, a100}) == 3
    assert l4 == bloques.config_hash(t, "desarrollo", "x", {"plataforma": "colab-gpu", "gpu": "NVIDIA L4", "cuda": "13.2"})
