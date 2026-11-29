import pytest

from memoria_interna.seleccion import CandidataE, cumple_c2, elegir_e

C_T2, C_AUC = 0.535, 0.892


def cand(nombre, t1, t2=0.535, auc=0.892, k=8, capas=26):
    return CandidataE(nombre, k, capas, t1, t2, auc)


def test_cumple_c2_exige_las_dos_condiciones_en_sus_bordes():
    assert cumple_c2(cand("x", 0.5, t2=0.485), C_T2, C_AUC) == (True, True)  # justo 5 puntos: cumple
    assert cumple_c2(cand("x", 0.5, t2=0.484), C_T2, C_AUC)[0] is False
    assert cumple_c2(cand("x", 0.5, auc=0.842), C_T2, C_AUC)[1] is True  # justo 0,05: cumple
    assert cumple_c2(cand("x", 0.5, auc=0.841), C_T2, C_AUC)[1] is False


def test_gana_la_de_mayor_t1_entre_las_que_cumplen_las_dos_condiciones():
    a = cand("k8", 0.70)
    b = cand("k16", 0.80, auc=0.60)  # mayor T1 pero no cumple (ii)
    c = cand("k4", 0.75, t2=0.40)  # mayor T1 que a pero no cumple (i)
    e, traza = elegir_e([a, b, c], C_T2, C_AUC)
    assert e.nombre == "k8" and traza["cumplen_c2"] == ["k8"] and traza["regla"] == "entre las que cumplen C2"
    fila = {f["nombre"]: f for f in traza["candidatas"]}
    assert fila["k16"]["cumple_i"] and not fila["k16"]["cumple_ii"]
    assert not fila["k4"]["cumple_i"] and fila["k4"]["cumple_ii"] and not fila["k4"]["cumple_c2"]


def test_si_ninguna_cumple_c2_gana_la_de_mayor_t1():
    e, traza = elegir_e([cand("a", 0.60, auc=0.5), cand("b", 0.72, auc=0.5), cand("c", 0.70, t2=0.3)], C_T2, C_AUC)
    assert e.nombre == "b" and traza["cumplen_c2"] == [] and "ninguna cumple" in traza["regla"]


def test_empate_dentro_de_0_5_puntos_gana_menor_k_y_luego_menos_capas():
    e, traza = elegir_e([cand("k16", 0.700, k=16), cand("k8", 0.701, k=8), cand("k32", 0.705, k=32)], C_T2, C_AUC)
    assert e.nombre == "k8" and set(traza["empatadas_en_t1"]) == {"k16", "k8", "k32"}
    e, _ = elegir_e([cand("a", 0.700, k=8, capas=26), cand("b", 0.698, k=8, capas=13)], C_T2, C_AUC)
    assert e.nombre == "b"


def test_la_diferencia_mayor_de_0_5_puntos_no_es_empate():
    e, traza = elegir_e([cand("k16", 0.700, k=16), cand("k8", 0.694, k=8)], C_T2, C_AUC)
    assert e.nombre == "k16" and traza["empatadas_en_t1"] == ["k16"]


def test_el_borde_de_0_5_puntos_exacto_es_empate():
    e, _ = elegir_e([cand("k16", 0.700, k=16), cand("k8", 0.695, k=8)], C_T2, C_AUC)
    assert e.nombre == "k8"


def test_e0_compite_y_en_el_desempate_cuenta_como_el_mayor_k():
    e0 = CandidataE("E0", None, 26, 0.700, 0.535, 0.892)
    e, _ = elegir_e([e0, cand("k8", 0.699)], C_T2, C_AUC)
    assert e.nombre == "k8"
    e, _ = elegir_e([e0, cand("k8", 0.60)], C_T2, C_AUC)
    assert e.nombre == "E0"


def test_e0_no_gana_si_no_cumple_c2_aunque_tenga_mas_t1():
    e0 = CandidataE("E0", None, 26, 0.90, 0.50, 0.505)
    e, traza = elegir_e([e0, cand("k8", 0.60)], C_T2, C_AUC)
    assert e.nombre == "k8" and traza["cumplen_c2"] == ["k8"]


def test_la_traza_dice_por_que_gana():
    _, traza = elegir_e([cand("a", 0.7)], C_T2, C_AUC)
    assert traza["ganadora"] == "a" and "mayor T1" in traza["motivo"]
    _, traza = elegir_e([cand("a", 0.7, k=8), cand("b", 0.7, k=4)], C_T2, C_AUC)
    assert traza["ganadora"] == "b" and "menor k" in traza["motivo"]


def test_entradas_invalidas():
    with pytest.raises(ValueError):
        elegir_e([], C_T2, C_AUC)
    with pytest.raises(ValueError):
        elegir_e([cand("a", 0.5), cand("a", 0.6)], C_T2, C_AUC)


def test_mejor_de_etapa_usa_la_misma_regla_de_desempate():
    from memoria_interna.seleccion import mejor_de_etapa

    assert mejor_de_etapa([("a", 16, 26, 0.70), ("b", 8, 26, 0.695), ("c", 4, 26, 0.60)]) == "b"
    assert mejor_de_etapa([("a", 8, 26, 0.70), ("b", 8, 13, 0.70)]) == "b"
    assert mejor_de_etapa([("a", 8, 26, 0.70), ("b", 8, 26, 0.70)]) == "a"  # persiste: el primero listado
    assert mejor_de_etapa([("a", 4, 26, 0.50), ("b", 32, 26, 0.80)]) == "b"
