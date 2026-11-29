import numpy as np
import pytest

from memoria_interna import estadistica as est
from memoria_interna.estadistica import Medida


def med(aciertos, estratos=None) -> Medida:
    a = np.asarray(aciertos, dtype=float)
    return Medida(a, np.asarray(estratos if estratos is not None else ["p"] * len(a)))


def con_exactitud(k: int, n: int = 100, desplazamiento: int = 0) -> Medida:
    """n ítems con k aciertos (los primeros k, desplazados cíclicamente)."""
    a = np.zeros(n)
    a[:k] = 1
    return med(np.roll(a, desplazamiento))


def par_con_victorias(n: int, solo_a: int, solo_b: int, ambos: int) -> tuple[Medida, Medida]:
    a = np.r_[np.ones(solo_a), np.zeros(solo_b), np.ones(ambos), np.zeros(n - solo_a - solo_b - ambos)]
    b = np.r_[np.zeros(solo_a), np.ones(solo_b), np.ones(ambos), np.zeros(n - solo_a - solo_b - ambos)]
    return med(a), med(b)


def criterios(m, p2_real, auc_t2=(0.9, 0.9)):
    return est.criterios(m, p2_real, auc_t2)


# --- bootstrap ---------------------------------------------------------------------------

def test_exactitud():
    assert est.exactitud([1, 0, 1, 1]) == 0.75


def test_ic_bootstrap_contiene_la_estimacion_y_es_estable_con_la_semilla():
    m = con_exactitud(60)
    acc, lo, hi = est.ic_bootstrap(m)
    assert acc == 0.6 and lo < 0.6 < hi
    assert est.ic_bootstrap(m) == (acc, lo, hi)
    assert est.ic_bootstrap(m, semilla=1) != (acc, lo, hi)


def test_ic_bootstrap_remuestrea_dentro_de_cada_persona():
    # persona a: todo acierto; persona b: todo fallo. Con estratos la exactitud siempre es 0,5.
    m = med([1] * 50 + [0] * 50, ["a"] * 50 + ["b"] * 50)
    acc, lo, hi = est.ic_bootstrap(m)
    assert (acc, lo, hi) == (0.5, 0.5, 0.5)


def test_bootstrap_pareado_da_ancho_cero_cuando_a_es_igual_a_b():
    m = con_exactitud(40)
    assert est.bootstrap_pareado(m, m) == (0.0, 0.0, 0.0)


def test_bootstrap_pareado_estima_la_diferencia_y_excluye_el_cero_con_evidencia():
    a, b = par_con_victorias(100, solo_a=0, solo_b=20, ambos=40)
    d, lo, hi = est.bootstrap_pareado(b, a)
    assert d == pytest.approx(0.20) and lo > 0 and hi < 0.4


def test_bootstrap_pareado_exige_los_mismos_items():
    with pytest.raises(ValueError):
        est.bootstrap_pareado(con_exactitud(5, 10), con_exactitud(5, 11))


# --- criterios en el borde ---------------------------------------------------------------

def tabla(**cambios):
    n = 100
    base = {
        "A_T1": con_exactitud(30, n), "B_T1": con_exactitud(80, n), "C_T1": con_exactitud(60, n),
        "E_T1": con_exactitud(75, n), "C_T2": con_exactitud(80, n), "E_T2": con_exactitud(80, n),
        "E_T1_antes": con_exactitud(75, n), "E_T1_despues": con_exactitud(75, n),
        "E_T2_antes": con_exactitud(80, n), "E_T2_despues": con_exactitud(80, n),
    }
    return base | cambios


@pytest.mark.parametrize("puntos,cumple", [(19, False), (20, True)])
def test_v0_19_no_y_20_si(puntos, cumple):
    c = criterios(tabla(A_T1=con_exactitud(30), B_T1=con_exactitud(30 + puntos)), True)
    assert c["V0"].cumple is cumple


@pytest.mark.parametrize("puntos,cumple", [(9, False), (10, True)])
def test_v1_9_no_y_10_si(puntos, cumple):
    c = criterios(tabla(B_T1=con_exactitud(70), C_T1=con_exactitud(70 - puntos)), True)
    assert c["V1"].cumple is cumple


@pytest.mark.parametrize("puntos,cumple", [(4, True), (5, True), (6, False)])
def test_c2_acepta_hasta_5_puntos_por_debajo(puntos, cumple):
    c = criterios(tabla(C_T2=con_exactitud(80), E_T2=con_exactitud(80 - puntos)), True)
    assert c["C2"].cumple is cumple


def test_ventaja_no_demostrada_con_12_puntos_si_el_intervalo_toca_el_cero():
    c_, e_ = par_con_victorias(100, solo_a=18, solo_b=30, ambos=30)  # E - C = 12 puntos
    c = criterios(tabla(C_T1=c_, E_T1=e_), True)
    assert c["ventaja"].valor == pytest.approx(12.0)
    assert c["ventaja"].ic[0] < 0 and c["ventaja"].cumple is False


def test_ventaja_demostrada_con_12_puntos_sin_discrepancias_en_contra():
    c_, e_ = par_con_victorias(100, solo_a=0, solo_b=12, ambos=50)
    c = criterios(tabla(C_T1=c_, E_T1=e_), True)
    assert c["ventaja"].cumple is True


# --- C3 corregido ------------------------------------------------------------------------

def test_c3_falla_si_p2_real_no_pasa_aunque_las_cifras_esten_bien():
    assert criterios(tabla(), p2_real=False)["C3"].cumple is False


def test_c3_no_falla_con_una_baja_de_3_puntos_cuyo_intervalo_incluye_el_cero():
    antes, despues = par_con_victorias(100, solo_a=9, solo_b=6, ambos=60)  # -3 puntos, poca evidencia
    c = criterios(tabla(E_T1_antes=antes, E_T1_despues=despues), True)
    assert c["C3"].cumple is True


def test_c3_falla_con_una_baja_de_3_puntos_con_intervalo_que_excluye_el_cero():
    antes, despues = par_con_victorias(1000, solo_a=30, solo_b=0, ambos=500)  # -3 puntos, claro
    c = criterios(tabla(E_T1_antes=antes, E_T1_despues=despues), True)
    assert c["C3"].cumple is False


def test_c3_mira_tambien_t2():
    antes, despues = par_con_victorias(1000, solo_a=30, solo_b=0, ambos=500)
    assert criterios(tabla(E_T2_antes=antes, E_T2_despues=despues), True)["C3"].cumple is False


# --- las filas del veredicto -------------------------------------------------------------

def crit(**kw):
    base = {"V0": True, "V1": True, "ventaja": True, "diff_e_c": 15.0, "C2": True, "C3": True}
    return base | kw


@pytest.mark.parametrize(
    "kw,esperado",
    [
        ({}, "Seguir"),                                                  # ventaja y C2
        ({"C2": False}, "A medias"),                                     # ventaja, C2 fallido
        ({"ventaja": False, "diff_e_c": 4.0}, "A medias"),               # sin ventaja, C2
        ({"ventaja": False, "diff_e_c": 12.0}, "A medias"),              # 10+ con intervalo que toca el cero, C2
        ({"ventaja": False, "diff_e_c": 12.0, "C2": False}, "No seguir"),  # ... y C2 fallido
        ({"ventaja": False, "diff_e_c": 4.0, "C2": False}, "No seguir"),
        ({"ventaja": False, "diff_e_c": -10.0}, "No seguir"),            # E 10 o más por debajo de C
        ({"C3": False}, "No seguir"),
        ({"V1": False}, "A medias"),                                     # sin espacio: máximo A medias
        ({"V0": False}, "Detenido: V0"),
    ],
)
def test_veredicto(kw, esperado):
    assert est.veredicto(crit(**kw)) == esperado


def test_e_justo_9_9_por_debajo_de_c_no_es_no_seguir_por_si_solo():
    assert est.veredicto(crit(ventaja=False, diff_e_c=-9.9)) == "A medias"


@pytest.mark.parametrize("auc_e,cumple", [(0.85, True), (0.849, False), (0.9, True), (0.5, False)])
def test_c2_segunda_condicion_auc_de_e_no_menos_de_0_05_bajo_c(auc_e, cumple):
    c = criterios(tabla(C_T2=con_exactitud(80), E_T2=con_exactitud(80)), True, auc_t2=(auc_e, 0.9))
    assert c["C2_exactitud"].cumple is True
    assert c["C2_auc"].cumple is cumple and c["C2"].cumple is cumple


def test_c2_con_exactitud_mala_y_auc_buena_tampoco_se_cumple():
    c = criterios(tabla(C_T2=con_exactitud(80), E_T2=con_exactitud(70)), True, auc_t2=(0.95, 0.9))
    assert c["C2_exactitud"].cumple is False and c["C2_auc"].cumple is True and c["C2"].cumple is False


def test_la_enmienda_solo_endurece_el_veredicto():
    """E al azar en AUC pero con exactitud igual a C: antes C2 se cumplía (Seguir/A medias); ahora no."""
    m = tabla(C_T1=con_exactitud(50), E_T1=con_exactitud(75), C_T2=con_exactitud(50), E_T2=con_exactitud(50))
    antes = est.veredicto({k: v for k, v in criterios(m, True, (0.9, 0.9)).items()})
    ahora = est.veredicto(criterios(m, True, (0.505, 0.892)))
    assert antes == "Seguir" and ahora == "A medias"
