import json

import pytest

from memoria_interna import cadena


class Falso:
    """Ejecutor y entorno simulados para probar las condiciones de parada."""

    def __init__(self, resultados, commit="c1", limpio=True, disponible=20.0):
        self.resultados = list(resultados)  # (codigo, estado) por llamada a una tanda
        self.llamadas = []
        self.commit, self.limpio, self.disponible = commit, limpio, disponible

    def ejecutar(self, orden):
        self.llamadas.append(tuple(orden))
        codigo, estado = self.resultados.pop(0)
        self.estado = estado
        return codigo

    def leer_estado(self, etapa):
        return self.estado

    def commit_actual(self):
        return self.commit

    def arbol_limpio(self):
        return self.limpio

    def memoria_disponible_gb(self):
        return self.disponible


def etapas():
    return [cadena.Etapa("tanda", "plantilla"), cadena.Etapa("seleccionar", "plantilla"), cadena.Etapa("tanda", "d")]


def correr(f, **kw):
    return cadena.correr(etapas(), f, **kw)


def test_la_cadena_sigue_hasta_completar_cada_bloque_y_termina_en_el_punto_de_revision():
    f = Falso([(0, {"completo": False}), (0, {"completo": True}), (0, {}), (0, {"completo": True})])
    r = correr(f)
    assert r.motivo == "punto de revisión" and r.exito
    assert [l[-1] for l in f.llamadas] == ["plantilla", "plantilla", "plantilla", "d"]


def test_una_tanda_que_falla_detiene_la_cadena_y_no_arranca_la_siguiente():
    f = Falso([(0, {"completo": False}), (2, {"completo": False}), (0, {"completo": True})])
    r = correr(f)
    assert not r.exito and "código 2" in r.motivo
    assert len(f.llamadas) == 2


def test_una_tanda_sin_progreso_detiene_la_cadena():
    f = Falso([(0, {"completo": False, "nuevos": 0})])
    r = correr(f)
    assert not r.exito and "sin progreso" in r.motivo and len(f.llamadas) == 1


def test_si_el_codigo_cambia_a_mitad_la_cadena_para():
    f = Falso([(0, {"completo": False, "nuevos": 5})])
    cambios = iter(["c1", "c2"])
    f.commit_actual = lambda: next(cambios)
    r = correr(f)
    assert not r.exito and "código cambió" in r.motivo


def test_un_arbol_sucio_impide_arrancar():
    f = Falso([(0, {"completo": True})], limpio=False)
    r = correr(f)
    assert not r.exito and "sin confirmar" in r.motivo and f.llamadas == []


def test_poca_memoria_disponible_impide_arrancar_una_tanda():
    f = Falso([(0, {"completo": True})], disponible=14.0)
    r = correr(f)
    assert not r.exito and "15" in r.motivo and f.llamadas == []


def test_una_alerta_escrita_por_la_tanda_detiene_la_cadena():
    f = Falso([(0, {"completo": False, "nuevos": 3, "alerta": "memoria"})])
    r = correr(f)
    assert not r.exito and "alerta" in r.motivo


def test_no_cruza_un_punto_de_revision_aunque_haya_mas_etapas():
    et = [cadena.Etapa("tanda", "d"), cadena.Etapa("revision", "tabla_A_D"), cadena.Etapa("tanda", "e0")]
    f = Falso([(0, {"completo": True}), (0, {"completo": True})])
    r = cadena.correr(et, f)
    assert r.exito and r.motivo == "punto de revisión" and len(f.llamadas) == 1


def test_tope_de_tandas_por_bloque_evita_bucles():
    f = Falso([(0, {"completo": False, "nuevos": 1})] * 10)
    r = correr(f, max_tandas_por_bloque=3)
    assert not r.exito and "tope de tandas" in r.motivo


def test_una_verificacion_que_falla_detiene_la_cadena_antes_de_las_tandas():
    et = [cadena.Etapa("verificar", "p1-p4"), cadena.Etapa("tanda", "e0")]
    f = Falso([(1, {})])
    r = cadena.correr(et, f)
    assert not r.exito and "verificar p1-p4" in r.motivo and len(f.llamadas) == 1


def test_una_verificacion_que_pasa_deja_seguir_a_las_tandas():
    et = [cadena.Etapa("verificar", "p1-p4"), cadena.Etapa("tanda", "e0"), cadena.Etapa("revision", "x")]
    f = Falso([(0, {}), (0, {"completo": True})])
    r = cadena.correr(et, f)
    assert r.exito and [l[0] for l in f.llamadas] == ["verificar", "tanda"]


def test_la_cadena_de_p1_p4_y_e0_esta_definida_y_termina_en_un_punto_de_revision():
    et = cadena.ETAPAS["desarrollo-P1P4-E0"]
    assert [e.tipo for e in et] == ["verificar", "tanda", "tabla", "revision"]
    assert et[0].nombre == "p1-p4" and et[1].nombre == "e0" and et[2].nombre == "E0"


def test_la_cadena_de_reanudacion_de_e0_no_repite_las_verificaciones():
    et = cadena.ETAPAS["desarrollo-E0-reanudar"]
    assert [e.tipo for e in et] == ["tanda", "tabla", "revision"] and et[0].nombre == "e0"


def test_una_regresion_que_falla_detiene_la_cadena():
    et = [cadena.Etapa("tanda", "d"), cadena.Etapa("regresion", "d"), cadena.Etapa("tanda", "c_t1")]
    f = Falso([(0, {"completo": True}), (3, {})])
    r = cadena.correr(et, f)
    assert not r.exito and "regresion d" in r.motivo and [l[0] for l in f.llamadas] == ["tanda", "regresion"]


def test_las_cadenas_de_gpu_estan_definidas_con_regresion_tras_cada_bloque_y_terminan_en_revision():
    ad = cadena.ETAPAS["gpu-desarrollo-A-D"]
    nombres = [(e.tipo, e.nombre) for e in ad]
    assert nombres[0] == ("tanda", "plantilla") and ("regresion", "plantilla") in nombres
    for bloque in ("plantilla", "ab_t2", "d", "c_t1", "c_t2"):
        i = nombres.index(("tanda", bloque))
        assert nombres[i + 1] == ("regresion", bloque), bloque
    assert ("regresion", "seleccion") in nombres and ad[-1].tipo == "revision"
    pe = [(e.tipo, e.nombre) for e in cadena.ETAPAS["gpu-desarrollo-P1P4-E0"]]
    assert pe == [("verificar", "p1-p4"), ("tanda", "e0"), ("regresion", "e0"), ("tabla", "E0"),
                  ("revision", "P1-P4 reales y E0 en desarrollo (GPU)")]


def test_el_comando_de_una_tanda_usa_el_lanzador_de_la_plataforma(tmp_path, monkeypatch):
    monkeypatch.delenv("MEMORIA_PLATAFORMA", raising=False)
    srv = cadena.EntornoReal(tmp_path, "desarrollo")._comando(["tanda", "e0"])
    assert srv[0].endswith("scripts/lanzar.sh") and srv[-3:] == ["e0", "--max-minutos", "28.0"]
    monkeypatch.setenv("MEMORIA_PLATAFORMA", "colab-gpu")
    gpu = cadena.EntornoReal(tmp_path, "desarrollo")._comando(["tanda", "e0"])
    assert gpu[0].endswith("scripts/colab/lanzar_colab.sh")


def test_los_subcomandos_de_verificar_y_regresion(tmp_path, monkeypatch):
    monkeypatch.delenv("MEMORIA_PLATAFORMA", raising=False)
    e = cadena.EntornoReal(tmp_path, "desarrollo")
    assert e._comando(["verificar", "p1-p4"])[3:] == ["p1-p4", "--conjunto", "desarrollo"]
    assert e._comando(["regresion", "d"])[3:] == ["regresion", "--conjunto", "desarrollo", "d"]
    assert e._comando(["tabla", "E0"])[3:] == ["tabla", "--conjunto", "desarrollo", "E0"]
