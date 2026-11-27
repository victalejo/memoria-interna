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
