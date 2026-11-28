import json
from collections import Counter
from pathlib import Path

import pytest

from memoria_interna import personas
from memoria_interna.prefeval import TEMAS, Unidad, normalizar


def sinteticas() -> tuple[Unidad, ...]:
    """1.000 unidades (20 temas × 50) con 9 preferencias repetidas (19 filas, una triple)
    y 6 preguntas repetidas, como en PrefEval. Algunas repetidas difieren en mayúsculas."""
    us = []
    for t, tema in enumerate(TEMAS):
        for i in range(50):
            n = t * 50 + i
            us.append([f"{tema}:{i}", tema, f"I like thing {n}.", f"What about thing {n}?"])
    grupos_pref = [[0, 60, 120], [10, 200], [55, 400], [70, 410], [300, 700], [310, 710],
                   [500, 900], [510, 910], [520, 920]]
    for g in grupos_pref:
        for k in g[1:]:
            us[k][2] = us[g[0]][2].upper() if k % 2 else us[g[0]][2]
    for a, b in [(5, 15), (105, 115), (305, 315), (605, 615), (805, 815), (950, 960)]:
        us[b][3] = us[a][3]
    return tuple(
        Unidad(i, tema, p, q, (f"c {i}", f"x {i}", f"y {i}", f"z {i}")) for i, tema, p, q in us
    )


UNIDADES = sinteticas()


def test_las_sinteticas_se_parecen_a_prefeval():
    assert len(UNIDADES) == 1000
    prefs = Counter(normalizar(u.preferencia) for u in UNIDADES)
    assert len(prefs) == 990 and sum(v for v in prefs.values() if v > 1) == 19


@pytest.fixture(scope="module")
def reparto():
    return personas.repartir(UNIDADES, personas.SEMILLA)


def test_cinco_personas_de_200_disjuntas_que_suman_las_1000(reparto):
    assert set(reparto) == {"d1", "d2", "p1", "p2", "p3"}
    assert all(len(v) == 200 for v in reparto.values())
    ids = [u.id for v in reparto.values() for u in v]
    assert sorted(ids) == sorted(u.id for u in UNIDADES)


def test_ninguna_preferencia_ni_pregunta_se_repite_dentro_de_una_persona(reparto):
    for nombre, us in reparto.items():
        assert len({normalizar(u.preferencia) for u in us}) == 200, nombre
        assert len({normalizar(u.pregunta) for u in us}) == 200, nombre


def test_las_preferencias_repetidas_van_a_prueba(reparto):
    conteo = Counter(normalizar(u.preferencia) for u in UNIDADES)
    repetidas = {k for k, v in conteo.items() if v > 1}
    en_desarrollo = {normalizar(u.preferencia) for n in personas.DESARROLLO for u in reparto[n]}
    assert not (repetidas & en_desarrollo)


def test_ninguna_pregunta_cruza_entre_desarrollo_y_prueba(reparto):
    dev = {normalizar(u.pregunta) for n in personas.DESARROLLO for u in reparto[n]}
    prueba = {normalizar(u.pregunta) for n in personas.PRUEBA for u in reparto[n]}
    assert not (dev & prueba)
    pdev = {normalizar(u.preferencia) for n in personas.DESARROLLO for u in reparto[n]}
    pprueba = {normalizar(u.preferencia) for n in personas.PRUEBA for u in reparto[n]}
    assert not (pdev & pprueba)


def test_cada_tema_se_reparte_parejo(reparto):
    for tema in TEMAS:
        for conjunto in (personas.DESARROLLO, personas.PRUEBA):
            cuentas = [sum(u.tema == tema for u in reparto[n]) for n in conjunto]
            assert max(cuentas) - min(cuentas) <= 2, (tema, cuentas)


def test_misma_semilla_mismo_reparto_y_otra_semilla_otro(reparto):
    de_nuevo = personas.repartir(UNIDADES, personas.SEMILLA)
    assert {k: [u.id for u in v] for k, v in de_nuevo.items()} == {k: [u.id for u in v] for k, v in reparto.items()}
    otro = personas.repartir(UNIDADES, personas.SEMILLA + 1)
    assert [u.id for u in otro["d1"]] != [u.id for u in reparto["d1"]]


def test_validar_reparto_detecta_una_repeticion_dentro_de_una_persona(reparto):
    roto = {k: list(v) for k, v in reparto.items()}
    roto["d1"][1] = roto["d1"][0]
    with pytest.raises(ValueError):
        personas.validar_reparto(roto, UNIDADES)


def test_repartir_exige_1000_unidades():
    with pytest.raises(ValueError, match="1000"):
        personas.repartir(UNIDADES[:999], personas.SEMILLA)


def _escribir_datos(raiz: Path, reparto) -> None:
    personas.guardar_reparto(reparto, raiz)


def test_candado_la_prueba_esta_cerrada_sin_configuracion_congelada(tmp_path, reparto):
    _escribir_datos(tmp_path, reparto)
    with pytest.raises(personas.PruebaCerrada):
        personas.cargar_persona("p1", tmp_path)
    assert len(personas.cargar_persona("d1", tmp_path)) == 200


def test_candado_se_abre_con_configuracion_congelada(tmp_path, reparto):
    _escribir_datos(tmp_path, reparto)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "congelada.json").write_text("{}")
    assert len(personas.cargar_persona("p1", tmp_path)) == 200


def test_guardar_reparto_devuelve_hashes_estables(tmp_path, reparto):
    a = personas.guardar_reparto(reparto, tmp_path / "a")
    b = personas.guardar_reparto(reparto, tmp_path / "b")
    assert a == b and set(a) == set(reparto)


def test_cargar_persona_con_nombre_desconocido(tmp_path):
    with pytest.raises(ValueError):
        personas.cargar_persona("x9", tmp_path)


def test_comparar_hashes_acepta_iguales_y_rechaza_cualquier_diferencia():
    esperados = {"d1": "aa", "d2": "bb", "p1": "cc", "p2": "dd", "p3": "ee"}
    personas.comparar_hashes(dict(esperados), esperados)
    with pytest.raises(ValueError, match="d2"):
        personas.comparar_hashes(esperados | {"d2": "xx"}, esperados)
    with pytest.raises(ValueError, match="p3"):
        personas.comparar_hashes({k: v for k, v in esperados.items() if k != "p3"}, esperados)
