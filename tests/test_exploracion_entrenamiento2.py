"""Las 660 preguntas nuevas del selector: reglas propias, trampas, choques y copia ciega. Del examen solo se cuentan choques."""

import copy
import hashlib
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import entrenamiento2_datos as e2  # noqa: E402
import entrenamiento_datos as ed  # noqa: E402
import lectura_preguntas as lp  # noqa: E402
import pares_examen as pe  # noqa: E402


@pytest.fixture(scope="module")
def datos():
    return e2.leer_fuente()


def _par(**k):
    return {"id": "t-lit-01", "tema": "t", "clase": "literal", "pregunta": "Which boat should I rent?", "opciones": ["A slow one", "A fast one", "A red one", "A blue one"],
            "nota_x": "I get sick on any boat that shakes.", "nota_y": "My boat has to win the race on Sunday.", "correcta_x": 0, "correcta_y": 1} | k


def test_las_guardadas_pasan_todo_sin_tocar_las_600(datos):
    r = e2.comprobar(datos, pe.leer(ed.DATOS), pe.leer(pe.CANDIDATAS), pe.leer(lp.CANDIDATAS), e2.descartadas())
    assert e2.pasa(r), {k: r[k] for k in ("por_par", "generales", "dentro", "con_las_600", "con_diagnostico", "choques_con_examen")}
    assert r["pares"] == 660 and r["con_las_anteriores"] == 1260 and r["clases"] == {"literal": 360, "deducir": 300} and len(r["temas_nuevos"]) == 15
    assert r["trampas"] >= 180 and r["molde"] <= 0.30 and not {p["id"] for p in datos["pares"]} & {p["id"] for p in pe.leer(ed.DATOS)["pares"]}
    assert hashlib.sha256(pe.volcar(ed.leer_fuente()).encode()).hexdigest() == hashlib.sha256(ed.DATOS.read_bytes()).hexdigest()


def test_reglas_de_cada_par():
    assert e2.fallos_del_par(_par()) == []
    assert e2.fallos_del_par(_par(nota_x="I hate waves.")) == ["nota x: 3 palabras", "nota x: no comparte nada con la pregunta"]
    assert e2.fallos_del_par(_par(nota_y="My boat " + "really " * 24 + "won.")) == ["nota y: 27 palabras"]
    assert e2.fallos_del_par(_par(clase="deducir", nota_x="I get sick on anything that shakes.")) == []
    assert any("comparte con su correcta" in f for f in e2.fallos_del_par(_par(nota_x="My boat is slow and I like it.")))


def test_la_trampa_es_la_misma_palabra_en_otra_pregunta():
    a = _par()
    b = _par(id="u-ded-01", tema="u", clase="deducir", pregunta="What should I eat?", nota_x="We cooked on two boats last May.", nota_y="I never eat meat at home.")
    assert e2.trampas([a, b]) == {"t-lit-01": {"nota": "u-ded-01/x", "palabras": ["boat"], "mismo_tema": False}}
    assert e2.trampas([a, b], {("t-lit-01", "u-ded-01/x")}) == {} and e2.trampas([a]) == {}
    assert e2.mismas_palabras("I was staring at it.", "Which star map?") == set()


def test_se_cazan_las_faltas_del_conjunto(datos):
    viejas, examen, diag = pe.leer(ed.DATOS), {"pares": [], "relleno": []}, {"pares": [], "relleno": []}
    malo = copy.deepcopy(datos)
    malo["pares"][0]["nota_x"] = viejas["pares"][0]["nota_x"]
    r = e2.comprobar(malo, viejas, examen, diag)
    assert any(c[0] == "nota" and c[2] == viejas["pares"][0]["id"] for c in r["con_las_600"]) and not e2.pasa(r)
    malo = copy.deepcopy(datos)
    for p in malo["pares"][:250]:
        p["nota_x"], p["nota_y"] = "I came, and I saw it all.", "I came, but I saw nothing."
    assert any("molde" in g for g in e2.comprobar(malo, viejas, examen, diag)["generales"])
    assert any("cantidades" in g for g in e2.comprobar({"pares": datos["pares"][1:], "relleno": []}, viejas, examen, diag)["generales"])


def test_copia_ciega(datos):
    ciegas, clave = e2.copia_ciega(datos)
    por_id = {p["id"]: p for p in datos["pares"]}
    assert (ciegas, clave) == e2.copia_ciega(datos) and len(ciegas) == 80
    assert sorted(c["clase"] for c in clave.values()) == ["deducir"] * 40 + ["literal"] * 40
    for c in ciegas:
        assert set(c) == {"id", "pregunta", "nota_1", "nota_2", "opciones"}
        p, k = por_id[clave[c["id"]]["pregunta"]], clave[c["id"]]
        for n in ("nota_1", "nota_2"):
            m = "x" if c[n] == p["nota_x"] else "y"
            assert c["opciones"][k[n]] == p["opciones"][p[f"correcta_{m}"]]


def test_lo_guardado_es_lo_que_sale_de_la_fuente(datos):
    guardado = pe.leer(e2.DATOS)
    assert [{k: v for k, v in p.items() if k != "trampa"} for p in guardado["pares"]] == datos["pares"]
    ciegas, clave = e2.copia_ciega(datos)
    assert pe.leer(e2.CIEGAS) == ciegas and pe.leer(e2.CLAVE) == clave
