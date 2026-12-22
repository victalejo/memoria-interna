"""Datos para entrenar un selector (reparto, comprobaciones, memorias, copia ciega) y la pieza entrenable, sobre un modelo diminuto."""

import copy
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import entrenamiento_datos as ed  # noqa: E402
import lectura_preguntas as lp  # noqa: E402
import pares_examen as pe  # noqa: E402
import pieza_selector as ps  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.toy import Toy  # noqa: E402


@pytest.fixture(scope="module")
def datos():
    return ed.leer_fuente()


@pytest.fixture(scope="module")
def informe(datos):
    return ed.comprobar(datos, pe.leer(pe.CANDIDATAS), pe.leer(lp.CANDIDATAS))


# --- datos ---


def test_pasan_todas_las_comprobaciones(datos, informe):
    # contra el examen, solo el número: ningún texto suyo aparece si esto falla
    assert informe["choques_con_examen"] == {"nota": 0, "pregunta con opciones": 0, "pregunta": 0}
    assert not informe["por_par"] and not informe["generales"] and not informe["dentro"] and not informe["con_diagnostico"]
    assert ed.pasa(informe) and informe["partes"] == {"entrenamiento": 500, "validacion": 100}
    assert all(informe["sin_palabras_comunes"][k] >= 0.7 * n for k, n in informe["partes"].items())


def test_las_partes_no_comparten_temas_ni_notas(datos):
    por = {k: [p for p in datos["pares"] if p["parte"] == k] for k in ("entrenamiento", "validacion")}
    assert not {p["tema"] for p in por["entrenamiento"]} & {p["tema"] for p in por["validacion"]}
    notas = {k: {p[f"nota_{m}"] for p in v for m in pe.MITADES} for k, v in por.items()}
    ajenas = {r["nota"] for r in datos["relleno"]}
    assert len(notas["entrenamiento"]) == 1000 and len(notas["validacion"]) == 200 and len(ajenas) == 100
    assert not notas["entrenamiento"] & (notas["validacion"] | ajenas) and not notas["validacion"] & ajenas


def test_los_choques_se_detectan(datos):
    d = copy.deepcopy(datos)
    d["pares"][0]["nota_x"] = d["pares"][30]["nota_y"].upper()
    d["pares"][1]["pregunta"] = pe.leer(lp.CANDIDATAS)["pares"][4]["pregunta"]
    r = ed.comprobar(d, pe.leer(pe.CANDIDATAS), pe.leer(lp.CANDIDATAS))
    assert any(c[0] == "nota" and d["pares"][0]["id"] in c for c in r["dentro"]) and r["con_diagnostico"] and not ed.pasa(r)
    d["pares"][2]["nota_x"] = pe.leer(pe.CANDIDATAS)["relleno"][0]["nota"]  # el relleno es público para los dos exámenes
    r = ed.comprobar(d, pe.leer(pe.CANDIDATAS), pe.leer(lp.CANDIDATAS))
    assert r["choques_con_examen"]["nota"] == 1 and r["mias_con_examen"] == [("nota", d["pares"][2]["id"])]


def test_el_informe_no_lleva_textos_del_examen(informe):
    escrito = json.dumps(informe, ensure_ascii=False)
    assert sum(p[c] in escrito for p in pe.leer(pe.CANDIDATAS)["pares"] for c in ("pregunta", "nota_x", "nota_y")) == 0


def test_por_significado_cuenta_y_no_ensena():
    def d(notas):
        return {"pares": [{"id": f"p{k}", "pregunta": f"q{k}{x}", "opciones": ["o"], "nota_x": x, "nota_y": x + "'"} for k, x in enumerate(notas)], "relleno": []}

    fijos = {}

    def codificar(ts):
        return torch.stack([fijos.setdefault(t, torch.nn.functional.one_hot(torch.tensor(len(fijos)), 64).float()) for t in ts])

    r = ed.por_significado(d(["a", "b"]), d(["SECRETO", "a"]), d(["c"]), codificar)
    assert r["examen"]["nota"] == 2 and r["mias_con_examen"] == [("nota", "p0")] and not r["dentro"] and not r["diagnostico"]
    assert "SECRETO" not in json.dumps(r)


def test_memorias_de_validacion(datos):
    mem = ed.memorias(datos)
    assert mem == ed.memorias(datos)
    a, b = (dict(ed.notas_de_memoria(datos, mem, f"memoria-{k}")) for k in (1, 2))
    val = {p["id"]: p for p in datos["pares"] if p["parte"] == "validacion"}
    ajenas = {r["id"] for r in datos["relleno"]}
    assert list(a) == list(b) and len(a) == 200 and set(a) == set(val) | ajenas
    assert all({a[i], b[i]} == {p["nota_x"], p["nota_y"]} for i, p in val.items()) and all(a[i] == b[i] for i in ajenas)
    assert Counter(mem["memoria-1"].values()) == {"x": 50, "y": 50}


def test_la_curva_es_anidada_y_equilibrada(datos):
    s = ed.subconjuntos(datos)
    tema = {p["id"]: p["tema"] for p in datos["pares"]}
    assert [len(s[n]) for n in (125, 250, 500)] == [125, 250, 500] and set(s[125]) < set(s[250]) < set(s[500])
    assert all(set(Counter(tema[i] for i in s[n]).values()) == {n // 25} for n in s)
    assert not any(tema[i] in ed.VALIDACION for i in s[500])


def test_la_copia_ciega_no_dice_cual_es_cual(datos):
    ciegas, clave = ed.copia_ciega(datos)
    assert (ciegas, clave) == ed.copia_ciega(datos) and len(ciegas) == 60 == len({e["id"] for e in ciegas})
    por = {p["id"]: p for p in datos["pares"]}
    for e in ciegas:
        assert set(e) == {"id", "pregunta", "nota_1", "nota_2", "opciones"} and set(e["opciones"]) == set("ABCD")
        p = por[clave[e["id"]]["pregunta"]]
        for k in ("nota_1", "nota_2"):
            m = "x" if e[k] == p["nota_x"] else "y"
            assert e[k] == p[f"nota_{m}"] and e["opciones"][clave[e["id"]][k]] == p["opciones"][p[f"correcta_{m}"]]
    primeras = Counter(clave[e["id"]]["nota_1"] for e in ciegas)
    assert max(primeras.values()) < 30  # la letra no delata el orden


# --- pieza ---


@pytest.fixture(scope="module")
def modelo():
    return modelo_diminuto(torch.float32, con_memoria=False, ventana=1024, dispositivo="cpu")


def _sec(textos):
    return [[1, *se._ids(Toy(), t)] for t in textos]


def test_los_vectores_guardados_son_los_de_la_capa_sin_bos_y_el_lote_no_los_cambia(modelo):
    textos = ["Hi.", "A much longer note about tea."]
    juntos = ps.tokens_de(modelo.model, _sec(textos), (0, 2), 1)
    for k, s in enumerate(_sec(textos)):
        h = modelo.model(input_ids=torch.tensor([s]), output_hidden_states=True).hidden_states[3][0, 1:]
        t = juntos[2]
        assert t.mascara[k].sum() == len(s) - 1 and torch.allclose(t.h[k][t.mascara[k]].float(), h, atol=5e-3)
    final = ps.tokens_de(modelo.model, _sec(textos), None, 0)[-1]
    assert final.mascara.sum(1).tolist() == [len(s) for s in _sec(textos)]


def test_cada_nota_se_codifica_sola():
    torch.manual_seed(0)
    pieza = ps.Pieza(16, 8).eval()
    largos = [3, 7, 5]
    xs = [torch.randn(l, 16) for l in largos]
    juntas = pieza.nota(ps.juntar(xs))
    for k, x in enumerate(xs):
        assert torch.allclose(pieza.nota(ps.juntar([x]))[0], juntas[k], atol=1e-6)
    assert torch.allclose(juntas.norm(dim=-1), torch.ones(3))


def test_la_otra_nota_correcta_nunca_es_negativo():
    cos = torch.tensor([[0.9, 0.2, 0.1, 0.5]], requires_grad=True)
    si, todas = torch.tensor([[True, True, False, False]]), torch.ones(1, 4, dtype=torch.bool)
    ps.perdida(cos, si, todas).backward()
    assert (cos.grad[0, :2] < 0).all() and (cos.grad[0, 2:] > 0).all()
    base = ps.perdida(torch.tensor([[0.9, 0.2, 0.1, 0.5]]), si, todas)
    sola = [ps.perdida(torch.tensor([[a, 0.1, 0.5]]), torch.tensor([[True, False, False]]), todas[:, :3]) for a in (0.9, 0.2)]
    assert torch.allclose(base, (sola[0] + sola[1]) / 2)  # como si la otra no estuviera
    sin = ps.perdida(torch.tensor([[0.9, 0.2, 0.1, 5.0]]), si, torch.tensor([[True, True, True, False]]))
    assert torch.allclose(sin, ps.perdida(torch.tensor([[0.9, 0.2, 0.1]]), si[:, :3], todas[:, :3]))  # las no válidas no cuentan
    with pytest.raises(ValueError):
        ps.perdida(cos, si, ~todas)


def test_negativos_dificiles_y_lote():
    de = {"a1": "a", "a2": "a", "b1": "b", "b2": "b", "c1": "c", "c2": "c"}
    notas_de = {q: [n for n in de if de[n] == q] for q in "abc"}
    sirven = {"a": {"b1"}}
    x = {"a": {"a1": 0.9, "a2": 0.8, "b1": 0.7, "c1": 0.6, "c2": 0.5, "b2": 0.4}}
    dif = ps.negativos_dificiles(x, de, sirven, 2)
    assert dif == {"a": ["c1", "c2"]}
    notas, si, val = ps.lote(["a", "b"], notas_de, dif, sirven)
    assert notas == ["a1", "a2", "c1", "c2", "b1", "b2"] and si.tolist() == [[True, True, False, False, False, False], [False] * 4 + [True, True]]
    assert not val[0, 4] and val[0, 5] and val[1].all()  # b1 también serviría para «a»: no es negativo suyo


def test_aprende_y_es_reproducible_sobre_el_modelo_diminuto(modelo):
    """Con textos de juguete: la nota correcta de «q k» lleva la letra k. Nada de los datos reales."""
    letras = "abcdefghijkl"
    ids_q, ids_n = list(letras), [f"{c}{k}" for c in letras for k in (1, 2)]
    q = ps.tokens_de(modelo.model, _sec([f"which {c * 4}?" for c in letras]), (2,), 1)[2]
    n = ps.tokens_de(modelo.model, _sec([f"{c * 5} one" if k == 1 else f"my {c * 5}" for c in letras for k in (1, 2)]), (2,), 1)[2]
    notas_de = {c: [f"{c}1", f"{c}2"] for c in letras}

    def acierto(p):
        s = p(q, n)
        return sum(ids_n[s[i].argmax()][0] == c for i, c in enumerate(letras)) / len(letras)

    def correr(semilla):
        return ps.entrenar(q, n, ids_q, ids_n, notas_de, {}, {}, acierto, epocas=60, tam=6, tasa=3e-3, decaimiento=0.01, semilla=semilla, salida=16)

    p1, h1, e1 = correr(0)
    p2, h2, e2 = correr(0)
    assert h1 == h2 and e1 == e2 and len(e1) == len(h1) and e1[-1] < e1[0] and all(torch.equal(a, b) for a, b in zip(p1.state_dict().values(), p2.state_dict().values()))
    assert max(h1) >= 0.9 and abs(acierto(p1) - max(h1)) < 1e-9  # se queda con la mejor época
    assert not any(x.requires_grad and x.grad is not None for x in modelo.parameters())  # el modelo grande no se entrena
    assert len(ps.entrenar(q, n, ids_q, ids_n, notas_de, {}, {}, lambda p: 0.0, epocas=50, tam=6, tasa=1e-3, decaimiento=0.0, semilla=0, paciencia=3, salida=8)[1]) == 4
