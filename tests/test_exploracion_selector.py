"""Selector de notas: banco, puestos, vectores ocultos, juez (modelo diminuto), control y lecturas."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_selector as cs  # noqa: E402
import pares_examen as pe  # noqa: E402
import selector_analisis as sa  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.toy import Toy, embeddings_falsos  # noqa: E402

P1, P2 = pe.PERSONAS


@pytest.fixture(scope="module")
def banco():
    return cs.cargar_banco()


@pytest.fixture(scope="module")
def modelo():
    return modelo_diminuto(torch.float32, con_memoria=False, ventana=1024, dispositivo="cpu")


class JuezToy(se.Juez):
    """El tokenizador de juguete va letra a letra: «Yes» y «No» se reducen a su inicial."""

    def __init__(self, modelo, tok):
        se.Si.__init__(self, modelo, tok, "Y", "N")


class Falso:
    documentos = consulta = staticmethod(embeddings_falsos)


def test_el_banco_son_las_memorias_del_diagnostico(banco):
    assert len(banco.pares) == 160 and len(banco.acertados) == 123 and len(banco.textos) == 360
    assert all(len(m) == 200 and set(banco.pares) < set(m) for m in banco.memorias.values())
    assert all([banco.textos[c] for c in banco.columnas(p)] == list(banco.memorias[p].values()) for p in pe.PERSONAS)
    examen = {s["id"] for s in pe.leer(RAIZ / "resultados/exploracion-examen-pares/seleccion.json")["pares"]}
    del_examen = {p[f"nota_{m}"] for p in pe.leer(pe.CANDIDATAS)["pares"] if p["id"] in examen for m in pe.MITADES}
    assert not del_examen & set(banco.textos)  # los pares cerrados no entran


def test_puesto_con_empates_en_contra():
    assert se.puesto([3.0, 1.0, 3.0, 2.0], 0) == 2 and se.puesto([3.0, 1.0, 3.0, 2.0], 1) == 4
    assert se.puesto([1.0] * 5, 2) == 5 and se.primeras([1.0, 2.0, 2.0], 2) == [1, 2]


def test_registros_por_persona(banco):
    matriz = torch.zeros(160, 360)
    for k, i in enumerate(banco.pares):
        matriz[k, banco._sitio[banco.memorias[P1][i]]] = 1  # solo acierta en la primera persona
    regs = banco.de_matriz(matriz)
    assert len(regs) == 320 and all(r["puesto"] == (1 if r["persona"] == P1 else 200) for r in regs)
    assert all(len(set(r["diez"])) == 10 and (r["persona"] == P2 or r["diez"][0] == r["par"]) for r in regs)
    matriz[0, :] = float("nan")
    with pytest.raises(ValueError, match="no numérico"):
        banco.de_matriz(matriz)


def test_los_lotes_no_cambian_los_vectores_ni_el_juez(modelo):
    textos = ["Hi.", "A much longer note about tea and rain.", "Mid size note."]
    juntos, juez = se.vectores_ocultos(modelo, Toy(), textos, (0, 3)), JuezToy(modelo, Toy())
    for k, t in enumerate(textos):
        solo = se.vectores_ocultos(modelo, Toy(), [t], (0, 3))
        assert all(torch.allclose(juntos[c][k], solo[c][0], atol=1e-4) for c in juntos)
    assert np.allclose(juez.puntuar("Why?", textos), [juez.puntuar("Why?", [t])[0] for t in textos], atol=1e-4)


def test_los_vectores_son_los_de_la_capa_y_el_promedio_no_cuenta_bos(modelo):
    ids = torch.tensor([[Toy().bos_token_id, *se._ids(Toy(), "Hello.")]])
    h = modelo.model(input_ids=ids, output_hidden_states=True).hidden_states[2][0]  # la 0 son los embeddings
    v = se.vectores_ocultos(modelo, Toy(), ["Hello."], (1,))
    assert torch.allclose(v[1, "ultimo"][0], h[-1], atol=1e-5) and torch.allclose(v[1, "promedio"][0], h[1:].mean(0), atol=1e-5)


def test_el_juez_es_la_diferencia_de_logits(modelo):
    juez = JuezToy(modelo, Toy())
    ids = juez.secuencia("Which tea?", "I love rain.")
    z = modelo(input_ids=torch.tensor([ids])).logits[0, -1]
    (y,), (n,) = se._ids(Toy(), "Y"), se._ids(Toy(), "N")
    assert abs(juez.puntuar("Which tea?", ["I love rain."])[0] - (z[y] - z[n]).item()) < 1e-4


def test_centrar_resta_la_media_de_cada_lado():
    q, n = torch.randn(4, 8), torch.randn(6, 8)
    assert torch.allclose(se.cosenos(q + 50, n - 30, True), se.cosenos(q, n, True), atol=1e-3)
    assert not torch.allclose(se.cosenos(q, n), se.cosenos(q, n, True), atol=1e-3)


def test_ningun_selector_ve_las_opciones(banco):
    opciones = {o for p in pe.leer(cs.lp.CANDIDATAS)["pares"] for o in p["opciones"] if len(o) > 12}
    assert not any(o in t for o in opciones for t in (*banco.preguntas, se.INSTRUCCION, se.JUEZ))


def test_control_contra_c(banco, tmp_path):
    regs = banco.de_vectores(embeddings_falsos(banco.preguntas), embeddings_falsos(banco.textos))
    (tmp_path / "C").mkdir()

    def escribir(cambio=None):
        for p in pe.PERSONAS:
            filas = [{"par": r["par"], "recuperadas": r["diez"][::-1]} for r in regs if r["persona"] == p and r["par"] in banco.acertados]
            if cambio and p == P1:
                filas[0]["recuperadas"] = ["otra", *filas[0]["recuperadas"][1:]]
            (tmp_path / "C" / f"{p}.jsonl").write_text("".join(json.dumps(f) + "\n" for f in filas))

    escribir()
    r = cs.control_de_c(regs, banco.acertados, tmp_path)
    assert r["pasa"] and r["mismas_10"] == r["preguntas"] == 246 and r["mismo_orden"] == 0
    escribir(cambio=True)
    assert cs.control_de_c(regs, banco.acertados, tmp_path)["mismas_10"] == 245


def test_mide_reanuda_y_recorta_si_es_lento(banco, modelo, tmp_path, monkeypatch):
    class Rapido:
        llamadas = 0

        def puntuar(self, pregunta, notas, tam=40):
            Rapido.llamadas += 1
            return [float(len(n) % 7) for n in notas]

    monkeypatch.setattr(cs, "N_TIEMPO", 2)
    cs.medir_buscador(banco, "bge-base", Falso(), tmp_path)
    cs.medir_gemma(banco, modelo, Toy(), tmp_path, (0, 3))
    assert modelo.config.num_hidden_layers == len(modelo.model.layers) == 4
    assert {f.stem for f in (tmp_path / "posiciones").iterdir()} >= {"bge-base", "gemma-c00-ultimo", "gemma-c03-promedio-centrado"}
    assert cs.medir_juntas(banco, "lento", Rapido(), tmp_path, tope_s=0) == 40
    assert len(sa.cargar("lento", banco.pares, tmp_path)) == 40
    antes = Rapido.llamadas
    assert cs.medir_juntas(banco, "lento", Rapido(), tmp_path) == 160
    assert Rapido.llamadas - antes == 1 + 120 + 1 + cs.N_TIEMPO_JUNTAS


def _puestos(banco, sin: float, con: float):
    """Entre los 3 primeros en esa fracción de los pares de cada grupo."""
    out = {}
    for g, f in ((False, sin), (True, con)):
        ids = [i for i in banco.pares if banco.comparte[i] == g]
        out |= {i: [2, 3] if k < f * len(ids) else [4, 50] for k, i in enumerate(ids)}
    return out


def test_lecturas_declaradas(banco):
    r = sa.analizar({"a": _puestos(banco, 0.8, 1), "b": _puestos(banco, 0.7, 1), "c": _puestos(banco, 1, 0.6)}, banco.comparte, banco.acertados)
    assert r["llegan"] == ["a"] and r["basta_sin_entrenar"] and r["mejor"] == "a"
    assert r["selectores"]["a"]["B acierta"]["total"]["pares_n"] == 123 and r["selectores"]["a"]["todos"]["total"]["1"][0] == 0
    nada = sa.analizar({"b": _puestos(banco, 0.7, 1)}, banco.comparte, banco.acertados)
    t = {s: {"seg_por_pregunta": 1.5, "seg_por_nota_nueva": 0.01} for s in "abc"}
    c = {"mismas_10": 246, "preguntas": 246, "mismo_orden": 246}
    assert not nada["basta_sin_entrenar"] and "no llega ninguno" in sa.a_markdown(nada, t, c)
    assert "optimista" in sa.a_markdown(r, t, c) and "**sí**, llegan a." in sa.a_markdown(r, t, c)


def test_un_selector_medido_en_menos_preguntas_se_avisa_y_no_compite(banco):
    x = _puestos(banco, 1, 1)
    r = sa.analizar({"a": _puestos(banco, 0.5, 0.5), "gemma-juez": {i: x[i] for i in banco.pares[:40]}}, banco.comparte, banco.acertados)
    t = {s: {"seg_por_pregunta": 1.5, "seg_por_nota_nueva": 0.01} for s in r["selectores"]}
    assert r["incompletos"] == {"gemma-juez": 40} and r["mejor"] == "a"
    assert "gemma-juez (80)" in sa.a_markdown(r, t, {"mismas_10": 1, "preguntas": 1, "mismo_orden": 1})
