"""Expansión al guardar: lectura de lo generado, puntaje por el máximo, reanudación, control y lecturas."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_expansion as ce  # noqa: E402
import correr_selector as cs  # noqa: E402
import expansion as ex  # noqa: E402
import expansion_analisis as ea  # noqa: E402
import lectura_preguntas as lp  # noqa: E402
import pares_examen as pe  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.toy import Toy, embeddings_falsos  # noqa: E402


@pytest.fixture(scope="module")
def banco():
    return cs.cargar_banco()


class Falso:
    documentos = consulta = staticmethod(embeddings_falsos)


def test_lee_doce_preguntas_distintas():
    s = "1. Which bus?\n2) **Which seat should I book?** (window or aisle)\n- \"Which tea?\"\nHere you go:\n4. which bus?\n?\n"
    assert ex.leer_preguntas(s) == ["Which bus?", "Which seat should I book?", "Which tea?"]
    assert len(ex.leer_preguntas("\n".join(f"{i}. Which {i}?" for i in range(20)))) == 12


def test_el_puntaje_es_el_maximo_de_la_nota_y_sus_preguntas():
    q, n, g = torch.randn(3, 8), torch.randn(4, 8), torch.randn(5, 8)
    de = [0, 0, 2, 3, 3]
    s = ex.puntajes(q, n, g, de)
    for i in range(3):
        for j in range(4):
            todos = torch.cat([n[j : j + 1], g[[k for k, d in enumerate(de) if d == j]]])
            assert abs(s[i, j] - torch.cosine_similarity(q[i], todos).max()) < 1e-6
    assert torch.equal(ex.puntajes(q, n, g[:0], []), se.cosenos(q, n))


def test_el_generador_solo_ve_una_nota_y_el_lote_no_cambia_lo_que_ve():
    class Espia:
        device = "cpu"

        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample):
            assert do_sample is False
            self.filas = [f[m.bool()].tolist() for f, m in zip(input_ids, attention_mask)]
            return torch.cat([input_ids, torch.full((len(input_ids), 1), 5)], 1)

    class Tok(Toy):
        def decode(self, ids, skip_special_tokens):
            return " Which?"

    m, notas = Espia(), ["I love rain a lot.", "Tea."]
    assert ex.generar(m, Tok(), notas) == ["1. Which?"] * 2
    juntas = sorted(m.filas)
    solas = []
    for n in notas:
        ex.generar(m, Tok(), [n])
        solas += m.filas
    assert juntas == sorted(solas)


def test_genera_con_un_modelo_diminuto():
    class Tok(Toy):
        def decode(self, ids, skip_special_tokens):
            return "".join(chr(97 + int(i) % 26) for i in ids)

    m = modelo_diminuto(torch.float32, con_memoria=False, ventana=2048, dispositivo="cpu")
    m.config.max_position_embeddings = 4096
    assert ex.generar(m, Tok(), ["I love rain."], 4) == ex.generar(m, Tok(), ["I love rain."], 4)


def test_la_instruccion_no_se_parece_a_los_datos():
    """Contra el examen solo se cuenta: nada de sus textos sale en el mensaje de error."""
    r = lambda t: frozenset(pe.palabras_de_contenido(t))  # noqa: E731
    import re
    ejemplos = re.findall(r"^\d+\. (.+\?)$", ex.INSTRUCCION, re.M)
    assert len(ejemplos) == 24
    preguntas = [r(p["pregunta"]) for f in (pe.CANDIDATAS, lp.CANDIDATAS) for p in pe.leer(f)["pares"]]
    assert sum(lp._parecido(r(e), p) > 1 / 3 for e in ejemplos for p in preguntas) == 0
    notas = [r(p[f"nota_{m}"]) for f in (pe.CANDIDATAS, lp.CANDIDATAS) for p in pe.leer(f)["pares"] for m in pe.MITADES]
    propias = (*ex.INVENTADAS, *re.findall(r'What they said: "(I.+?)"', ex.INSTRUCCION))
    assert len(propias) == 12 and sum(lp._parecido(r(n), v) > lp.PARECIDO_MAX for n in propias for v in notas) == 0


def test_genera_reanuda_y_mide(banco, tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "N_TIEMPO", 2)
    ruta, llamadas = tmp_path / "g.jsonl", []

    def escribe(notas):
        llamadas.append(len(notas))
        return [f"1. Which {len(n)}?\n2. How {n[:9]}?" for n in notas]

    ce.generar(banco.textos[:30], escribe, ruta)
    assert llamadas == [12, 12, 6]
    ruta.write_text("".join(ruta.read_text().splitlines(True)[:20]))  # cortado a mitad de un lote
    gen = ce.generar(banco.textos[:30], escribe, ruta)
    assert llamadas == [12, 12, 6, 12, 6] and set(gen) == set(range(30)) == set(ce.leer_generadas(ruta))
    with pytest.raises(ValueError, match="no son de estas notas"):
        ce.medir(banco, "bge-base", Falso(), gen, 1.0, tmp_path, tmp_path)
    gen = ce.generar(banco.textos, escribe, tmp_path / "todas.jsonl")
    cs.guardar("bge-base", banco.de_vectores(embeddings_falsos(banco.preguntas), embeddings_falsos(banco.textos)), {}, tmp_path)
    assert ce.medir(banco, "bge-base", Falso(), gen, 1.0, tmp_path, tmp_path)["pasa"]
    assert len(ea.sa.cargar("bge-base-expansion", banco.pares, tmp_path)) == 160
    regs = [json.loads(l) for l in (tmp_path / "posiciones/bge-base.jsonl").read_text().splitlines()]
    for r in regs[:4]:
        r["puesto"] += 1
    assert not ce.control_del_paso_1(regs, tmp_path / "posiciones/bge-base.jsonl")["pasa"]


def test_lecturas_y_diferencia_pareada(banco):
    def p(f_sin, f_con):
        out = {}
        for g, f in ((False, f_sin), (True, f_con)):
            ids = [i for i in banco.pares if banco.comparte[i] == g]
            out |= {i: [2, 3] if k < f * len(ids) else [4, 50] for k, i in enumerate(ids)}
        return out

    x = {"otro": p(1, 1), "bge-base": p(0.2, 1), "qwen3-embedding": p(0.5, 1), "bge-base-expansion": p(0.2, 1), "qwen3-embedding-expansion": p(0.8, 1)}
    r = ea.analizar(x, banco.comparte, banco.acertados)
    assert r["llegan"] == ["qwen3-embedding-expansion"] and r["mejor"] == "otro"  # «otro» es del paso 1: no decide si la expansión basta
    d = r["diferencias"]["qwen3-embedding-expansion"]["todos"]["sin palabras compartidas"]["3"]
    assert abs(d["puntos"] - 30) < 1.5 and d["ic"][0] > 0 and r["diferencias"]["bge-base-expansion"]["todos"]["total"]["3"]["puntos"] == 0
    t = {s: dict.fromkeys(("seg_por_pregunta", "seg_por_nota_nueva", "seg_generar", "seg_codificar"), 1.0) for s in x}
    md = ea.a_markdown(r, t, {"maquina": "L4", "preguntas": 1, "notas": 1, "notas_con_menos_de_12": 0, "minimo": 12}, {"bge-base": {"distintas": [], "preguntas": 320}}, 28)
    assert "Tiempos en L4" in md and "28 variantes" in md and "**sí**, llega qwen3" in md
    assert np.isfinite(d["puntos"])
