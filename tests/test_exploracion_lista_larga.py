"""La lista larga sobre un Gemma 4 diminuto: qué notas recibe cada corrida, en qué orden, y las lecturas en el límite."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_lista_larga as ll  # noqa: E402
import lista_larga_analisis as la  # noqa: E402
import memoria_gemma4 as mg  # noqa: E402
import pares_examen as pe  # noqa: E402
from tests.test_exploracion_leer import ToyChat  # noqa: E402
from tests.test_exploracion_memoria4 import diminuto, ids  # noqa: E402


def test_un_prompt_mas_largo_que_la_ventana_da_lo_del_modelo_original():
    pre, ask = ids(5, 1), ids(300, 3)  # la ventana es de 64
    with torch.no_grad():
        original = diminuto(torch.float32)(torch.cat([pre, ask])[None], logits_to_keep=torch.tensor([304])).logits[0, -1]
    assert torch.equal(mg.logits_con_memoria(mg.activar(diminuto(torch.float32)), pre, ask, None), original)


def test_ordenar_y_azar():
    assert ll.ordenar(["a", "b", "c", "d"], [0.0, 2.0, 0.0, 3.0]) == ["d", "b", "a", "c"]
    notas = [f"n{k}" for k in range(200)]
    x = ll.notas_al_azar(notas)
    assert x == ll.notas_al_azar(notas[::-1]) and sorted(x) == sorted(notas) and x != notas


class PorPalabras(ToyChat):
    """Un token por palabra: letra por letra, las 200 notas serían un prompt enorme. Aquí «Sí» y «No» también son un token."""

    def __call__(self, texto, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [2 + sum(map(ord, x)) % 90 for x in re.findall(r"\w+|\W", texto)]}


def test_de_punta_a_punta(tmp_path, monkeypatch):
    correr, vistos = ll.cm.ce.correr, []
    monkeypatch.setattr(ll, "SALIDA", tmp_path)
    monkeypatch.setattr(ll.cn, "maquina", lambda: {"plataforma": {"gpu": "ninguna"}, "versiones": {}})
    monkeypatch.setattr(ll.entorno, "fijar_hilos", lambda: None)
    monkeypatch.setattr(ll.entorno, "comprobar_marcas", lambda: {})
    monkeypatch.setattr(ll.cn.cx, "dispositivo", lambda: "cpu")
    monkeypatch.setattr(ll.cl, "cargar_gemma4", lambda orden, disp: (diminuto(torch.float32, ventana=64, completo=True), PorPalabras()))
    monkeypatch.setattr(ll.cm.ce, "correr", lambda *a: correr(*a, limite=2))
    juez = ll.LectorLista.ids_juez
    monkeypatch.setattr(ll.LectorLista, "ids_juez", lambda self, item, texto: vistos.append((item, texto)) or juez(self, item, texto))
    monkeypatch.setattr(ll, "control_b", lambda s: {"pasa": False})
    assert ll.medir(20.0) == 3 and [x.name for x in tmp_path.iterdir() if x.is_dir()] == ["B"]
    monkeypatch.setattr(ll, "control_b", lambda s: {"pasa": True})
    assert ll.medir(20.0) == 0

    regs = {t: {(r["persona"], r["par"]): r for r in ll.registros(t, tmp_path)} for t in ll.TIPOS}
    assert all(len(x) == 4 for x in regs.values())
    de_n, de_q = ll.cm.cd.notas_elegidas(ll.LISTA_N), ll.cm.entrada()[2][ll.cf.QWEN]
    for k, j in regs["J"].items():
        assert j["notas"] == de_n[k] and len(j["puntajes"]) == 10
        orden = ll.ordenar(j["notas"], j["puntajes"])
        assert regs["P-N10"][k]["notas"] == regs["M-N10"][k]["notas"] == de_n[k][::-1] and regs["P-Q10"][k]["notas"] == de_q[k][::-1]
        assert regs["P-J2"][k]["notas"] == regs["M-J2"][k]["notas"] == orden[:2] and regs["M-J1"][k]["notas"] == orden[:1]
        assert len(set(regs["P-200"][k]["notas"])) == 200 and regs["P-200"][k]["trae_la_nota"]
        for a, b in (("P-N10", "M-N10"), ("P-J2", "M-J2")):
            assert regs[a][k]["tokens_prompt"] == regs[b][k]["tokens_prompt"] + regs[b][k]["tokens_memoria"]
    assert len({tuple(r["notas"]) for r in regs["P-200"].values()}) == 1 and len({r["hueco"] for t in ("M-N10", "M-J2", "M-J1") for r in regs[t].values()}) == 1
    # J ve la nota y la pregunta, nunca las opciones
    assert len(vistos) == 40
    for item, texto in vistos[:10]:
        mensaje = ll.JUEZ.format(nota=texto, pregunta=item.texto)
        assert item.texto in mensaje and texto in mensaje and not any(o in mensaje for o in item.opciones)


def _pares(n):
    return np.array([[i < n] * 2 for i in range(100)], dtype=float)


def _leer(**k):
    x = {t: _pares(k.get(t.replace("-", "_"), 45)) for t in (*la.RESPUESTAS, la.REF, la.REF_P)}
    return {n: v["pasa"] for n, v in la.lecturas(x, la.comparar(x)).items()}


def test_lecturas_en_el_limite():
    r = _leer(M_N=40, P_N10=50, M_J2=49, P_200=45, M_N10=45)
    assert r == {"La lista larga mejora": True, "Que elija Gemma mejora": False, "Hace falta buscar": False, "La memoria aguanta 10": True}
    r = _leer(M_N=50, P_N10=50, M_J2=60, P_200=54, M_N10=44)
    assert r == {"La lista larga mejora": False, "Que elija Gemma mejora": True, "Hace falta buscar": True, "La memoria aguanta 10": False}


def test_el_tiempo_de_j_se_suma_solo_a_quien_lo_usa():
    regs = [{"item_id": "x", "latencia_ms": 100.0, "tokens_prompt": 80, "tokens_memoria": 40}]
    j = {"x": {"latencia_ms": 900.0, "tokens_prompt": 700}}
    assert la.costo(regs, j) == {"tokens_prompt": 80.0, "tokens_memoria": 40.0, "tokens_j": 700.0, "ms": 100.0, "ms_con_j": 1000.0}
    assert la.costo(regs, None)["ms_con_j"] == 100.0 and la.costo(regs, None)["tokens_j"] == 0.0


def test_con_preguntas_de_menos_no_se_compara():
    with pytest.raises(ValueError, match="mismas preguntas"):
        la._matriz([{"par": "a", "persona": pe.PERSONAS[0], "acierto": True}], ["a"], "acierto")
    assert json.loads(json.dumps(la.OTRAS))  # se guarda tal cual
