"""Las cuatro salidas para leer español y su análisis, con modelos diminutos. No usa los 160 pares del examen."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_envoltorio as ce  # noqa: E402
import correr_espanol as es  # noqa: E402
import correr_final as cf  # noqa: E402
import correr_leer as cl  # noqa: E402
import espanol_analisis as ea  # noqa: E402
import leer_analisis as la  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import brazos, plantillas  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.toy import Toy  # noqa: E402

P1, P2 = pe.PERSONAS


class ToyChat(Toy):
    def apply_chat_template(self, mensajes, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        return f"<bos><|turn>user\n{mensajes[0]['content']}<turn|>\n<|turn>model\n"


@pytest.fixture(scope="module")
def cj():
    return es.cargar()


def test_en_ingles_el_prompt_es_token_por_token_el_del_brazo_b(cj):
    _, reparto, _ = cj
    ingles = es.en_ingles(reparto)
    pl = next(p for p in plantillas.CANDIDATAS if p.nombre == ce.config()["plantilla"])
    item = pe.items_examen(ingles, reparto, P1)[0]
    nota = {u.id: u.preferencia for u in pe.notas_de(ingles, reparto, P1)}[item.id_nota]
    base = brazos.preparar(modelo_diminuto(torch.float32, ventana=2048), Toy(), pl, (), brazos=set(), semilla=pe.SEMILLA)
    rec = SimpleNamespace(**{**base.__dict__, "textos": {item.id_nota: nota}})
    assert cl.ids_gemma2(Toy(), "en", item, nota) == brazos.ids_prompt("B", item, rec).tolist()
    assert cl.ids_gemma2(Toy(), "en", item, None) == brazos.ids_prompt("A", item, rec).tolist()


def test_la_plantilla_en_espanol_tiene_las_mismas_piezas_y_nada_en_ingles(cj):
    datos, reparto, _ = cj
    item = pe.items_examen(datos, reparto, P1)[0]
    a, b = cl.mensaje("es", item, "Una nota."), cl.mensaje("en", item, "Una nota.")
    assert len(a.splitlines()) == len(b.splitlines()) == 8 and a.splitlines()[2:7] == b.splitlines()[2:7]
    assert a.splitlines()[:2] == ["Eres mi asistente personal.", 'Te dije antes: "Una nota."'] and a.endswith("¿Cuál me recomendarías? Responde con una sola letra.")
    assert not any(x in a for x in ("You", "Answer", "told")) and "Te dije" not in cl.mensaje("es", item, None)


def test_traducir_banco_no_mueve_nada_y_traduce_cada_texto_por_separado(cj):
    datos, reparto, _ = cj
    vistos = []
    nuevo, seg = cl.traducir_banco(datos, lambda t: vistos.append(t) or f"EN {t}")
    assert len(vistos) == 160 * 7 + 40 and len(seg["nota"]) == 360 and len(seg["pregunta_con_opciones"]) == 160
    for p, q in zip(datos["pares"], nuevo["pares"]):
        assert q == p | {"pregunta": f"EN {p['pregunta']}", "opciones": [f"EN {o}" for o in p["opciones"]], "nota_x": f"EN {p['nota_x']}", "nota_y": f"EN {p['nota_y']}"}
    assert [i.correcta for i in pe.items_examen(nuevo, reparto, P2)] == [i.correcta for i in pe.items_examen(datos, reparto, P2)]
    md = la.para_revisar(datos, nuevo, [p["id"] for p in datos["pares"]])
    assert md.count("\n## ") == 40 and md.count("| EN ") == 40 * 7 and md == la.para_revisar(datos, nuevo, [p["id"] for p in datos["pares"]])


def test_todas_las_ordenes_de_punta_a_punta_con_modelos_diminutos(cj, tmp_path, monkeypatch):
    """Recorre lo que corre en la GPU, en su orden. Solo se cambian los modelos, los pesos y los datos de la máquina."""
    _, reparto, _ = cj
    g, correr, guardar_en = torch.Generator().manual_seed(0), ce.correr, tmp_path / "salida"
    al_azar = lambda banco: banco.de_matriz(torch.rand(len(banco.preguntas), len(banco.textos), generator=g))  # noqa: E731
    monkeypatch.setattr(cl, "SALIDA", guardar_en)
    monkeypatch.setenv("SELECTOR_TRABAJO", str(tmp_path))
    monkeypatch.setattr(cl, "maquina", lambda: ({"gpu": "ninguna"}, {}))
    monkeypatch.setattr(cl, "cargar_traductor", lambda disp: (lambda t: t[::-1], 6))
    monkeypatch.setattr(cl.c4, "cargar_codificador", lambda d, disp: (SimpleNamespace(brazo=None), None))
    monkeypatch.setattr(cl.se, "QwenEmbedding", lambda disp: None)
    monkeypatch.setattr(cf, "buscar_d", lambda banco, *a: al_azar(banco))
    monkeypatch.setattr(cf, "buscar_q", lambda banco, qwen: al_azar(banco))
    monkeypatch.setattr(cl.modelos, "cargar_real", lambda: (modelo_diminuto(torch.float32, ventana=2048), Toy()))
    monkeypatch.setattr(cl, "cargar_gemma4", lambda orden, disp: (modelo_diminuto(torch.float32, con_memoria=False, ventana=2048), ToyChat()))
    monkeypatch.setattr(ce, "correr", lambda *a: correr(*a, limite=3))
    assert cl.orden_traducir() == 0 and cl.orden_buscar() == 0
    assert all(cl.orden_leer(o, 5.0) == 0 for o in ("gemma2", "e2b", "e4b"))
    ids = sorted(json.loads(x)["par"] for x in (guardar_en / "L1" / cl.CON / f"{P1}.jsonl").read_text().splitlines())
    x = {s: {b: la.matriz(guardar_en, f"{s}/{b}", ids) for b in (cl.CON, cl.SIN)} for s in cl.LECTURAS}
    assert all(not v[cl.SIN]["acierto"].all(axis=1).any() and ((v[cl.CON]["suma_letras"] > 0) & (v[cl.CON]["suma_letras"] <= 1)).all() for v in x.values())
    diez = cf.leer_diez(guardar_en / "L2" / "posiciones")
    for t, s in (("M", cf.PESOS), ("P", cf.PESOS), ("Q", cf.QWEN)):
        assert la.matriz(guardar_en / "L2", t, ids, diez[s])["acierto"].shape == (3, 2)
    with pytest.raises(ValueError, match="en su orden"):
        la.matriz(guardar_en / "L2", "Q", ids, diez[cf.PESOS])
    c = la.costos_de(guardar_en)
    assert c["traductor"]["haces"] == 6 and set(c["vram"]) == {"gemma2", "e2b", "e4b"}
    assert set(ids) <= set(reparto["preguntas"])


def _sintetico(pares: dict, d: int):
    def m(n):
        a = np.array([[i < n] * 2 for i in range(100)])
        return {"acierto": a, "correcta": np.ones((100, 2), dtype=int), "suma_letras": np.full((100, 2), 0.9), "mayor_es_letra": np.ones((100, 2), dtype=bool), "latencia_ms": np.full((100, 2), 50.0)}

    b = lambda n: {s: {k: np.array([[i < n] * 2 for i in range(160)]) for k in ea.PUESTOS} for s in ea.SELECTORES}  # noqa: E731
    con = {s: m(pares.get(s, 50)) for s in cl.LECTURAS}
    return [con, {s: m(0) for s in cl.LECTURAS}, {"español": m(70), "inglés": m(91)}, {t: m(40)["acierto"] for t in cl.SISTEMA},
            {x: {t: m(30)["acierto"] for t in cl.SISTEMA} for x in la.BASES}, b(d), {"español": b(80), "inglés": b(120)}]


def test_lecturas_y_control_en_el_limite():
    r = la.analizar(*_sintetico({"L2": 80, "L3-en": 99}, 112))
    assert {k: v["pasa"] for k, v in r["lecturas"].items()} == {"L1 lee español": False, "L2 lee español": True, "L3 lee español": False, "L4 lee español": False, "Traducir basta": True}
    assert r["lectura"]["L2"]["español"]["pares"]["dif"]["puntos"] == 10.0 and r["lectura"]["L2"]["inglés"]["pares"]["dif"]["puntos"] == -11.0
    assert not la.analizar(*_sintetico({"L2": 80}, 111))["lecturas"]["Traducir basta"]["pasa"] and not la.analizar(*_sintetico({"L2": 79}, 160))["lecturas"]["Traducir basta"]["pasa"]
    x = _sintetico({}, 160)
    x[1]["L3-es"]["acierto"][0] = True
    r = la.analizar(*x)
    md = la.a_markdown(r, {"vram": dict.fromkeys(("gemma2", "e2b", "e4b"), 1.0), "traductor": {"nota_ms": 1, "pregunta_ms": 2, "haces": 6, "vram": 1.0}})
    assert not r["control"]["L3-es"]["pasa"] and r["control"]["L1"]["pasa"] and "FALLA" in md and "Ninguna salida llega" in md
    x[0]["L1"]["correcta"] = x[0]["L1"]["correcta"] * 0
    with pytest.raises(ValueError, match="letra correcta"):
        la.analizar(*x)
