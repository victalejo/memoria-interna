"""El banco en español y su análisis. No usa los 160 pares del examen."""

import json
import re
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
import correr_pares as cp  # noqa: E402
import espanol_analisis as ea  # noqa: E402
import espanol_textos as et  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import plantillas  # noqa: E402
from memoria_interna.atencion import Filtro  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.toy import Toy  # noqa: E402

P1, P2 = pe.PERSONAS


@pytest.fixture(scope="module")
def cj():
    return es.cargar()


def test_los_textos_cumplen_las_reglas_y_el_reparto_es_el_del_ingles(cj):
    datos, reparto, _ = cj
    ingles = es.en_ingles(reparto)
    assert et.comprobar(datos, ingles) == [] and len(datos["pares"]) == 160 and len(datos["relleno"]) == 40
    for p in pe.PERSONAS:
        a, b = pe.items_examen(datos, reparto, p), pe.items_examen(ingles, reparto, p)
        assert [(i.id, i.correcta, i.id_nota) for i in a] == [(i.id, i.correcta, i.id_nota) for i in b]


def test_una_nota_que_nombra_su_correcta_o_una_estructura_cambiada_se_detectan(cj):
    datos, reparto, _ = cj
    ingles = es.en_ingles(reparto)
    p = datos["pares"][0]
    correcta = p["opciones"][p["correcta_x"]]
    malo = datos | {"pares": [p | {"nota_x": f"Yo siempre he preferido lo mismo, {correcta.lower()}."}, *datos["pares"][1:]]}
    assert any("comparte con su correcta" in f for f in et.comprobar(malo, ingles))
    assert "identificadores" in et.comprobar(datos | {"pares": datos["pares"][::-1]}, ingles)[0]


def test_palabras_compartidas_en_espanol():
    assert et.compartidas("Me gusta cocinar.", "¿Qué hago en la cocina?") and et.compartidas("Los niños corren.", "un niño")
    assert not et.compartidas("Quiero algo para mí.", "¿Qué quiero para la casa?") and et.sin_tildes("ñandú café") == "ñandu cafe"


def test_la_copia_ciega_esta_guardada_y_su_clave_cuadra(cj):
    datos, _, _ = cj
    md, clave = et.copia_ciega(datos, [p["id"] for p in datos["pares"]])
    assert et.CIEGAS.read_text() == md and pe.leer(et.CLAVE) == clave and len(clave) == 40 and not re.search(r"lec\d", md)
    por_id = {p["id"]: p for p in datos["pares"]}
    for caso, x in clave.items():
        bloque = md.split(f"## C{caso[1:]}\n")[1].split("## Caso")[0]
        for j in (1, 2):
            p, n = por_id[x["par"]], x[f"nota {j}"]
            assert f"Nota {j}: «{p['nota_' + n['mitad']]}»" in bloque and f"- {n['correcta']}. {p['opciones'][p['correcta_' + n['mitad']]]}\n" in bloque


def test_corre_con_el_modelo_diminuto_y_se_analiza(cj, tmp_path):
    datos, reparto, _ = cj
    ids = sorted(reparto["preguntas"])
    todos = [s["id"] for s in reparto["pares"]]
    diez = {s: {(p, i): ([i] if k % 3 else []) + [n for n in todos if n != i][:10] for k, i in enumerate(todos) for p in pe.PERSONAS} for s in (cf.PESOS, cf.QWEN)}
    pl = next(p for p in plantillas.CANDIDATAS if p.nombre == "asistente-a")
    ex = cf.Final(modelo_diminuto(torch.float32, ventana=2048), Toy(), pl, datos, reparto, es.SIN_BUSCADOR, 10, Filtro(k=4, umbral=None, puntaje="coseno", capas=frozenset({0, 1})), diez=diez)
    pocos = SimpleNamespace(items=lambda c: ex.items(c)[:6], responder=ex.responder)
    assert ce.correr(pocos, es.CORRIDAS, tmp_path, lambda c: "h", SimpleNamespace(agotado=lambda: False)) == 0
    usados = sorted(i.id_nota for i in pocos.items(cp.Corrida("B", P1)))
    x = ea.cargar_respuestas(tmp_path, usados, diez)
    assert (x[cf.JUSTO]["elegido"] == x["B"]["elegido"]).all() and set(usados) <= set(ids)
    regs = [json.loads(l) for l in (tmp_path / "M" / f"{P2}.jsonl").read_text().splitlines()]
    (tmp_path / "M" / f"{P2}.jsonl").write_text("".join(json.dumps(z | {"notas": z["notas"][::-1]}) + "\n" for z in regs))
    with pytest.raises(ValueError, match="en su orden"):
        ea.cargar_respuestas(tmp_path, usados, diez)


def test_controles_y_lecturas_en_el_limite():
    def resp(**k):
        base = {"B": 80, "M": 60, "P": 60, "Q": 50, "M-sin": 15, cf.JUSTO: 80} | k
        return {t: {"acierto": np.array([[i < v] * 2 for i in range(100)]), "elegido": np.array([[int(i < v)] * 2 for i in range(100)]), "correcta": np.ones((100, 2), dtype=int)} for t, v in base.items()}

    def busq(d, q):
        return {s: {k: np.array([[i < v] * 2 for i in range(160)]) for k in ea.PUESTOS} for s, v in ((cf.PESOS, d), (cf.QWEN, q))}

    con = lambda n: [i % 2 == 0 for i in range(n)]  # noqa: E731
    r = ea.analizar({"es": resp(), "en": resp(B=100)}, {"es": busq(140, 100), "en": busq(148, 120)}, con(100), con(160))
    assert all(c["pasa"] for c in r["controles"].values()) and all(v["pasa"] for v in r["lecturas"].values())
    assert r["respuesta"]["B"]["todos"]["pares"]["dif"]["puntos"] == -20.0 and r["n"]["seleccion"] == {"todos": 160, "con palabras compartidas": 80, "sin palabras compartidas": 80}
    r = ea.analizar({"es": resp(B=79, **{"M-sin": 16}), "en": resp()}, {"es": busq(140, 140), "en": busq(149, 120)}, con(100), con(160))
    assert not any(c["pasa"] for k, c in r["controles"].items() if k == "M-sin") and not any(v["pasa"] for v in r["lecturas"].values())
    assert "FALLA" in ea.a_markdown(r)
    otro = resp()
    otro["B"]["correcta"] = otro["B"]["correcta"] * 0
    with pytest.raises(ValueError, match="letra correcta"):
        ea.analizar({"es": resp(), "en": otro}, {"es": busq(1, 1), "en": busq(1, 1)}, con(100), con(160))


def test_la_maquina_admite_solo_las_gpu_declaradas():
    import correr_espanol as ces
    from memoria_interna import reanudacion

    oficial = reanudacion.oficial(ces.RAIZ)
    plataforma, versiones = oficial
    for gpu in ("Tesla L4", "NVIDIA L4", "NVIDIA A100-SXM4-40GB", "NVIDIA RTX PRO 6000 Blackwell Server Edition"):
        assert ces.diferencias_de_maquina(oficial, plataforma | {"gpu": gpu}, versiones) == []
    for gpu in ("Tesla T4", None):
        assert ces.diferencias_de_maquina(oficial, plataforma | {"gpu": gpu}, versiones)
    assert ces.diferencias_de_maquina(oficial, plataforma | {"torch": "0"}, versiones)


def test_buscar_y_correr_de_punta_a_punta_con_modelos_diminutos(tmp_path, monkeypatch):
    """Recorre las dos órdenes que corren en la GPU. Solo se cambian los modelos, los pesos y los datos de la máquina."""
    g = torch.Generator().manual_seed(0)
    al_azar = lambda banco: banco.de_matriz(torch.rand(len(banco.preguntas), len(banco.textos), generator=g))  # noqa: E731
    vistos, correr = [], ce.correr
    monkeypatch.setattr(es, "SALIDA", tmp_path)
    monkeypatch.setenv("SELECTOR_TRABAJO", str(tmp_path))
    monkeypatch.setattr(es.c4, "cargar_codificador", lambda d, disp: (SimpleNamespace(brazo="brazo"), "preparar"))
    monkeypatch.setattr(es.se, "QwenEmbedding", lambda disp: "qwen")
    monkeypatch.setattr(cf, "buscar_d", lambda banco, brazo, preparar, pesos, sha: vistos.append((brazo, preparar, pesos.name, sha)) or al_azar(banco))
    monkeypatch.setattr(cf, "buscar_q", lambda banco, qwen: vistos.append(qwen) or al_azar(banco))
    monkeypatch.setattr(es.entorno, "fijar_hilos", lambda: None)
    monkeypatch.setattr(es.entorno, "comprobar_marcas", lambda: None)
    monkeypatch.setattr(es, "diferencias_de_maquina", lambda *a: [])
    monkeypatch.setattr(es.modelos, "cargar_real", lambda: (modelo_diminuto(torch.float32, ventana=2048), Toy()))
    monkeypatch.setattr(ce, "correr", lambda *a: correr(*a, limite=2))
    assert es.buscar() == 0 and vistos == [("brazo", "preparar", f"{cf.PESOS}.pt", cf.sha_elegido()), "qwen"]
    assert es.responder(5.0) == 0
    r = json.loads((tmp_path / "corrida.json").read_text())
    assert r["codigo"] == es.hash_del_codigo() and set(r["entrada"]["notas"]) == {cf.PESOS, cf.QWEN}
    assert all(len(c.ruta(tmp_path).read_text().splitlines()) == 2 for c in es.CORRIDAS)
