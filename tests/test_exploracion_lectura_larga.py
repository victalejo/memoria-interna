"""Lectura de notas largas con el modelo diminuto: notas de un tema, corridas, control y lecturas."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_exploracion_duelo_largo import SIN_FIN, d  # noqa: F401  (el contexto diminuto; también añade la ruta)

import correr_duelo_largo as cdl  # noqa: E402
import correr_lectura_larga as cll  # noqa: E402
import duelo_largo_datos as dl  # noqa: E402
import lectura_larga_analisis as la  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import limites  # noqa: E402


def test_las_notas_guardadas_pasan_y_los_fallos_se_ven():
    datos, reparto, _ = dl.entradas()
    notas = cll.leer_notas()
    assert cll.fallos(notas, datos, reparto["preguntas"], lambda t: 200) == [] and len(notas) == 60
    notas["lec001"]["x"][0] = "I love my gold wallet."
    notas["lec002"]["y"].pop()
    f = cll.fallos(notas, datos, reparto["preguntas"], lambda t: 200)
    assert len(f) == 2 and "comparte con las opciones" in f[0] and "9 frases" in f[1]
    assert len(cll.fallos(cll.leer_notas(), datos, reparto["preguntas"], lambda t: 300)) == 120


def test_la_frase_original_va_tal_cual_y_en_el_mismo_sitio(d):  # noqa: F811
    notas = cll.leer_notas()
    c = cll.Lectura(d, "tema", notas)
    assert len({n["sitio"] for n in notas.values()}) > 5
    for i, n in notas.items():
        for p in pe.PERSONAS:
            clave, con, sin = d.originales[p][i], c.texto(p, i, True), c.texto(p, i, False)
            assert clave in con and clave not in sin and con.replace(clave, "").split() == sin.split()
            m = next(m for m in pe.MITADES if c.pares[i][f"nota_{m}"] == clave)
            assert con.startswith(" ".join([*n[m][: n["sitio"]], clave]))
    assert "Mr." in " ".join(notas["lec167"]["y"]) and "<>" not in str(notas)


def test_las_mezcladas_son_las_del_duelo_largo(d):  # noqa: F811
    for g in ("corta", "200", "1000"):
        c = cll.Lectura(d, g, cll.leer_notas())
        assert len(c.items(pe.PERSONAS[0])) == 123 and all(c.texto(p, i, True) == d.nota(g, p, i, 0)[1] for p in pe.PERSONAS for i in d.claves)
    assert len(cll.Lectura(d, "tema", cll.leer_notas()).items(pe.PERSONAS[0])) == 60


def test_corren_el_control_pasa_y_se_analiza(d, tmp_path):  # noqa: F811
    notas, ids, tema = cll.leer_notas(), sorted(d.claves), cll.elegidos(d.claves)
    chicos = [*tema[:3], *[i for i in ids if i not in tema][:3]]
    for plan in (*cll.PLANES.values(), cll.CONTROL_9B, {g: (f"{g}/B", f"{g}/R") for g in ("200", "1000")}):
        for g, tipos in plan.items():
            if g == "1000":  # con el diminuto basta el de 200
                continue
            c = cll.Lectura(d, g, notas)
            pocos = SimpleNamespace(items=lambda p, c=c: [i for i in c.items(p) if i.id_nota in chicos], responder=c.responder)
            assert cdl.correr(pocos, {g: tipos}, tmp_path, lambda c: "h", SIN_FIN) == 0
    for a, b in (("9b/200/R", "9b/1000/R"), ("9b/200/B", "9b/1000/B"), ("200/B", "corta/B"), ("200/B", "1000/B"), ("200/R", "corta/R"), ("200/R", "1000/R")):
        (tmp_path / b).mkdir(parents=True, exist_ok=True)
        for p in pe.PERSONAS:
            (tmp_path / b / f"{p}.jsonl").write_text((tmp_path / a / f"{p}.jsonl").read_text())
    assert all(x["pasa"] and x["pares"] == 6 for x in cll.control_9b(tmp_path).values())
    r = la.analizar(la.cargar(tmp_path, tmp_path, sorted(chicos), sorted(chicos[:3])), sorted(chicos), sorted(chicos[:3]))
    assert r["los 60 pares"]["pares_n"] == 3 and len(r["los 60 pares"]["diferencias"]) == 7 and len(r["los 123 pares"]["diferencias"]) == 3
    assert "Lecturas declaradas" in la.a_markdown(json.loads(json.dumps(r)))


def test_lecturas_en_el_borde(monkeypatch):
    ids = [f"p{i}" for i in range(10)]
    x = {t: {"acierto": np.ones((5 if "/tema/" in t else 10, 2), dtype=bool)} for t in (*la.NUEVAS, *la.VIEJAS)}
    x["9b/200/B"]["acierto"][:2, 0] = False  # 80 %
    x["2b/tema/B"]["acierto"][:2, 1] = False  # 60 %
    assert [v["se_cumple"] for v in la.analizar(x, ids, ids[:5])["lecturas"].values()] == [True, False]


def test_la_tanda_cabe_y_la_revision_esta_fijada():
    assert not limites.Reloj(cdl.MINUTOS).agotado() and all(len(rev) == 40 for _, rev, _ in cll.MODELOS.values())


@pytest.mark.parametrize("orden", ["2b", "9b"])
def test_cada_corrida_lleva_su_modelo(orden):
    assert all(t.startswith(f"{orden}/{g}/") for g, ts in cll.PLANES[orden].items() for t in ts)
