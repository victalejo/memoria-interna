"""Diagnóstico de lectura: preguntas nuevas, sorteo, memorias reducidas (modelo diminuto), controles y lecturas."""

import copy
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_envoltorio as ce  # noqa: E402
import correr_lectura as cl  # noqa: E402
import correr_pares as cp  # noqa: E402
import lectura_analisis as la  # noqa: E402
import lectura_preguntas as lp  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import plantillas  # noqa: E402
from memoria_interna.atencion import Filtro  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.toy import Toy, embeddings_falsos  # noqa: E402

P1, P2 = pe.PERSONAS
SIN_FIN = SimpleNamespace(agotado=lambda: False)
C = cp.Corrida


@pytest.fixture(scope="module")
def datos():
    return pe.leer(lp.CANDIDATAS)


@pytest.fixture(scope="module")
def anteriores():
    return pe.leer(pe.CANDIDATAS)


@pytest.fixture(scope="module")
def ex(datos):
    sorteados = lp.sortear([p["id"] for p in datos["pares"]])
    reparto = {"preguntas": sorteados[:120], **pe.repartir(datos, sorteados)}
    pl = next(p for p in plantillas.CANDIDATAS if p.nombre == "asistente-a")
    cod = SimpleNamespace(documentos=embeddings_falsos, consulta=embeddings_falsos)
    filtro = Filtro(k=4, umbral=None, puntaje="coseno", capas=frozenset({0, 1}))
    # ventana mayor que cualquier prompt de B, como los 4.096 tokens de Gemma: si no, B no ve su nota en las capas locales
    return cl.Lectura(modelo_diminuto(torch.float32, ventana=1024), Toy(), pl, datos, reparto, cod, 10, filtro)


# --- preguntas ---


def test_las_candidatas_pasan_y_no_repiten_las_anteriores(datos, anteriores):
    r = lp.comprobar(datos, anteriores)
    assert r["por_par"] == {} and r["generales"] == [] and r["pares"] == 180 and r["sin_palabras_comunes"] >= 90
    assert len(anteriores["pares"]) == 260


def test_se_detectan_repeticiones(datos, anteriores):
    malos = copy.deepcopy(datos)
    a, b = malos["pares"][0], malos["pares"][1]
    a["pregunta"], b["nota_x"] = anteriores["pares"][3]["pregunta"].upper(), anteriores["pares"][5]["nota_y"]
    malos["pares"][2]["tema"] = anteriores["pares"][0]["tema"]
    fallos = " ".join(lp.repeticiones(malos, anteriores)["fallos"])
    assert "pregunta repetida" in fallos and "nota repetida" in fallos and "nota parecida" in fallos and "temas ya usados" in fallos
    malos["relleno"] = malos["relleno"][:-1]
    assert "el relleno no es el mismo del examen" in lp.repeticiones(malos, anteriores)["fallos"]


def test_menos_de_la_mitad_sin_palabras_comunes_es_fallo(datos, anteriores, monkeypatch):
    monkeypatch.setattr(lp, "comparte", lambda p: p["id"] > "lec089")
    assert any("hace falta la mitad" in f for f in lp.comprobar(datos, anteriores)["generales"])


def test_la_copia_ciega_y_su_clave(datos):
    entradas, clave = pe.copia_ciega(datos)
    assert pe.leer(lp.CIEGAS) == json.loads(pe.volcar(entradas)) and pe.leer(lp.CLAVE) == json.loads(pe.volcar(clave))
    assert len(entradas) == 360 and "correcta" not in lp.CIEGAS.read_text() and "lec0" not in lp.CIEGAS.read_text()


# --- sorteo y selección ---


def test_el_sorteo_es_fijo_y_no_mira_a_b(datos):
    ids = [p["id"] for p in datos["pares"]]
    s = lp.sortear(ids)
    assert len(s) == 160 == len(set(s)) and s == lp.sortear(ids[::-1])
    with pytest.raises(ValueError, match="aprobados"):
        lp.sortear(ids[:159])


def test_preguntas_exige_las_dos_mitades_y_cien_pares():
    ids = [f"p{i:03d}" for i in range(160)]
    ac = {(i, m): not (k >= 100 and m == "y") for k, i in enumerate(ids) for m in pe.MITADES}
    assert lp.preguntas(ids, ac) == ids[:100]
    ac[ids[0], "x"] = False
    assert lp.preguntas(ids, ac) is None
    del ac[ids[0], "x"]
    with pytest.raises(ValueError, match="faltan"):
        lp.preguntas(ids, ac)


def test_cerrar_la_seleccion(datos, tmp_path):
    ids, huellas = lp.sortear([p["id"] for p in datos["pares"]]), {"candidatas.json": "a"}

    def escribir(malos):
        for c in cp.SELECCION:
            c.ruta(tmp_path).parent.mkdir(parents=True, exist_ok=True)
            c.ruta(tmp_path).write_text("".join(json.dumps({"par": i, "acierto": i not in malos}) + "\n" for i in ids))

    escribir(ids[:61])
    assert not cl.cerrar_seleccion(datos, ids, 180, tmp_path, huellas) and not (tmp_path / "seleccion.json").exists()
    escribir(ids[:60])
    assert cl.cerrar_seleccion(datos, ids, 180, tmp_path, huellas)
    r, _ = cp.cargar_seleccion(tmp_path, huellas)
    assert r["preguntas"] == ids[60:] and {s["id"] for s in r["pares"]} == set(ids)


def test_sin_revision_no_corre_nada(monkeypatch, tmp_path):
    monkeypatch.setattr(lp, "RECHAZADOS", tmp_path / "rechazados.json")
    with pytest.raises(RuntimeError, match="revisión"):
        cl.huellas_de_entrada()


# --- memorias ---


def test_cada_corrida_usa_sus_notas_y_el_mismo_hueco(ex):
    assert cl.control_memorias(ex) == {"fallos": [], "pasa": True}
    for a, b in list(zip(ex.items(C("E-1", P1)), ex.items(C("E-1", P2))))[::40]:
        vistas = {}
        for p, item in ((P1, a), (P2, b)):
            for c in cl.CONTROLES + cl.EXAMEN:
                if c.persona == p and c.tipo.startswith("E"):
                    brazo, rec, extra = ex.recursos(c, item)
                    hueco = rec.almacen.total_tokens() if c.tipo == cl.JUSTO else ex.hueco
                    assert brazo == c.tipo.split("-")[0] and rec.almacen.hueco == hueco == extra["hueco"] and rec.filtro is ex.recs[p].filtro
                    vistas[p, c.tipo] = {n.id for n in rec.almacen.notas}
                    assert extra["n_notas"] == len(vistas[p, c.tipo])
            assert vistas[p, "E-1"] == vistas[p, "E0-1"] == vistas[p, cl.JUSTO] == {item.id_nota} and len(vistas[p, "E-200"]) == 200
            assert vistas[p, "E-1"] < vistas[p, "E-10-azar"] < vistas[p, "E-50-azar"] < vistas[p, "E-200"]
            assert vistas[p, "E-10-C"] == vistas[p, "E0-10-C"] == set(ex.responder(C("C", p), item)["recuperadas"])
        assert all(vistas[P1, t] == vistas[P2, t] for t in ("E-10-azar", "E-50-azar"))


def test_solo_se_pregunta_por_los_pares_elegidos(ex):
    for p in pe.PERSONAS:
        assert {i.id_nota for i in ex.items(C("A", p))} == ex.preguntas and len(ex.recs[p].textos) == 200


def test_e0_1_justo_es_b_y_con_el_hueco_comun_no(ex):
    items = ex.items(C(cl.JUSTO, P1))[:6]
    b, justo, comun = (np.array([ex.responder(C(t, P1), i)["logprobs"] for i in items]) for t in ("B", cl.JUSTO, "E0-1"))
    assert np.allclose(justo, b, atol=1e-4) and not np.allclose(comun, b, atol=1e-4)


def test_control_memorias_detecta_un_hueco_cambiado(ex, monkeypatch):
    original = cl.Lectura.recursos

    def con_otro_hueco(tipo, hueco):
        def recursos(self, c, item):
            brazo, rec, extra = original(self, c, item)
            return brazo, replace(rec, almacen=replace(rec.almacen, hueco=hueco)) if c.tipo == tipo else rec, extra
        return recursos

    for tipo, hueco in (("E-10-azar", 7), ("E0-1", 7), (cl.JUSTO, ex.hueco + 1)):
        monkeypatch.setattr(cl.Lectura, "recursos", con_otro_hueco(tipo, hueco))
        fallos = cl.control_memorias(ex)["fallos"]
        assert fallos and all(f" {tipo} " in f for f in fallos)


def test_corren_todas_y_se_analizan(ex, datos, tmp_path):
    pocos = SimpleNamespace(items=lambda c: ex.items(c)[:4], responder=ex.responder)
    assert ce.correr(pocos, cl.CONTROLES + cl.EXAMEN, tmp_path, lambda c: "h", SIN_FIN) == 0
    ids = [i.id_nota for i in ex.items(C("A", P1))[:4]]
    (tmp_path / "seleccion.json").write_text(json.dumps({"preguntas": ids}))
    r = cl.control_a({p: cp.leer(C("A", p), tmp_path) for p in pe.PERSONAS})
    assert r == {"pares": 4, "pares_exactos": 0, "respuestas_distintas": 0, "pasa": True}
    vistos, x = la.cargar(tmp_path)
    assert vistos == sorted(ids) and set(x) == set(la.TIPOS) and x["C"]["trae_la_nota"].shape == (4, 2)
    assert "## Lecturas declaradas" in la.a_markdown(la.analizar(x, np.array([True, False, True, False])))
    ruta = C("E0-10-C", P1).ruta(tmp_path)
    regs = [json.loads(l) for l in ruta.read_text().splitlines()]
    regs[0]["notas"] = regs[0]["notas"][::-1]
    ruta.write_text("".join(json.dumps(r) + "\n" for r in regs))
    with pytest.raises(ValueError, match="notas que trajo C"):
        la.cargar(tmp_path)


# --- controles y lecturas ---


def test_control_justo_exige_el_99_por_ciento():
    regs = lambda cambian: [{"item_id": str(i), "elegido": int(i < cambian), "logprobs": [0.0]} for i in range(300)]  # noqa: E731
    assert cl.control_justo(regs(3), regs(0))["pasa"] and not cl.control_justo(regs(4), regs(0))["pasa"]
    with pytest.raises(ValueError, match="mismas preguntas"):
        cl.control_justo(regs(0)[1:], regs(0))


def test_control_a_falla_con_un_par_exacto():
    reg = lambda i, ok: {"par": f"p{i}", "elegido": 0, "acierto": ok}  # noqa: E731
    r = cl.control_a({P1: [reg(0, True), reg(1, True)], P2: [reg(0, False), reg(1, True)]})
    assert not r["pasa"] and r["pares_exactos"] == 1


def _x(n=120, **exactos):
    out = {}
    for t in la.TIPOS:
        k = exactos.get(t.replace("-", "_"), 0)
        out[t] = {"acierto": np.array([[True, i < k] for i in range(n)]), "elegido": np.array([[0, int(i < k)] for i in range(n)]),
                  "logprobs": np.zeros((n, 2, 4))}
    out["C"]["trae_la_nota"] = np.array([[i < 60, i < 60] for i in range(n)])
    return out


def test_lecturas_declaradas():
    x = _x(B=100, E0_1_justo=100, E0_1=100, E_1=88, E_200=20, E_10_C=31, C=60, E0_10_C=50, E_10_azar=60, E_50_azar=40)
    comparte = np.arange(120) >= 60
    r = la.analizar(x, comparte)
    lect = r["todos"]["lecturas"]
    assert [round(d["puntos"], 1) for d in lect.values()] == [10.0, 56.7, 9.2, 24.2]
    assert [d["si"] for d in lect.values()] == [True, True, False, True]
    assert r["control"][cl.JUSTO]["pasa"] and r["control"]["A"]["pasa"] and r["todos"]["c_trae_la_nota"] == 50
    sin, con = (r["grupos"][g] for g in la.GRUPOS)
    assert (sin["pares_n"], con["pares_n"]) == (60, 60) and sin["pares"]["C"][0] == 1 and con["pares"]["C"][0] == 0
    md = la.a_markdown(r)
    assert "FALLA" not in md and md.count("no demostrado") == 1


def test_el_hueco_comun_ya_no_para_y_su_coste_se_reporta():
    x = _x(B=100, E0_1_justo=100, E0_1=70)
    x[cl.JUSTO]["logprobs"][3, 1, 2] = 0.25
    r = la.analizar(x, np.zeros(120, dtype=bool))
    assert r["control"][cl.JUSTO] == {"misma_opcion": 100.0, "dif_max": 0.25, "pasa": True}
    assert r["todos"]["desplazamiento"]["puntos"] == 25 and "B − E0-1: +25.0" in la.a_markdown(r)


def test_solo_los_pares_en_que_c_trae_la_nota_en_las_dos_mitades():
    x = _x(C=30, E_10_C=15, E0_10_C=60)
    x["C"]["trae_la_nota"] = np.array([[i < 90, i < 60] for i in range(120)])
    r = la.analizar(x, np.zeros(120, dtype=bool))
    assert r["con_la_nota"]["pares_n"] == 60 and {t: v[0] for t, v in r["con_la_nota"]["pares"].items()} == {"C": 0.5, "E-10-C": 0.25, "E0-10-C": 1}
    assert "en las dos mitades: 60" in la.a_markdown(r)
    x["C"]["trae_la_nota"][:] = False
    assert la.con_la_nota(x) == {"pares_n": 0, "pares": {}} and "en las dos mitades: 0" in la.a_markdown(la.analizar(x, np.zeros(120, dtype=bool)))


def test_los_rechazos_de_la_revision(datos):
    fuera = pe.leer(lp.RECHAZADOS)["rechazados"]
    aprobados = cl.aprobados_de(datos)
    assert len(set(fuera)) == 13 and len(aprobados) == 167 and not set(fuera) & set(aprobados) and not set(fuera) & set(lp.sortear(aprobados))


def test_un_control_que_falla_anula_las_lecturas():
    md = la.a_markdown(la.analizar(_x(A=1, B=100, E0_1_justo=90), np.zeros(120, dtype=bool)))
    assert "FALLA EL CONTROL en A, E0-1-justo" in md and "Ninguno." in md


# --- lanzadores ---


def test_los_lanzadores_cambian_solo_con_el_diagnostico():
    guiones = {f: (RAIZ / "scripts/exploracion" / f).read_text() for f in ("hf_pares.sh", "hf_trabajo.sh", "cadena_pares.sh", "hf_lectura.sh")}
    for f in ("hf_pares.sh", "hf_trabajo.sh", "cadena_pares.sh"):
        assert "${EXP_SALIDA:-resultados/exploracion-examen-pares}" in guiones[f]
    assert str(cl.SALIDA.relative_to(RAIZ)) in guiones["hf_lectura.sh"] and cl.PRUEBAS in guiones["hf_lectura.sh"]
    for f in guiones:
        subprocess.run(["bash", "-n", RAIZ / "scripts/exploracion" / f], check=True)
