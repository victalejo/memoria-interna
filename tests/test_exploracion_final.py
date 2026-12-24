"""Examen final sobre el modelo diminuto. Las pruebas usan los pares del diagnóstico, nunca los 160 del examen."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_duelo as cd  # noqa: E402
import correr_envoltorio as ce  # noqa: E402
import correr_final as cf  # noqa: E402
import correr_pares as cp  # noqa: E402
import correr_selector as cs  # noqa: E402
import final_analisis as fa  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import plantillas  # noqa: E402
from memoria_interna.atencion import Filtro  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.toy import Toy, embeddings_falsos  # noqa: E402

P1, P2 = pe.PERSONAS
C = cp.Corrida
SIN_FIN = SimpleNamespace(agotado=lambda: False)


@pytest.fixture(scope="module")
def cj():
    return cf.CONJUNTOS["ensayo"].cargar()


@pytest.fixture(scope="module")
def diez():
    return {n: cd.notas_elegidas(ruta / f"{n}.jsonl") for n, ruta in cf.POSICIONES.items()}


@pytest.fixture(scope="module")
def ex(cj, diez):
    datos, reparto, _ = cj
    pl = next(p for p in plantillas.CANDIDATAS if p.nombre == "asistente-a")
    cod = SimpleNamespace(documentos=embeddings_falsos, consulta=embeddings_falsos)
    filtro = Filtro(k=4, umbral=None, puntaje="coseno", capas=frozenset({0, 1}))
    return cf.Final(modelo_diminuto(torch.float32, ventana=2048), Toy(), pl, datos, reparto, cod, 10, filtro, diez=diez)


def test_son_las_ocho_corridas_y_el_ensayo_pregunta_por_los_123(ex, cj):
    assert [c.tipo for c in cf.CORRIDAS[::2]] == ["B", "C", "E", "M", "P", "Q", "M-sin", "E0-1-justo"] and len(cf.CORRIDAS) == 16
    assert all(len(ex.items(c)) == 123 for c in cf.CORRIDAS)


def test_b_c_y_e_son_las_del_examen_congelado(ex):
    for t in ("B", "C", "E"):
        for p in pe.PERSONAS:
            for item in ex.items(C(t, p))[::60]:
                r, viejo = ex.responder(C(t, p), item), cp.Examen.responder(ex, C(t, p), item)
                assert r | {"latencia_ms": 0} == viejo | {"latencia_ms": 0}


def test_m_y_p_llevan_las_dos_de_d_q_las_de_qwen_y_m_sin_nunca_la_exacta(ex, diez):
    sin_ella = 0
    for p in pe.PERSONAS:
        for item in ex.items(C("M", p)):
            i = item.id_nota
            d, q = diez[cf.PESOS][p, i], diez[cf.QWEN][p, i]
            assert ex.notas(C("M", p), item) == ex.notas(C("P", p), item) == d[:2] and ex.notas(C("Q", p), item) == q[:2]
            sin = ex.notas(C("M-sin", p), item)
            assert len(sin) == 2 and i not in sin and sin == [n for n in d[:3] if n != i][:2]
            sin_ella += i in d[:2]
        item = ex.items(C("M", p))[0]
        for t in ("M", "M-sin", cf.JUSTO):
            brazo, rec, extra = ex.recursos(C(t, p), item)
            al, todo = rec.almacen, ex.recs[p].almacen
            sitio = {n.id: n for n in todo.notas}
            columnas = [j for n in extra["notas"] for j in range(sitio[n].inicio, sitio[n].fin)]
            assert brazo == "E0" and [n.id for n in al.notas] == extra["notas"] and ce._iguales(al, todo, slice(None), columnas)
            assert al.hueco == (al.total_tokens() if t == cf.JUSTO else ex.hueco_m)
    assert sin_ella > 0
    with pytest.raises(ValueError, match="desconocida"):
        ex.recursos(C("M-otro", P1), item)


def test_m_y_p_son_las_del_duelo(ex, cj, diez):
    datos, reparto, _ = cj
    duelo = cd.Duelo(ex.recs[P1].modelo, Toy(), ex.recs[P1].plantilla, datos, reparto, diez[cf.PESOS], ex.recs[P1].filtro)
    for item in ex.items(C("M", P2))[::40]:
        for t, viejo in (("M", "E0-2"), ("P", "P-2"), (cf.JUSTO, cf.JUSTO)):
            a, b = ex.responder(C(t, P2), item), duelo.responder(C(viejo, P2), item)
            assert a["logprobs"] == b["logprobs"] and a["notas"] == b["notas"] and a.get("hueco") == b.get("hueco")


def test_corre_se_reanuda_y_se_analiza(ex, cj, diez, tmp_path):
    pocos = SimpleNamespace(items=lambda c: ex.items(c)[:8], responder=ex.responder)
    quedan = iter([False] * 20)
    assert ce.correr(pocos, cf.CORRIDAS, tmp_path, lambda c: "h", SimpleNamespace(agotado=lambda: next(quedan, True))) == 128 - 20
    antes = (tmp_path / "B" / f"{P1}.jsonl").read_text()
    assert ce.correr(pocos, cf.CORRIDAS, tmp_path, lambda c: "h", SIN_FIN) == 0 and (tmp_path / "B" / f"{P1}.jsonl").read_text() == antes
    ids = sorted(i.id_nota for i in pocos.items(C("B", P1)))
    x = fa.cargar(tmp_path, ids, diez)
    r = fa.analizar(x, ids, diez, {i: k < 5 for k, i in enumerate(ids)})
    assert r["validez"][cf.JUSTO] == {"valor": 1.0, "pasa": True} and r["pares_n"] == 8 and r["comparten_palabras"] == 5
    md = fa.a_markdown(json.loads(json.dumps(r)), {"B": 0.9, "C": 0.5, "E": 0.1})
    assert "sin corregir" in md and "segunda vez" in md and "nan" not in md.lower().replace("ninguna", "")
    ruta = tmp_path / "Q" / f"{P2}.jsonl"
    regs = [json.loads(l) for l in ruta.read_text().splitlines()]
    ruta.write_text("".join(json.dumps(z | {"notas": z["notas"][::-1]}) + "\n" for z in regs))
    with pytest.raises(ValueError, match="en su orden"):
        fa.cargar(tmp_path, ids, diez)
    ruta.write_text("".join(json.dumps(z) + "\n" for z in regs[1:]))
    with pytest.raises(ValueError, match="no están"):
        fa.cargar(tmp_path, ids, diez)


def test_el_ensayo_compara_con_lo_guardado(tmp_path):
    for t, (carpeta, tipo) in cf.GUARDADAS.items():
        (tmp_path / t).mkdir()
        for p in pe.PERSONAS:
            (tmp_path / t / f"{p}.jsonl").write_text((carpeta / tipo / f"{p}.jsonl").read_text())
    (tmp_path / "posiciones").mkdir()
    for n, carpeta in cf.POSICIONES.items():
        (tmp_path / "posiciones" / f"{n}.jsonl").write_text((carpeta / f"{n}.jsonl").read_text())
    r = cf.comparar_ensayo(tmp_path)
    assert set(r) == {"B", "C", "E", "M", "P", cf.JUSTO, f"notas de {cf.PESOS}", f"notas de {cf.QWEN}"}
    assert all(x["pasa"] and x["iguales"] == x["preguntas"] for x in r.values()) and r["M"]["preguntas"] == 246 and r[f"notas de {cf.QWEN}"]["preguntas"] == 320
    ruta = tmp_path / "M" / f"{P1}.jsonl"
    regs = [json.loads(l) for l in ruta.read_text().splitlines()]
    for k, pasa in ((2, True), (3, False)):  # el 99 % de 246 admite 2 distintas
        ruta.write_text("".join(json.dumps(z | ({"elegido": (z["elegido"] + 1) % 4} if j < k else {})) + "\n" for j, z in enumerate(regs)))
        assert cf.comparar_ensayo(tmp_path)["M"]["pasa"] is pasa


def test_el_examen_no_se_abre_sin_ensayo_ni_se_repite(tmp_path):
    with pytest.raises(RuntimeError, match="no se abre"):
        cf.exigir_ensayo(tmp_path, "c", "vm")
    (tmp_path / "ensayo").mkdir()
    for malo in ({"pasa": False}, {"codigo": "otro"}, {"vm": "otra"}):
        (tmp_path / "ensayo" / "ensayo.json").write_text(json.dumps({"pasa": True, "codigo": "c", "vm": "vm"} | malo))
        with pytest.raises(RuntimeError, match="no se abre"):
            cf.exigir_ensayo(tmp_path, "c", "vm")
    (tmp_path / "ensayo" / "ensayo.json").write_text(json.dumps({"pasa": True, "codigo": "c", "vm": "vm"}))
    cf.exigir_ensayo(tmp_path, "c", "vm")
    assert cf.abrir(tmp_path, {"codigo": "c"}) is False and (tmp_path / "ABIERTO.json").exists()
    assert cf.abrir(tmp_path, {"codigo": "c"}) is True  # se reanuda
    with pytest.raises(RuntimeError, match="no se repite"):
        cf.abrir(tmp_path, {"codigo": "otro"})
    (tmp_path / "otra" / "M").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="sin ABIERTO"):
        cf.abrir(tmp_path / "otra", {"codigo": "c"})


def test_las_posiciones_no_se_repiten_y_qwen_no_se_centra(cj, tmp_path):
    veces = []
    for _ in range(2):
        cf.guardar_posiciones(tmp_path, "x", lambda: veces.append(1) or [{"persona": P1, "par": "a", "puesto": 1, "diez": ["a"]}])
    assert len(veces) == 1 and cd.notas_elegidas(tmp_path / "x.jsonl") == {(P1, "a"): ["a"]}
    datos, reparto, _ = cj
    banco = cs.Banco(datos, reparto)
    regs = cf.buscar_q(banco, SimpleNamespace(consulta=embeddings_falsos, documentos=embeddings_falsos))
    assert regs == banco.de_vectores(embeddings_falsos(banco.preguntas), embeddings_falsos(banco.textos)) and len(regs) == 320


def test_otros_pesos_se_rechazan(tmp_path):
    (tmp_path / "x.pt").write_bytes(b"otro")
    with pytest.raises(RuntimeError, match="SHA-256"):
        cf.buscar_d(None, None, None, tmp_path / "x.pt", cf.sha_elegido())


def test_lecturas_y_validez():
    n = 160
    ids = [f"i{k:03d}" for k in range(n)]
    diez = {s: {(p, i): [i, "a", "b"] if k < 80 else ["a", i, "b"] if k < 120 else ["a", "b", "c"] for k, i in enumerate(ids) for p in pe.PERSONAS} for s in (cf.PESOS, cf.QWEN)}

    def x(**aciertos):
        base = {"B": 150, "C": 80, "E": 20, "M": 96, "P": 97, "Q": 112, "M-sin": 24, cf.JUSTO: 150} | aciertos
        return {t: {"acierto": np.array([[k < v] * 2 for k in range(n)]), "elegido": np.array([[int(k < v)] * 2 for k in range(n)])} for t, v in base.items()}

    comparte = {i: k % 4 != 0 for k, i in enumerate(ids)}
    r = fa.analizar(x(), ids, diez, comparte)
    assert r["vale"] and {b: v["resultado"] for b, v in r["lecturas"].items()} == {"C": "gana", "Q": "pierde", "E": "gana", "P": "sin diferencia demostrada"}
    assert r["lecturas"]["C"]["pares"]["puntos"] == 10.0  # justo en el umbral
    assert fa.analizar(x(C=81), ids, diez, comparte)["lecturas"]["C"]["resultado"] == "sin diferencia demostrada"
    b = r["busqueda"][cf.PESOS]["todos"]
    assert b["trae"] == {"1": {"preguntas": 50.0, "pares": 50.0}, "2": {"preguntas": 75.0, "pares": 75.0}} and b["acierto"]["M"] == {"con": {"n": 240, "pct": 80.0}, "sin": {"n": 80, "pct": 0.0}}
    assert r["busqueda"][cf.QWEN]["con palabras compartidas"]["pares_n"] == 120
    for malo in ({"B": 111, cf.JUSTO: 111}, {"M-sin": 25}, {cf.JUSTO: 148}):
        assert not fa.analizar(x(**malo), ids, diez, comparte)["vale"]
    assert fa.analizar(x(B=112, **{cf.JUSTO: 113}), ids, diez, comparte)["vale"]
    assert "NO vale" in fa.a_markdown(json.loads(json.dumps(fa.analizar(x(**{"M-sin": 25}), ids, diez, comparte))), {})


def test_los_modelos_se_comprueban_por_su_huella(tmp_path, monkeypatch):
    import huggingface_hub

    (tmp_path / "w").write_bytes(b"pesos")
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda n, f, **_k: str(tmp_path / "w") if "Qwen" in n else None)
    r = cf.comprobar_modelos()
    assert sorted(set(r.values())) == ["es otro", "falta"] and len(r) == 4
