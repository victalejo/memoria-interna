"""Duelo entre prompt y memoria con las mismas notas (modelo diminuto): notas, orden, hueco, controles, lecturas y tiempos."""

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
import correr_lectura as cl  # noqa: E402
import correr_pares as cp  # noqa: E402
import duelo_analisis as da  # noqa: E402
import duelo_tiempos as dt  # noqa: E402
import lectura_preguntas as lp  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import brazos, plantillas  # noqa: E402
from memoria_interna.atencion import Filtro  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.toy import Toy  # noqa: E402

P1, P2 = pe.PERSONAS
C = cp.Corrida
PL = next(p for p in plantillas.CANDIDATAS if p.nombre == "asistente-a")


@pytest.fixture(scope="module")
def d():
    reparto = pe.leer(cl.SALIDA / "seleccion.json")
    filtro = Filtro(k=4, umbral=None, puntaje="coseno", capas=frozenset({0, 1}))
    return cd.Duelo(modelo_diminuto(torch.float32, ventana=2048), Toy(), PL, pe.leer(lp.CANDIDATAS), reparto, cd.notas_elegidas(), filtro)


def test_son_las_246_preguntas_y_las_notas_guardadas(d):
    diez = cd.notas_elegidas()
    for p in pe.PERSONAS:
        items = d.items(C("A", p))
        assert len(items) == 123 and {i.id_nota for i in items} == d.preguntas
        assert all(len(set(diez[p, i.id_nota])) == 10 and set(diez[p, i.id_nota]) <= set(d.recs[p].textos) for i in items)


def test_p_e_y_e0_reciben_las_mismas_notas_en_el_mismo_orden(d):
    for p in pe.PERSONAS:
        for item in d.items(C("P-3", p))[::25]:
            for k in cd.KS:
                esperadas = d.diez[p, item.id_nota][:k]
                brazo, rec, extra = d.recursos(C(f"P-{k}", p), item)
                ids = brazos.ids_prompt(brazo, item, rec)
                piezas = plantillas.piezas(Toy(), PL, item, [d.recs[p].textos[i] for i in esperadas])  # de la más a la menos puntuada
                assert torch.equal(ids, torch.cat([piezas.ids_pre, *piezas.ids_notas, piezas.ids_ask])) and extra["notas"] == esperadas
                for b in ("E", "E0"):
                    nombre, rec, extra = d.recursos(C(f"{b}-{k}", p), item)
                    assert nombre == b and [n.id for n in rec.almacen.notas] == esperadas == extra["notas"] and rec.almacen.hueco == d.hueco
                    largos = [n.fin - n.inicio for n in rec.almacen.notas]
                    assert largos == [len(x) for x in piezas.ids_notas] and sum(largos) == rec.almacen.total_tokens() == extra["tokens_memoria"]


def test_el_hueco_comun_es_el_mayor_con_tres_notas(d):
    largos = [len(plantillas.nota(d.recs[p].textos[n])) for p in pe.PERSONAS for i in d.preguntas for n in d.diez[p, i][:3]]
    assert d.hueco == max(largos)


def test_e0_con_una_nota_y_hueco_justo_es_b_y_p1_con_la_exacta_tambien(d):
    items = d.items(C("B", P1))
    b, justo, comun = (np.array([d.responder(C(t, P1), i)["logprobs"] for i in items[:6]]) for t in ("B", cd.JUSTO, "E0-3"))
    assert np.allclose(justo, b, atol=1e-4) and not np.allclose(comun, b, atol=1e-4)
    con_ella = [i for i in items if d.diez[P1, i.id_nota][0] == i.id_nota][:4]
    assert con_ella and all(d.responder(C("P-1", P1), i)["logprobs"] == d.responder(C("B", P1), i)["logprobs"] for i in con_ella)


def test_control_memorias_detecta_otro_orden_y_otro_hueco(d, monkeypatch):
    chico = SimpleNamespace(recs=d.recs, diez=d.diez, hueco=d.hueco, items=lambda c: d.items(c)[:3], recursos=d.recursos)
    assert cd.control_memorias(chico) == {"memorias": 2 * 3 * 7, "fallos": [], "pasa": True}
    original = cd.elegir
    monkeypatch.setattr(cd, "elegir", lambda al, ids, h: original(al, list(ids)[::-1], h))
    assert all(" E-1 " not in f and " E0-1 " not in f and cd.JUSTO not in f for f in cd.control_memorias(chico)["fallos"]) and len(cd.control_memorias(chico)["fallos"]) == 2 * 3 * 4
    monkeypatch.setattr(cd, "elegir", lambda al, ids, h: original(al, ids, h + 1))
    assert len(cd.control_memorias(chico)["fallos"]) == 2 * 3 * 6


def test_corren_todas_y_se_analizan(d, tmp_path):
    pocos = SimpleNamespace(items=lambda c: d.items(c)[:12], responder=d.responder, recs=d.recs, diez=d.diez, hueco=d.hueco, recursos=d.recursos)
    viejo, nuevo = tmp_path / "viejo", tmp_path / "nuevo"
    sin_fin = SimpleNamespace(agotado=lambda: False)
    assert ce.correr(pocos, cp._cada("A", "B", cd.JUSTO), viejo, lambda c: "h", sin_fin) == 0
    assert ce.correr(pocos, cd.CONTROLES + cd.EXAMEN, nuevo, lambda c: "h", sin_fin) == 0
    assert {c.tipo for c in cd.CONTROLES + cd.EXAMEN} == set(da.TIPOS) and len(cd.CONTROLES + cd.EXAMEN) == 2 * len(da.TIPOS)
    r = cd.controles(pocos, nuevo, viejo)
    assert all(x["pasa"] for x in r.values()) and r["P-1 contra B"]["preguntas"] == sum(d.diez[p, i.id_nota][0] == i.id_nota for p in pe.PERSONAS for i in d.items(C("A", p))[:12])
    reg = cp.leer(C("E-2", P1), nuevo)[0]
    assert len(reg["logprobs"]) == 4 and len(reg["notas"]) == 2 and "elegido" in reg
    ids = sorted(i.id_nota for i in d.items(C("A", P1))[:12])
    x = da.cargar(nuevo, ids, d.diez)
    a = da.analizar(x, ids, d.diez, np.arange(12) % 2 == 0)
    a |= {"controles": r}
    assert "## Lecturas declaradas (seis" in da.a_markdown(json.loads(json.dumps(a))) and len(a["lecturas"]) == 6
    ruta = C("E0-3", P2).ruta(nuevo)
    regs = [json.loads(l) for l in ruta.read_text().splitlines()]
    regs[0]["notas"] = regs[0]["notas"][::-1]
    ruta.write_text("".join(json.dumps(r) + "\n" for r in regs))
    with pytest.raises(ValueError, match="en su orden"):
        da.cargar(nuevo, ids, d.diez)


@pytest.mark.parametrize("ic, esperada", [((-9, 9), ["empata"]), ((-10, 10), ["empata"]), ((-8, -1), ["empata", "pierde"]), ((1, 5), ["empata", "gana"]), ((-20, -2), ["pierde"]),
                                          ((3, 14), ["gana"]), ((-11, 4), ["no demostrado"]), ((0, 12), ["no demostrado"])])
def test_lecturas(ic, esperada):
    assert da.lectura({"ic": ic}) == esperada


def test_configuracion_elegida_y_desempates():
    def x(**filas):
        return {t.replace("_", "-"): {"acierto": np.array(v, dtype=bool)} for t, v in filas.items()}

    dos, una, media = [[1, 1], [1, 1]], [[1, 1], [0, 0]], [[1, 1], [1, 0]]
    assert da.mejor(x(E_1=una, E0_3=dos), ["E-1", "E0-3"]) == "E0-3"
    assert da.mejor(x(E_1=una, E_2=media), ["E-1", "E-2"]) == "E-2"  # empatan en pares: decide el acierto por pregunta
    assert da.mejor(x(E_3=dos, E_2=dos), ["E-3", "E-2"]) == "E-2" and da.mejor(x(E_2=dos, E0_2=dos), ["E-2", "E0-2"]) == "E0-2"


def test_tiempos_con_el_modelo_diminuto():
    from tests.toy import item_t1, unidades

    m = modelo_diminuto(torch.float32, ventana=2048, dispositivo="cpu")
    ids, n = dt.nota_inventada(Toy(), 60, 0)
    assert len(ids) == n >= 60 and not torch.equal(ids, dt.nota_inventada(Toy(), 60, 1)[0][: len(ids)])
    item = item_t1(unidades(1)[0])
    r = dt.medir(m, Toy(), PL, item, largos=(60, 120), ks=(1, 3), repeticiones=2, calentamiento=1)
    assert [(f["largo"], f["k"]) for f in r["primer_token"]] == [(60, 1), (60, 3), (120, 1), (120, 3)]
    for f in r["primer_token"]:
        assert f["memoria_gpu"]["resultado"] == f["memoria_ram"]["resultado"]
        if f["k"] == 1:  # una nota con su hueco: el mismo cálculo que el prompt
            assert f["memoria_gpu"]["resultado"] == f["prompt"]["resultado"]
    g = r["guardar"][0]
    assert g["mb"] == pytest.approx(g["tokens"] * 4 * 2 * 2 * 16 * 4 / 1e6)  # capas · K y V · cabezas_kv · dim · 4 bytes
    t = {**r, "plataforma": {"gpu": "x"}}
    assert "Ahorra más del 20 %" in "\n".join(da.tiempos_md(t, {"buscar": g, "notas": 200}))
