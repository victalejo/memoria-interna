"""Duelo con notas largas (modelo diminuto): mismas notas y orden, mismo relleno en las dos mitades, compresión, controles y tiempos."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_duelo_largo as cdl  # noqa: E402
import duelo_compresion as dc  # noqa: E402
import duelo_largo_analisis as da  # noqa: E402
import duelo_largo_datos as dl  # noqa: E402
import duelo_largo_tiempos as dt  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import brazos, limites, plantillas  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.toy import Toy  # noqa: E402

P1, P2 = pe.PERSONAS
PL = next(p for p in plantillas.CANDIDATAS if p.nombre == "asistente-a")
SIN_FIN = SimpleNamespace(agotado=lambda: False)


class PorPalabras(Toy):
    """Un id por palabra: con el juguete de caracteres, las notas largas no caben en el modelo diminuto."""

    def __call__(self, texto, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [2 + sum(map(ord, p)) % 120 for p in texto.replace("\n", " \n ").split(" ") if p]}


@pytest.fixture(scope="module")
def d():
    datos, reparto, diez = dl.entradas()
    m = modelo_diminuto(torch.float32, ventana=4096)
    m.config.max_position_embeddings = 8192
    return cdl.DueloLargo(m, PorPalabras(), PL, datos, reparto, diez, pe.leer(dl.PLAN), dl.banco())


def test_el_banco_y_el_plan_guardados_pasan_y_los_fallos_se_ven():
    (datos, reparto, _), frases, plan = dl.entradas(), dl.banco(), pe.leer(dl.PLAN)
    notas = [n for p in datos["pares"] for n in (p["nota_x"], p["nota_y"])]
    assert dl.fallos_del_banco(frases, notas) == [] and dl.fallos_del_plan(plan, datos, reparto, frases) == []
    assert len(dl.fallos_del_banco([*frases[:-2], frases[0], "The bridge was closed."], notas)) == 2
    assert dl.fallos_del_banco([*frases[:-1], notas[0]], notas)
    n = plan["notas"]["lec001"]["200"]
    n[1]["frases"][0] = n[0]["frases"][0]
    assert dl.fallos_del_plan(plan, datos, reparto, frases) == ["lec001 200: frases repetidas entre notas, vetadas o sitio imposible"]


def test_puestos_por_igual_y_el_orden():
    p = dl.puestos([f"p{i}" for i in range(123)])
    assert np.bincount(list(p["2"].values())).tolist() == [62, 61] and np.bincount(list(p["3"].values())).tolist() == [41, 41, 41]
    assert [dl.en_orden("xab", 3, s) for s in range(3)] == [list("xab"), list("axb"), list("abx")] and dl.en_orden("xab", 2, 1) == ["a", "x"]


def test_las_dos_mitades_solo_cambian_en_la_frase_clave(d):
    for i in sorted(d.claves):
        for g in map(str, dl.LARGOS):
            for papel in range(dl.PAPELES):
                (a, ta), (b, tb) = (d.nota(g, p, i, papel) for p in pe.PERSONAS)
                ca, cb = d.originales[P1][a], d.originales[P2][b]
                assert ca in ta and cb in tb and ta.replace(ca, "·", 1) == tb.replace(cb, "·", 1)
        assert d.nota("200", P1, i, 0)[0] == d.nota("200", P2, i, 0)[0] == i and d.nota("200", P1, i, 0)[1] != d.nota("200", P2, i, 0)[1]


def test_p_y_las_memorias_reciben_las_mismas_notas_en_el_mismo_orden(d):
    for p in pe.PERSONAS:
        for item in d.items(p)[::40]:
            for g in ("corta", "200"):
                kv = {}
                for k in cdl.KS:
                    papeles = d.orden(item.id_nota, k)
                    notas = [d.nota(g, p, item.id_nota, x) for x in papeles]
                    assert papeles.index(0) == d.plan["puestos"][str(k)][item.id_nota] and sorted(papeles) == list(range(k))
                    brazo, rec, extra = d.recursos(f"{g}/P-{k}", p, item, kv)
                    piezas = plantillas.piezas(PorPalabras(), PL, item, [t for _, t in notas])
                    assert torch.equal(brazos.ids_prompt(brazo, item, rec), torch.cat([piezas.ids_pre, *piezas.ids_notas, piezas.ids_ask]))
                    for b in cdl.BITS:
                        nombre, rec, otra = d.recursos(f"{g}/{b}-{k}", p, item, kv)
                        assert nombre == "E0" and [n.id for n in rec.almacen.notas] == [n for n, _ in notas] == otra["notas"] == extra["notas"]
                        assert [n.fin - n.inicio for n in rec.almacen.notas] == [len(x) for x in piezas.ids_notas] and rec.almacen.hueco == max(map(len, piezas.ids_notas))


def test_ida_y_vuelta_de_16_y_8_bits():
    g = torch.Generator().manual_seed(0)
    kv = tuple(tuple(torch.randn(2, 5, 16, generator=g) * 10 ** (c - 1) for c in range(3)) for _ in range(2))
    kv[0][0][0, 0] = 0  # un token todo ceros no divide por cero
    for bits, tope in ((32, 0), (16, 2**-8), (8, 0.5 / 127 + 1e-6)):
        guardado = dc.comprimir(kv, bits)
        vuelta = dc.descomprimir(dc.en_ram(guardado), "cpu")
        for a, b in zip((*kv[0], *kv[1]), (*vuelta[0], *vuelta[1]), strict=True):
            limite = a.abs() if bits == 16 else a.abs().amax(-1, keepdim=True)
            assert b.dtype == torch.float32 and ((a - b).abs() <= limite * tope).all()
    n = 2 * 3 * 2 * 5  # K y V · capas · cabezas · tokens
    assert [dc.bytes_de(dc.comprimir(kv, b)) for b in dc.FORMATOS] == [n * 16 * 4, n * 16 * 2, n * (16 + 4)]
    with pytest.raises(ValueError, match="formato"):
        dc.comprimir(kv, 4)


def test_corren_todas_pasan_los_controles_y_se_analizan(d, tmp_path):
    n = 6
    plan = {g: t for g, t in cdl.CONTROLES.items() if g != "1000"}, {g: t for g, t in cdl.EXAMEN.items() if g != "1000"}
    for p in (*plan, plan[1]):  # la segunda vez no repite nada
        assert cdl.correr(d, p, tmp_path, lambda c: "h", SIN_FIN, limite=n) == 0
    for ts in (t for p in plan for t in p.values()):
        assert all(len((tmp_path / t / f"{p}.jsonl").read_text().splitlines()) == n for t in ts for p in pe.PERSONAS)
    for t in ("B", cdl.JUSTO, "R", *(f"{b}-{k}" for k in cdl.KS for b in ("P", *cdl.BITS))):  # el tercer largo, copiado del de 200
        for p in pe.PERSONAS:
            ruta = tmp_path / "1000" / t / f"{p}.jsonl"
            ruta.parent.mkdir(parents=True, exist_ok=True)
            ruta.write_text((tmp_path / "200" / t / f"{p}.jsonl").read_text())
    r = cdl.controles(tmp_path)
    assert all(x["pasa"] for x in r.values()) and all(r[f"{g}: E0-1-justo contra B"]["dif_max"] < 1e-3 for g in cdl.LARGOS)
    reg = json.loads((tmp_path / "200/E0-8-3" / f"{P1}.jsonl").read_text().splitlines()[0])
    assert len(reg["notas"]) == 3 and len(reg["logprobs"]) == 4 and reg["notas"][reg["puesto"]] == reg["par"] and {"sitio", "tercio", "hueco", "elegido"} <= set(reg)
    ids = sorted(i.id_nota for i in d.items(P1)[:n])
    x = da.cargar(tmp_path, ids)
    da.comprobar_notas(x)
    x |= {f"anterior/{b}-{k}": x[f"corta/{b}-{k}"] for b in ("P", "E0") for k in cdl.KS}
    a = json.loads(json.dumps(da.analizar(x, ids, d.plan) | {"controles": r}))
    assert len(a["lecturas_prompt"]) == 6 and len(a["lecturas_compresion"]) == 12 and "Compresión contra E0 (doce" in da.a_markdown(a)
    x["200/E0-8-3"]["notas"][0][0] = x["200/E0-8-3"]["notas"][0][0][::-1]
    with pytest.raises(ValueError, match="mismo orden"):
        da.comprobar_notas(x)


def test_la_tanda_cabe_en_el_tope_del_proyecto():
    assert not limites.Reloj(cdl.MINUTOS).agotado()


def test_el_orden_inverso_pone_la_mejor_junto_a_la_pregunta(d):
    item = d.items(P1)[0]
    brazo, rec, extra = d.recursos("orden/P-3", P1, item, {})
    esperadas = d.diez[P1, item.id_nota][:3][::-1]
    piezas = plantillas.piezas(PorPalabras(), PL, item, [d.originales[P1][n] for n in esperadas])
    assert extra["notas"] == esperadas and torch.equal(brazos.ids_prompt(brazo, item, rec), torch.cat([piezas.ids_pre, *piezas.ids_notas, piezas.ids_ask]))


def test_control_de_memorias_detecta_otro_orden_y_otras_kv(d, monkeypatch):
    r = cdl.control_memorias(d, limite=2, muestra=1)
    assert r == {"memorias": 3 * 2 * 2 * 2, "con_kv_repetidas": 6, "fallos": [], "pasa": True}
    original = dc.juntar
    monkeypatch.setattr(dc, "juntar", lambda kvs, ids, n: original([tuple(tuple(t + (len(kvs) == 3 and ids[0] == "x") for t in x) for x in kv) for kv in kvs][::-1], ids[::-1], n))
    with pytest.raises(RuntimeError, match="no lleva las notas previstas"):
        cdl.control_memorias(d, limite=1, muestra=0)


@pytest.mark.parametrize("ic, esperada", [((-4.9, 3), ["aguanta"]), ((-5, 3), ["no demostrado"]), ((-9, -1), ["pierde"]), ((-3, -0.5), ["aguanta", "pierde"]), ((1, 5), ["aguanta"])])
def test_lectura_de_la_compresion(ic, esperada):
    assert da.lectura_compresion({"ic": ic}) == esperada


def test_tiempos_todas_las_formas(d):
    r = dt.medir(d, largos=(200,), repeticiones=1, calentamiento=0)
    assert [f["k"] for f in r["primer_token"]] == [1, 2, 3]
    for f in r["primer_token"]:
        assert len(f["ms"]) == 1 + 3 + 6
        assert len({f["ms"][n]["resultado"] for n in ("prompt", *(f"cache_{c}" for c in dt.CASOS))}) == 1  # la caché no cambia la respuesta
        assert f["ms"]["memoria_32_gpu"]["resultado"] == f["ms"]["memoria_32_ram"]["resultado"]
    s = r["tamanos"][0]
    assert s["mb"][16] == s["mb"][32] / 2 and s["mb"][8] == pytest.approx(s["mb"][32] * (16 + 4) / 64) and s["bytes_texto"] > 500
    assert "Prompt entero" in "\n".join(da.tiempos_md(json.loads(json.dumps(r)) | {"plataforma": {"gpu": "x"}}))
