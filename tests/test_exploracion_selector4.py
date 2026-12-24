"""Paso 4 del selector (D, con 1.260 preguntas), sobre modelos diminutos y textos de juguete: nada se entrena aquí con los datos reales."""

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import brazos_selector as bs  # noqa: E402
import correr_cruzada as cc  # noqa: E402
import correr_duelo as cd  # noqa: E402
import correr_entrenamiento as en  # noqa: E402
import correr_selector4 as c4  # noqa: E402
import palabras as pa  # noqa: E402
import pares_examen as pe  # noqa: E402
import selector4_analisis as an  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna import congelar, entorno, modelos  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.test_exploracion_entrenamiento_corrida import BancoDiminuto, _git  # noqa: E402
from tests.toy import Toy  # noqa: E402

EPOCAS, TAM = (0, 1, 3), 8


def _sec(textos, _es_pregunta=False):
    return [[1, *se._ids(Toy(), t)] for t in textos]


def _par(i, tema, clase=None):
    p = {"id": i, "tema": tema, "pregunta": f"which {i}?", "nota_x": f"{i} one.", "nota_y": f"my {i}."}
    return p | ({"clase": clase} if clase else {})


@pytest.fixture(scope="module")
def d():
    ajenas = [{"id": f"ajena-{k}", "nota": f"zz {k}."} for k in range(6)]
    viejos = {"pares": [_par(f"{t * 3}{k}", t) for t in "abcdef" for k in range(4)], "relleno": ajenas}
    partes = cc.hacer_partes(viejos, 3, 4)
    nuevos = {"pares": [_par(f"{t * 4}{k}", t, "literal" if k < 2 else "deducir") for t in "abcdefghi" for k in range(4)], "relleno": ajenas}
    return c4.Todo(cc.Datos(viejos, partes), cc.Datos(nuevos, c4.hacer_partes(partes, nuevos, [r["id"] for r in ajenas], 3)))


def _cod(d):
    return c4.Codificador(d, modelo_diminuto(torch.float32, con_memoria=False, ventana=1024, dispositivo="cpu"), _sec, bloques=3, rango=4)


def test_las_partes_reales():
    d = c4.cargar_datos()
    viejos, partes = c4._viejo()
    nuevas = json.loads((c4.SALIDA / "partes.json").read_text())
    assert nuevas == c4.hacer_partes(partes, c4._nuevos(viejos["relleno"]), [r["id"] for r in viejos["relleno"]])
    assert len(d.ids_q) == 1260 == len({p["pregunta"].lower() for p in d.pares.values()}) and len(d.bloques["viejas"].ids_q) == 600
    for k in range(5):
        v, n = (d.bloques[b].partes[k] for b in ("viejas", "nuevas"))
        assert v == partes[k] and n["temas"] == v["temas"] and len(n["temas_nuevos"]) == 3 and len(n["preguntas"]) == 132
        assert [sum(d.pares[i]["clase"] == c for i in n["preguntas"]) for c in ("literal", "deducir")] == [72, 60]
        a, b = (d.bloques["nuevas"].memoria(k, m) for m in cc.MEMORIAS)
        assert len(set(a)) == 200 == len(set(b)) and len(set(a) & set(b)) == 68 and all(x.startswith("ajena") for x in set(a) & set(b))
        entrena = set(d.entrenamiento(k))
        temas = set(v["temas"]) | set(n["temas_nuevos"])
        assert len(entrena) == 1008 and not {d.pares[i]["tema"] for i in entrena} & temas and not entrena & {*v["preguntas"], *n["preguntas"]}
    assert len({t for p in nuevas for t in p["temas_nuevos"]}) == 15
    assert {g: len(x) for g, x in an.grupos_de(d).items()} == {"total": 1260, "literales": 384, "de deducir": 876, "viejas": 600, "nuevas": 660, an.LITERALES: 360, an.DEDUCIR: 300}


def test_ningun_negativo_es_de_la_misma_pregunta():
    d = c4.cargar_datos()
    ids, g = d.entrenamiento(0), torch.Generator().manual_seed(0)
    for _ in range(3):
        for qs, ns in bs.lotes_de_epoca(ids, d.notas_de, g):
            de = [n.rsplit("/", 1)[0] for n in ns]
            assert de == qs and len(set(de)) == len(de)  # en el lote, cada pregunta lleva una sola nota, y es suya


def test_palabras_a_mano():
    notas = [pa.contenido(t) for t in ("My telescope shakes.", "Two telescopes and a dog.", "The dog barks.", "Rain.")]
    s = pa.puntajes("Which telescope suits my dog?", notas)
    assert s == pytest.approx([math.log(2), 2 * math.log(2), math.log(2), 0.0])
    assert pa.lista(s) == {0: 3, 1: 1, 2: 3}  # las dos empatadas quedan en el puesto de la última
    assert pa.lista([1.0] * 11 + [0.0]) == {} and pa.puntajes("Which boat?", notas) == [0.0] * 4
    x = pa.sumar([2, 0], pa.lista(s), 4)
    assert x == pytest.approx([1 / 12 + 0.25 / 13, 0.25 / 11, 1 / 11 + 0.25 / 13, 0.0])


def test_medir_palabras_y_la_suma(d):
    q, n = torch.randn(len(d.ids_q), 5, generator=torch.Generator().manual_seed(0)), torch.randn(len(d.ids_n), 5, generator=torch.Generator().manual_seed(1))
    corte_q, corte_n = len(d.bloques["viejas"].ids_q), len(d.bloques["viejas"].ids_n)
    v = {"viejas": (q[:corte_q], n[:corte_n]), "nuevas": (q[corte_q:], n[corte_n:])}
    for parte in range(3):
        m, p = c4.medir(d, parte, v), c4.medir_palabras(d, parte)
        s = c4.con_palabras(d, parte, m, p)
        assert set(m) == {f"{b}/{x}" for b in ("viejas", "nuevas") for x in cc.MEMORIAS} == set(p) == set(s)
        for clave in m:
            b, x = clave.split("/")
            assert set(p[clave]["puestos"]) == {1}  # en el juguete solo la nota propia lleva la palabra de la pregunta
            memoria = d.bloques[b].memoria(parte, x)
            for i, diez, suma, puesto in zip(d.bloques[b].partes[parte]["preguntas"], m[clave]["diez"], s[clave]["diez"], s[clave]["puestos"]):
                propia = memoria.index(f"{i}/{d.bloques[b].partes[parte][x][i]}")
                assert set(diez) <= set(suma) | {diez[-1]} and (puesto <= 10) == (propia in suma)


def test_control_de_puestos(d):
    x = {0: {f"viejas/{m}": {"puestos": [1, 2]} for m in cc.MEMORIAS}}
    antes = {0: {m: {"puestos": [1, 2]} for m in cc.MEMORIAS}}
    assert c4.distintos(x, antes) == 0
    x[0]["viejas/memoria-2"]["puestos"] = [1, 3]
    assert c4.distintos(x, antes) == 1


def test_el_bloque_viejo_se_codifica_como_en_el_paso_3(d):
    cod, viejo = _cod(d), d.bloques["viejas"]
    solo = bs.BrazoLora(bs.recortar(modelo_diminuto(torch.float32, con_memoria=False, ventana=1024, dispositivo="cpu").model, 3), _sec([p["pregunta"] for p in viejo.pares.values()]), _sec(list(viejo.notas.values())), "promedio", True, rango=4)
    for b, sitio in ((cod.brazo, d), (solo, viejo)):
        b.reiniciar(0, [sitio.sitio_q[i] for i in viejo.ids_q], [sitio.sitio_n[n] for i in viejo.ids_q for n in viejo.notas_de[i]])
        b.modo(False)
    solo.media_q, solo.media_n = cod.brazo.media_q, cod.brazo.media_n
    assert all(torch.equal(a, b) for a, b in zip(cod.vectores()["viejas"], solo.todos()))


def test_de_punta_a_punta(d, tmp_path):
    raiz, trabajo = tmp_path / "repo", tmp_path / "trabajo"
    salida = raiz / "salida"
    salida.mkdir(parents=True)
    _git(raiz, "init", "-q")
    _git(raiz, "commit", "-q", "--allow-empty", "-m", "x")
    cod = _cod(d)
    c4.entrenar(d, cod, salida, trabajo, (0, 1), EPOCAS, TAM, 1e-2)
    corridas = {(p, s): json.loads((salida / "corridas" / f"D-p{p}-s{s}.json").read_text()) for p in range(3) for s in (0, 1)}
    assert all(set(r["medida"]) == {"0", "1", "3"} and set(r["sha256_pesos"]) == {"1", "3"} and r["perdida"][-1] < r["perdida"][0] and r["preguntas"] == 40 for r in corridas.values())
    antes = {k: v.stat().st_mtime_ns for k in corridas if (v := salida / "corridas" / f"D-p{k[0]}-s{k[1]}.json")}
    c4.entrenar(d, cod, salida, trabajo, (0, 1), EPOCAS, TAM, 1e-2)  # reanudable: no repite nada
    assert all((salida / "corridas" / f"D-p{p}-s{s}.json").stat().st_mtime_ns == t for (p, s), t in antes.items())

    # los pesos guardados dan otra vez las mismas medidas, y otro archivo se rechaza
    for p, s in corridas:
        (trabajo / "pesos" / f"D-p{p}-s{s}-e3.pt").rename(trabajo / "pesos" / f"C-p{p}-s{s}-e3.pt")
    c = c4.medir_c(d, cod, corridas, trabajo / "pesos", 3)
    assert all(c[s][p] == corridas[p, s]["medida"]["3"] for p, s in corridas)
    malas = copy.deepcopy(corridas)
    malas[1, 1]["sha256_pesos"]["3"] = "0"
    with pytest.raises(RuntimeError, match="SHA-256"):
        c4.medir_c(d, cod, malas, trabajo / "pesos", 3)

    r = an.analizar(d, {p: corridas[p, 0]["medida"]["0"] for p in range(3)}, c, corridas)
    assert set(r["selectores"]) == {c4.MARCA, "C", "D", c4.PALABRAS, "C+palabras", c4.CON_PALABRAS} and set(r["curva"]) == {"0", "1", "3"}
    assert r["selectores"][c4.PALABRAS]["total"]["1"][0] == 1.0 and set(r["lecturas"]["epocas"]) == {0, 1, 2}

    banco = BancoDiminuto()
    e = c4.entrenar_final(d, cod, 3, True, salida, trabajo, (0, 1), TAM, 1e-2)
    assert e["preguntas"] == 60 and e["palabras"] is True
    with pytest.raises(RuntimeError, match="no está confirmado"):
        en.leer_eleccion(raiz, salida, trabajo)
    _git(raiz, "add", "salida/eleccion.json")
    _git(raiz, "commit", "-q", "-m", "elección")
    cc.medir_diagnostico(banco, en.leer_eleccion(raiz, salida, trabajo), cod.brazo, _sec, salida, trabajo)
    c4.sumar_en_diagnostico(banco, salida / "diagnostico" / "posiciones", list(e["sha256_pesos"]))
    x = {n: [an.sa.cargar(f"{n}-final-s{s}", banco.pares, salida / "diagnostico") for s in (0, 1)] for n in ("D", c4.CON_PALABRAS)}
    assert all(p <= 14 for y in x.values() for z in y for v in z.values() for p in v)
    x = {c4.MARCA: [{"p1": [1, 14], "p2": [2, 3]}], "C": x["D"]} | x
    r["diagnostico"] = {"sistema": c4.CON_PALABRAS} | an.diagnostico(x, banco.comparte)
    assert all(v["puntos"] == 0 for v in r["diagnostico"]["diferencias"]["D − C"]["total"].values())
    md = an.a_markdown(json.loads(json.dumps(r)))
    assert "nan " not in md and "Entre 2" in md and "## Sistema final" in md
    with pytest.raises(RuntimeError, match="una sola vez"):
        en.leer_eleccion(raiz, salida, trabajo)
    with pytest.raises(RuntimeError, match="ya se abrió"):
        c4.entrenar_final(d, cod, 3, True, salida, trabajo, (0, 1), TAM, 1e-2)


def _lecturas(d, puestos_c, puestos_d, marca=None):
    """Todas las medidas con el mismo puesto en C y otro en D."""
    def x(f):
        return {p: {f"{b}/{m}": {"puestos": [f(i) for i in d.bloques[b].partes[p]["preguntas"]], "diez": [[0]] * len(d.bloques[b].partes[p]["preguntas"])} for b in d.bloques for m in cc.MEMORIAS} for p in range(3)}

    corridas = {(p, s): {"medida": {"0": x(puestos_d)[p]}, "entrenamiento": {"0": {"1": 0.0, "3": 0.0, "10": 0.0}}, "perdida": []} for p in range(3) for s in (0, 1)}
    return an.analizar(d, x(marca or puestos_c), {s: x(puestos_c) for s in (0, 1)}, corridas)["lecturas"]


def test_lecturas(d):
    lit = set(an.grupos_de(d)[an.LITERALES])
    assert len(lit) == 18
    r = _lecturas(d, lambda i: 9, lambda i: 1)
    assert r["mas_datos_ayudan"] and r["arregla_lo_literal"]
    r = _lecturas(d, lambda i: 1, lambda i: 2 if i in lit else 1)
    assert not r["mas_datos_ayudan"] and not r["arregla_lo_literal"]  # entre 3 no cambia nada; el puesto 1 literal se pierde entero
    uno = next(iter(lit))
    assert not _lecturas(d, lambda i: 1, lambda i: 2 if i == uno else 1)["arregla_lo_literal"]  # 1 de 18 ya son 5,6 puntos


def test_la_respuesta_analizada_repite_el_duelo():
    ids = sorted(pe.leer(cd.cl.SALIDA / "seleccion.json")["preguntas"])
    r = an.respuesta(cd.SALIDA, ids, cd.notas_elegidas())
    assert r["pares_n"] == 123 and r["traen_la_exacta"] == 58
    assert [round(100 * r["pares"][f"{t}, sistema final"][0], 1) for t in ("P-2", "E0-2")] == [48.0, 50.4]
    assert r["diferencias"]["P-2, sistema final − P-2, duelo corto (C)"]["puntos"] == 0


def test_responder_corre_con_el_modelo_diminuto(tmp_path, monkeypatch):
    ruta = tmp_path / "diagnostico" / "posiciones" / "D+palabras-final-s0.jsonl"
    ruta.parent.mkdir(parents=True)
    ruta.write_text(cd.POSICIONES.read_text())
    monkeypatch.setattr(c4, "SALIDA", tmp_path)
    monkeypatch.setattr(entorno, "comprobar_marcas", lambda: None)
    monkeypatch.setattr(entorno, "fijar_hilos", lambda: None)
    monkeypatch.setattr(entorno, "descripcion", lambda: {"gpu": None})
    monkeypatch.setattr(congelar, "diferencias_de_maquina", lambda *_a: [])
    monkeypatch.setattr(modelos, "cargar_real", lambda: (modelo_diminuto(torch.float32, ventana=2048), Toy()))
    items = cd.Duelo.items
    monkeypatch.setattr(cd.Duelo, "items", lambda self, c: items(self, c)[:6])
    monkeypatch.setattr(cd, "leer", lambda c, s, f=cd.leer: f(c, s) if s != cd.SALIDA else [r for r in f(c, s) if r["par"] in {x["par"] for x in f(c, tmp_path / "respuesta")}])
    assert c4.responder({"palabras": True}, 5.0) == 3  # un modelo de juguete no repite lo que eligió Gemma: el control tiene que saltar
    x = json.loads((tmp_path / "respuesta" / "controles.json").read_text())
    assert not x["pasa"] and x["sistema"] == "D+palabras-final-s0" and np.isfinite(x["hueco"])
    regs = cd.leer(cd.Corrida("E0-2", pe.PERSONAS[0]), tmp_path / "respuesta")
    assert len(regs) == 6 and all(len(r["notas"]) == 2 for r in regs)
