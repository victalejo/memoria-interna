"""El selector N sobre un Gemma 4 diminuto, el freno con un reloj de mentira y los datos en español. Nada se entrena con los datos reales."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import brazos_selector as bs  # noqa: E402
import correr_cruzada as cc  # noqa: E402
import correr_envoltorio as ce  # noqa: E402
import correr_final as cf  # noqa: E402
import correr_selector4 as c4  # noqa: E402
import correr_selector_n as cn  # noqa: E402
import entrenamiento_es_datos as ee  # noqa: E402
import freno_colab as fr  # noqa: E402
import memoria_gemma4 as mg  # noqa: E402
import pares_examen as pe  # noqa: E402
import selector_n_analisis as an  # noqa: E402
from tests.test_exploracion_entrenamiento_corrida import _git  # noqa: E402
from tests.test_exploracion_leer import ToyChat  # noqa: E402
from tests.test_exploracion_memoria4 import diminuto  # noqa: E402
from tests.test_exploracion_selector4 import _par  # noqa: E402

PROPIAS = 6


def _texto():
    return mg.modelo_de_texto(diminuto(torch.float32, ventana=2048))


def _sec(n, semilla=0):
    g = torch.Generator().manual_seed(semilla)
    return [[1, *torch.randint(3, 120, (int(torch.randint(2, 15, (1,), generator=g)),), generator=g).tolist()] for _ in range(n)]


def _todo():
    ajenas = [{"id": f"ajena-{k}", "nota": f"zz {k}."} for k in range(6)]
    par = lambda k, *a: _par(*a) | {"literal": k % 2 == 0}  # noqa: E731
    viejos = {"pares": [par(k, f"{t * 3}{k}", t) for t in "abcdef" for k in range(4)], "relleno": ajenas}
    nuevos = {"pares": [par(k, f"{t * 4}{k}", t, "literal" if k < 2 else "deducir") for t in "abcdefghi" for k in range(4)], "relleno": ajenas}
    partes = cc.hacer_partes(viejos, 3, 4)
    return c4.Todo(cc.Datos(viejos, partes), cc.Datos(nuevos, c4.hacer_partes(partes, nuevos, [r["id"] for r in ajenas], 3)))


# --- el modelo recortado ---


def test_recortado_da_el_vector_del_completo():
    texto, sec = _texto(), _sec(40)
    antes = cn.promedios(texto, sec, PROPIAS)
    fin = texto.embed_tokens_per_layer.weight[:, -PROPIAS * 8 :].clone()
    texto = cn.recortar(texto, PROPIAS)
    assert len(texto.layers) == PROPIAS and texto.embed_tokens_per_layer.weight.shape == (128, 48) and texto.per_layer_model_projection(torch.zeros(1, 64)).shape == (1, 48)
    r = cn.comparar(antes, cn.promedios(texto, sec, PROPIAS))
    assert r["pasa"] and r["identicos"] == r["textos"] == 40
    # el vector que se entrena es ese mismo, menos la media
    crudos = bs.BrazoLora(texto, sec, [], "promedio", True).crudos(sec, 32)
    assert (crudos - antes).abs().max() < 1e-4
    # con las columnas de otras capas, el control lo nota
    texto.embed_tokens_per_layer.weight.data = fin
    assert not cn.comparar(antes, cn.promedios(texto, sec, PROPIAS))["pasa"]


def test_el_modelo_entero_da_el_vector_de_ese_bloque_y_aprende_ahi():
    sec, x = _sec(12), {}
    antes = cn.promedios(_texto(), sec, PROPIAS)
    for nombre, cuerpo in (("entero", cn.Entero(_texto(), PROPIAS)), ("recortado", cn.recortar(_texto(), PROPIAS))):
        torch.manual_seed(0)
        b = bs.BrazoLora(bs.recortar(cuerpo, PROPIAS), sec, _sec(12, 1), "promedio", True, rango=4, abandono=0.0)
        assert (b.crudos(sec, 32) - antes).abs().max() < 1e-4 and len(b.loras) == 2 * PROPIAS
        b.reiniciar(0, range(12), range(12))
        for m in b.loras:
            torch.nn.init.normal_(m.sube, std=0.01)
        b.modo(True)
        bs.perdida(b.preguntas(range(12)), b.notas(range(12))).backward()
        x[nombre] = {k: p.grad.clone() for k, p in b.entrenables().items()}
    total = len(_texto().layers)
    assert total > PROPIAS and len(cn.Entero(_texto(), PROPIAS).texto.layers) == total
    assert set(x["entero"]) == set(x["recortado"]) and all(torch.allclose(x["entero"][k], x["recortado"][k], atol=1e-6) for k in x["entero"])


def test_no_se_recorta_en_un_bloque_que_reutiliza():
    with pytest.raises(ValueError, match="reutiliza"):
        cn.recortar(_texto(), PROPIAS + 1)


def test_recalcular_los_bloques_da_los_mismos_gradientes():
    grads = []
    for ahorrar in (False, True):
        torch.manual_seed(0)
        b = bs.BrazoLora(cn.recortar(_texto(), PROPIAS), _sec(12), _sec(12, 1), "promedio", True, ahorrar=ahorrar, rango=4)
        b.reiniciar(0, range(12), range(12))
        for m in b.loras:
            torch.nn.init.normal_(m.sube, std=0.01)
        b.modo(True)
        torch.manual_seed(5)
        bs.perdida(b.preguntas(range(12)), b.notas(range(12))).backward()
        grads.append({k: p.grad.clone() for k, p in b.entrenables().items()})
    assert all(g.abs().max() > 0 for g in grads[0].values())
    assert all(torch.allclose(grads[0][k], grads[1][k], atol=1e-7) for k in grads[0])


# --- el freno ---


def test_por_que_se_borra_la_maquina():
    assert fr.motivo(99, 100, 10, None, False) is None and fr.motivo(100, 100, 10, None, False) == "límite de tiempo"
    assert fr.motivo(50, 100, 10, 45, False) is None and fr.motivo(55, 100, 10, 45, False) == "terminado, sin copiar a tiempo"
    assert fr.motivo(46, 100, 10, 45, True) == "terminado y copiado" and fr.motivo(46, 100, 10, None, True) is None


def test_el_freno_borra_solo_y_si_falla_insiste(tmp_path):
    ahora, intentos = [1000.0], []

    def borrar():
        intentos.append(ahora[0])
        if len(intentos) < 3:
            raise OSError("sin respuesta")

    assert fr.vigilar(tmp_path, 1060.0, 600.0, borrar, lambda: ahora[0], lambda s: ahora.__setitem__(0, ahora[0] + s)) == "límite de tiempo"
    assert intentos == [1060.0, 1065.0, 1070.0] and (tmp_path / "registro.txt").read_text().count("falló") == 2
    assert float((tmp_path / "latido").read_text()) == 1065.0


# --- los datos ---


def test_los_datos_en_espanol():
    viejas, nuevas, dx = pe.leer(ee.ed.DATOS), pe.leer(ee.e2.DATOS), pe.leer(ee.et.CANDIDATAS)
    d = ee.leer_fuente(viejas, nuevas)
    assert d == json.loads(ee.DATOS.read_text())
    r = ee.comprobar(d, {p["id"]: p for x in (viejas, nuevas) for p in x["pares"]}, dx)
    assert ee.pasa(r) and r["preguntas"] == 1260 and r["ajenas"] == 100
    ciegas, clave = ee.copia_ciega(d)
    assert ciegas == ee.CIEGAS.read_text() and clave == json.loads(ee.CLAVE.read_text()) and len(clave) == 60
    assert not any(p["id"] in ciegas for b in ("viejas", "nuevas") for p in d[b])


def test_mismas_preguntas_partes_y_memorias_que_en_ingles():
    es, en = cn.cargar_datos(), c4.cargar_datos()
    assert es.ids_q == en.ids_q and es.ids_n == en.ids_n and es.n_partes == 5
    for k in range(5):
        assert es.entrenamiento(k) == en.entrenamiento(k)
        assert all(es.bloques[b].memoria(k, m) == en.bloques[b].memoria(k, m) for b in es.bloques for m in cc.MEMORIAS)
    g = an.grupos_de(es)
    assert len(g["total"]) == 1260 == len(g["literales"]) + len(g["de deducir"]) and len(g["literales"]) == json.loads(ee.INFORME.read_text())["literales"]["en_espanol"]


def test_se_notan_las_repetidas():
    assert ee.parecidos([("a", "¿Qué sofá compro?"), ("b", "¿Qué sofá compro?")], None, 0.6) == [("a", "b", 1.0)]
    assert ee.parecidos([("a", "¿Qué sofá compro?")], [("b", "¿Qué mesa compro?")], 0.6) == []


# --- las órdenes ---


class QwenDeMentira:
    def __init__(self, disp):
        self.g = torch.Generator().manual_seed(0)

    def consulta(self, textos):
        return torch.nn.functional.normalize(torch.randn(len(textos), 8, generator=self.g), dim=-1)

    documentos = consulta


@pytest.fixture
def mesa(tmp_path, monkeypatch):
    """El repositorio, el modelo, los datos y la carpeta de trabajo, de mentira."""
    raiz, d = tmp_path / "repo", _todo()
    salida = raiz / "salida"
    salida.mkdir(parents=True)
    _git(raiz, "init", "-q")
    _git(raiz, "commit", "-q", "--allow-empty", "-m", "x")
    monkeypatch.setattr(cn, "RAIZ", raiz)
    monkeypatch.setattr(cn, "SALIDA", salida)
    monkeypatch.setattr(cn, "BLOQUES", PROPIAS)
    monkeypatch.setattr(cn, "cargar_datos", lambda: d)
    monkeypatch.setattr(cn, "leer_corridas", lambda s=salida: cc.leer_corridas(s, "N", 3, (0,)))
    monkeypatch.setattr(cn.cx, "dispositivo", lambda: "cpu")
    monkeypatch.setattr(cn.en, "carpeta_de_trabajo", lambda: tmp_path / "trabajo")
    monkeypatch.setattr(cn, "maquina", lambda: {"plataforma": {"gpu": "ninguna"}, "versiones": {}})
    monkeypatch.setattr(cn.entorno, "fijar_hilos", lambda: None)
    monkeypatch.setattr(cn.entorno, "comprobar_marcas", lambda: {})
    monkeypatch.setattr(cn.cl, "cargar_gemma4", lambda orden, disp: (diminuto(torch.float32, ventana=2048, completo=True), ToyChat()))
    monkeypatch.setattr(cn.se, "QwenEmbedding", QwenDeMentira)
    return raiz, salida, tmp_path / "trabajo"


def _forzar(monkeypatch, pasa):
    real = an.escribir

    def escribir(salida):
        r = real(salida)
        r["lecturas"]["Aprende"]["pasa"], r["epocas"] = pasa, {0: 1, 1: 2, 2: 1}
        return r

    monkeypatch.setattr(an, "escribir", escribir)


def test_si_no_aprende_no_hay_final_ni_diagnostico(mesa, monkeypatch):
    _, salida, trabajo = mesa
    _forzar(monkeypatch, False)
    assert cn.orden_entrenar(None) == 5
    assert not (salida / "eleccion.json").exists() and not (salida / "finales").exists() and not list((trabajo / "pesos").glob("N-final*"))
    with pytest.raises(RuntimeError, match="falta eleccion"):
        cn.orden_diagnostico()


def test_si_el_recorte_no_pasa_se_usa_el_completo(mesa, monkeypatch):
    raiz, salida, _ = mesa
    _forzar(monkeypatch, True)
    real = cn.comparar
    monkeypatch.setattr(cn, "comparar", lambda a, b: real(a, b) | {"pasa": False})
    assert cn.orden_entrenar(None) == 0
    assert json.loads((salida / "control_recorte.json").read_text())["modo"] == json.loads((salida / "eleccion.json").read_text())["modelo"] == cn.COMPLETO
    _git(raiz, "add", "salida/eleccion.json")
    _git(raiz, "commit", "-q", "-m", "eleccion")
    monkeypatch.setattr(cn, "cargar_recortado", lambda *a: pytest.fail("se entrenó con el completo"))
    assert cn.orden_diagnostico() == 0


def test_la_maquina_declarada(monkeypatch):
    plataforma, versiones = cn.reanudacion.oficial(RAIZ)
    monkeypatch.setattr(cn.entorno, "versiones", lambda: versiones)
    for gpu, cuda, vale in (("NVIDIA A100-SXM4-80GB", plataforma["cuda"], True), (plataforma["gpu"], plataforma["cuda"], False), ("NVIDIA A100-SXM4-80GB", "1.0", False)):
        monkeypatch.setattr(cn.entorno, "descripcion", lambda g=gpu, c=cuda: plataforma | {"gpu": g, "cuda": c})
        if vale:
            assert cn.maquina()["plataforma"]["gpu"] == gpu
        else:
            with pytest.raises(RuntimeError, match="no es la declarada"):
                cn.maquina()


def test_si_no_cabe_para_y_guarda_lo_hecho(mesa):
    _, salida, _ = mesa
    assert cn.orden_entrenar(1.0) == 10  # el límite ya pasó
    assert [x.name for x in (salida / "corridas").iterdir()] == ["N-p0-s0.json"]


def test_cabe_el_final():
    corridas = {(p, 0): {"segundos": 250.0, "preguntas": 1000} for p in range(5)}
    assert cn.cabe_el_final(corridas, None, 1260, 0.0, 4) == (True, pytest.approx(3 * 0.25 * 1260 * 0.4))
    justo = 3 * 0.25 * 1260 * 0.4 + cn.RESERVA
    assert cn.cabe_el_final(corridas, justo + 1, 1260, 0.0, 4)[0] and not cn.cabe_el_final(corridas, justo - 1, 1260, 0.0, 4)[0]


def test_de_punta_a_punta(mesa, monkeypatch):
    raiz, salida, trabajo = mesa
    _forzar(monkeypatch, True)
    assert cn.orden_entrenar(None) == 0
    corridas = cn.leer_corridas()
    assert len(corridas) == 3 and all(set(r["medida"]) == {"0", "1", "2", "4", "6", "10"} and r["perdida"][-1] < r["perdida"][0] for r in corridas.values())
    eleccion = json.loads((salida / "eleccion.json").read_text())
    assert eleccion["epoca"] == 1 and eleccion["preguntas"] == 60 and all(pe.sha256(trabajo / "pesos" / f"{n}.pt") == h for n, h in eleccion["sha256_pesos"].items())
    assert len(set(eleccion["sha256_pesos"].values())) == 3 and json.loads((salida / "control_recorte.json").read_text())["pasa"]

    # se reanuda sin repetir nada
    hechos = {f: f.stat().st_mtime_ns for f in [*(salida / "corridas").iterdir(), *(salida / "finales").iterdir(), *(trabajo / "pesos").iterdir()]}
    assert cn.orden_entrenar(None) == 0 and all(f.stat().st_mtime_ns == t for f, t in hechos.items())

    # el diagnóstico exige la elección en git y se abre una vez
    with pytest.raises(RuntimeError, match="no está confirmado"):
        cn.orden_diagnostico()
    _git(raiz, "add", "salida/eleccion.json")
    _git(raiz, "commit", "-q", "-m", "eleccion")
    assert cn.orden_diagnostico() == 0
    with pytest.raises(RuntimeError, match="ya se abrió"):
        cn.orden_diagnostico()
    with pytest.raises(RuntimeError, match="ya se abrió"):
        cn.orden_entrenar(None)
    de_n = cn.cm.cd.notas_elegidas(salida / "diagnostico" / "posiciones" / "N-final-s0.jsonl")
    assert set(de_n) == set(cf.leer_diez(cn.cm.es.SALIDA / "posiciones")[cf.PESOS]) and all(len(x) == 10 for x in de_n.values())
    r = an.escribir(salida)
    assert r["diagnostico"]["selectores"][cf.PESOS]["pares"] == 41 and set(r["diagnostico"]["selectores"]) == {"N-final-s0", "N-final-s1", "N-final-s2", cf.PESOS, cf.QWEN}

    # la respuesta: B de control, y las notas de N en su orden, en el prompt y en memoria
    correr = ce.correr
    monkeypatch.setattr(ce, "correr", lambda *a: correr(*a, limite=3))
    monkeypatch.setattr(cn, "control_b", lambda s: {"pasa": False})
    assert cn.orden_respuesta(20.0) == 3 and {x.name for x in (salida / "respuesta").iterdir() if x.is_dir()} == {"B"}
    monkeypatch.setattr(cn, "control_b", lambda s: {"pasa": True})
    assert cn.orden_respuesta(20.0) == 0
    regs = {t: [r for p in pe.PERSONAS for r in cf.leer(cf.Corrida(t, p), salida / "respuesta")] for t in cn.RESPUESTAS}
    assert all(len(x) == 6 and {r["tipo"] for r in x} == {t} for t, x in regs.items())
    for p, m in zip(regs["P-N"], regs["M-N"]):
        assert p["notas"] == m["notas"] == list(de_n[p["persona"], p["par"]][:2]) and p["tokens_prompt"] == m["tokens_prompt"] + m["tokens_memoria"] and "hueco" not in p
    assert all(r["notas"] == [r["par"]] for r in regs["B"])
    de_d = cf.leer_diez(cn.cm.es.SALIDA / "posiciones")[cf.PESOS]
    assert all(r["notas"] == list(de_d[r["persona"], r["par"]][:2]) for r in regs["M-D"]) and len({r["hueco"] for t in ("M-N", "M-D") for r in regs[t]}) == 1


# --- las lecturas ---


def _pares(n):
    return np.array([[i < n] * 2 for i in range(100)], dtype=float)


def _leer(mn, md, pn):
    return {k: v["pasa"] for k, v in an.respuesta({"B": _pares(90), "P-N": _pares(pn), "M-N": _pares(mn), "M-D": _pares(md), "P-D": _pares(40), "P-Q": _pares(40)})["lecturas"].items()}


def test_lecturas_en_el_limite():
    assert _leer(50, 40, 55) == {"El sistema mejora": True, "La memoria aguanta": True}
    assert _leer(49, 40, 55) == {"El sistema mejora": False, "La memoria aguanta": False}
    assert _leer(60, 60, 60) == {"El sistema mejora": False, "La memoria aguanta": True}


def test_la_nota_exacta_en_las_dos_mitades():
    a, b = pe.PERSONAS
    x = {(p, i): ["z", "y", "w"] for p in (a, b) for i in ("i1", "i2")}
    n = x | {(a, "i1"): ["i1", "z"], (b, "i1"): ["z", "i1"], (a, "i2"): ["i2", "z"], (b, "i2"): ["z", "y", "i2"]}
    r = an.diagnostico({cn.FINAL: n, cf.PESOS: x, cf.QWEN: x}, ["i1", "i2"])
    assert r["selectores"][cn.FINAL] == {"preguntas": 3, "pares": 1} and r["selectores"][cf.QWEN] == {"preguntas": 0, "pares": 0}
