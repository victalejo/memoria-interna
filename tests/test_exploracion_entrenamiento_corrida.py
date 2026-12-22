"""La corrida del entrenamiento de punta a punta, sobre un modelo diminuto y textos de juguete: nada de los datos reales."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_entrenamiento as en  # noqa: E402
import correr_selector as cs  # noqa: E402
import entrenamiento_analisis as ea  # noqa: E402
import pares_examen as pe  # noqa: E402
import pieza_selector as ps  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.toy import Toy  # noqa: E402

TAMANOS, SEMILLAS, CAPAS = (4, 8), (0, 1), ("c00", "c02")
AJUSTES = {"epocas": 4, "tam": 4, "tasa": 3e-3, "decaimiento": 0.01, "paciencia": 2}


def test_el_descarte_tiene_tope_y_se_queda_con_las_de_mayor_puntaje():
    juez = {f"n{k:02d}": float(k) for k in range(20)}
    assert ps.descartar(juez, 17.0, 10) == (["n19", "n18", "n17"], 3)  # igualar a la peor correcta también descarta
    fuera, llegaban = ps.descartar(juez, 2.0, 10)
    assert fuera == [f"n{k:02d}" for k in range(19, 9, -1)] and llegaban == 18
    assert ps.descartar(juez, 99.0, 10) == ([], 0)


def test_la_suma_normaliza_dentro_de_cada_pregunta():
    a, b = torch.tensor([[1.0, 2.0, 3.0], [10.0, 10.0, 40.0]]), torch.tensor([[0.3, 0.1, 0.2], [0.0, 1.0, 0.5]])
    def z(x):
        return (x - x.mean()) / x.std()

    esperado = np.stack([z(a[k].double().numpy()) + z(b[k].double().numpy()) for k in range(2)])
    s = ps.suma_normalizada(a, b)
    assert np.allclose(s.numpy(), esperado)
    assert torch.allclose(ps.suma_normalizada(a * 100 + 7, b), s)  # ni la escala ni el desplazamiento cuentan
    assert torch.allclose(ps.suma_normalizada(a, torch.ones(2, 3)), s - torch.as_tensor(np.stack([z(b[k].double().numpy()) for k in range(2)])))


def test_los_puestos_cuentan_los_empates_en_contra():
    assert en.puestos(torch.tensor([[0.5, 0.5, 0.1], [0.2, 0.9, 0.1]]), [0, 0]) == [2, 2]
    with pytest.raises(ValueError):
        en.puestos(torch.tensor([[float("nan"), 1.0]]), [1])


def _datos():
    pares = [{"id": f"{t}-{k}", "tema": t, "parte": "validacion" if t == "v" else "entrenamiento", "pregunta": f"which {t * 3}{k}?", "nota_x": f"{t * 3}{k} one.", "nota_y": f"my {t * 3}{k}."}
             for t in "abv" for k in range(4)]
    d = {"pares": pares, "relleno": [{"id": f"ajena-{k}", "nota": f"zz {k}."} for k in range(3)]}
    val = [p["id"] for p in pares if p["parte"] == "validacion"]
    return en.Datos(d, {"orden": [*val, "ajena-0", "ajena-1", "ajena-2"], "memoria-1": dict(zip(val, "xyxy")), "memoria-2": dict(zip(val, "yxyx"))}, TAMANOS)


@pytest.fixture(scope="module")
def d():
    return _datos()


def test_puestos_de_validacion_y_de_entrenamiento(d):
    s = torch.zeros(4, len(d.ids_n))
    for k, i in enumerate(d.val):
        s[k, d.sitio_n[f"{i}/x"]], s[k, d.sitio_n[f"{i}/y"]] = 2.0, -1.0
    v = en.puestos_validacion(d, s)
    assert v == {"memoria-1": dict(zip(d.val, (1, 7, 1, 7))), "memoria-2": dict(zip(d.val, (7, 1, 7, 1)))}  # 7 notas por memoria
    assert en.mrr(v) == pytest.approx((1 + 1 / 7) / 2)
    t = torch.zeros(1, len(d.ids_n))
    t[0, d.sitio_n["a-0/x"]], t[0, d.sitio_n["a-0/y"]], t[0, d.sitio_n["ajena-0"]] = 3.0, 2.0, 9.0
    assert en.puestos_entrenamiento(d, ["a-0"], t) == {"a-0": [1, 1]}  # la otra correcta y las ajenas no compiten


def test_los_negativos_salen_de_su_tamano_y_se_juzgan_una_vez(d):
    base, pedidos = torch.randn(len(d.ids_q), len(d.ids_n), generator=torch.Generator().manual_seed(0)), []

    def juzgar(q, notas):
        pedidos.extend((q, n) for n in notas)
        return [1.0 if q[len("which ") : -1] in n else 5.0 for n in notas]  # el juez pone a todas por encima de las correctas

    x = en.negativos(d, base, juzgar, tope=2, candidatas=5, k=2)
    assert len(pedidos) == len(set(pedidos))
    for n, ids in d.subconjuntos.items():
        propias = {m for i in ids for m in d.notas_de[i]}
        for i in ids:
            dif, fuera = x[str(n)]["dificiles"][i], x[str(n)]["descartadas"][i]
            assert len(dif) == 2 == len(fuera) and not set(dif) & set(fuera) and set(dif) | set(fuera) <= propias - set(d.notas_de[i])
            orden = sorted(propias - set(d.notas_de[i]), key=lambda m: -base[d.sitio_q[i], d.sitio_n[m]])[:5]
            assert dif == [m for m in orden if m not in fuera][:2]
        assert x[str(n)]["resumen"] | {"preguntas": n, "descartadas_mediana": 2.0, "actua_el_tope": n, "llegaban_mediana": 5.0} == x[str(n)]["resumen"]


def test_la_capa_empatada_es_la_mas_baja():
    def r(*xs):
        return {"puestos_validacion": {"m": dict(enumerate(xs))}}

    regs = {"c12-n1-s0": r(1, 9), "c15-n1-s0": r(2, 3), "c18-n1-s0": r(3, 2), "c21-n1-s0": r(1, 4)}
    assert en.elegir_capa(regs, ["c21", "c18", "c15", "c12"], 1, (0,))[0] == "c15"


class BancoDiminuto(cs.Banco):
    def __init__(self):
        self.pares, self.preguntas = ["p1", "p2"], ["which qqq?", "which rrr?"]
        self.textos = ["qqq one.", "my qqq.", "rrr one.", "my rrr.", *(f"yy {k}." for k in range(12))]
        relleno = {f"r{k}": f"yy {k}." for k in range(12)}
        self.memorias = {p: {"p1": self.textos[k], "p2": self.textos[2 + k], **relleno} for k, p in enumerate(pe.PERSONAS)}
        self._sitio = {t: k for k, t in enumerate(self.textos)}
        self.comparte = {"p1": False, "p2": True}


def _git(raiz, *a):
    subprocess.run(["git", "-C", str(raiz), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)


def test_de_punta_a_punta_y_el_diagnostico_se_abre_una_sola_vez(d, tmp_path, monkeypatch):
    modelo, tok = modelo_diminuto(torch.float32, con_memoria=False, ventana=1024, dispositivo="cpu"), Toy()
    monkeypatch.setattr(en, "secuencias_gemma", lambda _t, xs: [[1, *en.se._ids(tok, x)] for x in xs])

    def vec(textos, capas=(0, 2)):
        x = en.tokens_gemma(modelo, tok, textos, capas)
        return x | {en.REFERENCIA: next(iter(x.values()))}

    raiz, trabajo = tmp_path / "repo", tmp_path / "trabajo"
    salida = raiz / "salida"
    salida.mkdir(parents=True)
    _git(raiz, "init", "-q")
    _git(raiz, "commit", "-q", "--allow-empty", "-m", "x")
    base = torch.randn(len(d.ids_q), len(d.ids_n), generator=torch.Generator().manual_seed(1))
    neg = en.negativos(d, base, lambda q, ns: [0.0] * len(ns), tope=1, candidatas=4, k=2)
    vq, vn = vec(d.preguntas), vec(list(d.notas.values()))

    def entrenar():
        return en.entrenar_todo(d, vq, vn, base, neg, salida, trabajo, "cpu", semillas=SEMILLAS, ajustes=AJUSTES, salida_dim=8)

    assert entrenar() == 2 * 2 + 2 + 2 * 2  # dos capas y la referencia con 8; la elegida y la referencia con 4
    regs = en.leer_registros(salida)
    for r in regs.values():
        assert len(r["perdida"]) == len(r["mrr_validacion"]) and r["mrr_validacion"][r["epoca"]] == max(r["mrr_validacion"])
        assert en.mrr(r["puestos_validacion"]) == pytest.approx(max(r["mrr_validacion"]))  # se guardó la mejor época
        assert len(r["puestos_entrenamiento"]) == r["preguntas"] and set(r["puestos_validacion_suma"]) == set(en.MEMORIAS)
    antes = {p.name: p.stat().st_mtime_ns for p in (salida / "entrenamientos").iterdir()}
    entrenar()  # reanudar no repite nada
    assert antes == {p.name: p.stat().st_mtime_ns for p in (salida / "entrenamientos").iterdir()}

    banco, abiertos = BancoDiminuto(), []

    def vectores():
        abiertos.append((salida / "diagnostico" / "ABIERTO.json").exists())
        return vec(banco.preguntas), vec(banco.textos)

    def medir():
        e = en.leer_eleccion(raiz, salida, trabajo)
        en.medir_diagnostico(banco, e, vectores, torch.randn(2, 16), salida, trabajo, "cpu")

    with pytest.raises(RuntimeError, match="falta eleccion"):
        medir()
    e = en.escribir_eleccion(salida, CAPAS, TAMANOS, SEMILLAS)
    with pytest.raises(RuntimeError, match="no está confirmado"):
        medir()
    _git(raiz, "add", "salida/eleccion.json")
    with pytest.raises(RuntimeError, match="no está confirmado"):
        medir()
    _git(raiz, "commit", "-q", "-m", "elección")
    uno = trabajo / "pesos" / f"{next(iter(e['sha256_pesos']))}.pt"
    buenos = uno.read_bytes()
    uno.write_bytes(buenos + b"x")
    with pytest.raises(RuntimeError, match="los pesos no son"):
        medir()
    uno.write_bytes(buenos)
    assert not abiertos and not (salida / "diagnostico").exists()
    medir()
    assert abiertos == [True]  # la marca está puesta antes de leer nada del diagnóstico
    with pytest.raises(RuntimeError, match="una sola vez"):
        medir()
    with pytest.raises(FileExistsError):
        en.abrir_diagnostico(salida, e)
    with pytest.raises(RuntimeError, match="ya se abrió"):
        en.escribir_eleccion(salida, CAPAS, TAMANOS, SEMILLAS)
    assert len(abiertos) == 1

    puestos = {s: [ea.sa.cargar(f"{s}-s{k}", banco.pares, salida / "diagnostico") for k in SEMILLAS] for s in en.SELECTORES}
    diez = [json.loads(l)["diez"] for l in (salida / "diagnostico" / "posiciones" / "pieza-gemma-s0.jsonl").read_text().splitlines()]
    assert len(diez) == 4 and all(len(x) == 10 for x in diez)
    dx = ea.diagnostico(puestos, {"p1": [1, 14], "p2": [2, 3]}, banco.comparte)
    r = {"eleccion": e, "diagnostico": dx, "lecturas": ea.lecturas(dx["pieza-gemma"]), "curvas": {b: ea.curva(regs, b, TAMANOS, SEMILLAS) for b in (e["capa"], en.REFERENCIA)},
         "descartes": {str(n): neg[str(n)]["resumen"] for n in TAMANOS}}
    md = ea.a_markdown(json.loads(json.dumps(r)))
    assert "Mejora" in md and "nan" not in md


def test_lecturas_declaradas():
    ids = [f"p{k}" for k in range(40)]
    comparte = {i: k >= 20 for k, i in enumerate(ids)}
    marca = {i: [1, 1] if comparte[i] else [50, 50] for i in ids}
    todo, nada = {i: [1, 2] for i in ids}, dict(marca)
    dx = ea.diagnostico({"pieza-gemma": [todo, todo], "x": [nada, nada], "y": [todo, nada]}, marca, comparte)
    assert ea.lecturas(dx["pieza-gemma"]) == {"mejora": True, "basta": True} and ea.lecturas(dx["x"]) == {"mejora": False, "basta": False}
    total, sin = ea.sa.GRUPOS[:2]
    assert dx["y"][total]["3"][0] == pytest.approx(0.75) and dx["y"]["diferencia"][sin]["3"]["puntos"] == pytest.approx(50.0)  # promedio de semillas
    assert ea.lecturas(dx["y"]) == {"mejora": True, "basta": False}


def test_lectura_de_la_curva():
    def regs(val_250, val_500, entrenamiento):
        def r(v):
            return {"puestos_validacion": {m: {f"q{k}": v[k % len(v)] for k in range(40)} for m in en.MEMORIAS}, "puestos_validacion_suma": {m: {f"q{k}": 1 for k in range(40)} for m in en.MEMORIAS},
                    "puestos_entrenamiento": {"t": [entrenamiento, entrenamiento]}, "mrr_validacion": [0.5], "perdida": [1.0], "epoca": 0}
        return {"c12-n250-s0": r(val_250), "c12-n500-s0": r(val_500)}

    def leer(*a):
        return ea.curva(regs(*a), "c12", (250, 500), (0,))["lectura"]

    assert leer([9], [1], 9) == "faltan datos" and leer([1, 9], [1, 9], 9) == "falta modelo" and leer([1, 9], [1, 9], 1) == "no generaliza"


def test_la_carpeta_de_trabajo_queda_fuera_del_repo(monkeypatch, tmp_path):
    monkeypatch.setenv("SELECTOR_TRABAJO", str(RAIZ / "resultados" / "pesos"))
    with pytest.raises(RuntimeError):
        en.carpeta_de_trabajo()
    monkeypatch.setenv("SELECTOR_TRABAJO", str(tmp_path / "t"))
    assert en.carpeta_de_trabajo().is_dir()
