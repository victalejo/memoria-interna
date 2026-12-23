"""Validación cruzada del selector (paso 3), sobre modelos diminutos y textos de juguete: nada se entrena aquí con los datos reales."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn.functional import normalize

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import brazos_selector as bs  # noqa: E402
import correr_cruzada as cc  # noqa: E402
import correr_entrenamiento as en  # noqa: E402
import cruzada_analisis as ca  # noqa: E402
import entrenamiento_datos as ed  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.test_exploracion_entrenamiento_corrida import BancoDiminuto, _git  # noqa: E402
from tests.toy import Toy  # noqa: E402

EPOCAS = (0, 1, 3)


def _qwen_diminuto():
    from transformers import Qwen3Config, Qwen3Model

    torch.manual_seed(0)
    return Qwen3Model(Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16)).eval()


def _sec(textos, _es_pregunta=False):
    return [[1, *se._ids(Toy(), t)] for t in textos]


@pytest.fixture(scope="module")
def d():
    pares = [{"id": f"{t}-{k}", "tema": t, "pregunta": f"which {t * (2 if k == 3 else 3)}{k}?", "nota_x": f"{t * 3}{k} one.", "nota_y": f"my {t * 3}{k}."} for t in "abcdef" for k in range(4)]
    datos = {"pares": pares, "relleno": [{"id": f"ajena-{k}", "nota": f"zz {k}."} for k in range(6)]}
    return cc.Datos(datos, cc.hacer_partes(datos, 3, 4))


def _textos(d):
    return [p["pregunta"] for p in d.pares.values()], list(d.notas.values())


def _brazo(nombre, d):
    """(brazo, vectores del modelo sin entrenar calculados por otro camino)."""
    q, n = _textos(d)
    if nombre == "C":
        modelo = modelo_diminuto(torch.float32, con_memoria=False, ventana=1024, dispositivo="cpu")
        x = [se.vectores_ocultos(modelo, Toy(), t, (2,))[2, "promedio"] for t in (q, n)]
        return bs.BrazoLora(bs.recortar(modelo.model, 3), _sec(q), _sec(n), "promedio", True, rango=4), x
    m = _qwen_diminuto()
    with torch.no_grad():
        x = [normalize(torch.stack([m(input_ids=torch.tensor([s])).last_hidden_state[0, -1] for s in _sec(t)]), dim=-1) for t in (q, n)]
    return (bs.BrazoA(*x, rango=4) if nombre == "A" else bs.BrazoLora(m, _sec(q), _sec(n), "ultimo", False, rango=4)), x


def test_las_partes_reales():
    datos = json.loads(ed.DATOS.read_text())
    partes = cc.hacer_partes(datos)
    assert partes == cc.hacer_partes(datos) and len(partes) == 5
    d = cc.Datos(datos, partes)
    assert sorted(t for p in partes for t in p["temas"]) == sorted({p["tema"] for p in datos["pares"]})
    for k, p in enumerate(partes):
        assert len(p["temas"]) == 6 and len(p["preguntas"]) == 120
        a, b = (d.memoria(k, m) for m in cc.MEMORIAS)
        assert len(set(a)) == 200 == len(set(b)) and set(a) & set(b) == {x for x in a if x.startswith("ajena-")} and len(set(a) & set(b)) == 80
        assert set(a) | set(b) == {n for i in p["preguntas"] for n in d.notas_de[i]} | (set(a) & set(b))
        # ningún tema está a la vez en entrenamiento y medida
        entrena = d.entrenamiento(k)
        assert len(entrena) == 480 and not {d.pares[i]["tema"] for i in entrena} & set(p["temas"]) and not set(entrena) & set(p["preguntas"])


@pytest.mark.parametrize("nombre", ["A", "B", "C"])
def test_en_la_epoca_0_puntua_igual_que_su_modelo_sin_entrenar(nombre, d):
    brazo, (q, n) = _brazo(nombre, d)
    ids = d.entrenamiento(0)
    fq, fn = [d.sitio_q[i] for i in ids], [d.sitio_n[x] for i in ids for x in d.notas_de[i]]
    if nombre == "C":
        q, n = normalize(q - q[fq].mean(0), dim=-1), normalize(n - n[fn].mean(0), dim=-1)
    vistos = {}

    def medir(e):
        vistos[e] = torch.matmul(*(x if k == 0 else x.T for k, x in enumerate(brazo.todos())))

    congelados = {k: v.clone() for k, v in brazo.cuerpo.state_dict().items() if ".baja" not in k and ".sube" not in k} if nombre != "A" else {"q": brazo.q.clone()}
    for _ in range(2):  # la segunda corrida también parte del original, no de la primera ya entrenada
        bs.entrenar(brazo, ids, d.notas_de, d.sitio_q, d.sitio_n, medir, semilla=0, tasa=1e-2, epocas=EPOCAS, tam=8)
        assert torch.allclose(vistos[0], q @ n.T, atol=1e-5)
        assert not torch.allclose(vistos[3], vistos[0], atol=1e-3)  # y después sí cambia
    ahora = brazo.cuerpo.state_dict() if nombre != "A" else {"q": brazo.q}
    assert all(torch.equal(v, ahora[k]) for k, v in congelados.items())  # el modelo original no se toca
    assert all(p.dtype == torch.float32 for p in brazo.entrenables().values())


def test_bfloat16_sin_cambios_en_la_epoca_0():
    base = torch.nn.Linear(16, 8, bias=False).to(torch.bfloat16)
    x = torch.randn(5, 16).to(torch.bfloat16)
    lora = bs.Lora(base, 4)
    assert torch.equal(lora(x), base(x)) and lora(x).dtype == torch.bfloat16 and lora.baja.dtype == torch.float32


@pytest.mark.parametrize("nombre", ["B", "C"])
def test_ahorrar_memoria_no_cambia_el_entrenamiento(nombre, d):
    ids, llamadas = d.entrenamiento(0), []

    def correr(ahorrar):
        brazo = _brazo(nombre, d)[0]
        if ahorrar:
            brazo.cuerpo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            brazo.loras[0].register_forward_pre_hook(lambda m, _x: llamadas.append(m.training))
        e = bs.entrenar(brazo, ids, d.notas_de, d.sitio_q, d.sitio_n, lambda _e: None, semilla=3, tasa=1e-2, epocas=(0, 2), tam=8)
        return e, bs.estado(brazo)

    (e1, p1), (e2, p2) = correr(False), correr(True)
    assert np.allclose(e1, e2, rtol=1e-5) and all(torch.allclose(p1[k], p2[k], atol=1e-5) for k in p1)
    assert sum(llamadas) == 2 * 2 * 2 * 2  # dos épocas, dos lotes, pregunta y nota, y cada una se recalcula una vez


def test_la_nota_opuesta_nunca_es_negativo(d):
    ids, g, vistas = d.entrenamiento(1), torch.Generator().manual_seed(0), set()
    for _ in range(20):
        epoca = list(bs.lotes_de_epoca(ids, d.notas_de, g, 8))
        assert sorted(i for qs, _ in epoca for i in qs) == sorted(ids)  # cada pregunta, una vez por época
        for qs, ns in epoca:
            assert all(n in d.notas_de[i] for i, n in zip(qs, ns)) and len(set(ns)) == len(ns)
            for i, n in zip(qs, ns):
                assert not ({x for x in ns if x != n} & set(d.notas_de[i]))
            vistas |= set(ns)
    assert vistas == {n for i in ids for n in d.notas_de[i]}  # con las épocas salen las dos


def test_la_perdida_es_la_contrastiva():
    q, n = (normalize(torch.randn(4, 6, generator=torch.Generator().manual_seed(k)), dim=-1) for k in (0, 1))
    z = (q @ n.T / 0.05).double()
    assert bs.perdida(q, n).item() == pytest.approx(float(np.mean([torch.logsumexp(z[k], 0) - z[k, k] for k in range(4)])), rel=1e-4)


def _corridas(aciertos, semillas=(0, 1)):
    """`aciertos[parte][época]`: puestos de sus preguntas."""
    return {(p, s): {"medida": {str(e): {m: {"puestos": x} for m in cc.MEMORIAS} for e, x in y.items()}} for p, y in enumerate(aciertos) for s in semillas}


def test_la_epoca_de_una_parte_no_usa_esa_parte():
    c = _corridas([{0: [9, 9], 1: [1, 1], 2: [9, 1]}, {0: [1, 9], 1: [9, 9], 2: [1, 1]}, {0: [9, 9], 1: [9, 1], 2: [9, 9]}])
    antes = cc.elegir_epocas(c)
    for parte in range(3):
        for puestos in ([1, 1], [9, 9]):
            x = copy.deepcopy(c)
            for s in (0, 1):
                for e in ("0", "1", "2"):
                    x[parte, s]["medida"][e] = {m: {"puestos": puestos if e == "1" else [5, 5]} for m in cc.MEMORIAS}
            assert cc.elegir_epocas(x)[parte] == antes[parte]
    assert antes == {0: 2, 1: 1, 2: 2}


def test_desempates_de_epoca_y_de_brazo():
    c = _corridas([{0: [3, 9], 1: [1, 9], 4: [1, 9]}] * 2)
    assert cc.elegir_epocas(c) == {0: 1, 1: 1}  # igual entre 3: decide el puesto 1; y después, la más temprana
    assert cc.elegir_epocas(_corridas([{0: [1, 9], 1: [1, 9]}] * 2)) == {0: 0, 1: 0}  # la época 0 compite
    brazos = {"A": _corridas([{0: [3, 11]}] * 2), "B": _corridas([{0: [3, 10]}] * 2), "C": _corridas([{0: [4, 4]}] * 2)}
    assert cc.mejor_brazo(brazos, {b: {0: 0, 1: 0} for b in brazos}) == "B"


def test_reordenar_y_cascada(d):
    juez = [1.0, 4.0, 2.0, 5.0]
    z = (np.array(juez) - np.mean(juez)) / np.std(juez)
    assert np.allclose(cc.reordenar(juez), z - 0.15 * np.arange(4)) and cc.reordenar([2.0, 2.0]) == [0.0, -0.15]
    q, n = torch.randn(len(d.ids_q), 5, generator=torch.Generator().manual_seed(0)), torch.randn(len(d.ids_n), 5, generator=torch.Generator().manual_seed(1))
    medidas, pedidos = {k: cc.medir_parte(d, k, q, n) for k in range(3)}, []

    def juzgar(pregunta, notas):
        pedidos.extend((pregunta, x) for x in notas)
        return [10.0 if pregunta.strip("?")[6:] in x else 0.0 for x in notas]

    r = cc.cascada(d, medidas, juzgar, {})
    assert len(pedidos) == len(set(pedidos))
    for k in range(3):
        for m in cc.MEMORIAS:
            for antes, ahora, diez, j in zip(medidas[k][m]["puestos"], r[k][m]["puestos"], r[k][m]["diez"], r[k][m]["juez"]):
                assert (ahora == 1) if antes <= 10 else (ahora == antes > 10)  # lo que no trae el buscador es un fallo
                assert len(diez) == 10 == len(j)


def test_medidas_y_empates(d):
    q, n = torch.ones(len(d.ids_q), 2), torch.ones(len(d.ids_n), 2)
    m = cc.medir_parte(d, 0, q, n)["memoria-1"]
    assert m["puestos"] == [12] * 8 and m["diez"][0] == list(range(10))  # 8 notas propias y 4 ajenas, todas empatadas
    ids = d.entrenamiento(0)
    assert cc.medir_entrenamiento(d, ids, q, n) == {"1": 0.0, "3": 0.0, "10": 0.0}
    q, n = torch.zeros(len(d.ids_q), len(d.ids_q)), torch.zeros(len(d.ids_n), len(d.ids_q))
    for i in d.ids_q:
        q[d.sitio_q[i], d.sitio_q[i]] = 1.0
        for x in d.notas_de[i]:
            n[d.sitio_n[x], d.sitio_q[i]] = 1.0
    assert cc.medir_entrenamiento(d, ids, q, n)["1"] == 100.0 and set(cc.medir_parte(d, 1, q, n)["memoria-2"]["puestos"]) == {1}


def test_de_punta_a_punta(d, tmp_path, monkeypatch):
    raiz, trabajo = tmp_path / "repo", tmp_path / "trabajo"
    salida = raiz / "salida"
    salida.mkdir(parents=True)
    _git(raiz, "init", "-q")
    _git(raiz, "commit", "-q", "--allow-empty", "-m", "x")
    brazos = {b: _brazo(b, d)[0] for b in cc.BRAZOS}
    monkeypatch.setattr(bs, "TASAS", {b: 1e-2 for b in cc.BRAZOS})
    for b, x in brazos.items():
        cc.entrenar_brazo(b, x, d, salida, trabajo, (0, 1), EPOCAS, 8)
    corridas = {b: cc.leer_corridas(salida, b, 3, (0, 1)) for b in cc.BRAZOS}
    for x in corridas.values():
        for r in x.values():
            assert len(r["perdida"]) == 3 and set(r["medida"]) == {"0", "1", "3"} == set(r["entrenamiento"]) and set(r["sha256_pesos"]) == {"1", "3"}
    assert corridas["B"][0, 0]["perdida"][-1] < corridas["B"][0, 0]["perdida"][0]
    marca = {k: cc.medir_parte(d, k, brazos["A"].q, brazos["A"].n) for k in range(3)}
    assert all(corridas[b][p, s]["medida"]["0"] == marca[p] for b in "AB" for p in range(3) for s in (0, 1))  # la época 0 es la marca

    def juzgar(_q, notas):
        return [float(len(x)) for x in notas]

    cb = {"brazo": "B", "semillas": {str(s): cc.cascada(d, {p: corridas["B"][p, s]["medida"]["3"] for p in range(3)}, juzgar, {}) for s in (0, 1)}}
    r = ca.analizar(d, marca, corridas, cc.cascada(d, marca, juzgar, {}), cb)
    assert set(r["lecturas"]["mejora"]) == {"A", "B", "C", cc.CASCADA} and "nan " not in ca.a_markdown(json.loads(json.dumps(r)))
    assert all(v == 0 for v in (r["selectores"][cc.MARCA]["total"][f"dif_{k}"]["puntos"] for k in cc.CORTES))

    # control de daño: elección confirmada en git, una sola vez, y los pesos guardados dan lo mismo que la pieza recién entrenada
    banco = BancoDiminuto()
    for b, preparar in (("C", _sec), ("A", None)):
        for f in ("eleccion.json", "diagnostico"):
            assert not (salida / f).exists()
        if b == "A":
            def preparar(t, _q):
                return normalize(torch.randn(len(t), 32, generator=torch.Generator().manual_seed(len(t))), dim=-1)
        e = cc.entrenar_final(b, 3, brazos[b], d, salida, trabajo, (0, 1), 8)
        esperado = (lambda q, n: (q @ n.T))(*cc.codificar_nuevos(brazos[b], preparar, banco.preguntas, banco.textos))
        with pytest.raises(RuntimeError, match="no está confirmado"):
            en.leer_eleccion(raiz, salida, trabajo)
        _git(raiz, "add", "salida/eleccion.json")
        _git(raiz, "commit", "-q", "-m", "elección")
        cc.medir_diagnostico(banco, en.leer_eleccion(raiz, salida, trabajo), brazos[b], preparar, salida, trabajo)
        regs = [json.loads(l) for l in (salida / "diagnostico" / "posiciones" / f"{b}-final-s1.jsonl").read_text().splitlines()]
        assert regs == banco.de_matriz(esperado) and len(e["sha256_pesos"]) == 2
        with pytest.raises(RuntimeError, match="una sola vez"):
            en.leer_eleccion(raiz, salida, trabajo)
        with pytest.raises(FileExistsError):
            cc.medir_diagnostico(banco, e, brazos[b], preparar, salida, trabajo)
        with pytest.raises(RuntimeError, match="ya se abrió"):
            cc.entrenar_final(b, 3, brazos[b], d, salida, trabajo, (0, 1), 8)
        puestos = [ca.sa.cargar(f"{b}-final-s{s}", banco.pares, salida / "diagnostico") for s in (0, 1)]
        r["dano"] = ca.dano(puestos, {"p1": [1, 14], "p2": [2, 3]}, banco.comparte)
        assert "No rompe lo literal" in ca.a_markdown(json.loads(json.dumps(r)), e)
        (salida / "eleccion.json").unlink()
        (salida / "diagnostico").rename(tmp_path / f"diagnostico-{b}")


def test_no_rompe_lo_literal():
    comparte = {f"p{k}": k < 20 for k in range(40)}
    marca = {i: [1, 1] for i in comparte}
    x = {i: [9, 1] if i in ("p0", "p1") else [1, 1] for i in comparte}
    y = x | {"p2": [9, 1]}
    assert ca.dano([x], marca, comparte)["no_rompe_lo_literal"] and not ca.dano([y], marca, comparte)["no_rompe_lo_literal"]  # 5 puntos sí; 7,5 no
