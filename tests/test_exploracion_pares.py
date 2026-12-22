"""Examen de pares opuestos: preguntas, copia ciega, selección, personas espejo, corridas (modelo diminuto) y lecturas."""

import copy
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_envoltorio as ce  # noqa: E402
import correr_pares as cp  # noqa: E402
import pares_analisis as pa  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import brazos, plantillas  # noqa: E402
from memoria_interna.atencion import Filtro  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from tests.toy import Toy, embeddings_falsos  # noqa: E402

P1, P2 = pe.PERSONAS
SIN_FIN = SimpleNamespace(agotado=lambda: False)


@pytest.fixture(scope="module")
def datos():
    return pe.leer(pe.CANDIDATAS)


@pytest.fixture(scope="module")
def reparto(datos):
    return pe.repartir(datos, pe.elegir([p["id"] for p in datos["pares"]], _todas(datos)))


def _todas(datos, fallos=()):
    return {(p["id"], m): (p["id"], m) not in fallos for p in datos["pares"] for m in pe.MITADES}


# --- candidatas y comprobación automática ---


def test_las_candidatas_pasan_todas_las_comprobaciones(datos):
    r = pe.comprobar(datos)
    assert (r["pares"], r["pasan"], r["por_par"], r["generales"]) == (260, 260, {}, [])
    assert r["temas"] >= 20 and max(Counter(p["tema"] for p in datos["pares"]).values()) <= 13


@pytest.mark.parametrize(("cambio", "aviso"), [
    ({"nota_x": "I like tea."}, "3 palabras"),
    ({"nota_x": "I like tea in the evening. I also like coffee in the morning."}, "una sola frase"),
    ({"nota_x": "People in this town like to drink tea in the evening."}, "primera persona"),
    ({"opciones": ["a one", "a one", "b two", "c three"]}, "4 opciones"),
    ({"correcta_y": 0}, "dos opciones distintas"),
    ({"opciones": ["one two three four five six seven", "one", "two", "six"]}, "largo desigual"),
])
def test_un_par_malo_no_pasa(datos, cambio, aviso):
    assert any(aviso in f for f in pe.fallos_del_par(datos["pares"][0] | cambio))


def test_palabras_compartidas_entre_nota_y_opcion():
    assert pe.compartidas("I smoked it for hours.", "Smoking hot ribs") and pe.compartidas("Two boxes of berries.", "A berry box")
    assert pe.compartidas("My photographs matter to me.", "A photo album")
    assert not pe.compartidas("I would like the one with my name.", "The one I would like")


def test_duplicados_y_sesgo_de_largo_se_detectan(datos):
    d = copy.deepcopy(datos)
    d["pares"][1]["nota_x"] = d["pares"][0]["nota_x"].upper().replace("I", "i")
    assert any("notas repetidas" in g for g in pe.comprobar(d)["generales"])
    d = copy.deepcopy(datos)
    for p in d["pares"]:
        p["opciones"][p["correcta_x"]] += " with so much more detail"
    assert any("más larga" in g for g in pe.comprobar(d)["generales"])
    assert pe.p_binomial_superior(0, 5) == 1 and pe.p_binomial_superior(5, 5) == 1 / 32


# --- copia ciega ---


def test_la_copia_ciega_no_trae_clave_y_la_clave_la_resuelve(datos):
    entradas, clave = pe.copia_ciega(datos)
    assert entradas == pe.leer(pe.CIEGAS) and clave == pe.leer(pe.CLAVE)  # los archivos están al día
    assert len(entradas) == 520 == len({e["id"] for e in entradas}) and set(clave) == {e["id"] for e in entradas}
    assert all(set(e) == {"id", "nota", "pregunta", "opciones"} and list(e["opciones"]) == list("ABCD") for e in entradas)
    texto, pares = pe.CIEGAS.read_text(), {p["id"]: p for p in datos["pares"]}
    assert not any(i in texto for i in pares)
    for e in entradas:
        k = clave[e["id"]]
        p = pares[k["par"]]
        assert e["nota"] == p[f"nota_{k['mitad']}"] and e["pregunta"] == p["pregunta"]
        assert e["opciones"][k["correcta"]] == p["opciones"][p[f"correcta_{k['mitad']}"]]
    assert {(k["par"], k["mitad"]) for k in clave.values()} == {(i, m) for i in pares for m in pe.MITADES}


def test_los_rechazos_admiten_el_par_o_el_id_opaco(datos):
    clave = pe.leer(pe.CLAVE)
    opaco = next(iter(clave))
    assert pe.rechazados(datos, ["par001", opaco], clave) == {"par001", clave[opaco]["par"]}
    with pytest.raises(ValueError, match="desconocidos"):
        pe.rechazados(datos, ["par999"], clave)


# --- selección ---


def test_solo_entran_pares_con_las_dos_mitades_de_b(datos):
    ids = [p["id"] for p in datos["pares"]]
    fallos = {(i, "x") for i in ids[:50]} | {(i, "y") for i in ids[40:100]}
    elegidos = pe.elegir(ids, _todas(datos, fallos))
    assert elegidos == ids[100:]  # quedan justo 160
    assert pe.elegir(ids, _todas(datos, fallos | {(ids[200], "y")})) is None  # 159: se para
    completa = pe.elegir(ids, _todas(datos))
    assert len(set(completa)) == 160 and completa == pe.elegir(ids[::-1], _todas(datos))
    with pytest.raises(ValueError, match="faltan o sobran"):
        pe.elegir(ids[1:], _todas(datos))


def test_la_seleccion_usa_el_mismo_primer_orden_en_las_dos_mitades(datos):
    x, y = (pe.items_seleccion(datos, {"par001", "par002", "par003"}, m) for m in pe.MITADES)
    assert len(x) == 3 and all(a.opciones == b.opciones and a.correcta != b.correcta for a, b in zip(x, y))


# --- personas espejo y segundo orden ---


def test_las_dos_personas_solo_difieren_en_las_notas_del_examen(datos, reparto):
    a, b = (pe.notas_de(datos, reparto, p) for p in pe.PERSONAS)
    assert len(a) == len(b) == 200 and [u.id for u in a] == [u.id for u in b]  # mismas notas en el mismo sitio
    distintas = {u.id for u, v in zip(a, b) if u.preferencia != v.preferencia}
    assert distintas == {s["id"] for s in reparto["pares"]} and len(distintas) == 160
    pares = {p["id"]: p for p in datos["pares"]}
    assert all({u.preferencia, v.preferencia} == {pares[u.id]["nota_x"], pares[u.id]["nota_y"]} for u, v in zip(a, b) if u.id in distintas)
    assert Counter(s["x"] for s in reparto["pares"]) == {P1: 80, P2: 80}


def test_opciones_en_el_mismo_orden_letras_balanceadas_y_otro_orden(datos, reparto):
    a, b = (pe.items_examen(datos, reparto, p) for p in pe.PERSONAS)
    assert len(a) == 160 and all((i.id_nota, i.texto, i.opciones) == (j.id_nota, j.texto, j.opciones) and i.correcta != j.correcta for i, j in zip(a, b))
    assert all(Counter(i.correcta for i in c) == dict.fromkeys(range(4), 40) for c in (a, b))
    primero = {m: {i.id_nota: i for i in pe.items_seleccion(datos, {i.id_nota for i in a}, m)} for m in pe.MITADES}
    quien = {s["id"]: s for s in reparto["pares"]}
    por_mitad = {m: Counter() for m in pe.MITADES}
    for p, items in zip(pe.PERSONAS, (a, b)):
        for i in items:
            m = pe.mitad_de(quien[i.id_nota], p)
            antes = primero[m][i.id_nota]
            assert sorted(antes.opciones) == sorted(i.opciones) and antes.correcta != i.correcta
            assert antes.opciones[antes.correcta] == i.opciones[i.correcta]  # la clave sigue apuntando a la misma opción
            por_mitad[m][i.correcta] += 1
    assert all(c == dict.fromkeys(range(4), 40) for c in por_mitad.values())


def test_b_ajena_sale_de_otro_par_y_otro_tema(datos, reparto):
    tema, elegidos = {p["id"]: p["tema"] for p in datos["pares"]}, {s["id"] for s in reparto["pares"]}
    for i in elegidos:
        otro, mitad, texto = pe.nota_de_otro_par(datos, reparto, i)
        assert otro in elegidos and tema[otro] != tema[i] and texto == next(p for p in datos["pares"] if p["id"] == otro)[f"nota_{mitad}"]


# --- corridas con el modelo diminuto ---


@pytest.fixture(scope="module")
def ex(datos, reparto):
    pl = next(p for p in plantillas.CANDIDATAS if p.nombre == "asistente-a")
    cod = SimpleNamespace(documentos=embeddings_falsos, consulta=embeddings_falsos)
    filtro = Filtro(k=4, umbral=None, puntaje="coseno", capas=frozenset({0, 1}))
    return cp.Examen(modelo_diminuto(torch.float32), Toy(), pl, datos, reparto, cod, 10, filtro)


def test_las_memorias_reales_del_examen_pasan_su_control(ex):
    assert cp.control_personas(ex) == {"fallos": [], "pasa": True}
    assert ex.recs[P1].almacen.hueco == ex.recs[P2].almacen.hueco == ex.hueco
    assert ex.hueco == max(n.fin - n.inicio for r in ex.recs.values() for n in r.almacen.notas)


def test_sin_la_nota_exacta_ni_c_ni_e_la_tienen(ex):
    item = ex.items(cp.Corrida("E", P1))[7]
    for tipo, n in (("C", 200), ("C-sin", 199), ("E", 200), ("E-sin", 199)):
        brazo, rec, extra = ex.recursos(cp.Corrida(tipo, P1), item)
        ids = rec.buscador.ids if brazo == "C" else {x.id for x in rec.almacen.notas}
        assert len(ids) == n == extra["n_notas"] and (item.id_nota in ids) == (n == 200)
        assert brazo == "C" or rec.almacen.hueco == ex.hueco
    assert item.id_nota not in ex.responder(cp.Corrida("C-sin", P1), item)["recuperadas"]


def test_a_y_b_ajena_dan_lo_mismo_en_las_dos_mitades_y_b_no(ex, tmp_path):
    corridas = [c for c in cp.CONTROLES] + [cp.Corrida("B", p) for p in pe.PERSONAS]
    assert ce.correr(ex, corridas, tmp_path, lambda c: "h", SIN_FIN) == 0
    for t in ("A", "B-ajena"):
        r = cp.control_mitades({p: cp.leer(cp.Corrida(t, p), tmp_path) for p in pe.PERSONAS})
        assert r == {"pares": 160, "respuestas_distintas": 0, "pares_exactos": 0, "dif_max": 0.0, "pasa": True}
    b = {p: cp.leer(cp.Corrida("B", p), tmp_path) for p in pe.PERSONAS}
    assert cp.control_mitades(b)["dif_max"] > 0
    a, c = (ex.items(cp.Corrida("B", p))[0] for p in pe.PERSONAS)
    pares = {p["id"]: p for p in ex.datos["pares"]}
    assert {brazos._textos_de("B", i, ex.recs[p])[0] for i, p in ((a, P1), (c, P2))} == {pares[a.id_nota]["nota_x"], pares[a.id_nota]["nota_y"]}


def test_el_control_falla_si_una_respuesta_cambia():
    reg = lambda i, e, ok: {"par": f"p{i}", "elegido": e, "acierto": ok, "logprobs": [0.0]}  # noqa: E731
    a = [reg(i, 0, True) for i in range(160)]
    b = [reg(i, 0, False) for i in range(159)] + [reg(159, 1, True)]
    r = cp.control_mitades({P1: a, P2: b})
    assert not r["pasa"] and (r["respuestas_distintas"], r["pares_exactos"]) == (1, 1)


# --- selección guardada y guardas ---


def _escribir_seleccion(datos, salida, malos=()):
    for c in cp.SELECCION:
        c.ruta(salida).parent.mkdir(parents=True, exist_ok=True)
        c.ruta(salida).write_text("".join(json.dumps({"par": p["id"], "acierto": p["id"] not in malos}) + "\n" for p in datos["pares"]))


def test_cerrar_la_seleccion_guarda_lista_y_huella(datos, tmp_path):
    ids, huellas = [p["id"] for p in datos["pares"]], {"candidatas.json": "a", "rechazados.json": "b"}
    _escribir_seleccion(datos, tmp_path, malos=ids[:101])
    assert not cp.cerrar_seleccion(datos, ids, tmp_path, huellas) and not (tmp_path / "seleccion.json").exists()
    with pytest.raises(RuntimeError, match="no hay selección"):
        cp.cargar_seleccion(tmp_path, huellas)
    _escribir_seleccion(datos, tmp_path)
    assert cp.cerrar_seleccion(datos, ids, tmp_path, huellas)
    r, huella = cp.cargar_seleccion(tmp_path, huellas)
    assert len(r["pares"]) == 160 and huella == (tmp_path / "seleccion.sha256").read_text().strip()
    with pytest.raises(RuntimeError, match="otras candidatas"):
        cp.cargar_seleccion(tmp_path, huellas | {"rechazados.json": "c"})
    (tmp_path / "seleccion.json").write_text((tmp_path / "seleccion.json").read_text() + " ")
    with pytest.raises(RuntimeError, match="SHA-256"):
        cp.cargar_seleccion(tmp_path, huellas)


def test_la_seleccion_solo_responde_b(datos):
    pl = next(p for p in plantillas.CANDIDATAS if p.nombre == "asistente-a")
    s = cp.Seleccion(modelo_diminuto(torch.float32), Toy(), pl, datos, ["par001", "par005"])
    assert all(r.buscador is None and r.almacen is None and set(r.textos) == {"par001", "par005"} for r in s.recs.values())
    c = cp.SELECCION[1]
    item = s.items(c)[0]
    assert brazos._textos_de("B", item, s.recs["y"]) == [datos["pares"][0]["nota_y"]] and s.responder(c, item)["tipo"] == "seleccion"


def test_el_examen_no_corre_sin_controles_ni_sin_revision(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="controles"):
        cp.exigir_controles(tmp_path, "c", "s")
    monkeypatch.setattr(cp.entorno, "id_vm", lambda: "vm")
    (tmp_path / "controles.json").write_text(json.dumps({"pasa": True, "codigo": "c", "seleccion": "s", "vm": "vm"}))
    cp.exigir_controles(tmp_path, "c", "s")
    with pytest.raises(RuntimeError, match="controles"):
        cp.exigir_controles(tmp_path, "c", "otra")
    monkeypatch.setattr(pe, "RECHAZADOS", tmp_path / "rechazados.json")
    with pytest.raises(RuntimeError, match="revisión"):
        cp.huellas_de_entrada()


def test_la_maquina_es_una_de_las_declaradas_con_las_versiones_oficiales():
    v = {p: "1" for p in cp.entorno.PAQUETES}
    oficial = ({"gpu": "NVIDIA L4", "cuda": "13.2", "torch": "2"}, v)
    a100 = {"gpu": "NVIDIA A100-SXM4-40GB", "cuda": "13.2", "torch": "2"}
    assert cp.diferencias_de_maquina(oficial, a100, v) == []
    assert cp.diferencias_de_maquina(oficial, a100 | {"gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}, v) == []
    assert cp.diferencias_de_maquina(oficial, a100 | {"gpu": "NVIDIA L4"}, v) == []
    assert "gpu" in cp.diferencias_de_maquina(oficial, a100 | {"gpu": "Tesla T4"}, v)[0]
    assert "gpu" in cp.diferencias_de_maquina(oficial, a100 | {"gpu": None}, v)[0]
    assert len(cp.diferencias_de_maquina(oficial, a100 | {"cuda": "12"}, v | {"numpy": "2"})) == 2


# --- lecturas ---


def _x(**pares_exactos):
    """Cada corrida acierta las dos mitades en los primeros n pares y solo una en el resto (misma respuesta)."""
    out = {}
    for t in pa.TIPOS:
        n = pares_exactos.get(t.replace("-", "_"), 0)
        ac = np.array([[True, i < n] for i in range(160)])
        out[t] = {"acierto": ac, "elegido": np.array([[0, 1 if i < n else 0] for i in range(160)])}
    out["C"]["trae_la_nota"] = np.array([[i < 120, i < 40] for i in range(160)])  # 160 de 320
    return out


def test_lecturas_declaradas():
    r = pa.analizar(_x(B=112, C=80, E=96, E_sin=24, C_sin=10))
    assert r["util"] == {"pares": 70.0, "si": True} and r["limpio"]["si"]  # 24 de 160 = 15 %, justo en el límite
    assert r["usa_la_nota"]["E"]["puntos"] == 45 and r["usa_la_nota"]["E"]["si"] and r["usa_la_nota"]["C"]["si"]
    assert r["e_frente_a_c"]["puntos"] == 10 and r["e_frente_a_c"]["resultado"] == "E gana"
    assert all(c["pasa"] for c in r["control_del_codigo"].values())
    assert r["metricas"]["preguntas"]["A"][0] == 0.5 and r["metricas"]["cambia"]["E"][0] == 0.6
    assert r["vale"] and "| E − C | +10.0" in pa.a_markdown(r) and "no vale" not in pa.a_markdown(r)


def test_lecturas_en_contra():
    r = pa.analizar(_x(B=111, C=96, E=80, E_sin=25, A=1))
    assert not r["util"]["si"] and not r["limpio"]["si"] and r["e_frente_a_c"]["resultado"] == "E pierde"
    assert not r["control_del_codigo"]["A"]["pasa"] and "HAY UN ERROR" in pa.a_markdown(r) and "no vale" in pa.a_markdown(r)
    assert pa.analizar(_x(C=80, E=95))["e_frente_a_c"]["resultado"] == "sin diferencia demostrada"  # +9,4


@pytest.mark.parametrize(("exactos", "aviso"), [({"B": 111}, "NO es útil"), ({"B": 112, "C_sin": 25}, "NO es limpio")])
def test_poco_util_o_no_limpio_anulan_con_el_mismo_aviso(exactos, aviso):
    r = pa.analizar(_x(**exactos))
    md = pa.a_markdown(r)
    assert not r["vale"] and aviso in md and md.count(pa.ANULADO) == 1
    assert "| E − C |" in md  # las lecturas quedan, como información


def test_recuperacion_de_c():
    r = pa.analizar(_x(B=112, C=80))
    # la primera persona acierta siempre; la segunda, en los pares 0–79. Con la nota: 120 + 40 aciertos de 160; sin ella: 40 + 40 de 160
    assert r["recuperacion_de_c"] == {"preguntas": 320, "trae": 50.0, "acierto": {"la trae": {"n": 160, "pct": 100.0}, "no la trae": {"n": 160, "pct": 50.0}}}
    assert "recupera la nota exacta en 50.0 % de las 320 preguntas" in pa.a_markdown(r)
    x = _x(C=80)
    x["C"]["trae_la_nota"][:] = True
    assert pa.recuperacion_de_c(x["C"])["acierto"]["no la trae"] == {"n": 0, "pct": None} and "–" in pa.a_markdown(pa.analizar(x))


def test_cargar_alinea_por_par_y_lee_las_recuperadas(tmp_path):
    for t in pa.TIPOS:
        for k, p in enumerate(pe.PERSONAS):
            c = cp.Corrida(t, p)
            c.ruta(tmp_path).parent.mkdir(parents=True, exist_ok=True)
            regs = [{"par": f"par{i:03d}", "acierto": i < 5, "elegido": 0, "recuperadas": [f"par{i:03d}"] if i < 7 + k else ["par999"]} for i in range(160)]
            c.ruta(tmp_path).write_text("".join(json.dumps(r) + "\n" for r in (regs[::-1] if k else regs)))
    x = pa.cargar(tmp_path)
    assert x["C"]["trae_la_nota"].sum(axis=0).tolist() == [7, 8] and x["E"]["acierto"].all(axis=1).sum() == 5


def test_los_rechazos_de_la_revision(datos):
    fuera = pe.leer(pe.RECHAZADOS)["rechazados"]
    assert len(set(fuera)) == 9 and len(cp.aprobados_de(datos)) == 251 and not set(fuera) & set(cp.aprobados_de(datos))


def test_el_bootstrap_remuestrea_pares():
    x = _x(E=80)
    lo, hi = pa.analizar(x)["metricas"]["pares"]["E"][1:]
    assert abs((hi - lo) - 2 * 1.96 * (0.25 / 160) ** 0.5) < 0.01  # error típico con n = 160 pares, no 320 preguntas
