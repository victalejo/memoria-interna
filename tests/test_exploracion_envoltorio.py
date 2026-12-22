"""Experimento del envoltorio: memorias, condiciones, traza, evaluador y lecturas, con el modelo diminuto."""

import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_envoltorio as ce  # noqa: E402
import envoltorio_analisis as ea  # noqa: E402
import envoltorio_memoria as em  # noqa: E402
import envoltorio_traza as et  # noqa: E402
from memoria_interna import atencion, brazos, congelar, plantillas  # noqa: E402
from memoria_interna.atencion import Filtro  # noqa: E402
from memoria_interna.examen import Item  # noqa: E402
from memoria_interna.lectura import logits_con_memoria  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from memoria_interna.prefeval import Unidad  # noqa: E402
from tests.toy import embeddings_falsos  # noqa: E402

FILTRO = Filtro(k=4, umbral=None, puntaje="coseno", capas=frozenset({0, 1}))


class Tok:
    """Palabras y signos; junta «."» y «""» en un token, como hace el de Gemma."""

    bos_token_id = 1

    def __call__(self, texto, add_special_tokens=False, return_offsets_mapping=False):
        trozos = list(re.finditer(r'\."+| ?"+|\n| ?\w+|.', texto))
        out = {"input_ids": [2 + sum(map(ord, t.group())) % 120 for t in trozos]}
        return out | ({"offset_mapping": [t.span() for t in trozos]} if return_offsets_mapping else {})


def _unidades(p):
    # la primera nota de d2 es más larga que cualquiera de d1
    extra = {("d2", 0): " and many many more words in this one"}
    return tuple(Unidad(f"tema{i % 3}:{p}{i}", f"tema{i % 3}", f"I like {p} thing {i}{extra.get((p, i), '')}.", f"Which thing {i}?",
                        (f"good {i}", f"bad {i}", f"meh {i}", f"odd {i}")) for i in range(9))


@pytest.fixture(scope="module")
def ctx():
    modelo, tok = modelo_diminuto(torch.float32), Tok()
    pl = next(p for p in plantillas.CANDIDATAS if p.nombre == "asistente-a")
    us = {p: _unidades(p) for p in ce.PERSONAS}
    prep = lambda p, b: brazos.preparar(modelo, tok, pl, us[p], brazos=b, semilla=7, codificar_docs=embeddings_falsos,  # noqa: E731
                                        codificar_consulta=embeddings_falsos, n_notas_c=3)
    cl = {p: {u.id: em.clasificar(tok, u.preferencia) for u in us[p]} for p in us}
    items = {p: [Item(f"{p}:T1:{u.id}", p, "T1", u.pregunta, u.opciones, i % 4, u.id, True) for i, u in enumerate(us[p])] for p in us}
    return ce.Contexto({p: prep(p, set()) for p in us}, {p: prep(p, {"C"}) for p in us}, {p: prep(p, {"E"}).almacen for p in us},
                       {p: {i: x[1] for i, x in d.items()} for p, d in cl.items()}, {p: {i: x[0] for i, x in d.items()} for p, d in cl.items()},
                       FILTRO, lambda c: items[c.persona])


# --- clases de token ---


def test_clases_con_tokens_mixtos():
    ids, c = em.clasificar(Tok(), "I like tea.")
    # I| told| you| earlier|:| "|I| like| tea|."|\n
    assert c.tolist() == [0] * 6 + [1] * 3 + [2] * 2 and len(ids) == 11
    assert em.clasificar(Tok(), '"I like tea.')[1].tolist() == [0] * 6 + [1] * 3 + [2] * 2  # «""» cuenta como prefijo


def test_un_token_mixto_con_letras_es_error():
    class Malo(Tok):
        def __call__(self, texto, **k):
            s = super().__call__(texto, **k)
            s["offset_mapping"] = s["offset_mapping"][:5] + [(19, 23)] + s["offset_mapping"][7:]
            return s

    with pytest.raises(ValueError, match="mixto"):
        em.clasificar(Malo(), "I like tea.")


# --- control 2: memorias ---


def _columnas(al, clases, quitar):
    return torch.tensor([n.inicio + j for n in al.notas for j, x in enumerate(clases[n.id].tolist()) if x not in quitar])


def test_quitar_cero_columnas_da_m0_bit_a_bit(ctx):
    m0 = ctx.m0["d1"]
    r = em.recortar(m0, ctx.clases["d1"], em.QUITAR["M0"])
    assert (r.notas, r.hueco, r.largo_pre) == (m0.notas, m0.hueco, m0.largo_pre)
    assert ce._iguales(r, m0, slice(None), slice(None))
    ask = torch.arange(20) + 5
    pre = ctx.bases["d1"].ids_pre
    m = ctx.bases["d1"].modelo
    assert torch.equal(logits_con_memoria(m, pre, ask, r, FILTRO), logits_con_memoria(m, pre, ask, m0, FILTRO))


@pytest.mark.parametrize("memoria", ["M1", "M2"])
def test_quitar_columnas_no_altera_las_que_quedan(ctx, memoria):
    m0, r = ctx.m0["d1"], em.recortar(ctx.m0["d1"], ctx.clases["d1"], em.QUITAR[memoria])
    col = _columnas(m0, ctx.clases["d1"], em.QUITAR[memoria]).to(m0.llaves[0].device)
    assert r.hueco == m0.hueco and [n.id for n in r.notas] == [n.id for n in m0.notas]
    assert r.total_tokens() == len(col) < m0.total_tokens() and ce._iguales(r, m0, slice(None), col)
    assert r.notas[-1].fin == r.total_tokens()


def test_quitar_notas_no_altera_las_que_quedan_y_repone_el_hueco(ctx):
    m0 = ctx.m0["d2"]
    larga = m0.notas[0].id  # la más larga: sin reponer, el hueco bajaría
    assert m0.sin_notas({larga}).hueco < m0.hueco
    for m in em.QUITAR:
        r = em.sin_notas_con_hueco(ctx.memoria("d2", m), {larga}, m0.hueco)
        assert r.hueco == m0.hueco and larga not in {n.id for n in r.notas} and len(r.notas) == len(m0.notas) - 1
        sin = replace(m0, notas=m0.notas[1:])
        col = _columnas(sin, ctx.clases["d2"], em.QUITAR[m]).to(m0.llaves[0].device)
        assert ce._iguales(r, m0, slice(None), col)


# --- condiciones ---


def _corrida(cond, brazo="E", persona="d1", memoria="M0"):
    return ce.Corrida(brazo, persona, "T1", None if brazo == "C" else memoria, cond)


@pytest.mark.parametrize(("cond", "n", "de"), [("a", 9, "d1"), ("b", 8, "d1"), ("c", 6, "d1"), ("d", 9, "d2"), ("e", 6, "d2")])
def test_condiciones(ctx, cond, n, de):
    item = ctx.items(_corrida(cond))[4]  # tema1:d14
    al = ctx.almacen(_corrida(cond), item)
    ids = {x.id for x in al.notas}
    assert len(ids) == n and all(i.split(":")[1].startswith(de) for i in ids)
    assert al.hueco == ctx.m0["d1"].hueco  # siempre el de la persona de la pregunta
    assert (item.id_nota in ids) == (cond == "a")
    assert any(em.tema(i) == "tema1" for i in ids) == (cond not in "ce")
    rec = ctx.recursos(_corrida(cond, "C"), item)[1]
    assert set(rec.buscador.ids) == ids
    assert set(ctx.responder(_corrida(cond, "C"), item)["recuperadas"]) <= ids


def test_las_condiciones_de_una_pregunta_no_ensucian_la_siguiente(ctx):
    c, items = _corrida("b"), ctx.items(_corrida("b"))
    for i in (items[0], items[1], items[0]):
        assert i.id_nota not in {n.id for n in ctx.almacen(c, i).notas}
        assert len(ctx.almacen(c, i).notas) == 8


def test_notas_ajenas_mas_largas_que_el_hueco(ctx):
    assert em.mas_largas(ctx.m0["d2"], ctx.hueco["d1"]) == ["tema0:d20"] and em.mas_largas(ctx.m0["d1"], ctx.hueco["d2"]) == []


def test_b_ajena_es_de_la_otra_persona_y_de_otro_tema(ctx):
    c = ce.Corrida("B-ajena", "d1")
    for item in ctx.items(c):
        brazo, rec, extra = ctx.recursos(c, item)
        assert brazo == "B" and extra["nota_ajena"].split(":")[1].startswith("d2") and em.tema(extra["nota_ajena"]) != em.tema(item.id_nota)
        assert brazos._textos_de("B", item, rec) == [ctx.bases["d2"].textos[extra["nota_ajena"]]]
        assert ctx.recursos(c, item)[2] == extra  # semilla fija


def test_e_en_a_es_el_brazo_congelado(ctx):
    item = ctx.items(_corrida("a"))[2]
    rec = replace(ctx.bases["d1"], almacen=ctx.m0["d1"], filtro=FILTRO)
    assert ctx.responder(_corrida("a"), item)["logprobs"] == list(brazos.responder("E", item, rec).logprobs)
    assert ctx.responder(_corrida("a", "E0"), item)["logprobs"] == list(brazos.responder("E0", item, rec).logprobs)


# --- control 3: traza ---


@pytest.mark.parametrize("memoria", ["M0", "M1", "M2"])
def test_la_traza_no_cambia_los_logits_y_sus_cuentas_cuadran(ctx, memoria):
    c = ce.Corrida("traza", "d1", "T1", memoria, "a")
    item = ctx.items(c)[3]
    _, rec, _ = ctx.recursos(c, item)
    normal = brazos.logits_ultimo("E", item, rec)
    seleccion = atencion._seleccion
    with et.trazar(ctx.traza(c, item, rec.almacen)) as t:
        trazada = brazos.logits_ultimo("E", item, rec)
    assert torch.equal(normal, trazada) and atencion._seleccion is seleccion
    assert torch.equal(normal, brazos.logits_ultimo("E", item, rec)) and len(t.capas) == 2  # fuera del `with` ya no anota
    filas = len(plantillas.piezas(rec.tokenizador, rec.plantilla, item, []).ids_ask)
    for x in t.capas:
        total, nota, pref, cont, cierre = x["huecos"]
        assert x["k"] == 4 and x["lecturas"] == 4 * filas and total == 4 * 4 * filas
        assert pref + cont + cierre == total and 0 <= nota <= total
        assert sum(x["atencion"][2:]) == pytest.approx(x["atencion"][0]) and 0 < x["atencion"][0] <= x["lecturas"]
        assert (pref == 0) == (memoria != "M0") and (cierre == 0) == (memoria == "M2")
        assert memoria == "M0" or x["copias"] == 0
    assert sum(et.proporciones(t)[2:]) == pytest.approx(1)


def test_copias_exige_el_mismo_token_del_prefijo_en_cuatro_notas():
    t = et.Traza(torch.ones(10, 5, dtype=torch.float64), torch.tensor([0, 1, 0, 1, 0, 1, 0, -1, -1, -1]), largo_pre=1)
    conserva = torch.zeros(1, 1, 4, 10, dtype=torch.bool)
    conserva[0, 0, 0, [0, 2, 4, 6]] = True  # fila de PRE: no cuenta
    conserva[0, 0, 1, [0, 2, 4, 6]] = True  # cuatro copias
    conserva[0, 0, 2, [0, 1, 2, 4]] = True  # mezcla de dos tokens del prefijo
    conserva[0, 0, 3, [6, 7, 8, 9]] = True  # contenido
    t.anotar(0, conserva, torch.full((1, 1, 4, 12), 0.1))
    assert t.capas[0]["copias"] == 1 and t.capas[0]["lecturas"] == 3 and t.capas[0]["huecos"][0] == 12


# --- control 4 ---


def test_diferencias_del_prefijo(ctx):
    m0 = ctx.m0["d1"]
    base = em.diferencias_del_prefijo(m0, ctx.clases["d1"], ctx.ids["d1"])
    assert len(base) == 4 and all(f["k_abs"] < 1e-4 and f["v_rel"] < 1e-4 for f in base)  # las notas no se ven entre sí
    llaves = [k.clone() for k in m0.llaves]
    llaves[2][0, m0.notas[3].inicio + 1, 0] += 5
    f = em.diferencias_del_prefijo(replace(m0, llaves=tuple(llaves)), ctx.clases["d1"], ctx.ids["d1"])
    assert f[2]["k_abs"] == pytest.approx(5, abs=1e-3) and not f[2]["k_identicas"] and f[1] == base[1]


# --- evaluador ---


class _Reloj:
    def __init__(self, n):
        self.n = n

    def agotado(self):
        self.n -= 1
        return self.n < 0


def test_se_reanuda_sin_repetir_y_no_mezcla_configuraciones(ctx, tmp_path):
    cs = [_corrida("b"), _corrida("b", persona="d2")]
    assert ce.correr(ctx, cs, tmp_path, lambda c: "h", _Reloj(5)) == 13
    assert ce.correr(ctx, cs, tmp_path, lambda c: "h", _Reloj(99)) == 0
    for c in cs:
        assert [r["item_id"] for r in ce.leer(c, tmp_path)] == [i.id for i in ctx.items(c)]
    with pytest.raises(ValueError, match="otra configuración"):
        ce.correr(ctx, cs, tmp_path, lambda c: "otro", _Reloj(99))


def test_la_estimacion_corre_solo_la_muestra(ctx, tmp_path):
    assert ce.correr(ctx, [_corrida("a")], tmp_path, lambda c: "h", _Reloj(99), limite=2) == 0
    assert len(ce.leer(_corrida("a"), tmp_path)) == 2


def test_proyeccion_de_unidades():
    r = ce.proyectar({"x": 0.36, "y": 3.6}, {"x": 10_000, "y": 1_000}, tarifa=2.0, gastadas=3.0)
    assert r["horas_restantes"] == pytest.approx(2.0) and r["unidades_totales"] == pytest.approx(7.0) and r["sigue"]
    assert not ce.proyectar({"x": 0.36}, {"x": 10_000}, tarifa=2.0, gastadas=6.1)["sigue"]


def test_numero_de_preguntas_por_bloque():
    n = {b: sum(800 if c.examen == "T2" else 400 for c in cs) // 2 for b, cs in ce.BLOQUES.items()}
    assert n == {"controles": 2000, "e": 5600, "e0": 2000, "c": 2000, "t2": 3200, "traza": 1200}
    todas = [c for cs in ce.BLOQUES.values() for c in cs]
    assert len(set(todas)) == len(todas) and {c.persona for c in todas} == {"d1", "d2"}


def test_se_niega_con_personas_de_prueba(monkeypatch):
    monkeypatch.setattr(ce, "PERSONAS", ("d1", "p1"))
    monkeypatch.setattr(congelar, "verificar_congelado", lambda raiz: "x")
    with pytest.raises(congelar.CongeladoInvalido, match="p1"):
        ce.comprobar_repo(ce.config())


def test_nada_corre_sin_controles_de_este_codigo_y_esta_vm(monkeypatch, tmp_path):
    monkeypatch.setattr(ce, "SALIDA", tmp_path)
    monkeypatch.setattr(ce.entorno, "id_vm", lambda: "vm1")
    with pytest.raises(RuntimeError, match="controles"):
        ce.exigir_controles("c1")
    for datos, ok in (({"pasa": False, "codigo": "c1"}, False), ({"pasa": True, "codigo": "c0"}, False), ({"pasa": True, "codigo": "c1"}, True)):
        ce.escribir("controles.json", datos)
        if ok:
            ce.exigir_controles("c1")
        else:
            with pytest.raises(RuntimeError):
                ce.exigir_controles("c1")
    monkeypatch.setattr(ce.entorno, "id_vm", lambda: "vm2")
    with pytest.raises(RuntimeError, match="otra VM"):
        ce.exigir_controles("c1")


def _regs(n=400, hora="2026-11-29T00:00:00Z"):
    return [{"item_id": str(i), "elegido": i % 4, "logprobs": [-1.0, -2.0], "hora": hora} for i in range(n)]


def test_control_1():
    nuevo = "2026-12-22T00:00:00Z"
    assert ce.comparar_con_oficial(_regs(hora=nuevo), _regs())["pasa"]
    assert not ce.comparar_con_oficial(_regs(), _regs())["pasa"]  # lo oficial consigo mismo
    for cambio in ({"elegido": 9}, {"logprobs": [-1.0, -2.00011]}, {"logprobs": [-1.0, float("nan")]}):
        malos = _regs(hora=nuevo)
        malos[7] |= cambio
        assert not ce.comparar_con_oficial(malos, _regs())["pasa"]
    with pytest.raises(ValueError):
        ce.comparar_con_oficial(_regs(399, nuevo), _regs())


def test_controles_2_y_3_con_el_modelo_diminuto(ctx, monkeypatch):
    assert ce.control_estructura(ctx)["pasa"] and ce.control_traza(ctx, 2) == {"comparadas": 12, "distintas": [], "pasa": True}
    # si la traza alterara el cálculo, el control lo vería
    congelada = atencion.atencion_memoria

    def alterada(*a, **k):
        salida, pesos = congelada(*a, **k)
        return salida * 1.01, pesos

    monkeypatch.setattr(atencion, "atencion_memoria", alterada)
    r = ce.control_traza(ctx, 1)
    monkeypatch.undo()
    atencion.registrar()
    # solo el primero: al salir de `trazar` se registra la función alterada y desde ahí las dos rutas la usan
    assert not r["pasa"] and r["distintas"] == ["M0 d1:T1:tema0:d10"]


def test_los_oficiales_existen_en_el_commit():
    cfg = ce.config()
    for c in ce.BLOQUES["controles"]:
        assert len(ce.oficiales(c, cfg)) == 200


# --- lecturas ---

EST = np.repeat(["d1", "d2"], 200)


def _x(**tasas):
    """Aciertos sintéticos: los primeros n de cada persona."""
    x = {k: 0.5 for k in ["A", "B-ajena", *[f"C-{c}" for c in "abcde"], *[f"E-{m}-{c}" for m in ea.MEMORIAS for c in "abcde"], "E0-M0-a", "E0-M1-a"]}
    x |= {k.replace("_", "-"): v for k, v in tasas.items()}
    return {k: np.tile(np.arange(200) < round(200 * v), 2).astype(float) for k, v in x.items()}


def test_lecturas_nulas():
    r = ea.lecturas(_x(), EST)
    assert not any(d["si"] for k, d in r.items() if k not in ("origen", "aportes"))
    assert not any(d["si"] for g in r["origen"].values() for d in g.values())


def test_lecturas_de_origen():
    r = ea.lecturas(_x(E_M0_a=0.8, E_M0_b=0.65, E_M0_c=0.6, E_M0_e=0.6, C_a=0.6, B_ajena=0.59), EST)
    e = [d["si"] for d in r["origen"]["E-M0"].values()]
    assert e == [True, False, True]  # b − c son 5 puntos: no llega al umbral aunque el intervalo excluya el cero
    assert [d["si"] for d in r["origen"]["C"].values()] == [True, False, False]
    ajena = r["examen premia tener cualquier nota (B-ajena − A)"]
    assert ajena["puntos"] == pytest.approx(9) and not ajena["si"]


def test_lecturas_del_envoltorio():
    r = ea.lecturas(_x(E_M0_a=0.6, E_M1_a=0.7, E_M2_a=0.5, E_M1_e=0.45, E0_M0_a=0.3, E0_M1_a=0.4), EST)
    p, m2 = r["PRINCIPAL aporte(M1) − aporte(M0)"], r["aporte(M2) − aporte(M0)"]
    assert p["puntos"] == pytest.approx(10) and p["si"] and p["ic"][0] > 0
    assert not m2["si"] and m2["empeora"] and r["el cierre lleva información (M1 mejora y M2 empeora)"]["si"]
    assert r["parte del efecto genérico venía del prefijo (e(M1) − e(M0) ≤ −5)"]["si"]
    assert r["las copias explican parte de la caída de E0 (E0-a(M1) − E0-a(M0) ≥ 10)"]["si"]


def test_la_diferencia_de_aportes_es_la_del_bootstrap_del_proyecto():
    rng = np.random.default_rng(3)
    a, b = rng.integers(-1, 2, 400), rng.integers(-1, 2, 400)
    d = ea.diferencia(a, b, EST)
    assert d["puntos"] == pytest.approx(100 * (a - b).mean()) and d["ic"][0] < d["puntos"] < d["ic"][1]


def test_analisis_completo_y_markdown():
    x = _x(E_M0_a=0.7)
    x |= {"B": x["A"], "E0-M0-b": x["A"], "E0-M1-b": x["A"], "E0-M2-a": x["A"], "E0-M2-b": x["A"]}
    regs = lambda v, n: [{"item_id": i, "persona": p, "acierto": bool(a), "correcta": i % 2, "elegido": 0,  # noqa: E731
                          "logprobs": [-1.0 - (i % 7), -2.0]} for i, (p, a) in enumerate(zip(np.repeat(["d1", "d2"], n // 2), v))]
    capa = {"capa": 0, "lecturas": 10, "copias": 3, "huecos": [40.0, 4.0, 20.0, 10.0, 10.0], "atencion": [2.0, 0.5, 1.0, 0.5, 0.5]}
    traza = {m: [r | {"proporciones": [1, 0.005, 0.3, 0.6, 0.1], "capas": [capa | {"huecos": [40.0, float(i % 9), 20.0, 10.0, 10.0]}]}
                 for i, r in enumerate(regs(x["A"], 400))] for m in ea.MEMORIAS}
    t2 = {k: regs(np.tile([1, 0], 400), 800) for k in ["C", *[f"{b}-{m}-a" for b in ("E", "E0") for m in ea.MEMORIAS]]}
    r = ea.analizar({k: regs(v, 400) for k, v in x.items()}, t2, traza)
    t = r["traza"]["M0"]
    assert t["copias_del_mismo_token_del_prefijo"]["fraccion"] == pytest.approx(0.3) and t["huecos"]["prefijo"] == pytest.approx(0.5)
    g = t["acierto_segun_la_nota_correcta"]["huecos"]
    assert g["alta"]["n"] + g["baja"]["n"] == 400 and t["acierto_segun_la_nota_correcta"]["atencion"]["alta"]["n"] == 0
    json.dumps(r)
    md = ea.a_markdown(r)
    assert "PRINCIPAL" in md and "| E-M0 | 70.0 %" in md


def _escribir_todo(salida, cfg):
    for c in (c for b in ce.BLOQUES.values() for c in b):
        ids = [r["item_id"] for r in ce.oficiales(ce.Corrida("E", c.persona, c.examen), cfg)]
        ruta = c.ruta(salida)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text("".join(json.dumps({"item_id": i, "logprobs": [-1.0, -2.0]}) + "\n" for i in ids))


def test_cargar_alinea_y_se_niega_si_falta_algo_o_la_traza_difiere(tmp_path):
    cfg = ce.config()
    _escribir_todo(tmp_path, cfg)
    t1, t2, traza = ea.cargar(tmp_path, cfg)
    assert len(t1) == 3 + 15 + 6 + 5 and len(t2) == 7 and set(traza) == set(ea.MEMORIAS)
    ruta = ce.Corrida("traza", "d2", "T1", "M1", "a").ruta(tmp_path)
    bueno = ruta.read_text()
    ruta.write_text(bueno.replace("-1.0", "-1.5", 1))
    with pytest.raises(ValueError, match="traza de M1"):
        ea.cargar(tmp_path, cfg)
    ruta.write_text("\n".join(bueno.splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="mismas 400"):
        ea.cargar(tmp_path, cfg)


@pytest.mark.skipif(not (RAIZ / "datos/desarrollo/d1.json").exists() or not (RAIZ / ".cache/hf/hub/models--google--gemma-2-2b-it").exists(),
                    reason="necesita d1, d2 y el tokenizador de Gemma en local")
def test_clases_con_el_tokenizador_real():
    from transformers import AutoTokenizer

    from memoria_interna import modelos
    from memoria_interna.ejecucion import unidades_de

    tok = AutoTokenizer.from_pretrained(modelos.GEMMA, revision=modelos.GEMMA_REV, local_files_only=True)
    for p in ce.PERSONAS:
        for u in unidades_de(p, RAIZ):
            ids, c = em.clasificar(tok, u.preferencia)
            assert ids == brazos._ids_nota(tok, u.preferencia).tolist()
            assert (c == em.PREFIJO).sum() == 6 and (c == em.CIERRE).sum() == 2
            contenido = tok.decode([i for i, x in zip(ids, c.tolist()) if x == em.CONTENIDO]).strip()
            assert contenido.strip('."') == u.preferencia.strip('."')
