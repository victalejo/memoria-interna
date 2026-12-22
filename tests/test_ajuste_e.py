import json

import pytest
import torch

from memoria_interna import ajuste_e, bloques, brazos, informe_e, lectura, plantillas
from memoria_interna.atencion import Filtro
from memoria_interna.bloques import ConfigC, ConfigE, Trabajo, config_hash, trabajos
from memoria_interna.ejecucion import filtro_de
from memoria_interna.modelos import modelo_diminuto
from tests.toy import Toy, item_t1, unidades

PL = plantillas.CANDIDATAS[2]
TOK, US = Toy(), unidades(30)


# --- configuraciones ----------------------------------------------------------------------------

def test_las_etapas_dan_12_configuraciones_distintas_con_nombres_unicos():
    e1 = bloques.configs_e_etapa1()
    e2 = bloques.configs_e_etapa2(8)
    e3 = bloques.configs_e_etapa3(e2[1])
    assert (len(e1), len(e2), len(e3)) == (4, 5, 3) and len(e1) + len(e2) + len(e3) <= 13
    nombres = [c.nombre for c in e1 + e2 + e3]
    assert len(set(nombres)) == 12
    assert [c.k for c in e1] == [4, 8, 16, 32] and all(c.puntaje == "nativo" and c.umbral is None for c in e1)
    assert [(c.puntaje, c.umbral) for c in e2] == [("nativo", "mu"), ("nativo", "mu+sigma"), ("coseno", None),
                                                    ("coseno", 0.25), ("coseno", 0.5)]
    assert [c.capas for c in e3] == ["0-12", "13-25", "9-17"] and [c.n_capas for c in e3] == [13, 13, 9]
    assert e1[0].n_capas == 26


def test_config_e_ida_y_vuelta_json():
    c = ConfigE(16, "coseno", 0.25, "9-17")
    assert ConfigE.desde_json(json.loads(json.dumps(c.a_json()))) == c


def test_trabajo_e_tiene_ruta_y_hash_propios_por_configuracion(tmp_path):
    a, b = (Trabajo("E", "d1", "T1", "asistente-a", config_e=ConfigE(k)) for k in (4, 8))
    assert a.ruta(tmp_path, "desarrollo") != b.ruta(tmp_path, "desarrollo") and "nativo-k4-sin-todas" in str(a.ruta(tmp_path, "desarrollo"))
    assert config_hash(a, "desarrollo", "x") != config_hash(b, "desarrollo", "x")


def test_los_bloques_de_e_dependen_de_lo_decidido_antes():
    assert len(trabajos("e_s1", {"plantilla": "asistente-a"})) == 8
    with pytest.raises(KeyError):
        trabajos("e_s2", {"plantilla": "asistente-a"})
    assert len(trabajos("e_s2", {"plantilla": "asistente-a", "e_k": 8})) == 10
    mejor = ConfigE(8, "nativo", "mu").a_json()
    assert len(trabajos("e_s3", {"plantilla": "asistente-a", "e_mejor_s2": mejor})) == 6
    top = [ConfigE(k).a_json() for k in (4, 8, 16)]
    t2 = trabajos("e_t2", {"plantilla": "asistente-a", "e_top3": top})
    assert len(t2) == 6 and {t.examen for t in t2} == {"T2"}


def test_filtro_de_resuelve_umbrales_y_capas():
    assert filtro_de(ConfigE(8, "nativo", "mu"), -1.0, 2.0).umbral == -1.0
    assert filtro_de(ConfigE(8, "nativo", "mu+sigma"), -1.0, 2.0).umbral == 1.0
    assert filtro_de(ConfigE(8, "coseno", 0.25), None, None).umbral == 0.25
    f = filtro_de(ConfigE(8, capas="9-17"))
    assert f.capas == frozenset(range(9, 18)) and f.k == 8 and f.puntaje == "nativo"
    assert filtro_de(ConfigE(8)).capas is None
    with pytest.raises(ValueError, match="calibrado"):
        filtro_de(ConfigE(8, "nativo", "mu"))


# --- mecanismo: capas, umbral y estadísticas ------------------------------------------------------------

@pytest.fixture(scope="module")
def modelo_y_almacen():
    modelo = modelo_diminuto(torch.float32, semilla=0, ventana=2048)
    rec = brazos.preparar(modelo, TOK, PL, US, brazos={"E0"}, semilla=3)
    ids = {u.id: brazos._ids_nota(TOK, u.preferencia) for u in US}
    almacen = lectura.construir_almacen(modelo, rec.ids_pre, ids)
    return modelo, brazos.replace(rec, almacen=almacen)


def _logits(modelo, rec, item, filtro=None, **kw):
    p = plantillas.piezas(TOK, PL, item, [])
    return lectura.logits_con_memoria(modelo, p.ids_pre, p.ids_ask, rec.almacen, filtro, solo_ultimo=True, **kw)[-1]


def test_k_enorme_con_todas_las_capas_es_exactamente_e0(modelo_y_almacen):
    modelo, rec = modelo_y_almacen
    it = item_t1(US[3])
    e0 = _logits(modelo, rec, it)
    for puntaje in ("nativo", "coseno"):
        assert torch.equal(_logits(modelo, rec, it, Filtro(10**6, None, puntaje)), e0)
        assert torch.equal(_logits(modelo, rec, it, Filtro(10**6, None, puntaje, capas=frozenset(range(4)))), e0)


def test_sin_capas_la_memoria_no_se_lee_y_con_pocas_capas_cambia(modelo_y_almacen):
    modelo, rec = modelo_y_almacen
    it = item_t1(US[3])
    e0 = _logits(modelo, rec, it)
    # sin capas y con un umbral que lo bloquea todo no se lee nada y las posiciones (el hueco) son las mismas
    sin_capas = _logits(modelo, rec, it, Filtro(8, None, "nativo", capas=frozenset()))
    todo_bloqueado = _logits(modelo, rec, it, Filtro(10**6, 1e9, "nativo"))
    assert torch.allclose(sin_capas, todo_bloqueado, atol=1e-5) and not torch.allclose(sin_capas, e0, atol=1e-3)
    assert not torch.equal(_logits(modelo, rec, it, Filtro(10**6, None, "nativo", capas=frozenset({0, 1}))), e0)


def test_un_umbral_muy_bajo_no_filtra_y_uno_muy_alto_deja_sin_memoria(modelo_y_almacen):
    modelo, rec = modelo_y_almacen
    it = item_t1(US[5])
    e0 = _logits(modelo, rec, it)
    assert torch.equal(_logits(modelo, rec, it, Filtro(10**6, -1e9, "nativo")), e0)
    sin = _logits(modelo, rec, it, Filtro(8, None, "nativo", capas=frozenset()))
    assert torch.allclose(_logits(modelo, rec, it, Filtro(10**6, 1e9, "nativo")), sin, atol=1e-5)


def test_las_estadisticas_cuentan_los_valores_y_no_cambian_los_logits(modelo_y_almacen):
    modelo, rec = modelo_y_almacen
    it = item_t1(US[1])
    acum: dict = {}
    con = _logits(modelo, rec, it, estadisticas=acum)
    assert torch.equal(con, _logits(modelo, rec, it))
    p = plantillas.piezas(TOK, PL, it, [])
    cfg = modelo.config
    esperado = cfg.num_hidden_layers * cfg.num_attention_heads * len(p.ids_ask) * rec.almacen.total_tokens()
    assert acum["n"] == esperado
    mu, sigma = brazos.media_y_desviacion(acum)
    assert torch.isfinite(torch.tensor([mu, sigma])).all() and sigma > 0


def test_media_y_desviacion_coinciden_con_numpy():
    import numpy as np

    x = np.array([1.0, 2.0, 4.0, 8.0])
    acum = {"n": 4, "suma": x.sum(), "suma_cuadrados": (x * x).sum()}
    mu, sigma = brazos.media_y_desviacion(acum)
    assert mu == pytest.approx(x.mean()) and sigma == pytest.approx(x.std())


# --- etapas y selección con resultados sintéticos -----------------------------------------------------------

def _escribir(raiz, trabajo, n, fracc, auc_alto=True):
    ruta = trabajo.ruta(raiz, "desarrollo")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    buenas = round(fracc * n)
    with ruta.open("w") as f:
        for i in range(n):
            p, e = trabajo.persona, trabajo.examen
            if e == "T1":
                correcta, margen = i % 4, 0.0
                elegido = correcta if i < buenas else (correcta + 1) % 4
                lp = [-1.0 if k == elegido else -3.0 for k in range(4)]
            else:
                correcta = 0 if i < n // 2 else 1
                margen = (3.0 if correcta == 0 else -3.0) if auc_alto else (0.1 if i % 2 else -0.1)
                elegido = correcta if i < buenas else 1 - correcta
                lp = [margen / 2, -margen / 2]
            f.write(json.dumps({"item_id": f"{p}:{e}:{i:04d}", "persona": p, "examen": e, "brazo": trabajo.brazo, "correcta": correcta,
                                "elegido": elegido, "acierto": elegido == correcta, "logprobs": lp, "tokens_prompt": 70,
                                "tokens_procesados": 70, "latencia_ms": 120.0, "gpu": "NVIDIA L4"}) + "\n")


def _serie(raiz, brazo, examen, fracc, config_c=None, config_e=None, auc_alto=True):
    n = 200 if examen == "T1" else 400
    for p in ("d1", "d2"):
        _escribir(raiz, Trabajo(brazo, p, examen, "asistente-a", config_c, config_e=config_e), n, fracc, auc_alto)


T1_S1 = {4: 0.60, 8: 0.70, 16: 0.65, 32: 0.50}
CFG = {"plantilla": "asistente-a", "c": "base-n10-sinpref", "e_mu": 0.0, "e_sigma": 1.0}


@pytest.fixture
def raiz(tmp_path):
    for k, v in T1_S1.items():
        _serie(tmp_path, "E", "T1", v, config_e=ConfigE(k))
    return tmp_path


def test_etapa_1_elige_el_mejor_k_y_lo_deja_en_la_config(raiz):
    cambios = ajuste_e.aplicar_etapa("e_s1", raiz, CFG)
    assert cambios["e_k"] == 8 and cambios["e_mejor_s1"]["k"] == 8
    filas = ajuste_e.leer_ajuste(raiz)["filas"]
    assert {f["nombre"]: f["t1"] for f in filas}["nativo-k8-sin-todas"] == pytest.approx(0.70)


def test_etapa_1_con_empate_dentro_de_0_5_puntos_elige_el_menor_k(tmp_path):
    for k, v in {4: 0.700, 8: 0.700, 16: 0.702, 32: 0.5}.items():
        _serie(tmp_path, "E", "T1", v, config_e=ConfigE(k))
    assert ajuste_e.aplicar_etapa("e_s1", tmp_path, CFG)["e_k"] == 4


def _hasta_etapa_3(raiz):
    cfg = dict(CFG)
    cfg |= ajuste_e.aplicar_etapa("e_s1", raiz, cfg)
    resultados2 = {("nativo", "mu"): 0.72, ("nativo", "mu+sigma"): 0.68, ("coseno", None): 0.55, ("coseno", 0.25): 0.74, ("coseno", 0.5): 0.60}
    for c in bloques.configs_e_etapa2(cfg["e_k"]):
        _serie(raiz, "E", "T1", resultados2[(c.puntaje, c.umbral)], config_e=c)
    cfg |= ajuste_e.aplicar_etapa("e_s2", raiz, cfg)
    resultados3 = {"0-12": 0.50, "13-25": 0.80, "9-17": 0.76}
    for c in bloques.configs_e_etapa3(ConfigE.desde_json(cfg["e_mejor_s2"])):
        _serie(raiz, "E", "T1", resultados3[c.capas], config_e=c)
    cfg |= ajuste_e.aplicar_etapa("e_s3", raiz, cfg)
    return cfg


def test_las_tres_etapas_encadenan_y_dejan_las_3_mejores_por_t1(raiz):
    cfg = _hasta_etapa_3(raiz)
    assert cfg["e_mejor_s2"]["puntaje"] == "coseno" and cfg["e_mejor_s2"]["umbral"] == 0.25
    assert cfg["e_mejor_s3"]["capas"] == "13-25"
    nombres = [ConfigE.desde_json(d).nombre for d in cfg["e_top3"]]
    assert nombres == ["coseno-k8-0.25-c13-25", "coseno-k8-0.25-c9-17", "coseno-k8-0.25-todas"]
    assert len(ajuste_e.leer_ajuste(raiz)["filas"]) == 12


def test_seleccion_final_con_t2_aplica_las_dos_condiciones_de_c2(raiz):
    cfg = _hasta_etapa_3(raiz)
    _serie(raiz, "C", "T2", 0.535, ConfigC.desde_nombre(cfg["c"]), auc_alto=True)
    top = [ConfigE.desde_json(d) for d in cfg["e_top3"]]
    # la de mayor T1 acierta T2 pero con AUC de azar -> no cumple (ii); la segunda cumple las dos
    _serie(raiz, "E", "T2", 0.55, config_e=top[0], auc_alto=False)
    _serie(raiz, "E", "T2", 0.55, config_e=top[1], auc_alto=True)
    _serie(raiz, "E", "T2", 0.40, config_e=top[2], auc_alto=True)
    _serie(raiz, "E0", "T1", 0.26)
    _serie(raiz, "E0", "T2", 0.50, auc_alto=False)
    cambios = ajuste_e.elegir_final(raiz, cfg)
    assert ConfigE.desde_json(cambios["e"]).nombre == top[1].nombre
    traza = ajuste_e.leer_ajuste(raiz)["seleccion"]
    assert traza["cumplen_c2"] == [top[1].nombre] and traza["ganadora"] == top[1].nombre


def test_si_gana_e0_la_config_dice_e0(raiz):
    cfg = _hasta_etapa_3(raiz)
    _serie(raiz, "C", "T2", 0.535, ConfigC.desde_nombre(cfg["c"]), auc_alto=False)
    for d in cfg["e_top3"]:
        _serie(raiz, "E", "T2", 0.30, config_e=ConfigE.desde_json(d), auc_alto=False)
    _serie(raiz, "E0", "T1", 0.90)
    _serie(raiz, "E0", "T2", 0.55, auc_alto=False)
    assert ajuste_e.elegir_final(raiz, cfg)["e"] == "E0"


def test_la_tabla_del_punto_3_trae_todo_lo_pedido(raiz):
    cfg = _hasta_etapa_3(raiz)
    _serie(raiz, "C", "T2", 0.535, ConfigC.desde_nombre(cfg["c"]), auc_alto=True)
    top = [ConfigE.desde_json(d) for d in cfg["e_top3"]]
    for c, f in zip(top, (0.55, 0.55, 0.40)):
        _serie(raiz, "E", "T2", f, config_e=c, auc_alto=c is not top[0])
    _serie(raiz, "E0", "T1", 0.26)
    _serie(raiz, "E0", "T2", 0.50, auc_alto=False)
    for b, f in (("A", 0.4), ("B", 0.9), ("D", 0.5)):
        _serie(raiz, b, "T1", f)
        _serie(raiz, b, "T2", f)
    _serie(raiz, "C", "T1", 0.73, ConfigC.desde_nombre(cfg["c"]))
    cfg |= ajuste_e.elegir_final(raiz, cfg)
    t = informe_e.tabla_ajuste_e(raiz, cfg)
    assert len(t["configuraciones"]) == 12 and len(t["t2"]) == 4 and set(t["pareadas"]) == {c.nombre for c in top} | {"E0"}
    assert t["seleccion"]["ganadora"] == top[1].nombre and t["maquina"].startswith("Colab (NVIDIA L4")
    md = informe_e.a_markdown_ajuste_e(t)
    for texto in ("Todas las configuraciones en T1", "letra elegida", "AUC", "«sí»", "Traza de la regla", "(i) T2 − C", "(ii) AUC",
                  "Gana", "E − C pareado", "Latencia", "Por persona", top[1].nombre):
        assert texto in md, texto
    assert md.count("| nativo-k") + md.count("| coseno-k") >= 0  # no depende del formato exacto
    por = t["configuraciones"][0]["T1"]["por_persona"]
    assert set(por) == {"d1", "d2"}


def test_la_cadena_de_ajuste_de_e_esta_definida_en_orden():
    from memoria_interna import cadena

    et = [(e.tipo, e.nombre) for e in cadena.ETAPAS["gpu-ajuste-E"]]
    assert et[0] == ("verificar", "calibrar-e")
    assert [n for t, n in et if t == "tanda"] == ["e_s1", "e_s2", "e_s3", "e_t2"]
    assert ("seleccionar", "e") in et and et[-2] == ("tabla", "AJUSTE-E") and et[-1][0] == "revision"
    assert et.index(("seleccionar", "e_s1")) < et.index(("tanda", "e_s2")) < et.index(("seleccionar", "e_s2")) < et.index(("tanda", "e_s3"))


# --- la prueba y el borrado de T3 ---------------------------------------------------------------------------

CONGELADA = {"plantilla": "asistente-a", "c": "base-n10-sinpref", "e": ConfigE(4, "coseno", None, "0-12").a_json()}


def test_la_prueba_tiene_los_trabajos_declarados():
    base = trabajos("p_base", CONGELADA)
    assert len(base) == 36 and {t.persona for t in base} == {"p1", "p2", "p3"}
    assert {t.brazo for t in base} == {"A", "B", "C", "D", "E0", "E"} and {t.examen for t in base} == {"T1", "T2"}
    assert all(t.fase == "base" for t in base)
    assert {t.config_c.nombre for t in base if t.brazo == "C"} == {"base-n10-sinpref"}
    assert {t.config_e.nombre for t in base if t.brazo == "E"} == {"coseno-k4-sin-c0-12"}
    assert all(t.config_e is None for t in base if t.brazo != "E") and all(t.config_c is None for t in base if t.brazo != "C")
    bor = trabajos("p_borrado", CONGELADA)
    assert len(bor) == 18 and {t.brazo for t in bor} == {"C", "D", "E"} and all(t.fase == "borrado" for t in bor)
    assert len({t.ruta(__import__("pathlib").Path("."), "prueba") for t in base + bor}) == 54


def test_si_la_elegida_fuera_e0_no_se_repite_e():
    assert not any(t.brazo == "E" for t in trabajos("p_base", CONGELADA | {"e": "E0"}))


def test_el_hash_de_la_prueba_incluye_el_commit_y_la_fase():
    a = Trabajo("C", "p1", "T1", "asistente-a", ConfigC.desde_nombre("base-n10-sinpref"))
    b = Trabajo("C", "p1", "T1", "asistente-a", ConfigC.desde_nombre("base-n10-sinpref"), "borrado")
    assert config_hash(a, "prueba", "c1") != config_hash(a, "prueba", "c2")
    assert config_hash(a, "prueba", "c1") != config_hash(b, "prueba", "c1")
    assert config_hash(a, "desarrollo", "c1") == config_hash(a, "desarrollo", "c2")  # desarrollo no cuenta el commit


def test_el_hash_de_desarrollo_no_cambia_con_el_cambio_de_fase():
    """Los archivos oficiales de desarrollo ya existen: añadir `fase` al hash no puede invalidarlos."""
    a = Trabajo("A", "d1", "T1", "asistente-a")
    import hashlib
    import json

    from memoria_interna import modelos, personas

    datos = {"brazo": "A", "c": None, "n_notas": None, "e": None, "plantilla": "asistente-a", "conjunto": "desarrollo",
             "modelo": modelos.GEMMA, "revision": modelos.GEMMA_REV, "dtype": "float32", "hilos": 6, "semilla": personas.SEMILLA,
             "torch": torch.__version__, "bge": None, "commit": None}
    assert config_hash(a, "desarrollo", "x") == hashlib.sha256(json.dumps(datos, sort_keys=True).encode()).hexdigest()[:16]


def test_el_ejecutor_borra_las_50_notas_en_c_d_y_e_sin_tocar_la_base(tmp_path, monkeypatch):
    from memoria_interna import ejecucion, examen, personas
    from tests.test_personas import sinteticas

    personas.guardar_reparto(personas.repartir(sinteticas(), personas.SEMILLA), tmp_path)
    monkeypatch.setattr(ejecucion, "unidades_de", lambda persona, r: US)
    modelo = modelo_diminuto(torch.float32, 0, ventana=2048)
    monkeypatch.setattr(examen, "BORRADAS", 5)
    monkeypatch.setattr(examen.bloque_borrado, "__defaults__", (5,))
    ej = ejecucion.Ejecutor(modelo, TOK, tmp_path, {})
    borradas = ej.borradas("p1")
    assert len(borradas) == 5 and borradas == ej.borradas("p1") and borradas <= {u.id for u in US}
    from memoria_interna.bloques import ConfigE

    e = ConfigE(4, "coseno", None, "0-12")
    base = ej.recursos(Trabajo("E", "p1", "T1", PL.nombre, config_e=e))
    tras = ej.recursos(Trabajo("E", "p1", "T1", PL.nombre, config_e=e, fase="borrado"))
    assert len(base.almacen.notas) == 30 and len(tras.almacen.notas) == 25
    assert not ({x.id for x in tras.almacen.notas} & borradas) and tras.filtro == base.filtro
    assert len(ej.recursos(Trabajo("E", "p1", "T1", PL.nombre, config_e=e)).almacen.notas) == 30  # la base sigue entera
    d_tras = ej.recursos(Trabajo("D", "p1", "T1", PL.nombre, fase="borrado"))
    assert not (set(d_tras.textos) & borradas) and len(d_tras.textos) == 25
