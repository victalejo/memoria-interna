import json

import pytest

from memoria_interna import bloques, informe

PLANT = "asistente-a"
CONF = "small-n5-pref"


def escribir(raiz, brazo, persona, examen, aciertos, *, config=None, en_ventana=None, sis=None,
             tokens=100, lat=2000.0, plant=PLANT):
    """Un JSONL sintético: n ítems con los aciertos dados. En T2 los pares son 'guardada' (correcta 0)."""
    t = bloques.Trabajo(brazo, persona, examen, plant, bloques.ConfigC.desde_nombre(config) if config else None)
    ruta = t.ruta(raiz, "desarrollo")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w") as f:
        for i, a in enumerate(aciertos):
            correcta = (0 if i % 2 == 0 else 1) if examen == "T2" else i % 4
            elegido = correcta if a else (1 - correcta if examen == "T2" else (correcta + 1) % 4)
            if sis is not None and examen == "T2":
                elegido = 0 if sis[i] else 1
                a = elegido == correcta
            r = {"item_id": f"{persona}:{examen}:{i}", "brazo": brazo, "fase": "base", "persona": persona,
                 "examen": examen, "correcta": correcta, "elegido": elegido, "acierto": bool(a),
                 "logprobs": ([-0.1, -2.3] if elegido == 0 else [-2.3, -0.1]) if examen == "T2" else [-1.0] * 4, "tokens_prompt": tokens, "tokens_procesados": tokens // 2,
                 "latencia_ms": lat, "config": "h"}
            if en_ventana is not None:
                r |= {"posicion_nota": 10, "nota_en_ventana": en_ventana[i]}
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def raiz(tmp_path):
    n = 20
    # las otras tres candidatas: solo A y B en T1 (con la elegida ya están en el bloque siguiente)
    for plant, k_b in (("sin-encabezado-a", 12), ("sin-encabezado-b", 14), ("asistente-b", 15)):
        for p in ("d1", "d2"):
            escribir(tmp_path, "A", p, "T1", [1] * 5 + [0] * 15, plant=plant)
            escribir(tmp_path, "B", p, "T1", [1] * k_b + [0] * (20 - k_b), plant=plant)
    for p in ("d1", "d2"):
        escribir(tmp_path, "A", p, "T1", [1] * 6 + [0] * 14)           # 30 %
        escribir(tmp_path, "B", p, "T1", [1] * 16 + [0] * 4, lat=3000)  # 80 %
        escribir(tmp_path, "D", p, "T1", [1] * 12 + [0] * 8, en_ventana=[i >= 10 for i in range(n)], tokens=4500)
        for e in ("T2",):
            escribir(tmp_path, "A", p, e, [1] * 10 + [0] * 10)
            escribir(tmp_path, "B", p, e, [1] * 18 + [0] * 2)
            escribir(tmp_path, "D", p, e, [1] * 15 + [0] * 5, en_ventana=[i >= 10 for i in range(n)])
        for c in bloques.configs_c():
            k = 10 + (c.n // 3) + (2 if c.modelo == "base" else 0)
            escribir(tmp_path, "C", p, "T1", [1] * k + [0] * (n - k), config=c.nombre)
        escribir(tmp_path, "C", p, "T2", [1] * 14 + [0] * 6, config=CONF)
    return tmp_path


def test_tabla_por_brazo_y_examen_con_n_acierto_ic_y_desglose_por_persona(raiz):
    t = informe.tabla_desarrollo(raiz, PLANT, CONF)
    a = t["por_brazo"]["A"]["T1"]
    assert a["n"] == 40 and a["acierto"] == pytest.approx(0.30)
    assert a["ic"][0] < 0.30 < a["ic"][1]
    assert a["por_persona"] == {"d1": {"n": 20, "acierto": 0.30}, "d2": {"n": 20, "acierto": 0.30}}
    assert t["por_brazo"]["B"]["T2"]["acierto"] == pytest.approx(0.90)
    assert set(t["por_brazo"]) == {"A", "B", "C", "D"}


def test_a_contra_el_azar_en_t1_25_y_en_t2_50(raiz):
    t = informe.tabla_desarrollo(raiz, PLANT, CONF)
    assert t["azar"]["T1"]["azar"] == 0.25 and t["azar"]["T1"]["acierto_A"] == pytest.approx(0.30)
    assert t["azar"]["T2"]["azar"] == 0.50
    assert isinstance(t["azar"]["T1"]["ic_incluye_el_azar"], bool)


def test_tasa_de_si_en_t2_por_brazo_y_segun_la_nota_exista_o_no(raiz):
    t = informe.tabla_desarrollo(raiz, PLANT, CONF)
    si = t["tasa_si_t2"]["B"]
    # B acierta 90 %: sobre guardadas (correcta = sí) dice "sí" casi siempre; sobre no guardadas casi nunca
    assert 0.0 <= si["total"] <= 1.0 and si["si_cuando_guardada"] > si["si_cuando_no_guardada"]


def test_diferencias_pareadas_b_menos_a_y_b_menos_c_con_ic(raiz):
    t = informe.tabla_desarrollo(raiz, PLANT, CONF)
    ba = t["pareadas"]["B-A"]["T1"]
    assert ba["puntos"] == pytest.approx(50.0) and ba["ic"][0] <= 50 <= ba["ic"][1]
    assert "T2" in t["pareadas"]["B-C"] and len(t["pareadas"]["B-C"]["T1"]["ic"]) == 2


def test_las_12_configuraciones_de_c_con_la_elegida_marcada(raiz):
    t = informe.tabla_desarrollo(raiz, PLANT, CONF)
    cs = t["configuraciones_c"]
    assert len(cs) == 12 and sum(c["elegida"] for c in cs) == 1
    assert [c["nombre"] for c in cs if c["elegida"]] == [CONF]
    assert all(c["T1"]["n"] == 40 for c in cs)
    assert [c for c in cs if c["elegida"]][0]["T2"]["n"] == 40


def test_tokens_y_latencia_por_brazo_con_la_etiqueta_de_maquina(raiz):
    t = informe.tabla_desarrollo(raiz, PLANT, CONF)
    assert t["maquina"].startswith("iap-dev-01")
    assert t["costos"]["B"]["latencia_s_media"] == pytest.approx((3.0 * 40 + 2.0 * 40) / 80)
    assert t["costos"]["D"]["tokens_prompt_media"] == pytest.approx((4500 * 40 + 100 * 40) / 80)


def test_d_separado_por_examen_y_por_nota_dentro_y_fuera_de_la_ventana(raiz):
    t = informe.tabla_desarrollo(raiz, PLANT, CONF)
    w = t["d_ventana"]
    # T1: dentro (i >= 10) acierta 2 de 10 por persona; fuera, 10 de 10
    assert w["T1"]["dentro"]["n"] == 20 and w["T1"]["dentro"]["acierto"] == pytest.approx(0.2)
    assert w["T1"]["fuera"]["n"] == 20 and w["T1"]["fuera"]["acierto"] == pytest.approx(1.0)
    # T2: dentro acierta 5 de 10 por persona; fuera, 10 de 10
    assert w["T2"]["dentro"]["acierto"] == pytest.approx(0.5) and w["T2"]["fuera"]["acierto"] == pytest.approx(1.0)
    assert "nota" in w["aviso_t3"].lower() and "borrar 50" in w["aviso_t3"]


def test_el_markdown_siempre_lleva_valores_absolutos(raiz):
    md = informe.a_markdown(informe.tabla_desarrollo(raiz, PLANT, CONF))
    assert "30.0 %" in md and "80.0 %" in md
    assert "IC 95" in md and "iap-dev-01" in md and "azar" in md.lower()


def test_falla_si_falta_un_archivo(raiz):
    (raiz / "resultados" / "desarrollo" / "A" / f"d1__T1__{PLANT}.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        informe.tabla_desarrollo(raiz, PLANT, CONF)


def test_falla_si_los_brazos_no_comparten_los_mismos_items(raiz):
    ruta = raiz / "resultados" / "desarrollo" / "B" / f"d1__T1__{PLANT}.jsonl"
    lineas = ruta.read_text().splitlines()[:-1]
    ruta.write_text("\n".join(lineas) + "\n")
    with pytest.raises(ValueError, match="mismos ítems"):
        informe.tabla_desarrollo(raiz, PLANT, CONF)


def test_la_tabla_muestra_las_4_candidatas_con_a_y_b_y_marca_la_elegida(raiz):
    from memoria_interna import plantillas

    t = informe.tabla_desarrollo(raiz, PLANT, CONF)
    ps = t["plantillas"]
    assert [p["nombre"] for p in ps] == [p.nombre for p in plantillas.CANDIDATAS]
    assert [p["nombre"] for p in ps if p["elegida"]] == [PLANT]
    por = {p["nombre"]: p for p in ps}
    assert por["sin-encabezado-a"]["B"]["acierto"] == pytest.approx(0.60) and por["sin-encabezado-a"]["A"]["n"] == 40
    assert por["asistente-a"]["B"]["acierto"] == pytest.approx(0.80)
    assert por["asistente-b"]["B"]["acierto"] == pytest.approx(0.75)
    assert all(p["A"]["n"] == p["B"]["n"] == 40 for p in ps)


def test_el_markdown_lista_todas_las_candidatas_con_a_y_b(raiz):
    md = informe.a_markdown(informe.tabla_desarrollo(raiz, PLANT, CONF))
    sec = md.split("## Elección de plantilla")[1].split("\n## ")[0]
    for nombre in ("sin-encabezado-a", "sin-encabezado-b", "asistente-a", "asistente-b"):
        assert nombre in sec
    assert "60.0 %" in sec and "75.0 %" in sec and "★" in sec


PLAN = """### Tarea 15: ajuste de E

Búsqueda por etapas, como máximo 13 configuraciones más E0, todas sobre la misma memoria guardada:

1. `k` en {4, 8, 16, 32} con puntaje nativo, sin umbral, todas las capas.
2. Con el mejor `k`: umbral.
3. Con lo mejor: capas en {0–12, 13–25, 9–17}.

Las etapas se deciden con T1 de desarrollo. T2 se corre para las 3 mejores y para E0.

Regla de selección, fija desde ahora: entre las que tienen T2 de desarrollo no más de 5 puntos por debajo de C, la de mayor T1. Si ninguna lo cumple, la de mayor T1. Empate dentro de 0,5 puntos: menor `k`, luego menos capas. E0 compite como candidata.

- [ ] Correr las etapas en tandas.
"""


def fake_git(*args):
    # git log --format=%h %cI -S<texto> -- <ruta>: devuelve del más nuevo al más viejo
    return "bbb2222 2026-11-27T23:37:38+00:00\naaa1111 2026-11-27T19:31:29+00:00\n"


def test_reglas_de_seleccion_copian_la_regla_de_e_literal_del_plan_y_dan_los_commits(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "2026-11-27-plan-implementacion.md").write_text(PLAN, encoding="utf-8")
    reglas = informe.reglas_de_seleccion(tmp_path, git=fake_git)
    por = {r["que"]: r for r in reglas}
    assert set(por) == {"plantilla", "C", "E"}
    regla_e = por["E"]["regla"]
    assert "Regla de selección, fija desde ahora: entre las que tienen T2 de desarrollo no más de 5 puntos" in regla_e
    assert "Empate dentro de 0,5 puntos: menor `k`, luego menos capas. E0 compite como candidata." in regla_e
    assert "`k` en {4, 8, 16, 32}" in regla_e and "T2 se corre para las 3 mejores y para E0" in regla_e
    assert all(c["hash"] == "aaa1111" for r in reglas for c in r["commits"])  # el más viejo = donde quedó escrita
    assert all(c["fecha"] == "2026-11-27T19:31:29+00:00" for r in reglas for c in r["commits"])


def test_el_markdown_pone_las_reglas_de_plantilla_c_y_e_con_sus_commits(raiz):
    (raiz / "docs").mkdir()
    (raiz / "docs" / "2026-11-27-plan-implementacion.md").write_text(PLAN, encoding="utf-8")
    t = informe.tabla_desarrollo(raiz, PLANT, CONF, reglas=informe.reglas_de_seleccion(raiz, git=fake_git))
    md = informe.a_markdown(t)
    sec = md.split("## Reglas de selección")[1]
    for que in ("Plantilla", "C", "E"):
        assert f"### {que}" in sec
    assert "aaa1111" in sec and "Regla de selección, fija desde ahora" in sec


# --- tabla de P1–P4 reales + E0 -------------------------------------------------------------

P1P4 = {
    "tolerancia": 0.05, "d_prompt_vs_cache": 0.0, "pasa": True, "controles_detectados": True, "n_items": 20,
    "P1": {"pasa": True, "dif_honesta_max": 1.5e-05, "misma_opcion": "20/20 con margen > tol",
           "controles": {"hueco_corrido_en_1": {"items_sobre_tolerancia": 20, "n": 20, "mediana_dif": 0.9,
                                                "razon_mediana_sobre_honesta": 6e4, "detectado": True}}},
    "P2": {"pasa": True, "tensores_iguales": True, "logits_iguales_bit_a_bit": "5/5", "repetible": True,
           "control": {"descripcion": "completa difiere", "logits_distintos": "5/5", "detectado": True}},
    "P3": {"pasa": True, "iguales_bit_a_bit": "20/20",
           "control": {"items_sobre_tolerancia": 20, "n": 20, "logits_distintos": "20/20", "detectado": True}},
    "P4": {"pasa": True, "iguales_bit_a_bit": "10/10", "repetible": True, "tokens_en_memoria": 4391,
           "control": {"descripcion": "k = 1 difiere", "logits_distintos": "5/5", "detectado": True}},
}


@pytest.fixture
def raiz_e0(raiz):
    n = 20
    for p in ("d1", "d2"):
        escribir(raiz, "E0", p, "T1", [1] * 15 + [0] * 5, tokens=70, lat=3100)
        # E0 en T2: dice «sí» siempre salvo en los 4 primeros enunciados nunca guardados
        sis = [True] * n
        sis[1], sis[3], sis[5], sis[7] = False, False, False, False
        escribir(raiz, "E0", p, "T2", [1] * n, sis=sis, tokens=70, lat=3100)
    recup = {f"{p}:T1:{i}": [] for p in ("d1", "d2") for i in range(20)}
    (raiz / "resultados" / "desarrollo" / f"C__{CONF}" / "recuperadas.json").write_text(json.dumps(recup))
    (raiz / "resultados" / "verificacion").mkdir(parents=True)
    (raiz / "resultados" / "verificacion" / "p1_p4_reales.json").write_text(json.dumps(P1P4))
    return raiz


def test_tabla_e0_incluye_e0_por_examen_y_persona_con_ic(raiz_e0):
    t = informe.tabla_e0(raiz_e0, PLANT, CONF)
    e = t["e0"]["T1"]
    assert e["n"] == 40 and e["acierto"] == pytest.approx(0.75) and e["ic"][0] < 0.75 < e["ic"][1]
    assert set(e["por_persona"]) == {"d1", "d2"} and t["e0"]["T2"]["n"] == 40


def test_tabla_e0_da_e0_menos_c_y_e0_menos_d_pareados_en_t1_y_t2(raiz_e0):
    t = informe.tabla_e0(raiz_e0, PLANT, CONF)
    assert set(t["pareadas"]) == {"E0-C", "E0-D"}
    ec = t["pareadas"]["E0-C"]["T1"]
    assert ec["n"] == 40 and len(ec["ic"]) == 2 and ec["ic"][0] <= ec["puntos"] <= ec["ic"][1]
    assert "T2" in t["pareadas"]["E0-D"]


def test_tabla_e0_trae_p1_p4_con_sus_controles_y_la_tolerancia(raiz_e0):
    t = informe.tabla_e0(raiz_e0, PLANT, CONF)
    assert t["p1_p4"]["pasa"] is True and t["p1_p4"]["tolerancia"] == 0.05
    md = informe.a_markdown_e0(t)
    for texto in ("P1", "P2", "P3", "P4", "control", "hueco_corrido_en_1", "0.05"):
        assert texto in md


def test_tabla_e0_incluye_los_analisis_secundarios_de_a_a_d_y_e0(raiz_e0):
    t = informe.tabla_e0(raiz_e0, PLANT, CONF)
    a = t["analisis"]
    assert set(a["t2"]) == {"A", "B", "C", "D", "E0"} and set(a["fuga"]) == {"B", "C", "D", "E0"}
    assert a["premisa_c"]["pct_trajo"] == 0.0
    assert a["t2"]["E0"]["si_no_guardada"] < a["t2"]["E0"]["si_guardada"]
    md = informe.a_markdown_e0(t)
    assert "AUC" in md and "fuga" in md.lower() and "letra" in md.lower() and "recuperadas" in md.lower()


def test_la_etiqueta_de_maquina_sale_de_los_registros_si_hay_gpu(raiz):
    t = informe.tabla_desarrollo(raiz, PLANT, CONF)
    assert t["maquina"].startswith("iap-dev-01")
    for ruta in (raiz / "resultados" / "desarrollo").rglob("*.jsonl"):
        filas = [json.loads(l) for l in ruta.read_text().splitlines()]
        ruta.write_text("\n".join(json.dumps(f | {"gpu": "NVIDIA L4"}) for f in filas) + "\n")
    t = informe.tabla_desarrollo(raiz, PLANT, CONF)
    assert t["maquina"].startswith("Colab (NVIDIA L4")
    assert "NVIDIA L4" in informe.a_markdown(t)
