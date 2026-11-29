import json

import pytest
import torch

from memoria_interna import brazos, ejecucion, informe, lectura, personas, plantillas
from memoria_interna.bloques import Trabajo, config_hash, trabajos
from memoria_interna.modelos import modelo_diminuto
from tests.test_personas import sinteticas
from tests.toy import Toy, item_t1, unidades

TOK, PL = Toy(), plantillas.CANDIDATAS[2]
US = unidades(30)


def _rec(n, brazos_=("E0",)):
    modelo = modelo_diminuto(torch.float32, semilla=0, ventana=2048)
    rec = brazos.preparar(modelo, TOK, PL, US, brazos=set(brazos_), semilla=3)
    return brazos.replace(rec, n_memoria=n)


def test_notas_del_diagnostico_incluyen_la_correcta_son_anidadas_y_deterministas():
    ids = [u.id for u in US]
    a = brazos.notas_del_diagnostico("t:7", ids, 10, 3, "d1:T1:t:7")
    b = brazos.notas_del_diagnostico("t:7", ids, 50, 3, "d1:T1:t:7")
    assert a[0] == "t:7" and len(a) == 10 and len(set(a)) == 10
    assert set(a) <= set(b) and len(b) == len(ids)  # con 50 > 30 notas es la memoria entera
    assert a == brazos.notas_del_diagnostico("t:7", ids, 10, 3, "d1:T1:t:7")
    otra = brazos.notas_del_diagnostico("t:8", ids, 10, 3, "d1:T1:t:8")
    assert otra[0] == "t:8" and set(otra[1:]) != set(a[1:])


def test_con_una_nota_la_memoria_es_solo_la_correcta():
    rec = _rec(1)
    it = item_t1(US[4])
    pieza = plantillas.piezas(TOK, PL, it, [])
    solo = lectura.construir_almacen(rec.modelo, rec.ids_pre, {US[4].id: brazos._ids_nota(TOK, US[4].preferencia)})
    esperado = lectura.logits_con_memoria(rec.modelo, pieza.ids_pre, pieza.ids_ask, solo, solo_ultimo=True)[-1]
    assert torch.equal(brazos.logits_ultimo("E0N", it, rec), esperado)


def test_con_todas_las_notas_da_exactamente_lo_mismo_que_e0():
    rec = _rec(200)
    it = item_t1(US[9])
    assert torch.equal(brazos.logits_ultimo("E0N", it, rec), brazos.logits_ultimo("E0", it, rec))


def test_la_respuesta_dice_cuantas_notas_habia_en_memoria():
    rec = _rec(10)
    assert brazos.responder("E0N", item_t1(US[2]), rec).memoria_notas == 10
    assert brazos.responder("E0", item_t1(US[2]), rec).memoria_notas is None


def test_e0n_sin_nota_correcta_conocida_falla():
    from tests.toy import item_t2

    with pytest.raises(ValueError, match="nota"):
        brazos.responder("E0N", item_t2("nunca guardada", None), _rec(10))


def test_el_bloque_diag_e0_son_8_trabajos_t1_de_e0n():
    ts = trabajos("diag_e0", {"plantilla": "asistente-a"})
    assert len(ts) == 8 and {t.brazo for t in ts} == {"E0N"} and {t.examen for t in ts} == {"T1"}
    assert {t.n_notas for t in ts} == {1, 10, 50, 200} and {t.persona for t in ts} == {"d1", "d2"}


def test_rutas_y_hash_distinguen_el_numero_de_notas(tmp_path):
    a, b = Trabajo("E0N", "d1", "T1", "asistente-a", n_notas=10), Trabajo("E0N", "d1", "T1", "asistente-a", n_notas=50)
    assert a.ruta(tmp_path, "desarrollo") != b.ruta(tmp_path, "desarrollo") and "E0N__n10" in str(a.ruta(tmp_path, "desarrollo"))
    assert config_hash(a, "desarrollo", "x") != config_hash(b, "desarrollo", "x")


def test_el_ejecutor_comparte_la_memoria_entre_los_n_de_una_persona(tmp_path, monkeypatch):
    personas.guardar_reparto(personas.repartir(sinteticas(), personas.SEMILLA), tmp_path)
    monkeypatch.setattr(ejecucion, "unidades_de", lambda persona, r: US[:10])
    ej = ejecucion.Ejecutor(modelo_diminuto(torch.float32, 0, ventana=2048), TOK, tmp_path)
    r1, r10 = ej.para("E0N", "d1", "asistente-a", n=1), ej.para("E0N", "d1", "asistente-a", n=10)
    assert r1.n_memoria == 1 and r10.n_memoria == 10 and r1.almacen is r10.almacen
    ej.para("E0N", "d2", "asistente-a", n=1)
    assert not any(k[0] in ("ALM", "E0N") and k[1] == "d1" for k in list(ej._cache) + list(ej._almacenes))


# --- tabla del diagnóstico -------------------------------------------------------------------

def _escribir_serie(raiz, carpeta, persona, aciertos, elegidos=None, lp=None, n_mem=None):
    ruta = raiz / "resultados" / "desarrollo" / carpeta / f"{persona}__T1__asistente-a.jsonl"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w") as f:
        for i, a in enumerate(aciertos):
            correcta = i % 4
            elegido = correcta if a else (correcta + 1) % 4 if elegidos is None else elegidos[i]
            logprobs = (lp[i] if lp else [-0.1 if k == elegido else -3.0 for k in range(4)])
            r = {"item_id": f"{persona}:T1:t:{i}", "brazo": carpeta, "fase": "base", "persona": persona, "examen": "T1",
                 "correcta": correcta, "elegido": elegido, "acierto": bool(elegido == correcta), "logprobs": logprobs,
                 "tokens_prompt": 70, "tokens_procesados": 70, "latencia_ms": 100.0, "config": "h", "gpu": "NVIDIA L4",
                 "hora": "2026-11-28T18:00:00Z"}
            if n_mem:
                r["memoria_notas"] = n_mem
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def raiz_diag(tmp_path):
    n = 20
    for p in ("d1", "d2"):
        _escribir_serie(tmp_path, "A", p, [i < 6 for i in range(n)])
        _escribir_serie(tmp_path, "B", p, [i < 17 for i in range(n)])
        _escribir_serie(tmp_path, "E0", p, [i < 5 for i in range(n)])
        _escribir_serie(tmp_path, "E0N__n1", p, [i < 17 for i in range(n)], n_mem=1)  # igual que B
        _escribir_serie(tmp_path, "E0N__n10", p, [i < 12 for i in range(n)], n_mem=10)
        _escribir_serie(tmp_path, "E0N__n50", p, [i < 8 for i in range(n)], n_mem=50)
        _escribir_serie(tmp_path, "E0N__n200", p, [i < 5 for i in range(n)], n_mem=200)  # igual que E0
    return tmp_path


def test_la_tabla_del_diagnostico_da_el_acierto_por_numero_de_notas_con_ic_y_persona(raiz_diag):
    t = informe.tabla_diagnostico_e0(raiz_diag, "asistente-a")
    assert [r["n_notas"] for r in t["por_n"]] == [1, 10, 50, 200]
    uno = t["por_n"][0]["resumen"]
    assert uno["n"] == 40 and uno["acierto"] == pytest.approx(34 / 40) and set(uno["por_persona"]) == {"d1", "d2"}
    assert uno["ic"][0] < uno["acierto"] < uno["ic"][1]
    assert [round(r["resumen"]["acierto"], 3) for r in t["por_n"]] == [0.85, 0.6, 0.4, 0.25]


def test_con_una_nota_se_compara_con_b_y_con_200_con_e0_bit_a_bit(raiz_diag):
    t = informe.tabla_diagnostico_e0(raiz_diag, "asistente-a")
    assert t["n1_contra_b"]["items"] == 40 and t["n1_contra_b"]["misma_opcion"] == t["n1_contra_b"]["items_con_margen"] == 40
    assert t["n1_contra_b"]["dif_logprob_max"] == 0.0 and t["n1_contra_b"]["superan_tolerancia"] == 0 and t["n1_contra_b"]["tolerancia"] == 0.001
    assert t["n200_contra_e0"]["identicos_bit_a_bit"] == 40 and t["n200_contra_e0"]["items"] == 40


def test_el_diagnostico_trae_las_referencias_de_a_b_y_e0_y_la_letra_elegida_por_n(raiz_diag):
    t = informe.tabla_diagnostico_e0(raiz_diag, "asistente-a")
    assert t["referencias"]["A"]["acierto"] == pytest.approx(12 / 40) and t["referencias"]["B"]["acierto"] == pytest.approx(34 / 40)
    assert sum(t["por_n"][0]["letra_elegida"].values()) == 40
    assert t["maquina"].startswith("Colab (NVIDIA L4")


def test_el_markdown_del_diagnostico_es_descriptivo_y_declara_que_no_decide(raiz_diag):
    md = informe.a_markdown_diagnostico(informe.tabla_diagnostico_e0(raiz_diag, "asistente-a"))
    for texto in ("Diagnóstico secundario de E0", "no decide", "1 nota", "200", "IC 95", "letra", "bit a bit"):
        assert texto.lower() in md.lower(), texto


def test_la_cadena_de_diagnostico_esta_definida():
    from memoria_interna import cadena

    et = [(e.tipo, e.nombre) for e in cadena.ETAPAS["gpu-diagnostico-E0"]]
    assert et[:2] == [("tanda", "diag_e0"), ("tabla", "DIAG")] and et[-1][0] == "revision"


def test_si_una_nota_difiere_de_b_mas_que_la_tolerancia_de_p1_se_marca_y_se_para(raiz_diag):
    # cambia los logprobs de un ítem de E0N n=1 en 0,01 (> 0,001) sin cambiar la opción
    ruta = raiz_diag / "resultados" / "desarrollo" / "E0N__n1" / "d1__T1__asistente-a.jsonl"
    filas = [json.loads(l) for l in ruta.read_text().splitlines()]
    filas[0]["logprobs"] = [x + 0.01 for x in filas[0]["logprobs"]]
    filas[0]["logprobs"][filas[0]["elegido"]] -= 0.0  # misma opción
    ruta.write_text("\n".join(json.dumps(f) for f in filas) + "\n")
    t = informe.tabla_diagnostico_e0(raiz_diag, "asistente-a")
    assert t["n1_contra_b"]["superan_tolerancia"] == 1 and t["n1_contra_b"]["dif_logprob_max"] == pytest.approx(0.01, abs=1e-9)
    assert "FALLA" in informe.a_markdown_diagnostico(t)
