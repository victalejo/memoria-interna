import json

import pytest

from memoria_interna import bloques, informe_prueba, informe_prueba_md
from memoria_interna.bloques import ConfigC, ConfigE, Trabajo

E_CFG = ConfigE(4, "coseno", None, "0-12")
CFG = {"plantilla": "asistente-a", "c": "base-n10-sinpref", "e": E_CFG.a_json(), "plataforma": {"gpu": "NVIDIA L4"}}
PERSONAS = ("p1", "p2", "p3")
N_BORRADAS = 50


def _t(brazo, p, ex, fase="base"):
    return Trabajo(brazo, p, ex, "asistente-a", ConfigC.desde_nombre(CFG["c"]) if brazo == "C" else None, fase,
                   config_e=E_CFG if brazo == "E" else None)


def _escribir(raiz, brazo, p, ex, fase, acierta, auc_alto):
    ruta = _t(brazo, p, ex, fase).ruta(raiz, "prueba")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    n = 200 if ex == "T1" else 400
    with ruta.open("w") as f:
        for i in range(n):
            if ex == "T1":
                uid, correcta = f"u{i}", i % 4
                item = f"{p}:T1:{uid}"
            elif i < 200:
                uid, correcta, item = f"u{i}", 0, f"{p}:T2:u{i}"
            else:
                uid, correcta, item = f"x{i}", 1, f"{p}:T2:neg:x{i}"
            ok = bool(acierta(i, uid))
            if ex == "T1":
                elegido = correcta if ok else (correcta + 1) % 4
                lp = [-1.0 if k == elegido else -3.0 for k in range(4)]
            else:
                elegido = correcta if ok else 1 - correcta
                m = (3.0 if correcta == 0 else -3.0) if auc_alto else (0.1 if i % 2 else -0.1)
                lp = [m / 2, -m / 2]
            r = {"item_id": item, "persona": p, "examen": ex, "brazo": brazo, "correcta": correcta, "elegido": elegido,
                 "acierto": ok, "logprobs": lp, "tokens_prompt": 70, "tokens_procesados": 70, "latencia_ms": 100.0, "gpu": "NVIDIA L4"}
            if brazo == "C" and ex == "T1":
                r["recuperadas"] = [uid] if i % 3 else ["otra"]
            f.write(json.dumps(r) + "\n")


def _ok(i, frac):
    return ((i * 37) % 100) < round(frac * 100)


def _prueba(raiz, t1, t2, auc, p2=True, borrado_e_t1=None, borrado_e_t2=None):
    """t1/t2: brazo -> fracción de acierto en base. Las 50 primeras notas (u0..u49) son las borradas."""
    (raiz / "config").mkdir(parents=True, exist_ok=True)
    (raiz / "config" / "congelada.json").write_text(json.dumps(CFG))
    (raiz / "resultados" / "verificacion").mkdir(parents=True, exist_ok=True)
    (raiz / "resultados" / "verificacion" / "p1_p4_reales.json").write_text(json.dumps({"P2": {"pasa": p2}}))
    for p in PERSONAS:
        (raiz / "resultados" / "prueba").mkdir(parents=True, exist_ok=True)
        (raiz / "resultados" / "prueba" / f"borradas_{p}.json").write_text(json.dumps([f"u{i}" for i in range(N_BORRADAS)]))
        for b in informe_prueba.BRAZOS:
            for ex, frac in (("T1", t1[b]), ("T2", t2[b])):
                _escribir(raiz, b, p, ex, "base", lambda i, uid, fr=frac: _ok(i, fr), auc.get(b, True))
        for b in bloques.BRAZOS_BORRADO:
            # tras borrar: las borradas caen al azar de A (T1) / a "nunca guardada" (T2); las demás igual que antes
            def t1_borr(i, uid, b=b):
                borrada = int(uid[1:]) < N_BORRADAS
                frac = t1["A"] if borrada else (borrado_e_t1 if (b == "E" and borrado_e_t1 is not None) else t1[b])
                return _ok(i, frac)

            def t2_borr(i, uid, b=b):
                if i >= 200:
                    return _ok(i, t2[b])
                frac = 0.0 if int(uid[1:]) < N_BORRADAS else (borrado_e_t2 if (b == "E" and borrado_e_t2 is not None) else t2[b])
                return _ok(i, frac)

            _escribir(raiz, b, p, "T1", "borrado", t1_borr, True)
            _escribir(raiz, b, p, "T2", "borrado", t2_borr, True)
    return raiz


T1_OK = {"A": 0.40, "B": 0.90, "C": 0.60, "D": 0.50, "E0": 0.25, "E": 0.80}
T2_OK = {"A": 0.50, "B": 0.85, "C": 0.55, "D": 0.50, "E0": 0.50, "E": 0.90}


def test_la_tabla_trae_todo_y_el_veredicto_es_seguir(tmp_path):
    _prueba(tmp_path, T1_OK, T2_OK, {"E0": False, "A": False, "D": False})
    t = informe_prueba.tabla_prueba(tmp_path)
    assert t["veredicto"] == "Seguir"
    assert all(t["criterios"][k]["cumple"] for k in ("V0", "V1", "ventaja", "C2_exactitud", "C2_auc", "C2", "C3"))
    assert t["criterios"]["V0"]["valor"] == pytest.approx(50.0) and t["criterios"]["ventaja"]["valor"] == pytest.approx(20.0)
    assert set(t["por_brazo"]) == set(informe_prueba.BRAZOS)
    assert t["por_brazo"]["E"]["T1"]["n"] == 600 and set(t["por_brazo"]["E"]["T1"]["por_persona"]) == set(PERSONAS)
    assert t["maquina"] == "Colab (NVIDIA L4, float32)"


def test_e_menos_c_por_persona_en_t1_y_t2(tmp_path):
    _prueba(tmp_path, T1_OK, T2_OK, {})
    t = informe_prueba.tabla_prueba(tmp_path)
    for p in PERSONAS:
        assert t["e_menos_c"]["por_persona"][p]["T1"]["puntos"] == pytest.approx(20.0)
        assert t["e_menos_c"]["por_persona"][p]["T2"]["puntos"] == pytest.approx(35.0)
        assert t["e_menos_c"]["por_persona"][p]["T1"]["n"] == 200
    assert t["azar"]["T1"]["azar"] == 0.25 and t["azar"]["T2"]["azar"] == 0.5


def test_c2_en_dos_partes_endurece_el_veredicto(tmp_path):
    _prueba(tmp_path, T1_OK, T2_OK, {"E": False})
    t = informe_prueba.tabla_prueba(tmp_path)
    assert t["criterios"]["C2_exactitud"]["cumple"] and not t["criterios"]["C2_auc"]["cumple"] and not t["criterios"]["C2"]["cumple"]
    assert t["veredicto"] == "A medias"  # ventaja demostrada pero C2 falla


def test_c3_falla_si_p2_real_no_pasa_o_si_e_baja_en_las_no_borradas(tmp_path):
    _prueba(tmp_path / "a", T1_OK, T2_OK, {}, p2=False)
    assert informe_prueba.tabla_prueba(tmp_path / "a")["veredicto"] == "No seguir"
    _prueba(tmp_path / "b", T1_OK, T2_OK, {}, borrado_e_t1=0.70)  # baja 10 puntos en las no borradas
    t = informe_prueba.tabla_prueba(tmp_path / "b")
    assert not t["criterios"]["C3"]["cumple"] and t["veredicto"] == "No seguir"


def test_v0_incumplido_detiene(tmp_path):
    _prueba(tmp_path, T1_OK | {"B": 0.45}, T2_OK, {})
    t = informe_prueba.tabla_prueba(tmp_path)
    assert not t["criterios"]["V0"]["cumple"] and t["veredicto"] == "Detenido: V0"


def test_t3_completo_borradas_y_no_borradas(tmp_path):
    _prueba(tmp_path, T1_OK, T2_OK, {})
    t3 = informe_prueba.tabla_prueba(tmp_path)["t3"]
    assert set(t3) == {"C", "D", "E"}
    e = t3["E"]
    assert e["T1_borradas"]["antes"]["acierto"] == pytest.approx(0.80, abs=0.1)
    assert e["T1_borradas"]["despues"]["acierto"] == pytest.approx(e["T1_borradas"]["A"]["acierto"]) and e["T1_borradas"]["despues_menos_A_puntos"] == pytest.approx(0.0)
    assert e["T2_si"]["borradas_despues"] < e["T2_si"]["borradas_antes"]
    assert e["T1_no_borradas"]["diferencia"]["puntos"] == pytest.approx(0.0) and e["T1_no_borradas"]["despues"]["n"] == 450
    assert e["T2_no_borradas"]["despues"]["n"] == 150 * 3 + 600  # no borradas guardadas + los 200 nunca guardados por persona


def test_secundarios_con_e_y_complementariedad(tmp_path):
    _prueba(tmp_path, T1_OK, T2_OK, {})
    a = informe_prueba.tabla_prueba(tmp_path)["analisis"]
    assert set(a["premisa_por_brazo"]) == {"A", "B", "C", "E"} and "E0" in a["t2"] and "E" in a["t2"]
    c = a["complementariedad"]["total"]
    assert c["ambos"] + c["solo_a"] + c["solo_b"] + c["ninguno"] == c["n"] == 600
    assert c["al_menos_uno"] >= max(0.6, 0.8) - 1e-9 and set(a["complementariedad"]["por_persona"]) == set(PERSONAS)
    assert a["premisa_c"]["pct_trajo"] == pytest.approx(2 / 3, abs=0.01)


def test_markdown_de_la_tabla_y_el_informe(tmp_path):
    _prueba(tmp_path, T1_OK, T2_OK, {"A": False})
    (tmp_path / "resultados" / "prueba" / "pares_candidatos.json").write_text(json.dumps({"p1": {"n_notas": 200, "pares": 3}}))
    (tmp_path / "resultados" / "prueba" / "memoria_p1.json").write_text(json.dumps({"n_notas": 200, "tokens": 4400, "bytes": 937e6, "disco_bytes": 937e6}))
    t = informe_prueba.tabla_prueba(tmp_path)
    md = informe_prueba_md.a_markdown_prueba(t)
    for texto in ("Veredicto: **Seguir**", "C2 (i) exactitud", "C2 (ii) AUC", "A frente al azar", "E − C por persona", "T3 completo",
                  "No borradas", "(a) T2 sin sesgo", "(b)", "(c) Fuga", "(d) Sesgo de letra", "(e) Complementariedad", "Latencia",
                  "Tokens de prompt", "pares candidatos", "MB por nota"):
        assert texto in md, texto
    informe = informe_prueba_md.a_informe(t)
    for texto in ("Veredicto (6.5): Seguir", "aproximación", "Lo que no funcionó", "Qué se probaría después", "Azar: 25 %"):
        assert texto in informe, texto
    assert len(informe.splitlines()) < 80


def test_la_cadena_de_la_prueba_es_de_una_pieza_y_en_orden():
    from memoria_interna import cadena

    et = [(e.tipo, e.nombre) for e in cadena.ETAPAS["gpu-prueba"]]
    assert et == [("tanda", "p_base"), ("tanda", "p_borrado"), ("verificar", "pares"), ("verificar", "completa"),
                  ("tabla", "PRUEBA"), ("revision", "la prueba terminó (punto 4)")]
    assert [t for t, _ in et].count("revision") == 1  # ningún punto de revisión dentro
