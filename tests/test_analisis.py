import numpy as np
import pytest

from memoria_interna import analisis


def r(item, persona="d1", examen="T1", elegido=0, correcta=0, logprobs=(0.0, -1.0), acierto=None, **extra):
    acierto = (elegido == correcta) if acierto is None else acierto
    return {"item_id": f"{persona}:{examen}:{item}", "persona": persona, "examen": examen, "elegido": elegido,
            "correcta": correcta, "logprobs": list(logprobs), "acierto": acierto, **extra}


# --- (a) AUC del margen en T2 -------------------------------------------------------------

def test_auc_separable_es_1_y_al_reves_es_0_y_empates_valen_medio():
    assert analisis.auc([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert analisis.auc([1.0, 2.0], [3.0, 4.0]) == 0.0
    assert analisis.auc([1.0, 1.0], [1.0, 1.0]) == 0.5
    assert analisis.auc([2.0, 0.0], [1.0]) == 0.5  # gana una, pierde otra


def regs_t2(margen_guardada, margen_no, persona="d1"):
    out = []
    for i, m in enumerate(margen_guardada):
        out.append(r(f"g{i}", persona, "T2", elegido=0 if m > 0 else 1, correcta=0, logprobs=(m, 0.0)))
    for i, m in enumerate(margen_no):
        out.append(r(f"n{i}", persona, "T2", elegido=0 if m > 0 else 1, correcta=1, logprobs=(m, 0.0)))
    return out


def test_analisis_t2_da_auc_ic_y_tasa_de_si_por_clase():
    guardados = list(np.linspace(1.0, 3.0, 40))
    nunca = list(np.linspace(-3.0, -1.0, 40))
    a = analisis.analisis_t2({"B": regs_t2(guardados, nunca)}, n_boot=500)["B"]
    assert a["auc"] == 1.0 and a["ic"] == (1.0, 1.0)
    assert a["si_guardada"] == 1.0 and a["si_no_guardada"] == 0.0
    assert a["n_guardada"] == a["n_no_guardada"] == 40


def test_un_brazo_que_dice_si_a_todo_tiene_tasa_100_pero_el_auc_puede_ser_alto():
    # siempre «sí» (margen positivo) pero con más margen cuando la nota existe: exactitud 50 %, AUC 1
    regs = regs_t2([5.0 + i * 0.01 for i in range(30)], [0.5 + i * 0.01 for i in range(30)])
    a = analisis.analisis_t2({"C": regs}, n_boot=200)["C"]
    assert a["si_guardada"] == a["si_no_guardada"] == 1.0 and a["auc"] == 1.0


def test_el_ic_del_auc_es_estable_con_la_semilla_y_contiene_la_estimacion():
    rng = np.random.default_rng(1)
    regs = regs_t2(list(rng.normal(0.5, 1, 60)), list(rng.normal(0, 1, 60)))
    a = analisis.auc_con_ic(regs, n_boot=500)
    assert a == analisis.auc_con_ic(regs, n_boot=500) and a[1] <= a[0] <= a[2]


# --- (b) premisa de la apuesta -------------------------------------------------------------

def test_premisa_c_porcentaje_que_la_trajo_y_acierto_separado():
    regs, recup = [], {}
    for i in range(40):
        iid = f"d1:T1:tema:{i}"
        trajo = i < 30
        recup[iid] = [f"tema:{i}" if trajo else "tema:999", "tema:998"]
        regs.append(r(f"tema:{i}", acierto=(i < 27) or (i >= 36)))  # acierta 27 de 30 cuando la trajo; 4 de 10 si no
    p = analisis.premisa_c(regs, recup, n_boot=300)
    assert p["n"] == 40 and p["pct_trajo"] == pytest.approx(0.75)
    assert p["trajo"]["n"] == 30 and p["trajo"]["acierto"] == pytest.approx(0.9)
    assert p["no_trajo"]["n"] == 10 and p["no_trajo"]["acierto"] == pytest.approx(0.4)


def test_premisa_c_lee_recuperadas_del_registro_si_existe():
    regs = [r("tema:1", recuperadas=["tema:1", "x"]), r("tema:2", recuperadas=["y"])]
    p = analisis.premisa_c(regs, None, n_boot=50)
    assert p["pct_trajo"] == 0.5


def test_premisa_c_falla_si_no_hay_de_donde_sacar_las_recuperadas():
    with pytest.raises(ValueError, match="recuperadas"):
        analisis.premisa_c([r("tema:1")], None, n_boot=10)


# --- (c) fuga de T1 -------------------------------------------------------------------------

def test_fuga_separa_el_acierto_de_cada_brazo_segun_a_acierte_o_falle():
    a = [r(str(i), acierto=i < 20) for i in range(40)]
    b = [r(str(i), acierto=True) for i in range(40)]
    c = [r(str(i), acierto=(i < 20)) for i in range(40)]  # solo acierta donde A acierta
    f = analisis.fuga_t1({"A": a, "B": b, "C": c}, n_boot=100)
    assert "A" not in f
    assert f["B"]["A_acierta"]["acierto"] == 1.0 and f["B"]["A_falla"]["acierto"] == 1.0
    assert f["C"]["A_acierta"]["acierto"] == 1.0 and f["C"]["A_falla"]["acierto"] == 0.0
    assert f["C"]["A_acierta"]["n"] == f["C"]["A_falla"]["n"] == 20


# --- (d) sesgo de letra ---------------------------------------------------------------------

def test_sesgo_de_letra_cuenta_la_correcta_y_la_elegida_por_brazo():
    regs = [r(str(i), elegido=0, correcta=i % 4) for i in range(40)]
    s = analisis.sesgo_letra({"A": regs})
    assert s["correcta"] == {"A": 10, "B": 10, "C": 10, "D": 10}
    assert s["elegida"]["A"] == {"A": 40, "B": 0, "C": 0, "D": 0}
    assert s["porcentaje_elegida"]["A"]["A"] == pytest.approx(100.0)


def test_el_markdown_de_analisis_menciona_los_cuatro_analisis():
    regs = {b: [r(str(i), acierto=i % 2 == 0, elegido=i % 4, correcta=i % 4) for i in range(40)] for b in ("A", "B")}
    t2 = {b: regs_t2([1.0] * 20, [-1.0] * 20) for b in ("A", "B")}
    md = analisis.a_markdown(analisis.analisis_completo(regs, t2, None, n_boot=50))
    for texto in ("AUC", "fuga", "letra", "T2"):
        assert texto.lower() in md.lower()
