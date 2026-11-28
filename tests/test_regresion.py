import json

import pytest

from memoria_interna import bloques, regresion
from memoria_interna.bloques import Trabajo

PL = "asistente-a"


def escribir(raiz, conjunto, trabajo, filas):
    ruta = trabajo.ruta(raiz, conjunto)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text("\n".join(json.dumps(f) for f in filas) + "\n")


def fila(i, logprobs, elegido=None, examen="T1"):
    elegido = max(range(len(logprobs)), key=logprobs.__getitem__) if elegido is None else elegido
    return {"item_id": f"d1:{examen}:x:{i}", "elegido": elegido, "logprobs": logprobs, "acierto": True}


T = Trabajo("A", "d1", "T1", PL)
CPU, GPU = "piloto-cpu/desarrollo", "desarrollo"


def comparar(raiz, trabajos=(T,)):
    return regresion.comparar(list(trabajos), raiz, GPU, CPU)


def test_margen_es_la_diferencia_entre_las_dos_mayores_logprobs():
    assert regresion.margen([-0.1, -2.0, -3.0, -5.0]) == pytest.approx(1.9)
    assert regresion.margen([-2.3, -0.1]) == pytest.approx(2.2)


def test_identico_pasa_con_diferencia_maxima_cero(tmp_path):
    f = [fila(i, [-0.1, -3.0, -4.0, -5.0]) for i in range(5)]
    escribir(tmp_path, CPU, T, f), escribir(tmp_path, GPU, T, f)
    r = comparar(tmp_path)
    assert r["pasa"] and r["n_comparados"] == 5 and r["max_dif_logprob"] == 0.0 and r["fallos"] == []


def test_diferencias_pequenas_con_la_misma_opcion_pasan_y_se_reporta_la_maxima(tmp_path):
    escribir(tmp_path, CPU, T, [fila(0, [-0.1, -3.0, -4.0, -5.0]), fila(1, [-1.0, -0.5, -4.0, -5.0])])
    escribir(tmp_path, GPU, T, [fila(0, [-0.1001, -3.0, -4.0, -5.0]), fila(1, [-1.002, -0.502, -4.0, -5.0])])
    r = comparar(tmp_path)
    assert r["pasa"] and r["max_dif_logprob"] == pytest.approx(0.002)


def test_un_desacuerdo_con_margen_de_cpu_mayor_que_0_05_es_fallo(tmp_path):
    escribir(tmp_path, CPU, T, [fila(0, [-0.1, -3.0, -4.0, -5.0]), fila(1, [-0.1, -3.0, -4.0, -5.0])])
    escribir(tmp_path, GPU, T, [fila(0, [-0.1, -3.0, -4.0, -5.0]), fila(1, [-3.0, -0.1, -4.0, -5.0])])
    r = comparar(tmp_path)
    assert not r["pasa"] and [x["item_id"] for x in r["fallos"]] == ["d1:T1:x:1"]
    assert r["fallos"][0]["margen_cpu"] == pytest.approx(2.9)


def test_un_cambio_de_opcion_con_margen_de_cpu_hasta_0_05_se_reporta_pero_no_falla(tmp_path):
    escribir(tmp_path, CPU, T, [fila(0, [-1.00, -1.04, -4.0, -5.0])])  # margen 0,04
    escribir(tmp_path, GPU, T, [fila(0, [-1.04, -1.00, -4.0, -5.0])])
    r = comparar(tmp_path)
    assert r["pasa"] and len(r["cambios_bajo_margen"]) == 1 and r["fallos"] == []


def test_el_margen_justo_en_0_05_no_cuenta_como_mayor(tmp_path):
    escribir(tmp_path, CPU, T, [fila(0, [-1.00, -1.05, -4.0, -5.0])])
    escribir(tmp_path, GPU, T, [fila(0, [-1.05, -1.00, -4.0, -5.0])])
    assert comparar(tmp_path)["pasa"]


def test_en_t2_el_margen_es_entre_si_y_no(tmp_path):
    t2 = Trabajo("A", "d1", "T2", PL)
    escribir(tmp_path, CPU, t2, [fila(0, [-0.1, -2.4], examen="T2")])
    escribir(tmp_path, GPU, t2, [fila(0, [-2.4, -0.1], examen="T2")])
    assert not comparar(tmp_path, [t2])["pasa"]


def test_sin_archivo_de_cpu_se_reporta_sin_referencia_y_no_falla(tmp_path):
    escribir(tmp_path, GPU, T, [fila(0, [-0.1, -3.0, -4.0, -5.0])])
    r = comparar(tmp_path)
    assert r["pasa"] and r["sin_referencia"] == [str(T.ruta(tmp_path, GPU).relative_to(tmp_path))] and r["n_comparados"] == 0


def test_solo_se_comparan_los_items_en_comun_y_se_cuentan_los_que_sobran(tmp_path):
    escribir(tmp_path, CPU, T, [fila(i, [-0.1, -3.0, -4.0, -5.0]) for i in range(4)])
    escribir(tmp_path, GPU, T, [fila(i, [-0.1, -3.0, -4.0, -5.0]) for i in range(2, 7)])
    r = comparar(tmp_path)
    assert r["n_comparados"] == 2 and r["solo_cpu"] == 2 and r["solo_gpu"] == 3


def test_agrupa_por_brazo_y_la_falla_de_un_brazo_hace_fallar_el_conjunto(tmp_path):
    b = Trabajo("B", "d1", "T1", PL)
    escribir(tmp_path, CPU, T, [fila(0, [-0.1, -3.0, -4.0, -5.0])]), escribir(tmp_path, GPU, T, [fila(0, [-0.1, -3.0, -4.0, -5.0])])
    escribir(tmp_path, CPU, b, [fila(0, [-0.1, -3.0, -4.0, -5.0])]), escribir(tmp_path, GPU, b, [fila(0, [-3.0, -0.1, -4.0, -5.0])])
    r = comparar(tmp_path, [T, b])
    assert not r["pasa"] and r["por_brazo"]["A"]["pasa"] and not r["por_brazo"]["B"]["pasa"]


def test_los_registros_no_cabe_se_ignoran(tmp_path):
    f = [{"item_id": "d1:T1:x:0", "no_cabe": "x", "tokens_prompt": 9000, "persona": "d1", "examen": "T1"}]
    escribir(tmp_path, CPU, T, f), escribir(tmp_path, GPU, T, f)
    assert comparar(tmp_path)["n_comparados"] == 0


def test_markdown_con_diferencia_maxima_y_veredicto(tmp_path):
    f = [fila(0, [-0.1, -3.0, -4.0, -5.0])]
    escribir(tmp_path, CPU, T, f), escribir(tmp_path, GPU, T, f)
    md = regresion.a_markdown(comparar(tmp_path), "plantilla")
    assert "plantilla" in md and "PASA" in md and "0.05" in md


def test_selecciones_iguales_y_cambiadas():
    igual = regresion.comparar_selecciones({"plantilla": "asistente-a", "c": "x"}, {"plantilla": "asistente-a", "c": "x"})
    assert igual["cambio"] is False
    otra = regresion.comparar_selecciones({"plantilla": "asistente-b", "c": "x"}, {"plantilla": "asistente-a", "c": "x"})
    assert otra["cambio"] is True and otra["plantilla"] == {"gpu": "asistente-b", "cpu": "asistente-a"}
