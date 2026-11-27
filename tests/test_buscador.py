import torch

from memoria_interna.buscador import Buscador
from tests.toy import embeddings_falsos

NOTAS = {f"n{i}": f"texto de la nota {i}" for i in range(20)}


def _b() -> Buscador:
    return Buscador.construir(embeddings_falsos, NOTAS)


def test_buscar_devuelve_los_n_mas_parecidos_en_orden():
    b = _b()
    consulta = embeddings_falsos([NOTAS["n7"]])[0]
    r = b.buscar(consulta, 3)
    assert len(r) == 3 and r[0] == "n7"
    sims = (b.vectores @ consulta).tolist()
    esperado = sorted(range(20), key=lambda i: -sims[i])[:3]
    assert list(r) == [f"n{i}" for i in esperado]


def test_sin_quita_notas_y_nunca_las_devuelve():
    b = _b().sin({"n7", "n3"})
    assert len(b.ids) == 18
    consulta = embeddings_falsos([NOTAS["n7"]])[0]
    assert "n7" not in b.buscar(consulta, 18) and "n3" not in b.buscar(consulta, 18)


def test_buscar_con_n_mayor_que_las_notas_devuelve_todas():
    assert len(_b().buscar(torch.ones(8), 50)) == 20
