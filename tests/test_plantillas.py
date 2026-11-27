import math

import pytest
import torch

from memoria_interna import plantillas, puntuacion
from memoria_interna.examen import Item


class Toy:
    """Tokenizador de juguete: un id por carácter."""

    bos_token_id = 1

    def __call__(self, texto, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [2 + ord(c) % 90 for c in texto]}


TOK = Toy()
T1 = Item("p:T1:x", "p", "T1", "Where should I eat?", ("a one", "b two", "c three", "d four"), 2, "x", True)
T2 = Item("p:T2:x", "p", "T2", "I like tea.", ("Yes", "No"), 0, "x", True)
PALABRAS_PROHIBIDAS = ("preference", "memory", "remember", "note")


def test_hay_cuatro_candidatas_con_nombres_distintos():
    assert len(plantillas.CANDIDATAS) == 4
    assert len({p.nombre for p in plantillas.CANDIDATAS}) == 4


@pytest.mark.parametrize("p", plantillas.CANDIDATAS, ids=lambda p: p.nombre)
def test_ninguna_candidata_menciona_preferencias_ni_memoria(p):
    for campo in (p.encabezado, p.t1, p.t2):
        assert not any(w in campo.lower() for w in PALABRAS_PROHIBIDAS), (p.nombre, campo)


def test_la_nota_esta_en_primera_persona():
    assert plantillas.nota("I like tea.") == 'I told you earlier: "I like tea."\n'


def test_piezas_sin_notas_y_con_tres_comparten_pre_y_ask():
    p = plantillas.CANDIDATAS[0]
    a = plantillas.piezas(TOK, p, T1, [])
    b = plantillas.piezas(TOK, p, T1, ["one", "two", "three"])
    assert a.ids_notas == () and len(b.ids_notas) == 3
    assert torch.equal(a.ids_pre, b.ids_pre) and torch.equal(a.ids_ask, b.ids_ask)
    assert a.ids_pre[0].item() == TOK.bos_token_id


def test_las_notas_se_tokenizan_por_separado_con_la_plantilla():
    p = plantillas.CANDIDATAS[0]
    z = plantillas.piezas(TOK, p, T2, ["I like tea."])
    esperado = torch.tensor(TOK(plantillas.nota("I like tea."))["input_ids"])
    assert torch.equal(z.ids_notas[0], esperado)


def test_ask_de_t1_lleva_las_opciones_con_letras_y_cierra_el_turno():
    p = plantillas.CANDIDATAS[0]
    z = plantillas.piezas(TOK, p, T1, [])
    texto = p.t1.format(pregunta=T1.texto, opciones="A. a one\nB. b two\nC. c three\nD. d four")
    esperado = TOK(texto + plantillas.CIERRE)["input_ids"]
    assert z.ids_ask.tolist() == esperado


def test_ask_de_t2_usa_el_enunciado():
    p = plantillas.CANDIDATAS[1]
    z = plantillas.piezas(TOK, p, T2, [])
    assert z.ids_ask.tolist() == TOK(p.t2.format(enunciado="I like tea.") + plantillas.CIERRE)["input_ids"]


def test_etiquetas_de_cada_examen():
    assert plantillas.etiquetas(T1) == ["A", "B", "C", "D"]
    assert plantillas.etiquetas(T2) == ["Yes", "No"]


def test_ids_de_opciones_acepta_un_token_y_rechaza_varios():
    assert len(puntuacion.ids_de_opciones(TOK, ["A", "B", "C", "D"])) == 4
    with pytest.raises(ValueError, match="Yes"):
        puntuacion.ids_de_opciones(TOK, ["Yes", "No"])


def test_elegir_devuelve_el_mayor_y_logprobs_que_suman_uno():
    logits = torch.zeros(50)
    logits[7], logits[9] = 3.0, 1.0
    indice, lp = puntuacion.elegir(logits, [5, 7, 9])
    assert indice == 1
    assert math.isclose(sum(math.exp(x) for x in lp), 1.0, rel_tol=1e-9)


def test_elegir_en_empate_toma_el_menor_indice():
    assert puntuacion.elegir(torch.zeros(10), [4, 5, 6])[0] == 0


def test_elegir_ignora_los_tokens_fuera_de_las_opciones():
    logits = torch.zeros(10)
    logits[0] = 100.0  # un token enorme que no es opción
    logits[3] = 1.0
    assert puntuacion.elegir(logits, [3, 4])[0] == 0
