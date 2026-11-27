from collections import Counter

import pytest

from memoria_interna import examen
from memoria_interna.prefeval import Unidad, normalizar


def _us(prefijo: str, n: int = 200) -> tuple[Unidad, ...]:
    return tuple(
        Unidad(f"{prefijo}:{i}", "tema", f"{prefijo} pref {i}", f"{prefijo} q {i}",
               tuple(f"{prefijo}-{i}-{k}" for k in range(4)))
        for i in range(n)
    )


PROPIAS, OTRAS = _us("a"), _us("b") + _us("c")


def test_t1_da_200_items_con_la_correcta_50_veces_en_cada_letra():
    items = examen.items_t1("d1", PROPIAS, semilla=1)
    assert len(items) == 200
    assert Counter(i.correcta for i in items) == {0: 50, 1: 50, 2: 50, 3: 50}
    for it, u in zip(items, PROPIAS):
        assert it.examen == "T1" and it.guardada and it.id_nota == u.id
        assert it.texto == u.pregunta
        assert set(it.opciones) == set(u.opciones) and it.opciones[it.correcta] == u.opciones[0]


def test_t1_estable_con_la_semilla_y_distinto_con_otra():
    a = examen.items_t1("d1", PROPIAS, semilla=1)
    assert a == examen.items_t1("d1", PROPIAS, semilla=1)
    assert [i.opciones for i in a] != [i.opciones for i in examen.items_t1("d1", PROPIAS, semilla=2)]


def test_t2_da_400_items_mitad_guardados_y_mitad_no():
    items = examen.items_t2("d1", PROPIAS, OTRAS, semilla=1)
    assert len(items) == 400
    guardados = [i for i in items if i.guardada]
    no = [i for i in items if not i.guardada]
    assert len(guardados) == len(no) == 200
    assert all(i.opciones == ("Yes", "No") for i in items)
    assert all(i.correcta == 0 for i in guardados) and all(i.correcta == 1 for i in no)
    assert all(i.id_nota is not None for i in guardados) and all(i.id_nota is None for i in no)


def test_t2_ningun_negativo_coincide_con_una_nota_de_la_persona():
    otras = OTRAS[:50] + tuple(
        Unidad(f"x:{i}", "t", p.preferencia.upper() + "  ", "q", p.opciones) for i, p in enumerate(PROPIAS[:30])
    ) + OTRAS[50:]
    items = examen.items_t2("d1", PROPIAS, otras, semilla=1)
    propias = {normalizar(u.preferencia) for u in PROPIAS}
    negativos = [normalizar(i.texto) for i in items if not i.guardada]
    assert not (set(negativos) & propias)
    assert len(set(negativos)) == 200


def test_t2_falla_si_no_hay_negativos_suficientes():
    with pytest.raises(ValueError, match="negativos"):
        examen.items_t2("d1", PROPIAS, OTRAS[:100], semilla=1)


def test_ids_de_items_unicos():
    items = examen.items_t1("d1", PROPIAS, 1) + examen.items_t2("d1", PROPIAS, OTRAS, 1)
    assert len({i.id for i in items}) == 600


def test_bloque_borrado_son_50_ids_de_la_persona_y_estable():
    b = examen.bloque_borrado(PROPIAS, semilla=1)
    assert len(b) == 50 and b <= {u.id for u in PROPIAS}
    assert b == examen.bloque_borrado(PROPIAS, semilla=1)
    assert b != examen.bloque_borrado(PROPIAS, semilla=2)
    assert isinstance(b, frozenset)
