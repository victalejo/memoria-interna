import math

import pytest
import torch

from memoria_interna import brazos, lectura, plantillas
from memoria_interna.atencion import Filtro
from memoria_interna.buscador import Buscador
from memoria_interna.modelos import modelo_diminuto
from tests.toy import Toy, embeddings_falsos, item_t1, item_t2, unidades

TOK = Toy()
PLANTILLA = plantillas.CANDIDATAS[2]
US = unidades(12)


def _rec(dtype=torch.float32, brazos_=("A", "B", "C", "D", "E0", "E"), **kw):
    modelo = modelo_diminuto(dtype, semilla=0)
    return brazos.preparar(
        modelo, TOK, PLANTILLA, US, brazos=set(brazos_), semilla=3,
        codificar_docs=embeddings_falsos, codificar_consulta=embeddings_falsos,
        n_notas_c=3, filtro=Filtro(k=8, umbral=None, puntaje="nativo"), **kw,
    )


def _pre(rec):
    return plantillas.pre_ids(TOK, PLANTILLA)


def test_a_recibe_solo_pre_y_pregunta():
    rec = _rec(brazos_=("A",))
    it = item_t1(US[2])
    ids = brazos.ids_prompt("A", it, rec)
    p = plantillas.piezas(TOK, PLANTILLA, it, [])
    assert torch.equal(ids, torch.cat([p.ids_pre, p.ids_ask]))


def test_b_recibe_pre_nota_correcta_y_pregunta():
    rec = _rec(brazos_=("B",))
    it = item_t1(US[2])
    p = plantillas.piezas(TOK, PLANTILLA, it, [US[2].preferencia])
    assert torch.equal(brazos.ids_prompt("B", it, rec), torch.cat([p.ids_pre, *p.ids_notas, p.ids_ask]))


def test_b_en_t2_no_guardado_recibe_una_nota_al_azar_de_la_persona_estable():
    rec = _rec(brazos_=("B",))
    it = item_t2("something never stored", None)
    a, b = brazos.ids_prompt("B", it, rec), brazos.ids_prompt("B", it, rec)
    assert torch.equal(a, b)
    p0 = plantillas.piezas(TOK, PLANTILLA, it, [])
    assert len(a) > len(p0.ids_pre) + len(p0.ids_ask)  # sí lleva una nota
    notas = [plantillas.nota(u.preferencia) for u in US]
    cuerpo = a[len(p0.ids_pre) : len(a) - len(p0.ids_ask)].tolist()
    assert any(cuerpo == TOK(n)["input_ids"] for n in notas)


def test_c_trae_las_n_notas_mas_parecidas_con_la_mas_parecida_junto_a_la_pregunta():
    rec = _rec(brazos_=("C",))
    it = item_t1(US[4])
    ids = brazos.ids_prompt("C", it, rec)
    buscador = Buscador.construir(embeddings_falsos, {u.id: u.preferencia for u in US})
    top = buscador.buscar(embeddings_falsos([it.texto])[0], 3)
    textos = [rec.textos[i] for i in reversed(top)]
    p = plantillas.piezas(TOK, PLANTILLA, it, textos)
    assert torch.equal(ids, torch.cat([p.ids_pre, *p.ids_notas, p.ids_ask]))


@pytest.mark.parametrize("brazo", ["A", "B", "C", "D", "E0", "E"])
def test_responder_devuelve_una_respuesta_completa(brazo):
    rec = _rec()
    r = brazos.responder(brazo, item_t1(US[1]), rec)
    assert 0 <= r.indice < 4 and len(r.logprobs) == 4
    assert math.isclose(sum(math.exp(x) for x in r.logprobs), 1.0, rel_tol=1e-6)
    assert r.latencia_ms > 0 and r.tokens_prompt > 0 and r.tokens_procesados > 0


def test_responder_en_t2_usa_si_no():
    rec = _rec()
    r = brazos.responder("B", item_t2(US[3].preferencia, US[3].id), rec)
    assert len(r.logprobs) == 2


def test_d_con_prefijo_en_cache_da_lo_mismo_que_el_prompt_completo_mas_largo_que_la_ventana():
    rec = _rec(dtype=torch.float64, brazos_=("D",), trozo_prefijo=50)
    it = item_t1(US[5])
    p = plantillas.piezas(TOK, PLANTILLA, it, [u.preferencia for u in US])
    ids = torch.cat([p.ids_pre, *p.ids_notas, p.ids_ask])
    assert len(ids) - len(p.ids_ask) > 64  # el prefijo supera la ventana deslizante del diminuto
    with torch.no_grad():
        completo = rec.modelo(input_ids=ids[None], use_cache=False).logits[0, -1]
    cacheado = brazos.logits_ultimo("D", it, rec)
    assert (completo - cacheado).abs().max().item() < 1e-9


def test_d_no_cabe_si_el_prefijo_supera_el_contexto():
    modelo = modelo_diminuto(torch.float32, semilla=0)  # contexto de 512 tokens
    rec = brazos.preparar(modelo, TOK, PLANTILLA, unidades(60), brazos={"D"}, semilla=3)
    assert isinstance(rec.prefijo_d, brazos.NoCabe)
    assert isinstance(brazos.responder("D", item_t1(unidades(60)[0]), rec), brazos.NoCabe)


def test_e0_coincide_con_logits_con_memoria():
    rec = _rec(brazos_=("E0",))
    it = item_t1(US[1])
    p = plantillas.piezas(TOK, PLANTILLA, it, [])
    esperado = lectura.logits_con_memoria(rec.modelo, p.ids_pre, p.ids_ask, rec.almacen)[-1]
    # logits_to_keep=1 cambia la forma de la última multiplicación: igual salvo el último bit.
    assert (brazos.logits_ultimo("E0", it, rec) - esperado).abs().max().item() < 1e-5


def test_e_sin_filtro_configurado_falla():
    rec = _rec(brazos_=("E",))
    sin = type(rec)(**{**rec.__dict__, "filtro": None})
    with pytest.raises(ValueError, match="filtro"):
        brazos.responder("E", item_t1(US[1]), sin)


def test_sin_notas_borra_de_todas_las_estructuras():
    rec = _rec()
    borrado = rec.sin_notas({US[0].id, US[1].id})
    assert US[0].id not in borrado.textos and len(borrado.textos) == 10
    assert len(borrado.buscador.ids) == 10 and len(borrado.almacen.notas) == 10
    it = item_t1(US[0])
    assert US[0].id not in [n.id for n in borrado.almacen.notas]
    # D se reconstruye sin esas notas: tiene menos tokens que antes
    assert borrado.prefijo_d.n_tokens < rec.prefijo_d.n_tokens
    brazos.responder("C", it, borrado)
    brazos.responder("E", it, borrado)


def test_construir_almacen_en_bloque_es_igual_que_con_nota_una_a_una():
    modelo = modelo_diminuto(torch.float32, semilla=0)
    pre = plantillas.pre_ids(TOK, PLANTILLA)
    notas = {u.id: torch.tensor(TOK(plantillas.nota(u.preferencia))["input_ids"]) for u in US[:4]}
    en_bloque = lectura.construir_almacen(modelo, pre, notas)
    a = lectura.Almacen.vacio(modelo, len(pre))
    for i, ids in notas.items():
        a = a.con_nota(i, *lectura.codificar_nota(modelo, pre, ids))
    assert en_bloque.notas == a.notas and en_bloque.hueco == a.hueco
    assert all(torch.equal(x, y) for x, y in zip(en_bloque.llaves + en_bloque.valores, a.llaves + a.valores))


def test_solo_ultimo_devuelve_la_ultima_fila():
    modelo = modelo_diminuto(torch.float32, semilla=0)
    pre = plantillas.pre_ids(TOK, PLANTILLA)
    al = lectura.construir_almacen(modelo, pre, {"n": torch.tensor(TOK("abcdef")["input_ids"])})
    ask = torch.tensor(TOK("hello there")["input_ids"])
    todo = lectura.logits_con_memoria(modelo, pre, ask, al)
    ultimo = lectura.logits_con_memoria(modelo, pre, ask, al, solo_ultimo=True)
    assert ultimo.shape == (1, 128) and torch.allclose(ultimo[0], todo[-1], atol=1e-5)


# --- D sin copiar la caché: el estado del prefijo no cambia entre preguntas -----------------

def _snapshot(prefijo):
    """Copia profunda de los tensores del prefijo, para comparar después."""
    return [
        (l.keys.clone(), l.values.clone(), getattr(l, "cumulative_length", None))
        for l in prefijo.cache.layers
    ]


def _igual(prefijo, snap):
    return all(
        torch.equal(l.keys, k) and torch.equal(l.values, v) and getattr(l, "cumulative_length", None) == c
        for l, (k, v, c) in zip(prefijo.cache.layers, snap)
    )


def _rec_d(dtype=torch.float32):
    return _rec(dtype=dtype, brazos_=("D",), trozo_prefijo=50)


def test_d_deja_la_cache_del_prefijo_intacta_despues_de_cada_pregunta():
    rec = _rec_d()
    snap = _snapshot(rec.prefijo_d)
    for u in US[:4]:
        brazos.responder("D", item_t1(u), rec)
        assert _igual(rec.prefijo_d, snap)


def test_d_x_y_x_da_x_identico_bit_a_bit():
    rec = _rec_d()
    x, y = item_t1(US[2]), item_t1(US[9])
    a = brazos.logits_ultimo("D", x, rec)
    brazos.logits_ultimo("D", y, rec)
    b = brazos.logits_ultimo("D", x, rec)
    assert torch.equal(a, b)


def test_d_el_resultado_no_depende_de_que_items_se_corrieron_antes():
    x = item_t1(US[2])
    solo = brazos.logits_ultimo("D", x, _rec_d())
    rec = _rec_d()
    for u in (US[7], US[0], US[11]):
        brazos.responder("D", item_t1(u), rec)
    assert torch.equal(brazos.logits_ultimo("D", x, rec), solo)


def test_d_restaura_la_cache_aunque_la_pasada_falle(monkeypatch):
    rec = _rec_d()
    snap = _snapshot(rec.prefijo_d)
    original = rec.modelo.forward

    def falla(*a, **k):
        original(*a, **k)  # llega a actualizar la caché
        raise RuntimeError("fallo simulado")

    monkeypatch.setattr(rec.modelo, "forward", falla)
    with pytest.raises(RuntimeError):
        brazos.responder("D", item_t1(US[1]), rec)
    monkeypatch.undo()
    assert _igual(rec.prefijo_d, snap)


def test_d_no_deja_hooks_registrados():
    rec = _rec_d()
    brazos.responder("D", item_t1(US[1]), rec)
    for capa in rec.modelo.model.layers:
        assert len(capa.self_attn._forward_hooks) == 0


def test_d_guarda_la_posicion_de_cada_nota_y_su_cercania_a_la_ventana():
    # La pregunta del juguete mide ~165 tokens: con ventana 300 la última nota cabe y la primera no.
    modelo = modelo_diminuto(torch.float32, semilla=0, ventana=300)
    rec = brazos.preparar(modelo, TOK, PLANTILLA, US, brazos={"D"}, semilla=3, trozo_prefijo=50)
    pos = rec.prefijo_d.posiciones
    assert list(pos) == [u.id for u in US]
    assert pos[US[0].id][0] == len(rec.ids_pre)
    assert all(pos[a.id][1] == pos[b.id][0] for a, b in zip(US, US[1:]))
    assert pos[US[-1].id][1] == rec.prefijo_d.n_tokens
    primera, ultima = item_t1(US[0]), item_t1(US[-1])
    r0, r1 = brazos.responder("D", primera, rec), brazos.responder("D", ultima, rec)
    assert r0.posicion_nota == pos[US[0].id][0] and r1.posicion_nota == pos[US[-1].id][0]
    assert r0.nota_en_ventana is False and r1.nota_en_ventana is True


def test_d_sin_nota_no_tiene_posicion():
    rec = _rec_d()
    r = brazos.responder("D", item_t2("never stored statement", None), rec)
    assert r.posicion_nota is None and r.nota_en_ventana is None


def test_c_registra_las_notas_recuperadas_la_mas_parecida_primero():
    rec = _rec(brazos_=("C",))
    it = item_t1(US[4])
    r = brazos.responder("C", it, rec)
    buscador = Buscador.construir(embeddings_falsos, {u.id: u.preferencia for u in US})
    assert list(r.recuperadas) == list(buscador.buscar(embeddings_falsos([it.texto])[0], 3))


def test_los_otros_brazos_no_registran_recuperadas():
    rec = _rec()
    assert brazos.responder("B", item_t1(US[1]), rec).recuperadas is None


def test_construir_almacen_deja_una_sola_reserva_por_capa_y_conserva_la_forma():
    modelo = modelo_diminuto(torch.float32, semilla=0)
    pre = plantillas.pre_ids(TOK, PLANTILLA)
    notas = {u.id: torch.tensor(TOK(plantillas.nota(u.preferencia))["input_ids"]) for u in US[:5]}
    al = lectura.construir_almacen(modelo, pre, notas)
    total = sum(len(t) for t in notas.values())
    for k in al.llaves + al.valores:
        assert k.shape == (2, total, 16) and k.is_contiguous()
        assert k.untyped_storage().nbytes() == k.numel() * k.element_size()  # sin reserva sobrante
