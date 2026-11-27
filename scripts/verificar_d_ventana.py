"""D con prefijo en caché contra el prompt entero sin caché, cruzando la ventana deslizante.

Persona d1, plantilla provisional, 4 ítems con la nota DENTRO de la ventana y 4 con la nota FUERA
(medido sobre la última posición de la pregunta). Después, sin fugas entre preguntas: X, Y, X con el
modelo real. Lanzar con scripts/lanzar.sh. Solo desarrollo.
"""

import json
import time
from pathlib import Path

import torch

import memoria_interna  # noqa: F401
from memoria_interna import brazos, entorno, examen, limites, modelos, personas, plantillas, puntuacion

RAIZ = Path(__file__).resolve().parent.parent
PLANTILLA = plantillas.CANDIDATAS[0]


def main() -> dict:
    entorno.fijar_hilos()
    marcas = entorno.comprobar_marcas()
    d1 = personas.cargar_persona("d1", RAIZ)
    modelo, tok = modelos.cargar_real()
    ventana = modelo.config.sliding_window
    textos = {u.id: u.preferencia for u in d1}
    pre = plantillas.pre_ids(tok, PLANTILLA)
    notas = {i: brazos._ids_nota(tok, t) for i, t in textos.items()}
    ids_todas = torch.cat([pre, *notas.values()])
    inicio, pos = len(pre), {}
    for i, t in notas.items():
        pos[i] = inicio
        inicio += len(t)
    items = {it.id_nota: it for it in examen.items_t1("d1", d1, personas.SEMILLA)}

    def dentro(it) -> bool:
        ask = plantillas.piezas(tok, PLANTILLA, it, []).ids_ask
        return pos[it.id_nota] >= len(ids_todas) + len(ask) - 1 - ventana + 1

    orden = list(notas)
    fuera = [items[i] for i in orden if not dentro(items[i])][:4]
    en = [items[i] for i in reversed(orden) if dentro(items[i])][:4]
    elegidos = fuera + en
    assert len(fuera) == 4 and len(en) == 4, "no hay 4 notas dentro y 4 fuera de la ventana"
    out = {"marcas": marcas, "tokens_prefijo": len(ids_todas), "ventana": ventana, "items": []}
    ids_opc = puntuacion.ids_de_opciones(tok, plantillas.LETRAS)
    with limites.MedidorAnon() as med:
        # 1) prompt entero sin caché (antes de construir el prefijo, para no sumar memoria)
        completos = {}
        for it in elegidos:
            p = plantillas.piezas(tok, PLANTILLA, it, [])
            ids = torch.cat([ids_todas, p.ids_ask])
            t0 = time.time()
            with torch.no_grad():
                completos[it.id] = modelo(input_ids=ids[None], use_cache=False, logits_to_keep=1).logits[0, -1].clone()
            out["items"].append({"item": it.id, "segundos_prompt_entero": round(time.time() - t0, 1)})
        out["pico_anon_prompt_entero_gb"] = round(med.pico_gb, 2)
        # 2) prefijo en caché
        rec = brazos.preparar(modelo, tok, PLANTILLA, d1, brazos={"D"}, semilla=personas.SEMILLA)
        assert not isinstance(rec.prefijo_d, brazos.NoCabe)
        assert rec.prefijo_d.n_tokens == len(ids_todas)
        for fila, it in zip(out["items"], elegidos):
            r = brazos.responder("D", it, rec)
            cacheado = brazos.logits_ultimo("D", it, rec)
            lpc = puntuacion.elegir(cacheado, ids_opc)[1]
            lpf = puntuacion.elegir(completos[it.id], ids_opc)[1]
            fila |= {
                "posicion_nota": r.posicion_nota, "nota_en_ventana": r.nota_en_ventana,
                "coincide_con_el_calculo_independiente": r.nota_en_ventana == dentro(it),
                "dif_logits_max": (cacheado - completos[it.id]).abs().max().item(),
                "iguales_bit_a_bit": bool(torch.equal(cacheado, completos[it.id])),
                "dif_logprob_max": max(abs(a - b) for a, b in zip(lpc, lpf)),
                "misma_opcion": max(range(4), key=lpc.__getitem__) == max(range(4), key=lpf.__getitem__),
            }
        # 3) sin fugas entre preguntas: X, Y, X con el modelo real, y la caché intacta
        def suma_cache():
            return [(l.keys.double().sum().item(), l.values.double().sum().item()) for l in rec.prefijo_d.cache.layers]

        antes = suma_cache()
        x, y = elegidos[0], elegidos[-1]
        a = brazos.logits_ultimo("D", x, rec)
        brazos.logits_ultimo("D", y, rec)
        b = brazos.logits_ultimo("D", x, rec)
        sin_historia = brazos.logits_ultimo("D", y, rec)
        out["sin_fugas"] = {
            "X_Y_X_identico_bit_a_bit": bool(torch.equal(a, b)),
            "Y_tras_X_igual_a_Y_tras_Y_bit_a_bit": bool(torch.equal(sin_historia, brazos.logits_ultimo("D", y, rec))),
            "cache_intacta_suma_de_tensores": suma_cache() == antes,
            "hooks_residuales": sum(len(c.self_attn._forward_hooks) for c in modelo.model.layers),
        }
        out["pico_anon_total_gb"] = round(med.pico_gb, 2)
    out["resumen"] = {
        "items_comprobados": len(elegidos),
        "dentro_de_la_ventana": sum(1 for f in out["items"] if f["nota_en_ventana"]),
        "fuera_de_la_ventana": sum(1 for f in out["items"] if not f["nota_en_ventana"]),
        "iguales_bit_a_bit": sum(f["iguales_bit_a_bit"] for f in out["items"]),
        "dif_logits_max": max(f["dif_logits_max"] for f in out["items"]),
        "misma_opcion": sum(f["misma_opcion"] for f in out["items"]),
    }
    return out


if __name__ == "__main__":
    r = main()
    destino = RAIZ / "resultados" / "verificacion"
    destino.mkdir(parents=True, exist_ok=True)
    (destino / "d_ventana.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
