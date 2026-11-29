"""P1 a P4 con el modelo real (o uno diminuto en las pruebas), cada una con sus controles negativos.

Protocolo declarado el 2026-11-28 antes de cualquier número de E (BITACORA.md). Los controles deben
FALLAR de forma visible; si no se detectan, la prueba no tiene potencia para esa falla y se dice.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from memoria_interna import brazos, plantillas, puntuacion
from memoria_interna.almacen import Almacen
from memoria_interna.atencion import Contexto, Filtro, usar
from memoria_interna.ejecucion import plantilla_de
from memoria_interna.lectura import construir_almacen, logits_con_memoria

TOLERANCIA_MINIMA = 0.05
# P1 se endureció el 2026-11-29 (BITACORA.md): en el piloto el control «hueco corrido en 1» no se detectó con 0,05
# (mediana 0,06) y la diferencia honesta fue 1,6e-5; con 0,001 hay unos 60× de margen hacia cada lado.
TOLERANCIA_P1 = 0.001
FRACCION_DETECCION = 0.9  # un control se detecta si supera la tolerancia en al menos el 90 % de los ítems


def _una_nota(modelo, pre: torch.Tensor, ids: torch.Tensor) -> Almacen:
    return construir_almacen(modelo, pre, {"n": ids})


def _lp(logits: torch.Tensor, rec, item) -> list[float]:
    return puntuacion.elegir(logits, rec.ids_opciones(item))[1]


def _dif(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def _control(difs: list[float], tol: float, honesta_max: float) -> dict:
    sobre = sum(d > tol for d in difs)
    mediana = float(np.median(difs))
    return {"items_sobre_tolerancia": int(sobre), "n": len(difs), "mediana_dif": mediana,
            "razon_mediana_sobre_honesta": mediana / max(honesta_max, 1e-12),
            "detectado": bool(sobre >= math.ceil(FRACCION_DETECCION * len(difs)))}


def _nota_de(it, base) -> torch.Tensor:
    return brazos._ids_nota(base.tokenizador, brazos._textos_de("B", it, base)[0])


def tolerancia(modelo, tok, base, items, pl) -> tuple[float, float]:
    """`d`: mayor diferencia de log-probabilidad entre el prompt entero y la caché nativa."""
    d = 0.0
    for it in items:
        texto = brazos._textos_de("B", it, base)
        p = plantillas.piezas(tok, pl, it, texto)
        completo = brazos.logits_ultimo("B", it, base)
        pref = brazos.construir_prefijo_d(modelo, p.ids_pre, {"n": p.ids_notas[0]})
        with pref.usar(modelo) as cache:
            cacheado = modelo(input_ids=brazos._en(modelo, p.ids_ask), cache=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
        d = max(d, _dif(_lp(completo, base, it), _lp(cacheado, base, it)))
    return d, max(TOLERANCIA_MINIMA, 2 * d)


def _p1(modelo, tok, base, items, pl, tol=TOLERANCIA_P1) -> dict:
    pre = base.ids_pre
    honestas, controles = [], {"hueco_corrido_en_1": [], "nota_con_un_token_menos": [], "nota_de_otro_item": []}
    misma, con_margen = 0, 0
    for i, it in enumerate(items):
        ids = _nota_de(it, base)
        p = plantillas.piezas(tok, pl, it, [])
        ref = brazos.logits_ultimo("B", it, base)
        lp_ref = _lp(ref, base, it)

        def e0(alm):
            return _lp(logits_con_memoria(modelo, p.ids_pre, p.ids_ask, alm, solo_ultimo=True)[-1], base, it)

        alm = _una_nota(modelo, pre, ids)
        lp = e0(alm)
        honestas.append(_dif(lp, lp_ref))
        orden = sorted(lp_ref, reverse=True)
        if orden[0] - orden[1] > tol:
            con_margen += 1
            misma += int(max(range(len(lp)), key=lp.__getitem__) == max(range(len(lp)), key=lp_ref.__getitem__))
        controles["hueco_corrido_en_1"].append(_dif(e0(dataclasses.replace(alm, hueco=alm.hueco + 1)), lp_ref))
        controles["nota_con_un_token_menos"].append(_dif(e0(_una_nota(modelo, pre, ids[:-1])), lp_ref))
        otro = _nota_de(items[(i + 1) % len(items)], base)
        controles["nota_de_otro_item"].append(_dif(e0(_una_nota(modelo, pre, otro)), lp_ref))
    hmax = max(honestas)
    return {"pasa": bool(hmax <= tol and misma == con_margen), "dif_honesta_max": hmax,
            "misma_opcion": f"{misma}/{con_margen} con margen > tol",
            "controles": {k: _control(v, tol, hmax) for k, v in controles.items()}}


def _p3(modelo, tok, base, items, pl, tol) -> dict:
    pre = base.ids_pre
    iguales, difs_control, distintos = 0, [], 0
    for it in items:
        ids = brazos.ids_prompt("A", it, base)
        with torch.no_grad():
            modelo.config._attn_implementation = "eager"
            try:
                eager = modelo(input_ids=brazos._en(modelo, ids), use_cache=False, logits_to_keep=1).logits[0, -1]
            finally:
                modelo.config._attn_implementation = "memoria"
            with usar(Contexto(modo="leer", almacen=Almacen.vacio(modelo, len(pre)))):
                vacia = modelo(input_ids=brazos._en(modelo, ids), use_cache=False, logits_to_keep=1).logits[0, -1]
        iguales += int(torch.equal(eager, vacia))
        p = plantillas.piezas(tok, pl, it, [])
        con_nota = logits_con_memoria(modelo, p.ids_pre, p.ids_ask, _una_nota(modelo, pre, _nota_de(it, base)),
                                      solo_ultimo=True)[-1]
        distintos += int(not torch.equal(con_nota, vacia))
        difs_control.append(_dif(_lp(con_nota, base, it), _lp(vacia, base, it)))
    c = _control(difs_control, tol, 0.0) | {"logits_distintos": f"{distintos}/{len(items)}"}
    c["detectado"] = bool(c["detectado"] and distintos == len(items))
    return {"pasa": bool(iguales == len(items)), "iguales_bit_a_bit": f"{iguales}/{len(items)}", "control": c}


def _logits(modelo, tok, base, it, alm, pl, filtro=None):
    p = plantillas.piezas(tok, pl, it, [])
    return logits_con_memoria(modelo, p.ids_pre, p.ids_ask, alm, filtro, solo_ultimo=True)[-1]


def _p2(modelo, tok, base, items, pl, n_p2, borradas) -> dict:
    pre = base.ids_pre
    todas = {i: brazos._ids_nota(tok, t) for i, t in list(base.textos.items())[:n_p2]}
    ids = list(todas)
    quitar = {ids[int(k)] for k in np.linspace(2, n_p2 - 3, borradas)}
    completa = construir_almacen(modelo, pre, todas)
    a = completa.sin_notas(quitar)
    b = construir_almacen(modelo, pre, {i: t for i, t in todas.items() if i not in quitar})
    tensores = all(torch.equal(x, y) for x, y in zip(a.llaves + a.valores, b.llaves + b.valores)) and a.notas == b.notas
    iguales, distintos, repetible = 0, 0, True
    for it in items:
        la, lb = _logits(modelo, tok, base, it, a, pl), _logits(modelo, tok, base, it, b, pl)
        iguales += int(torch.equal(la, lb))
        repetible &= torch.equal(la, _logits(modelo, tok, base, it, a, pl))
        distintos += int(not torch.equal(_logits(modelo, tok, base, it, completa, pl), la))
    n = len(items)
    return {"pasa": bool(tensores and iguales == n and repetible), "tensores_iguales": bool(tensores),
            "logits_iguales_bit_a_bit": f"{iguales}/{n}", "repetible": bool(repetible),
            "control": {"descripcion": "la memoria completa (sin borrar) difiere de la que se borró",
                        "logits_distintos": f"{distintos}/{n}", "detectado": bool(distintos == n)}}


def _p4(modelo, tok, base, items, pl, alm) -> dict:
    iguales, distintos, repetible = 0, 0, True
    total = alm.total_tokens()
    for it in items:
        e0 = _logits(modelo, tok, base, it, alm, pl)
        repetible &= torch.equal(e0, _logits(modelo, tok, base, it, alm, pl))
        for puntaje in ("nativo", "coseno"):
            e = _logits(modelo, tok, base, it, alm, pl, Filtro(k=total + 5, umbral=None, puntaje=puntaje))
            iguales += int(torch.equal(e, e0))
        distintos += int(not torch.equal(_logits(modelo, tok, base, it, alm, pl, Filtro(1, None, "nativo")), e0))
    n = len(items)
    return {"pasa": bool(iguales == 2 * n and repetible), "iguales_bit_a_bit": f"{iguales}/{2 * n}",
            "repetible": bool(repetible), "tokens_en_memoria": total,
            "control": {"descripcion": "k = 1 (nativo) difiere de E0", "logits_distintos": f"{distintos}/{n}",
                        "detectado": bool(distintos == n)}}


def verificar_p1_p4(modelo, tok, ej, persona: str, plantilla: str, items, n_p2: int = 12, borradas: int = 3,
                    items_p2_p4: int = 5) -> dict:
    t0 = time.time()
    pl = plantilla_de(plantilla)
    base = ej.para("A", persona, plantilla)
    d, tol = tolerancia(modelo, tok, base, items, pl)
    sub = items[:items_p2_p4]
    r = {"persona": persona, "plantilla": plantilla, "n_items": len(items), "d_prompt_vs_cache": d, "tolerancia": tol}
    r["tolerancia_p1"] = TOLERANCIA_P1
    r["P1"] = _p1(modelo, tok, base, items, pl, TOLERANCIA_P1)
    r["P3"] = _p3(modelo, tok, base, items, pl, tol)
    r["P2"] = _p2(modelo, tok, base, sub, pl, n_p2, borradas)
    r["P4"] = _p4(modelo, tok, base, sub, pl, ej.almacen(persona, plantilla))
    r["pasa"] = bool(all(r[p]["pasa"] for p in ("P1", "P2", "P3", "P4")))
    r["controles_detectados"] = bool(
        all(c["detectado"] for c in r["P1"]["controles"].values())
        and all(r[p]["control"]["detectado"] for p in ("P2", "P3", "P4"))
    )
    r["segundos"] = time.time() - t0
    return r


def p1_p4_reales(raiz: Path) -> int:
    """Corre el protocolo con Gemma sobre d1 y escribe resultados/verificacion/p1_p4_reales.json."""
    from memoria_interna import entorno, limites, modelos
    from memoria_interna.bloques import Trabajo
    from memoria_interna.ejecucion import Ejecutor, items_de

    entorno.fijar_hilos()
    marcas = entorno.comprobar_marcas()
    plantilla = json.loads((raiz / "config" / "desarrollo.json").read_text())["plantilla"]
    items = items_de(Trabajo("A", "d1", "T1", plantilla), raiz)[:10] + items_de(Trabajo("A", "d1", "T2", plantilla), raiz)[:10]
    modelo, tok = modelos.cargar_real()
    r = verificar_p1_p4(modelo, tok, Ejecutor(modelo, tok, raiz), "d1", plantilla, items)
    r["marcas"] = marcas
    r["plataforma"] = entorno.descripcion()
    r["hora_utc"] = limites.ahora_utc()
    destino = raiz / "resultados" / "verificacion"
    destino.mkdir(parents=True, exist_ok=True)
    (destino / "p1_p4_reales.json").write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps({k: r[k] for k in ("tolerancia", "pasa", "controles_detectados")}), flush=True)
    for p in ("P1", "P2", "P3", "P4"):
        print(p, "PASA" if r[p]["pasa"] else "NO PASA", flush=True)
    return 0 if (r["pasa"] and r["controles_detectados"]) else 1
