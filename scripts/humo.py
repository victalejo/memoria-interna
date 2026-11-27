"""Prueba de humo con Gemma (tarea 11) en iap-dev-01, CPU float32, 6 hilos.

Fases (cada una cabe en una tanda de menos de 30 minutos):
  a   carga, P3 real, repetibilidad de bits, calibración de tolerancia, tiempos de A y B
  e   memoria de d1 (200 notas), P1, P2 y P4 reales, tiempos de E0 y E
  dc  tiempos de D (prefijo en caché) y de C (bge small y base)
Solo se tocan personas de desarrollo. Lanzar con scripts/lanzar.sh dentro de tmux.
"""

import argparse
import copy
import json
import os
import platform
import resource
import time
from pathlib import Path

import torch

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
from memoria_interna import atencion, brazos, entorno, examen, limites, modelos, personas, plantillas, puntuacion
from memoria_interna.atencion import Contexto, Filtro, usar
from memoria_interna.buscador import Buscador, CodificadorBge
from memoria_interna.lectura import construir_almacen, logits_con_memoria

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "resultados" / "humo"
ETIQUETA = "iap-dev-01 (CPU, float32, 6 hilos)"
PLANTILLA = plantillas.CANDIDATAS[0]
N_ITEMS = 20


def entorno_info() -> dict:
    return {
        "maquina": ETIQUETA, "host": platform.node(), "torch": torch.__version__,
        "hilos": torch.get_num_threads(), "carga_cpu_1_5_15min": os.getloadavg(),
        "disponible_gb": round(limites.memoria_disponible_gb(), 1),
        "pico_rss_gb": round(limites.ram_proceso_gb(), 2),
    }


def items_humo():
    d1, d2 = personas.cargar_persona("d1", RAIZ), personas.cargar_persona("d2", RAIZ)
    t1 = examen.items_t1("d1", d1, personas.SEMILLA)[: N_ITEMS // 2]
    t2 = examen.items_t2("d1", d1, d2, personas.SEMILLA)[: N_ITEMS // 2]
    return d1, t1 + t2


def stats(xs) -> dict:
    xs = sorted(xs)
    return {"n": len(xs), "media": sum(xs) / len(xs), "mediana": xs[len(xs) // 2], "min": xs[0], "max": xs[-1]}


def lp_opciones(logits, rec, item):
    return puntuacion.elegir(logits, rec.ids_opciones(item))[1]


def cargar(brazos_pedidos, d1, **kw):
    t0 = time.time()
    modelo, tok = modelos.cargar_real()
    t_carga = time.time() - t0
    rec = brazos.preparar(modelo, tok, PLANTILLA, d1, brazos=set(brazos_pedidos), semilla=personas.SEMILLA, **kw)
    return modelo, tok, rec, t_carga


def fase_a():
    d1, items = items_humo()
    modelo, tok, rec, t_carga = cargar([], d1)
    out = {"entorno_tras_cargar": entorno_info(), "segundos_de_carga": t_carga}
    out["tokens_por_nota"] = stats([len(brazos._ids_nota(tok, u.preferencia)) for u in d1])
    out["tokens_pre"] = len(rec.ids_pre)
    # P3 real: memoria vacía contra la atención original, misma máquina
    dif_ctx, dif_eager = [], []
    for it in items:
        ids = brazos.ids_prompt("A", it, rec)
        with torch.no_grad():
            base = modelo(input_ids=ids[None], use_cache=False, logits_to_keep=1).logits[0, -1]
            with usar(Contexto(modo="leer", almacen=brazos.Almacen.vacio(modelo, len(rec.ids_pre)))):
                con_ctx = modelo(input_ids=ids[None], use_cache=False, logits_to_keep=1).logits[0, -1]
            modelo.config._attn_implementation = "eager"
            try:
                eager = modelo(input_ids=ids[None], use_cache=False, logits_to_keep=1).logits[0, -1]
            finally:
                modelo.config._attn_implementation = atencion.NOMBRE
        dif_ctx.append((base - con_ctx).abs().max().item())
        dif_eager.append((base - eager).abs().max().item())
    out["P3_vacia_vs_sin_contexto_max"] = max(dif_ctx)
    out["P3_vacia_vs_original_eager_max"] = max(dif_eager)
    # repetibilidad de bits y calibración (prompt entero vs caché nativa), con la nota del brazo B
    repetible, difs_lp, difs_logits, lat_a, lat_b = [], [], [], [], []
    for it in items:
        ids = brazos.ids_prompt("B", it, rec)
        with torch.no_grad():
            l1 = modelo(input_ids=ids[None], use_cache=False, logits_to_keep=1).logits[0, -1]
            l2 = modelo(input_ids=ids[None], use_cache=False, logits_to_keep=1).logits[0, -1]
            repetible.append(torch.equal(l1, l2))
            p = plantillas.piezas(tok, PLANTILLA, it, brazos._textos_de("B", it, rec))
            pref = brazos.construir_prefijo_d(modelo, p.ids_pre, list(p.ids_notas))
            cache = copy.deepcopy(pref.cache)
            lc = modelo(input_ids=p.ids_ask[None], cache=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
        difs_logits.append((l1 - lc).abs().max().item())
        difs_lp.append(max(abs(a - b) for a, b in zip(lp_opciones(l1, rec, it), lp_opciones(lc, rec, it))))
        for brazo, lat in (("A", lat_a), ("B", lat_b)):
            lat.append(brazos.responder(brazo, it, rec).latencia_ms / 1000)
    d = max(difs_lp)
    out |= {
        "repetible_bit_a_bit": all(repetible),
        "calibracion_dif_logprob_prompt_vs_cache_max": d,
        "calibracion_dif_logits_max": max(difs_logits),
        "tolerancia": max(0.05, 2 * d),
        "segundos_por_pasada": {"A": stats(lat_a), "B": stats(lat_b)},
        "entorno_al_final": entorno_info(),
    }
    return out


def tolerancia() -> float:
    return json.loads((SALIDA / "a.json").read_text())["tolerancia"]


def fase_e():
    d1, items = items_humo()
    tol = tolerancia()
    modelo, tok, rec, t_carga = cargar([], d1)
    out = {"tolerancia": tol, "entorno_tras_cargar": entorno_info()}
    pre = rec.ids_pre
    todas = {u.id: brazos._ids_nota(tok, u.preferencia) for u in d1}
    t0 = time.time()
    almacen = construir_almacen(modelo, pre, todas)
    out["construir_memoria_200_notas"] = {
        "segundos": time.time() - t0, "tokens": almacen.total_tokens(),
        "mb": sum(t.numel() * 4 for t in almacen.llaves + almacen.valores) / 1e6,
        "mb_por_token": sum(t.numel() * 4 for t in almacen.llaves + almacen.valores) / 1e6 / almacen.total_tokens(),
        "pico_rss_gb": round(limites.ram_proceso_gb(), 2),
    }
    rec = brazos.replace(rec, almacen=almacen, filtro=Filtro(k=16, umbral=None, puntaje="nativo"))
    # P1 real: una sola nota en memoria contra la nota en el prompt (brazo B)
    difs, mismas, con_margen = [], 0, 0
    for it in items:
        textos = brazos._textos_de("B", it, rec)
        una = construir_almacen(modelo, pre, {"n": brazos._ids_nota(tok, textos[0])})
        p = plantillas.piezas(tok, PLANTILLA, it, [])
        e0 = logits_con_memoria(modelo, p.ids_pre, p.ids_ask, una, solo_ultimo=True)[-1]
        b = brazos.logits_ultimo("B", it, rec)
        lpe, lpb = lp_opciones(e0, rec, it), lp_opciones(b, rec, it)
        difs.append(max(abs(x - y) for x, y in zip(lpe, lpb)))
        ordenado = sorted(lpb, reverse=True)
        if ordenado[0] - ordenado[1] > tol:
            con_margen += 1
            mismas += int(max(range(len(lpe)), key=lpe.__getitem__) == max(range(len(lpb)), key=lpb.__getitem__))
    out["P1"] = {"dif_logprob_max": max(difs), "items_con_margen": con_margen, "misma_opcion": mismas}
    # P2 real: borrar tres notas de una memoria de 12 contra construirla sin ellas
    ids12 = list(todas)[:12]
    quitar = {ids12[2], ids12[5], ids12[9]}
    a = construir_almacen(modelo, pre, {i: todas[i] for i in ids12}).sin_notas(quitar)
    b = construir_almacen(modelo, pre, {i: todas[i] for i in ids12 if i not in quitar})
    iguales_t = all(torch.equal(x, y) for x, y in zip(a.llaves + a.valores, b.llaves + b.valores))
    p2 = {"tensores_iguales_bit_a_bit": iguales_t, "logits_iguales_bit_a_bit": [], "dif_logits_max": []}
    for it in items[:5]:
        p = plantillas.piezas(tok, PLANTILLA, it, [])
        la = logits_con_memoria(modelo, p.ids_pre, p.ids_ask, a, solo_ultimo=True)[-1]
        lb = logits_con_memoria(modelo, p.ids_pre, p.ids_ask, b, solo_ultimo=True)[-1]
        p2["logits_iguales_bit_a_bit"].append(torch.equal(la, lb))
        p2["dif_logits_max"].append((la - lb).abs().max().item())
    out["P2"] = p2
    # P4 real: filtro neutro contra E0 con la memoria de 200 notas, y repetibilidad de E0
    p4 = {"iguales_bit_a_bit": [], "dif_logits_max": [], "e0_repetible": []}
    for it in items[:5]:
        p = plantillas.piezas(tok, PLANTILLA, it, [])
        e0 = logits_con_memoria(modelo, p.ids_pre, p.ids_ask, almacen, solo_ultimo=True)[-1]
        e0b = logits_con_memoria(modelo, p.ids_pre, p.ids_ask, almacen, solo_ultimo=True)[-1]
        p4["e0_repetible"].append(torch.equal(e0, e0b))
        for puntaje in ("nativo", "coseno"):
            f = Filtro(k=almacen.total_tokens() + 5, umbral=None, puntaje=puntaje)
            e = logits_con_memoria(modelo, p.ids_pre, p.ids_ask, almacen, f, solo_ultimo=True)[-1]
            p4["iguales_bit_a_bit"].append(torch.equal(e, e0))
            p4["dif_logits_max"].append((e - e0).abs().max().item())
    out["P4"] = p4
    lat = {"E0": [], "E": []}
    for it in items:
        for brazo in lat:
            lat[brazo].append(brazos.responder(brazo, it, rec).latencia_ms / 1000)
    out["segundos_por_pasada"] = {k: stats(v) for k, v in lat.items()}
    out["entorno_al_final"] = entorno_info()
    almacen.guardar(RAIZ / "memoria" / "d1")
    return out


def fase_dc():
    d1, items = items_humo()
    modelo, tok, rec, t_carga = cargar([], d1)
    out = {"entorno_tras_cargar": entorno_info()}
    t0 = time.time()
    pref = brazos._prefijo(modelo, tok, rec.ids_pre, rec.textos, 512)
    out["D_prefijo"] = {"segundos": time.time() - t0, "tokens": getattr(pref, "n_tokens", None),
                        "no_cabe": getattr(pref, "motivo", None), "pico_rss_gb": round(limites.ram_proceso_gb(), 2)}
    rec = brazos.replace(rec, prefijo_d=pref)
    if not isinstance(pref, brazos.NoCabe):
        lat = [brazos.responder("D", it, rec).latencia_ms / 1000 for it in items]
        out["segundos_por_pasada_D"] = stats(lat)
        out["D_pico_rss_gb"] = round(limites.ram_proceso_gb(), 2)
    for clave in ("small", "base"):
        nombre, rev = modelos.BGE[clave]
        t0 = time.time()
        cod = CodificadorBge(nombre, rev, prefijo_consulta=True)
        t_cod = time.time() - t0
        t0 = time.time()
        textos = {u.id: u.preferencia for u in d1}
        buscador = Buscador.construir(cod.documentos, textos)
        t_idx = time.time() - t0
        for n in (3, 5, 10):
            rec_c = brazos.replace(rec, buscador=buscador, consulta=cod.consulta, n_notas_c=n)
            lat = [brazos.responder("C", it, rec_c).latencia_ms / 1000 for it in items]
            out[f"C_{clave}_n{n}"] = {"segundos_por_pasada": stats(lat), "carga_codificador_s": t_cod,
                                       "indexar_200_notas_s": t_idx}
    out["entorno_al_final"] = entorno_info()
    return out


def fase_ref():
    """Números por ítem de cada brazo por el camino directo (brazos.responder), para validar correr.py."""
    from memoria_interna.almacen import Almacen

    d1, items = items_humo()
    modelo, tok = modelos.cargar_real()
    comun = dict(semilla=personas.SEMILLA)
    base = brazos.preparar(modelo, tok, PLANTILLA, d1, brazos=set(), **comun)
    cod = CodificadorBge(*modelos.BGE["small"], prefijo_consulta=True)
    recs = {
        "A": base, "B": base,
        "C": brazos.preparar(modelo, tok, PLANTILLA, d1, brazos={"C"}, codificar_docs=cod.documentos,
                             codificar_consulta=cod.consulta, n_notas_c=5, **comun),
        "D": brazos.preparar(modelo, tok, PLANTILLA, d1, brazos={"D"}, **comun),
    }
    almacen = Almacen.cargar(RAIZ / "memoria" / f"d1__{PLANTILLA.nombre}", "cpu")
    recs["E0"] = brazos.replace(base, almacen=almacen)
    recs["E"] = brazos.replace(base, almacen=almacen, filtro=Filtro(k=16, umbral=None, puntaje="nativo"))
    out = {"items": [it.id for it in items], "brazos": {}}
    for brazo, rec in recs.items():
        filas = []
        for it in items:
            r = brazos.responder(brazo, it, rec)
            filas.append({"item_id": it.id, "elegido": r.indice, "logprobs": list(r.logprobs),
                          "tokens_prompt": r.tokens_prompt, "tokens_procesados": r.tokens_procesados})
        out["brazos"][brazo] = filas
    # Reproducibilidad frente a la prueba de humo anterior: P1 recalculada contra el valor guardado
    antes = json.loads((SALIDA / "e.json").read_text())["P1"]["dif_logprob_max"]
    difs = []
    for it in items:
        textos = brazos._textos_de("B", it, base)
        una = construir_almacen(modelo, base.ids_pre, {"n": brazos._ids_nota(tok, textos[0])})
        p = plantillas.piezas(tok, PLANTILLA, it, [])
        e0 = logits_con_memoria(modelo, p.ids_pre, p.ids_ask, una, solo_ultimo=True)[-1]
        b = brazos.logits_ultimo("B", it, base)
        lpe, lpb = lp_opciones(e0, base, it), lp_opciones(b, base, it)
        difs.append(max(abs(x - y) for x, y in zip(lpe, lpb)))
    out["P1_recalculada"] = {"ahora": max(difs), "en_la_prueba_de_humo_anterior": antes,
                             "identica_bit_a_bit": max(difs) == antes}
    out["entorno"] = entorno_info()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", choices=["a", "e", "dc", "ref"], required=True)
    fase = ap.parse_args().fase
    entorno.fijar_hilos()
    marcas = entorno.comprobar_marcas()
    t0 = time.time()
    resultado = {"fase": fase, "marcas": marcas, **{"a": fase_a, "e": fase_e, "dc": fase_dc, "ref": fase_ref}[fase]()}
    resultado["segundos_totales"] = time.time() - t0
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / f"{fase}.json").write_text(json.dumps(resultado, indent=2, default=str))
    print(json.dumps(resultado, indent=2, default=str))
