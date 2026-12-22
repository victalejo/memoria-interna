"""Tiempo y memoria del entrenamiento del selector en la máquina donde se ejecute. No entrena con los datos reales: solo cuenta sus tokens.

La extracción se cronometra con las 10 notas inventadas de `expansion.py`; la pieza, con ruido de las mismas formas que los datos.
"""

from __future__ import annotations

import json
import sys
import time

import torch

import correr_expansion as ce
import correr_selector as cs
import entrenamiento_datos as ed
import expansion as ex
import pares_examen as pe
import pieza_selector as ps
import selectores as se
from memoria_interna import modelos

RUTA = ed.CARPETA / "estimacion.json"
LOTE, DIFICILES, VUELTAS = 32, 8, 5


def pico_gb(disp: str) -> float | None:
    if disp == "cpu":
        return None
    return round((torch.cuda.max_memory_allocated() if disp == "cuda" else torch.mps.driver_allocated_memory()) / 1e9, 2)


def ruido(n: int, tokens: int, dim: int) -> ps.Tokens:
    return ps.Tokens(torch.randn(n, tokens, dim).half(), torch.ones(n, tokens, dtype=torch.bool))


def cronometrar_pieza(dim: int, tq: int, tn: int, disp: str) -> dict:
    n = ed.N_TRAIN
    q, notas = ruido(n, tq, dim), ruido(2 * n, tn, dim)
    ids_q, ids_n = [str(i) for i in range(n)], [f"{i}{m}" for i in range(n) for m in pe.MITADES]
    notas_de = {i: [f"{i}x", f"{i}y"] for i in ids_q}
    dificiles = {i: [f"{(int(i) + 7 * k + 1) % n}x" for k in range(DIFICILES)] for i in ids_q}
    val_q, val_n = ruido(ed.N_VAL, tq, dim).a(disp), ruido(300, tn, dim).a(disp)
    marcas = []

    def validar(p):
        p(val_q, val_n).sum().item()
        marcas.append(time.perf_counter())
        return 0.0

    ps.entrenar(q, notas, ids_q, ids_n, notas_de, dificiles, {}, validar, epocas=VUELTAS + 1, tam=LOTE, tasa=1e-3, decaimiento=0.01, semilla=0, dispositivo=disp)
    return {"seg_por_epoca": round((marcas[-1] - marcas[0]) / VUELTAS, 3), "gb_gpu": pico_gb(disp),
            "parametros": sum(p.numel() for p in ps.Pieza(dim).parameters())}


def main() -> int:
    from transformers import AutoTokenizer

    datos, banco = ed.leer_fuente(), cs.cargar_banco()
    preguntas = [p["pregunta"] for p in datos["pares"]] + banco.preguntas
    notas = [t for _, t in ed.textos(datos)["nota"]] + banco.textos
    disp = ce.dispositivo()
    out = {"maquina": ce.maquina(), "preguntas": len(preguntas), "notas": len(notas)}
    toks = {"gemma": (AutoTokenizer.from_pretrained(modelos.GEMMA, revision=modelos.GEMMA_REV), 2304, len(ps.CAPAS), 0),
            "qwen": (AutoTokenizer.from_pretrained(se.QWEN[0], revision=se.QWEN[1], cache_dir=se.CACHE), 1024, 1, 1)}
    for nombre, (tok, dim, capas, final) in toks.items():
        pre = f"Instruct: {se.INSTRUCCION}\nQuery:" if nombre == "qwen" else ""
        lq, ln = ([len(se._ids(tok, a + t)) + final for t in x] for a, x in ((pre, preguntas), ("", notas)))
        relleno = capas * dim * 2 * (len(lq) * max(lq) + len(ln) * max(ln))
        out[nombre] = {"tokens": sum(lq) + sum(ln), "max_pregunta": max(lq), "max_nota": max(ln), "gb_guardados": round(relleno / 1e9, 3),
                       "pieza": {d: cronometrar_pieza(dim, max(lq), max(ln), d) for d in ("cpu", disp)}}
        print(nombre, json.dumps(out[nombre]), flush=True)
    if "--gemma" in sys.argv:
        t = time.perf_counter()
        m, tok = se.cargar_gemma(disp)
        carga = time.perf_counter() - t
        sec = [[tok.bos_token_id, *se._ids(tok, x)] for x in ex.INVENTADAS * 13]
        ps.tokens_de(m.model, sec[:32], ps.CAPAS, 1)
        t = time.perf_counter()
        ps.tokens_de(m.model, sec, ps.CAPAS, 1)
        seg = (time.perf_counter() - t) / len(sec)
        juez = se.Juez(m, tok)
        juez.puntuar("Which hotel?", list(ex.INVENTADAS) * 4)
        t = time.perf_counter()
        juez.puntuar("Which seat should I book?", list(ex.INVENTADAS) * 12)
        par = (time.perf_counter() - t) / 120
        out["extraccion_gemma"] = {"seg_carga": round(carga, 1), "seg_por_texto": round(seg, 4), "min_total": round(seg * (len(preguntas) + len(notas)) / 60, 1),
                                   "gb_gpu": pico_gb(disp)}
        out["juez_negativos"] = {"seg_por_par": round(par, 4), "pares": ed.N_TRAIN * 50, "min_total": round(par * ed.N_TRAIN * 50 / 60, 1)}
    RUTA.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
