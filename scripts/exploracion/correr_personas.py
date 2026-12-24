"""Prueba con personas reales, en el Mac y sin red. Nunca muestra ni registra textos: solo identificadores, conteos y porcentajes.

  correr_personas.py nueva persona-01     crea su carpeta, fuera del repo, con la plantilla y la guía
  correr_personas.py validar persona-01   revisa el archivo que devolvió la persona (1 si hay que corregir algo)
  correr_personas.py medir persona-01     el sistema final con sus notas; guarda números en su carpeta
  correr_personas.py ensayo               lo mismo con la persona inventada, que está en el repo
  correr_personas.py repetir              20 preguntas del diagnóstico en inglés: ¿el Mac elige lo mismo que la L4?

Claude no abre ni lee la carpeta de las personas (CLAUDE.md). Los modelos ya tienen que estar descargados.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import personas_formato as pf  # noqa: E402
from personas_mudo import mudo, sin_red  # noqa: E402

PERSONAS = RAIZ.parent / "memoria-interna-personas"
MATERIAL = Path(__file__).resolve().parent / "personas"
ENSAYO = RAIZ / "resultados" / "exploracion-personas-ensayo"
PESOS = RAIZ.parent / "memoria-interna-pesos" / "selector-4" / "D-final-s0.pt"
QUIEN = "persona"
MUESTRA, SEMILLA = 20, 20261224
TIPOS = ("B", "M", "P", "Q", "M-sin", "E0-1-justo")


# --- modelos: uno a la vez, para que quepan ---


def _dispositivo() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def _soltar() -> None:
    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def puntajes_d(preguntas: Sequence[str], notas: Sequence[str]):
    """D-final-s0: [preguntas, notas]. Mismos pesos y mismos 19 bloques que en la L4."""
    import brazos_selector as bs
    import correr_entrenamiento as en
    import correr_final as cf
    import pares_examen as pe
    import selectores as se
    import torch

    if pe.sha256(PESOS) != cf.sha_elegido():
        raise RuntimeError("los pesos de D no son los elegidos")
    modelo, tok = se.cargar_gemma(_dispositivo())
    brazo = bs.BrazoLora(bs.recortar(modelo.model, bs.BLOQUE_C + 1), [], [], "promedio", True)
    brazo.modo(False)
    with torch.no_grad():
        bs.cargar(brazo, torch.load(PESOS, weights_only=True))
    q, n = brazo.codificar(en.secuencias_gemma(tok, preguntas), en.secuencias_gemma(tok, notas))
    return (q @ n.T).cpu()


def puntajes_q(preguntas: Sequence[str], notas: Sequence[str]):
    import selectores as se

    qwen = se.QwenEmbedding(_dispositivo())
    return se.cosenos(qwen.consulta(preguntas), qwen.documentos(notas))


def cargar_lector():
    """Gemma en bfloat16 y en la GPU del Mac: en float32, como en la L4, no cabe."""
    import torch
    from transformers import AutoTokenizer, Gemma2ForCausalLM

    from memoria_interna import atencion, modelos

    atencion.registrar()
    tok = AutoTokenizer.from_pretrained(modelos.GEMMA, revision=modelos.GEMMA_REV)
    m = Gemma2ForCausalLM.from_pretrained(modelos.GEMMA, revision=modelos.GEMMA_REV, dtype=torch.bfloat16, attn_implementation=atencion.NOMBRE)
    return m.to(_dispositivo()).eval(), tok


def plantilla():
    import correr_envoltorio as ce

    from memoria_interna.ejecucion import plantilla_de

    return plantilla_de(ce.config()["plantilla"])


# --- medida ---


def responder(modelo, tok, pl, textos: Mapping[str, Mapping[str, str]], items: Sequence, elegidas: Mapping[str, Mapping[str, Sequence[str]]], hueco: int | None = None) -> list[dict]:
    """Las seis corridas del sistema final sobre `items`, con las reglas de `correr_final`. Los registros no llevan textos.

    `textos[persona]`: id de nota -> texto. `elegidas[selector][id del ítem]`: sus primeras notas, en orden.
    """
    import correr_final as cf
    from correr_pares import Corrida

    from memoria_interna import brazos
    from memoria_interna.prefeval import Unidad

    class Sistema(cf.Final):
        def __init__(self) -> None:
            self.recs = {p: brazos.preparar(modelo, tok, pl, [Unidad(i, "", t, "", ("", "", "", "")) for i, t in x.items()], brazos={"E0"}, semilla=SEMILLA) for p, x in textos.items()}
            largos = {p: {n.id: n.fin - n.inicio for n in r.almacen.notas} for p, r in self.recs.items()}
            self.hueco_m = hueco or max(largos[i.persona][n] for i in items for n in elegidas[cf.PESOS][i.id][:3])  # la regla del duelo

        def notas(self, c, item) -> list[str]:
            if c.tipo == cf.JUSTO:
                return [item.id_nota]
            lista = elegidas[cf.QWEN if c.tipo == "Q" else cf.PESOS][item.id]
            return [n for n in lista if c.tipo != "M-sin" or n != item.id_nota][: cf.K]

    s, out = Sistema(), []
    for t in TIPOS:
        for i in items:
            r = s.responder(Corrida(t, i.persona), i)
            out.append({"tipo": t, "item": i.id, "nota": i.id_nota, "correcta": r["correcta"], "elegido": r["elegido"], "acierto": r["acierto"], "notas": r.get("notas"), "ms": round(r["latencia_ms"], 1)})
    return out


def _elegidas(matriz, ids_items: Sequence[str], ids_notas: Sequence[str]) -> dict[str, list[str]]:
    import selectores as se

    return {i: [ids_notas[k] for k in se.primeras(fila, 10)] for i, fila in zip(ids_items, matriz.tolist())}


def medir(p: pf.Persona, buscadores: Mapping[str, Callable], lector: Callable) -> tuple[list[dict], dict, dict]:
    """(registros, elegidas, segundos). Cada modelo se carga, se usa y se suelta."""
    from memoria_interna.examen import Item

    ids, orden = {n: f"n{n:03d}" for n in p.notas}, pf.ordenes(p)
    textos = {ids[n]: t for n, t in p.notas.items()}
    items = [Item(f"q{q.numero:03d}", QUIEN, "T1", q.texto, tuple(q.opciones[k] for k in orden[q.numero]), orden[q.numero].index(q.correcta), ids[q.nota], True) for q in p.preguntas]
    elegidas, seg = {}, {}
    for nombre, puntuar in buscadores.items():
        t = time.perf_counter()
        elegidas[nombre] = _elegidas(puntuar([i.texto for i in items], list(textos.values())), [i.id for i in items], list(textos))
        _soltar()
        seg[nombre] = time.perf_counter() - t
    t = time.perf_counter()
    modelo, tok = lector()
    seg["cargar Gemma"] = time.perf_counter() - t
    t = time.perf_counter()
    regs = responder(modelo, tok, plantilla(), {QUIEN: textos}, items, elegidas)
    seg["leer y responder"] = time.perf_counter() - t
    return regs, elegidas, seg


def buscadores() -> dict[str, Callable]:
    import correr_final as cf

    return {cf.PESOS: puntajes_d, cf.QWEN: puntajes_q}


def resumir(p: pf.Persona, regs: Sequence[dict], elegidas: Mapping, seg: Mapping) -> dict:
    """Solo conteos y porcentajes."""
    import numpy as np
    from envoltorio_analisis import diferencia

    from memoria_interna.estadistica import Medida, ic_bootstrap

    n = len(p.preguntas)
    x = {t: np.array([r["acierto"] for r in regs if r["tipo"] == t], dtype=float) for t in TIPOS}
    elegido = {t: [r["elegido"] for r in regs if r["tipo"] == t] for t in ("B", "E0-1-justo")}
    con, ceros = np.array([pf.comparte(p, q) for q in p.preguntas]), np.zeros(n, dtype=int)
    exacta = {f"q{q.numero:03d}": f"n{q.nota:03d}" for q in p.preguntas}
    return {"notas": len(p.notas), "preguntas": n, "con_palabras_compartidas": int(con.sum()), "justo_igual_que_b": round(100 * float(np.mean([a == b for a, b in zip(*elegido.values())])), 1),
            "acierto": {t: {"aciertos": int(v.sum()), "pct": [round(100 * float(k), 1) for k in ic_bootstrap(Medida(v, ceros))]}
                        | {g: [int(v[m].sum()), int(m.sum())] for g, m in (("con", con), ("sin", ~con))} for t, v in x.items()},
            "M_menos": {t: diferencia(x["M"], x[t], ceros) for t in ("P", "Q")},
            "nota_exacta": {s: {str(k): sum(exacta[i] in e[:k] for i, e in y.items()) for k in (1, 2, 3, 10)} for s, y in elegidas.items()},
            "segundos": {k: round(v, 1) for k, v in seg.items()}, "gb_gpu_del_mac": _gb_gpu()}


def _gb_gpu() -> float:
    import torch

    return round(torch.mps.driver_allocated_memory() / 1e9, 2) if torch.backends.mps.is_available() else 0.0


def contar(r: Mapping, decir: Callable[[str], None]) -> None:
    decir(f"{r['notas']} notas, {r['preguntas']} preguntas ({r['con_palabras_compartidas']} comparten palabras con su nota)")
    for t, v in r["acierto"].items():
        decir(f"{t}: {v['aciertos']} de {r['preguntas']}, {v['pct'][0]} % [{v['pct'][1]}; {v['pct'][2]}]; con palabras {v['con'][0]} de {v['con'][1]}, sin {v['sin'][0]} de {v['sin'][1]}")
    decir(f"E0-1-justo elige lo mismo que B en el {r['justo_igual_que_b']} %")
    for t, d in r["M_menos"].items():
        decir(f"M - {t}: {d['puntos']:+.1f} puntos [{d['ic'][0]:+.1f}; {d['ic'][1]:+.1f}]")
    for s, v in r["nota_exacta"].items():
        decir(f"{s}: nota exacta entre 1, 2, 3 y 10: {', '.join(map(str, v.values()))} de {r['preguntas']}")
    decir("segundos: " + ", ".join(f"{k} {v}" for k, v in r["segundos"].items()))


# --- órdenes ---


def ruta_de(nombre: str, base: Path) -> Path:
    if not re.fullmatch(r"persona-\d{2}", nombre):
        raise SystemExit("el identificador es persona-01, persona-02…: nunca un nombre")
    if base.resolve().is_relative_to(RAIZ):
        raise SystemExit("las notas de personas no se guardan dentro del repo")
    return base / nombre


def nueva(carpeta: Path, decir) -> int:
    if carpeta.exists():
        decir("esa persona ya tiene carpeta: no se toca")
        return 1
    carpeta.mkdir(parents=True, mode=0o700)
    carpeta.parent.chmod(0o700)
    for f in ("plantilla.txt", "GUIA.md"):
        shutil.copy(MATERIAL / f, carpeta / f)
    decir("carpeta creada con plantilla.txt y GUIA.md")
    return 0


def validar(archivo: Path, decir) -> pf.Persona | None:
    p, fallos, avisos = pf.leer_archivo(archivo)
    for f in fallos:
        decir(f"FALLO {f}")
    for a in avisos:
        decir(f"aviso {a}")
    decir(f"{len(p.notas)} notas y {len(p.preguntas)} preguntas: se puede medir" if p else f"{len(fallos)} fallos: hay que corregir antes de medir")
    return p


def medir_archivo(archivo: Path, salida: Path, decir) -> int:
    if (p := validar(archivo, decir)) is None:
        return 1
    regs, elegidas, seg = medir(p, buscadores(), cargar_lector)
    r = resumir(p, regs, elegidas, seg)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "registros.jsonl").write_text("".join(json.dumps(x) + "\n" for x in regs))
    (salida / "resumen.json").write_text(json.dumps(r, indent=1))
    contar(r, decir)
    return 0


def repetir(decir) -> int:
    """Muestra de 20 preguntas del diagnóstico en inglés, contra lo guardado en la L4. No son textos de ninguna persona."""
    import correr_final as cf
    import correr_pares as cp
    import correr_selector as cs
    import pares_examen as pe

    datos, reparto, _ = cf.CONJUNTOS["ensayo"].cargar()
    guardado, banco = cf.CONJUNTOS["ensayo"].salida, cs.Banco(datos, reparto)
    muestra = sorted(random.Random(f"{SEMILLA}:mac").sample([(p, i) for p in pe.PERSONAS for i in sorted(reparto["preguntas"])], MUESTRA))
    por_item = {(p, i.id_nota): i for p in pe.PERSONAS for i in pe.items_examen(datos, reparto, p)}
    items = [por_item[k] for k in muestra]
    diez, seg = cf.leer_diez(guardado / "posiciones"), {}
    r: dict = {"muestra": MUESTRA, "notas_iguales": {}, "opciones_iguales": {}}
    for nombre, puntuar in buscadores().items():
        t = time.perf_counter()
        x = puntuar([i.texto for i in items], banco.textos)
        propias = {k: _elegidas(x[j : j + 1][:, banco.columnas(k[0])], ["-"], list(banco.memorias[k[0]]))["-"] for j, k in enumerate(muestra)}
        r["notas_iguales"][nombre] = sum(propias[k][: cf.K] == diez[nombre][k][: cf.K] for k in muestra)
        _soltar()
        seg[nombre] = round(time.perf_counter() - t, 1)
    # Se responde con las notas que usó la L4: así solo se compara la lectura.
    elegidas = {s: {i.id: diez[s][k] for i, k in zip(items, muestra)} for s in diez}
    usan = {p: {n for i in items if i.persona == p for s in elegidas for n in (i.id_nota, *elegidas[s][i.id][:3])} for p in pe.PERSONAS}
    textos = {p: {n: t for n, t in banco.memorias[p].items() if n in usan[p]} for p in pe.PERSONAS}
    t = time.perf_counter()
    modelo, tok = cargar_lector()
    regs = responder(modelo, tok, plantilla(), textos, items, elegidas, json.loads((guardado / "ensayo.json").read_text())["hueco_m"])
    seg["cargar Gemma, leer y responder"] = round(time.perf_counter() - t, 1)
    for tipo in TIPOS:
        l4 = {x["item_id"]: x["elegido"] for p in pe.PERSONAS for x in cp.leer(cp.Corrida(tipo, p), guardado)}
        r["opciones_iguales"][tipo] = sum(x["elegido"] == l4[x["item"]] for x in regs if x["tipo"] == tipo)
    r |= {"segundos": seg, "ms_por_respuesta": round(sum(x["ms"] for x in regs) / len(regs), 1), "gb_gpu_del_mac": _gb_gpu(), "items": [i.id for i in items]}
    ENSAYO.mkdir(parents=True, exist_ok=True)
    (ENSAYO / "repetir.json").write_text(json.dumps(r, indent=1))
    decir(json.dumps({k: v for k, v in r.items() if k != "items"}, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["nueva", "validar", "medir", "ensayo", "repetir"])
    ap.add_argument("persona", nargs="?")
    ap.add_argument("--carpeta", type=Path, default=PERSONAS, help="dónde viven las personas (siempre fuera del repo)")
    a = ap.parse_args()
    sin_red()
    if a.orden == "ensayo":
        return mudo(lambda decir: medir_archivo(MATERIAL / "inventada.txt", ENSAYO, decir))
    if a.orden == "repetir":
        return mudo(repetir)
    if a.persona is None:
        ap.error("falta la persona: persona-01, persona-02…")
    carpeta = ruta_de(a.persona, a.carpeta)
    if a.orden == "nueva":
        return mudo(lambda decir: nueva(carpeta, decir))
    if a.orden == "validar":
        return mudo(lambda decir: 0 if validar(carpeta / "plantilla.txt", decir) else 1)
    return mudo(lambda decir: medir_archivo(carpeta / "plantilla.txt", carpeta / "resultados", decir))


if __name__ == "__main__":
    sys.exit(main())
