"""Selector de notas, paso 1: ¿algún selector sin entrenar pone arriba la nota correcta? (BITACORA.md, 2026-12-22)

  correr_selector.py descargar    los tres modelos nuevos, en su revisión fijada
  correr_selector.py bge          bge-base con y sin prefijo, y el control contra las notas que trajo C; 3 si falla
  correr_selector.py buscadores   Qwen3-Embedding y Arctic
  correr_selector.py gemma        similitud entre vectores ocultos de Gemma
  correr_selector.py reordenador  Qwen3-Reranker, pregunta y nota juntas (reanudable)
  correr_selector.py juez         Gemma como juez (reanudable)
  correr_selector.py analizar     medidas y lecturas, desde los registros

No se generan respuestas. Escribe solo en resultados/exploracion-selector/.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lectura_preguntas as lp  # noqa: E402
import pares_examen as pe  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna import congelar, limites  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-selector"
ORIGEN = RAIZ / "resultados" / "exploracion-diagnostico-lectura"
PRUEBAS = "tests/test_exploracion_selector.py"
SEMILLA = 20261224
TOPE_JUEZ_S, PARES_SI_ES_LENTO = 2 * 3600, 40  # 40 pares = 80 preguntas
N_TIEMPO, N_TIEMPO_JUNTAS = 40, 5


class Banco:
    """Las dos memorias de 200 notas del diagnóstico y sus 160 pares. Una pregunta es la misma para las dos personas."""

    def __init__(self, datos: dict, reparto: dict) -> None:
        por_id = {p["id"]: p for p in datos["pares"]}
        self.pares = sorted(s["id"] for s in reparto["pares"])
        self.preguntas = [por_id[i]["pregunta"] for i in self.pares]
        self.acertados = frozenset(reparto["preguntas"])
        self.comparte = {i: lp.comparte(por_id[i]) for i in self.pares}
        self.memorias = {p: {u.id: u.preferencia for u in pe.notas_de(datos, reparto, p)} for p in pe.PERSONAS}
        self.textos = list(dict.fromkeys(t for m in self.memorias.values() for t in m.values()))  # cada nota distinta, una vez
        self._sitio = {t: k for k, t in enumerate(self.textos)}

    def columnas(self, persona: str) -> list[int]:
        """Posición en `textos` de las 200 notas de esa persona, en el orden de su memoria."""
        return [self._sitio[t] for t in self.memorias[persona].values()]

    def registros(self, puntajes: dict[str, dict[str, Sequence[float]]]) -> list[dict]:
        """`puntajes[persona][par]`: un puntaje por nota de su memoria, en orden."""
        out = []
        for p in pe.PERSONAS:
            ids = list(self.memorias[p])
            for i, x in puntajes[p].items():
                if len(x) != len(ids) or any(v != v for v in x):
                    raise ValueError(f"{p} {i}: faltan puntajes o hay alguno no numérico")
                out.append({"persona": p, "par": i, "puesto": se.puesto(x, ids.index(i)), "diez": [ids[k] for k in se.primeras(x, 10)]})
        return out

    def de_matriz(self, matriz: torch.Tensor, pares: Sequence[str] | None = None) -> list[dict]:
        """Desde una matriz [pares, textos]."""
        filas = matriz.tolist()
        return self.registros({p: {i: [filas[k][c] for c in self.columnas(p)] for k, i in enumerate(pares or self.pares)} for p in pe.PERSONAS})

    def de_vectores(self, preguntas: torch.Tensor, notas: torch.Tensor, centrar: bool = False) -> list[dict]:
        """La media de las notas al centrar es la de la memoria de cada persona."""
        x = {}
        for p in pe.PERSONAS:
            filas = se.cosenos(preguntas, notas[self.columnas(p)], centrar).tolist()
            x[p] = dict(zip(self.pares, filas))
        return self.registros(x)


def cargar_banco() -> Banco:
    sello = (ORIGEN / "seleccion.sha256").read_text().strip()
    if pe.sha256(ORIGEN / "seleccion.json") != sello:
        raise RuntimeError("seleccion.json no coincide con su SHA-256")
    return Banco(pe.leer(lp.CANDIDATAS), pe.leer(ORIGEN / "seleccion.json"))


def guardar(nombre: str, registros: list[dict], tiempos: dict, salida: Path = SALIDA) -> None:
    (salida / "posiciones").mkdir(parents=True, exist_ok=True)
    (salida / "tiempos").mkdir(exist_ok=True)
    (salida / "posiciones" / f"{nombre}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in registros))
    entorno = {"maquina": platform.machine(), "torch": torch.__version__, "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), "hora_utc": limites.ahora_utc()}
    (salida / "tiempos" / f"{nombre}.json").write_text(json.dumps(tiempos | entorno, indent=1))
    print(f"{nombre}: {len(registros)} preguntas", flush=True)


def mediana(f: Callable, entradas: Sequence) -> float:
    """Segundos por llamada (mediana), de una en una y con una llamada previa que no cuenta."""
    f(entradas[0])
    seg = []
    for e in entradas:
        t = time.perf_counter()
        f(e)
        seg.append(time.perf_counter() - t)
    return statistics.median(seg)


def control_de_c(registros: list[dict], acertados, origen: Path = ORIGEN) -> dict:
    """bge-base sin prefijo tiene que traer las mismas 10 notas que C en cada pregunta que se hizo."""
    propias = {(r["persona"], r["par"]): r["diez"] for r in registros}
    de_c = {(p, r["par"]): r["recuperadas"] for p in pe.PERSONAS for r in map(json.loads, (origen / "C" / f"{p}.jsonl").read_text().splitlines())}
    if set(de_c) != {(p, i) for p in pe.PERSONAS for i in acertados}:
        raise ValueError("C no tiene exactamente las preguntas de los pares que B acertó")
    distintas = sorted(k for k, v in de_c.items() if set(v) != set(propias[k]))
    return {"preguntas": len(de_c), "mismas_10": len(de_c) - len(distintas), "mismo_orden": sum(v == propias[k] for k, v in de_c.items()),
            "distintas": distintas, "pasa": not distintas}


# --- mediciones ---


def medir_buscador(banco: Banco, nombre: str, cod, salida: Path = SALIDA) -> list[dict]:
    notas = cod.documentos(banco.textos)
    regs = banco.de_vectores(cod.consulta(banco.preguntas), notas)
    memoria = notas[banco.columnas(pe.PERSONAS[0])]
    guardar(nombre, regs, {"seg_por_pregunta": mediana(lambda q: se.cosenos(cod.consulta([q]), memoria).topk(10), banco.preguntas[:N_TIEMPO]),
                           "seg_por_nota_nueva": mediana(lambda t: cod.documentos([t]), banco.textos[:N_TIEMPO])}, salida)
    return regs


def medir_gemma(banco: Banco, modelo, tok, salida: Path = SALIDA, capas: Sequence[int] = se.CAPAS) -> None:
    q, n = (se.vectores_ocultos(modelo, tok, t, capas) for t in (banco.preguntas, banco.textos))
    todas = modelo.model.layers
    for c in capas:
        modelo.model.layers = todas[: c + 1]  # para el tiempo: no hace falta calcular las capas siguientes
        modelo.model.config.num_hidden_layers, total = c + 1, modelo.model.config.num_hidden_layers
        try:
            def leer(t, c=c):
                return se.vectores_ocultos(modelo, tok, [t], (c,))

            seg = {"seg_por_pregunta": mediana(leer, banco.preguntas[:N_TIEMPO]), "seg_por_nota_nueva": mediana(leer, banco.textos[:N_TIEMPO])}
        finally:
            modelo.model.layers, modelo.model.config.num_hidden_layers = todas, total
        for r in se.RESUMENES:
            for centrar in (False, True):
                guardar(f"gemma-c{c:02d}-{r}{'-centrado' if centrar else ''}", banco.de_vectores(q[c, r], n[c, r], centrar), seg, salida)


def medir_juntas(banco: Banco, nombre: str, s: se.Si, salida: Path = SALIDA, tope_s: float | None = None) -> int:
    """Pregunta y nota juntas, para todas las notas distintas. Se reanuda por par. Devuelve cuántos pares usó."""
    ruta = salida / "puntajes" / f"{nombre}.jsonl"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    hechos = {r["par"]: r for r in map(json.loads, ruta.read_text().splitlines())} if ruta.exists() else {}
    pregunta, orden = dict(zip(banco.pares, banco.preguntas)), random.Random(f"{SEMILLA}:orden").sample(banco.pares, len(banco.pares))
    s.puntuar(pregunta[orden[0]], banco.textos[:40])  # calentamiento
    with ruta.open("a") as f:
        for k, i in enumerate(orden):
            if i not in hechos:
                t = time.perf_counter()
                x = s.puntuar(pregunta[i], banco.textos)
                hechos[i] = {"par": i, "seg": time.perf_counter() - t, "puntajes": x}
                f.write(json.dumps(hechos[i]) + "\n")
                f.flush()
            if k == 2:  # los tres primeros deciden si da tiempo a los 160
                previsto = statistics.median(hechos[j]["seg"] for j in orden[:3]) * len(orden)
                print(f"{nombre}: previsto {previsto / 60:.0f} min para {len(orden)} pares", flush=True)
                if tope_s is not None and previsto > tope_s:
                    orden = orden[:PARES_SI_ES_LENTO]
            if k + 1 >= len(orden):
                break
    memoria = list(banco.memorias[pe.PERSONAS[0]].values())
    seg = mediana(lambda q: s.puntuar(q, memoria), [pregunta[i] for i in orden[:N_TIEMPO_JUNTAS]])
    guardar(nombre, banco.de_matriz(torch.tensor([hechos[i]["puntajes"] for i in orden], dtype=torch.float64), orden),
            {"seg_por_pregunta": seg, "seg_por_nota_nueva": 0.0, "seg_total": sum(hechos[i]["seg"] for i in orden)}, salida)
    return len(orden)


# --- órdenes ---


def comprobar_repo() -> None:
    congelar.verificar_congelado(RAIZ)
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", "scripts/exploracion", PRUEBAS, "BITACORA.md").strip():
        raise RuntimeError(f"hay cambios sin confirmar en el código o la declaración: {sucio}")


def descargar() -> None:
    from huggingface_hub import snapshot_download

    for nombre, revision in se.NUEVOS:
        ruta = Path(snapshot_download(nombre, revision=revision, cache_dir=se.CACHE, allow_patterns=se.ARCHIVOS))
        print(nombre, revision[:8], f"{sum(f.stat().st_size for f in ruta.rglob('*') if f.is_file()) / 1e9:.2f} GB", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["descargar", "bge", "buscadores", "gemma", "reordenador", "juez", "analizar"])
    orden = ap.parse_args().orden
    if orden == "analizar":
        import selector_analisis

        return selector_analisis.escribir(cargar_banco(), SALIDA)
    comprobar_repo()
    if orden == "descargar":
        descargar()
        return 0
    banco, disp = cargar_banco(), "mps" if torch.backends.mps.is_available() else "cpu"
    if orden == "bge":
        regs = medir_buscador(banco, "bge-base", se.Bge(False))
        r = control_de_c(regs, banco.acertados)
        (SALIDA / "control.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r))
        if not r["pasa"]:
            return 3
        medir_buscador(banco, "bge-base-prefijo", se.Bge(True))
        return 0
    control = SALIDA / "control.json"
    if not control.exists() or not json.loads(control.read_text())["pasa"]:
        raise RuntimeError("el control con bge-base no ha pasado: no se mide nada más")
    if orden == "buscadores":
        medir_buscador(banco, "arctic-l-v2", se.Arctic(disp))
        medir_buscador(banco, "qwen3-embedding", se.QwenEmbedding(disp))
    elif orden == "gemma":
        medir_gemma(banco, *se.cargar_gemma(disp))
    elif orden == "reordenador":
        medir_juntas(banco, "qwen3-reranker", se.Reordenador(disp))
    else:
        medir_juntas(banco, "gemma-juez", se.Juez(*se.cargar_gemma(disp)), tope_s=TOPE_JUEZ_S)
    return 0


if __name__ == "__main__":
    sys.exit(main())
