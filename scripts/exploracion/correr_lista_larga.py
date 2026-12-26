"""¿Rinde más pasarle a Gemma 4 una lista larga que afinar el selector? Sin entrenar nada (BITACORA.md, 2026-12-26). No lee los 160 pares del examen.

  correr_lista_larga.py medir      B de control y, si repite la guardada, las demás corridas; reanudable
  correr_lista_larga.py analizar   tablas y lecturas, desde los registros (no carga el modelo)

0 = completo, 3 = no pasó el control, 10 = queda trabajo. Usa las listas ya guardadas de N-final-s0 y de qwen3-embedding: no repite la búsqueda.
Escribe solo en resultados/exploracion-lista-larga/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_selector_n as cn  # noqa: E402
import memoria_gemma4 as mg  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import congelar, entorno, limites, puntuacion  # noqa: E402

cm, cl, cp, cf = cn.cm, cn.cl, cn.cp, cn.cf
SALIDA = RAIZ / "resultados" / "exploracion-lista-larga"
PRUEBAS = "tests/test_exploracion_lista_larga.py"
CODIGO = ("correr_lista_larga.py", *cn.CODIGO)
LISTA_N = cn.SALIDA / "diagnostico" / "posiciones" / f"{cn.FINAL}.jsonl"
GUARDADAS = cn.SALIDA / "respuesta"
TIPOS = ("B", "J", "P-N10", "M-N10", "P-Q10", "P-J2", "M-J2", "M-J1", "P-200")  # J va antes de las que usan su orden
SEMILLA = 20261226
# El texto de J, fijado en BITACORA.md antes de medir. Sin las opciones.
JUEZ = 'Eres mi asistente personal.\nTe dije antes: "{nota}"\nAhora te pregunto: "{pregunta}"\n¿Esta nota sirve para responder la pregunta? Responde con una sola palabra: Sí o No.'
SI_NO = ("Sí", "No")


def ordenar(lista: Sequence[str], puntajes: Sequence[float]) -> list[str]:
    """De la que más sirve a la que menos, según J. En los empates manda el orden de N."""
    return [n for _, n in sorted(zip(puntajes, lista), key=lambda x: -x[0])]


def notas_al_azar(notas: Sequence[str]) -> list[str]:
    """Todas las notas en un orden sorteado una vez: el mismo para todas las preguntas y las dos personas."""
    return random.Random(f"{SEMILLA}:P-200").sample(sorted(notas), len(notas))


class LectorLista(cm.Lector):
    """Las mismas piezas de las pruebas anteriores, con listas más largas. En el prompt, `notas` va en el orden en que se lee."""

    def __init__(self, modelo, tok, datos: dict, reparto: dict, diez: dict, de_n: Mapping) -> None:
        super().__init__(modelo, tok, datos, reparto, diez)
        self.de_n, self.de_q, self.de_j = de_n, diez[cf.QWEN], {}
        self.azar = notas_al_azar(reparto["memoria"])
        self.si_no = puntuacion.ids_de_opciones(tok, SI_NO)
        self.hueco = max(self.hueco, *(len(self.ids_nota(p, n)) for p in pe.PERSONAS for i in self.preguntas for n in de_n[p, i]))  # la regla de siempre: que quepan todas

    def notas(self, tipo: str, p: str, i: str) -> list[str]:
        if tipo in ("P-N10", "M-N10"):
            return self.de_n[p, i][::-1]  # la mejor, al final, junto a la pregunta
        if tipo == "P-Q10":
            return self.de_q[p, i][::-1]
        if tipo == "P-200":
            return self.azar
        return self.de_j[p, i][: int(tipo[-1])]  # el orden de P-N y M-N: la mejor, primero

    def ids_juez(self, item, texto: str) -> torch.Tensor:
        mensaje = JUEZ.format(nota=texto, pregunta=item.texto)
        return self._ids(self.tok.apply_chat_template([{"role": "user", "content": mensaje}], tokenize=False, add_generation_prompt=True, enable_thinking=False))

    def _logits(self, pre: torch.Tensor, ask: torch.Tensor, al, que: str) -> torch.Tensor:
        logits = mg.logits_con_memoria(self.modelo, pre, ask, al)
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"logits no finitos en {que}")
        return logits

    def juzgar(self, item, p: str) -> dict:
        """Una pasada por nota, cada una sola. Puntaje: logit de «Sí» menos logit de «No»."""
        lista, puntajes, tokens, t = self.de_n[p, item.id_nota], [], 0, time.perf_counter()
        for n in lista:
            ids = self.ids_juez(item, self.textos[p][n])
            si, no = self._logits(ids[:1], ids[1:], None, f"J para {item.id}")[self.si_no].cpu().double().tolist()
            puntajes.append(si - no)
            tokens += len(ids)
        return {"item_id": item.id, "par": item.id_nota, "tipo": "J", "persona": p, "notas": lista, "puntajes": puntajes, "tokens_prompt": tokens, "latencia_ms": (time.perf_counter() - t) * 1000}

    def responder(self, c, item) -> dict:
        p, i = c.persona, item.id_nota
        if c.tipo == "B":
            return super().responder(c, item)
        if c.tipo == "J":
            return self.juzgar(item, p)
        notas, extra, al, t = self.notas(c.tipo, p, i), {}, None, time.perf_counter()
        pre, ask = self.piezas(item)
        if c.tipo.startswith("M-"):
            al = cm.cd.elegir(self.memorias[p], notas, self.hueco)
            extra = {"tokens_memoria": al.total_tokens(), "hueco": al.hueco}
        else:
            ask = torch.cat([*(self.ids_nota(p, n) for n in notas), ask])
        logits = self._logits(pre, ask, al, f"{c.tipo} para {item.id}")
        indice, lp = puntuacion.elegir(logits, self.letras)
        ms = (time.perf_counter() - t) * 1000
        prob = torch.softmax(logits.detach().cpu().double(), dim=-1)
        return {"item_id": item.id, "par": i, "tipo": c.tipo, "persona": p, "correcta": item.correcta, "elegido": indice, "acierto": indice == item.correcta, "logprobs": lp,
                "suma_letras": float(prob[self.letras].sum()), "tokens_prompt": len(pre) + len(ask), "latencia_ms": ms, "notas": notas, "trae_la_nota": i in notas} | extra


def registros(tipo: str, salida: Path) -> list[dict]:
    return [r for p in pe.PERSONAS for r in cp.leer(cp.Corrida(tipo, p), salida)]


def control_b(salida: Path) -> dict:
    import memoria4_analisis as ma

    x = ma.acuerdo(registros("B", GUARDADAS), registros("B", salida))
    return {"pasa": x["igual"] >= cm.IGUAL_MIN, **x}


def comprobar_repo() -> None:
    cn.comprobar_repo()
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")


def medir(max_minutos: float) -> int:
    datos, reparto, diez, huellas = cm.entrada()
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc, versiones = cn.maquina().values()
    nombre, revision = cl.GEMMA4["e4b"]
    codigo = hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()
    comun = {"codigo": codigo, "plataforma": desc, "modelo": nombre, "revision": revision, "dtype": "bfloat16", "entrada": huellas | {"notas_n": pe.sha256(LISTA_N)}}
    hash_ = lambda c: hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona}, sort_keys=True).encode()).hexdigest()[:16]  # noqa: E731
    reloj = limites.Reloj(max_minutos)
    lector = LectorLista(*cl.cargar_gemma4("e4b", cn.cx.dispositivo()), datos, reparto, diez, cm.cd.notas_elegidas(LISTA_N))
    mg.activar(lector.modelo)
    limites.reiniciar_vram()
    guardar = {}
    for tipo in TIPOS:
        if tipo.startswith("M-") and not lector.memorias:
            t = time.perf_counter()
            lector.construir()
            guardar = {"notas": sum(len(a.notas) for a in lector.memorias.values()), "tokens": sum(a.total_tokens() for a in lector.memorias.values()), "segundos": time.perf_counter() - t}
        if faltan := cm.ce.correr(lector, cp._cada(tipo), SALIDA, hash_, reloj, desc["gpu"]):
            print(f"{tipo}: faltan {faltan}", flush=True)
            return 10
        print(f"{tipo}: completa", flush=True)
        if tipo == "B":
            control = control_b(SALIDA)
            cn._escribir(SALIDA / "control.json", control)
            print(json.dumps(control, ensure_ascii=False), flush=True)
            if not control["pasa"]:
                return 3
        if tipo == "J":
            lector.de_j = {(r["persona"], r["par"]): ordenar(r["notas"], r["puntajes"]) for r in registros("J", SALIDA)}
    cn._escribir(SALIDA / "corrida.json", comun | {"hueco": lector.hueco, "guardar_notas": guardar, "orden_p200": lector.azar, "vram_pico_gb": limites.vram_pico_gb(), "versiones": versiones,
                                                   "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), "hora_utc": limites.ahora_utc()})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["medir", "analizar"])
    ap.add_argument("--max-minutos", type=float, default=15.0)
    a = ap.parse_args()
    if a.orden == "analizar":
        import lista_larga_analisis as la

        print(la.a_markdown(la.escribir(SALIDA)))
        return 0
    comprobar_repo()
    return medir(a.max_minutos)


if __name__ == "__main__":
    sys.exit(main())
