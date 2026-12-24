"""¿Funciona la memoria interna en Gemma 4 E4B? Sin entrenar nada (BITACORA.md, 2026-12-24). No lee los 160 pares del examen.

  correr_memoria4.py medir      en la L4: controles, puerta de «la memoria funciona» y, si pasa, las demás corridas
  correr_memoria4.py analizar   tablas y lecturas, desde los registros (no carga el modelo)
  correr_memoria4.py mac        20 preguntas en el Mac: B y E0-1-justo contra la L4; 4 si no cabe

0 = completo, 3 = no pasó un control o la puerta, 10 = queda trabajo. Escribe solo en resultados/exploracion-memoria-gemma4/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_duelo as cd  # noqa: E402
import correr_envoltorio as ce  # noqa: E402
import correr_espanol as es  # noqa: E402
import correr_final as cf  # noqa: E402
import correr_leer as cl  # noqa: E402
import correr_pares as cp  # noqa: E402
import correr_selector as cs  # noqa: E402
import memoria_gemma4 as mg  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import congelar, limites, plantillas, puntuacion  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-memoria-gemma4"
PRUEBAS = "tests/test_exploracion_memoria4.py"
CODIGO = ("correr_memoria4.py", "memoria_gemma4.py", *cl.CODIGO)
JUSTO, REPETIDA = cf.JUSTO, "B-guardada"
PRIMERO = (REPETIDA, "B", JUSTO)  # controles y puerta
RESTO = ("O-P", "O-E0", "P-D", "M-D", "P-Q", "M-Q")
TIPOS = (*PRIMERO, *RESTO)
EN_MEMORIA = (JUSTO, "O-E0", "M-D", "M-Q")
GUARDADA = (cl.SALIDA, "L4-es/con-nota")
IGUAL_MIN = 0.99


def elegir_notas(tipo: str, exacta: str, d: Sequence[str], q: Sequence[str]) -> list[str]:
    """Las notas de cada corrida, de la primera a la última."""
    if tipo in PRIMERO:
        return [exacta]
    if tipo in ("O-P", "O-E0"):
        return [exacta, next(n for n in d if n != exacta)]
    return list({"D": d, "Q": q}[tipo.split("-")[1]][: cf.K])


class Lector:
    """Las mismas notas, en el prompt o en memoria, con el chat de Gemma 4 y la plantilla en español."""

    def __init__(self, modelo, tok, datos: dict, reparto: dict, diez: dict) -> None:
        self.modelo, self.tok, self.datos, self.reparto, self.diez = modelo, tok, datos, reparto, diez
        self.letras, self.preguntas = puntuacion.ids_de_opciones(tok, plantillas.LETRAS), frozenset(reparto["preguntas"])
        self.textos = {p: {u.id: u.preferencia for u in pe.notas_de(datos, reparto, p)} for p in pe.PERSONAS}
        self.memorias: dict = {}
        largo = {p: {n: len(self.ids_nota(p, n)) for n in t} for p, t in self.textos.items()}
        usadas = lambda n: [(p, x) for p in pe.PERSONAS for i in self.preguntas for x in n(p, i)]  # noqa: E731
        self.hueco = max(largo[p][x] for p, x in usadas(lambda p, i: diez[cf.PESOS][p, i][:3]))  # la regla del duelo
        if any(largo[p][x] > self.hueco for p, x in usadas(lambda p, i: (i, *diez[cf.QWEN][p, i][: cf.K]))):
            raise RuntimeError("alguna nota no cabe en el hueco")

    def _ids(self, texto: str) -> torch.Tensor:
        return torch.tensor(self.tok(texto, add_special_tokens=False)["input_ids"], dtype=torch.long)

    def ids_nota(self, persona: str, nota: str) -> torch.Tensor:
        return self._ids(cl.NOTA_ES.format(self.textos[persona][nota]))

    def piezas(self, item) -> tuple[torch.Tensor, torch.Tensor]:
        """El turno de chat, partido donde van las notas."""
        chat = self.tok.apply_chat_template([{"role": "user", "content": cl.mensaje("es", item, None)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        corte = chat.index(cl.PLANTILLA_ES.encabezado) + len(cl.PLANTILLA_ES.encabezado)
        return self._ids(chat[:corte]), self._ids(chat[corte:])

    def items(self, c: cp.Corrida):
        return tuple(i for i in pe.items_examen(self.datos, self.reparto, c.persona) if i.id_nota in self.preguntas)

    def construir(self, solo: dict | None = None) -> None:
        """Las notas de cada persona, una pasada por nota. `solo` limita cuáles se guardan."""
        pre = self.piezas(self.items(cp.Corrida("B", pe.PERSONAS[0]))[0])[0]
        self.memorias = {p: mg.construir(self.modelo, pre, {n: self.ids_nota(p, n) for n in (t if solo is None else solo[p])}) for p, t in self.textos.items() if solo is None or solo[p]}

    def responder(self, c: cp.Corrida, item) -> dict:
        p, i = c.persona, item.id_nota
        notas = elegir_notas(c.tipo, i, self.diez[cf.PESOS][p, i], self.diez[cf.QWEN][p, i])
        t, extra = time.perf_counter(), {}
        pre, ask = self.piezas(item)
        if c.tipo in EN_MEMORIA:
            al = cd.elegir(self.memorias[p], notas, self.hueco)
            al = replace(al, hueco=al.total_tokens()) if c.tipo == JUSTO else al
            extra = {"tokens_memoria": al.total_tokens(), "hueco": al.hueco}
            logits = mg.logits_con_memoria(self.modelo, pre, ask, al)
        else:
            ask = torch.cat([*(self.ids_nota(p, n) for n in notas), ask])
            if len(notas) == 1 and torch.cat([pre, ask]).tolist() != cl.ids_gemma4(self.tok, "es", item, self.textos[p][i]):
                raise RuntimeError(f"{item.id}: las piezas no dan los tokens del prompt entero")
            if c.tipo == REPETIDA:  # el camino de la medida guardada: atención de fábrica y `logits_to_keep=1`
                with torch.no_grad():
                    logits = self.modelo(input_ids=torch.cat([pre, ask])[None].to(self.modelo.device), use_cache=False, logits_to_keep=1).logits[0, -1]
            else:
                logits = mg.logits_con_memoria(self.modelo, pre, ask, None)
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"logits no finitos en {c.tipo} para {item.id}")
        indice, lp = puntuacion.elegir(logits, self.letras)
        ms = (time.perf_counter() - t) * 1000
        prob = torch.softmax(logits.detach().cpu().double(), dim=-1)
        return {"item_id": item.id, "par": i, "tipo": c.tipo, "persona": p, "correcta": item.correcta, "elegido": indice, "acierto": indice == item.correcta, "logprobs": lp,
                "suma_letras": float(prob[self.letras].sum()), "tokens_prompt": len(pre) + len(ask), "latencia_ms": ms, "notas": notas, "trae_la_nota": i in notas} | extra


def control_y_puerta(salida: Path) -> dict:
    """B repetida contra la guardada, y la nota en memoria contra B. Las dos, en el 99 % o más."""
    import memoria4_analisis as ma

    regs = lambda t, s=salida: [r for p in pe.PERSONAS for r in cp.leer(cp.Corrida(t, p), s)]  # noqa: E731
    r = {"B repetida contra la guardada": ma.acuerdo(regs(GUARDADA[1], GUARDADA[0]), regs(REPETIDA)), "La memoria funciona": ma.acuerdo(regs("B"), regs(JUSTO))}
    return {"pasa": all(x["igual"] >= IGUAL_MIN for x in r.values()), **r}


# --- órdenes ---


def comprobar_repo() -> None:
    cs.comprobar_repo()
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")


def hash_del_codigo() -> str:
    return hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()


def entrada() -> tuple[dict, dict, dict, dict]:
    datos, reparto, huellas = es.cargar()
    carpeta = es.SALIDA / "posiciones"
    return datos, reparto, cf.leer_diez(carpeta), huellas | {"notas": {n: pe.sha256(carpeta / f"{n}.jsonl") for n in (cf.PESOS, cf.QWEN)}}


def medir(max_minutos: float) -> int:
    datos, reparto, diez, huellas = entrada()
    desc, versiones = cl.maquina()
    nombre, revision = cl.GEMMA4["e4b"]
    comun = {"codigo": hash_del_codigo(), "plataforma": desc, "modelo": nombre, "revision": revision, "dtype": "bfloat16", "entrada": huellas}
    hash_ = lambda c: hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona}, sort_keys=True).encode()).hexdigest()[:16]  # noqa: E731
    reloj, picos, puerta = limites.Reloj(max_minutos), {}, {"pasa": False}
    lector = Lector(*cl.cargar_gemma4("e4b", cl.c4.ce.dispositivo()), datos, reparto, diez)
    SALIDA.mkdir(parents=True, exist_ok=True)
    for tipo in TIPOS:
        if tipo == "B":
            mg.activar(lector.modelo)
        if tipo == JUSTO:
            t = time.perf_counter()
            lector.construir()
            seg = time.perf_counter() - t
        limites.reiniciar_vram()
        if faltan := ce.correr(lector, cp._cada(tipo), SALIDA, hash_, reloj, desc["gpu"]):
            print(f"{tipo}: faltan {faltan}", flush=True)
            return 10
        picos[tipo] = limites.vram_pico_gb()
        print(f"{tipo}: completa; pico de VRAM {picos[tipo]:.1f} GB", flush=True)
        if tipo == JUSTO:
            puerta = control_y_puerta(SALIDA)
            (SALIDA / "puerta.json").write_text(json.dumps(puerta, indent=1, ensure_ascii=False))
            print(json.dumps(puerta, ensure_ascii=False), flush=True)
            if not puerta["pasa"]:
                break
    als = lector.memorias.values()
    tokens, por_token = sum(a.total_tokens() for a in als), mg.bytes_por_token(next(iter(als)))
    (SALIDA / "corrida.json").write_text(json.dumps(comun | {
        "hueco": lector.hueco, "vram_pico_gb": picos, "memoria": {"notas": sum(len(a.notas) for a in als), "tokens": tokens, "bytes_por_token": por_token, "mb": tokens * por_token / 1e6, "segundos": seg},
        "versiones": versiones, "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), "hora_utc": limites.ahora_utc()}, indent=1))
    return 0 if puerta["pasa"] else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["medir", "analizar", "mac"])
    ap.add_argument("--max-minutos", type=float, default=20.0)
    a = ap.parse_args()
    if a.orden == "analizar":
        import memoria4_analisis

        return memoria4_analisis.escribir(SALIDA)
    comprobar_repo()
    if a.orden == "mac":
        import gemma4_mac

        return gemma4_mac.medir()
    return medir(a.max_minutos)


if __name__ == "__main__":
    sys.exit(main())
