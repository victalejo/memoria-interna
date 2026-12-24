"""¿Qué arregla la lectura en español? Cuatro salidas, sin entrenar nada (BITACORA.md, 2026-12-24). No lee los 160 pares del examen.

  correr_leer.py traducir    L2: el banco en español, texto por texto, al inglés con opus-mt-es-en (en su entorno aparte: pide sentencepiece)
  correr_leer.py buscar      L2: las notas que eligen D-final-s0 y qwen3-embedding con los textos traducidos, 160 pares
  correr_leer.py gemma2      L1 y L2 con la nota exacta y sin ninguna; L2 con M, P y Q
  correr_leer.py e2b         L3: Gemma 4 E2B, en español y en inglés, con la nota exacta y sin ninguna
  correr_leer.py e4b         L4: Gemma 4 E4B, igual que L3
  correr_leer.py analizar    control, tablas, lecturas y archivo para revisar la traducción (no carga modelos)

Reanudable: 0 = completo, 10 = queda trabajo. Escribe solo en resultados/exploracion-leer-espanol/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_envoltorio as ce  # noqa: E402
import correr_espanol as es  # noqa: E402
import correr_final as cf  # noqa: E402
import correr_pares as cp  # noqa: E402
import correr_selector as cs  # noqa: E402
import correr_selector4 as c4  # noqa: E402
import pares_examen as pe  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna import congelar, entorno, limites, modelos, plantillas, puntuacion, reanudacion  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-leer-espanol"
PRUEBAS = "tests/test_exploracion_leer.py"
CODIGO = ("correr_leer.py", *es.CODIGO)
TRADUCTOR = ("Helsinki-NLP/opus-mt-es-en", "c96e2c5399ebfae4fc43d9669556b9afa74bb69d")
GEMMA4 = {"e2b": ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37"), "e4b": ("google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c")}
SISTEMA = ("M", "P", "Q")
# salida -> (orden que la corre, textos, idioma de la plantilla)
LECTURAS = {"L1": ("gemma2", "es", "es"), "L2": ("gemma2", "traducidos", "en"),
            "L3-es": ("e2b", "es", "es"), "L3-en": ("e2b", "en", "en"), "L4-es": ("e4b", "es", "es"), "L4-en": ("e4b", "en", "en")}
CON, SIN = "con-nota", "sin-nota"

# La única plantilla en español: traducción de `asistente-a`, pieza por pieza.
PLANTILLA_ES = plantillas.Plantilla("asistente-a-es", "Eres mi asistente personal.\n", "{pregunta}\n{opciones}\n¿Cuál me recomendarías? Responde con una sola letra.", "")
NOTA_ES = 'Te dije antes: "{}"\n'


def plantilla_y_nota(idioma: str) -> tuple[plantillas.Plantilla, Callable[[str], str]]:
    if idioma == "es":
        return PLANTILLA_ES, NOTA_ES.format
    return next(p for p in plantillas.CANDIDATAS if p.nombre == "asistente-a"), plantillas.nota


# --- prompts ---


def ids_gemma2(tok, idioma: str, item, nota: str | None) -> list[int]:
    """Las mismas piezas del brazo B, tokenizadas por separado y unidas por ids."""
    pl, envolver = plantilla_y_nota(idioma)
    p = plantillas.piezas(tok, pl, item, [])
    medio = [] if nota is None else [torch.tensor(tok(envolver(nota), add_special_tokens=False)["input_ids"], dtype=torch.long)]
    return torch.cat([p.ids_pre, *medio, p.ids_ask]).tolist()


def mensaje(idioma: str, item, nota: str | None) -> str:
    pl, envolver = plantilla_y_nota(idioma)
    opciones = "\n".join(f"{x}. {o}" for x, o in zip(plantillas.LETRAS, item.opciones))
    return pl.encabezado + ("" if nota is None else envolver(nota)) + pl.t1.format(pregunta=item.texto, opciones=opciones)


def ids_gemma4(tok, idioma: str, item, nota: str | None) -> list[int]:
    """El mismo texto en un turno de usuario, con el formato de chat propio de Gemma 4 y sin razonamiento."""
    texto = tok.apply_chat_template([{"role": "user", "content": mensaje(idioma, item, nota)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(texto, add_special_tokens=False)["input_ids"]


# --- lectura ---


class Lector:
    """Responde con la nota exacta en el prompt o sin ninguna, y guarda cuánta probabilidad suman A, B, C y D sobre todo el vocabulario."""

    def __init__(self, modelo, tok, ids, textos: dict[str, dict], reparto: dict) -> None:
        self.modelo, self.tok, self.ids, self.reparto = modelo, tok, ids, reparto
        self.letras = puntuacion.ids_de_opciones(tok, plantillas.LETRAS)
        self.textos = textos
        self.notas = {(t, p): {u.id: u.preferencia for u in pe.notas_de(d, reparto, p)} for t, d in textos.items() for p in pe.PERSONAS}

    def items(self, c: cp.Corrida):
        quedan = frozenset(self.reparto["preguntas"])
        return tuple(i for i in pe.items_examen(self.textos[LECTURAS[c.tipo.split("/")[0]][1]], self.reparto, c.persona) if i.id_nota in quedan)

    def responder(self, c: cp.Corrida, item) -> dict:
        salida, brazo = c.tipo.split("/")
        _, textos, idioma = LECTURAS[salida]
        nota = {CON: self.notas[textos, c.persona][item.id_nota], SIN: None}[brazo]
        t = time.perf_counter()
        ids = self.ids(self.tok, idioma, item, nota)
        with torch.no_grad():
            logits = self.modelo(input_ids=torch.tensor([ids], device=self.modelo.device), use_cache=False, logits_to_keep=1).logits[0, -1]
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"logits no finitos en {c.tipo} para {item.id}")
        indice, lp = puntuacion.elegir(logits, self.letras)
        ms = (time.perf_counter() - t) * 1000
        prob = torch.softmax(logits.detach().cpu().double(), dim=-1)
        return {"item_id": item.id, "par": item.id_nota, "tipo": c.tipo, "persona": c.persona, "correcta": item.correcta, "elegido": indice, "acierto": indice == item.correcta,
                "logprobs": lp, "suma_letras": float(prob[self.letras].sum()), "token_mayor": int(prob.argmax()), "mayor_es_letra": int(prob.argmax()) in self.letras,
                "tokens_prompt": len(ids), "latencia_ms": ms}


def corridas_de(orden: str) -> tuple[cp.Corrida, ...]:
    return cp._cada(*(f"{s}/{b}" for s, (o, _, _) in LECTURAS.items() if o == orden for b in (SIN, CON)))


# --- traducción ---


def cargar_traductor(disp: str):
    """(función que traduce un texto, haces de la búsqueda). Cada texto entra solo y sin muestreo."""
    from transformers import MarianMTModel, MarianTokenizer

    tok = MarianTokenizer.from_pretrained(TRADUCTOR[0], revision=TRADUCTOR[1])
    m = MarianMTModel.from_pretrained(TRADUCTOR[0], revision=TRADUCTOR[1], dtype=torch.float32).to(disp).eval()

    def traducir(texto: str) -> str:
        with torch.no_grad():
            return tok.decode(m.generate(**tok([texto], return_tensors="pt").to(disp), do_sample=False)[0], skip_special_tokens=True)

    return traducir, m.generation_config.num_beams


def traducir_banco(datos: dict, traducir: Callable[[str], str]) -> tuple[dict, dict]:
    """El banco con los mismos identificadores e índices, y los segundos por nota y por pregunta con sus cuatro opciones."""
    notas, preguntas = [], []

    def uno(texto: str, donde: list) -> str:
        t = time.perf_counter()
        r = traducir(texto)
        donde.append(time.perf_counter() - t)
        return r

    pares = []
    for p in datos["pares"]:
        seg: list[float] = []
        q = p | {"pregunta": uno(p["pregunta"], seg), "opciones": [uno(o, seg) for o in p["opciones"]]}
        preguntas.append(sum(seg))
        pares.append(q | {f"nota_{m}": uno(p[f"nota_{m}"], notas) for m in pe.MITADES})
    relleno = [r | {"nota": uno(r["nota"], notas)} for r in datos["relleno"]]
    return datos | {"pares": pares, "relleno": relleno}, {"nota": notas, "pregunta_con_opciones": preguntas}


def traducidos() -> dict:
    return pe.leer(SALIDA / "traducidas.json")


# --- órdenes ---


def comprobar_repo() -> None:
    cs.comprobar_repo()
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")


def hash_del_codigo() -> str:
    return hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()


def maquina() -> tuple[dict, dict]:
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc, versiones = entorno.descripcion(), entorno.versiones()
    if difs := congelar.diferencias_de_maquina(*reanudacion.oficial(RAIZ), desc, versiones):
        raise RuntimeError(f"la máquina no es la oficial: {difs}")
    return desc, versiones


def guardar(nombre: str, comun: dict, versiones: dict, **extra) -> None:
    (SALIDA / f"{nombre}.json").write_text(json.dumps(comun | extra | {
        "versiones": versiones, "vram_pico_gb": limites.vram_pico_gb(), "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), "hora_utc": limites.ahora_utc()}, indent=1))


def orden_traducir() -> int:
    desc, versiones = maquina()
    datos, _, huellas = es.cargar()
    traducir, haces = cargar_traductor(c4.ce.dispositivo())
    traducir("Esta frase solo calienta la máquina.")
    nuevos, seg = traducir_banco(datos, traducir)
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "traducidas.json").write_text(json.dumps(nuevos, indent=1, ensure_ascii=False))
    guardar("traductor", {"codigo": hash_del_codigo(), "plataforma": desc, "entrada": huellas}, versiones, modelo=TRADUCTOR, haces=haces, dtype="float32", segundos=seg)
    print(f"traducidos {len(nuevos['pares'])} pares y {len(nuevos['relleno'])} notas de relleno", flush=True)
    return 0


def orden_buscar() -> int:
    maquina()
    datos, (_, reparto, _) = traducidos(), es.cargar()
    banco, disp, carpeta = cs.Banco(datos, reparto), c4.ce.dispositivo(), SALIDA / "L2" / "posiciones"

    def con_d():
        cod, preparar = c4.cargar_codificador(c4.cargar_datos(), disp)
        return cf.buscar_d(banco, cod.brazo, preparar, c4.en.carpeta_de_trabajo() / "pesos" / f"{cf.PESOS}.pt", cf.sha_elegido())

    cf.guardar_posiciones(carpeta, cf.PESOS, con_d)
    cf.guardar_posiciones(carpeta, cf.QWEN, lambda: cf.buscar_q(banco, se.QwenEmbedding(disp)))
    return 0


def cargar_gemma4(orden: str, disp: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    nombre, revision = GEMMA4[orden]
    m = AutoModelForCausalLM.from_pretrained(nombre, revision=revision, dtype=torch.bfloat16)
    return m.to(disp).eval(), AutoTokenizer.from_pretrained(nombre, revision=revision)


def orden_leer(orden: str, max_minutos: float) -> int:
    from memoria_interna.bloques import ConfigC, ConfigE
    from memoria_interna.ejecucion import filtro_de, plantilla_de

    cfg, (espanol, reparto, huellas) = ce.config(), es.cargar()
    if cfg["plantilla"] != plantilla_y_nota("en")[0].nombre:
        raise RuntimeError("la plantilla en inglés no es la congelada")
    desc, versiones = maquina()
    reloj, dos = limites.Reloj(max_minutos), orden == "gemma2"
    textos = {"es": espanol, "traducidos": traducidos()} if dos else {"es": espanol, "en": es.en_ingles(reparto)}
    nombre, revision = (modelos.GEMMA, modelos.GEMMA_REV) if dos else GEMMA4[orden]
    comun = {"codigo": hash_del_codigo(), "plataforma": desc, "modelo": nombre, "revision": revision, "dtype": "float32" if dos else "bfloat16",
             "entrada": huellas | ({"traducidas": pe.sha256(SALIDA / "traducidas.json")} if dos else {})}

    def hash_(c: cp.Corrida) -> str:
        return hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona}, sort_keys=True).encode()).hexdigest()[:16]

    modelo, tok = modelos.cargar_real() if dos else cargar_gemma4(orden, c4.ce.dispositivo())
    faltan = ce.correr(Lector(modelo, tok, ids_gemma2 if dos else ids_gemma4, textos, reparto), corridas_de(orden), SALIDA, hash_, reloj, desc["gpu"])
    vram = {"vram_pico_lectura_gb": limites.vram_pico_gb()}  # antes de construir las memorias de L2
    if dos:
        ex = cf.Final(modelo, tok, plantilla_de(cfg["plantilla"]), textos["traducidos"], reparto, es.SIN_BUSCADOR, ConfigC.desde_nombre(cfg["c"]).n,
                      filtro_de(ConfigE.desde_json(cfg["e"])), diez=cf.leer_diez(SALIDA / "L2" / "posiciones"))
        faltan += ce.correr(ex, cp._cada(*SISTEMA), SALIDA / "L2", hash_, reloj, desc["gpu"])
    print(f"{orden}: faltan {faltan}; pico de VRAM {limites.vram_pico_gb():.1f} GB", flush=True)
    if faltan:
        return 10
    guardar(orden, comun, versiones, **vram)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["traducir", "buscar", "gemma2", *GEMMA4, "analizar"])
    ap.add_argument("--max-minutos", type=float, default=20.0)
    a = ap.parse_args()
    if a.orden == "analizar":
        import leer_analisis

        return leer_analisis.escribir(SALIDA)
    comprobar_repo()
    if a.orden == "traducir":
        return orden_traducir()
    return orden_buscar() if a.orden == "buscar" else orden_leer(a.orden, a.max_minutos)


if __name__ == "__main__":
    sys.exit(main())
