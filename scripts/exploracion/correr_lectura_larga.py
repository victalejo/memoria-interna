"""¿El límite es el modelo o el tipo de nota? Solo la nota exacta, como texto en el prompt (BITACORA.md, 2026-12-23). Sin memoria interna.

  correr_lectura_larga.py comprobar  comprueba las notas de un solo tema (1 si algo falla); no carga ningún modelo
  correr_lectura_larga.py 2b         Gemma 2 2B it en float32: nota de un tema, y la misma sin su frase original
  correr_lectura_larga.py 9b         Gemma 2 9B it en bfloat16: control, y nota corta, mezcladas y de un tema
  correr_lectura_larga.py analizar   tablas y lecturas, desde los registros (no carga el modelo)

Las notas mezcladas son las del duelo largo. Escribe solo en resultados/exploracion-lectura-larga/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_duelo_largo as cdl  # noqa: E402
import correr_envoltorio as ce  # noqa: E402
import correr_lectura as cl  # noqa: E402
import correr_pares as cp  # noqa: E402
import duelo_largo_datos as dl  # noqa: E402
import pares_examen as pe  # noqa: E402
from correr_pares import Corrida, leer  # noqa: E402
from memoria_interna import brazos, congelar, entorno, limites, modelos, plantillas, reanudacion  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-lectura-larga"
NOTAS = Path(__file__).resolve().parent / "lectura_larga" / "un_tema.txt"
CODIGO = ("correr_lectura_larga.py", "lectura_larga/un_tema.txt", *cdl.CODIGO)
PRUEBAS = "tests/test_exploracion_lectura_larga.py"
SEMILLA, N_TEMA, FRASES, TOKENS, TEMA = 20261224, 60, 10, (175, 225), "tema"
GEMMA_9B, GEMMA_9B_REV = "google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819"
MODELOS = {"2b": (modelos.GEMMA, modelos.GEMMA_REV, torch.float32), "9b": (GEMMA_9B, GEMMA_9B_REV, torch.bfloat16)}
# grupo -> corridas. B: la nota entera. R: la misma sin la frase original
CONTROL_9B = {"200": ("9b/200/R",), "1000": ("9b/1000/R",)}
PLANES = {"2b": {TEMA: ("2b/tema/B", "2b/tema/R")}, "9b": {"corta": ("9b/corta/B",), "200": ("9b/200/B",), "1000": ("9b/1000/B",), TEMA: ("9b/tema/B", "9b/tema/R")}}


def elegidos(preguntas) -> list[str]:
    return sorted(random.Random("20261223:un-tema").sample(sorted(preguntas), N_TEMA))


def leer_notas(ruta: Path = NOTAS) -> dict[str, dict]:
    """par -> frases de cada mitad y sitio de la frase original, el mismo en las dos."""
    out: dict[str, dict] = {}
    for linea in filter(None, ruta.read_text(encoding="utf-8").splitlines()):
        if linea.startswith("@"):
            par = f"lec{linea[1:]}"
            out[par] = {"sitio": random.Random(f"{SEMILLA}:sitio:{par}").randint(0, FRASES)}
        else:
            mitad, texto = linea.split("|")
            out[par][mitad.lower()] = [f.replace("<>", ".") for f in re.split(r"(?<=[.!?])\s+(?=[A-Z])", re.sub(r"\b(Mrs?)\.", r"\1<>", texto.strip()))]
    return out


def nota_de_tema(n: Mapping, mitad: str, clave: str | None) -> str:
    f = n[mitad]
    return " ".join(f if clave is None else [*f[: n["sitio"]], clave, *f[n["sitio"]:]])


def fallos(notas: Mapping, datos: Mapping, preguntas, contar) -> list[str]:
    pares, out = {p["id"]: p for p in datos["pares"]}, []
    if sorted(notas) != elegidos(preguntas):
        out.append("no son los 60 pares sorteados")
    for i, n in notas.items():
        for m in pe.MITADES:
            if len(n[m]) != FRASES:
                out.append(f"{i} {m}: {len(n[m])} frases")
            if c := pe.compartidas(" ".join(n[m]), " ".join(pares[i]["opciones"])):
                out.append(f"{i} {m}: comparte con las opciones {c}")
            if not TOKENS[0] <= (t := contar(nota_de_tema(n, m, pares[i][f"nota_{m}"]))) <= TOKENS[1]:
                out.append(f"{i} {m}: {t} tokens")
    return out


class Lectura(cdl.DueloLargo):
    """Un grupo de notas y sus preguntas. Solo responde B: la nota como texto."""

    def __init__(self, d: cdl.DueloLargo, grupo: str, notas: Mapping) -> None:
        self.__dict__.update(d.__dict__)
        self.grupo, self.notas, self.pares = grupo, notas, {p["id"]: p for p in d.datos["pares"]}

    def items(self, persona: str):
        return tuple(i for i in super().items(persona) if self.grupo != TEMA or i.id_nota in self.notas)

    def texto(self, persona: str, i: str, con_clave: bool) -> str:
        clave = self.originales[persona][i]
        if self.grupo == TEMA:
            mitad = next(m for m in pe.MITADES if self.pares[i][f"nota_{m}"] == clave)
            return nota_de_tema(self.notas[i], mitad, clave if con_clave else None)
        return dl.texto(clave if con_clave else None, self.frases, self.relleno(self.grupo, i, 0))

    def responder(self, tipo: str, persona: str, item, kv: dict) -> dict:
        texto = self.texto(persona, item.id_nota, tipo.endswith("/B"))
        r = cp.registro(Corrida(tipo, persona), item, brazos.responder("B", item, replace(self.base, textos={item.id_nota: texto})))
        return r | {"tokens_nota": len(brazos._ids_nota(self.base.tokenizador, texto)), "sha_nota": hashlib.sha256(texto.encode()).hexdigest()[:16]}


def control_9b(salida: Path) -> dict:
    """El relleno solo es el mismo en las dos mitades: ningún par puede salir correcto."""
    out = {}
    for g, (tipo,) in CONTROL_9B.items():
        a, b = ({r["par"]: r["acierto"] for r in leer(Corrida(tipo, p), salida)} for p in pe.PERSONAS)
        n = sum(a[i] and b[i] for i in a)
        out[g] = {"pares": len(a), "pares_correctos": n, "pasa": set(a) == set(b) and not n}
    return out


def hash_del_codigo() -> str:
    return hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()


def en_gpu(orden: str, max_minutos: float) -> int:
    from memoria_interna.ejecucion import plantilla_de

    cfg = ce.config()
    congelar.verificar_congelado(RAIZ)
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", "scripts/exploracion", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc, versiones = entorno.descripcion(), entorno.versiones()
    if difs := congelar.diferencias_de_maquina(*reanudacion.oficial(RAIZ), desc, versiones):
        raise RuntimeError(f"la máquina no es la oficial: {difs}")
    reparto, huella = cp.cargar_seleccion(cl.SALIDA, cl.huellas_de_entrada())
    datos, _, diez = dl.entradas()
    nombre, revision, dtype = MODELOS[orden]
    modelo, tok = modelos.cargar_real(nombre, revision, dtype)
    notas = leer_notas()
    if f := fallos(notas, datos, reparto["preguntas"], lambda t: len(brazos._ids_nota(tok, t))):
        raise RuntimeError(f"notas de un tema: {f}")
    d = cdl.DueloLargo(modelo, tok, plantilla_de(cfg["plantilla"]), datos, reparto, diez, pe.leer(dl.PLAN), dl.banco())
    comun = {"codigo": hash_del_codigo(), "plataforma": desc, "seleccion": huella, "modelo": nombre, "revision": revision, "dtype": str(dtype), "plantilla": cfg["plantilla"]}

    def hash_(c: Corrida) -> str:
        return hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona}, sort_keys=True).encode()).hexdigest()[:16]

    def correr(plan) -> int:
        return sum(cdl.correr(Lectura(d, g, notas), {g: tipos}, SALIDA, hash_, reloj, desc["gpu"]) for g, tipos in plan.items())

    reloj, control = limites.Reloj(max_minutos), None
    faltan = correr(CONTROL_9B) if orden == "9b" else 0
    if orden == "9b" and not faltan:
        control = control_9b(SALIDA)
        print(json.dumps(control), flush=True)
        if not all(x["pasa"] for x in control.values()):
            return 3
    faltan += correr(PLANES[orden])
    print(f"{orden}: faltan {faltan}; pico de VRAM {limites.vram_pico_gb():.1f} GB", flush=True)
    if faltan:
        return 10
    (SALIDA / f"{orden}.json").write_text(json.dumps(comun | {"versiones": versiones, "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), "hora_utc": limites.ahora_utc(),
                                                              "vram_pico_gb": limites.vram_pico_gb(), "control": control}, indent=1))
    return 0


def comprobar() -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(modelos.GEMMA, revision=modelos.GEMMA_REV)
    datos, reparto, _ = dl.entradas()
    f = fallos(leer_notas(), datos, reparto["preguntas"], lambda t: len(tok(plantillas.nota(t), add_special_tokens=False)["input_ids"]))
    print("\n".join(f) or "notas de un tema: sin fallos")
    return bool(f)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["comprobar", "2b", "9b", "analizar"])
    ap.add_argument("--max-minutos", type=float, default=cdl.MINUTOS)
    a = ap.parse_args()
    if a.orden == "comprobar":
        return comprobar()
    if a.orden == "analizar":
        import lectura_larga_analisis

        return lectura_larga_analisis.escribir(SALIDA)
    return en_gpu(a.orden, a.max_minutos)


if __name__ == "__main__":
    sys.exit(main())
