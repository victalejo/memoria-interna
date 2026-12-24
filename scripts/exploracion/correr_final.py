"""Examen final: los 160 pares, una sola vez, con el sistema elegido en el paso 4 (BITACORA.md, 2026-12-24). No entrena ni ajusta nada.

  correr_final.py modelos              Gemma, qwen3-embedding y bge-base, en su revisión y con su SHA-256; 3 si algo falta o es otro
  correr_final.py buscar ensayo        las notas que eligen D-final-s0 y qwen3-embedding en los pares del diagnóstico
  correr_final.py correr ensayo        las ocho corridas en los 123 pares del diagnóstico; 3 si no repiten lo guardado
  correr_final.py buscar examen        deja ABIERTO.json y elige las notas de los 160 pares
  correr_final.py correr examen        las ocho corridas del examen; reanudable: 0 = completo, 10 = queda trabajo
  correr_final.py analizar             validez, tablas y lecturas, desde los registros (no carga modelos)

El examen no se abre si el ensayo no pasó en esta misma VM con este mismo código. Escribe solo en resultados/exploracion-examen-final/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_duelo as cd  # noqa: E402
import correr_envoltorio as ce  # noqa: E402
import correr_lectura as cl  # noqa: E402
import correr_pares as cp  # noqa: E402
import correr_selector as cs  # noqa: E402
import correr_selector4 as c4  # noqa: E402
import lectura_preguntas as lp  # noqa: E402
import pares_examen as pe  # noqa: E402
import selectores as se  # noqa: E402
from correr_pares import Corrida, leer  # noqa: E402
from memoria_interna import congelar, entorno, limites, modelos, reanudacion  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-examen-final"
PRUEBAS = "tests/test_exploracion_final.py"
CODIGO = ("correr_final.py", "correr_selector4.py", "correr_selector.py", "correr_cruzada.py", "brazos_selector.py", "selectores.py", *cd.CODIGO)
PESOS, QWEN, K = "D-final-s0", "qwen3-embedding", 2
JUSTO = cd.JUSTO
TIPOS = ("B", "C", "E", "M", "P", "Q", "M-sin", JUSTO)
CORRIDAS = cp._cada(*TIPOS)
IGUAL_MIN = 0.99
RESPUESTAS_4 = c4.SALIDA / "respuesta"
GUARDADAS = {"B": (RESPUESTAS_4, "B"), "C": (cl.SALIDA, "C"), "E": (cl.SALIDA, "E-200"), "M": (RESPUESTAS_4, "E0-2"), "P": (RESPUESTAS_4, "P-2"), JUSTO: (RESPUESTAS_4, JUSTO)}
POSICIONES = {PESOS: c4.SALIDA / "diagnostico" / "posiciones", QWEN: cs.SALIDA / "posiciones"}
ARCHIVOS = {  # (modelo, revisión, dónde): archivo de pesos -> SHA-256
    (modelos.GEMMA, modelos.GEMMA_REV, None): {
        "model-00001-of-00002.safetensors": "532d792c9178805064170a3ec485b7dedbfccc6fd297b92c31a6091b6c7e41bf",
        "model-00002-of-00002.safetensors": "6d6d9ce84db398fb6e0191f91542e5da0a73da2cb695e172a24edc2146dc8d20"},
    (*modelos.BGE["base"], None): {"model.safetensors": "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7"},
    (*se.QWEN, se.CACHE): {"model.safetensors": "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"},
}


@dataclass(frozen=True)
class Conjunto:
    """El ensayo y el examen solo se diferencian en esto."""

    nombre: str
    candidatas: Path
    seleccion: Path
    huellas: object

    @property
    def salida(self) -> Path:
        return SALIDA / "ensayo" if self.nombre == "ensayo" else SALIDA

    def cargar(self) -> tuple[dict, dict, str]:
        """(datos, reparto, huella de la selección). En el ensayo solo se pregunta por los 123 pares; en el examen, por todos."""
        reparto, huella = cp.cargar_seleccion(self.seleccion, self.huellas())
        return pe.leer(self.candidatas), {"preguntas": [s["id"] for s in reparto["pares"]]} | reparto, huella


CONJUNTOS = {"ensayo": Conjunto("ensayo", lp.CANDIDATAS, cl.SALIDA, cl.huellas_de_entrada), "examen": Conjunto("examen", pe.CANDIDATAS, cp.SALIDA, cp.huellas_de_entrada)}


class Final(cp.Examen):
    """B, C y E salen de la clase del examen congelado, sin cambios. Lo nuevo son M, P, Q, M-sin y el control de una nota."""

    def __init__(self, *args, diez: Mapping[str, Mapping[tuple[str, str], Sequence[str]]]) -> None:
        super().__init__(*args)
        self.diez, self.preguntas = diez, frozenset(self.reparto["preguntas"])
        largos = {p: {n.id: n.fin - n.inicio for n in r.almacen.notas} for p, r in self.recs.items()}
        self.hueco_m = max(largos[p][n] for p in pe.PERSONAS for i in self.preguntas for n in diez[PESOS][p, i][:3])  # la regla del duelo

    def items(self, c: Corrida):
        return tuple(i for i in super().items(c) if i.id_nota in self.preguntas)

    def notas(self, c: Corrida, item) -> list[str]:
        if c.tipo == JUSTO:
            return [item.id_nota]
        diez = self.diez[QWEN if c.tipo == "Q" else PESOS][c.persona, item.id_nota]
        if c.tipo == "M-sin":  # cada nota se puntúa sola: quitar la exacta antes de buscar no mueve el orden de las demás
            diez = [n for n in diez if n != item.id_nota]
        return list(diez[:K])

    def recursos(self, c: Corrida, item):
        if c.tipo in ("A", "B", "C", "E", "E-sin"):
            return super().recursos(c, item)
        if c.tipo not in TIPOS:
            raise ValueError(f"corrida desconocida: {c.tipo!r}")
        rec, notas = self.recs[c.persona], self.notas(c, item)
        extra = {"notas": notas, "trae_la_nota": item.id_nota in notas}
        if c.tipo in ("P", "Q"):  # la plantilla de C pone la primera junto a la pregunta: al revés, el texto va de la más a la menos puntuada
            return "C", replace(rec, consulta=lambda textos: textos, buscador=SimpleNamespace(buscar=lambda _v, _n: tuple(reversed(notas)))), extra
        al = cd.elegir(rec.almacen, notas, self.hueco_m)
        if c.tipo == JUSTO:
            al = replace(al, hueco=al.total_tokens())
        return "E0", replace(rec, almacen=al), extra | {"tokens_memoria": al.total_tokens(), "hueco": al.hueco}


# --- búsqueda ---


def guardar_posiciones(carpeta: Path, nombre: str, calcular) -> None:
    """Lo ya medido no se repite. El archivo aparece entero o no aparece."""
    ruta = carpeta / f"{nombre}.jsonl"
    if ruta.exists():
        return
    carpeta.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in calcular()))
    tmp.rename(ruta)
    print(f"{nombre}: notas elegidas", flush=True)


def buscar_d(banco: cs.Banco, brazo, preparar, pesos: Path, sha: str) -> list[dict]:
    if pe.sha256(pesos) != sha:
        raise RuntimeError(f"{pesos.name}: el SHA-256 no es el de la elección")
    brazo.modo(False)
    c4.bs.cargar(brazo, torch.load(pesos, weights_only=True))
    q, n = c4.cc.codificar_nuevos(brazo, preparar, banco.preguntas, banco.textos)
    return banco.de_matriz((q @ n.T).cpu())


def buscar_q(banco: cs.Banco, qwen) -> list[dict]:
    return banco.de_vectores(qwen.consulta(banco.preguntas), qwen.documentos(banco.textos))


def leer_diez(carpeta: Path) -> dict:
    return {n: cd.notas_elegidas(carpeta / f"{n}.jsonl") for n in (PESOS, QWEN)}


# --- ensayo y apertura ---


def comparar_ensayo(salida: Path, guardadas: Mapping = GUARDADAS, posiciones: Mapping = POSICIONES) -> dict:
    """Las opciones elegidas contra las guardadas, y las 2 primeras notas de los dos selectores contra las guardadas."""
    out = {}
    for t, (carpeta, tipo) in guardadas.items():
        a, b = ([r for p in pe.PERSONAS for r in leer(Corrida(x, p), s)] for x, s in ((t, salida), (tipo, carpeta)))
        r = cl.control_justo(a, b)
        out[t] = {"preguntas": r["preguntas"], "iguales": r["preguntas"] - len(r["distintas"]), "pasa": r["misma_opcion"] >= IGUAL_MIN}
    for n, carpeta in posiciones.items():
        a, b = (cd.notas_elegidas(s / f"{n}.jsonl") for s in (salida / "posiciones", carpeta))
        if set(a) != set(b):
            raise ValueError(f"{n}: no son las mismas preguntas")
        iguales = sum(list(a[k][:K]) == list(b[k][:K]) for k in a)
        out[f"notas de {n}"] = {"preguntas": len(a), "iguales": iguales, "pasa": iguales >= IGUAL_MIN * len(a)}
    return out


def exigir_ensayo(salida: Path, codigo: str, vm: str | None) -> None:
    ruta = salida / "ensayo" / "ensayo.json"
    r = json.loads(ruta.read_text()) if ruta.exists() else {}
    if r.get("pasa") is not True or r.get("codigo") != codigo or r.get("vm") != vm:
        raise RuntimeError("el ensayo no ha pasado con este código en esta VM: no se abre el examen")


def abrir(salida: Path, sello: Mapping) -> bool:
    """La marca se deja antes de medir nada. True si ya estaba y se reanuda; falla si la dejó otro código u otra entrada."""
    ruta = salida / "ABIERTO.json"
    if ruta.exists():
        antes = json.loads(ruta.read_text())
        if any(antes.get(k) != v for k, v in sello.items()):
            raise RuntimeError("el examen ya se abrió con otro código u otra entrada: no se repite")
        return True
    if any((salida / t).exists() for t in (*TIPOS, "posiciones")):
        raise RuntimeError("hay registros del examen sin ABIERTO.json")
    ruta.write_text(json.dumps({**sello, "hora_utc": limites.ahora_utc(), "vm": entorno.id_vm()}, indent=1))
    return False


# --- guardas y contexto real ---


def comprobar_repo() -> None:
    cs.comprobar_repo()
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")


def hash_del_codigo() -> str:
    return hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()


def hash_de_corrida(cfg: dict, desc: dict, entrada: dict):
    comun = {"codigo": hash_del_codigo(), "plataforma": desc, "entrada": entrada, **{k: cfg[k] for k in ("modelo", "revision", "dtype", "plantilla", "c", "e")}}
    return lambda c: hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona}, sort_keys=True).encode()).hexdigest()[:16]


def comprobar_modelos() -> dict:
    from huggingface_hub import try_to_load_from_cache

    out = {}
    for (nombre, revision, cache), archivos in ARCHIVOS.items():
        for f, sha in archivos.items():
            ruta = try_to_load_from_cache(nombre, f, revision=revision, cache_dir=cache)
            out[f"{nombre}@{revision[:8]}/{f}"] = "falta" if not isinstance(ruta, str) else "bien" if pe.sha256(Path(ruta)) == sha else "es otro"
    return out


def sha_elegido() -> str:
    x = json.loads((c4.SALIDA / "eleccion.json").read_text())
    if x["palabras"] or PESOS not in x["sha256_pesos"]:
        raise RuntimeError("la elección del paso 4 no es la declarada")
    return x["sha256_pesos"][PESOS]


def buscar(cj: Conjunto) -> int:
    datos, reparto, huella = cj.cargar()
    if cj.nombre == "examen":
        exigir_ensayo(SALIDA, hash_del_codigo(), entorno.id_vm())
        abrir(SALIDA, {"codigo": hash_del_codigo(), "seleccion": huella, "pesos": sha_elegido()})
    banco, disp, carpeta = cs.Banco(datos, reparto), c4.ce.dispositivo(), cj.salida / "posiciones"

    def con_d():
        cod, preparar = c4.cargar_codificador(c4.cargar_datos(), disp)
        return buscar_d(banco, cod.brazo, preparar, c4.en.carpeta_de_trabajo() / "pesos" / f"{PESOS}.pt", sha_elegido())

    guardar_posiciones(carpeta, PESOS, con_d)
    guardar_posiciones(carpeta, QWEN, lambda: buscar_q(banco, se.QwenEmbedding(disp)))
    return 0


def responder(cj: Conjunto, max_minutos: float) -> int:
    from memoria_interna.bloques import ConfigC, ConfigE
    from memoria_interna.ejecucion import Ejecutor, filtro_de, plantilla_de

    cfg, (datos, reparto, huella) = ce.config(), cj.cargar()
    if cj.nombre == "examen":
        exigir_ensayo(SALIDA, hash_del_codigo(), entorno.id_vm())
        if not (SALIDA / "ABIERTO.json").exists():
            raise RuntimeError("falta ABIERTO.json: primero se buscan las notas")
        abrir(SALIDA, {"codigo": hash_del_codigo(), "seleccion": huella, "pesos": sha_elegido()})
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc, versiones = entorno.descripcion(), entorno.versiones()
    if difs := congelar.diferencias_de_maquina(*reanudacion.oficial(RAIZ), desc, versiones):
        raise RuntimeError(f"la máquina no es la oficial: {difs}")
    carpeta = cj.salida / "posiciones"
    entrada = {"seleccion": huella, "notas": {n: pe.sha256(carpeta / f"{n}.jsonl") for n in (PESOS, QWEN)}}
    modelo, tok = modelos.cargar_real()
    c = ConfigC.desde_nombre(cfg["c"])
    ex = Final(modelo, tok, plantilla_de(cfg["plantilla"]), datos, reparto, Ejecutor(modelo, tok, RAIZ).codificador(c), c.n, filtro_de(ConfigE.desde_json(cfg["e"])), diez=leer_diez(carpeta))
    faltan = ce.correr(ex, CORRIDAS, cj.salida, hash_de_corrida(cfg, desc, entrada), limites.Reloj(max_minutos), desc["gpu"])
    print(f"{cj.nombre}: faltan {faltan}; hueco de E {ex.hueco} y de M {ex.hueco_m}", flush=True)
    if faltan:
        return 10
    comun = {"codigo": hash_del_codigo(), "vm": entorno.id_vm(), "hueco_e": ex.hueco, "hueco_m": ex.hueco_m, **entrada, "plataforma": desc, "versiones": versiones,
             "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), "hora_utc": limites.ahora_utc()}
    if cj.nombre == "examen":
        (SALIDA / "corrida.json").write_text(json.dumps(comun, indent=1))
        return 0
    r = comparar_ensayo(cj.salida)
    pasa = all(x["pasa"] for x in r.values())
    (cj.salida / "ensayo.json").write_text(json.dumps({"pasa": pasa, "comparacion": r, **comun}, indent=1, ensure_ascii=False))
    print(json.dumps({"pasa": pasa} | {k: f"{x['iguales']} de {x['preguntas']}" for k, x in r.items()}, ensure_ascii=False), flush=True)
    return 0 if pasa else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["modelos", "buscar", "correr", "analizar"])
    ap.add_argument("conjunto", nargs="?", choices=list(CONJUNTOS))
    ap.add_argument("--max-minutos", type=float, default=28.0)
    a = ap.parse_args()
    if a.orden == "analizar":
        import final_analisis

        return final_analisis.escribir(SALIDA)
    if a.orden == "modelos":
        r = comprobar_modelos()
        print(json.dumps(r, indent=1), flush=True)
        return 0 if set(r.values()) == {"bien"} else 3
    if a.conjunto is None:
        ap.error("falta el conjunto: ensayo o examen")
    comprobar_repo()
    cj = CONJUNTOS[a.conjunto]
    return buscar(cj) if a.orden == "buscar" else responder(cj, a.max_minutos)


if __name__ == "__main__":
    sys.exit(main())
