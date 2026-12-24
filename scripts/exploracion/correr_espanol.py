"""El sistema final en español, sin cambios (BITACORA.md, 2026-12-24). No entrena ni ajusta nada; no lee los 160 pares del examen.

  correr_espanol.py comprobar    reglas de los textos (1 si algo falla)
  correr_espanol.py buscar       las notas que eligen D-final-s0 y qwen3-embedding en los 160 pares del diagnóstico, en español
  correr_espanol.py correr       B, M, P, Q, M-sin y E0-1-justo en los 123 pares; reanudable: 0 = completo, 10 = queda trabajo
  correr_espanol.py analizar     controles, tablas y lecturas, desde los registros (no carga modelos)

La referencia son los mismos pares en inglés, ya guardados. Escribe solo en resultados/exploracion-espanol/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_envoltorio as ce  # noqa: E402
import correr_final as cf  # noqa: E402
import correr_pares as cp  # noqa: E402
import correr_selector as cs  # noqa: E402
import correr_selector4 as c4  # noqa: E402
import espanol_textos as et  # noqa: E402
import pares_examen as pe  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna import congelar, entorno, limites, modelos, reanudacion  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-espanol"
PRUEBAS = "tests/test_exploracion_espanol.py"
CODIGO = ("correr_espanol.py", "espanol_textos.py", *cf.CODIGO)
TIPOS = ("B", "M", "P", "Q", "M-sin", cf.JUSTO)
CORRIDAS = cp._cada(*TIPOS)
GPUS = ("L4", "A100", "RTX PRO 6000")  # la primera que asigne Colab; declarado en BITACORA.md antes de medir
SIN_BUSCADOR = SimpleNamespace(documentos=lambda t: torch.ones(len(t), 1), consulta=lambda t: torch.ones(len(t), 1))  # C no se corre


def cargar() -> tuple[dict, dict, dict]:
    """(textos en español, reparto del inglés, huellas)."""
    _, reparto, huella = cf.CONJUNTOS["ensayo"].cargar()
    return pe.leer(et.CANDIDATAS), reparto, {"seleccion": huella, "textos": pe.sha256(et.CANDIDATAS)}


def en_ingles(reparto: dict) -> dict:
    """El banco original, solo con los 160 pares del reparto."""
    datos, ids = cf.CONJUNTOS["ensayo"].cargar()[0], {s["id"] for s in reparto["pares"]}
    return datos | {"pares": [p for p in datos["pares"] if p["id"] in ids]}


def comprobar_repo() -> None:
    cs.comprobar_repo()
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")


def diferencias_de_maquina(oficial: tuple[dict, dict], desc: dict, versiones: dict) -> list[str]:
    """CUDA, torch y las cinco versiones tienen que ser las oficiales; la GPU, una de las declaradas."""
    plataforma, esperadas = oficial
    gpu = desc.get("gpu") or ""
    admitida = gpu if any(g in gpu for g in GPUS) else " o ".join(GPUS)
    return congelar.diferencias_de_maquina(plataforma | {"gpu": admitida}, esperadas, desc, versiones)


def hash_del_codigo() -> str:
    return hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()


def buscar() -> int:
    datos, reparto, _ = cargar()
    banco, disp, carpeta = cs.Banco(datos, reparto), c4.ce.dispositivo(), SALIDA / "posiciones"

    def con_d():
        cod, preparar = c4.cargar_codificador(c4.cargar_datos(), disp)
        return cf.buscar_d(banco, cod.brazo, preparar, c4.en.carpeta_de_trabajo() / "pesos" / f"{cf.PESOS}.pt", cf.sha_elegido())

    cf.guardar_posiciones(carpeta, cf.PESOS, con_d)
    cf.guardar_posiciones(carpeta, cf.QWEN, lambda: cf.buscar_q(banco, se.QwenEmbedding(disp)))
    return 0


def responder(max_minutos: float) -> int:
    from memoria_interna.bloques import ConfigC, ConfigE
    from memoria_interna.ejecucion import filtro_de, plantilla_de

    cfg, (datos, reparto, huellas) = ce.config(), cargar()
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc, versiones = entorno.descripcion(), entorno.versiones()
    if difs := diferencias_de_maquina(reanudacion.oficial(RAIZ), desc, versiones):
        raise RuntimeError(f"la máquina no es la oficial: {difs}")
    carpeta = SALIDA / "posiciones"
    entrada = {**huellas, "notas": {n: pe.sha256(carpeta / f"{n}.jsonl") for n in (cf.PESOS, cf.QWEN)}}
    comun = {"codigo": hash_del_codigo(), "plataforma": desc, "entrada": entrada, **{k: cfg[k] for k in ("modelo", "revision", "dtype", "plantilla")}}
    modelo, tok = modelos.cargar_real()
    ex = cf.Final(modelo, tok, plantilla_de(cfg["plantilla"]), datos, reparto, SIN_BUSCADOR, ConfigC.desde_nombre(cfg["c"]).n,
                  filtro_de(ConfigE.desde_json(cfg["e"])), diez=cf.leer_diez(carpeta))
    faltan = ce.correr(ex, CORRIDAS, SALIDA, lambda c: hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona}, sort_keys=True).encode()).hexdigest()[:16],
                       limites.Reloj(max_minutos), desc["gpu"])
    print(f"faltan {faltan}; hueco de M {ex.hueco_m}", flush=True)
    if faltan:
        return 10
    (SALIDA / "corrida.json").write_text(json.dumps(comun | {"vm": entorno.id_vm(), "hueco_m": ex.hueco_m, "versiones": versiones,
                                                             "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), "hora_utc": limites.ahora_utc()}, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["comprobar", "buscar", "correr", "analizar"])
    ap.add_argument("--max-minutos", type=float, default=28.0)
    a = ap.parse_args()
    if a.orden == "comprobar":
        datos, reparto, _ = cargar()
        fallos = et.comprobar(datos, en_ingles(reparto))
        print("\n".join(fallos) or f"{len(datos['pares'])} pares y {len(datos['relleno'])} notas de relleno: todo bien")
        return 1 if fallos else 0
    if a.orden == "analizar":
        import espanol_analisis

        return espanol_analisis.escribir(SALIDA)
    comprobar_repo()
    return buscar() if a.orden == "buscar" else responder(a.max_minutos)


if __name__ == "__main__":
    sys.exit(main())
