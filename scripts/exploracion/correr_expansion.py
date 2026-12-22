"""Selector de notas, paso 2, parte A: expansión al guardar, sin entrenar (BITACORA.md, 2026-12-22).

  correr_expansion.py generar    Gemma escribe 12 preguntas por nota (reanudable) y se mide el tiempo por nota nueva
  correr_expansion.py medir      bge-base y qwen3-embedding, con el control contra el paso 1; 3 si falla
  correr_expansion.py analizar   medidas y lecturas, desde los registros; 0 si basta, 1 si no

Escribe solo en resultados/exploracion-selector-2/expansion/.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_selector as cs  # noqa: E402
import expansion as ex  # noqa: E402
import pares_examen as pe  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna import congelar  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-selector-2" / "expansion"
PASO_1 = cs.SALIDA
PRUEBAS = "tests/test_exploracion_expansion.py"
VARIANTES = {"qwen3-embedding": "qwen3-embedding-expansion", "bge-base": "bge-base-expansion"}
LOTE, N_TIEMPO = 12, 8
DISTINTAS_MAX = 3  # de 320: margen para el redondeo de la GPU al repetir el paso 1


def leer_generadas(ruta: Path) -> dict[int, dict]:
    return {r["nota"]: r for r in map(json.loads, ruta.read_text().splitlines())} if ruta.exists() else {}


def generar(textos, escribe, ruta: Path, lote: int = LOTE) -> dict[int, dict]:
    """`escribe(notas)` devuelve un texto por nota. Los lotes son siempre los mismos: al reanudar solo se repiten los que faltan."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    hechas = leer_generadas(ruta)
    orden = sorted(range(len(textos)), key=lambda i: (len(textos[i]), i))
    with ruta.open("a") as f:
        for k in range(0, len(orden), lote):
            idx = orden[k : k + lote]
            if all(i in hechas for i in idx):
                continue
            t = time.perf_counter()
            salidas = escribe([textos[i] for i in idx])
            seg = time.perf_counter() - t
            for i, s in zip(idx, salidas):
                hechas[i] = {"nota": i, "texto": textos[i], "preguntas": ex.leer_preguntas(s), "salida": s}
                f.write(json.dumps(hechas[i], ensure_ascii=False) + "\n")
            f.flush()
            print(f"{len(hechas)}/{len(textos)} notas, lote en {seg:.1f} s", flush=True)
    return hechas


def aplanar(generadas: dict[int, dict]) -> tuple[list[str], list[int]]:
    pares = [(q, i) for i in sorted(generadas) for q in generadas[i]["preguntas"]]
    return [q for q, _ in pares], [i for _, i in pares]


def control_del_paso_1(regs: list[dict], ruta: Path) -> dict:
    """El mismo buscador sin expansión tiene que dar los puestos ya guardados."""
    antes = {(r["persona"], r["par"]): r["puesto"] for r in map(json.loads, ruta.read_text().splitlines())}
    ahora = {(r["persona"], r["par"]): r["puesto"] for r in regs}
    distintas = sorted(k for k in antes if antes[k] != ahora.get(k))
    return {"preguntas": len(antes), "distintas": distintas, "pasa": set(antes) == set(ahora) and len(distintas) <= DISTINTAS_MAX}


def medir(banco, nombre: str, cod, generadas: dict[int, dict], seg_generar: float, salida: Path = SALIDA, paso_1: Path = PASO_1) -> dict:
    if set(generadas) != set(range(len(banco.textos))) or any(generadas[i]["texto"] != t for i, t in enumerate(banco.textos)):
        raise ValueError("las preguntas generadas no son de estas notas")
    planas, de = aplanar(generadas)
    q, notas, g = cod.consulta(banco.preguntas), cod.documentos(banco.textos), cod.consulta(planas)
    control = control_del_paso_1(banco.de_matriz(se.cosenos(q, notas)), paso_1 / "posiciones" / f"{nombre}.jsonl")
    print(nombre, json.dumps(control), flush=True)
    if not control["pasa"]:
        return control
    cols = banco.columnas(pe.PERSONAS[0])
    sitio = {c: k for k, c in enumerate(cols)}
    suyas = [k for k, i in enumerate(de) if i in sitio]
    memoria, extra, de_m = notas[cols], g[suyas], [sitio[de[k]] for k in suyas]
    una = [generadas[i] for i in range(cs.N_TIEMPO)]
    codificar = cs.mediana(lambda r: (cod.documentos([r["texto"]]), cod.consulta(r["preguntas"]) if r["preguntas"] else None), una)
    cs.guardar(VARIANTES[nombre], banco.de_matriz(ex.puntajes(q, notas, g, de)),
               {"seg_por_pregunta": cs.mediana(lambda p: ex.puntajes(cod.consulta([p]), memoria, extra, de_m).topk(10), banco.preguntas[: cs.N_TIEMPO]),
                "seg_por_nota_nueva": seg_generar + codificar, "seg_generar": seg_generar, "seg_codificar": codificar}, salida)
    return control


def dispositivo() -> str:
    return "cuda" if se.torch.cuda.is_available() else "mps" if se.torch.backends.mps.is_available() else "cpu"


def maquina() -> str:
    return se.torch.cuda.get_device_name(0) if se.torch.cuda.is_available() else f"{platform.machine()} ({dispositivo()})"


def comprobar_repo() -> None:
    cs.comprobar_repo()
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["generar", "medir", "analizar"])
    orden = ap.parse_args().orden
    if orden == "analizar":
        import expansion_analisis

        return expansion_analisis.escribir(cs.cargar_banco(), SALIDA, PASO_1)
    comprobar_repo()
    banco, ruta = cs.cargar_banco(), SALIDA / "preguntas_generadas.jsonl"
    disp = dispositivo()
    if orden == "generar":
        modelo, tok = se.cargar_gemma(disp)
        hechas = generar(banco.textos, lambda notas: ex.generar(modelo, tok, notas), ruta)
        muestra = banco.textos[:: len(banco.textos) // N_TIEMPO][:N_TIEMPO]
        ns = [len(r["preguntas"]) for r in hechas.values()]
        resumen = {"maquina": maquina(), "notas": len(ns), "preguntas": sum(ns), "notas_con_menos_de_12": sum(n < ex.N_PREGUNTAS for n in ns), "minimo": min(ns),
                   "seg_por_nota_de_una_en_una": cs.mediana(lambda t: ex.generar(modelo, tok, [t]), muestra)}
        (SALIDA / "generacion.json").write_text(json.dumps(resumen, indent=1))
        print(json.dumps(resumen))
        return 0
    seg = json.loads((SALIDA / "generacion.json").read_text())["seg_por_nota_de_una_en_una"]
    controles = {n: medir(banco, n, c(), leer_generadas(ruta), seg) for n, c in (("bge-base", lambda: se.Bge(False)), ("qwen3-embedding", lambda: se.QwenEmbedding(disp)))}
    (SALIDA / "control.json").write_text(json.dumps(controles, indent=1))
    return 0 if all(c["pasa"] for c in controles.values()) else 3


if __name__ == "__main__":
    sys.exit(main())
