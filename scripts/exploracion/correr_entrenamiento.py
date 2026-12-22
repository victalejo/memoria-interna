"""Selector de notas, paso 2, parte B: entrena la pieza y la mide (BITACORA.md, 2026-12-22).

  correr_entrenamiento.py preparar      vectores por token de los datos nuevos, y negativos con el juez (Gemma)
  correr_entrenamiento.py entrenar      los 27 entrenamientos (reanudable)
  correr_entrenamiento.py elegir        escribe eleccion.json solo con la validación; hay que confirmarlo en git antes de seguir
  correr_entrenamiento.py diagnostico   la pasada ÚNICA sobre los pares del diagnóstico; 3 si falla el control
  correr_entrenamiento.py analizar      tablas y lecturas, desde los registros

Los registros van a resultados/exploracion-selector-2/entrenamiento/. Los vectores y los pesos, a la carpeta de SELECTOR_TRABAJO, fuera del repo.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_expansion as ce  # noqa: E402
import correr_selector as cs  # noqa: E402
import entrenamiento_datos as ed  # noqa: E402
import pares_examen as pe  # noqa: E402
import pieza_selector as ps  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna import congelar, limites  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-selector-2" / "entrenamiento"
PRUEBAS = ("tests/test_exploracion_entrenamiento.py", "tests/test_exploracion_entrenamiento_corrida.py")
SEMILLAS, TAMANOS = (0, 1, 2), (125, 250, 500)
AJUSTES = {"epocas": 100, "tam": 32, "tasa": 1e-3, "decaimiento": 0.01, "paciencia": 10}
CANDIDATAS, TOPE_DESCARTES, DIFICILES = 50, 10, 8
MEMORIAS = ("memoria-1", "memoria-2")
REFERENCIA = "qwen"  # las capas de Gemma se llaman c12, c15, c18 y c21


def carpeta_de_trabajo() -> Path:
    ruta = Path(os.environ["SELECTOR_TRABAJO"]).resolve()
    if ruta.is_relative_to(RAIZ):
        raise RuntimeError("SELECTOR_TRABAJO tiene que estar fuera del repo")
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta


# --- vectores ---


def secuencias_gemma(tok, textos: Sequence[str]) -> list[list[int]]:
    return [[tok.bos_token_id, *se._ids(tok, t)] for t in textos]


def tokens_gemma(modelo, tok, textos: Sequence[str], capas: Sequence[int] = ps.CAPAS) -> dict[str, ps.Tokens]:
    out = {f"c{c:02d}": t for c, t in ps.tokens_de(modelo.model, secuencias_gemma(tok, textos), capas, 1).items()}
    return finitos(out)


def tokens_qwen(qwen, textos: Sequence[str], es_pregunta: bool) -> dict[str, ps.Tokens]:
    pre = f"Instruct: {se.INSTRUCCION}\nQuery:" if es_pregunta else ""
    return finitos({REFERENCIA: ps.tokens_de(qwen.modelo, [list(qwen.tok(pre + t)["input_ids"]) for t in textos], None, 0)[-1]})


def finitos(x: dict[str, ps.Tokens]) -> dict[str, ps.Tokens]:
    if not all(torch.isfinite(t.h).all() for t in x.values()):
        raise RuntimeError("hay vectores que no caben en float16")
    return x


# --- datos ---


class Datos:
    """Preguntas y notas nuevas, con sus posiciones. Una nota se llama «pregunta/x», «pregunta/y» o «ajena-NNN»."""

    def __init__(self, datos: Mapping, memorias: Mapping, tamanos: Sequence[int] = TAMANOS) -> None:
        self.pares = {p["id"]: p for p in datos["pares"]}
        self.ids_q = list(self.pares)
        self.preguntas = [p["pregunta"] for p in datos["pares"]]
        self.notas = {f"{p['id']}/{m}": p[f"nota_{m}"] for p in datos["pares"] for m in pe.MITADES} | {r["id"]: r["nota"] for r in datos["relleno"]}
        self.ids_n = list(self.notas)
        self.sitio_q, self.sitio_n = ({i: k for k, i in enumerate(x)} for x in (self.ids_q, self.ids_n))
        self.notas_de = {i: [f"{i}/{m}" for m in pe.MITADES] for i in self.ids_q}
        self.de = {n: q for q, ns in self.notas_de.items() for n in ns}
        self.train = [i for i, p in self.pares.items() if p["parte"] == "entrenamiento"]
        self.val = [i for i, p in self.pares.items() if p["parte"] == "validacion"]
        self.notas_train = [n for i in self.train for n in self.notas_de[i]]
        self.memorias = {m: [f"{i}/{memorias[m][i]}" if i in memorias[m] else i for i in memorias["orden"]] for m in MEMORIAS}
        self.suya = {m: {i: f"{i}/{memorias[m][i]}" for i in self.val} for m in MEMORIAS}
        self.subconjuntos = ed.subconjuntos(datos, tamanos)

    def filas(self, ids: Sequence[str]) -> list[int]:
        return [self.sitio_q[i] for i in ids]

    def columnas(self, ids: Sequence[str]) -> list[int]:
        return [self.sitio_n[n] for n in ids]


def puestos(s: torch.Tensor, propias: Sequence[int]) -> list[int]:
    """Por fila, el puesto de su columna propia. Los empates cuentan en contra."""
    if not torch.isfinite(s).all():
        raise ValueError("hay puntajes no numéricos")
    return (s >= s[torch.arange(len(s)), torch.as_tensor(propias)][:, None]).sum(1).tolist()


def puestos_validacion(d: Datos, s: torch.Tensor, otro: torch.Tensor | None = None) -> dict[str, dict[str, int]]:
    """`s`: [preguntas de validación, todas las notas]. Con `otro`, la suma normalizada dentro de cada memoria."""
    out = {}
    for m, notas in d.memorias.items():
        cols = d.columnas(notas)
        x = s[:, cols] if otro is None else ps.suma_normalizada(s[:, cols], otro[:, cols])
        out[m] = dict(zip(d.val, puestos(x, [notas.index(d.suya[m][i]) for i in d.val])))
    return out


def puestos_entrenamiento(d: Datos, ids: Sequence[str], s: torch.Tensor) -> dict[str, list[int]]:
    """`s`: [ids, todas las notas]. Cada correcta, entre las notas de entrenamiento, sin contar la otra correcta."""
    s, cols = s[:, d.columnas(d.notas_train)], {n: k for k, n in enumerate(d.notas_train)}
    out: dict[str, list[int]] = {i: [] for i in ids}
    for m, otra in ((0, 1), (1, 0)):
        x = s.clone()
        x[torch.arange(len(ids)), torch.tensor([cols[d.notas_de[i][otra]] for i in ids])] = -1e9
        for i, r in zip(ids, puestos(x, [cols[d.notas_de[i][m]] for i in ids])):
            out[i].append(r)
    return out


def mrr(x: Mapping[str, Mapping[str, int]]) -> float:
    return float(np.mean([1 / r for y in x.values() for r in y.values()]))


# --- negativos ---


def negativos(d: Datos, base: torch.Tensor, juzgar: Callable[[str, list[str]], list[float]], tope: int = TOPE_DESCARTES, candidatas: int = CANDIDATAS, k: int = DIFICILES) -> dict:
    """Por tamaño de la curva: negativos difíciles y descartadas de cada pregunta. `base`: [preguntas, notas], qwen3-embedding sin entrenar.

    `juzgar(pregunta, notas)` da el puntaje del juez; cada par se juzga una vez.
    """
    vistos: dict[str, dict[str, float]] = {i: {} for i in d.train}
    out = {}
    for n, ids in d.subconjuntos.items():
        notas = [x for i in ids for x in d.notas_de[i]]
        dificiles, descartadas, llegaban = {}, {}, {}
        for i in ids:
            fila = base[d.sitio_q[i]]
            orden = sorted((x for x in notas if d.de[x] != i), key=lambda x: (-fila[d.sitio_n[x]].item(), x))[:candidatas]
            faltan = [x for x in (*d.notas_de[i], *orden) if x not in vistos[i]]
            if faltan:
                vistos[i] |= dict(zip(faltan, juzgar(d.pares[i]["pregunta"], [d.notas[x] for x in faltan])))
            fuera, llegaban[i] = ps.descartar({x: vistos[i][x] for x in orden}, min(vistos[i][x] for x in d.notas_de[i]), tope)
            descartadas[i] = sorted(fuera)
            dificiles[i] = ps.negativos_dificiles({i: {x: fila[d.sitio_n[x]].item() for x in orden}}, d.de, {i: fuera}, k)[i]
        cuantas = [len(descartadas[i]) for i in ids]
        resumen = {"preguntas": len(ids), "descartadas_mediana": float(np.median(cuantas)), "descartadas_p90": float(np.percentile(cuantas, 90)),
                   "actua_el_tope": sum(x > tope for x in llegaban.values()), "llegaban_mediana": float(np.median(list(llegaban.values()))),
                   "llegaban_p90": float(np.percentile(list(llegaban.values()), 90)), "sin_descartes": cuantas.count(0)}
        out[str(n)] = {"resumen": resumen, "dificiles": dificiles, "descartadas": descartadas, "llegaban": llegaban}
    return out | {"juez": vistos}


# --- entrenamientos ---


def nombre_de(base: str, n: int, semilla: int) -> str:
    return f"{base}-n{n}-s{semilla}"


def entrenar_uno(d: Datos, q: ps.Tokens, n: ps.Tokens, base: torch.Tensor, neg: Mapping, tam: int, semilla: int, disp: str, ajustes: Mapping = AJUSTES, salida_dim: int = ps.DIM) -> tuple[ps.Pieza, dict]:
    """Un entrenamiento y todo lo que se guarda de él. `base`: qwen3-embedding sin entrenar, [preguntas, notas]."""
    ids, todas = d.subconjuntos[tam], n.a(disp)
    notas = [x for i in ids for x in d.notas_de[i]]
    val_q = q[torch.tensor(d.filas(d.val))].a(disp)

    def validar(pieza) -> float:
        return mrr(puestos_validacion(d, pieza(val_q, todas).cpu()))

    t = time.perf_counter()
    x = neg[str(tam)]
    pieza, historia, perdidas = ps.entrenar(q[torch.tensor(d.filas(ids))], n[torch.tensor(d.columnas(notas))], ids, notas, d.notas_de, x["dificiles"], x["descartadas"], validar,
                                            semilla=semilla, dispositivo=disp, salida=salida_dim, **ajustes)
    seg = time.perf_counter() - t
    with torch.no_grad():
        val, tr = pieza(val_q, todas).cpu(), pieza(q[torch.tensor(d.filas(ids))].a(disp), todas).cpu()
    return pieza, {"preguntas": tam, "semilla": semilla, "segundos": round(seg, 1), "epoca": int(np.argmax(historia)), "perdida": perdidas, "mrr_validacion": historia,
                   "puestos_validacion": puestos_validacion(d, val), "puestos_validacion_suma": puestos_validacion(d, val, base[d.filas(d.val)]),
                   "puestos_entrenamiento": puestos_entrenamiento(d, ids, tr)}


def leer_registros(salida: Path) -> dict[str, dict]:
    return {r.stem: json.loads(r.read_text()) for r in sorted((salida / "entrenamientos").glob("*.json"))}


def elegir_capa(regs: Mapping[str, Mapping], capas: Sequence[str], n: int, semillas: Sequence[int] = SEMILLAS) -> tuple[str, dict]:
    """Más preguntas de validación entre las 3 primeras, sumando semillas; después, el promedio de 1/puesto; después, la capa más baja."""
    tabla = {}
    for c in capas:
        xs = [regs[nombre_de(c, n, s)]["puestos_validacion"] for s in semillas]
        planos = [r for x in xs for y in x.values() for r in y.values()]
        tabla[c] = {"entre_3": sum(r <= 3 for r in planos), "de": len(planos), "mrr": float(np.mean([mrr(x) for x in xs]))}
    return max(sorted(capas), key=lambda c: (tabla[c]["entre_3"], tabla[c]["mrr"])), tabla  # max se queda con la primera: la más baja


def entrenar_todo(d: Datos, vq: Mapping, vn: Mapping, base: torch.Tensor, neg: Mapping, salida: Path, trabajo: Path, disp: str, semillas: Sequence[int] = SEMILLAS, **kw) -> int:
    (salida / "entrenamientos").mkdir(parents=True, exist_ok=True)
    (trabajo / "pesos").mkdir(parents=True, exist_ok=True)

    def hacer(b: str, n: int) -> None:
        for s in semillas:
            nombre = nombre_de(b, n, s)
            ruta, pesos = salida / "entrenamientos" / f"{nombre}.json", trabajo / "pesos" / f"{nombre}.pt"
            if ruta.exists():
                continue
            pieza, r = entrenar_uno(d, vq[b], vn[b], base, neg, n, s, disp, **kw)
            torch.save({k: v.cpu() for k, v in pieza.state_dict().items()}, pesos)
            ruta.write_text(json.dumps({"base": b, **r, "sha256_pesos": pe.sha256(pesos)}))
            print(f"{nombre}: época {r['epoca']} de {len(r['perdida'])}, 1/puesto {max(r['mrr_validacion']):.3f}, {r['segundos']} s", flush=True)

    capas, mayor = [b for b in vq if b != REFERENCIA], max(d.subconjuntos)
    for b in (*capas, REFERENCIA):
        hacer(b, mayor)
    capa, tabla = elegir_capa(leer_registros(salida), capas, mayor, semillas)
    print("capa", capa, json.dumps(tabla), flush=True)
    for n in d.subconjuntos:
        for b in (capa, REFERENCIA):
            hacer(b, n)
    return len(leer_registros(salida))


# --- elección y pasada única ---


def escribir_eleccion(salida: Path, capas: Sequence[str], tamanos: Sequence[int] = TAMANOS, semillas: Sequence[int] = SEMILLAS) -> dict:
    regs = leer_registros(salida)
    capa, tabla = elegir_capa(regs, capas, max(tamanos), semillas)
    previstos = {nombre_de(b, max(tamanos), s) for b in (*capas, REFERENCIA) for s in semillas} | {nombre_de(b, n, s) for b in (capa, REFERENCIA) for n in tamanos for s in semillas}
    if set(regs) != previstos:
        raise RuntimeError(f"faltan o sobran entrenamientos: {sorted(set(regs) ^ previstos)}")
    if (salida / "diagnostico").exists():
        raise RuntimeError("el diagnóstico ya se abrió: la elección no se toca")
    finales = [nombre_de(b, max(tamanos), s) for b in (capa, REFERENCIA) for s in semillas]
    x = {"capa": capa, "preguntas": max(tamanos), "semillas": list(semillas), "epocas": {n: regs[n]["epoca"] for n in finales},
         "sha256_pesos": {n: regs[n]["sha256_pesos"] for n in finales}, "por_capa": tabla, "criterio": "solo la validación nueva: entre las 3 primeras, 1/puesto, capa más baja"}
    (salida / "eleccion.json").write_text(json.dumps(x, indent=1, ensure_ascii=False) + "\n")
    return x


def leer_eleccion(raiz: Path, salida: Path, trabajo: Path) -> dict:
    """Se niega si falta la elección, si no está confirmada en git tal cual, si los pesos son otros o si el diagnóstico ya se abrió."""
    ruta = salida / "eleccion.json"
    if (salida / "diagnostico").exists():
        raise RuntimeError("el diagnóstico ya se abrió: se mide una sola vez")
    if not ruta.exists():
        raise RuntimeError("falta eleccion.json")
    rel = str(ruta.relative_to(raiz))
    if not congelar._git(raiz, "ls-tree", "HEAD", "--", rel).strip() or congelar._git(raiz, "status", "--porcelain", "--", rel).strip():
        raise RuntimeError("eleccion.json no está confirmado en git")
    x = json.loads(ruta.read_text())
    if malos := [n for n, h in x["sha256_pesos"].items() if pe.sha256(trabajo / "pesos" / f"{n}.pt") != h]:
        raise RuntimeError(f"los pesos no son los elegidos: {malos}")
    return x


def abrir_diagnostico(salida: Path, eleccion: Mapping) -> Path:
    """Deja la marca antes de medir nada. Falla si ya existe."""
    carpeta = salida / "diagnostico"
    carpeta.mkdir()
    (carpeta / "ABIERTO.json").write_text(json.dumps({"hora_utc": limites.ahora_utc(), "capa": eleccion["capa"], "maquina": ce.maquina()}, indent=1))
    return carpeta


def cargar_pieza(ruta: Path, disp: str) -> ps.Pieza:
    pesos = torch.load(ruta, weights_only=True)
    salida, dim = pesos["nota.proyeccion.weight"].shape
    pieza = ps.Pieza(dim, salida)
    pieza.load_state_dict(pesos)
    return pieza.to(disp).eval()


def registros_suma(banco, a: torch.Tensor, b: torch.Tensor) -> list[dict]:
    """La suma normalizada se calcula con las 200 notas de cada persona. `a` y `b`: [preguntas, textos]."""
    x = {}
    for p in pe.PERSONAS:
        cols = banco.columnas(p)
        x[p] = dict(zip(banco.pares, ps.suma_normalizada(a[:, cols], b[:, cols]).tolist()))
    return banco.registros(x)


SELECTORES = {"pieza-gemma": "la pieza sobre Gemma", "referencia-qwen": "la referencia sobre qwen3-embedding", "pieza-gemma-suma": "pieza + qwen3-embedding", "referencia-qwen-suma": "referencia + qwen3-embedding"}


def medir_diagnostico(banco, eleccion: Mapping, vectores: Callable[[], tuple[Mapping, Mapping]], base: torch.Tensor, salida: Path, trabajo: Path, disp: str) -> None:
    """La pasada única. `vectores()` lee las preguntas y las notas del diagnóstico, y se llama con la marca ya puesta."""
    carpeta = abrir_diagnostico(salida, eleccion)
    vq, vn = vectores()
    (carpeta / "posiciones").mkdir()
    for selector, b in (("pieza-gemma", eleccion["capa"]), ("referencia-qwen", REFERENCIA)):
        for s in eleccion["semillas"]:
            pieza = cargar_pieza(trabajo / "pesos" / f"{nombre_de(b, eleccion['preguntas'], s)}.pt", disp)
            with torch.no_grad():
                x = pieza(vq[b].a(disp), vn[b].a(disp)).cpu()
            for nombre, regs in ((selector, banco.de_matriz(x)), (f"{selector}-suma", registros_suma(banco, x, base))):
                (carpeta / "posiciones" / f"{nombre}-s{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in regs))


# --- órdenes ---


def comprobar_repo() -> None:
    cs.comprobar_repo()
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", *PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")


def cargar_datos() -> Datos:
    return Datos(json.loads(ed.DATOS.read_text()), json.loads(ed.MEMORIAS.read_text()))


def preparar(d: Datos, trabajo: Path, disp: str) -> None:
    textos = list(d.notas.values())
    qwen = se.QwenEmbedding(disp)
    base = se.cosenos(qwen.consulta(d.preguntas), qwen.documentos(textos))
    vq, vn = tokens_qwen(qwen, d.preguntas, True), tokens_qwen(qwen, textos, False)
    del qwen
    modelo, tok = se.cargar_gemma(disp)
    vq, vn = tokens_gemma(modelo, tok, d.preguntas) | vq, tokens_gemma(modelo, tok, textos) | vn
    juez, t = se.Juez(modelo, tok), time.perf_counter()
    neg = negativos(d, base, juez.puntuar)
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "negativos.json").write_text(json.dumps(neg))
    torch.save({"base": base, "q": {b: (x.h, x.mascara) for b, x in vq.items()}, "n": {b: (x.h, x.mascara) for b, x in vn.items()}}, trabajo / "vectores.pt")
    print(f"juez: {time.perf_counter() - t:.0f} s")
    for n in d.subconjuntos:
        print(n, json.dumps(neg[str(n)]["resumen"]), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["preparar", "entrenar", "elegir", "diagnostico", "analizar"])
    orden = ap.parse_args().orden
    capas = [f"c{c:02d}" for c in ps.CAPAS]
    if orden == "analizar":
        import entrenamiento_analisis

        return entrenamiento_analisis.escribir(cs.cargar_banco(), SALIDA, cs.SALIDA)
    if orden == "elegir":
        print(json.dumps(escribir_eleccion(SALIDA, capas), indent=1, ensure_ascii=False))
        return 0
    comprobar_repo()
    trabajo, disp = carpeta_de_trabajo(), ce.dispositivo()
    if orden == "preparar":
        preparar(cargar_datos(), trabajo, disp)
    elif orden == "entrenar":
        v = torch.load(trabajo / "vectores.pt", weights_only=True)
        vq, vn = ({b: ps.Tokens(*x) for b, x in v[k].items()} for k in ("q", "n"))
        print(entrenar_todo(cargar_datos(), vq, vn, v["base"], json.loads((SALIDA / "negativos.json").read_text()), SALIDA, trabajo, disp), "entrenamientos")
    else:
        eleccion, banco = leer_eleccion(RAIZ, SALIDA, trabajo), cs.cargar_banco()
        qwen = se.QwenEmbedding(disp)
        base = se.cosenos(qwen.consulta(banco.preguntas), qwen.documentos(banco.textos))
        control = ce.control_del_paso_1(banco.de_matriz(base), cs.SALIDA / "posiciones" / "qwen3-embedding.jsonl")
        print(json.dumps(control), flush=True)
        if not control["pasa"]:
            return 3
        modelo, tok = se.cargar_gemma(disp)
        capa = int(eleccion["capa"][1:])

        def vectores():
            q = tokens_gemma(modelo, tok, banco.preguntas, (capa,)) | tokens_qwen(qwen, banco.preguntas, True)
            return q, tokens_gemma(modelo, tok, banco.textos, (capa,)) | tokens_qwen(qwen, banco.textos, False)

        medir_diagnostico(banco, eleccion, vectores, base, SALIDA, trabajo, disp)
        (SALIDA / "diagnostico" / "control.json").write_text(json.dumps(control, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
