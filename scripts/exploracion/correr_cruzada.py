"""Selector de notas, paso 3: validación cruzada por tema de tres brazos entrenados y una cascada (BITACORA.md, 2026-12-22).

  correr_cruzada.py partes         las 5 partes y sus memorias (sin modelos)
  correr_cruzada.py marca          qwen3-embedding sin entrenar
  correr_cruzada.py entrenar A|B|C las 15 corridas de ese brazo (reanudable)
  correr_cruzada.py cascada        qwen3-embedding trae 10 y el juez las reordena; después, lo mismo sobre el mejor brazo
  correr_cruzada.py analizar       tablas y lecturas, desde los registros
  correr_cruzada.py final          solo si algún brazo mejora: el mejor, con las 600 preguntas; escribe eleccion.json
  correr_cruzada.py diagnostico    solo con la elección confirmada en git: la pasada ÚNICA sobre los pares del diagnóstico

Los registros van a resultados/exploracion-selector-3/. Los pesos, a la carpeta de SELECTOR_TRABAJO, fuera del repo.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import brazos_selector as bs  # noqa: E402
import correr_entrenamiento as en  # noqa: E402
import correr_expansion as ce  # noqa: E402
import correr_selector as cs  # noqa: E402
import entrenamiento_datos as ed  # noqa: E402
import pares_examen as pe  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna import congelar, limites  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-selector-3"
PRUEBAS = "tests/test_exploracion_cruzada.py"
SEMILLA, SEMILLAS = 20261226, (0, 1, 2)
N_PARTES, N_AJENAS = 5, 80
MEMORIAS, BRAZOS, CORTES = ("memoria-1", "memoria-2"), ("A", "B", "C"), (1, 3, 10)
MARCA, CASCADA, CASCADA_BRAZO = "qwen3-embedding", "cascada", "cascada-mejor-brazo"
PESO_PUESTO = 0.15


# --- datos ---


def hacer_partes(datos: Mapping, n_partes: int = N_PARTES, n_ajenas: int = N_AJENAS) -> list[dict]:
    """Partes por tema. Cada una con dos memorias: una nota de cada pregunta suya (la otra lleva la opuesta) y las mismas ajenas."""
    rng = random.Random(f"{SEMILLA}:partes")
    temas = sorted({p["tema"] for p in datos["pares"]})
    rng.shuffle(temas)
    if len(temas) % n_partes:
        raise ValueError("los temas no se reparten por igual")
    por, out = len(temas) // n_partes, []
    for k in range(n_partes):
        suyos = sorted(temas[k * por : (k + 1) * por])
        ids = sorted(p["id"] for p in datos["pares"] if p["tema"] in suyos)
        a_x = set(rng.sample(ids, len(ids) // 2))
        orden = ids + sorted(rng.sample([r["id"] for r in datos["relleno"]], n_ajenas))
        rng.shuffle(orden)
        out.append({"temas": suyos, "preguntas": ids, "orden": orden, "memoria-1": {i: "x" if i in a_x else "y" for i in ids}, "memoria-2": {i: "y" if i in a_x else "x" for i in ids}})
    return out


class Datos:
    """Una nota se llama «pregunta/x», «pregunta/y» o «ajena-NNN»."""

    def __init__(self, datos: Mapping, partes: Sequence[Mapping]) -> None:
        self.pares, self.partes = {p["id"]: p for p in datos["pares"]}, partes
        self.ids_q = list(self.pares)
        self.notas = {f"{p['id']}/{m}": p[f"nota_{m}"] for p in datos["pares"] for m in pe.MITADES} | {r["id"]: r["nota"] for r in datos["relleno"]}
        self.ids_n = list(self.notas)
        self.sitio_q, self.sitio_n = ({i: k for k, i in enumerate(x)} for x in (self.ids_q, self.ids_n))
        self.notas_de = {i: [f"{i}/{m}" for m in pe.MITADES] for i in self.ids_q}
        self.parte_de = {i: k for k, p in enumerate(partes) for i in p["preguntas"]}

    def entrenamiento(self, parte: int) -> list[str]:
        return [i for i in self.ids_q if self.parte_de[i] != parte]

    def memoria(self, parte: int, nombre: str) -> list[str]:
        p = self.partes[parte]
        return [f"{i}/{p[nombre][i]}" if i in p[nombre] else i for i in p["orden"]]

    def de_las_diez(self, parte: int, nombre: str, posiciones: Sequence[int]) -> list[str]:
        m = self.memoria(parte, nombre)
        return [m[k] for k in posiciones]


# --- medidas ---


def medir_parte(d: Datos, parte: int, q: torch.Tensor, n: torch.Tensor) -> dict:
    """Por memoria: el puesto de la nota propia y las 10 primeras (posición en `orden`), en el orden de las preguntas de la parte."""
    ids, out = d.partes[parte]["preguntas"], {}
    for m in MEMORIAS:
        notas = d.memoria(parte, m)
        s = (q[[d.sitio_q[i] for i in ids]] @ n[[d.sitio_n[x] for x in notas]].T).cpu()
        propias = [notas.index(f"{i}/{d.partes[parte][m][i]}") for i in ids]
        out[m] = {"puestos": en.puestos(s, propias), "diez": [se.primeras(f, 10) for f in s.tolist()]}
    return out


def medir_entrenamiento(d: Datos, ids: Sequence[str], q: torch.Tensor, n: torch.Tensor) -> dict[str, float]:
    """% de notas de entrenamiento entre las k primeras, buscadas entre todas las de entrenamiento sin contar la otra correcta."""
    notas = [x for i in ids for x in d.notas_de[i]]
    s, filas = (q[[d.sitio_q[i] for i in ids]] @ n[[d.sitio_n[x] for x in notas]].T).cpu(), torch.arange(len(ids))
    puestos = []
    for m in (0, 1):
        x = s.clone()
        x[filas, 2 * filas + 1 - m] = -1e9
        puestos += en.puestos(x, (2 * filas + m).tolist())
    return {str(k): 100 * sum(p <= k for p in puestos) / len(puestos) for k in CORTES}


def entrenar_brazo(nombre: str, brazo, d: Datos, salida: Path, trabajo: Path, semillas: Sequence[int] = SEMILLAS, epocas: Sequence[int] = bs.EPOCAS, tam: int = bs.LOTE, partes: Sequence[int] | None = None) -> None:
    (salida / "corridas").mkdir(parents=True, exist_ok=True)
    (trabajo / "pesos").mkdir(parents=True, exist_ok=True)
    for semilla in semillas:
        for parte in partes if partes is not None else range(len(d.partes)):
            corrida = f"{nombre}-p{parte}-s{semilla}"
            ruta = salida / "corridas" / f"{corrida}.json"
            if ruta.exists():
                continue
            ids, r, t = d.entrenamiento(parte), {"medida": {}, "entrenamiento": {}, "sha256_pesos": {}}, time.perf_counter()

            def medir(e: int, ids=ids, r=r, parte=parte, corrida=corrida) -> None:
                q, n = brazo.todos()
                r["medida"][str(e)], r["entrenamiento"][str(e)] = medir_parte(d, parte, q, n), medir_entrenamiento(d, ids, q, n)
                if e:
                    pesos = trabajo / "pesos" / f"{corrida}-e{e}.pt"
                    torch.save(bs.estado(brazo), pesos)
                    r["sha256_pesos"][str(e)] = pe.sha256(pesos)

            r["perdida"] = bs.entrenar(brazo, ids, d.notas_de, d.sitio_q, d.sitio_n, medir, semilla=100 * semilla + parte, tasa=bs.TASAS[nombre], epocas=epocas, tam=tam)
            seg = round(time.perf_counter() - t, 1)
            ruta.write_text(json.dumps({"brazo": nombre, "parte": parte, "semilla": semilla, "segundos": seg} | r))
            tres = {e: sum(p <= 3 for m in x.values() for p in m["puestos"]) for e, x in r["medida"].items()}
            print(f"{corrida}: {seg} s, entre 3 por época {tres}, pérdida {r['perdida'][0]:.2f} -> {r['perdida'][-1]:.2f}", flush=True)


def leer_corridas(salida: Path, brazo: str, n_partes: int = N_PARTES, semillas: Sequence[int] = SEMILLAS) -> dict[tuple[int, int], dict]:
    return {(p, s): json.loads((salida / "corridas" / f"{brazo}-p{p}-s{s}.json").read_text()) for p in range(n_partes) for s in semillas}


def elegir_epocas(corridas: Mapping[tuple[int, int], Mapping]) -> dict[int, int]:
    """La época de cada parte, con las medidas de las OTRAS partes y todas las semillas: más entre 3, después 1, después 10, después la más temprana."""
    epocas = sorted(int(e) for e in next(iter(corridas.values()))["medida"])
    out = {}
    for parte in sorted({p for p, _ in corridas}):
        def nota(e: int, parte=parte) -> tuple[int, ...]:
            puestos = [x for (p, _), r in corridas.items() if p != parte for m in r["medida"][str(e)].values() for x in m["puestos"]]
            return tuple(sum(x <= k for x in puestos) for k in (3, 1, 10))

        out[parte] = max(epocas, key=nota)  # `max` se queda con la primera: la más temprana
    return out


def mejor_brazo(corridas: Mapping[str, Mapping[tuple[int, int], Mapping]], epocas: Mapping[str, Mapping[int, int]]) -> str:
    def nota(b: str) -> tuple[int, ...]:
        puestos = [x for (p, _), r in corridas[b].items() for m in r["medida"][str(epocas[b][p])].values() for x in m["puestos"]]
        return tuple(sum(x <= k for x in puestos) for k in (3, 1, 10))

    return max(sorted(corridas), key=nota)


# --- cascada ---


def reordenar(juez: Sequence[float], peso: float = PESO_PUESTO) -> list[float]:
    """Puntaje final de las que trajo el buscador, en su orden: z del juez dentro de ellas menos `peso` por su puesto (desde 0)."""
    m, s = statistics.fmean(juez), statistics.pstdev(juez)
    return [((x - m) / s if s else 0.0) - peso * k for k, x in enumerate(juez)]


def cascada(d: Datos, medidas: Mapping[int, Mapping], juzgar, vistos: dict[str, dict[str, float]]) -> dict[int, dict]:
    """`medidas[parte]`: lo que da `medir_parte`. Si la correcta no está entre las 10, conserva su puesto de más de 10 y cuenta como fallo.

    `juzgar(pregunta, notas)`; `vistos` guarda los puntajes para no repetirlos.
    """
    out = {}
    for parte, x in medidas.items():
        out[parte] = {}
        for m in MEMORIAS:
            puestos, diez, jueces = [], [], []
            for k, i in enumerate(d.partes[parte]["preguntas"]):
                traidas, propia = x[m]["diez"][k], f"{i}/{d.partes[parte][m][i]}"
                notas, suyos = d.de_las_diez(parte, m, traidas), vistos.setdefault(i, {})
                if faltan := [n for n in notas if n not in suyos]:
                    suyos.update(zip(faltan, juzgar(d.pares[i]["pregunta"], [d.notas[n] for n in faltan])))
                juez = [suyos[n] for n in notas]
                final = reordenar(juez)
                puestos.append(se.puesto(final, notas.index(propia)) if propia in notas else max(x[m]["puestos"][k], len(notas) + 1))
                diez.append([traidas[j] for j in se.primeras(final, len(final))])
                jueces.append([round(v, 4) for v in juez])
            out[parte][m] = {"puestos": puestos, "diez": diez, "juez": jueces}  # `juez`, en el orden en que las trajo el buscador
    return out


# --- modelos ---


def secuencias_qwen(tok, textos: Sequence[str], es_pregunta: bool) -> list[list[int]]:
    pre = f"Instruct: {se.INSTRUCCION}\nQuery:" if es_pregunta else ""
    return [list(tok(pre + t)["input_ids"]) for t in textos]


def cargar_brazo(nombre: str, d: Datos, disp: str):
    preguntas, notas = [p["pregunta"] for p in d.pares.values()], list(d.notas.values())
    if nombre == "C":
        modelo, tok = se.cargar_gemma(disp)
        sec = [en.secuencias_gemma(tok, x) for x in (preguntas, notas)]
        return bs.BrazoLora(bs.recortar(modelo.model, bs.BLOQUE_C + 1), *sec, "promedio", True), lambda t, _q: en.secuencias_gemma(tok, t)
    qwen = se.QwenEmbedding(disp)
    if nombre == "A":
        def vectores(t, q):
            return (qwen.consulta(t) if q else qwen.documentos(t)).to(disp)

        return bs.BrazoA(vectores(preguntas, True), vectores(notas, False)), vectores
    sec = [secuencias_qwen(qwen.tok, x, q) for x, q in ((preguntas, True), (notas, False))]
    return bs.BrazoLora(qwen.modelo, *sec, "ultimo", False, ahorrar=True), lambda t, q: secuencias_qwen(qwen.tok, t, q)


def codificar_nuevos(brazo, preparar, preguntas: Sequence[str], notas: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
    q, n = preparar(preguntas, True), preparar(notas, False)
    if isinstance(brazo, bs.BrazoA):
        with torch.no_grad():
            return brazo.modulo["pregunta"](q), brazo.modulo["nota"](n)
    return brazo.codificar(q, n)


# --- control de daño ---


def entrenar_final(nombre: str, epoca: int, brazo, d: Datos, salida: Path, trabajo: Path, semillas: Sequence[int] = SEMILLAS, tam: int = bs.LOTE) -> dict:
    if (salida / "diagnostico").exists():
        raise RuntimeError("el diagnóstico ya se abrió: la elección no se toca")
    (trabajo / "pesos").mkdir(parents=True, exist_ok=True)
    sha, perdidas = {}, {}
    for s in semillas:
        corrida = f"{nombre}-final-s{s}"

        def guardar(e: int, corrida=corrida) -> None:
            if e == epoca:
                torch.save(bs.estado(brazo), trabajo / "pesos" / f"{corrida}.pt")

        perdidas[corrida] = bs.entrenar(brazo, d.ids_q, d.notas_de, d.sitio_q, d.sitio_n, guardar, semilla=100 * s + 99, tasa=bs.TASAS[nombre], epocas=(epoca,), tam=tam)
        sha[corrida] = pe.sha256(trabajo / "pesos" / f"{corrida}.pt")
    x = {"brazo": nombre, "epoca": epoca, "semillas": list(semillas), "preguntas": len(d.ids_q), "sha256_pesos": sha, "perdida": perdidas}
    (salida / "eleccion.json").write_text(json.dumps(x, indent=1) + "\n")
    return x


def medir_diagnostico(banco, eleccion: Mapping, brazo, preparar, salida: Path, trabajo: Path) -> None:
    """La pasada única. La marca se pone antes de leer nada del diagnóstico, y falla si ya existe."""
    carpeta = salida / "diagnostico"
    carpeta.mkdir()
    (carpeta / "ABIERTO.json").write_text(json.dumps({"hora_utc": limites.ahora_utc(), "brazo": eleccion["brazo"], "maquina": ce.maquina()}, indent=1))
    (carpeta / "posiciones").mkdir()
    brazo.modo(False)
    for corrida in eleccion["sha256_pesos"]:
        bs.cargar(brazo, torch.load(trabajo / "pesos" / f"{corrida}.pt", weights_only=True))
        q, n = codificar_nuevos(brazo, preparar, banco.preguntas, banco.textos)
        (carpeta / "posiciones" / f"{corrida}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in banco.de_matriz((q @ n.T).cpu())))


# --- órdenes ---


def comprobar_repo() -> None:
    cs.comprobar_repo()
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")


def cargar_datos() -> Datos:
    return Datos(json.loads(ed.DATOS.read_text()), json.loads((SALIDA / "partes.json").read_text()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["partes", "marca", "entrenar", "cascada", "analizar", "final", "diagnostico"])
    ap.add_argument("brazo", nargs="?", choices=BRAZOS)
    a = ap.parse_args()
    if a.orden == "partes":
        SALIDA.mkdir(parents=True, exist_ok=True)
        (SALIDA / "partes.json").write_text(pe.volcar(hacer_partes(json.loads(ed.DATOS.read_text()))))
        return 0
    import cruzada_analisis as ca

    if a.orden == "analizar":
        return ca.escribir(cargar_datos(), SALIDA)
    comprobar_repo()
    d, disp, trabajo = cargar_datos(), ce.dispositivo(), en.carpeta_de_trabajo()
    if a.orden == "marca":
        brazo, _ = cargar_brazo("A", d, disp)
        (SALIDA / "marca.json").write_text(json.dumps({k: medir_parte(d, k, brazo.q, brazo.n) for k in range(N_PARTES)}))
    elif a.orden == "entrenar":
        entrenar_brazo(a.brazo, cargar_brazo(a.brazo, d, disp)[0], d, SALIDA, trabajo)
    elif a.orden == "cascada":
        juez, vistos = se.Juez(*se.cargar_gemma(disp)), {}
        marca = {int(k): x for k, x in json.loads((SALIDA / "marca.json").read_text()).items()}
        t = time.perf_counter()
        (SALIDA / f"{CASCADA}.json").write_text(json.dumps(cascada(d, marca, juez.puntuar, vistos)))
        print(f"cascada: {time.perf_counter() - t:.0f} s", flush=True)
        corridas = {b: leer_corridas(SALIDA, b) for b in BRAZOS}
        epocas = {b: elegir_epocas(x) for b, x in corridas.items()}
        b = mejor_brazo(corridas, epocas)
        x = {str(s): cascada(d, {p: corridas[b][p, s]["medida"][str(epocas[b][p])] for p in range(N_PARTES)}, juez.puntuar, vistos) for s in SEMILLAS}
        (SALIDA / f"{CASCADA_BRAZO}.json").write_text(json.dumps({"brazo": b, "semillas": x}))
        print(b, json.dumps(epocas), flush=True)
    else:
        lec = json.loads((SALIDA / "analisis.json").read_text())["lecturas"]
        if not any(lec["mejora"][b] for b in BRAZOS):
            raise RuntimeError("ningún brazo entrenado mejora: no hay control de daño")
        if a.orden == "final":
            brazo, _ = cargar_brazo(lec["mejor"], d, disp)
            x = entrenar_final(lec["mejor"], statistics.median_low(lec["epocas"][lec["mejor"]].values()), brazo, d, SALIDA, trabajo)
            print(json.dumps({k: v for k, v in x.items() if k != "perdida"}, indent=1))
        else:
            eleccion, banco = en.leer_eleccion(RAIZ, SALIDA, trabajo), cs.cargar_banco()
            brazo, preparar = cargar_brazo(eleccion["brazo"], d, disp)
            medir_diagnostico(banco, eleccion, brazo, preparar, SALIDA, trabajo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
