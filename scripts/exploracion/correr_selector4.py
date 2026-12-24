"""Selector de notas, paso 4: el brazo C entrenado otra vez, ahora con 1.260 preguntas (BITACORA.md, 2026-12-24).

  correr_selector4.py partes        las memorias nuevas de las 5 partes (sin modelos)
  correr_selector4.py marca         qwen3-embedding sin entrenar; 3 si no repite los puestos del paso 3
  correr_selector4.py c             los pesos ya guardados de C, sin entrenar; 3 si no repite los puestos del paso 3
  correr_selector4.py entrenar      las 15 corridas de D (reanudable)
  correr_selector4.py analizar      tablas y lecturas, desde los registros
  correr_selector4.py final         solo si «más datos ayudan»: D con las 1.260 preguntas; escribe eleccion.json
  correr_selector4.py diagnostico   solo con la elección confirmada en git: la pasada ÚNICA sobre los pares del diagnóstico
  correr_selector4.py respuesta     las 2 primeras notas de la semilla 0, en el prompt y en la memoria E0; 3 si falla un control

Los registros van a resultados/exploracion-selector-4/. Los pesos, a la carpeta de SELECTOR_TRABAJO, fuera del repo.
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

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import brazos_selector as bs  # noqa: E402
import correr_cruzada as cc  # noqa: E402
import correr_entrenamiento as en  # noqa: E402
import correr_expansion as ce  # noqa: E402
import correr_selector as cs  # noqa: E402
import entrenamiento2_datos as e2  # noqa: E402
import entrenamiento_datos as ed  # noqa: E402
import palabras as pa  # noqa: E402
import pares_examen as pe  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna import congelar  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-selector-4"
PRUEBAS = "tests/test_exploracion_selector4.py"
SEMILLA, SEMILLAS = 20261230, (0, 1, 2)
EPOCAS, EPOCA_C = (0, 1, 2, 4, 6, 10), 10
N_AJENAS = 68
MARCA, PALABRAS, CON_PALABRAS = "qwen3-embedding", "palabras", "D+palabras"
RESPUESTAS = ("B", "E0-1-justo", "P-2", "E0-2")


# --- datos ---


def hacer_partes(viejas: Sequence[Mapping], nuevas: Mapping, ajenas: Sequence[str], n_ajenas: int = N_AJENAS) -> list[dict]:
    """Las preguntas nuevas de cada parte: las de sus temas de siempre y las de los temas nuevos que le tocan. Dos memorias, como en el paso 3."""
    rng = random.Random(f"{SEMILLA}:partes")
    de_siempre = {t for p in viejas for t in p["temas"]}
    temas = sorted({p["tema"] for p in nuevas["pares"]} - de_siempre)
    rng.shuffle(temas)
    if len(temas) % len(viejas):
        raise ValueError("los temas nuevos no se reparten por igual")
    por, out = len(temas) // len(viejas), []
    for k, v in enumerate(viejas):
        suyos = sorted(temas[k * por : (k + 1) * por])
        ids = sorted(p["id"] for p in nuevas["pares"] if p["tema"] in {*suyos, *v["temas"]})
        a_x = set(rng.sample(ids, len(ids) // 2))
        orden = ids + sorted(rng.sample(list(ajenas), n_ajenas))
        rng.shuffle(orden)
        out.append({"temas": v["temas"], "temas_nuevos": suyos, "preguntas": ids, "orden": orden,
                    "memoria-1": {i: "x" if i in a_x else "y" for i in ids}, "memoria-2": {i: "y" if i in a_x else "x" for i in ids}})
    return out


class Todo:
    """Las preguntas de siempre y las nuevas. Cada bloque se codifica aparte: así el viejo pasa por los mismos lotes que en el paso 3."""

    def __init__(self, viejo: cc.Datos, nuevo: cc.Datos) -> None:
        if set(viejo.pares) & set(nuevo.pares):
            raise ValueError("hay preguntas en los dos bloques")
        self.bloques = {"viejas": viejo, "nuevas": nuevo}
        self.pares = viejo.pares | nuevo.pares
        self.ids_q, self.ids_n = viejo.ids_q + nuevo.ids_q, viejo.ids_n + nuevo.ids_n  # las ajenas salen en los dos
        self.sitio_q, self.sitio_n = ({i: k for k, i in enumerate(x)} for x in (self.ids_q, self.ids_n))
        self.notas_de, self.parte_de = viejo.notas_de | nuevo.notas_de, viejo.parte_de | nuevo.parte_de
        self.n_partes = len(viejo.partes)

    def entrenamiento(self, parte: int) -> list[str]:
        return [i for i in self.ids_q if self.parte_de[i] != parte]

    def textos(self, bloque: str) -> tuple[list[str], list[str]]:
        d = self.bloques[bloque]
        return [p["pregunta"] for p in d.pares.values()], list(d.notas.values())


def medir(d: Todo, parte: int, vectores: Mapping[str, tuple[torch.Tensor, torch.Tensor]]) -> dict:
    """`vectores[bloque]`: (preguntas, notas). Una entrada por memoria: «viejas/memoria-1»…"""
    return {f"{b}/{m}": x for b, (q, n) in vectores.items() for m, x in cc.medir_parte(d.bloques[b], parte, q, n).items()}


def medir_palabras(d: Todo, parte: int) -> dict:
    """Los puestos y, por pregunta, la lista (nota -> puesto) que aporta a la suma."""
    out = {}
    for b, x in d.bloques.items():
        for m in cc.MEMORIAS:
            memoria, ids = x.memoria(parte, m), x.partes[parte]["preguntas"]
            notas = [pa.contenido(x.notas[n]) for n in memoria]
            s = [pa.puntajes(x.pares[i]["pregunta"], notas) for i in ids]
            out[f"{b}/{m}"] = {"puestos": [se.puesto(y, memoria.index(f"{i}/{x.partes[parte][m][i]}")) for y, i in zip(s, ids)], "listas": [pa.lista(y) for y in s]}
    return out


def con_palabras(d: Todo, parte: int, medida: Mapping, por_palabras: Mapping) -> dict:
    """La suma de un selector y palabras, sobre lo que dan `medir` y `medir_palabras`."""
    out = {}
    for clave, x in medida.items():
        b, m = clave.split("/")
        y, memoria, puestos, diez = d.bloques[b], d.bloques[b].memoria(parte, m), [], []
        for k, i in enumerate(y.partes[parte]["preguntas"]):
            s = pa.sumar(x["diez"][k], por_palabras[clave]["listas"][k], len(memoria))
            puestos.append(se.puesto(s, memoria.index(f"{i}/{y.partes[parte][m][i]}")))
            diez.append(se.primeras(s, 10))
        out[clave] = {"puestos": puestos, "diez": diez}
    return out


def distintos(medidas: Mapping[int, Mapping], antes: Mapping[int, Mapping]) -> int:
    """Cuántas de las medidas de siempre cambian de puesto respecto al paso 3."""
    return sum(a != b for p in antes for m in cc.MEMORIAS for a, b in zip(medidas[p][f"viejas/{m}"]["puestos"], antes[p][m]["puestos"], strict=True))


# --- modelos ---


class Codificador:
    """Un brazo LoRA sobre Gemma con las secuencias de los dos bloques."""

    def __init__(self, d: Todo, modelo, secuencias, **kw) -> None:
        self.d, self.sec = d, {b: tuple(secuencias(t) for t in d.textos(b)) for b in d.bloques}
        q, n = (sum((s[k] for s in self.sec.values()), []) for k in (0, 1))
        self.brazo = bs.BrazoLora(bs.recortar(modelo.model, kw.pop("bloques", bs.BLOQUE_C + 1)), q, n, "promedio", True, **kw)

    def vectores(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        self.brazo.modo(False)
        return {b: self.brazo.codificar(*s) for b, s in self.sec.items()}


def cargar_codificador(d: Todo, disp: str) -> tuple[Codificador, object]:
    modelo, tok = se.cargar_gemma(disp)
    return Codificador(d, modelo, lambda t: en.secuencias_gemma(tok, t)), lambda t, _q: en.secuencias_gemma(tok, t)


def medir_c(d: Todo, cod: Codificador, corridas: Mapping[tuple[int, int], Mapping], pesos: Path, epoca: int = EPOCA_C) -> dict[int, dict[int, dict]]:
    """Por semilla y parte. Se niega si un archivo de pesos no es el que se guardó en el paso 3."""
    out: dict = {}
    for (parte, semilla), r in sorted(corridas.items()):
        ruta = pesos / f"C-p{parte}-s{semilla}-e{epoca}.pt"
        if pe.sha256(ruta) != r["sha256_pesos"][str(epoca)]:
            raise RuntimeError(f"{ruta.name}: el SHA-256 no es el guardado")
        bs.cargar(cod.brazo, torch.load(ruta, weights_only=True))
        out.setdefault(semilla, {})[parte] = medir(d, parte, cod.vectores())
    return out


def entrenar(d: Todo, cod: Codificador, salida: Path, trabajo: Path, semillas: Sequence[int] = SEMILLAS, epocas: Sequence[int] = EPOCAS, tam: int = bs.LOTE, tasa: float = bs.TASAS["C"]) -> None:
    """La receta de C: misma tasa, mismos lotes y misma semilla por corrida."""
    (salida / "corridas").mkdir(parents=True, exist_ok=True)
    (trabajo / "pesos").mkdir(parents=True, exist_ok=True)
    for semilla in semillas:
        for parte in range(d.n_partes):
            corrida = f"D-p{parte}-s{semilla}"
            ruta = salida / "corridas" / f"{corrida}.json"
            if ruta.exists():
                continue
            ids, r, t = d.entrenamiento(parte), {"medida": {}, "entrenamiento": {}, "sha256_pesos": {}}, time.perf_counter()

            def al_medir(e: int, ids=ids, r=r, parte=parte, corrida=corrida) -> None:
                v = cod.vectores()
                r["medida"][str(e)] = medir(d, parte, v)
                r["entrenamiento"][str(e)] = cc.medir_entrenamiento(d, ids, *(torch.cat([x[k] for x in v.values()]) for k in (0, 1)))
                if e:
                    pesos = trabajo / "pesos" / f"{corrida}-e{e}.pt"
                    torch.save(bs.estado(cod.brazo), pesos)
                    r["sha256_pesos"][str(e)] = pe.sha256(pesos)

            r["perdida"] = bs.entrenar(cod.brazo, ids, d.notas_de, d.sitio_q, d.sitio_n, al_medir, semilla=100 * semilla + parte, tasa=tasa, epocas=epocas, tam=tam)
            seg = round(time.perf_counter() - t, 1)
            ruta.write_text(json.dumps({"brazo": "D", "parte": parte, "semilla": semilla, "preguntas": len(ids), "segundos": seg} | r))
            tres = {e: sum(p <= 3 for m in x.values() for p in m["puestos"]) for e, x in r["medida"].items()}
            print(f"{corrida}: {seg} s, entre 3 por época {tres}, pérdida {r['perdida'][0]:.2f} -> {r['perdida'][-1]:.2f}", flush=True)


def entrenar_final(d: Todo, cod: Codificador, epoca: int, palabras: bool, salida: Path, trabajo: Path, semillas: Sequence[int] = SEMILLAS, tam: int = bs.LOTE, tasa: float = bs.TASAS["C"]) -> dict:
    if (salida / "diagnostico").exists():
        raise RuntimeError("el diagnóstico ya se abrió: la elección no se toca")
    (trabajo / "pesos").mkdir(parents=True, exist_ok=True)
    sha, perdidas = {}, {}
    for s in semillas:
        corrida = f"D-final-s{s}"

        def guardar(e: int, corrida=corrida) -> None:
            torch.save(bs.estado(cod.brazo), trabajo / "pesos" / f"{corrida}.pt")

        perdidas[corrida] = bs.entrenar(cod.brazo, d.ids_q, d.notas_de, d.sitio_q, d.sitio_n, guardar, semilla=100 * s + 99, tasa=tasa, epocas=(epoca,), tam=tam)
        sha[corrida] = pe.sha256(trabajo / "pesos" / f"{corrida}.pt")
    x = {"brazo": "D", "palabras": palabras, "epoca": epoca, "semillas": list(semillas), "preguntas": len(d.ids_q), "sha256_pesos": sha, "perdida": perdidas}
    (salida / "eleccion.json").write_text(json.dumps(x, indent=1) + "\n")
    return x


def sumar_en_diagnostico(banco, posiciones: Path, corridas: Sequence[str]) -> None:
    """Junto a los registros de cada semilla, los de su suma con palabras."""
    pregunta = dict(zip(banco.pares, banco.preguntas))
    notas = {p: [pa.contenido(t) for t in m.values()] for p, m in banco.memorias.items()}
    for corrida in corridas:
        regs, x = [json.loads(l) for l in (posiciones / f"{corrida}.jsonl").read_text().splitlines()], {p: {} for p in banco.memorias}
        for r in regs:
            ids = list(banco.memorias[r["persona"]])
            x[r["persona"]][r["par"]] = pa.sumar([ids.index(i) for i in r["diez"]], pa.lista(pa.puntajes(pregunta[r["par"]], notas[r["persona"]])), len(ids))
        (posiciones / f"{sistema(corrida, True)}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in banco.registros(x)))


def sistema(corrida: str, palabras: bool) -> str:
    return corrida.replace("D-", f"{CON_PALABRAS}-") if palabras else corrida


# --- órdenes ---


def comprobar_repo() -> None:
    cs.comprobar_repo()
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", PRUEBAS, str(SALIDA / "partes.json")).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")


def _viejo() -> tuple[dict, list[dict]]:
    return json.loads(ed.DATOS.read_text()), json.loads((cc.SALIDA / "partes.json").read_text())


def _nuevos(ajenas: Sequence[Mapping]) -> dict:
    return {"pares": json.loads(e2.DATOS.read_text())["pares"], "relleno": list(ajenas)}


def cargar_datos() -> Todo:
    viejos, partes = _viejo()
    return Todo(cc.Datos(viejos, partes), cc.Datos(_nuevos(viejos["relleno"]), json.loads((SALIDA / "partes.json").read_text())))


def enteras(x: Mapping) -> dict:
    return {int(k): v for k, v in x.items()}


def _control(nombre: str, cambian: int, total: int) -> int:
    print(f"{nombre}: {cambian} de {total} medidas de siempre cambian de puesto", flush=True)
    return 3 if cambian else 0


def responder(eleccion: Mapping, max_minutos: float) -> int:
    """Igual que en el duelo corto, con las notas del sistema final. B y E0-1-justo no dependen del selector: tienen que repetir el duelo."""
    import correr_duelo as cd
    from memoria_interna import entorno, limites, modelos, reanudacion
    from memoria_interna.ejecucion import filtro_de, plantilla_de

    cl, cp, env = cd.cl, cd.cp, cd.ce
    cfg = env.config()
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc, versiones = entorno.descripcion(), entorno.versiones()
    if difs := congelar.diferencias_de_maquina(*reanudacion.oficial(RAIZ), desc, versiones):
        raise RuntimeError(f"la máquina no es la oficial: {difs}")
    salida, notas = SALIDA / "respuesta", SALIDA / "diagnostico" / "posiciones" / f"{sistema('D-final-s0', eleccion['palabras'])}.jsonl"
    salida.mkdir(exist_ok=True)
    reparto, huella = cp.cargar_seleccion(cl.SALIDA, cl.huellas_de_entrada())
    d = cd.Duelo(*modelos.cargar_real(), plantilla_de(cfg["plantilla"]), pe.leer(cd.lp.CANDIDATAS), reparto, cd.notas_elegidas(notas), filtro_de(cd.ConfigE.desde_json(cfg["e"])))
    entrada = {"seleccion": huella, "notas": pe.sha256(notas)}
    faltan = env.correr(d, cp._cada(*RESPUESTAS), salida, cd.hash_de_corrida(cfg, desc, entrada), limites.Reloj(max_minutos), desc["gpu"])
    if faltan:
        print(f"respuesta: faltan {faltan}", flush=True)
        return 10
    iguales = {t: sum(a["elegido"] == b["elegido"] for p in pe.PERSONAS for a, b in zip(*(sorted(cd.leer(cd.Corrida(t, p), s), key=lambda r: r["par"]) for s in (salida, cd.SALIDA)), strict=True)) for t in RESPUESTAS[:2]}
    total = len(pe.PERSONAS) * len(reparto["preguntas"])
    pasa = all(v >= 0.99 * total for v in iguales.values())
    (salida / "controles.json").write_text(json.dumps({"pasa": pasa, "eligen_lo_mismo": iguales, "preguntas": total, "hueco": d.hueco, "sistema": notas.stem, **entrada, "plataforma": desc, "versiones": versiones,
                                                       "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), "hora_utc": limites.ahora_utc()}, indent=1))
    print(json.dumps({"pasa": pasa, "eligen_lo_mismo": iguales, "preguntas": total, "hueco": d.hueco}), flush=True)
    return 0 if pasa else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["partes", "marca", "c", "entrenar", "analizar", "final", "diagnostico", "respuesta"])
    ap.add_argument("--max-minutos", type=float, default=28.0)
    a = ap.parse_args()
    if a.orden == "partes":
        viejos, partes = _viejo()
        SALIDA.mkdir(parents=True, exist_ok=True)
        (SALIDA / "partes.json").write_text(pe.volcar(hacer_partes(partes, _nuevos(viejos["relleno"]), [r["id"] for r in viejos["relleno"]])))
        return 0
    if a.orden == "analizar":
        import selector4_analisis as an

        return an.escribir(cargar_datos(), SALIDA)
    comprobar_repo()
    if a.orden == "respuesta":
        return responder(json.loads((SALIDA / "eleccion.json").read_text()), a.max_minutos)
    d, disp, trabajo = cargar_datos(), ce.dispositivo(), en.carpeta_de_trabajo()
    if a.orden == "marca":
        qwen = se.QwenEmbedding(disp)
        v = {b: tuple(f(t).to(disp) for f, t in zip((qwen.consulta, qwen.documentos), d.textos(b))) for b in d.bloques}
        x = {p: medir(d, p, v) for p in range(d.n_partes)}
        (SALIDA / "marca.json").write_text(json.dumps(x))
        return _control(MARCA, distintos(x, enteras(json.loads((cc.SALIDA / "marca.json").read_text()))), 1200)
    cod, preparar = cargar_codificador(d, disp)
    if a.orden == "c":
        corridas = cc.leer_corridas(cc.SALIDA, "C")
        x = medir_c(d, cod, corridas, trabajo / "pesos-3")
        (SALIDA / "c.json").write_text(json.dumps(x))
        return _control("C", sum(distintos(y, {p: corridas[p, s]["medida"][str(EPOCA_C)] for p in y}) for s, y in x.items()), 3600)
    if a.orden == "entrenar":
        entrenar(d, cod, SALIDA, trabajo)
        return 0
    if a.orden == "final":
        lec = json.loads((SALIDA / "analisis.json").read_text())["lecturas"]
        if not lec["mas_datos_ayudan"]:
            raise RuntimeError("«más datos ayudan» no se cumple: no hay sistema final")
        x = entrenar_final(d, cod, statistics.median_low(lec["epocas"].values()), lec["anadir_palabras"], SALIDA, trabajo)
        print(json.dumps({k: v for k, v in x.items() if k != "perdida"}, indent=1))
        return 0
    eleccion, banco = en.leer_eleccion(RAIZ, SALIDA, trabajo), cs.cargar_banco()
    cc.medir_diagnostico(banco, eleccion, cod.brazo, preparar, SALIDA, trabajo)
    if eleccion["palabras"]:
        sumar_en_diagnostico(banco, SALIDA / "diagnostico" / "posiciones", list(eleccion["sha256_pesos"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
