"""Duelo con notas largas, orden del prompt, compresión y caché (BITACORA.md, 2026-12-23). No entrena ni busca nada.

  correr_duelo_largo.py controles   B, E0-1-justo y R en los tres largos, y comprobación de las memorias; 3 si algo falla
  correr_duelo_largo.py examen      P, E0, E0-16 y E0-8 con k = 2 y 3 en los tres largos, y P en orden inverso con las notas del duelo anterior
  correr_duelo_largo.py tiempos     tiempo hasta el primer token y MB (descriptivo)
  correr_duelo_largo.py analizar    tablas y lecturas, desde los registros (no carga el modelo)

Las notas y su relleno salen de duelo_largo/plan.json, fijado antes de medir. Escribe solo en resultados/exploracion-duelo-largo/.
Se recorre pregunta a pregunta: las notas se codifican una vez y las usan todas las corridas de esa pregunta.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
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
import duelo_compresion as dc  # noqa: E402
import duelo_largo_datos as dl  # noqa: E402
import pares_examen as pe  # noqa: E402
from correr_pares import Corrida, leer  # noqa: E402
from memoria_interna import brazos, congelar, entorno, evaluar, limites, modelos, reanudacion  # noqa: E402
from memoria_interna.lectura import codificar_nota  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-duelo-largo"
CODIGO = ("correr_duelo_largo.py", "duelo_compresion.py", "duelo_largo_datos.py", "duelo_largo/relleno.json", "duelo_largo/plan.json", *cd.CODIGO)
PRUEBAS = "tests/test_exploracion_duelo_largo.py"
CORTA, ORDEN = "corta", "orden"
LARGOS, KS, JUSTO, MUESTRA = (CORTA, *map(str, dl.LARGOS)), dl.KS, cl.JUSTO, 5
MINUTOS = 28.0  # por tanda; con 10 queda trabajo y se vuelve a lanzar la misma orden
REFERENCIAS, BITS = ("B", JUSTO, "R"), {"E0": 32, "E0-16": 16, "E0-8": 8}
CONTROLES = {g: tuple(f"{g}/{t}" for t in REFERENCIAS) for g in LARGOS}
EXAMEN = {g: tuple(f"{g}/{b}-{k}" for k in KS for b in ("P", *BITS)) for g in LARGOS} | {ORDEN: tuple(f"{ORDEN}/P-{k}" for k in KS)}


class DueloLargo:
    def __init__(self, modelo, tok, plantilla, datos: Mapping, reparto: Mapping, diez: Mapping, plan: Mapping, frases: Sequence[str]) -> None:
        self.datos, self.reparto, self.diez, self.plan, self.frases = datos, reparto, diez, plan, frases
        self.base = brazos.preparar(modelo, tok, plantilla, (), brazos=set(), semilla=pe.SEMILLA)
        self.claves = {i: dict(zip(pe.PERSONAS, dl.claves(datos, reparto, diez, i))) for i in reparto["preguntas"]}
        self.originales = {p: {u.id: u.preferencia for u in pe.notas_de(datos, reparto, p)} for p in pe.PERSONAS}

    def items(self, persona: str):
        return tuple(i for i in pe.items_examen(self.datos, self.reparto, persona) if i.id_nota in self.claves)

    def relleno(self, grupo: str, id_par: str, papel: int) -> Mapping | None:
        return None if grupo == CORTA else self.plan["notas"][id_par][grupo][papel]

    def nota(self, grupo: str, persona: str, id_par: str, papel: int) -> tuple[str, str]:
        ids, textos = self.claves[id_par][persona]
        return ids[papel], dl.texto(textos[papel], self.frases, self.relleno(grupo, id_par, papel))

    def orden(self, id_par: str, k: int) -> list[int]:
        """Papeles en el orden en que los reciben P y las memorias."""
        return dl.en_orden(range(dl.PAPELES), k, self.plan["puestos"][str(k)][id_par])

    def guardar(self, texto: str) -> dc.KV:
        return codificar_nota(self.base.modelo, self.base.ids_pre, brazos._ids_nota(self.base.tokenizador, texto))

    def _prompt(self, pares: Sequence[tuple[str, str]]) -> brazos.Recursos:
        """La plantilla de C pone la primera junto a la pregunta: se le dan al revés para que el texto vaya en el orden pedido."""
        ids = tuple(i for i, _ in reversed(pares))
        return replace(self.base, textos=dict(pares), consulta=lambda textos: textos, buscador=SimpleNamespace(buscar=lambda _v, _n: ids))

    def recursos(self, tipo: str, persona: str, item, kv: dict) -> tuple[str, brazos.Recursos, dict]:
        """`kv`: memoria intermedia de esta pregunta y largo, papel -> K/V. Falla si la memoria no es la prevista."""
        grupo, corrida = tipo.split("/")
        i = item.id_nota
        if grupo == ORDEN:
            ids = self.diez[persona, i][: int(corrida.split("-")[1])][::-1]  # de menos a más puntuada
            return "C", self._prompt([(n, self.originales[persona][n]) for n in ids]), {"notas": ids, "puesto": ids.index(i) if i in ids else None}
        sitio = self.relleno(grupo, i, 0)
        extra = {"notas": [i], "puesto": 0, "sitio": sitio and sitio["sitio"], "frases": sitio and len(sitio["frases"]), "tercio": sitio and dl.tercio(sitio)}
        if corrida == "R":
            if sitio is None:  # sin relleno no queda nada: es A
                return "A", self.base, extra | {"notas": [], "puesto": None}
            return "B", replace(self.base, textos={i: dl.texto(None, self.frases, sitio)}), extra | {"notas": [], "puesto": None}
        papeles = [0] if corrida in REFERENCIAS else self.orden(i, int(corrida.rsplit("-", 1)[1]))
        notas = [self.nota(grupo, persona, i, p) for p in papeles]
        extra |= {"notas": [n for n, _ in notas], "puesto": papeles.index(0)}
        if corrida == "B":
            return "B", replace(self.base, textos=dict(notas)), extra
        brazo = "E0" if corrida == JUSTO else corrida.rsplit("-", 1)[0]
        if brazo == "P":
            return "C", self._prompt(notas), extra
        for p, (_, texto) in zip(papeles, notas):
            if p not in kv:
                kv[p] = self.guardar(texto)
        partes, bits = [kv[p] for p in papeles], BITS[brazo]
        if bits != 32:
            partes = [dc.descomprimir(dc.comprimir(x, bits), x[0][0].device, x[0][0].dtype) for x in partes]
        al = dc.juntar(partes, extra["notas"], len(self.base.ids_pre))
        largos = [len(brazos._ids_nota(self.base.tokenizador, t)) for _, t in notas]
        if [n.fin - n.inicio for n in al.notas] != largos or al.hueco != max(largos) or [n.id for n in al.notas] != [n for n, _ in notas]:
            raise RuntimeError(f"{tipo} {item.id}: la memoria no lleva las notas previstas")
        return "E0", replace(self.base, almacen=al), extra | {"largos": largos, "hueco": al.hueco}

    def responder(self, tipo: str, persona: str, item, kv: dict) -> dict:
        brazo, rec, extra = self.recursos(tipo, persona, item, kv)
        r = cp.registro(Corrida(tipo, persona), item, brazos.responder(brazo, item, rec))
        r.pop("recuperadas", None)
        return r | extra


def correr(d: DueloLargo, plan: Mapping[str, Sequence[str]], salida: Path, hash_, reloj, gpu: str | None = None, limite: int | None = None) -> int:
    """Corre lo pendiente, pregunta a pregunta, y devuelve cuántas respuestas faltan. Se reanuda por `item_id`."""
    faltan = 0
    for grupo, tipos in plan.items():
        for persona in pe.PERSONAS:
            hechas, corridas = {}, {t: Corrida(t, persona) for t in tipos}
            for t, c in corridas.items():
                ruta = c.ruta(salida)
                ruta.parent.mkdir(parents=True, exist_ok=True)
                evaluar.avance(ruta, hash_(c))
                hechas[t] = {r["item_id"] for r in leer(c, salida)} if ruta.exists() else set()
            for item in d.items(persona)[:limite]:
                kv: dict = {}
                for t in (t for t in tipos if item.id not in hechas[t]):
                    if reloj.agotado():
                        faltan += 1
                        continue
                    t0 = time.perf_counter()
                    r = d.responder(t, persona, item, kv)
                    with corridas[t].ruta(salida).open("a", encoding="utf-8") as f:
                        f.write(json.dumps(r | {"seg": time.perf_counter() - t0, "config": hash_(corridas[t]), "gpu": gpu, "hora": limites.ahora_utc()}) + "\n")
                    limites.verificar_vram()
            print(f"{grupo} {persona}: hecho {limites.ahora_utc()}", flush=True)
    return faltan


# --- controles ---


def control_memorias(d: DueloLargo, limite: int | None = None, muestra: int = MUESTRA) -> dict:
    """Notas, orden y largos previstos, contra los textos montados aquí desde el plan; y, en una muestra, K/V iguales a codificarlas otra vez."""
    fallos, vistas, exactas = [], 0, 0
    for g in LARGOS:
        for p in pe.PERSONAS:
            for n, item in enumerate(d.items(p)[:limite]):
                i = item.id_nota
                ids = [i, *[x for x in d.diez[p, i] if x != i][: dl.PAPELES - 1]]
                textos = []
                for papel, x in enumerate(ids):
                    r = None if g == CORTA else d.plan["notas"][i][g][papel]
                    trozos = [] if r is None else [d.frases[f] for f in r["frases"]]
                    trozos.insert(0 if r is None else r["sitio"], d.originales[p][x])
                    textos.append(" ".join(trozos))
                kv = {} if n < muestra else _FALSAS(d, textos)
                for k in KS:
                    s = d.plan["puestos"][str(k)][i]
                    orden = [x for x in range(1, k)]
                    orden.insert(s, 0)
                    brazo, prompt, extra = d.recursos(f"{g}/P-{k}", p, item, kv)
                    if extra["notas"] != [ids[x] for x in orden] or [prompt.textos[x] for x in extra["notas"]] != [textos[x] for x in orden]:
                        fallos.append(f"{g} {p} {i} P-{k}: notas u orden")
                    al = d.recursos(f"{g}/E0-{k}", p, item, kv)[1].almacen
                    largos = [len(brazos._ids_nota(d.base.tokenizador, textos[x])) for x in orden]
                    vistas += 1
                    if [x.id for x in al.notas] != [ids[x] for x in orden] or [x.fin - x.inicio for x in al.notas] != largos or al.hueco != max(largos):
                        fallos.append(f"{g} {p} {i} E0-{k}: notas, orden o hueco")
                    if n < muestra and k == max(KS):
                        exactas += 1
                        otra = dc.juntar([d.guardar(textos[x]) for x in orden], [ids[x] for x in orden], len(d.base.ids_pre))
                        if not ce._iguales(al, otra, slice(None), slice(None)):
                            fallos.append(f"{g} {p} {i}: K/V distintas")
    return {"memorias": vistas, "con_kv_repetidas": exactas, "fallos": fallos, "pasa": not fallos}


def _FALSAS(d: DueloLargo, textos: Sequence[str]) -> dict:
    """K/V vacías del largo de cada nota: bastan para comprobar notas, orden y hueco sin pasar por el modelo."""
    return {papel: (((x := torch.zeros(1, len(brazos._ids_nota(d.base.tokenizador, t)), 1)),), (x,)) for papel, t in enumerate(textos)}


def controles(salida: Path) -> dict:
    out = {}
    for g in LARGOS:
        b, justo, r = ({p: leer(Corrida(f"{g}/{t}", p), salida) for p in pe.PERSONAS} for t in REFERENCIAS)
        todo = [[x for p in pe.PERSONAS for x in y[p]] for y in (justo, b)]
        x, y = ({q["par"]: q["acierto"] for q in r[p]} for p in pe.PERSONAS)
        bx, by = ({q["par"]: q["acierto"] for q in b[p]} for p in pe.PERSONAS)
        out[f"{g}: E0-1-justo contra B"] = cl.control_justo(*todo)
        exactos = sum(x[i] and y[i] for i in x)
        out[f"{g}: R"] = {"pares": len(x), "pares_correctos": exactos, "pasa": set(x) == set(y) and not exactos}
        out[f"{g}: B"] = {"pares_correctos": sum(bx[i] and by[i] for i in bx) / len(bx), "pasa": True}  # informa; no para
    return out


# --- contexto real ---


def comprobar_repo() -> None:
    congelar.verificar_congelado(RAIZ)
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", "scripts/exploracion", PRUEBAS, str(cd.POSICIONES.relative_to(RAIZ))).strip():
        raise RuntimeError(f"hay cambios sin confirmar en el duelo o su código: {sucio}")


def hash_del_codigo() -> str:
    return hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()


def en_gpu(orden: str, max_minutos: float) -> int:
    from memoria_interna.ejecucion import plantilla_de

    cfg = ce.config()
    comprobar_repo()
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc, versiones = entorno.descripcion(), entorno.versiones()
    if difs := congelar.diferencias_de_maquina(*reanudacion.oficial(RAIZ), desc, versiones):
        raise RuntimeError(f"la máquina no es la oficial: {difs}")
    SALIDA.mkdir(parents=True, exist_ok=True)
    maquina = {"plataforma": desc, "versiones": versiones, "hora_utc": limites.ahora_utc(), "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip()}
    reparto, huella = cp.cargar_seleccion(cl.SALIDA, cl.huellas_de_entrada())
    if orden != "controles":
        cp.exigir_controles(SALIDA, hash_del_codigo(), huella)
    datos, _, diez = dl.entradas()
    d = DueloLargo(*modelos.cargar_real(), plantilla_de(cfg["plantilla"]), datos, reparto, diez, pe.leer(dl.PLAN), dl.banco())
    if orden == "tiempos":
        import duelo_largo_tiempos as dt

        (SALIDA / "tiempos.json").write_text(json.dumps(dt.medir(d) | maquina, indent=1))
        return 0
    comun = {"codigo": hash_del_codigo(), "plataforma": desc, "seleccion": huella, "notas": pe.sha256(cd.POSICIONES), **{k: cfg[k] for k in ("modelo", "revision", "dtype", "plantilla")}}

    def hash_(c: Corrida) -> str:
        return hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona}, sort_keys=True).encode()).hexdigest()[:16]

    faltan = correr(d, CONTROLES if orden == "controles" else EXAMEN, SALIDA, hash_, limites.Reloj(max_minutos), desc["gpu"])
    print(f"{orden}: faltan {faltan}; pico de VRAM {limites.vram_pico_gb():.1f} GB", flush=True)
    if faltan or orden == "examen":
        return 10 if faltan else 0
    r = controles(SALIDA) | {"memorias": control_memorias(d)}
    pasa = all(x["pasa"] for x in r.values())
    (SALIDA / "controles.json").write_text(json.dumps({"pasa": pasa, "codigo": hash_del_codigo(), "seleccion": huella, "vm": entorno.id_vm(), **maquina, "controles": r}, indent=1))
    print(json.dumps({"pasa": pasa, **r}, indent=1, ensure_ascii=False), flush=True)
    return 0 if pasa else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["controles", "examen", "tiempos", "analizar"])
    ap.add_argument("--max-minutos", type=float, default=MINUTOS)
    a = ap.parse_args()
    if a.orden == "analizar":
        import duelo_largo_analisis

        return duelo_largo_analisis.escribir(SALIDA)
    return en_gpu(a.orden, a.max_minutos)


if __name__ == "__main__":
    sys.exit(main())
