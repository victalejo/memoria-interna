"""Duelo: las mismas notas como texto en el prompt o en la memoria interna (BITACORA.md, 2026-12-23). No entrena ni busca nada.

  correr_duelo.py controles   A, B, E0-1-justo y P-1 contra el diagnóstico, y comprobación de las memorias; 3 si algo falla
  correr_duelo.py examen      P, E y E0 con k = 1, 2 y 3
  correr_duelo.py tiempos     tiempo hasta el primer token, guardar una nota y MB (descriptivo)
  correr_duelo.py selector    tiempo del selector, igual en los dos lados (descriptivo)
  correr_duelo.py analizar    tablas y lecturas, desde los registros (no carga el modelo)

Las notas son las k primeras de C-final-s0, ya guardadas. Escribe solo en resultados/exploracion-duelo/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_envoltorio as ce  # noqa: E402
import correr_lectura as cl  # noqa: E402
import correr_pares as cp  # noqa: E402
import lectura_preguntas as lp  # noqa: E402
import pares_examen as pe  # noqa: E402
from correr_pares import Corrida, leer  # noqa: E402
from memoria_interna import brazos, congelar, entorno, limites, modelos, reanudacion  # noqa: E402
from memoria_interna.almacen import Almacen, Nota  # noqa: E402
from memoria_interna.bloques import ConfigE  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-duelo"
POSICIONES = RAIZ / "resultados" / "exploracion-selector-3" / "diagnostico" / "posiciones" / "C-final-s0.jsonl"
CODIGO = ("correr_duelo.py", "correr_lectura.py", "lectura_preguntas.py", *cp.CODIGO)
PRUEBAS = "tests/test_exploracion_duelo.py"
KS, JUSTO = (1, 2, 3), cl.JUSTO
CONTROLES = cp._cada("A", "B", JUSTO, "P-1")
EXAMEN = cp._cada(*(f"{b}-{k}" for k in KS for b in ("P", "E", "E0") if (b, k) != ("P", 1)))


def notas_elegidas(ruta: Path = POSICIONES) -> dict[tuple[str, str], list[str]]:
    """(persona, par) -> las 10 primeras notas del selector, de la más a la menos puntuada."""
    return {(r["persona"], r["par"]): r["diez"] for r in map(json.loads, ruta.read_text().splitlines())}


def elegir(al: Almacen, ids: Sequence[str], hueco: int) -> Almacen:
    """Solo esas notas, en ese orden y con ese hueco. Nada se vuelve a codificar."""
    sitio = {n.id: n for n in al.notas}
    columnas = torch.tensor([j for i in ids for j in range(sitio[i].inicio, sitio[i].fin)], device=al.llaves[0].device)
    notas, inicio = [], 0
    for i in ids:
        largo = sitio[i].fin - sitio[i].inicio
        notas.append(Nota(i, inicio, inicio + largo))
        inicio += largo
    return Almacen(tuple(k.index_select(1, columnas) for k in al.llaves), tuple(v.index_select(1, columnas) for v in al.valores), tuple(notas), al.largo_pre, hueco)


class Duelo:
    """Las dos personas espejo. Las mismas k notas, en el mismo orden, como texto (P) o en memoria (E, E0)."""

    def __init__(self, modelo, tok, plantilla, datos: dict, reparto: dict, diez: dict, filtro) -> None:
        self.datos, self.reparto, self.diez, self.preguntas = datos, reparto, diez, frozenset(reparto["preguntas"])
        self.recs = {p: brazos.preparar(modelo, tok, plantilla, pe.notas_de(datos, reparto, p), brazos={"E"}, semilla=pe.SEMILLA, filtro=filtro) for p in pe.PERSONAS}
        largos = {p: {n.id: n.fin - n.inicio for n in r.almacen.notas} for p, r in self.recs.items()}
        self.hueco = max(largos[p][n] for p in pe.PERSONAS for i in self.preguntas for n in diez[p, i][: max(KS)])

    def items(self, c: Corrida):
        return tuple(i for i in pe.items_examen(self.datos, self.reparto, c.persona) if i.id_nota in self.preguntas)

    def recursos(self, c: Corrida, item) -> tuple[str, brazos.Recursos, dict]:
        rec = self.recs[c.persona]
        if c.tipo in ("A", "B"):
            return c.tipo, rec, {"notas": [item.id_nota] if c.tipo == "B" else []}
        brazo, k = c.tipo.split("-")[:2]
        notas = [item.id_nota] if c.tipo == JUSTO else self.diez[c.persona, item.id_nota][: int(k)]
        extra = {"notas": notas, "trae_la_nota": item.id_nota in notas}
        if brazo == "P":  # la plantilla de C pone la primera nota junto a la pregunta: se le dan al revés para que el texto vaya de más a menos
            return "C", replace(rec, consulta=lambda textos: textos, buscador=SimpleNamespace(buscar=lambda _v, _n: tuple(reversed(notas)))), extra
        if brazo not in ("E", "E0"):
            raise ValueError(f"corrida desconocida: {c.tipo!r}")
        al = elegir(rec.almacen, notas, self.hueco)
        if c.tipo == JUSTO:
            al = replace(al, hueco=al.total_tokens())
        return brazo, replace(rec, almacen=al), extra | {"tokens_memoria": al.total_tokens(), "hueco": al.hueco}

    def responder(self, c: Corrida, item) -> dict:
        brazo, rec, extra = self.recursos(c, item)
        r = cp.registro(c, item, brazos.responder(brazo, item, rec))
        r.pop("recuperadas", None)
        return r | extra


# --- controles ---


def control_memorias(d: Duelo) -> dict:
    """En cada pregunta y k: la memoria lleva las notas del selector, en su orden, con las K/V de siempre y el hueco común."""
    fallos, vistas = [], 0
    for p in pe.PERSONAS:
        al = d.recs[p].almacen
        sitio = {n.id: n for n in al.notas}
        for item in d.items(Corrida("E-3", p)):
            for t in (JUSTO, *(f"{b}-{k}" for b in ("E", "E0") for k in KS)):
                brazo, rec, extra = d.recursos(Corrida(t, p), item)
                m, vistas = rec.almacen, vistas + 1
                esperadas = [item.id_nota] if t == JUSTO else d.diez[p, item.id_nota][: int(t.split("-")[1])]
                columnas = [j for i in esperadas for j in range(sitio[i].inicio, sitio[i].fin)]
                if [n.id for n in m.notas] != esperadas or extra["notas"] != esperadas or m.hueco != (m.total_tokens() if t == JUSTO else d.hueco) or not ce._iguales(m, al, slice(None), columnas):
                    fallos.append(f"{p} {t} {item.id_nota}: notas, orden, hueco o K/V")
    return {"memorias": vistas, "fallos": fallos, "pasa": not fallos}


def controles(d, salida: Path, diagnostico: Path) -> dict:
    """A, B y E0-1-justo contra el diagnóstico; P-1 contra B donde la primera nota es la exacta. Cada uno, 99 % o más."""
    def regs(tipo, carpeta=salida):
        return [r for p in pe.PERSONAS for r in leer(Corrida(tipo, p), carpeta)]

    out = {t: cl.control_justo(regs(t), regs(t, diagnostico)) for t in ("A", "B", JUSTO)}
    con_ella = [r for r in regs("P-1") if r["trae_la_nota"]]
    ids = {r["item_id"] for r in con_ella}
    out["P-1 contra B"] = cl.control_justo(con_ella, [r for r in regs("B") if r["item_id"] in ids])
    return out | {"memorias": control_memorias(d)}


# --- guardas y contexto real ---


def comprobar_repo() -> None:
    congelar.verificar_congelado(RAIZ)
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", "scripts/exploracion", PRUEBAS, str(POSICIONES.relative_to(RAIZ))).strip():
        raise RuntimeError(f"hay cambios sin confirmar en el duelo o su código: {sucio}")


def hash_del_codigo() -> str:
    return hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()


def hash_de_corrida(cfg: dict, desc: dict, entrada: dict):
    comun = {"codigo": hash_del_codigo(), "plataforma": desc, "entrada": entrada, **{k: cfg[k] for k in ("modelo", "revision", "dtype", "plantilla", "e")}}
    return lambda c: hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona}, sort_keys=True).encode()).hexdigest()[:16]


def en_gpu(orden: str, max_minutos: float) -> int:
    from memoria_interna.ejecucion import filtro_de, plantilla_de

    cfg = ce.config()
    comprobar_repo()
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc, versiones = entorno.descripcion(), entorno.versiones()
    if difs := congelar.diferencias_de_maquina(*reanudacion.oficial(RAIZ), desc, versiones):
        raise RuntimeError(f"la máquina no es la oficial: {difs}")
    SALIDA.mkdir(parents=True, exist_ok=True)
    maquina = {"plataforma": desc, "versiones": versiones, "hora_utc": limites.ahora_utc()}
    if orden in ("tiempos", "selector"):
        import duelo_tiempos as dt

        r = dt.medir_selector(cl.SALIDA) if orden == "selector" else dt.medir_real(plantilla_de(cfg["plantilla"]), cl.SALIDA)
        (SALIDA / f"{orden}.json").write_text(json.dumps(r | maquina, indent=1))
        return 0
    reparto, huella = cp.cargar_seleccion(cl.SALIDA, cl.huellas_de_entrada())
    entrada = {"seleccion": huella, "notas": pe.sha256(POSICIONES)}
    if orden == "examen":
        cp.exigir_controles(SALIDA, hash_del_codigo(), huella)
    d = Duelo(*modelos.cargar_real(), plantilla_de(cfg["plantilla"]), pe.leer(lp.CANDIDATAS), reparto, notas_elegidas(), filtro_de(ConfigE.desde_json(cfg["e"])))
    faltan = ce.correr(d, CONTROLES if orden == "controles" else EXAMEN, SALIDA, hash_de_corrida(cfg, desc, entrada), limites.Reloj(max_minutos), desc["gpu"])
    print(f"{orden}: faltan {faltan}; hueco {d.hueco}; pico de VRAM {limites.vram_pico_gb():.1f} GB", flush=True)
    if faltan or orden == "examen":
        return 10 if faltan else 0
    r = controles(d, SALIDA, cl.SALIDA)
    pasa = all(x["pasa"] for x in r.values())
    (SALIDA / "controles.json").write_text(json.dumps({"pasa": pasa, "codigo": hash_del_codigo(), "seleccion": huella, "notas": entrada["notas"], "hueco": d.hueco, "vm": entorno.id_vm(),
                                                       "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), **maquina, **r}, indent=1))
    print(json.dumps({"pasa": pasa, **r}, indent=1, ensure_ascii=False))
    return 0 if pasa else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["controles", "examen", "tiempos", "selector", "analizar"])
    ap.add_argument("--max-minutos", type=float, default=28.0)
    a = ap.parse_args()
    if a.orden == "analizar":
        import duelo_analisis

        return duelo_analisis.escribir(SALIDA)
    return en_gpu(a.orden, a.max_minutos)


if __name__ == "__main__":
    sys.exit(main())
