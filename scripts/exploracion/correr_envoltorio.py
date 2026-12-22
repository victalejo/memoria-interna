"""Experimento exploratorio del envoltorio (BITACORA.md, 2026-12-22). Solo d1 y d2; no toca lo congelado.

  correr_envoltorio.py tanda BLOQUE        corre lo pendiente (0 = completo, 10 = queda trabajo)
  correr_envoltorio.py verificar           controles 1 a 4; 3 si falla 1, 2 o 3
  correr_envoltorio.py estimar --tarifa U --gastadas G   20 preguntas de cada tipo; 5 si el total pasa de 8 unidades
  correr_envoltorio.py analizar            tablas y lecturas, desde los registros (no carga el modelo)

Escribe solo en resultados/exploracion-envoltorio/. En la VM se lanza con scripts/colab/lanzar_colab.sh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import envoltorio_memoria as em  # noqa: E402
import envoltorio_traza as et  # noqa: E402
from memoria_interna import brazos, congelar, entorno, evaluar, limites, modelos, personas, puntuacion, reanudacion  # noqa: E402
from memoria_interna.bloques import ConfigC, ConfigE, Trabajo  # noqa: E402

CONJUNTO = "exploracion-envoltorio"
SALIDA = RAIZ / "resultados" / CONJUNTO
PERSONAS = personas.DESARROLLO
CODIGO = ("envoltorio_memoria.py", "envoltorio_traza.py", "correr_envoltorio.py")
PRUEBAS = "tests/test_exploracion_envoltorio.py"
UNIDADES_MAX = 8.0
MUESTRA = 20


@dataclass(frozen=True)
class Corrida:
    brazo: str  # A, B, C, E0, E, B-ajena o traza (E con traza)
    persona: str
    examen: str = "T1"
    memoria: str | None = None  # M0, M1, M2
    condicion: str | None = None  # a–e

    @property
    def tipo(self) -> str:
        return "-".join(x for x in (self.brazo, self.memoria, self.condicion) if x)

    def ruta(self, salida: Path) -> Path:
        return salida / self.examen / self.tipo / f"{self.persona}.jsonl"


def _cada(brazo, memorias=(None,), condiciones=(None,), examen="T1") -> list[Corrida]:
    # por persona dentro de cada memoria, para no rehacer la memoria recortada
    return [Corrida(brazo, p, examen, m, c) for m in memorias for p in PERSONAS for c in condiciones]


BLOQUES = {
    "controles": _cada("A") + _cada("B") + _cada("C", condiciones="a") + _cada("E", ("M0",), "a") + _cada("E0", ("M0",), "a"),
    "e": _cada("E", ("M0",), "bcde") + _cada("E", ("M1", "M2"), "abcde"),
    "e0": _cada("E0", ("M0",), "b") + _cada("E0", ("M1", "M2"), "ab"),
    "c": _cada("C", condiciones="bcde") + _cada("B-ajena"),
    "t2": _cada("E", ("M1", "M2"), "a", "T2") + _cada("E0", ("M1", "M2"), "a", "T2"),
    "traza": _cada("traza", ("M0", "M1", "M2"), "a"),
}
RESTO = ("e", "e0", "c", "t2", "traza")


class Contexto:
    """Lo que hace falta para responder una pregunta en cualquier corrida, a partir de los recursos congelados."""

    def __init__(self, bases: dict, recs_c: dict, almacenes: dict, clases: dict, ids: dict, filtro, items) -> None:
        self.bases, self.recs_c, self.filtro, self.items = bases, recs_c, filtro, items
        self.m0, self.clases, self.ids = almacenes, clases, ids  # por persona; clases e ids, además, por nota
        self.hueco = {p: a.hueco for p, a in almacenes.items()}
        self._recortada: tuple = (None, None)
        self._vigente: tuple = (None, None)

    @staticmethod
    def otra(persona: str) -> str:
        a, b = PERSONAS
        return b if persona == a else a

    def memoria(self, persona: str, memoria: str):
        if memoria == "M0":
            return self.m0[persona]
        if self._recortada[0] != (persona, memoria):
            self._recortada = (None, None)  # suelta la anterior antes de crear la nueva
            self._recortada = ((persona, memoria), em.recortar(self.m0[persona], self.clases[persona], em.QUITAR[memoria]))
        return self._recortada[1]

    def almacen(self, c: Corrida, item):
        """Memoria de esa pregunta en esa condición, con el hueco de M0 de la persona de la pregunta."""
        otra = self.otra(c.persona)
        quitar = ("propia", frozenset())
        if c.condicion != "a":  # en T2 (solo «a») hay preguntas sin nota
            quitar = em.quitadas(c.condicion, item.id_nota, self.bases[c.persona].textos, self.bases[otra].textos)
        clave = (c.persona, c.memoria, *quitar)
        if self._vigente[0] != clave:
            self._vigente = (None, None)
            origen = c.persona if quitar[0] == "propia" else otra
            self._vigente = (clave, em.sin_notas_con_hueco(self.memoria(origen, c.memoria), quitar[1], self.hueco[c.persona]))
        return self._vigente[1]

    def recursos(self, c: Corrida, item) -> tuple[str, brazos.Recursos, dict]:
        """(brazo congelado que responde, sus recursos, datos extra del registro)."""
        base, otra = self.bases[c.persona], self.otra(c.persona)
        if c.brazo in ("A", "B"):
            return c.brazo, base, {}
        if c.brazo == "B-ajena":  # la nota ajena ocupa el sitio de la nota exacta del brazo B
            ajena = em.nota_ajena(item.id, item.id_nota, self.bases[otra].textos, base.semilla)
            return "B", replace(base, textos={item.id_nota: self.bases[otra].textos[ajena]}), {"nota_ajena": ajena}
        if c.brazo == "C":
            origen, quitar = em.quitadas(c.condicion, item.id_nota, base.textos, self.bases[otra].textos)
            rec = self.recs_c[c.persona if origen == "propia" else otra]
            return "C", replace(rec, buscador=rec.buscador.sin(quitar)) if quitar else rec, {"n_notas": len(rec.textos) - len(quitar)}
        al = self.almacen(c, item)
        extra = {"n_notas": len(al.notas), "tokens_memoria": al.total_tokens(), "hueco": al.hueco}
        brazo = "E0" if c.brazo == "E0" else "E"
        return brazo, replace(base, almacen=al, filtro=self.filtro if brazo == "E" else None), extra

    def traza(self, c: Corrida, item, al) -> et.Traza:
        quitar = em.QUITAR[c.memoria]
        cl = {n.id: em.clases_recortadas(self.clases[c.persona][n.id], quitar) for n in al.notas}
        ids = {n.id: [x for x, y in zip(self.ids[c.persona][n.id], self.clases[c.persona][n.id].tolist()) if y not in quitar]
               for n in al.notas}
        return et.preparar(al, cl, ids, item.id_nota)

    def responder(self, c: Corrida, item) -> dict:
        brazo, rec, extra = self.recursos(c, item)
        if c.brazo == "traza":
            traza = self.traza(c, item, rec.almacen)
            with et.trazar(traza):
                r = brazos.responder(brazo, item, rec)
            extra |= {"proporciones": et.proporciones(traza), "capas": traza.capas}
        else:
            r = brazos.responder(brazo, item, rec)
        if r.recuperadas is not None:
            extra["recuperadas"] = list(r.recuperadas)
        return {"item_id": item.id, "brazo": c.brazo, "memoria": c.memoria, "condicion": c.condicion, "persona": item.persona,
                "examen": item.examen, "correcta": item.correcta, "elegido": r.indice, "acierto": r.indice == item.correcta,
                "logprobs": list(r.logprobs), "tokens_prompt": r.tokens_prompt, "latencia_ms": r.latencia_ms, **extra}


def correr(ctx: Contexto, corridas, salida: Path, hash_, reloj, gpu: str | None = None, limite: int | None = None) -> int:
    """Corre lo pendiente y devuelve cuántas preguntas faltan. Un registro por pregunta; se reanuda por `item_id`."""
    faltan = 0
    for c in corridas:
        ruta = c.ruta(salida)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        evaluar.avance(ruta, hash_(c))  # falla si hay registros de otra configuración; quita una línea a medias
        hechas = {json.loads(l)["item_id"] for l in ruta.read_text().splitlines()} if ruta.exists() else set()
        pendientes = [i for i in ctx.items(c)[:limite] if i.id not in hechas]
        with ruta.open("a", encoding="utf-8") as f:
            for n, item in enumerate(pendientes):
                if reloj.agotado():
                    faltan += len(pendientes) - n
                    break
                t = time.perf_counter()
                r = ctx.responder(c, item)
                f.write(json.dumps(r | {"seg": time.perf_counter() - t, "config": hash_(c), "gpu": gpu, "hora": limites.ahora_utc()}) + "\n")
                f.flush()
                limites.verificar_vram()
    return faltan


# --- controles ---


def comparar_con_oficial(nuevos: list[dict], oficiales: list[dict]) -> dict:
    """Control 1 para un brazo: misma opción y diferencia ≤ 1e-4 en las 400, y calculado después que lo oficial."""
    a, b = {r["item_id"]: r for r in oficiales}, {r["item_id"]: r for r in nuevos}
    if len(oficiales) != 400 or len(nuevos) != 400 or len(a) != 400 or set(a) != set(b):
        raise ValueError(f"se esperaban las mismas 400 preguntas y hay {len(oficiales)} oficiales y {len(nuevos)} nuevas")
    difs = {i: reanudacion._diferencia(a[i]["logprobs"], b[i]["logprobs"]) for i in a}
    distintas = sorted(i for i in a if a[i]["elegido"] != b[i]["elegido"])
    despues = min(r["hora"] for r in nuevos) > max(r["hora"] for r in oficiales)
    return {"n": len(a), "misma_opcion": len(a) - len(distintas), "dif_max": max(difs.values()),
            "identicas": sum(d == 0 for d in difs.values()), "calculado_despues": despues,
            "pasa": not distintas and max(difs.values()) <= reanudacion.TOLERANCIA and despues}


def leer(c: Corrida, salida: Path = SALIDA) -> list[dict]:
    return [json.loads(l) for l in c.ruta(salida).read_text().splitlines() if l.strip()]


def _trabajo_oficial(c: Corrida, cfg: dict) -> Trabajo:
    return Trabajo(c.brazo, c.persona, c.examen, cfg["plantilla"], ConfigC.desde_nombre(cfg["c"]) if c.brazo == "C" else None,
                   config_e=ConfigE.desde_json(cfg["e"]) if c.brazo == "E" else None)


def oficiales(c: Corrida, cfg: dict) -> list[dict]:
    """Registros oficiales de desarrollo, leídos del commit y no del disco."""
    ruta = _trabajo_oficial(c, cfg).ruta(RAIZ, "desarrollo").relative_to(RAIZ)
    return [json.loads(l) for l in congelar._git(RAIZ, "show", f"HEAD:{ruta.as_posix()}").splitlines() if l.strip()]


def control_estructura(ctx: Contexto) -> dict:
    """Control 2 sobre las memorias reales (el del modelo diminuto va en las pruebas)."""
    fallos = []
    for p in PERSONAS:
        m0 = ctx.m0[p]
        igual = em.recortar(m0, ctx.clases[p], em.QUITAR["M0"])
        if igual.notas != m0.notas or igual.hueco != m0.hueco or not _iguales(igual, m0, slice(None), slice(None)):
            fallos.append(f"{p}: quitar cero columnas no da M0")
        primera = m0.notas[0].id
        quitar = {n.id for n in m0.notas if em.tema(n.id) == em.tema(primera)}
        for m in em.QUITAR:
            r = em.sin_notas_con_hueco(ctx.memoria(p, m), quitar, m0.hueco)
            if r.hueco != m0.hueco or quitar & {n.id for n in r.notas} or len(r.notas) != len(m0.notas) - len(quitar):
                fallos.append(f"{p} {m}: notas o hueco")
            origen = {n.id: n for n in m0.notas}
            col = torch.cat([torch.tensor([origen[n.id].inicio + j for j, x in enumerate(ctx.clases[p][n.id].tolist()) if x not in em.QUITAR[m]])
                             for n in r.notas]).to(m0.llaves[0].device)
            if not _iguales(r, m0, slice(None), col):
                fallos.append(f"{p} {m}: cambiaron K/V que debían quedar")
    return {"fallos": fallos, "pasa": not fallos}


def _iguales(a, b, ia, ib) -> bool:
    return all(torch.equal(x[:, ia], y[:, ib]) for x, y in zip((*a.llaves, *a.valores), (*b.llaves, *b.valores), strict=True))


def control_traza(ctx: Contexto, n: int = MUESTRA) -> dict:
    """Control 3: logits completos con traza y sin ella, bit a bit, en `n` preguntas por persona y memoria."""
    comparadas, distintas = 0, []
    for m in em.QUITAR:
        for p in PERSONAS:
            c = Corrida("traza", p, "T1", m, "a")
            for item in ctx.items(c)[:n]:
                brazo, rec, _ = ctx.recursos(c, item)
                normal = brazos.logits_ultimo(brazo, item, rec)
                with et.trazar(ctx.traza(c, item, rec.almacen)) as t:
                    trazada = brazos.logits_ultimo(brazo, item, rec)
                comparadas += 1
                if not torch.equal(normal, trazada) or not t.capas:
                    distintas.append(f"{m} {item.id}")
    return {"comparadas": comparadas, "distintas": distintas, "pasa": comparadas > 0 and not distintas}


# --- contexto real y guardas ---


def config() -> dict:
    return json.loads((RAIZ / congelar.ARCHIVO).read_text())


def comprobar_repo(cfg: dict) -> None:
    """Antes de abrir nada: lo congelado sigue igual, solo d1 y d2 (con su huella) y este código está confirmado."""
    congelar.verificar_congelado(RAIZ)
    congelar.autorizar(RAIZ, CONJUNTO, PERSONAS)  # se niega con p1–p3
    for p in PERSONAS:
        if congelar.hash_de(RAIZ / "datos" / "desarrollo" / f"{p}.json") != cfg["hashes_personas"][p]:
            raise RuntimeError(f"la huella de {p} no es la de config/congelada.json")
    sucio = congelar._git(RAIZ, "status", "--porcelain", "--", "scripts/exploracion", PRUEBAS).strip()
    if sucio:
        raise RuntimeError(f"hay cambios sin confirmar en el código del experimento: {sucio}")


def hash_del_codigo() -> str:
    h = hashlib.sha256()
    for f in CODIGO:
        h.update((Path(__file__).resolve().parent / f).read_bytes())
    return h.hexdigest()


def hash_de_corrida(cfg: dict, desc: dict):
    comun = {"codigo": hash_del_codigo(), "plataforma": desc, **{k: cfg[k] for k in ("modelo", "revision", "dtype", "plantilla", "c", "e")}}
    return lambda c: hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona, "examen": c.examen}, sort_keys=True).encode()).hexdigest()[:16]


def contexto_real(cfg: dict) -> Contexto:
    from memoria_interna.ejecucion import Ejecutor, filtro_de, items_de, unidades_de

    modelo, tok = modelos.cargar_real()
    ej, pl = Ejecutor(modelo, tok, RAIZ), cfg["plantilla"]
    bases = {p: ej.recursos(Trabajo("A", p, "T1", pl)) for p in PERSONAS}
    recs_c = {p: ej.recursos(Trabajo("C", p, "T1", pl, ConfigC.desde_nombre(cfg["c"]))) for p in PERSONAS}
    cl = {p: {u.id: em.clasificar(tok, u.preferencia) for u in unidades_de(p, RAIZ)} for p in PERSONAS}
    memo: dict = {}

    def items(c: Corrida):
        clave = (c.persona, c.examen)
        if clave not in memo:
            memo[clave] = items_de(Trabajo("A", c.persona, c.examen, pl), RAIZ)
        return memo[clave]

    return Contexto(bases, recs_c, {p: ej.almacen(p, pl) for p in PERSONAS},
                    {p: {i: x[1] for i, x in d.items()} for p, d in cl.items()}, {p: {i: x[0] for i, x in d.items()} for p, d in cl.items()},
                    filtro_de(ConfigE.desde_json(cfg["e"])), items)


def escribir(nombre: str, datos: dict) -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / nombre).write_text(json.dumps(datos | {"hora_utc": limites.ahora_utc(), "vm": entorno.id_vm()}, indent=1))


def exigir_controles(codigo: str) -> None:
    ruta = SALIDA / "controles.json"
    r = json.loads(ruta.read_text()) if ruta.exists() else {}
    if r.get("pasa") is not True or r.get("codigo") != codigo:
        raise RuntimeError("los controles no han pasado con este código: no se corre nada más")
    if r["vm"] != entorno.id_vm():
        raise RuntimeError("los controles pasaron en otra VM: hay que repetirlos en esta")


def verificar(ctx: Contexto, cfg: dict, desc: dict) -> int:
    difs = congelar.diferencias_de_maquina(*reanudacion.oficial(RAIZ), desc, entorno.versiones())
    uno = {}
    for tipo in dict.fromkeys(c.tipo for c in BLOQUES["controles"]):
        cs = [c for c in BLOQUES["controles"] if c.tipo == tipo]
        uno[tipo] = comparar_con_oficial([r for c in cs for r in leer(c)], [r for c in cs for r in oficiales(c, cfg)])
    pruebas = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", PRUEBAS], cwd=RAIZ, capture_output=True, text=True,
                             env=os.environ | {"MEMORIA_DISPOSITIVO": os.environ.get("MEMORIA_DISPOSITIVO", "cpu")})
    dos = control_estructura(ctx) | {"pytest": pruebas.stdout.strip().splitlines()[-1:], "pytest_codigo": pruebas.returncode}
    dos["pasa"] = dos["pasa"] and pruebas.returncode == 0
    tres = control_traza(ctx)
    cuatro = {p: em.diferencias_del_prefijo(ctx.m0[p], ctx.clases[p], ctx.ids[p]) for p in PERSONAS}
    largas = {f"{p} con notas de {ctx.otra(p)}": {"hueco": ctx.hueco[p], "mas_largas": em.mas_largas(ctx.m0[ctx.otra(p)], ctx.hueco[p])} for p in PERSONAS}
    pasa = not difs and all(x["pasa"] for x in uno.values()) and dos["pasa"] and tres["pasa"]
    escribir("controles.json", {"pasa": pasa, "codigo": hash_del_codigo(), "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(),
                                "plataforma": desc, "versiones": entorno.versiones(), "diferencias_de_maquina": difs, "control_1": uno,
                                "control_2": dos, "control_3": tres, "control_4": cuatro, "ajenas_mas_largas_que_el_hueco": largas})
    print(json.dumps({"pasa": pasa, "maquina": difs, "1": uno, "2": dos, "3": tres, "largas": largas}, indent=1, ensure_ascii=False))
    return 0 if pasa else 3


def proyectar(segundos: dict[str, float], pendientes: dict[str, int], tarifa: float, gastadas: float) -> dict:
    """Unidades totales: lo gastado más lo pendiente de cada tipo a su tiempo medio."""
    horas = sum(segundos[t] * n for t, n in pendientes.items()) / 3600
    total = gastadas + horas * tarifa
    return {"horas_restantes": horas, "unidades_restantes": horas * tarifa, "unidades_totales": total, "tope": UNIDADES_MAX,
            "sigue": total <= UNIDADES_MAX}


def estimar(ctx: Contexto, hash_, gpu, reloj, tarifa: float, gastadas: float) -> int:
    corridas = [c for b in RESTO for c in BLOQUES[b]]
    muestra = [c for c in corridas if c.persona == PERSONAS[0]]
    if correr(ctx, muestra, SALIDA, hash_, reloj, gpu, MUESTRA):
        return 10
    seg = {(c.examen, c.tipo): sum(r["seg"] for r in leer(c)[:MUESTRA]) / MUESTRA for c in muestra}
    faltan = {(c.examen, c.tipo): 0 for c in corridas}
    for c in corridas:
        faltan[c.examen, c.tipo] += len(ctx.items(c)) - (len(leer(c)) if c.ruta(SALIDA).exists() else 0)
    r = proyectar(seg, faltan, tarifa, gastadas) | {"segundos_por_pregunta": {" ".join(k): v for k, v in seg.items()}, "pendientes": sum(faltan.values()),
                                                    "tarifa_por_hora": tarifa, "gastadas": gastadas}
    escribir("estimacion.json", r)
    print(json.dumps(r, indent=1))
    return 0 if r["sigue"] else 5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["tanda", "verificar", "estimar", "analizar"])
    ap.add_argument("bloque", nargs="?", choices=sorted(BLOQUES))
    ap.add_argument("--max-minutos", type=float, default=28.0)
    ap.add_argument("--tarifa", type=float, help="unidades por hora, de `colab usage`")
    ap.add_argument("--gastadas", type=float, help="unidades gastadas ya en esta sesión")
    a = ap.parse_args()
    if (a.orden == "tanda") != (a.bloque is not None) or (a.orden == "estimar" and None in (a.tarifa, a.gastadas)):
        ap.error("`tanda` necesita un bloque; `estimar`, --tarifa y --gastadas")
    cfg = config()
    if a.orden == "analizar":
        import envoltorio_analisis

        return envoltorio_analisis.escribir(SALIDA, cfg)
    comprobar_repo(cfg)
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc = entorno.descripcion()
    if a.orden == "estimar" or (a.orden == "tanda" and a.bloque != "controles"):
        exigir_controles(hash_del_codigo())
    ctx, hash_, reloj = contexto_real(cfg), hash_de_corrida(cfg, desc), limites.Reloj(a.max_minutos)
    if a.orden == "verificar":
        return verificar(ctx, cfg, desc)
    if a.orden == "estimar":
        return estimar(ctx, hash_, desc["gpu"], reloj, a.tarifa, a.gastadas)
    faltan = correr(ctx, BLOQUES[a.bloque], SALIDA, hash_, reloj, desc["gpu"])
    print(f"{a.bloque}: faltan {faltan}; pico de VRAM {limites.vram_pico_gb():.1f} GB")
    return 10 if faltan else 0


if __name__ == "__main__":
    sys.exit(main())
