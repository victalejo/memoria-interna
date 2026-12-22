"""Diagnóstico de lectura (BITACORA.md, 2026-12-22): ¿E no encuentra la nota o no sabe leerla? No toca lo congelado.

  correr_lectura.py comprobar     comprobación automática de lectura/candidatas.json (1 si algo falla)
  correr_lectura.py ciegas        escribe la copia para la revisión y, aparte, su clave
  correr_lectura.py seleccionar   sortea los 160 de las memorias; B con el primer orden decide por cuáles se pregunta
  correr_lectura.py controles     A, B, E0-1-justo y E0-1, y comprobación de las memorias; 3 si algo falla
  correr_lectura.py examen        C, E-200, E-1, E-10-azar, E-50-azar, E-10-C y E0-10-C
  correr_lectura.py analizar      métricas y lecturas, desde los registros (no carga el modelo)

Las tres del medio cargan Gemma y son reanudables: 0 = completo, 10 = queda trabajo, 4 = menos de 100 pares por preguntar.
Escribe solo en resultados/exploracion-diagnostico-lectura/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_envoltorio as ce  # noqa: E402
import correr_pares as cp  # noqa: E402
import envoltorio_memoria as em  # noqa: E402
import lectura_preguntas as lp  # noqa: E402
import pares_examen as pe  # noqa: E402
from correr_pares import Corrida, leer  # noqa: E402
from memoria_interna import brazos, congelar, entorno, limites, modelos, reanudacion  # noqa: E402
from memoria_interna.bloques import ConfigC, ConfigE  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-diagnostico-lectura"
CODIGO = ("lectura_preguntas.py", "correr_lectura.py", *cp.CODIGO)
PRUEBAS = "tests/test_exploracion_lectura.py"
IGUAL_MIN = 0.99  # E0-1-justo elige lo mismo que B
JUSTO = "E0-1-justo"  # la única corrida con otro hueco: el largo de su propia nota
CONTROLES = cp._cada("A", "B", JUSTO, "E0-1")
EXAMEN = cp._cada("C", "E-200", "E-1", "E-10-azar", "E-50-azar", "E-10-C", "E0-10-C")


class Lectura(cp.Examen):
    """Las dos personas espejo del examen de pares, con memorias reducidas por pregunta y el mismo hueco, salvo en E0-1-justo."""

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.preguntas = frozenset(self.reparto["preguntas"])

    def items(self, c: Corrida):
        return tuple(i for i in super().items(c) if i.id_nota in self.preguntas)

    def notas(self, tipo: str, item, rec: brazos.Recursos) -> list[str]:
        """Ids que quedan en la memoria de esa pregunta."""
        cual = tipo.split("-", 1)[1]
        if cual == "10-C":  # lo que trae el buscador congelado, esté o no la exacta
            return list(brazos._recuperadas(item, rec))
        return lp.al_azar(item.id_nota, rec.textos, {"200": len(rec.textos), "1": 1, "1-justo": 1, "10-azar": 10, "50-azar": 50}[cual])

    def recursos(self, c: Corrida, item) -> tuple[str, brazos.Recursos, dict]:
        if c.tipo in ("A", "B", "C", "E-sin"):  # E-sin solo lo usa el control de las personas
            return super().recursos(c, item)
        rec = self.recs[c.persona]
        notas = self.notas(c.tipo, item, rec)
        al = em.sin_notas_con_hueco(rec.almacen, set(rec.textos) - set(notas), self.hueco)
        if c.tipo == JUSTO:
            al = replace(al, hueco=al.total_tokens())
        extra = {"n_notas": len(al.notas), "tokens_memoria": al.total_tokens(), "hueco": al.hueco, "trae_la_nota": item.id_nota in notas}
        if len(notas) <= 50:
            extra["notas"] = notas
        return c.tipo.split("-")[0], replace(rec, almacen=al), extra


# --- selección: solo registros de B ---


def cerrar_seleccion(datos: dict, sorteados: list[str], aprobados: int, salida: Path, huellas: dict) -> bool:
    """Guarda las memorias, los pares por los que se pregunta y el SHA-256. False si quedan menos de 100."""
    aciertos = {(r["par"], c.persona): r["acierto"] for c in cp.SELECCION for r in leer(c, salida)}
    preguntas = lp.preguntas(sorteados, aciertos)
    ambas = sum(all(aciertos[i, m] for m in pe.MITADES) for i in sorteados)
    print(f"pares aprobados {aprobados}; en las memorias {len(sorteados)}; B acierta las dos mitades en {ambas}")
    if preguntas is None:
        return False
    ruta = salida / "seleccion.json"
    ruta.write_text(pe.volcar({"semilla": lp.SEMILLA, "huellas": huellas, "aprobados": aprobados, "b_acierta_las_dos": ambas,
                               "preguntas": preguntas, **pe.repartir(datos, sorteados)}))
    (salida / "seleccion.sha256").write_text(pe.sha256(ruta) + "\n")
    print(f"se pregunta por {len(preguntas)} pares; SHA-256 {pe.sha256(ruta)}")
    return True


# --- controles ---


def control_a(regs: dict[str, list[dict]]) -> dict:
    a, b = ({r["par"]: r for r in regs[p]} for p in pe.PERSONAS)
    exactos = sum(a[i]["acierto"] and b[i]["acierto"] for i in a)
    distintas = sum(a[i]["elegido"] != b[i]["elegido"] for i in a)
    return {"pares": len(a), "pares_exactos": exactos, "respuestas_distintas": distintas, "pasa": bool(a) and set(a) == set(b) and not exactos}


def control_justo(e0: list[dict], b: list[dict]) -> dict:
    """La nota exacta sola, en memoria, sin filtro y con el hueco de su largo, tiene que dar la misma opción que como texto."""
    x, y = ({r["item_id"]: r for r in regs} for regs in (e0, b))
    if set(x) != set(y) or not x:
        raise ValueError("E0-1-justo y B no tienen las mismas preguntas")
    distintas = sorted(i for i in x if x[i]["elegido"] != y[i]["elegido"])
    igual = 1 - len(distintas) / len(x)
    return {"preguntas": len(x), "misma_opcion": igual, "distintas": distintas,
            "dif_max": max(reanudacion._diferencia(x[i]["logprobs"], y[i]["logprobs"]) for i in x), "pasa": igual >= IGUAL_MIN}


def control_memorias(ex: Lectura) -> dict:
    """Sobre las memorias reales: cada corrida conserva las notas previstas, sin cambiarlas, y el mismo hueco salvo E0-1-justo."""
    fallos = list(cp.control_personas(ex)["fallos"])
    pares = list(zip(*(ex.items(Corrida("E-1", p)) for p in pe.PERSONAS)))
    for items in (pares[0], pares[len(pares) // 2], pares[-1]):
        vistas = {}
        for p, item in zip(pe.PERSONAS, items):
            al = ex.recs[p].almacen
            sitio = {n.id: n for n in al.notas}
            for t in (c.tipo for c in CONTROLES + EXAMEN if c.persona == p and c.tipo.startswith("E")):
                _, rec, extra = ex.recursos(Corrida(t, p), item)
                m = rec.almacen
                columnas = [j for n in m.notas for j in range(sitio[n.id].inicio, sitio[n.id].fin)]
                esperadas = {"200": 200, "1": 1, "50": 50, "10": 10}[t.split("-")[1]]
                hueco = m.total_tokens() if t == JUSTO else ex.hueco
                if len(m.notas) != esperadas or m.hueco != hueco or not ce._iguales(m, al, slice(None), columnas):
                    fallos.append(f"{p} {t} {item.id_nota}: notas, hueco o K/V")
                if not t.endswith("C") and not extra["trae_la_nota"]:
                    fallos.append(f"{p} {t} {item.id_nota}: falta la nota exacta")
                vistas[p, t] = {n.id for n in m.notas}
        a, b = pe.PERSONAS
        if any(vistas[a, t] != vistas[b, t] for t in ("E-10-azar", "E-50-azar")) or not vistas[a, "E-1"] < vistas[a, "E-10-azar"] < vistas[a, "E-50-azar"]:
            fallos.append(f"{items[0].id_nota}: los conjuntos al azar no son anidados o cambian entre personas")
    return {"fallos": fallos, "pasa": not fallos}


# --- guardas y contexto real ---


def huellas_de_entrada() -> dict:
    if not lp.RECHAZADOS.exists():
        raise RuntimeError("falta lectura/rechazados.json: la revisión tiene que cerrar antes de correr nada")
    return {f.name: pe.sha256(f) for f in (lp.CANDIDATAS, lp.RECHAZADOS)}


def aprobados_de(datos: dict) -> list[str]:
    fuera = pe.rechazados(datos, pe.leer(lp.RECHAZADOS)["rechazados"], pe.leer(lp.CLAVE))
    return [p["id"] for p in datos["pares"] if p["id"] not in fuera]


def comprobar_repo() -> None:
    congelar.verificar_congelado(RAIZ)
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", "scripts/exploracion", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar en el diagnóstico o su código: {sucio}")


def hash_del_codigo() -> str:
    return hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()


def hash_de_corrida(cfg: dict, desc: dict, entrada: dict):
    comun = {"codigo": hash_del_codigo(), "plataforma": desc, "entrada": entrada,
             **{k: cfg[k] for k in ("modelo", "revision", "dtype", "plantilla", "c", "e")}}
    return lambda c: hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona}, sort_keys=True).encode()).hexdigest()[:16]


def lectura_real(cfg: dict, datos: dict, reparto: dict) -> Lectura:
    from memoria_interna.ejecucion import Ejecutor, filtro_de, plantilla_de

    modelo, tok = modelos.cargar_real()
    c = ConfigC.desde_nombre(cfg["c"])
    return Lectura(modelo, tok, plantilla_de(cfg["plantilla"]), datos, reparto, Ejecutor(modelo, tok, RAIZ).codificador(c), c.n,
                   filtro_de(ConfigE.desde_json(cfg["e"])))


def en_gpu(orden: str, max_minutos: float) -> int:
    cfg, datos = ce.config(), pe.leer(lp.CANDIDATAS)
    comprobar_repo()
    entrada, aprobados = huellas_de_entrada(), aprobados_de(datos)
    sorteados = lp.sortear(aprobados)
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc = entorno.descripcion()
    if difs := cp.diferencias_de_maquina(reanudacion.oficial(RAIZ), desc, entorno.versiones()):
        raise RuntimeError(f"la máquina no es la declarada: {difs}")
    reloj = limites.Reloj(max_minutos)
    if orden == "seleccionar":
        from memoria_interna.ejecucion import plantilla_de

        if (SALIDA / "seleccion.json").exists():
            cp.cargar_seleccion(SALIDA, entrada)
            print("la selección ya está guardada")
            return 0
        ctx = cp.Seleccion(*modelos.cargar_real(), plantilla_de(cfg["plantilla"]), datos, sorteados)
        if faltan := ce.correr(ctx, cp.SELECCION, SALIDA, hash_de_corrida(cfg, desc, entrada), reloj, desc["gpu"]):
            print(f"selección: faltan {faltan}")
            return 10
        return 0 if cerrar_seleccion(datos, sorteados, len(aprobados), SALIDA, entrada) else 4
    reparto, huella = cp.cargar_seleccion(SALIDA, entrada)
    if orden == "examen":
        cp.exigir_controles(SALIDA, hash_del_codigo(), huella)
    ex, hash_ = lectura_real(cfg, datos, reparto), hash_de_corrida(cfg, desc, entrada | {"seleccion": huella})
    faltan = ce.correr(ex, CONTROLES if orden == "controles" else EXAMEN, SALIDA, hash_, reloj, desc["gpu"])
    print(f"{orden}: faltan {faltan}; pico de VRAM {limites.vram_pico_gb():.1f} GB")
    if faltan or orden == "examen":
        return 10 if faltan else 0
    regs = {t: [r for p in pe.PERSONAS for r in leer(Corrida(t, p), SALIDA)] for t in ("B", JUSTO)}
    r = {"A": control_a({p: leer(Corrida("A", p), SALIDA) for p in pe.PERSONAS}), JUSTO: control_justo(regs[JUSTO], regs["B"]),
         "memorias": control_memorias(ex)}
    pasa = all(x["pasa"] for x in r.values())
    (SALIDA / "controles.json").write_text(json.dumps(
        {"pasa": pasa, "codigo": hash_del_codigo(), "seleccion": huella, "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), "hueco": ex.hueco,
         "plataforma": desc, "versiones": entorno.versiones(), "vm": entorno.id_vm(), "hora_utc": limites.ahora_utc(), **r}, indent=1))
    print(json.dumps({"pasa": pasa, **r}, indent=1, ensure_ascii=False))
    return 0 if pasa else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["comprobar", "ciegas", "seleccionar", "controles", "examen", "analizar"])
    ap.add_argument("--max-minutos", type=float, default=28.0)
    a = ap.parse_args()
    if a.orden == "analizar":
        import lectura_analisis

        return lectura_analisis.escribir(SALIDA)
    if a.orden not in ("comprobar", "ciegas"):
        return en_gpu(a.orden, a.max_minutos)
    datos = pe.leer(lp.CANDIDATAS)
    r = lp.comprobar(datos, pe.leer(pe.CANDIDATAS))
    print(json.dumps(r, indent=1, ensure_ascii=False))
    if r["por_par"] or r["generales"]:
        return 1
    if a.orden == "ciegas":
        entradas, clave = pe.copia_ciega(datos)
        lp.CIEGAS.write_text(pe.volcar(entradas), encoding="utf-8")
        lp.CLAVE.write_text(pe.volcar(clave), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
