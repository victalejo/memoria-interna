"""Examen de pares opuestos (BITACORA.md, 2026-12-22). No abre a ninguna persona de PrefEval; no toca lo congelado.

  correr_pares.py comprobar     comprobación automática de candidatas.json (1 si algo falla)
  correr_pares.py ciegas        escribe la copia para la revisión y, aparte, su clave
  correr_pares.py seleccionar   B con el primer orden en los pares aprobados; elige 160 y guarda la lista y su SHA-256
  correr_pares.py controles     A y B-ajena, y comprobación de las dos memorias; 3 si algo falla
  correr_pares.py examen        B, C, C sin la nota exacta, E y E sin la nota exacta
  correr_pares.py analizar      métricas y lecturas, desde los registros (no carga el modelo)

Las tres del medio cargan Gemma y son reanudables: 0 = completo, 10 = queda trabajo, 4 = quedan menos de 160 pares.
Escribe solo en resultados/exploracion-examen-pares/. En la VM se lanza con scripts/colab/lanzar_colab.sh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_envoltorio as ce  # noqa: E402
import envoltorio_memoria as em  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import brazos, congelar, entorno, limites, modelos, reanudacion  # noqa: E402
from memoria_interna.bloques import ConfigC, ConfigE  # noqa: E402

SALIDA = RAIZ / "resultados" / "exploracion-examen-pares"
CODIGO = ("pares_examen.py", "correr_pares.py", "correr_envoltorio.py", "envoltorio_memoria.py", "envoltorio_traza.py")
PRUEBAS = "tests/test_exploracion_pares.py"
GPUS = ("L4", "A100", "RTX PRO 6000")  # la primera disponible (BITACORA.md); todo el examen, en la misma


@dataclass(frozen=True)
class Corrida:
    tipo: str  # seleccion, A, B, B-ajena, C, C-sin, E, E-sin
    persona: str  # una persona espejo; en la selección, la mitad «x» o «y»

    def ruta(self, salida: Path) -> Path:
        return salida / self.tipo / f"{self.persona}.jsonl"


def _cada(*tipos) -> list[Corrida]:
    return [Corrida(t, p) for t in tipos for p in pe.PERSONAS]


SELECCION = [Corrida("seleccion", m) for m in pe.MITADES]
CONTROLES = _cada("A", "B-ajena")
EXAMEN = _cada("B", "C", "C-sin", "E", "E-sin")


class Seleccion:
    """Responde B con el primer orden de opciones. No tiene acceso ni a C ni a E."""

    def __init__(self, modelo, tok, plantilla, datos: dict, aprobados) -> None:
        self.datos, self.aprobados = datos, frozenset(aprobados)
        textos = {m: {p["id"]: p[f"nota_{m}"] for p in datos["pares"] if p["id"] in self.aprobados} for m in pe.MITADES}
        base = brazos.preparar(modelo, tok, plantilla, (), brazos=set(), semilla=pe.SEMILLA)
        self.recs = {m: replace(base, textos=t) for m, t in textos.items()}

    def items(self, c: Corrida):
        return pe.items_seleccion(self.datos, self.aprobados, c.persona)

    def responder(self, c: Corrida, item) -> dict:
        return registro(c, item, brazos.responder("B", item, self.recs[c.persona]))


class Examen:
    """Las dos personas espejo. C y E son las congeladas; el hueco es el mayor de las dos memorias, siempre el mismo."""

    def __init__(self, modelo, tok, plantilla, datos: dict, reparto: dict, codificador, n_notas_c: int, filtro) -> None:
        self.datos, self.reparto = datos, reparto
        notas = {p: pe.notas_de(datos, reparto, p) for p in pe.PERSONAS}
        self.recs = {p: brazos.preparar(modelo, tok, plantilla, us, brazos={"C", "E"}, semilla=pe.SEMILLA, filtro=filtro, n_notas_c=n_notas_c,
                                        codificar_docs=codificador.documentos, codificar_consulta=codificador.consulta) for p, us in notas.items()}
        self.hueco = max(r.almacen.hueco for r in self.recs.values())
        self.recs = {p: replace(r, almacen=replace(r.almacen, hueco=self.hueco)) for p, r in self.recs.items()}

    def items(self, c: Corrida):
        return pe.items_examen(self.datos, self.reparto, c.persona)

    def recursos(self, c: Corrida, item) -> tuple[str, brazos.Recursos, dict]:
        """(brazo congelado que responde, sus recursos, datos extra del registro)."""
        rec, sin = self.recs[c.persona], {item.id_nota}
        if c.tipo in ("A", "B"):
            return c.tipo, rec, {}
        if c.tipo == "B-ajena":  # la nota de otro par ocupa el sitio de la nota exacta
            otro, mitad, texto = pe.nota_de_otro_par(self.datos, self.reparto, item.id_nota)
            return "B", replace(rec, textos={item.id_nota: texto}), {"nota_ajena": [otro, mitad]}
        if c.tipo in ("C", "C-sin"):
            rec = replace(rec, buscador=rec.buscador.sin(sin)) if c.tipo == "C-sin" else rec
            return "C", rec, {"n_notas": len(rec.buscador.ids)}
        if c.tipo not in ("E", "E-sin"):
            raise ValueError(f"corrida desconocida: {c.tipo!r}")
        al = em.sin_notas_con_hueco(rec.almacen, sin if c.tipo == "E-sin" else (), self.hueco)
        return "E", replace(rec, almacen=al), {"n_notas": len(al.notas), "tokens_memoria": al.total_tokens(), "hueco": al.hueco}

    def responder(self, c: Corrida, item) -> dict:
        brazo, rec, extra = self.recursos(c, item)
        return registro(c, item, brazos.responder(brazo, item, rec)) | extra


def registro(c: Corrida, item, r) -> dict:
    extra = {} if r.recuperadas is None else {"recuperadas": list(r.recuperadas)}
    return {"item_id": item.id, "par": item.id_nota, "tipo": c.tipo, "persona": c.persona, "correcta": item.correcta, "elegido": r.indice,
            "acierto": r.indice == item.correcta, "logprobs": list(r.logprobs), "tokens_prompt": r.tokens_prompt, "latencia_ms": r.latencia_ms, **extra}


def leer(c: Corrida, salida: Path) -> list[dict]:
    return [json.loads(l) for l in c.ruta(salida).read_text().splitlines() if l.strip()]


# --- selección: solo registros de B ---


def cerrar_seleccion(datos: dict, aprobados, salida: Path, huellas: dict) -> bool:
    """Elige y reparte los 160 pares y guarda la lista y su SHA-256. False si quedan menos de 160."""
    aciertos = {(r["par"], c.persona): r["acierto"] for c in SELECCION for r in leer(c, salida)}
    elegidos = pe.elegir(aprobados, aciertos)
    ambas = sum(all(aciertos[i, m] for m in pe.MITADES) for i in aprobados)
    print(f"pares aprobados {len(aprobados)}; B acierta las dos mitades en {ambas}")
    if elegidos is None:
        return False
    ruta = salida / "seleccion.json"
    ruta.write_text(pe.volcar({"semilla": pe.SEMILLA, "huellas": huellas, "aprobados": len(aprobados), "b_acierta_las_dos": ambas,
                               **pe.repartir(datos, elegidos)}))
    (salida / "seleccion.sha256").write_text(pe.sha256(ruta) + "\n")
    print(f"160 pares elegidos; SHA-256 {pe.sha256(ruta)}")
    return True


def cargar_seleccion(salida: Path, huellas: dict) -> tuple[dict, str]:
    """La lista elegida, si existe, no cambió desde que se guardó y salió de estas mismas candidatas y rechazos."""
    ruta, sello = salida / "seleccion.json", salida / "seleccion.sha256"
    if not ruta.exists() or not sello.exists():
        raise RuntimeError("no hay selección guardada: no se corre nada del examen")
    huella = pe.sha256(ruta)
    if huella != sello.read_text().strip():
        raise RuntimeError("seleccion.json no coincide con su SHA-256")
    r = pe.leer(ruta)
    if r["huellas"] != huellas:
        raise RuntimeError("la selección salió de otras candidatas u otros rechazos")
    return r, huella


# --- controles ---


def control_mitades(regs: dict[str, list[dict]]) -> dict:
    """A o B-ajena: las dos personas ven el mismo prompt, así que responden lo mismo y ningún par puede salir exacto."""
    a, b = ({r["par"]: r for r in regs[p]} for p in pe.PERSONAS)
    if set(a) != set(b) or len(a) != pe.ELEGIDOS:
        raise ValueError(f"se esperaban los mismos {pe.ELEGIDOS} pares y hay {len(a)} y {len(b)}")
    difs = [reanudacion._diferencia(a[i]["logprobs"], b[i]["logprobs"]) for i in a]
    distintas = sum(a[i]["elegido"] != b[i]["elegido"] for i in a)
    exactos = sum(a[i]["acierto"] and b[i]["acierto"] for i in a)
    return {"pares": len(a), "respuestas_distintas": distintas, "pares_exactos": exactos, "dif_max": max(difs), "pasa": not distintas and not exactos}


def control_personas(ex: Examen) -> dict:
    """Las dos memorias reales solo difieren en las notas del examen, y quitar la nota exacta no toca lo demás."""
    fallos, (a, b) = [], (ex.recs[p] for p in pe.PERSONAS)
    del_examen = {s["id"] for s in ex.reparto["pares"]}
    if list(a.textos) != list(b.textos) or {i for i in a.textos if a.textos[i] != b.textos[i]} != del_examen:
        fallos.append("las personas no difieren exactamente en las notas del examen")
    if not a.almacen.hueco == b.almacen.hueco == ex.hueco:
        fallos.append("el hueco no es el mismo")
    comunes = [i for i in a.textos if i not in del_examen]

    def columnas(al, ids):
        return torch.tensor([j for n in al.notas if n.id in ids for j in range(n.inicio, n.fin)], device=al.llaves[0].device)

    if not ce._iguales(a.almacen, b.almacen, columnas(a.almacen, set(comunes)), columnas(b.almacen, set(comunes))):
        fallos.append("las K/V del relleno difieren entre personas")
    for p in pe.PERSONAS:
        c = Corrida("E-sin", p)
        item, al = ex.items(c)[0], ex.recs[p].almacen
        sin = ex.recursos(c, item)[1].almacen
        quedan = set(ex.recs[p].textos) - {item.id_nota}
        if {n.id for n in sin.notas} != quedan or sin.hueco != ex.hueco or not ce._iguales(sin, al, slice(None), columnas(al, quedan)):
            fallos.append(f"{p}: quitar la nota exacta cambió algo más")
    return {"fallos": fallos, "pasa": not fallos}


def exigir_controles(salida: Path, codigo: str, seleccion: str) -> None:
    ruta = salida / "controles.json"
    r = json.loads(ruta.read_text()) if ruta.exists() else {}
    if r.get("pasa") is not True or r.get("codigo") != codigo or r.get("seleccion") != seleccion:
        raise RuntimeError("los controles no han pasado con este código y esta selección: no se corre nada más")
    if r["vm"] != entorno.id_vm():
        raise RuntimeError("los controles pasaron en otra VM: hay que repetirlos en esta")


# --- guardas y contexto real ---


def huellas_de_entrada() -> dict:
    if not pe.RECHAZADOS.exists():
        raise RuntimeError("falta pares/rechazados.json: la revisión tiene que cerrar antes de correr nada")
    return {f.name: pe.sha256(f) for f in (pe.CANDIDATAS, pe.RECHAZADOS)}


def aprobados_de(datos: dict) -> list[str]:
    fuera = pe.rechazados(datos, pe.leer(pe.RECHAZADOS)["rechazados"], pe.leer(pe.CLAVE))
    return [p["id"] for p in datos["pares"] if p["id"] not in fuera]


def comprobar_repo() -> None:
    congelar.verificar_congelado(RAIZ)
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", "scripts/exploracion", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar en el examen o su código: {sucio}")


def diferencias_de_maquina(oficial: tuple[dict, dict], desc: dict, versiones: dict) -> list[str]:
    """CUDA, torch y las cinco versiones tienen que ser las oficiales; la GPU, una de las declaradas para este experimento."""
    plataforma, esperadas = oficial
    gpu = desc.get("gpu") or ""
    admitida = any(g in gpu for g in GPUS)
    return congelar.diferencias_de_maquina(plataforma | {"gpu": gpu if admitida else " o ".join(GPUS)}, esperadas, desc, versiones)


def hash_del_codigo() -> str:
    return hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()


def hash_de_corrida(cfg: dict, desc: dict, entrada: dict):
    comun = {"codigo": hash_del_codigo(), "plataforma": desc, "entrada": entrada,
             **{k: cfg[k] for k in ("modelo", "revision", "dtype", "plantilla", "c", "e")}}
    return lambda c: hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona}, sort_keys=True).encode()).hexdigest()[:16]


def examen_real(cfg: dict, datos: dict, reparto: dict) -> Examen:
    from memoria_interna.ejecucion import Ejecutor, filtro_de, plantilla_de

    modelo, tok = modelos.cargar_real()
    c = ConfigC.desde_nombre(cfg["c"])
    return Examen(modelo, tok, plantilla_de(cfg["plantilla"]), datos, reparto, Ejecutor(modelo, tok, RAIZ).codificador(c), c.n,
                  filtro_de(ConfigE.desde_json(cfg["e"])))


def en_gpu(orden: str, max_minutos: float) -> int:
    cfg, datos = ce.config(), pe.leer(pe.CANDIDATAS)
    comprobar_repo()
    entrada, aprobados = huellas_de_entrada(), aprobados_de(datos)
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc = entorno.descripcion()
    if difs := diferencias_de_maquina(reanudacion.oficial(RAIZ), desc, entorno.versiones()):
        raise RuntimeError(f"la máquina no es la declarada: {difs}")
    reloj = limites.Reloj(max_minutos)
    if orden == "seleccionar":
        from memoria_interna.ejecucion import plantilla_de

        if (SALIDA / "seleccion.json").exists():
            cargar_seleccion(SALIDA, entrada)
            print("la selección ya está guardada")
            return 0
        ctx = Seleccion(*modelos.cargar_real(), plantilla_de(cfg["plantilla"]), datos, aprobados)
        if faltan := ce.correr(ctx, SELECCION, SALIDA, hash_de_corrida(cfg, desc, entrada), reloj, desc["gpu"]):
            print(f"selección: faltan {faltan}")
            return 10
        return 0 if cerrar_seleccion(datos, aprobados, SALIDA, entrada) else 4
    reparto, huella = cargar_seleccion(SALIDA, entrada)
    if orden == "examen":
        exigir_controles(SALIDA, hash_del_codigo(), huella)
    ex, hash_ = examen_real(cfg, datos, reparto), hash_de_corrida(cfg, desc, entrada | {"seleccion": huella})
    faltan = ce.correr(ex, CONTROLES if orden == "controles" else EXAMEN, SALIDA, hash_, reloj, desc["gpu"])
    print(f"{orden}: faltan {faltan}; pico de VRAM {limites.vram_pico_gb():.1f} GB")
    if faltan or orden == "examen":
        return 10 if faltan else 0
    r = {t: control_mitades({p: leer(Corrida(t, p), SALIDA) for p in pe.PERSONAS}) for t in ("A", "B-ajena")} | {"personas": control_personas(ex)}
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
        import pares_analisis

        return pares_analisis.escribir(SALIDA)
    if a.orden not in ("comprobar", "ciegas"):
        return en_gpu(a.orden, a.max_minutos)
    datos = pe.leer(pe.CANDIDATAS)
    r = pe.comprobar(datos)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    if r["por_par"] or r["generales"]:
        return 1
    if a.orden == "ciegas":
        entradas, clave = pe.copia_ciega(datos)
        pe.CIEGAS.write_text(pe.volcar(entradas), encoding="utf-8")
        pe.CLAVE.write_text(pe.volcar(clave), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
