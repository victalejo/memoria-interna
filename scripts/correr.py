"""Corre tandas reanudables y las demás órdenes de la cadena. Lanzar con scripts/lanzar.sh.

  correr.py tanda --conjunto desarrollo BLOQUE [--max-minutos 28]
  correr.py seleccionar --conjunto desarrollo plantilla|c
  correr.py tabla --conjunto desarrollo A-D
  correr.py humo-validar            (compara, bit a bit, con la referencia de la prueba de humo)

Una tanda procesa trabajos pendientes hasta agotar su reloj (nunca más de 30 minutos), escribe un
estado en resultados/<conjunto>/estado/<bloque>.json y sale con código 2 si algo falla (marcas,
memoria disponible, presupuesto, nan o inf, error); en ese caso escribe también ALERTA.txt.
"""

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
from memoria_interna import bloques, congelar, entorno, evaluar, informe, informe_e, informe_prueba, informe_prueba_md, reanudacion, regresion, seleccion
from memoria_interna import limites
from memoria_interna.limites import Reloj

RAIZ = Path(__file__).resolve().parent.parent
CONFIG = RAIZ / "config" / "desarrollo.json"


CONGELADA = RAIZ / "config" / "congelada.json"


def leer_config(conjunto: str = "desarrollo") -> dict:
    ruta = CONGELADA if conjunto == "prueba" else CONFIG
    return json.loads(ruta.read_text()) if ruta.exists() else {}


def escribir_config(**cambios) -> None:
    CONFIG.write_text(json.dumps(leer_config() | cambios, indent=2, sort_keys=True) + "\n")


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=RAIZ).stdout.strip()


def carpeta(conjunto: str) -> Path:
    return RAIZ / "resultados" / conjunto


def escribir_estado(conjunto: str, bloque: str, estado: dict) -> None:
    ruta = carpeta(conjunto) / "estado" / f"{bloque}.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(estado | {"hora_utc": limites.ahora_utc(), "vm": entorno.id_vm()}, indent=1))


def lineas(ruta: Path) -> int:
    return sum(1 for l in ruta.read_text().splitlines() if l.strip()) if ruta.exists() else 0


def pendientes(ts, conjunto: str, hash_de):
    """Trabajos incompletos. Un archivo de otra configuración (otra plataforma/GPU) lanza ValueError: no se salta."""
    from memoria_interna.ejecucion import items_de

    return [t for t in ts if evaluar.avance(t.ruta(RAIZ, conjunto), hash_de(t)) < len(items_de(t, RAIZ))]


def tanda(conjunto: str, bloque: str, max_minutos: float) -> int:
    from memoria_interna import modelos
    from memoria_interna.ejecucion import Ejecutor, items_de

    hora_inicio = limites.ahora_utc()
    entorno.fijar_hilos()
    marcas = entorno.comprobar_marcas()
    desc = entorno.descripcion()
    gpu = desc["gpu"]
    cfg = leer_config(conjunto)
    ts = bloques.trabajos(bloque, cfg)
    # en la prueba, el commit congelado: no cambia con commits de datos
    base_commit = congelar.autorizar(RAIZ, conjunto, {t.persona for t in ts}) or commit()
    if conjunto == "prueba":
        congelar.verificar_vm_y_datos(RAIZ, desc, entorno.versiones())

    def hash_de(t):
        return bloques.config_hash(t, conjunto, base_commit, desc if gpu else None)

    faltan = pendientes(ts, conjunto, hash_de)
    if not faltan:
        escribir_estado(conjunto, bloque, {"completo": True, "nuevos": 0, "pendientes": 0, "commit": base_commit,
                                           "plataforma": desc, "marcas": marcas})
        return 0
    modelo, tok = modelos.cargar_real()
    ej = Ejecutor(modelo, tok, RAIZ, cfg)
    reloj = Reloj(max_minutos)
    nuevos, pico = 0, 0.0
    for t in faltan:
        if reloj.agotado():
            break
        if conjunto == "prueba":
            registrar_extra_prueba(ej, t)
        r = evaluar.correr_tanda(
            t.brazo, items_de(t, RAIZ), ej.recursos(t), t.ruta(RAIZ, conjunto), max_minutos,
            hash_de(t), t.fase, reloj, gpu=gpu,
        )
        nuevos += r.nuevos
        pico = max(pico, r.pico_anon_gb)
    quedan = pendientes(ts, conjunto, hash_de)
    escribir_estado(conjunto, bloque, {"completo": not quedan, "nuevos": nuevos, "pendientes": len(quedan),
                                       "pico_anon_gb": pico, "pico_vram_gb": round(limites.vram_pico_gb(), 2),
                                       "commit": base_commit, "plataforma": desc, "marcas": marcas,
                                       "hora_inicio": hora_inicio})
    return 0


def registrar_extra_prueba(ej, t) -> None:
    """Datos que el informe necesita: las notas borradas por persona y lo que ocupa la memoria de E0 (solo ids y cifras)."""
    destino = carpeta("prueba")
    destino.mkdir(parents=True, exist_ok=True)
    if t.fase == "borrado":
        ruta = destino / f"borradas_{t.persona}.json"
        if not ruta.exists():
            ruta.write_text(json.dumps(sorted(ej.borradas(t.persona))))
    elif t.brazo == "E0":
        ruta = destino / f"memoria_{t.persona}.json"
        if not ruta.exists():
            alm = ej.recursos(t).almacen
            kv = RAIZ / "memoria" / f"{t.persona}__{t.plantilla}" / "kv.safetensors"
            ruta.write_text(json.dumps({"n_notas": len(alm.notas), "tokens": alm.total_tokens(),
                                        "bytes": sum(x.numel() * x.element_size() for x in (*alm.llaves, *alm.valores)),
                                        "disco_bytes": kv.stat().st_size if kv.exists() else 0}))


def completa() -> int:
    """Escribe resultados/prueba/COMPLETA si los 54 trabajos están completos. Desde entonces la prueba no se vuelve a correr."""
    from memoria_interna.ejecucion import items_de

    base_commit = congelar.verificar_congelado(RAIZ)
    cfg, desc = leer_config("prueba"), entorno.descripcion()
    congelar.verificar_vm_y_datos(RAIZ, desc, entorno.versiones())
    faltan = []
    for bloque in ("p_base", "p_borrado"):
        for t in bloques.trabajos(bloque, cfg):
            h = bloques.config_hash(t, "prueba", base_commit, desc if desc["gpu"] else None)
            if evaluar.avance(t.ruta(RAIZ, "prueba"), h) < len(items_de(t, RAIZ)):
                faltan.append(t.ruta(RAIZ, "prueba").name)
    if faltan:
        raise RuntimeError(f"faltan {len(faltan)} trabajos de la prueba: {faltan[:3]}…")
    ruta = carpeta("prueba") / "COMPLETA"
    ruta.write_text(json.dumps({"hora_utc": limites.ahora_utc(), "commit_congelado": base_commit, "plataforma": desc, "vm": entorno.id_vm()}, indent=1))
    print("prueba completa:", ruta)
    return 0


def reanudacion_cmd() -> int:
    """Puerta de reanudación: A, B, C y E en T1 de d1 recién corridos contra los oficiales. Código 3 si no pasa."""
    r = reanudacion.comparar(bloques.trabajos("reanudacion", leer_config()), RAIZ)
    r = reanudacion.con_maquina(r, reanudacion.oficial(RAIZ), entorno.descripcion(), entorno.versiones())
    r |= {"hora_utc": limites.ahora_utc(), "commit": commit(), "vm": entorno.id_vm()}
    destino = carpeta("reanudacion")
    (destino / "reanudacion.json").write_text(json.dumps(r, indent=1))
    (destino / "reanudacion.md").write_text(reanudacion.a_markdown(r))
    print(reanudacion.a_markdown(r))
    return 0 if r["pasa"] else 3


def pares() -> int:
    """Pares de notas por persona de prueba con coseno ≥ 0,8 según el codificador de C (solo conteos; no se imprime contenido)."""
    from memoria_interna.bloques import ConfigC
    from memoria_interna.ejecucion import Ejecutor, unidades_de

    congelar.verificar_congelado(RAIZ)
    congelar.verificar_vm_y_datos(RAIZ, entorno.descripcion(), entorno.versiones())
    cfg = leer_config("prueba")
    cod = Ejecutor(None, None, RAIZ).codificador(ConfigC.desde_nombre(cfg["c"]))
    out = {}
    for p in bloques.PERSONAS_PRUEBA:
        emb = cod.documentos([u.preferencia for u in unidades_de(p, RAIZ)])
        emb = emb / emb.norm(dim=1, keepdim=True)
        sim = emb @ emb.T
        n = sim.shape[0]
        arriba = sim.triu(diagonal=1)
        out[p] = {"n_notas": n, "pares": int((arriba >= 0.8).sum())}
    (carpeta("prueba") / "pares_candidatos.json").write_text(json.dumps(out, indent=1))
    print("pares candidatos:", {p: x["pares"] for p, x in out.items()})
    return 0


def tabla_prueba() -> int:
    t = informe_prueba.tabla_prueba(RAIZ)
    destino = carpeta("prueba")
    t |= {"hora_utc": limites.ahora_utc(), "plataforma_de_la_tabla": entorno.descripcion()}
    (destino / "tabla_prueba.json").write_text(json.dumps(t, indent=1, default=list))
    (destino / "tabla_prueba.md").write_text(informe_prueba_md.a_markdown_prueba(t))
    (destino / "veredicto.json").write_text(json.dumps({"veredicto": t["veredicto"], "criterios": t["criterios"],
                                                         "auc_t2": t["auc_t2"], "hora_utc": t["hora_utc"]}, indent=1, default=list))
    (destino / "INFORME.md").write_text(informe_prueba_md.a_informe(t))
    (destino / "PUNTO_DE_REVISION_4.txt").write_text("La prueba terminó. Revisar resultados/prueba/INFORME.md y tabla_prueba.md.\n")
    print("veredicto:", t["veredicto"])
    return 0


def _registros(t: bloques.Trabajo) -> list[dict]:
    ruta = t.ruta(RAIZ, "desarrollo")
    return [json.loads(l) for l in ruta.read_text().splitlines() if l.strip()]


def calibrar_e() -> int:
    """μ y σ del puntaje nativo de memoria: 20 primeras preguntas de T1 de d1 con E0. Se calibra una sola vez."""
    from memoria_interna import brazos, modelos
    from memoria_interna.bloques import Trabajo
    from memoria_interna.ejecucion import Ejecutor, items_de

    cfg = leer_config()
    if "e_mu" in cfg:
        raise RuntimeError(f"ya calibrado (mu={cfg['e_mu']}, sigma={cfg['e_sigma']}); no se vuelve a calibrar")
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    t = Trabajo("E0", "d1", "T1", cfg["plantilla"])
    items = items_de(t, RAIZ)[:20]
    modelo, tok = modelos.cargar_real()
    rec = Ejecutor(modelo, tok, RAIZ).recursos(t)
    acum: dict = {}
    for it in items:
        brazos.acumular_puntajes_de_memoria(it, rec, acum)
    mu, sigma = brazos.media_y_desviacion(acum)
    escribir_config(e_mu=mu, e_sigma=sigma)
    destino = carpeta("desarrollo")
    (destino / "ajuste_e_calibracion.json").write_text(json.dumps(
        {"preguntas": len(items), "valores": acum["n"], "mu": mu, "sigma": sigma, "hora_utc": limites.ahora_utc(),
         "plataforma": entorno.descripcion(), "commit": commit()}, indent=1))
    print(f"calibración de los umbrales: mu={mu:.4f} sigma={sigma:.4f} sobre {acum['n']} valores de {len(items)} preguntas")
    return 0


def seleccionar(que: str) -> int:
    cfg = leer_config()
    if que in ("e_s1", "e_s2", "e_s3"):
        from memoria_interna import ajuste_e

        cambios = ajuste_e.aplicar_etapa(que, RAIZ, cfg)
        escribir_config(**cambios)
        print(que, "->", json.dumps(cambios, ensure_ascii=False))
        return 0
    if que == "e":
        from memoria_interna import ajuste_e

        cambios = ajuste_e.elegir_final(RAIZ, cfg)
        escribir_config(**cambios)
        print("E elegida:", json.dumps(cambios, ensure_ascii=False))
        return 0
    if que == "plantilla":
        res = {}
        for p in [pl.nombre for pl in bloques.CANDIDATAS]:
            regs = [r for per in bloques.PERSONAS_DESARROLLO for r in _registros(bloques.Trabajo("B", per, "T1", p))]
            if len(regs) != 400:
                raise RuntimeError(f"B en T1 con la plantilla {p} tiene {len(regs)} registros y se esperaban 400")
            res[p] = regs
        elegida = seleccion.elegir_plantilla(res)
        escribir_config(plantilla=elegida, plantilla_exactitud_b_t1={p: sum(r["acierto"] for r in v) / len(v) for p, v in res.items()})
        print("plantilla elegida:", elegida)
        return 0
    plantilla = cfg["plantilla"]

    def juntar(examen: str, nombres):
        out = {}
        for n in nombres:
            c = bloques.ConfigC.desde_nombre(n)
            regs = [r for per in bloques.PERSONAS_DESARROLLO for r in _registros(bloques.Trabajo("C", per, examen, plantilla, c))]
            if len(regs) != (400 if examen == "T1" else 800):
                raise RuntimeError(f"C {n} en {examen} tiene {len(regs)} registros")
            out[n] = regs
        return out

    t1 = juntar("T1", [c.nombre for c in bloques.configs_c()])
    empate = cfg.get("c_empate")
    t2 = juntar("T2", empate) if empate else None
    elegida, empatadas = seleccion.elegir_c(t1, t2)
    if elegida is None:
        escribir_config(c=None, c_empate=empatadas)
        print("empate en T1 entre:", empatadas, "-> falta T2 de esas")
    else:
        escribir_config(c=elegida, c_empate=None, c_exactitud_t1={n: sum(r["acierto"] for r in v) / len(v) for n, v in t1.items()})
        print("configuración de C elegida:", elegida)
    return 0


def tabla_e0() -> int:
    cfg = leer_config()
    t = informe.tabla_e0(RAIZ, cfg["plantilla"], cfg["c"])
    destino = carpeta("desarrollo")
    t |= {"hora_utc": limites.ahora_utc(), "plataforma": entorno.descripcion()}
    (destino / "tabla_P1-P4_E0.json").write_text(json.dumps(t, indent=1, default=list))
    (destino / "tabla_P1-P4_E0.md").write_text(informe.a_markdown_e0(t))
    (destino / "PUNTO_DE_REVISION_P1-P4_E0.txt").write_text(
        "La cadena terminó. Revisar resultados/desarrollo/tabla_P1-P4_E0.md antes de seguir con el ajuste de E.\n")
    print((destino / "tabla_P1-P4_E0.md").read_text())
    return 0


def tabla_diag() -> int:
    cfg = leer_config()
    t = informe.tabla_diagnostico_e0(RAIZ, cfg["plantilla"])
    destino = carpeta("desarrollo")
    t |= {"hora_utc": limites.ahora_utc(), "plataforma": entorno.descripcion()}
    (destino / "tabla_diagnostico_E0.json").write_text(json.dumps(t, indent=1, default=list))
    (destino / "tabla_diagnostico_E0.md").write_text(informe.a_markdown_diagnostico(t))
    (destino / "PUNTO_DE_REVISION_diagnostico_E0.txt").write_text(
        "La cadena terminó. Revisar resultados/desarrollo/tabla_diagnostico_E0.md (secundario; no decide nada).\n")
    print((destino / "tabla_diagnostico_E0.md").read_text())
    u = t["n1_contra_b"]
    if u["superan_tolerancia"] or u["misma_opcion"] != u["items_con_margen"]:
        print(f"PARA: 1 nota difiere de B: {u['superan_tolerancia']} ítems superan {u['tolerancia']:g}, "
              f"máximo {u['dif_logprob_max']:.3g}, misma opción {u['misma_opcion']}/{u['items_con_margen']}", flush=True)
        return 1
    return 0


def tabla_ajuste() -> int:
    cfg = leer_config()
    t = informe_e.tabla_ajuste_e(RAIZ, cfg)
    destino = carpeta("desarrollo")
    t |= {"hora_utc": limites.ahora_utc(), "plataforma": entorno.descripcion()}
    (destino / "tabla_punto3_ajuste_E.json").write_text(json.dumps(t, indent=1, default=list))
    (destino / "tabla_punto3_ajuste_E.md").write_text(informe_e.a_markdown_ajuste_e(t))
    (destino / "PUNTO_DE_REVISION_3_ajuste_E.txt").write_text(
        "La cadena terminó. Revisar resultados/desarrollo/tabla_punto3_ajuste_E.md antes de congelar.\n")
    print((destino / "tabla_punto3_ajuste_E.md").read_text())
    return 0


def tabla(que: str) -> int:
    if que == "PRUEBA":
        return tabla_prueba()
    if que == "AJUSTE-E":
        return tabla_ajuste()
    if que == "DIAG":
        return tabla_diag()
    if que == "E0":
        return tabla_e0()
    cfg = leer_config()
    t = informe.tabla_desarrollo(RAIZ, cfg["plantilla"], cfg["c"], informe.reglas_de_seleccion(RAIZ))
    destino = carpeta("desarrollo")
    t |= {"hora_utc": limites.ahora_utc(), "plataforma": entorno.descripcion()}
    (destino / "tabla_A-D.json").write_text(json.dumps(t, indent=1, default=list))
    (destino / "tabla_A-D.md").write_text(informe.a_markdown(t))
    (destino / "PUNTO_DE_REVISION_A-D.txt").write_text(
        "La cadena terminó. Revisar resultados/desarrollo/tabla_A-D.md antes de seguir con E0.\n")
    print((destino / "tabla_A-D.md").read_text())
    return 0


def regresion_cmd(conjunto: str, bloque: str) -> int:
    """Puerta de regresión CPU ↔ GPU de un bloque (o de las selecciones). Código 3 si hay un desacuerdo."""
    cfg = leer_config()
    destino = carpeta(conjunto) / "regresion"
    destino.mkdir(parents=True, exist_ok=True)
    if bloque == "seleccion":
        piloto = json.loads((RAIZ / "config" / "piloto-cpu-desarrollo.json").read_text())
        r = regresion.comparar_selecciones(cfg, piloto)
        (destino / "seleccion.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        return 0  # manda la GPU; solo se reporta
    r = regresion.comparar(bloques.trabajos(bloque, cfg), RAIZ, conjunto, f"piloto-cpu/{conjunto}")
    r |= {"hora_utc": limites.ahora_utc(), "plataforma": entorno.descripcion()}
    (destino / f"{bloque}.json").write_text(json.dumps(r, indent=1))
    (destino / f"{bloque}.md").write_text(regresion.a_markdown(r, bloque))
    print(regresion.a_markdown(r, bloque))
    if not r["pasa"]:
        (carpeta(conjunto) / "ALERTA.txt").write_text(
            f"regresión {bloque}: {len(r['fallos'])} desacuerdo(s) con margen de CPU > {regresion.MARGEN_MINIMO}\n")
        return 3
    return 0


def recuperadas() -> int:
    """Recalcula las notas que C trajo en T1 (A–D no las guardaba). No carga Gemma."""
    from memoria_interna import modelos
    from memoria_interna.bloques import ConfigC
    from memoria_interna.ejecucion import Ejecutor, calcular_recuperadas, guardar_recuperadas

    cfg = leer_config()
    c = ConfigC.desde_nombre(cfg["c"])
    ej = Ejecutor(None, None, RAIZ)
    out = calcular_recuperadas(RAIZ, cfg["plantilla"], c.n, ej.codificador(c))
    print("guardado en", guardar_recuperadas(RAIZ, c.nombre, out), "-", len(out), "preguntas")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=["tanda", "seleccionar", "tabla", "humo-validar", "p1-p4", "recuperadas", "regresion", "calibrar-e", "completa", "pares", "reanudacion"])
    ap.add_argument("nombre", nargs="?")
    ap.add_argument("--conjunto", default="desarrollo")
    ap.add_argument("--max-minutos", type=float, default=28.0)
    a = ap.parse_args()
    try:
        if a.orden == "tanda":
            return tanda(a.conjunto, a.nombre, a.max_minutos)
        if a.orden == "seleccionar":
            return seleccionar(a.nombre)
        if a.orden == "tabla":
            return tabla(a.nombre)
        if a.orden == "p1-p4":
            from memoria_interna.verificacion import p1_p4_reales

            return p1_p4_reales(RAIZ)
        if a.orden == "completa":
            return completa()
        if a.orden == "reanudacion":
            return reanudacion_cmd()
        if a.orden == "pares":
            return pares()
        if a.orden == "calibrar-e":
            return calibrar_e()
        if a.orden == "recuperadas":
            return recuperadas()
        if a.orden == "regresion":
            return regresion_cmd(a.conjunto, a.nombre)
        from humo_validar import validar  # noqa: PLC0415

        return validar()
    except BaseException as e:  # noqa: BLE001  cualquier fallo detiene la cadena
        traceback.print_exc()
        ruta = carpeta(a.conjunto)
        ruta.mkdir(parents=True, exist_ok=True)
        (ruta / "ALERTA.txt").write_text(f"{a.orden} {a.nombre}: {type(e).__name__}: {e}\n")
        if a.orden == "tanda":
            escribir_estado(a.conjunto, a.nombre, {"completo": False, "nuevos": 0, "alerta": f"{type(e).__name__}: {e}"})
        return 2


if __name__ == "__main__":
    sys.exit(main())
