"""El selector «N»: la receta de D sobre los 24 primeros bloques de Gemma 4 E4B, en español (BITACORA.md, 2026-12-26).

  correr_selector_n.py control       el modelo recortado, sin entrenar, contra el completo; 3 si no dan el mismo vector
  correr_selector_n.py entrenar      control, qwen3-embedding, validación cruzada, análisis y, si «aprende» y cabe, el final (reanudable)
  correr_selector_n.py diagnostico   solo con la elección confirmada en git: N sobre los pares del diagnóstico, una vez
  correr_selector_n.py respuesta     B de control y, si repite la guardada, P-N, M-N y M-D
  correr_selector_n.py analizar      tablas y lecturas, desde los registros

0 = completo, 3 = no pasó un control, 5 = «aprende» no se cumple, 10 = no cabe en el tiempo. No lee los 160 pares del examen.
Los registros van a resultados/exploracion-selector-n/. Los pesos, a la carpeta de SELECTOR_TRABAJO, fuera del repo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch
from torch.nn.functional import cosine_similarity

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import brazos_selector as bs  # noqa: E402
import correr_cruzada as cc  # noqa: E402
import correr_entrenamiento as en  # noqa: E402
import correr_expansion as cx  # noqa: E402
import correr_memoria4 as cm  # noqa: E402
import correr_selector as cs  # noqa: E402
import correr_selector4 as c4  # noqa: E402
import entrenamiento_es_datos as ee  # noqa: E402
import memoria_gemma4 as mg  # noqa: E402
import pares_examen as pe  # noqa: E402
import selectores as se  # noqa: E402
from memoria_interna import congelar, entorno, limites, reanudacion  # noqa: E402

cf, cl, cp = cm.cf, cm.cl, cm.cp
SALIDA = RAIZ / "resultados" / "exploracion-selector-n"
PRUEBAS = "tests/test_exploracion_selector_n.py"
BLOQUES, EPOCAS, SEMILLAS = 24, c4.EPOCAS, c4.SEMILLAS
MARCA, FINAL = "qwen3-embedding", "N-final-s0"
COSENO_MIN = 0.9999
RESERVA = 2 * 60  # segundos que hay que dejar libres para la copia
RESPUESTAS = ("B", "P-N", "M-N", "M-D")
GPU = "A100"  # declarada en BITACORA.md antes de lanzar
RECORTADO, COMPLETO = "recortado", "completo"
CODIGO = ("correr_selector_n.py", "brazos_selector.py", *cm.CODIGO)


# --- modelo ---


class ProyeccionEntera(torch.nn.Module):
    """La proyección de todas las capas, de la que salen solo las primeras `n` columnas. Con una matriz más pequeña, la GPU redondea distinto."""

    def __init__(self, base: torch.nn.Linear, n: int) -> None:
        super().__init__()
        self.base, self.n = base, n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)[..., : self.n]


def recortar(texto, bloques: int):
    """Deja los primeros `bloques`. La tabla de embeddings por capa y su proyección llevan todas las capas juntas, en orden: se usan las suyas."""
    c = texto.config
    if bloques > mg.capas_propias(c):
        raise ValueError("un bloque que reutiliza llaves y valores no se puede recortar así")
    n = bloques * c.hidden_size_per_layer_input
    tabla = texto.embed_tokens_per_layer
    tabla.weight, tabla.embedding_dim = torch.nn.Parameter(tabla.weight[:, :n].detach().clone(), requires_grad=False), n
    texto.per_layer_model_projection = ProyeccionEntera(texto.per_layer_model_projection, n)
    return bs.recortar(texto, bloques)


class Entero(torch.nn.Module):
    """El modelo completo, sin recortar nada, visto como si acabara en el bloque `n`: de ahí salen los vectores y ahí llega el LoRA."""

    def __init__(self, texto, n: int) -> None:
        super().__init__()
        self.texto, self.layers, self.config = texto, texto.layers[:n], SimpleNamespace(num_hidden_layers=n)

    @property
    def device(self):
        return self.texto.device

    def gradient_checkpointing_enable(self, **kw) -> None:
        self.texto.gradient_checkpointing_enable(**kw)

    def forward(self, **kw):
        return self.texto(**kw)


@torch.no_grad()
def promedios(texto, secuencias: Sequence[list[int]], bloque: int, tam: int = 32) -> torch.Tensor:
    """El promedio de los tokens sin <bos> a la salida de `bloque` (desde 1), con el modelo que se le dé, entero o recortado."""
    visto, out = {}, [None] * len(secuencias)
    gancho = texto.layers[bloque - 1].register_forward_hook(lambda _m, _e, s: visto.__setitem__("h", s[0] if isinstance(s, tuple) else s))
    try:
        for idx, x in se.lotes(secuencias, tam):
            texto(**{k: v.to(texto.device) for k, v in x.items()}, use_cache=False)
            for fila, i in enumerate(idx):
                out[i] = visto["h"][fila, -len(secuencias[i]) + 1 :].float().mean(0)
    finally:
        gancho.remove()
    return torch.stack(out)


def comparar(completo: torch.Tensor, recortado: torch.Tensor) -> dict:
    c = cosine_similarity(completo.double(), recortado.double(), dim=-1)
    return {"textos": len(c), "identicos": int((completo == recortado).all(-1).sum()), "coseno_min": float(c.min()), "dif_max": float((completo - recortado).abs().max()), "pasa": bool(c.min() >= COSENO_MIN)}


def cargar_texto(disp: str) -> tuple[object, object]:
    modelo, tok = cl.cargar_gemma4("e4b", "cpu")
    texto = mg.modelo_de_texto(modelo)
    if mg.capas_propias(texto.config) != BLOQUES:
        raise RuntimeError(f"la memoria la crean {mg.capas_propias(texto.config)} bloques, no {BLOQUES}")
    return texto.to(disp).eval(), tok


def cargar_recortado(d: c4.Todo, disp: str) -> tuple[object, object, dict]:
    """(parte de texto recortada, tokenizador, control). El vector del modelo completo se calcula antes de recortar, en la misma máquina."""
    texto, tok = cargar_texto(disp)
    muestra = [t for b in d.bloques for x in d.textos(b) for t in x[:: 20 if disp == "cuda" else 200]]
    sec = en.secuencias_gemma(tok, muestra)
    antes, otra_vez = (promedios(texto, sec, BLOQUES) for _ in range(2))
    texto = recortar(texto, BLOQUES)
    if disp == "cuda":
        torch.cuda.empty_cache()
    return texto, tok, comparar(antes, promedios(texto, sec, BLOQUES)) | {"el_completo_dos_veces": comparar(antes, otra_vez)}


def preparar(d: c4.Todo, disp: str, modo: str | None = None) -> tuple[object, object, dict]:
    """El modelo recortado si da el vector del completo; si no, el completo (plan B). `modo` fija uno de los dos: el que ya se usó para entrenar."""
    control: dict = {}
    if modo != COMPLETO:
        texto, tok, control = cargar_recortado(d, disp)
        if control["pasa"] or modo:
            return texto, tok, control | {"modo": RECORTADO}
        del texto
        torch.cuda.empty_cache()
    texto, tok = cargar_texto(disp)
    return Entero(texto, BLOQUES), tok, control | {"modo": COMPLETO}


def sirve(control: Mapping) -> bool:
    return control["modo"] == COMPLETO or control["pasa"]


# --- datos ---


def cargar_datos() -> c4.Todo:
    """Las mismas preguntas, partes y memorias del paso 4, con los textos en español."""
    x = json.loads(ee.DATOS.read_text())
    partes = [json.loads((s / "partes.json").read_text()) for s in (cc.SALIDA, c4.SALIDA)]
    return c4.Todo(*(cc.Datos({"pares": x[b], "relleno": x["relleno"]}, p) for b, p in zip(("viejas", "nuevas"), partes)))


# --- entrenar ---


def _escribir(ruta: Path, x) -> None:
    """Aparece entero o no aparece: así se puede copiar en cualquier momento."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=1, ensure_ascii=False) + "\n")
    tmp.rename(ruta)


def _guardar_pesos(brazo, ruta: Path) -> str:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    torch.save(bs.estado(brazo), tmp)
    tmp.rename(ruta)
    return pe.sha256(ruta)


def ahorrar_si_hace_falta(cod: c4.Codificador) -> dict:
    """Un paso con las preguntas y notas más largas. Si no cabe, los bloques se recalculan al ir hacia atrás: mismos gradientes, menos memoria."""
    b, x = cod.brazo, {"ahorrar": False}
    largas = [sorted(range(len(s)), key=lambda i: -len(s[i]))[: bs.LOTE] for s in (b.sec_q, b.sec_n)]
    for ahorrar in (False, True):
        if ahorrar:
            b.cuerpo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        b.modo(True)
        try:
            limites.reiniciar_vram()
            bs.perdida(b.preguntas(largas[0]), b.notas(largas[1])).backward()
            x = {"ahorrar": ahorrar, "vram_pico_gb": limites.vram_pico_gb()}
            break
        except torch.OutOfMemoryError:
            if ahorrar:
                raise
        finally:
            for p in b.entrenables().values():
                p.grad = None
            torch.cuda.empty_cache()
    b.modo(False)
    return x


def validar(d: c4.Todo, cod: c4.Codificador, salida: Path, trabajo: Path, epocas: Sequence[int] = EPOCAS, tam: int = bs.LOTE, tasa: float = bs.TASAS["C"], limite: float | None = None) -> bool:
    """Las 5 partes con la semilla 0. Falso si, visto lo que tarda una, no alcanzan a terminar antes de `limite`."""
    for parte in range(d.n_partes):
        ruta = salida / "corridas" / f"N-p{parte}-s0.json"
        if ruta.exists():
            continue
        ids, r, t = d.entrenamiento(parte), {"medida": {}, "entrenamiento": {}, "sha256_pesos": {}}, time.perf_counter()

        def al_medir(e: int, ids=ids, r=r, parte=parte) -> None:
            v = cod.vectores()
            r["medida"][str(e)] = c4.medir(d, parte, v)
            r["entrenamiento"][str(e)] = cc.medir_entrenamiento(d, ids, *(torch.cat([x[k] for x in v.values()]) for k in (0, 1)))
            if e:
                r["sha256_pesos"][str(e)] = _guardar_pesos(cod.brazo, trabajo / "pesos" / f"N-p{parte}-s0-e{e}.pt")

        r["perdida"] = bs.entrenar(cod.brazo, ids, d.notas_de, d.sitio_q, d.sitio_n, al_medir, semilla=parte, tasa=tasa, epocas=epocas, tam=tam)
        seg = round(time.perf_counter() - t, 1)
        _escribir(ruta, {"brazo": "N", "parte": parte, "semilla": 0, "preguntas": len(ids), "segundos": seg} | r)
        dos = {e: sum(p <= 2 for m in x.values() for p in m["puestos"]) for e, x in r["medida"].items()}
        print(f"N-p{parte}-s0: {seg} s, entre 2 por época {dos}, pérdida {r['perdida'][0]:.2f} -> {r['perdida'][-1]:.2f}", flush=True)
        if limite and time.time() + seg * (d.n_partes - 1 - parte) > limite:
            return False
    return True


def cabe_el_final(corridas: Mapping, limite: float | None, preguntas: int, ahora: float, epoca: int) -> tuple[bool, float]:
    """(¿alcanza?, segundos que pediría): lo que tardó una vuelta, por las preguntas y las épocas del final."""
    una = statistics.median(r["segundos"] / r["preguntas"] for r in corridas.values()) * preguntas * epoca / max(EPOCAS)
    return limite is None or ahora + len(SEMILLAS) * una + RESERVA <= limite, len(SEMILLAS) * una


def entrenar_final(d: c4.Todo, cod: c4.Codificador, epoca: int, salida: Path, trabajo: Path, semillas: Sequence[int] = SEMILLAS, tam: int = bs.LOTE, tasa: float = bs.TASAS["C"], modo: str = RECORTADO) -> dict:
    """Con todas las preguntas. Cada semilla se guarda al terminar; la elección se escribe cuando están todas."""
    if (salida / "diagnostico").exists():
        raise RuntimeError("el diagnóstico ya se abrió: la elección no se toca")
    for s in semillas:
        nombre = f"N-final-s{s}"
        nota = salida / "finales" / f"{nombre}.json"
        if nota.exists() and (trabajo / "pesos" / f"{nombre}.pt").exists():
            continue
        sha: dict = {}
        t = time.perf_counter()
        perdida = bs.entrenar(cod.brazo, d.ids_q, d.notas_de, d.sitio_q, d.sitio_n, lambda _e, n=nombre, sha=sha: sha.update(x=_guardar_pesos(cod.brazo, trabajo / "pesos" / f"{n}.pt")),
                              semilla=100 * s + 99, tasa=tasa, epocas=(epoca,), tam=tam)
        _escribir(nota, {"epoca": epoca, "sha256": sha["x"], "perdida": perdida, "segundos": round(time.perf_counter() - t, 1)})
        print(f"{nombre}: {time.perf_counter() - t:.0f} s", flush=True)
    x = {"brazo": "N", "modelo": modo, "epoca": epoca, "semillas": list(semillas), "preguntas": len(d.ids_q), "sha256_pesos": {f"N-final-s{s}": json.loads((salida / "finales" / f"N-final-s{s}.json").read_text())["sha256"] for s in semillas}}
    _escribir(salida / "eleccion.json", x)
    return x


# --- órdenes ---


def comprobar_repo() -> None:
    cs.comprobar_repo()
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")


def maquina() -> dict:
    """La GPU declarada, con CUDA, torch y las cinco versiones oficiales. Falla si algo es distinto."""
    plataforma, esperadas = reanudacion.oficial(RAIZ)
    desc, versiones = entorno.descripcion(), entorno.versiones()
    gpu = desc.get("gpu") or ""
    if difs := congelar.diferencias_de_maquina(plataforma | {"gpu": gpu if GPU in gpu else GPU}, esperadas, desc, versiones):
        raise RuntimeError(f"la máquina no es la declarada: {difs}")
    return {"plataforma": desc, "versiones": versiones}


def leer_corridas(salida: Path = SALIDA) -> dict[tuple[int, int], dict]:
    return cc.leer_corridas(salida, "N", semillas=(0,))


def orden_entrenar(limite: float | None) -> int:
    import selector_n_analisis as an

    donde, nota = maquina(), SALIDA / "control_recorte.json"
    d, disp, trabajo = cargar_datos(), cx.dispositivo(), en.carpeta_de_trabajo()
    texto, tok, control = preparar(d, disp, json.loads(nota.read_text())["modo"] if (SALIDA / "corridas").exists() else None)
    if not nota.exists():
        _escribir(nota, control | donde)
    print("recorte:", json.dumps(control), flush=True)
    if not sirve(control):
        return 3
    if not (SALIDA / "marca.json").exists():
        qwen = se.QwenEmbedding(disp)
        v = {b: tuple(f(t).to(disp) for f, t in zip((qwen.consulta, qwen.documentos), d.textos(b))) for b in d.bloques}
        _escribir(SALIDA / "marca.json", {p: c4.medir(d, p, v) for p in range(d.n_partes)})
        del qwen, v
        torch.cuda.empty_cache()
    cod = c4.Codificador(d, SimpleNamespace(model=texto), lambda t: en.secuencias_gemma(tok, t), bloques=BLOQUES)
    memoria = ahorrar_si_hace_falta(cod)
    _escribir(SALIDA / "memoria.json", memoria)
    print("memoria:", json.dumps(memoria), flush=True)
    if not validar(d, cod, SALIDA, trabajo, limite=limite):
        print("NO CABE: la validación cruzada no termina a tiempo", flush=True)
        return 10
    r = an.escribir(SALIDA)
    if not r["lecturas"]["Aprende"]["pasa"]:
        print("«Aprende» no se cumple: no hay final", flush=True)
        return 5
    epoca = statistics.median_low(r["epocas"].values())
    if epoca == 0:
        print("la época elegida es la 0: no hay nada que entrenar", flush=True)
        return 5
    cabe, seg = cabe_el_final(leer_corridas(), limite, len(d.ids_q), time.time(), epoca)
    print(f"final: época {epoca}, unos {seg:.0f} s", flush=True)
    if not cabe:
        print("NO CABE: el final no termina a tiempo", flush=True)
        return 10
    print(json.dumps(entrenar_final(d, cod, epoca, SALIDA, trabajo, modo=control["modo"])), flush=True)
    return 0


def orden_diagnostico() -> int:
    """La pasada única. La marca se deja antes de codificar nada: si se corta, no se vuelve a abrir sola."""
    maquina()
    datos, reparto, _, _ = cm.entrada()
    trabajo, carpeta = en.carpeta_de_trabajo(), SALIDA / "diagnostico"
    eleccion = en.leer_eleccion(RAIZ, SALIDA, trabajo)
    texto, tok, control = preparar(cargar_datos(), cx.dispositivo(), eleccion["modelo"])
    print("recorte:", json.dumps(control), flush=True)
    if not sirve(control):
        return 3
    brazo = bs.BrazoLora(texto, [], [], "promedio", True)
    carpeta.mkdir()
    _escribir(carpeta / "ABIERTO.json", {"hora_utc": limites.ahora_utc(), "eleccion": eleccion, "maquina": cx.maquina()})
    banco = cs.Banco(datos, reparto)
    for nombre, sha in eleccion["sha256_pesos"].items():
        cf.guardar_posiciones(carpeta / "posiciones", nombre, lambda n=nombre, h=sha: cf.buscar_d(banco, brazo, lambda t, _q: en.secuencias_gemma(tok, t), trabajo / "pesos" / f"{n}.pt", h))
    return 0


class LectorN(cm.Lector):
    """El lector de la prueba anterior, con las notas de N. El hueco es el de entonces, salvo que una nota de N no quepa."""

    def __init__(self, modelo, tok, datos: dict, reparto: dict, diez: dict, de_n: Mapping) -> None:
        super().__init__(modelo, tok, datos, reparto, diez)
        self.de_n = de_n
        self.hueco = max(self.hueco, *(len(self.ids_nota(p, n)) for p in pe.PERSONAS for i in self.preguntas for n in de_n[p, i][: cf.K]))

    def responder(self, c, item) -> dict:
        if c.tipo in ("B", "M-D"):
            return super().responder(c, item)
        guardadas = self.diez
        self.diez = {cf.PESOS: self.de_n, cf.QWEN: self.de_n}
        try:  # P-D y M-D son «las 2 primeras del selector, en el prompt o en memoria»
            return super().responder(cp.Corrida(c.tipo.replace("-N", "-D"), c.persona), item) | {"tipo": c.tipo}
        finally:
            self.diez = guardadas


def control_b(salida: Path) -> dict:
    import memoria4_analisis as ma

    regs = lambda s: [r for p in pe.PERSONAS for r in cp.leer(cp.Corrida("B", p), s)]  # noqa: E731
    x = ma.acuerdo(regs(cm.SALIDA), regs(salida))
    return {"pasa": x["igual"] >= cm.IGUAL_MIN, **x}


def orden_respuesta(max_minutos: float) -> int:
    datos, reparto, diez, huellas = cm.entrada()
    notas, salida = SALIDA / "diagnostico" / "posiciones" / f"{FINAL}.jsonl", SALIDA / "respuesta"
    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    desc, versiones = maquina().values()
    nombre, revision = cl.GEMMA4["e4b"]
    codigo = hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()
    comun = {"codigo": codigo, "plataforma": desc, "modelo": nombre, "revision": revision, "dtype": "bfloat16", "entrada": huellas | {"notas_n": pe.sha256(notas)}}
    hash_ = lambda c: hashlib.sha256(json.dumps(comun | {"tipo": c.tipo, "persona": c.persona}, sort_keys=True).encode()).hexdigest()[:16]  # noqa: E731
    reloj = limites.Reloj(max_minutos)
    lector = LectorN(*cl.cargar_gemma4("e4b", cx.dispositivo()), datos, reparto, diez, cm.cd.notas_elegidas(notas))
    mg.activar(lector.modelo)
    limites.reiniciar_vram()
    for tipo in RESPUESTAS:
        if tipo == "M-N":
            lector.construir()
        if faltan := cm.ce.correr(lector, cp._cada(tipo), salida, hash_, reloj, desc["gpu"]):
            print(f"{tipo}: faltan {faltan}", flush=True)
            return 10
        print(f"{tipo}: completa", flush=True)
        if tipo == "B":
            control = control_b(salida)
            _escribir(salida / "control.json", control)
            print(json.dumps(control, ensure_ascii=False), flush=True)
            if not control["pasa"]:
                return 3
    _escribir(salida / "corrida.json", comun | {"hueco": lector.hueco, "vram_pico_gb": limites.vram_pico_gb(), "versiones": versiones,
                                                "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), "hora_utc": limites.ahora_utc()})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["control", "entrenar", "diagnostico", "respuesta", "analizar"])
    ap.add_argument("--limite", type=float, help="hora, en segundos desde 1970, a la que el freno borra la máquina")
    ap.add_argument("--max-minutos", type=float, default=12.0)
    a = ap.parse_args()
    if a.orden == "analizar":
        import selector_n_analisis as an

        print(an.a_markdown(an.escribir(SALIDA)))
        return 0
    if a.orden == "control":
        control = cargar_recortado(cargar_datos(), cx.dispositivo())[2]
        print(json.dumps(control | {"maquina": cx.maquina()}), flush=True)
        return 0 if control["pasa"] else 3
    comprobar_repo()
    if a.orden == "entrenar":
        return orden_entrenar(a.limite)
    return orden_diagnostico() if a.orden == "diagnostico" else orden_respuesta(a.max_minutos)


if __name__ == "__main__":
    sys.exit(main())
