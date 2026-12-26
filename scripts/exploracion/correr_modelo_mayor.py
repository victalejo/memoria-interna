"""¿Un modelo mayor lee las 200 notas de una vez, como texto? Sin memoria interna y sin entrenar (BITACORA.md, 2026-12-26).

  correr_modelo_mayor.py medir            B, P-200, P-N10 y P-200-bis con Gemma 4 26B A4B; reanudable: 0 = completo, 10 = queda trabajo
  correr_modelo_mayor.py ensayo CARPETA   lo mismo en CPU, 10 pares, con un modelo diminuto de la misma arquitectura; escribe en CARPETA
  correr_modelo_mayor.py analizar [CARPETA]   tablas y lecturas, desde los registros (no carga el modelo)

No lee los 160 pares del examen. Escribe solo en resultados/exploracion-modelo-mayor/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
import torch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import correr_lista_larga as ll  # noqa: E402
import pares_examen as pe  # noqa: E402
from hf_selector_n_modelos import huella  # noqa: E402
from memoria_interna import congelar, entorno, evaluar, limites, puntuacion  # noqa: E402

cn, cm, cp = ll.cn, ll.cm, ll.cp
SALIDA = RAIZ / "resultados" / "exploracion-modelo-mayor"
PRUEBAS = "tests/test_exploracion_modelo_mayor.py"
CODIGO = ("correr_modelo_mayor.py", *ll.CODIGO)
MODELO = ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52")
HUELLAS = Path(__file__).resolve().parent / "huellas_modelo_mayor.json"
BIS = "P-200-bis"
TIPOS = ("B", "P-200", "P-N10", BIS)
SEMILLA_BIS = 20261227


class LectorMayor(ll.LectorLista):
    """Las mismas piezas y las mismas notas de la prueba anterior, siempre en el prompt y con la atención de fábrica."""

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.bis = random.Random(f"{SEMILLA_BIS}:{BIS}").sample(sorted(self.azar), len(self.azar))

    def notas(self, tipo: str, p: str, i: str) -> list[str]:
        return [i] if tipo == "B" else self.bis if tipo == BIS else super().notas(tipo, p, i)

    def responder(self, c, item) -> dict:
        p, i = c.persona, item.id_nota
        notas, t = self.notas(c.tipo, p, i), time.perf_counter()
        pre, ask = self.piezas(item)
        ids = torch.cat([pre, *(self.ids_nota(p, n) for n in notas), ask])
        if c.tipo == "B" and ids.tolist() != ll.cl.ids_gemma4(self.tok, "es", item, self.textos[p][i]):
            raise RuntimeError(f"{item.id}: las piezas no dan los tokens del prompt entero")
        with torch.no_grad():
            logits = self.modelo(input_ids=ids[None].to(self.modelo.device), use_cache=False, logits_to_keep=1).logits[0, -1]
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"logits no finitos en {c.tipo} para {item.id}")
        indice, lp = puntuacion.elegir(logits, self.letras)
        ms = (time.perf_counter() - t) * 1000
        prob = torch.softmax(logits.detach().cpu().double(), dim=-1)
        return {"item_id": item.id, "par": i, "tipo": c.tipo, "persona": p, "correcta": item.correcta, "elegido": indice, "acierto": indice == item.correcta, "logprobs": lp,
                "suma_letras": float(prob[self.letras].sum()), "tokens_prompt": len(ids), "latencia_ms": ms, "notas": notas, "trae_la_nota": i in notas}


def correr(lector, tipo: str, salida: Path, config: str, limite: float, gpu: str | None, n: int | None = None) -> int:
    """Par por par, las dos mitades seguidas: si se acaba el tiempo, lo hecho son pares completos. Devuelve cuántas preguntas faltan."""
    corridas = [cp.Corrida(tipo, p) for p in pe.PERSONAS]
    hechas = set()
    for c in corridas:
        c.ruta(salida).parent.mkdir(parents=True, exist_ok=True)
        evaluar.avance(c.ruta(salida), config)
        if c.ruta(salida).exists():
            hechas |= {r["item_id"] for r in cp.leer(c, salida)}
    pares = list(zip(*(lector.items(c)[:n] for c in corridas), strict=True))
    for k, par in enumerate(pares):
        if len({x.id_nota for x in par}) != 1:
            raise RuntimeError("las dos personas no llevan los pares en el mismo orden")
        if time.time() > limite:
            return sum(x.id not in hechas for y in pares[k:] for x in y)
        for c, item in zip(corridas, par):
            if item.id not in hechas:
                with c.ruta(salida).open("a", encoding="utf-8") as f:
                    f.write(json.dumps(lector.responder(c, item) | {"config": config, "gpu": gpu, "hora": limites.ahora_utc()}) + "\n")
    return 0


# --- modelo ---


def expertos(self, x: torch.Tensor, indices: torch.Tensor, pesos: torch.Tensor) -> torch.Tensor:
    """La misma cuenta de `Gemma4TextExperts.forward`, experto por experto y en el mismo orden, con los tokens agrupados de una vez.

    El original pregunta a la GPU tres veces por experto (128 en cada una de las 30 capas) y espera cada respuesta; aquí se espera una vez por capa.
    """
    n, k = indices.shape
    orden = torch.argsort(indices.T.reshape(-1), stable=True)
    cuantos = torch.bincount(indices.reshape(-1), minlength=self.num_experts).tolist()
    fin = torch.zeros_like(x)
    for e, (cual, token) in enumerate(zip((orden // n).split(cuantos), (orden % n).split(cuantos))):
        if len(token):
            gate, up = torch.nn.functional.linear(x[token], self.gate_up_proj[e]).chunk(2, dim=-1)
            y = torch.nn.functional.linear(self.act_fn(gate) * up, self.down_proj[e]) * pesos[token, cual, None]
            fin[token] = fin[token] + y.to(fin.dtype)  # un token no repite experto: no hay índices repetidos
    return fin


def cargar(ruta: Path, disp: str) -> tuple[object, object]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts

    modelo, info = AutoModelForCausalLM.from_pretrained(ruta, dtype=torch.bfloat16, output_loading_info=True)
    if faltan := [*info["missing_keys"], *info["mismatched_keys"]]:
        raise RuntimeError(f"pesos que no se cargaron: {faltan[:5]}")
    Gemma4TextExperts.forward = expertos
    return modelo.to(disp).eval(), AutoTokenizer.from_pretrained(ruta)


def malos(carpeta: Path, archivos: dict[str, str]) -> list[str]:
    with ThreadPoolExecutor(4) as hilos:
        return [a for a, h in zip(archivos, hilos.map(lambda a: huella(carpeta / a, archivos[a]), archivos)) if h != archivos[a]]


def cargar_real(disp: str) -> tuple[object, object, dict]:
    """Carga mientras se comprueban las huellas; no se responde nada hasta que coinciden todas."""
    from huggingface_hub import snapshot_download

    guardadas = json.loads(HUELLAS.read_text())[MODELO[0]]
    if guardadas["revision"] != MODELO[1]:
        raise RuntimeError("las huellas son de otra revisión")
    t = time.perf_counter()
    carpeta = Path(snapshot_download(MODELO[0], revision=MODELO[1], max_workers=8))
    bajar, t = time.perf_counter() - t, time.perf_counter()
    print(f"pesos bajados en {bajar:.0f} s", flush=True)
    with ThreadPoolExecutor(1) as hilo:
        mal = hilo.submit(malos, carpeta, guardadas["archivos"])
        modelo, tok = cargar(carpeta, disp)
        seg = time.perf_counter() - t
        if mal.result():
            raise RuntimeError(f"archivos que no son los fijados: {mal.result()}")
    print(f"{MODELO[0]} {MODELO[1][:8]}: {len(guardadas['archivos'])} archivos con su huella, {time.perf_counter() - t:.0f} s", flush=True)
    return modelo, tok, {"segundos": seg, "segundos_bajar": bajar, "archivos_comprobados": len(guardadas["archivos"])}


def diminuto(carpeta: Path) -> Path:
    """La configuración real encogida, con pesos al azar y el tokenizador real."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, Gemma4Config, Gemma4ForConditionalGeneration

    c = json.loads(Path(hf_hub_download(MODELO[0], "config.json", revision=MODELO[1])).read_text()) | {"vision_config": None, "audio_config": None}
    c["text_config"] |= {"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 32, "num_experts": 8, "top_k_experts": 2, "num_hidden_layers": 6, "layer_types": c["text_config"]["layer_types"][:6],
                         "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 1, "head_dim": 16, "global_head_dim": 32}
    torch.manual_seed(0)
    Gemma4ForConditionalGeneration._from_config(Gemma4Config.from_dict(c)).to(torch.bfloat16).save_pretrained(carpeta)
    AutoTokenizer.from_pretrained(MODELO[0], revision=MODELO[1]).save_pretrained(carpeta)
    return carpeta


# --- órdenes ---


def comprobar_repo() -> None:
    ll.comprobar_repo()
    if sucio := congelar._git(RAIZ, "status", "--porcelain", "--", PRUEBAS).strip():
        raise RuntimeError(f"hay cambios sin confirmar: {sucio}")


def medir(salida: Path, limite: float, ensayo: bool = False, n: int | None = None) -> int:
    datos, reparto, diez, huellas = cm.entrada()
    entorno.fijar_hilos()
    if ensayo:
        entorno.configurar_gpu()  # las mismas marcas de determinismo, sin exigir la GPU
        desc, versiones, disp = {"gpu": "ninguna"}, entorno.versiones(), "cpu"
        t = time.perf_counter()
        modelo, tok = cargar(diminuto(salida / "diminuto"), disp)
        carga = {"segundos": time.perf_counter() - t}
    else:
        entorno.comprobar_marcas()
        desc, versiones = cn.maquina().values()
        disp = cn.cx.dispositivo()
        modelo, tok, carga = cargar_real(disp)
    print(f"cargado en {carga['segundos']:.0f} s; atención {modelo.config._attn_implementation}", flush=True)
    codigo = hashlib.sha256(b"".join((Path(__file__).resolve().parent / f).read_bytes() for f in CODIGO)).hexdigest()
    comun = {"codigo": codigo, "plataforma": desc, "modelo": MODELO[0], "revision": MODELO[1], "dtype": "bfloat16", "entrada": huellas | {"notas_n": pe.sha256(ll.LISTA_N)}}
    config = hashlib.sha256(json.dumps(comun, sort_keys=True).encode()).hexdigest()[:16]
    lector = LectorMayor(modelo, tok, datos, reparto, diez, cm.cd.notas_elegidas(ll.LISTA_N))
    if lector.azar != json.loads((ll.SALIDA / "corrida.json").read_text())["orden_p200"]:
        raise RuntimeError("el orden de P-200 no es el de la prueba anterior")
    limites.reiniciar_vram()
    faltan, t = {}, time.perf_counter()
    for tipo in TIPOS:
        faltan[tipo] = correr(lector, tipo, salida, config, limite, desc["gpu"], n)
        print(f"{tipo}: faltan {faltan[tipo]}; {time.perf_counter() - t:.0f} s desde que cargó, pico de {limites.vram_pico_gb():.1f} GB", flush=True)
        cn._escribir(salida / "corrida.json", comun | {"carga": carga, "faltan": faltan, "orden_bis": lector.bis, "atencion": modelo.config._attn_implementation, "vram_pico_gb": limites.vram_pico_gb(),
                                                       "versiones": versiones, "commit": congelar._git(RAIZ, "rev-parse", "HEAD").strip(), "hora_utc": limites.ahora_utc()})
        if faltan[tipo]:
            return 10
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["medir", "ensayo", "analizar"])
    ap.add_argument("carpeta", nargs="?", type=Path, default=SALIDA)
    ap.add_argument("--limite", type=float, default=float("inf"), help="hora, en segundos desde 1970, a la que deja de empezar preguntas")
    a = ap.parse_args(argv)
    if a.orden == "analizar":
        import modelo_mayor_analisis as mm

        print(mm.a_markdown(mm.escribir(a.carpeta)))
        return 0
    comprobar_repo()
    if a.orden == "ensayo" and a.carpeta.resolve() == SALIDA:
        raise SystemExit("el ensayo va en otra carpeta")
    return medir(a.carpeta, a.limite, *((True, 10) if a.orden == "ensayo" else ()))


if __name__ == "__main__":
    sys.exit(main())
