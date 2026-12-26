"""¿Cabe Gemma 4 E4B en el Mac? Solo la parte de texto, en bfloat16, con la tabla de embeddings por capa en disco (BITACORA.md, 2026-12-24)."""

from __future__ import annotations

import ctypes
import json
import math
import os
import random
import re
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

import correr_leer as cl
import correr_memoria4 as cm
import correr_pares as cp
import pares_examen as pe
from memoria_interna import atencion, limites

PREFIJO, TABLA = "model.language_model.", "embed_tokens_per_layer"
MUESTRA, SEMILLA = 20, 20261224
FILAS_MB = 64
SWAP_MAX_GB = 0.5  # lo que puede escribir el sistema en el disco, como memoria, antes de parar


class NoCabe(RuntimeError):
    """El Mac empezó a usar el disco como memoria."""


class TablaEnDisco(nn.Module):
    """La tabla de embeddings por capa se queda en el archivo; de cada texto se leen solo las filas de sus tokens."""

    def __init__(self, archivo, nombre: str, escala: float) -> None:
        super().__init__()
        self._filas, self.escala = archivo.get_slice(nombre), escala

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        unicos, donde = ids.cpu().unique(return_inverse=True)
        filas = torch.cat([self._filas[i : i + 1] for i in unicos.tolist()])
        return (filas[donde] * torch.tensor(self.escala, dtype=filas.dtype)).to(ids.device)


def _a_la_gpu(archivo, nombre: str, disp: str) -> torch.Tensor:
    """Por bloques de filas, copiando cada uno antes a memoria normal: un tensor que apunta al archivo hace que macOS se traiga los 16 GB enteros."""
    trozo = archivo.get_slice(nombre)
    forma = trozo.get_shape()
    salida = torch.empty(forma, dtype=torch.bfloat16, device=disp)
    filas = max(1, FILAS_MB * 2**20 // (2 * math.prod(forma[1:])))
    for i in range(0, forma[0], filas):
        salida[i : i + filas] = trozo[i : i + filas].clone().to(torch.bfloat16)
        if disp == "mps":
            torch.mps.synchronize()
    return salida


def cargar(ruta: Path, config, disp: str, vigilar: Callable[[], None]):
    """Los tensores de texto pasan uno por uno del archivo a la GPU. Ni imagen, ni audio, ni la tabla por capa."""
    from transformers import Gemma4ForCausalLM
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

    atencion.registrar()
    with torch.device("meta"):
        modelo = Gemma4ForCausalLM._from_config(config, attn_implementation=atencion.NOMBRE, dtype=torch.bfloat16)
    archivo = safe_open(str(ruta), framework="pt")
    nombre_tabla = f"{PREFIJO}{TABLA}.weight"
    modelo.model.embed_tokens_per_layer = TablaEnDisco(archivo, nombre_tabla, config.hidden_size_per_layer_input**0.5)
    # Lo que no va en el archivo se calcula otra vez, fuera de «meta».
    modelo.model.rotary_emb = Gemma4TextRotaryEmbedding(modelo.config).to(disp)
    modelo.model.embed_tokens.embed_scale = torch.tensor(config.hidden_size**0.5, device=disp)
    for nombre in [n for n in modelo.model.state_dict()]:
        tensor = _a_la_gpu(archivo, PREFIJO + nombre, disp)
        modelo.model.load_state_dict({nombre: tensor}, strict=False, assign=True)
        del tensor
        vigilar()
    modelo.lm_head.weight = modelo.model.embed_tokens.weight
    if faltan := [n for n, t in (*modelo.named_parameters(), *modelo.named_buffers()) if t.is_meta]:
        raise RuntimeError(f"quedaron sin cargar: {faltan[:3]}")
    return modelo.eval().requires_grad_(False)


# --- medidas del Mac ---


def _escrito_en_swap_gb() -> float:
    s = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"Swapouts:\s+(\d+)", s)[1]) * int(re.search(r"page size of (\d+)", s)[1]) / 1e9


def _huella_pico_gb() -> float:
    """Pico de memoria física del proceso, GPU incluida: lo que enseña el Monitor de Actividad (`ri_lifetime_max_phys_footprint`)."""
    datos = (ctypes.c_uint64 * 64)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(datos)):
        raise OSError("proc_pid_rusage falló")
    return datos[2 + 28] / 1e9


def preguntas_de_muestra(reparto: dict) -> list[tuple[str, str]]:
    return sorted(random.Random(f"{SEMILLA}:mac").sample([(p, i) for p in pe.PERSONAS for i in sorted(reparto["preguntas"])], MUESTRA))


def medir() -> int:
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer

    datos, reparto, diez, _ = cm.entrada()
    nombre, revision = cl.GEMMA4["e4b"]
    inicio, swap = _escrito_en_swap_gb(), limites.swap_usado_gb()
    r: dict = {"commit": cm.congelar._git(cm.RAIZ, "rev-parse", "HEAD").strip(), "hora_utc": limites.ahora_utc(), "swap_usado_al_empezar_gb": swap, "tope_swap_gb": SWAP_MAX_GB}

    def vigilar() -> None:
        r["escrito_en_swap_gb"] = _escrito_en_swap_gb() - inicio
        r["gpu_gb"] = torch.mps.driver_allocated_memory() / 1e9
        if r["escrito_en_swap_gb"] > SWAP_MAX_GB:
            raise NoCabe

    regs: list[dict] = []
    try:
        t = time.perf_counter()
        ruta = Path(hf_hub_download(nombre, "model.safetensors", revision=revision, local_files_only=True))
        tok = AutoTokenizer.from_pretrained(nombre, revision=revision, local_files_only=True)
        modelo = cargar(ruta, AutoConfig.from_pretrained(nombre, revision=revision, local_files_only=True).text_config, "mps", vigilar)
        torch.mps.synchronize()
        r["cargar_s"] = time.perf_counter() - t
        lector, muestra = cm.Lector(modelo, tok, datos, reparto, diez), preguntas_de_muestra(reparto)
        items = {(p, i.id_nota): i for p in pe.PERSONAS for i in lector.items(cp.Corrida("B", p))}
        lector.construir({p: [i for q, i in muestra if q == p] for p in pe.PERSONAS})
        for tipo in ("B", cm.JUSTO):
            lector.responder(cp.Corrida(tipo, muestra[0][0]), items[muestra[0]])  # calienta; no cuenta
            for p, i in muestra:
                regs.append(lector.responder(cp.Corrida(tipo, p), items[p, i]))
                vigilar()
        r["cabe"] = True
    except (NoCabe, RuntimeError) as e:  # MPS avisa con RuntimeError cuando no le queda memoria
        if not isinstance(e, NoCabe) and "out of memory" not in str(e):
            raise
        r |= {"cabe": False, "motivo": "el Mac empezó a usar el disco como memoria" if isinstance(e, NoCabe) else "la GPU se quedó sin memoria", "respuestas_antes_de_parar": len(regs)}
    r["pico_proceso_gb"], r["swap_usado_al_final_gb"] = _huella_pico_gb(), limites.swap_usado_gb()
    if r["cabe"]:
        import memoria4_analisis as ma

        for tipo in ("B", cm.JUSTO):
            mios = [x for x in regs if x["tipo"] == tipo]
            claves = {(x["par"], x["persona"]) for x in mios}
            l4 = [x for p in pe.PERSONAS for x in cp.leer(cp.Corrida(tipo, p), cm.SALIDA) if (x["par"], x["persona"]) in claves]
            r[tipo] = ma.acuerdo(l4, mios) | {"ms": statistics.median(x["latencia_ms"] for x in mios)}
        r["registros"] = regs
    cm.SALIDA.mkdir(parents=True, exist_ok=True)
    (cm.SALIDA / "mac.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in r.items() if k != "registros"}, indent=1, ensure_ascii=False))
    return 0 if r["cabe"] else 4
