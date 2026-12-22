"""Marcas de ejecución en iap-dev-01: hilos fijos, prioridad baja, OOM y tope de memoria."""

from __future__ import annotations

import os
from importlib import metadata
from pathlib import Path

from memoria_interna.limites import PresupuestoExcedido

HILOS = 6
PAQUETES = ("torch", "transformers", "safetensors", "numpy", "huggingface-hub")
OOM_ADJ_MINIMO = 800
NICE_MINIMO = 10
MEMORY_MAX_BYTES = 14_000_000_000


def plataforma() -> str:
    """"servidor-cpu" (iap-dev-01) o "colab-gpu" (Colab), según `MEMORIA_PLATAFORMA`."""
    return os.environ.get("MEMORIA_PLATAFORMA", "servidor-cpu")


def configurar_gpu() -> None:
    """float32 de verdad y cálculo determinista: sin TF32, precisión de matmul máxima, algoritmos deterministas."""
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)


def fijar_hilos(hilos: int = HILOS) -> None:
    import torch

    torch.set_num_threads(hilos)
    if plataforma() == "colab-gpu":
        configurar_gpu()


def marcas_colab() -> dict:
    import torch

    p = torch.cuda.get_device_properties(0)
    return {
        "plataforma": "colab-gpu", "gpu": p.name, "cuda": torch.version.cuda, "torch": torch.__version__,
        "capacidad": f"{p.major}.{p.minor}", "vram_gb": round(p.total_memory / 1e9, 1),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "precision_matmul": torch.get_float32_matmul_precision(),
        "deterministico": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "hilos_torch": torch.get_num_threads(),
    }


def descripcion() -> dict:
    """Plataforma y GPU, para guardar en cada JSON."""
    if plataforma() == "colab-gpu":
        m = marcas_colab()
        return {k: m[k] for k in ("plataforma", "gpu", "cuda", "torch", "capacidad", "vram_gb")}
    import torch

    return {"plataforma": plataforma(), "gpu": None, "torch": torch.__version__}


def versiones() -> dict:
    """Versiones instaladas de lo que puede cambiar un número, como las da `pip freeze` (torch sin el sufijo de CUDA)."""
    return {p: metadata.version(p) for p in PAQUETES}


def id_vm() -> str | None:
    """Identificador del arranque de la máquina (`boot_id`): cambia si la VM es otra. None fuera de Linux."""
    ruta = Path("/proc/sys/kernel/random/boot_id")
    return ruta.read_text().strip() if ruta.exists() else None


def _comprobar_colab() -> dict:
    esperada = os.environ.get("MEMORIA_GPU_ESPERADA")
    if not esperada:
        raise PresupuestoExcedido("falta MEMORIA_GPU_ESPERADA (L4 o A100): un solo tipo de GPU para todo")
    m = marcas_colab()
    fallos = []
    if esperada not in (m["gpu"] or ""):
        fallos.append(f"GPU {m['gpu']!r} (se espera {esperada!r}; no T4)")
    if m["tf32_matmul"] or m["tf32_cudnn"]:
        fallos.append("tf32 activado")
    if m["precision_matmul"] != "highest":
        fallos.append(f"precisión de matmul {m['precision_matmul']!r} (se pide 'highest')")
    if not m["deterministico"]:
        fallos.append("algoritmos deterministas desactivados")
    if m["cublas_workspace"] not in (":4096:8", ":16:8"):
        fallos.append(f"CUBLAS_WORKSPACE_CONFIG={m['cublas_workspace']!r}")
    if m["hilos_torch"] != HILOS:
        fallos.append(f"hilos de torch={m['hilos_torch']} (se piden {HILOS})")
    if fallos:
        raise PresupuestoExcedido("marcas de Colab sin aplicar: " + "; ".join(fallos))
    return m


def _cgroup_propio() -> Path:
    for linea in Path("/proc/self/cgroup").read_text().splitlines():
        if linea.startswith("0::"):
            return Path("/sys/fs/cgroup") / linea[3:].lstrip("/")
    raise RuntimeError("no encuentro el cgroup v2 del proceso")


def _leer_limite(archivo: Path) -> int | None:
    try:
        texto = archivo.read_text().strip()
    except OSError:
        return None
    return None if texto == "max" else int(texto)


def marcas_actuales() -> dict:
    import torch

    cg = _cgroup_propio()
    return {
        "oom_score_adj": int(Path("/proc/self/oom_score_adj").read_text()),
        "nice": os.nice(0),
        "hilos_torch": torch.get_num_threads(),
        "memory_max": _leer_limite(cg / "memory.max"),
        "swap_max": _leer_limite(cg / "memory.swap.max"),
    }


def comprobar_marcas() -> dict:
    """Falla en voz alta si alguna marca no está aplicada. Devuelve las marcas leídas."""
    if plataforma() == "colab-gpu":
        return _comprobar_colab()
    m = marcas_actuales()
    fallos = []
    if m["oom_score_adj"] < OOM_ADJ_MINIMO:
        fallos.append(f"oom_score_adj={m['oom_score_adj']} (se pide ≥ {OOM_ADJ_MINIMO})")
    if m["nice"] < NICE_MINIMO:
        fallos.append(f"nice={m['nice']} (se pide ≥ {NICE_MINIMO})")
    if m["hilos_torch"] != HILOS:
        fallos.append(f"hilos de torch={m['hilos_torch']} (se piden {HILOS})")
    if m["memory_max"] is None or m["memory_max"] > MEMORY_MAX_BYTES:
        fallos.append(f"memory.max={m['memory_max']} (se pide ≤ {MEMORY_MAX_BYTES})")
    if m["swap_max"] != 0:
        fallos.append(f"memory.swap.max={m['swap_max']} (se pide 0, sin swap)")
    if fallos:
        raise PresupuestoExcedido("marcas del servidor sin aplicar: " + "; ".join(fallos))
    return m
