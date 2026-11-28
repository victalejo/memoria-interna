"""Presupuestos de la sección 4 del diseño: reloj de tanda, RAM, disco y swap."""

from __future__ import annotations

import ctypes
import gc
import os
import re
import resource
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

# iap-dev-01 (desviación de §4, 27 nov 2026): antes 10 GB de RAM y 10 GB de disco en el Mac.
RAM_MAX_GB = 14.0
DISCO_MAX_GB = 15.0
MEMORIA_MINIMA_CARGA_GB = 15.0
# La alerta salta antes que el tope duro: a 14 GB de memoria anónima ya mata el cgroup.
ALERTA_ANON_GB = 13.0
# Colab (L4: 23 GB de VRAM): se para si el pico de memoria de la GPU pasa de aquí.
TOPE_VRAM_GB = 21.0
TANDA_MAX_MIN = 30.0


class PresupuestoExcedido(RuntimeError):
    """Se pasó el tope de RAM o de disco del diseño."""


class Reloj:
    """Reloj de una tanda: avisa cuando se cumple el tope de minutos."""

    def __init__(
        self,
        max_minutos: float,
        ahora: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0 < max_minutos <= TANDA_MAX_MIN:
            raise ValueError(
                f"max_minutos debe estar en (0, {TANDA_MAX_MIN}]; recibido {max_minutos}"
            )
        self._ahora = ahora
        self._limite = max_minutos * 60.0
        self._inicio = ahora()

    def agotado(self) -> bool:
        return self._ahora() - self._inicio >= self._limite


def ram_proceso_gb() -> float:
    """Pico de RSS del proceso más la memoria del driver MPS, si torch ya está cargado."""
    # ru_maxrss está en bytes en macOS y en kilobytes en Linux.
    unidad = 1 if sys.platform == "darwin" else 1024
    total = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unidad
    torch = sys.modules.get("torch")
    if torch is not None and torch.backends.mps.is_available():
        total += torch.mps.driver_allocated_memory()
    return total / 1e9


def ahora_utc() -> str:
    """Hora actual en UTC, `AAAA-MM-DDTHH:MM:SSZ` (hora de cálculo de cada registro y de cada JSON oficial)."""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def devolver_memoria() -> None:
    """Suelta al sistema la memoria liberada que el asignador de C aún retiene (glibc `malloc_trim`).

    Sin esto, tras construir y soltar una memoria de ~1 GB la memoria anónima residente queda inflada
    aunque nada la use, y la alerta de memoria salta por memoria que ya no está viva.
    """
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


def vram_pico_gb() -> float:
    """Pico de memoria de la GPU asignada por torch desde el último reinicio (0 si no hay CUDA)."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1e9


def reiniciar_vram() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def verificar_vram(tope_gb: float = TOPE_VRAM_GB) -> None:
    pico = vram_pico_gb()
    if pico > tope_gb:
        raise PresupuestoExcedido(f"pico de VRAM {pico:.2f} GB > tope {tope_gb:g} GB")


def ram_anonima_gb() -> float:
    """Memoria anónima residente ahora (RssAnon): la que el kernel no puede soltar y por la que mata.

    VmRSS y el pico de `ru_maxrss` incluyen además el archivo del modelo mapeado desde disco
    (RssFile), que el kernel recupera cuando hace falta; por eso no sirven para el tope.
    En macOS, que no tiene RssAnon, devuelve el pico de RSS.
    """
    if sys.platform != "linux":
        return ram_proceso_gb()
    for linea in Path("/proc/self/status").read_text().splitlines():
        if linea.startswith("RssAnon:"):
            return int(linea.split()[1]) * 1024 / 1e9
    raise RuntimeError("no encuentro RssAnon en /proc/self/status")


class MedidorAnon:
    """Muestrea la memoria anónima cada `intervalo` s y guarda el pico (un hilo auxiliar)."""

    def __init__(self, intervalo: float = 0.05) -> None:
        self.intervalo = intervalo
        self.pico_gb = 0.0
        self._parar = threading.Event()
        self._hilo = threading.Thread(target=self._correr, daemon=True)

    def _correr(self) -> None:
        while not self._parar.is_set():
            self.pico_gb = max(self.pico_gb, ram_anonima_gb())
            self._parar.wait(self.intervalo)

    def __enter__(self) -> "MedidorAnon":
        self.pico_gb = ram_anonima_gb()
        self._hilo.start()
        return self

    def __exit__(self, *a) -> None:
        self._parar.set()
        self._hilo.join()
        self.pico_gb = max(self.pico_gb, ram_anonima_gb())

    def verificar(self, tope_gb: float = RAM_MAX_GB) -> None:
        if self.pico_gb > tope_gb:
            raise PresupuestoExcedido(
                f"pico de memoria anónima {self.pico_gb:.2f} GB > tope {tope_gb:g} GB"
            )


def disco_proyecto_gb(raiz: Path) -> float:
    """Bytes de todos los archivos bajo `raiz`, entorno virtual y caché incluidos."""
    total = 0
    for carpeta, _, archivos in os.walk(raiz):
        for nombre in archivos:
            ruta = Path(carpeta) / nombre
            if not ruta.is_symlink():
                total += ruta.stat().st_size
    return total / 1e9


def leer_meminfo(texto: str) -> dict[str, int]:
    """Claves de /proc/meminfo con su valor en kB."""
    datos = {}
    for linea in texto.splitlines():
        clave, _, resto = linea.partition(":")
        if resto.split():
            datos[clave] = int(resto.split()[0])
    return datos


def disponible_gb_de(meminfo: str) -> float:
    return leer_meminfo(meminfo)["MemAvailable"] * 1024 / 1e9


def memoria_disponible_gb() -> float:
    return disponible_gb_de(Path("/proc/meminfo").read_text())


def verificar_carga(minimo_gb: float = MEMORIA_MINIMA_CARGA_GB) -> None:
    """No se carga un modelo con menos memoria disponible que el mínimo."""
    libre = memoria_disponible_gb()
    if libre < minimo_gb:
        raise PresupuestoExcedido(
            f"solo hay {libre:.1f} GB disponibles; no se carga con menos de {minimo_gb:g} GB"
        )


def swap_usado_gb() -> float:
    if sys.platform == "linux":
        m = leer_meminfo(Path("/proc/meminfo").read_text())
        return (m["SwapTotal"] - m["SwapFree"]) * 1024 / 1e9
    salida = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True
    ).stdout
    m = re.search(r"used = ([\d.]+)([MG])", salida)
    if m is None:
        raise RuntimeError(f"No pude leer vm.swapusage: {salida!r}")
    valor = float(m.group(1))
    return valor / 1024 if m.group(2) == "M" else valor


def verificar_presupuesto(raiz: Path) -> None:
    disco = disco_proyecto_gb(raiz)
    if disco > DISCO_MAX_GB:
        raise PresupuestoExcedido(f"disco {disco:.2f} GB > tope {DISCO_MAX_GB} GB")
    ram = ram_anonima_gb()
    if ram > RAM_MAX_GB:
        raise PresupuestoExcedido(f"RAM {ram:.2f} GB > tope {RAM_MAX_GB} GB")


def configurar_cache(raiz: Path) -> Path:
    """Manda la caché de Hugging Face dentro del proyecto para que el tope de disco la cuente."""
    destino = raiz / ".cache" / "hf"
    if "huggingface_hub" in sys.modules:
        import huggingface_hub.constants as c

        if not Path(c.HF_HUB_CACHE).resolve().is_relative_to(raiz.resolve()):
            raise RuntimeError(
                "huggingface_hub ya se importó con otra caché; importa memoria_interna primero"
            )
    destino.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(destino)
    # El token se queda donde lo deja `hf auth login`, fuera del proyecto.
    os.environ.setdefault(
        "HF_TOKEN_PATH", str(Path.home() / ".cache" / "huggingface" / "token")
    )
    return destino
