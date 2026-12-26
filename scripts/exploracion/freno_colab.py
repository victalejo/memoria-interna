"""Vigilante que vive en la máquina de Colab y la borra al llegar a su límite, aunque el Mac esté dormido o el programa principal muera.

  freno_colab.py lanzar --inicio EPOCH --minutos N [--espera M]   lo deja corriendo aparte, en su propia sesión
  freno_colab.py vivo                                            0 si está corriendo y latió hace menos de 30 s

Se borra a los N minutos de `inicio` (la hora en que se creó la máquina, en segundos). Antes, si aparece TERMINADO, espera como mucho
M minutos a que aparezca COPIADO. Solo usa la biblioteca estándar: no depende del entorno del proyecto.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

CARPETA = Path(os.environ.get("FRENO_CARPETA", "/content/freno"))
CADA, LATIDO_MAX = 5, 30


def motivo(ahora: float, limite: float, espera: float, terminado: float | None, copiado: bool) -> str | None:
    """Por qué hay que borrar la máquina ya, o None. `terminado`: cuándo apareció esa marca."""
    if ahora >= limite:
        return "límite de tiempo"
    if terminado is not None and copiado:
        return "terminado y copiado"
    if terminado is not None and ahora >= terminado + espera:
        return "terminado, sin copiar a tiempo"
    return None


def borrar_maquina() -> None:
    """Lo mismo que google.colab.runtime.unassign, sin necesitar el cuaderno."""
    pedido = urllib.request.Request(f"http://{os.environ['TBE_RUNTIME_ADDR']}/unassign", data=b"", method="POST")
    with urllib.request.urlopen(pedido, timeout=20) as r:
        if r.status != 200:
            raise RuntimeError(f"respuesta {r.status}")


def vigilar(carpeta: Path, limite: float, espera: float, borrar: Callable[[], None] = borrar_maquina, reloj: Callable[[], float] = time.time, dormir: Callable[[float], None] = time.sleep) -> str:
    def decir(texto: str) -> None:
        with (carpeta / "registro.txt").open("a") as f:
            f.write(f"{time.strftime('%H:%M:%S', time.gmtime(reloj()))} {texto}\n")

    decir(f"vigilo hasta {time.strftime('%H:%M:%S', time.gmtime(limite))} UTC")
    while True:
        marca = carpeta / "TERMINADO"
        m = motivo(reloj(), limite, espera, marca.stat().st_mtime if marca.exists() else None, (carpeta / "COPIADO").exists())
        if m:
            decir(m)
            try:
                borrar()
                decir("borrado pedido")
                return m
            except Exception as e:  # noqa: BLE001  (pase lo que pase, se vuelve a intentar)
                decir(f"falló: {e!r}")
        (carpeta / "latido").write_text(str(reloj()))
        dormir(CADA)


def vivo(carpeta: Path = CARPETA) -> bool:
    x = carpeta / "latido"
    return x.exists() and time.time() - float(x.read_text() or 0) < LATIDO_MAX


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["lanzar", "vigilar", "vivo"])
    ap.add_argument("--inicio", type=float)
    ap.add_argument("--minutos", type=float)
    ap.add_argument("--espera", type=float, default=10.0)
    a = ap.parse_args()
    if a.orden == "vivo":
        print("freno vivo" if vivo() else "SIN FRENO")
        return 0 if vivo() else 1
    if a.orden == "vigilar":
        vigilar(CARPETA, a.inicio + 60 * a.minutos, 60 * a.espera)
        return 0
    if "TBE_RUNTIME_ADDR" not in os.environ:
        print("SIN FRENO: falta TBE_RUNTIME_ADDR")
        return 1
    CARPETA.mkdir(parents=True, exist_ok=True)
    orden = [sys.executable, os.path.abspath(__file__), "vigilar", *sys.argv[2:]]
    subprocess.Popen(orden, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=(CARPETA / "errores.txt").open("w"))
    for _ in range(20):
        time.sleep(0.5)
        if vivo():
            print("freno vivo:", (CARPETA / "registro.txt").read_text().strip())
            return 0
    print("SIN FRENO:", (CARPETA / "errores.txt").read_text()[-500:])
    return 1


if __name__ == "__main__":
    sys.exit(main())
