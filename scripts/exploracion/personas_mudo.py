"""Para que ningún texto de una persona salga del programa: ni por pantalla, ni en un error, ni por la red.

Mientras corre `mudo`, la salida normal y la de errores del proceso van a /dev/null, también las de las bibliotecas en C.
Solo se ve lo que se escribe con `decir`, y de una excepción solo salen su tipo y el sitio del código.
"""

from __future__ import annotations

import contextlib
import os
import sys
import traceback
from collections.abc import Callable
from pathlib import Path

AQUI = Path(__file__).resolve().parents[2]
_RED = ("socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind")


def sin_red() -> None:
    """Desde aquí, y hasta que el proceso termine, cualquier intento de usar la red falla."""
    os.environ |= {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"}

    def vigilar(evento: str, _args) -> None:
        if evento in _RED:
            raise PermissionError("sin red")

    sys.addaudithook(vigilar)


def sitio(e: BaseException) -> str:
    """Archivo y línea del último paso por el código del proyecto. Nunca el mensaje: puede citar el texto que falló."""
    propios = [f for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).is_relative_to(AQUI) and ".venv" not in f.filename]
    return f"{Path(propios[-1].filename).name}:{propios[-1].lineno}" if propios else "fuera del proyecto"


def mudo(f: Callable[[Callable[[str], None]], int]) -> int:
    """Corre `f(decir)` en silencio y devuelve su código; 2 si algo falla."""
    sys.stdout.flush()
    sys.stderr.flush()
    copias = os.dup(1), os.dup(2)
    nulo = os.open(os.devnull, os.O_WRONLY)

    def decir(texto: str) -> None:
        os.write(copias[0], (texto + "\n").encode())

    try:
        os.dup2(nulo, 1)
        os.dup2(nulo, 2)
        try:  # también los objetos de Python, por si alguno no escribe en los descriptores 1 y 2
            with open(os.devnull, "w") as nada, contextlib.redirect_stdout(nada), contextlib.redirect_stderr(nada):
                return f(decir)
        except BaseException as e:  # noqa: BLE001  (también Ctrl-C: su traza enseñaría variables o textos)
            decir(f"ERROR {type(e).__name__} en {sitio(e)}")
            return 2
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os.dup2(copias[0], 1)
            os.dup2(copias[1], 2)
            for d in (*copias, nulo):
                os.close(d)
