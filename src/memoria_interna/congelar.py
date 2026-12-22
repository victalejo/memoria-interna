"""Congelado de la configuración (tarea 16) y las guardas que impiden tocar la prueba sin ella."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from memoria_interna.entorno import PAQUETES
from memoria_interna.personas import PRUEBA

ETIQUETA = "congelado"
ARCHIVO = Path("config") / "congelada.json"
# Lo que no puede cambiar tras el congelado: el código, la configuración, el evaluador y el entorno de la VM. Los
# scripts de transporte del Mac (colab.sh, subir_pesos.sh, vigilar.sh) no calculan nada y quedan libres.
GUARDADO = (
    "src", "config", "scripts/correr.py", "scripts/veredicto.py", "scripts/colab/lanzar_colab.sh",
    "scripts/colab/requisitos.txt", "pyproject.toml", "uv.lock",
)
PUERTA = Path("resultados") / "reanudacion" / "reanudacion.json"
CLAVES_PLATAFORMA = ("gpu", "cuda", "torch")


class CongeladoInvalido(RuntimeError):
    """La configuración congelada no es la del commit etiquetado, o el código cambió desde entonces."""


def _git(raiz: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=raiz)
    if r.returncode != 0:
        raise CongeladoInvalido(f"git {' '.join(args)}: {r.stderr.strip() or 'falló'}")
    return r.stdout


def cambios_sin_confirmar(raiz: Path) -> list[str]:
    salida = _git(raiz, "status", "--porcelain", "--", *GUARDADO)
    return [l for l in salida.splitlines() if l.strip()]


def version_de(freeze: str, paquete: str) -> str | None:
    m = re.search(rf"^{re.escape(paquete)}==(\S+)$", freeze, flags=re.MULTILINE | re.IGNORECASE)
    return m.group(1) if m else None


def construir(cfg: dict, freeze: str, plataforma: dict, hora_utc: str, modelo: str, revision: str) -> dict:
    """Contenido de `congelada.json`. `cfg` es `config/desarrollo.json` con plantilla, C y E ya elegidas."""
    faltan = [k for k in ("plantilla", "c", "e", "hashes_personas", "prefeval_commit", "semilla_reparto") if k not in cfg]
    if faltan:
        raise ValueError(f"falta en la configuración de desarrollo: {faltan}")
    return {
        "modelo": modelo, "revision": revision, "dtype": "float32",
        "plantilla": cfg["plantilla"], "c": cfg["c"], "e": cfg["e"],
        "semilla_reparto": cfg["semilla_reparto"], "prefeval_commit": cfg["prefeval_commit"],
        "hashes_personas": cfg["hashes_personas"],
        "versiones": {p: version_de(freeze, p) for p in PAQUETES},
        "plataforma": plataforma, "congelada_utc": hora_utc,
    }


def congelar(raiz: Path, contenido: dict) -> Path:
    """Escribe `config/congelada.json`. Se niega si hay cambios sin confirmar en lo guardado."""
    sucios = cambios_sin_confirmar(raiz)
    if sucios:
        raise CongeladoInvalido("hay cambios sin confirmar en el código, la configuración o el entorno: " + "; ".join(sucios))
    ruta = raiz / ARCHIVO
    if ruta.exists():
        raise CongeladoInvalido("ya existe config/congelada.json: no se vuelve a congelar")
    ruta.write_text(json.dumps(contenido, indent=2, sort_keys=True) + "\n")
    return ruta


def diferencias_de_maquina(esperada: dict, versiones_esperadas: dict, plataforma: dict, versiones: dict) -> list[str]:
    """En qué difiere la máquina de lo esperado (GPU, CUDA, torch y las cinco versiones). Un dato ausente cuenta como diferencia."""
    pares = [(k, esperada.get(k), plataforma.get(k)) for k in CLAVES_PLATAFORMA]
    pares += [(f"versión de {p}", versiones_esperadas.get(p), versiones.get(p)) for p in PAQUETES]
    return [f"{k}: se espera {a!r} y hay {b!r}" for k, a, b in pares if a is None or a != b]


def de_la_puerta(raiz: Path) -> tuple[dict, dict]:
    """(plataforma, versiones) de la VM donde pasó la puerta de reanudación. Sin una puerta que pase no se congela."""
    ruta = raiz / PUERTA
    if not ruta.exists():
        raise CongeladoInvalido(f"no existe {PUERTA}: antes de congelar tiene que pasar la puerta de reanudación")
    puerta = json.loads(ruta.read_text())
    if puerta.get("pasa") is not True:
        raise CongeladoInvalido("la puerta de reanudación no pasó: no se congela")
    cambios = _git(raiz, "diff", "--name-only", puerta["commit"], "--", *GUARDADO).split()
    if cambios:
        raise CongeladoInvalido(f"cambió algo después de la puerta de reanudación, hay que repetirla: {cambios}")
    return puerta["plataforma"], puerta["versiones"]


def como_freeze(versiones: dict) -> str:
    return "".join(f"{p}=={v}\n" for p, v in versiones.items())


def hash_de(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def verificar_congelado(raiz: Path) -> str:
    """Devuelve el commit congelado si la prueba puede correr; si no, lanza `CongeladoInvalido`."""
    ruta = raiz / ARCHIVO
    if not ruta.exists():
        raise CongeladoInvalido("no existe config/congelada.json: la configuración no está congelada")
    try:
        commit = _git(raiz, "rev-parse", "--verify", "-q", f"refs/tags/{ETIQUETA}^{{commit}}").strip()
    except CongeladoInvalido as e:
        raise CongeladoInvalido(f"no existe la etiqueta {ETIQUETA!r}") from e
    en_etiqueta = _git(raiz, "show", f"{ETIQUETA}:{ARCHIVO.as_posix()}")
    if hashlib.sha256(en_etiqueta.encode()).hexdigest() != hash_de(ruta):
        raise CongeladoInvalido("config/congelada.json no coincide con el del commit etiquetado")
    if _git(raiz, "diff", "--name-only", ETIQUETA, "--", *GUARDADO).strip():
        raise CongeladoInvalido("el código, la configuración o el entorno difieren de la etiqueta congelado")
    sucios = cambios_sin_confirmar(raiz)
    if sucios:
        raise CongeladoInvalido("hay cambios sin confirmar en el código, la configuración o el entorno: " + "; ".join(sucios))
    return commit


def prueba_completa(raiz: Path) -> bool:
    return (raiz / "resultados" / "prueba" / "COMPLETA").exists()


def autorizar(raiz: Path, conjunto: str, personas_pedidas) -> str | None:
    """Puerta del evaluador, antes de abrir ninguna persona. Devuelve el commit congelado si es la prueba, o None.

    Las personas de prueba solo se tocan con `--conjunto prueba`, con la configuración igual a la etiquetada y una sola
    vez. Sin esto bastaría pedir un bloque de prueba con otro conjunto para saltarse el congelado.
    """
    de_prueba = {p for p in personas_pedidas if p in PRUEBA}
    if conjunto != "prueba":
        if de_prueba:
            raise CongeladoInvalido(f"{sorted(de_prueba)} son personas de prueba: solo se corren con --conjunto prueba")
        return None
    if set(personas_pedidas) - de_prueba:
        raise CongeladoInvalido("--conjunto prueba solo admite personas de prueba")
    if prueba_completa(raiz):
        raise CongeladoInvalido("la prueba ya está completa (resultados/prueba/COMPLETA): no se corre otra vez")
    return verificar_congelado(raiz)


def verificar_vm_y_datos(raiz: Path, plataforma: dict, versiones: dict) -> None:
    """Antes de leer ninguna persona de prueba: la VM y los archivos p1–p3 son los que dice `congelada.json`.

    De los datos solo se calcula el SHA-256; no se interpreta el contenido.
    """
    c = json.loads((raiz / ARCHIVO).read_text())
    difs = diferencias_de_maquina(c["plataforma"], c["versiones"], plataforma, versiones)
    if difs:
        raise CongeladoInvalido("la máquina no es la de config/congelada.json: " + "; ".join(difs))
    for p in PRUEBA:
        ruta = raiz / "datos" / "prueba" / f"{p}.json"
        if not ruta.exists():
            raise CongeladoInvalido(f"falta datos/prueba/{p}.json")
        if hash_de(ruta) != c["hashes_personas"].get(p):
            raise CongeladoInvalido(f"el sha256 de datos/prueba/{p}.json no coincide con hashes_personas")
