"""Cadena de tandas: corre bloques uno tras otro y se detiene ante cualquier problema.

No importa torch: solo lanza procesos. Reglas de Victor (27 nov 2026):
- si una tanda falla (marcas, memoria disponible, error, nan o inf, presupuesto) no arranca la siguiente;
- ninguna cadena cruza un punto de revisión;
- si el código cambia a mitad de la cadena, para.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

MEMORIA_MINIMA_GB = 15.0
CODIGO = ("src", "scripts", "tests", "pyproject.toml", "uv.lock")


@dataclass(frozen=True)
class Etapa:
    tipo: str  # "tanda" | "seleccionar" | "tabla" | "revision"
    nombre: str


@dataclass(frozen=True)
class Resultado:
    exito: bool
    motivo: str


ETAPAS = {
    "desarrollo-P1P4-E0": [
        Etapa("verificar", "p1-p4"), Etapa("tanda", "e0"), Etapa("tabla", "E0"),
        Etapa("revision", "P1-P4 reales y E0 en desarrollo"),
    ],
    "desarrollo-E0-reanudar": [  # tras una parada de la cadena anterior; P1–P4 reales ya pasaron
        Etapa("tanda", "e0"), Etapa("tabla", "E0"), Etapa("revision", "P1-P4 reales y E0 en desarrollo"),
    ],
    # Colab con GPU (plataforma oficial desde el 2026-11-28): la regresión contra el piloto de CPU va tras cada bloque
    "gpu-desarrollo-A-D": [
        Etapa("tanda", "plantilla"), Etapa("regresion", "plantilla"), Etapa("seleccionar", "plantilla"),
        Etapa("tanda", "ab_t2"), Etapa("regresion", "ab_t2"),
        Etapa("tanda", "d"), Etapa("regresion", "d"),
        Etapa("tanda", "c_t1"), Etapa("regresion", "c_t1"), Etapa("seleccionar", "c"),
        Etapa("tanda", "c_t2"), Etapa("regresion", "c_t2"), Etapa("seleccionar", "c"),
        Etapa("regresion", "seleccion"), Etapa("tabla", "A-D"), Etapa("revision", "tabla de desarrollo A-D (GPU)"),
    ],
    "gpu-desarrollo-P1P4-E0": [
        Etapa("verificar", "p1-p4"), Etapa("tanda", "e0"), Etapa("regresion", "e0"), Etapa("tabla", "E0"),
        Etapa("revision", "P1-P4 reales y E0 en desarrollo (GPU)"),
    ],
    "gpu-ajuste-E": [  # tarea 15: etapas con T1, T2 de las 3 mejores, selección con la regla fija y tabla del punto 3
        Etapa("verificar", "calibrar-e"),
        Etapa("tanda", "e_s1"), Etapa("seleccionar", "e_s1"),
        Etapa("tanda", "e_s2"), Etapa("seleccionar", "e_s2"),
        Etapa("tanda", "e_s3"), Etapa("seleccionar", "e_s3"),
        Etapa("tanda", "e_t2"), Etapa("seleccionar", "e"),
        Etapa("tabla", "AJUSTE-E"), Etapa("revision", "configuración de E antes de congelar (punto 3)"),
    ],
    "gpu-reanudacion": [  # antes de congelar: ¿la VM nueva reproduce los resultados oficiales? (--conjunto reanudacion)
        Etapa("tanda", "reanudacion"), Etapa("verificar", "reanudacion"),
        Etapa("revision", "puerta de reanudación, antes de congelar"),
    ],
    "gpu-prueba": [  # tarea 17: de una sola pieza y una sola vez (--conjunto prueba)
        Etapa("tanda", "p_base"), Etapa("tanda", "p_borrado"),
        Etapa("verificar", "pares"), Etapa("verificar", "completa"), Etapa("tabla", "PRUEBA"),
        Etapa("revision", "la prueba terminó (punto 4)"),
    ],
    "gpu-diagnostico-E0": [  # secundario: después de pasar la puerta de regresión; no decide nada
        Etapa("tanda", "diag_e0"), Etapa("tabla", "DIAG"),
        Etapa("revision", "diagnóstico secundario de E0 (GPU)"),
    ],
    "desarrollo-A-D": [
        Etapa("tanda", "plantilla"), Etapa("seleccionar", "plantilla"),
        Etapa("tanda", "ab_t2"), Etapa("tanda", "d"),
        Etapa("tanda", "c_t1"), Etapa("seleccionar", "c"),
        Etapa("tanda", "c_t2"), Etapa("seleccionar", "c"),
        Etapa("tabla", "A-D"), Etapa("revision", "tabla de desarrollo A-D"),
    ],
}


def correr(etapas, entorno, max_tandas_por_bloque: int = 60, log=lambda *_: None) -> Resultado:
    def falla(motivo: str) -> Resultado:
        log(f"DETENIDA: {motivo}")
        return Resultado(False, motivo)

    if not entorno.arbol_limpio():
        return falla("hay cambios sin confirmar en el código (git); no se arranca")
    inicio = entorno.commit_actual()
    for etapa in etapas:
        if etapa.tipo == "revision":
            return Resultado(True, "punto de revisión")
        if etapa.tipo in ("seleccionar", "tabla", "verificar", "regresion"):
            codigo = entorno.ejecutar([etapa.tipo, etapa.nombre])
            if codigo != 0:
                return falla(f"{etapa.tipo} {etapa.nombre} terminó con código {codigo}")
            continue
        for _ in range(max_tandas_por_bloque):
            if entorno.memoria_disponible_gb() < MEMORIA_MINIMA_GB:
                return falla(f"hay menos de {MEMORIA_MINIMA_GB:g} GB disponibles")
            if entorno.commit_actual() != inicio or not entorno.arbol_limpio():
                return falla("el código cambió a mitad de la cadena")
            codigo = entorno.ejecutar(["tanda", etapa.nombre])
            if codigo != 0:
                return falla(f"la tanda {etapa.nombre} terminó con código {codigo}")
            estado = entorno.leer_estado(etapa)
            if estado.get("alerta"):
                return falla(f"la tanda {etapa.nombre} escribió una alerta: {estado['alerta']}")
            if estado.get("completo"):
                log(f"bloque {etapa.nombre} completo")
                break
            if estado.get("nuevos", 1) == 0:
                return falla(f"la tanda {etapa.nombre} no avanzó (sin progreso)")
        else:
            return falla(f"se alcanzó el tope de tandas del bloque {etapa.nombre}")
    return Resultado(True, "punto de revisión")


class EntornoReal:
    def __init__(self, raiz: Path, conjunto: str, max_minutos: float = 28.0) -> None:
        self.raiz, self.conjunto, self.max_minutos = raiz, conjunto, max_minutos
        self.log_ruta = raiz / "resultados" / conjunto / "cadena.log"
        self.log_ruta.parent.mkdir(parents=True, exist_ok=True)

    def _comando(self, orden: list[str]) -> list[str]:
        colab = os.environ.get("MEMORIA_PLATAFORMA") == "colab-gpu"
        lanzador = self.raiz / "scripts" / ("colab/lanzar_colab.sh" if colab else "lanzar.sh")
        cmd = [str(lanzador), str(self.raiz / ".venv" / "bin" / "python"), str(self.raiz / "scripts" / "correr.py")]
        if orden[0] == "verificar":  # "verificar p1-p4" -> correr.py p1-p4
            return cmd + [orden[1], "--conjunto", self.conjunto]
        cmd += [orden[0], "--conjunto", self.conjunto] + orden[1:]
        if orden[0] == "tanda":
            cmd += ["--max-minutos", str(self.max_minutos)]
        return cmd

    def ejecutar(self, orden: list[str]) -> int:
        with self.log_ruta.open("ab") as log:
            log.write(f"\n$ {' '.join(orden)}\n".encode())
            return subprocess.run(self._comando(orden), stdout=log, stderr=subprocess.STDOUT, cwd=self.raiz).returncode

    def leer_estado(self, etapa: Etapa) -> dict:
        ruta = self.raiz / "resultados" / self.conjunto / "estado" / f"{etapa.nombre}.json"
        return json.loads(ruta.read_text()) if ruta.exists() else {}

    def _git(self, *args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=self.raiz, check=True).stdout

    def commit_actual(self) -> str:
        return self._git("rev-parse", "HEAD").strip()

    def arbol_limpio(self) -> bool:
        return self._git("status", "--porcelain", "--", *CODIGO).strip() == ""

    def memoria_disponible_gb(self) -> float:
        for linea in Path("/proc/meminfo").read_text().splitlines():
            if linea.startswith("MemAvailable:"):
                return int(linea.split()[1]) * 1024 / 1e9
        raise RuntimeError("no encuentro MemAvailable")


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cadena", choices=sorted(ETAPAS))
    ap.add_argument("--conjunto", default="desarrollo")
    a = ap.parse_args()
    raiz = Path(__file__).resolve().parents[2]
    if (a.cadena == "gpu-prueba") != (a.conjunto == "prueba") or (a.cadena == "gpu-reanudacion") != (a.conjunto == "reanudacion"):
        ap.error(f"la cadena {a.cadena} no va con --conjunto {a.conjunto}")
    entorno = EntornoReal(raiz, a.conjunto)

    def log(*m):
        with entorno.log_ruta.open("a") as f:
            f.write(" ".join(map(str, m)) + "\n")
        print(*m, flush=True)

    r = correr(ETAPAS[a.cadena], entorno, log=log)
    log("FIN", "exito" if r.exito else "FALLO", r.motivo)
    return 0 if r.exito else 1


if __name__ == "__main__":
    sys.exit(main())
