"""Marcas del servidor (iap-dev-01): hilos, prioridad, OOM y tope de memoria."""

import subprocess
import sys
from pathlib import Path

import pytest

from memoria_interna import entorno, limites
from memoria_interna.limites import PresupuestoExcedido

RAIZ = Path(__file__).resolve().parent.parent

MEMINFO = """MemTotal:       24000000 kB
MemFree:         9000000 kB
MemAvailable:   16777216 kB
SwapTotal:             0 kB
SwapFree:              0 kB
"""


def test_leer_meminfo_devuelve_kb_por_clave():
    datos = limites.leer_meminfo(MEMINFO)
    assert datos["MemAvailable"] == 16777216
    assert datos["SwapTotal"] == 0


def test_memoria_disponible_en_gb_decimales():
    assert limites.disponible_gb_de(MEMINFO) == pytest.approx(16777216 * 1024 / 1e9)


def test_verificar_carga_rechaza_menos_de_15_gb(monkeypatch):
    monkeypatch.setattr(limites, "memoria_disponible_gb", lambda: 14.9)
    with pytest.raises(PresupuestoExcedido, match="15"):
        limites.verificar_carga()


def test_verificar_carga_acepta_15_gb(monkeypatch):
    monkeypatch.setattr(limites, "memoria_disponible_gb", lambda: 15.0)
    limites.verificar_carga()


def test_constantes_del_servidor():
    assert limites.RAM_MAX_GB == 14.0
    assert limites.DISCO_MAX_GB == 15.0
    assert limites.MEMORIA_MINIMA_CARGA_GB == 15.0
    assert entorno.HILOS == 6


def _marcas(**cambios):
    base = {
        "oom_score_adj": 1000,
        "nice": 19,
        "hilos_torch": 6,
        "memory_max": 14_000_000_000,
        "swap_max": 0,
    }
    return base | cambios


@pytest.mark.parametrize(
    "cambio,texto",
    [
        ({"oom_score_adj": 0}, "oom_score_adj"),
        ({"nice": 0}, "nice"),
        ({"hilos_torch": 8}, "hilos"),
        ({"memory_max": None}, "memory.max"),
        ({"memory_max": 15_000_000_000}, "memory.max"),
        ({"swap_max": None}, "swap"),
    ],
)
def test_comprobar_marcas_falla_si_una_marca_no_aplica(monkeypatch, cambio, texto):
    monkeypatch.setattr(entorno, "marcas_actuales", lambda: _marcas(**cambio))
    with pytest.raises(PresupuestoExcedido, match=texto):
        entorno.comprobar_marcas()


def test_comprobar_marcas_pasa_con_todas_aplicadas(monkeypatch):
    monkeypatch.setattr(entorno, "marcas_actuales", lambda: _marcas())
    entorno.comprobar_marcas()


def _systemd_de_usuario() -> bool:
    try:
        return subprocess.run(["systemd-run", "--user", "--scope", "-q", "true"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


linux = pytest.mark.skipif(
    sys.platform != "linux" or not _systemd_de_usuario(), reason="marcas del servidor: requiere systemd de usuario"
)


@linux
def test_lanzar_aplica_todas_las_marcas_de_verdad():
    codigo = (
        "from memoria_interna import entorno; entorno.fijar_hilos();"
        "entorno.comprobar_marcas(); print(entorno.marcas_actuales())"
    )
    r = subprocess.run(
        [str(RAIZ / "scripts" / "lanzar.sh"), sys.executable, "-c", codigo],
        capture_output=True, text=True, cwd=RAIZ,
    )
    assert r.returncode == 0, r.stdout + r.stderr


@linux
def test_sin_lanzar_las_marcas_no_estan_y_comprobar_falla():
    codigo = "from memoria_interna import entorno; entorno.fijar_hilos(); entorno.comprobar_marcas()"
    r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, cwd=RAIZ)
    assert r.returncode != 0
    assert "PresupuestoExcedido" in r.stderr


@linux
def test_el_tope_de_memoria_mata_al_proceso_dentro_del_cgroup():
    # Pedir 200 MB con un tope de 100 MB: el kernel debe matar este proceso, no otro.
    r = subprocess.run(
        ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=100000000", "-p", "MemorySwapMax=0",
         sys.executable, "-c", "b = bytearray(200_000_000); b[::4096] = b'x' * len(b[::4096]); print('sobrevivio')"],
        capture_output=True, text=True,
    )
    assert "sobrevivio" not in r.stdout
    assert r.returncode != 0
