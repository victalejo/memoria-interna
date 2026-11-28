import os
import sys
from pathlib import Path

import pytest

from memoria_interna import limites
from memoria_interna.limites import PresupuestoExcedido, Reloj


def test_constantes_del_diseno():
    assert limites.RAM_MAX_GB == 14.0
    assert limites.DISCO_MAX_GB == 15.0
    assert limites.TANDA_MAX_MIN == 30.0


def test_reloj_rechaza_mas_de_30_minutos():
    with pytest.raises(ValueError):
        Reloj(31)


def test_reloj_rechaza_tope_no_positivo():
    with pytest.raises(ValueError):
        Reloj(0)


def test_reloj_se_agota_al_cumplir_el_tope():
    t = [100.0]
    reloj = Reloj(2, ahora=lambda: t[0])
    assert not reloj.agotado()
    t[0] = 100.0 + 119.9
    assert not reloj.agotado()
    t[0] = 100.0 + 120.0
    assert reloj.agotado()


def test_verificar_presupuesto_lanza_si_el_disco_pasa_de_10(monkeypatch, tmp_path):
    monkeypatch.setattr(limites, "disco_proyecto_gb", lambda raiz: 15.1)
    monkeypatch.setattr(limites, "ram_anonima_gb", lambda: 1.0)
    with pytest.raises(PresupuestoExcedido, match="disco"):
        limites.verificar_presupuesto(tmp_path)


def test_verificar_presupuesto_lanza_si_la_ram_pasa_de_10(monkeypatch, tmp_path):
    monkeypatch.setattr(limites, "disco_proyecto_gb", lambda raiz: 1.0)
    monkeypatch.setattr(limites, "ram_anonima_gb", lambda: 14.5)
    with pytest.raises(PresupuestoExcedido, match="RAM"):
        limites.verificar_presupuesto(tmp_path)


def test_verificar_presupuesto_pasa_dentro_de_los_topes(monkeypatch, tmp_path):
    monkeypatch.setattr(limites, "disco_proyecto_gb", lambda raiz: 14.9)
    monkeypatch.setattr(limites, "ram_anonima_gb", lambda: 13.9)
    limites.verificar_presupuesto(tmp_path)


def test_disco_proyecto_suma_los_archivos(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"0" * 1_000_000)
    (tmp_path / "y.bin").write_bytes(b"0" * 500_000)
    assert limites.disco_proyecto_gb(tmp_path) == pytest.approx(1_500_000 / 1e9, rel=1e-6)


def test_disco_proyecto_incluye_el_entorno_virtual(tmp_path):
    # Conservador: el tope de 10 GB del diseño cuenta todo el proyecto.
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "gordo.bin").write_bytes(b"0" * 2_000_000)
    (tmp_path / "x.bin").write_bytes(b"0" * 1_000)
    assert limites.disco_proyecto_gb(tmp_path) == pytest.approx(2_001_000 / 1e9, rel=1e-6)


def test_configurar_cache_falla_si_hf_ya_se_importo_con_otra_cache(tmp_path):
    import huggingface_hub.constants  # noqa: F401  (la prueba no depende del orden)
    with pytest.raises(RuntimeError, match="importa memoria_interna primero"):
        limites.configurar_cache(tmp_path)


def test_ram_es_un_numero_razonable():
    assert 0.01 < limites.ram_proceso_gb() < 14


def test_importar_el_paquete_manda_la_cache_de_hf_dentro_del_proyecto():
    import subprocess, sys
    codigo = (
        "import memoria_interna.modelos, huggingface_hub.constants as c;"
        "print(c.HF_HUB_CACHE)"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
    salida = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, env=env)
    raiz = Path(limites.__file__).resolve().parents[2]
    assert Path(salida.stdout.strip()).resolve().is_relative_to(raiz), salida.stdout + salida.stderr


@pytest.mark.skipif(sys.platform != "darwin", reason="usa sysctl de macOS")
def test_swap_es_numero_no_negativo():
    assert limites.swap_usado_gb() >= 0


def test_el_token_de_hf_se_busca_fuera_del_proyecto():
    # La caché va dentro del proyecto (tope de disco), pero el token no: se queda en el
    # sitio por defecto de `hf auth login` y nunca entra en la carpeta del proyecto.
    import subprocess
    codigo = "import memoria_interna, huggingface_hub.constants as c; print(c.HF_TOKEN_PATH)"
    env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
    salida = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, env=env)
    raiz = Path(limites.__file__).resolve().parents[2]
    ruta = Path(salida.stdout.strip())
    assert ruta == Path.home() / ".cache" / "huggingface" / "token", salida.stdout + salida.stderr
    assert not ruta.resolve().is_relative_to(raiz)


@pytest.mark.skipif(sys.platform != "linux", reason="compara con /proc de Linux")
def test_ram_del_proceso_coincide_con_el_pico_de_proc_status():
    pico_kb = next(
        int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmHWM:")
    )
    esperado = pico_kb * 1024 / 1e9
    assert limites.ram_proceso_gb() == pytest.approx(esperado, rel=0.1)


@pytest.mark.skipif(sys.platform != "linux", reason="lee /proc/meminfo")
def test_swap_y_memoria_disponible_en_linux():
    assert limites.swap_usado_gb() == 0.0  # iap-dev-01 no tiene swap
    assert limites.memoria_disponible_gb() > 0


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="lee /proc/self/status")


@linux_only
def test_ram_anonima_coincide_con_rssanon_de_proc():
    kb = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("RssAnon:"))
    assert limites.ram_anonima_gb() == pytest.approx(kb * 1024 / 1e9, rel=0.2, abs=0.02)


@linux_only
def test_el_medidor_registra_el_pico_anonimo_aunque_se_libere():
    with limites.MedidorAnon(intervalo=0.01) as m:
        antes = limites.ram_anonima_gb()
        b = bytearray(300_000_000)
        b[::4096] = b"x" * len(b[::4096])  # tocar las páginas para que cuenten como residentes
        import time as _t; _t.sleep(0.1)
        del b
    assert m.pico_gb >= antes + 0.25
    assert limites.ram_anonima_gb() < m.pico_gb


@linux_only
def test_el_medidor_lanza_si_el_pico_pasa_del_tope():
    with limites.MedidorAnon(intervalo=0.01) as m:
        pass
    with pytest.raises(PresupuestoExcedido, match="anónima"):
        m.verificar(tope_gb=0.001)
    m.verificar(tope_gb=1000)


def test_umbral_de_alerta_de_memoria_anonima_es_13_gb_y_el_tope_duro_sigue_en_14():
    assert limites.ALERTA_ANON_GB == 13.0
    assert limites.RAM_MAX_GB == 14.0


def test_devolver_memoria_no_falla_y_no_cambia_lo_que_esta_vivo():
    viva = bytearray(10_000_000)
    limites.devolver_memoria()
    assert len(viva) == 10_000_000


@pytest.mark.skipif(sys.platform != "linux", reason="malloc_trim es de glibc")
def test_devolver_memoria_baja_la_memoria_anonima_tras_liberar_muchos_objetos_pequenos():
    objetos = [bytearray(2000) for _ in range(120_000)]  # ~240 MB en el montón, no en mmap
    antes = limites.ram_anonima_gb()
    del objetos
    limites.devolver_memoria()
    assert limites.ram_anonima_gb() < antes - 0.1


def test_ahora_utc_tiene_el_formato_iso_con_z():
    import re

    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", limites.ahora_utc())
