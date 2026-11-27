import os
from pathlib import Path

import pytest

from memoria_interna import limites
from memoria_interna.limites import PresupuestoExcedido, Reloj


def test_constantes_del_diseno():
    assert limites.RAM_MAX_GB == 10.0
    assert limites.DISCO_MAX_GB == 10.0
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
    monkeypatch.setattr(limites, "disco_proyecto_gb", lambda raiz: 10.1)
    monkeypatch.setattr(limites, "ram_proceso_gb", lambda: 1.0)
    with pytest.raises(PresupuestoExcedido, match="disco"):
        limites.verificar_presupuesto(tmp_path)


def test_verificar_presupuesto_lanza_si_la_ram_pasa_de_10(monkeypatch, tmp_path):
    monkeypatch.setattr(limites, "disco_proyecto_gb", lambda raiz: 1.0)
    monkeypatch.setattr(limites, "ram_proceso_gb", lambda: 10.5)
    with pytest.raises(PresupuestoExcedido, match="RAM"):
        limites.verificar_presupuesto(tmp_path)


def test_verificar_presupuesto_pasa_dentro_de_los_topes(monkeypatch, tmp_path):
    monkeypatch.setattr(limites, "disco_proyecto_gb", lambda raiz: 9.9)
    monkeypatch.setattr(limites, "ram_proceso_gb", lambda: 9.9)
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


def test_hf_home_queda_dentro_de_la_raiz(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HOME", raising=False)
    destino = limites.configurar_cache(tmp_path)
    assert Path(os.environ["HF_HOME"]) == destino
    assert destino.resolve().is_relative_to(tmp_path.resolve())


def test_ram_y_swap_son_numeros_razonables():
    assert 0 < limites.ram_proceso_gb() < 10
    assert limites.swap_usado_gb() >= 0
