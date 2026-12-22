"""La negativa del evaluador a tocar p1–p3: por conjunto, por configuración congelada y por corrida única."""

import importlib.util
import json
from pathlib import Path

import pytest

from memoria_interna import cadena, congelar, entorno, modelos
from memoria_interna.congelar import CongeladoInvalido
from tests.test_congelar import _congelar_y_etiquetar, repo  # noqa: F401  (fixture)

P = {"p1", "p2", "p3"}


def test_desarrollo_no_pide_congelado(tmp_path):
    assert congelar.autorizar(tmp_path, "desarrollo", {"d1", "d2"}) is None


@pytest.mark.parametrize("conjunto", ["desarrollo", "reanudacion", "otro"])
def test_una_persona_de_prueba_no_se_abre_con_otro_conjunto_ni_estando_congelado(repo, conjunto):  # noqa: F811
    _congelar_y_etiquetar(repo)
    with pytest.raises(CongeladoInvalido, match="solo se corren con --conjunto prueba"):
        congelar.autorizar(repo, conjunto, {"d1", "p2"})


def test_el_conjunto_prueba_no_admite_desarrollo(repo):  # noqa: F811
    _congelar_y_etiquetar(repo)
    with pytest.raises(CongeladoInvalido, match="solo admite"):
        congelar.autorizar(repo, "prueba", {"p1", "d1"})


def test_la_prueba_exige_congelada_igual_a_la_etiqueta(repo):  # noqa: F811
    with pytest.raises(CongeladoInvalido, match="no está congelada"):
        congelar.autorizar(repo, "prueba", P)
    _congelar_y_etiquetar(repo)
    assert len(congelar.autorizar(repo, "prueba", P)) == 40
    ruta = repo / "config" / "congelada.json"
    ruta.write_text(ruta.read_text().replace("sinpref", "pref"))
    with pytest.raises(CongeladoInvalido, match="no coincide"):
        congelar.autorizar(repo, "prueba", P)


def test_la_prueba_no_se_corre_dos_veces(repo):  # noqa: F811
    _congelar_y_etiquetar(repo)
    (repo / "resultados" / "prueba").mkdir(parents=True)
    (repo / "resultados" / "prueba" / "COMPLETA").write_text("ok")
    with pytest.raises(CongeladoInvalido, match="ya está completa"):
        congelar.autorizar(repo, "prueba", P)


@pytest.fixture
def correr(monkeypatch):
    """scripts/correr.py con las marcas simuladas; cargar el modelo o leer una persona hace fallar la prueba."""
    from memoria_interna import ejecucion, personas

    ruta = Path(__file__).resolve().parent.parent / "scripts" / "correr.py"
    spec = importlib.util.spec_from_file_location("correr_en_prueba", ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(entorno, "fijar_hilos", lambda *a: None)
    monkeypatch.setattr(entorno, "comprobar_marcas", lambda: {})

    def prohibido(*a, **k):
        raise AssertionError("se intentó abrir una persona o cargar el modelo")

    monkeypatch.setattr(modelos, "cargar_real", prohibido)
    monkeypatch.setattr(personas, "cargar_persona", prohibido)
    monkeypatch.setattr(ejecucion, "unidades_de", prohibido)
    return m


def _configurar(m, repo, monkeypatch):
    cfg = {"plantilla": "asistente-a", "c": "base-n10-sinpref", "e": {"k": 4, "puntaje": "coseno", "umbral": None, "capas": "0-12"}}
    monkeypatch.setattr(m, "RAIZ", repo)
    monkeypatch.setattr(m, "CONFIG", repo / "config" / "desarrollo.json")
    monkeypatch.setattr(m, "CONGELADA", repo / "config" / "congelada.json")
    return cfg


@pytest.mark.parametrize("bloque", ["p_base", "p_borrado"])
def test_la_tanda_se_niega_antes_de_leer_nada_si_se_pide_un_bloque_de_prueba_como_desarrollo(correr, repo, monkeypatch, bloque):  # noqa: F811
    cfg = _configurar(correr, repo, monkeypatch)
    (repo / "config" / "desarrollo.json").write_text(json.dumps(cfg))
    (repo / "config" / "congelada.json").write_text(json.dumps(cfg))  # existe, pero sin etiqueta
    with pytest.raises(CongeladoInvalido, match="solo se corren con --conjunto prueba"):
        correr.tanda("desarrollo", bloque, 1.0)
    with pytest.raises(CongeladoInvalido, match="etiqueta"):
        correr.tanda("prueba", bloque, 1.0)


def test_pares_y_completa_tambien_exigen_el_congelado(correr, repo, monkeypatch):  # noqa: F811
    _configurar(correr, repo, monkeypatch)
    for f in (correr.pares, correr.completa):
        with pytest.raises(CongeladoInvalido, match="no está congelada"):
            f()


@pytest.mark.parametrize("nombre,conjunto", [("gpu-prueba", "desarrollo"), ("gpu-ajuste-E", "prueba"),
                                             ("gpu-reanudacion", "desarrollo"), ("gpu-prueba", "reanudacion")])
def test_cada_cadena_va_con_su_conjunto(nombre, conjunto, monkeypatch):
    monkeypatch.setattr("sys.argv", ["cadena", nombre, "--conjunto", conjunto])
    monkeypatch.setattr(cadena, "EntornoReal", lambda *a, **k: pytest.fail("no debía arrancar"))
    with pytest.raises(SystemExit) as e:
        cadena.main()
    assert e.value.code == 2
