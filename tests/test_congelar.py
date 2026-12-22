import json
import subprocess

import pytest

from memoria_interna import congelar
from memoria_interna.congelar import CongeladoInvalido

CFG = {"plantilla": "asistente-a", "c": "base-n10-sinpref", "e": {"k": 4, "puntaje": "coseno", "umbral": None, "capas": "0-12"},
       "hashes_personas": {"d1": "x"}, "prefeval_commit": "abc", "semilla_reparto": 1}
FREEZE = "torch==2.15.0+cu132\ntransformers==5.24.1\nnumpy==2.0.0\n"
PLAT = {"plataforma": "colab-gpu", "gpu": "NVIDIA L4"}


def git(raiz, *a):
    subprocess.run(["git", *a], cwd=raiz, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
                        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": str(raiz)})


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    for d in ("src", "config", "resultados"):
        (tmp_path / d).mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "config" / "desarrollo.json").write_text("{}\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "base")
    return tmp_path


def _contenido():
    return congelar.construir(CFG, FREEZE, PLAT, "2026-11-29T00:00:00Z", "google/gemma-2-2b-it", "rev")


def _congelar_y_etiquetar(repo):
    congelar.congelar(repo, _contenido())
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "chore: configuración congelada")
    git(repo, "tag", "congelado")


def test_el_contenido_trae_lo_pedido():
    c = _contenido()
    assert c["plantilla"] == "asistente-a" and c["c"] == "base-n10-sinpref" and c["e"]["k"] == 4
    assert c["modelo"] == "google/gemma-2-2b-it" and c["revision"] == "rev" and c["dtype"] == "float32"
    assert c["plataforma"]["gpu"] == "NVIDIA L4" and c["versiones"]["torch"] == "2.15.0+cu132"
    assert c["semilla_reparto"] == 1 and c["prefeval_commit"] == "abc" and c["hashes_personas"] == {"d1": "x"}


def test_se_niega_si_falta_algo_de_lo_elegido():
    with pytest.raises(ValueError, match="falta"):
        congelar.construir({"plantilla": "a"}, FREEZE, PLAT, "t", "m", "r")


def test_se_niega_con_cambios_sin_confirmar_en_src_o_config(repo):
    (repo / "src" / "a.py").write_text("x = 2\n")
    with pytest.raises(CongeladoInvalido, match="sin confirmar"):
        congelar.congelar(repo, _contenido())
    assert not (repo / "config" / "congelada.json").exists()
    git(repo, "checkout", "--", "src")
    (repo / "config" / "otra.json").write_text("{}")  # archivo nuevo sin seguimiento
    with pytest.raises(CongeladoInvalido, match="sin confirmar"):
        congelar.congelar(repo, _contenido())


def test_no_se_congela_dos_veces(repo):
    _congelar_y_etiquetar(repo)
    with pytest.raises(CongeladoInvalido, match="ya existe"):
        congelar.congelar(repo, _contenido())


def test_la_prueba_no_corre_sin_congelar_ni_sin_etiqueta(repo):
    with pytest.raises(CongeladoInvalido, match="no está congelada"):
        congelar.verificar_congelado(repo)
    congelar.congelar(repo, _contenido())
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "x")
    with pytest.raises(CongeladoInvalido, match="etiqueta"):
        congelar.verificar_congelado(repo)


def test_con_todo_en_regla_devuelve_el_commit_congelado(repo):
    _congelar_y_etiquetar(repo)
    commit = congelar.verificar_congelado(repo)
    assert len(commit) == 40
    (repo / "resultados" / "x.txt").write_text("datos")  # lo demás puede cambiar
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "datos")
    assert congelar.verificar_congelado(repo) == commit  # el commit congelado no cambia con commits posteriores


def test_se_niega_si_congelada_json_no_es_el_de_la_etiqueta(repo):
    _congelar_y_etiquetar(repo)
    ruta = repo / "config" / "congelada.json"
    ruta.write_text(ruta.read_text().replace("asistente-a", "otra"))
    with pytest.raises(CongeladoInvalido, match="no coincide"):
        congelar.verificar_congelado(repo)


def test_se_niega_si_src_cambia_despues_del_congelado(repo):
    _congelar_y_etiquetar(repo)
    (repo / "src" / "a.py").write_text("x = 3\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "cambio posterior")
    with pytest.raises(CongeladoInvalido, match="difieren de la etiqueta"):
        congelar.verificar_congelado(repo)


def test_prueba_completa_se_detecta(tmp_path):
    assert congelar.prueba_completa(tmp_path) is False
    (tmp_path / "resultados" / "prueba").mkdir(parents=True)
    (tmp_path / "resultados" / "prueba" / "COMPLETA").write_text("ok")
    assert congelar.prueba_completa(tmp_path) is True
