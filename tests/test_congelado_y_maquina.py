"""El congelado protege al evaluador y al entorno, y la prueba solo corre en la máquina y con los datos congelados."""

import hashlib
import json

import pytest

from memoria_interna import congelar, entorno, informe, informe_prueba_md, reanudacion
from memoria_interna.congelar import CongeladoInvalido
from tests.test_candado_prueba import P, _configurar, correr  # noqa: F401  (fixture)
from tests.test_congelar import CFG, _congelar_y_etiquetar, git, repo  # noqa: F401  (fixture)

PLAT = {"plataforma": "colab-gpu", "gpu": "NVIDIA L4", "cuda": "13.2", "torch": "2.15.0+cu132", "vram_gb": 23.7}
VERS = {"torch": "2.15.0", "transformers": "5.24.1", "safetensors": "0.8.0", "numpy": "2.5.5", "huggingface-hub": "2.5.0"}
CAMBIOS = [("gpu", "Tesla T4"), ("cuda", "13.3"), ("torch", "2.16.0+cu132"), ("cuda", None)]


def _confirmar(repo, mensaje="x"):  # noqa: F811
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", mensaje)


# --- A: lo guardado ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("archivo", ["scripts/correr.py", "scripts/veredicto.py", "scripts/colab/lanzar_colab.sh",
                                     "scripts/colab/requisitos.txt", "pyproject.toml", "uv.lock", "src/a.py", "config/desarrollo.json"])
@pytest.mark.parametrize("existia", [True, False])
def test_un_commit_posterior_que_toca_lo_guardado_cierra_la_prueba(repo, archivo, existia):  # noqa: F811
    ruta = repo / archivo
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if existia:
        ruta.write_text("antes\n")
        _confirmar(repo)
    elif ruta.exists():
        pytest.skip("el repositorio de juguete ya lo trae")
    _congelar_y_etiquetar(repo)
    assert congelar.autorizar(repo, "prueba", P)
    ruta.write_text("después\n")
    _confirmar(repo)
    with pytest.raises(CongeladoInvalido, match="difieren de la etiqueta"):
        congelar.autorizar(repo, "prueba", P)


def test_los_scripts_de_transporte_quedan_libres(repo):  # noqa: F811
    _congelar_y_etiquetar(repo)
    (repo / "scripts" / "colab").mkdir(parents=True)
    for n in ("colab.sh", "subir_pesos.sh", "vigilar.sh"):
        (repo / "scripts" / "colab" / n).write_text("x\n")
    _confirmar(repo)
    assert congelar.autorizar(repo, "prueba", P)


def test_lo_guardado_existe_en_el_repositorio_real():
    from tests.test_entorno import RAIZ

    assert [g for g in congelar.GUARDADO if not (RAIZ / g).exists()] == []


# --- B1: la puerta compara la máquina ----------------------------------------------------------------------

BIEN = {"pasa": True, "por_brazo": {}, "tolerancia": 1e-4}


def test_la_puerta_pasa_en_la_misma_maquina_y_guarda_las_versiones():
    r = reanudacion.con_maquina(BIEN, (PLAT, VERS), PLAT | {"vram_gb": 22.0}, VERS)
    assert r["pasa"] is True and r["versiones"] == VERS and r["diferencias_de_maquina"] == []
    assert not reanudacion.con_maquina(BIEN | {"pasa": False}, (PLAT, VERS), PLAT, VERS)["pasa"]


@pytest.mark.parametrize("clave,valor", CAMBIOS)
def test_la_puerta_falla_si_cambia_la_plataforma(clave, valor):
    r = reanudacion.con_maquina(BIEN, (PLAT, VERS), PLAT | {clave: valor}, VERS)
    assert not r["pasa"] and clave in r["diferencias_de_maquina"][0]
    assert "DIFIERE" in reanudacion.a_markdown(r) and "FALLA" in reanudacion.a_markdown(r)


@pytest.mark.parametrize("paquete", entorno.PAQUETES)
def test_la_puerta_falla_si_cambia_una_version_o_falta_la_referencia(paquete):
    assert not reanudacion.con_maquina(BIEN, (PLAT, VERS), PLAT, VERS | {paquete: "0.0"})["pasa"]
    assert not reanudacion.con_maquina(BIEN, (PLAT, VERS | {paquete: None}), PLAT, VERS | {paquete: None})["pasa"]


def test_la_referencia_oficial_sale_del_commit_y_no_del_disco(repo):  # noqa: F811
    est = repo / "resultados" / "desarrollo" / "estado"
    est.mkdir(parents=True)
    (est / "e0.json").write_text(json.dumps({"plataforma": PLAT}))
    freeze = repo / "resultados" / "colab-freeze.txt"
    freeze.write_text(congelar.como_freeze(VERS))
    _confirmar(repo)
    freeze.write_text("torch==9.9\n")  # como si `traer` lo hubiera pisado
    assert reanudacion.oficial(repo) == (PLAT, VERS)
    (est / "d.json").write_text(json.dumps({"plataforma": PLAT | {"cuda": "1"}}))
    _confirmar(repo)
    with pytest.raises(ValueError, match="una sola plataforma"):
        reanudacion.oficial(repo)


def test_la_referencia_oficial_del_repositorio_real():
    from tests.test_entorno import RAIZ

    plat, vers = reanudacion.oficial(RAIZ)
    assert {k: plat[k] for k in congelar.CLAVES_PLATAFORMA} == {k: PLAT[k] for k in congelar.CLAVES_PLATAFORMA} and vers == VERS


def test_las_versiones_instaladas_se_leen_como_en_el_freeze():
    import numpy

    v = entorno.versiones()
    assert tuple(v) == entorno.PAQUETES and v["numpy"] == numpy.__version__ and "+" not in v["torch"]


# --- B2: el congelado sale de la puerta --------------------------------------------------------------------

def _puerta(repo, **cambios):  # noqa: F811
    commit = congelar._git(repo, "rev-parse", "HEAD").strip()
    ruta = repo / congelar.PUERTA
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps({"pasa": True, "commit": commit, "plataforma": PLAT, "versiones": VERS} | cambios))


def test_sin_puerta_o_con_puerta_fallida_no_se_congela(repo):  # noqa: F811
    with pytest.raises(CongeladoInvalido, match="tiene que pasar la puerta"):
        congelar.de_la_puerta(repo)
    for malo in (False, None, "true"):
        _puerta(repo, pasa=malo)
        with pytest.raises(CongeladoInvalido, match="no pasó"):
            congelar.de_la_puerta(repo)


def test_la_plataforma_y_las_versiones_congeladas_son_las_de_la_puerta(repo):  # noqa: F811
    _puerta(repo)
    _confirmar(repo, "datos: puerta")  # confirmar resultados no invalida la puerta
    plat, vers = congelar.de_la_puerta(repo)
    c = congelar.construir(CFG, congelar.como_freeze(vers), plat, "t", "m", "r")
    assert c["plataforma"] == PLAT and c["versiones"] == VERS


def test_si_el_codigo_cambia_despues_de_la_puerta_hay_que_repetirla(repo):  # noqa: F811
    _puerta(repo)
    (repo / "src" / "a.py").write_text("x = 9\n")
    _confirmar(repo)
    with pytest.raises(CongeladoInvalido, match="hay que repetirla"):
        congelar.de_la_puerta(repo)


# --- B3: la prueba solo en esa máquina y con esos datos ----------------------------------------------------

@pytest.fixture
def listo(repo):  # noqa: F811
    """Repositorio congelado y etiquetado, con p1–p3 de mentira y sus hashes."""
    (repo / ".gitignore").write_text("datos/\n")
    hashes = {}
    for p in sorted(P):
        ruta = repo / "datos" / "prueba" / f"{p}.json"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(f"contenido {p}")
        hashes[p] = hashlib.sha256(ruta.read_bytes()).hexdigest()
    _confirmar(repo)
    congelar.congelar(repo, congelar.construir(CFG | {"hashes_personas": hashes}, congelar.como_freeze(VERS), PLAT, "t", "m", "r"))
    _confirmar(repo)
    git(repo, "tag", "congelado")
    return repo


def test_en_la_maquina_congelada_y_con_sus_datos_pasa(listo):
    assert congelar.verificar_vm_y_datos(listo, PLAT, VERS) is None


@pytest.mark.parametrize("clave,valor", CAMBIOS)
def test_se_niega_en_otra_plataforma(listo, clave, valor):
    with pytest.raises(CongeladoInvalido, match=f"la máquina no es la de.*{clave}"):
        congelar.verificar_vm_y_datos(listo, PLAT | {clave: valor}, VERS)


@pytest.mark.parametrize("paquete", entorno.PAQUETES)
def test_se_niega_con_otra_version(listo, paquete):
    with pytest.raises(CongeladoInvalido, match=f"versión de {paquete}"):
        congelar.verificar_vm_y_datos(listo, PLAT, VERS | {paquete: "0.0"})


@pytest.mark.parametrize("persona", sorted(P))
def test_se_niega_si_un_archivo_de_prueba_cambio_o_falta(listo, persona):
    ruta = listo / "datos" / "prueba" / f"{persona}.json"
    ruta.write_text("otro")
    with pytest.raises(CongeladoInvalido, match=f"{persona}.json no coincide"):
        congelar.verificar_vm_y_datos(listo, PLAT, VERS)
    ruta.unlink()
    with pytest.raises(CongeladoInvalido, match=f"falta datos/prueba/{persona}"):
        congelar.verificar_vm_y_datos(listo, PLAT, VERS)


@pytest.mark.parametrize("orden", ["tanda", "completa", "pares"])
def test_el_evaluador_comprueba_maquina_y_datos_antes_de_leer_a_nadie(correr, listo, monkeypatch, orden):  # noqa: F811
    _configurar(correr, listo, monkeypatch)
    llamar = {"tanda": lambda: correr.tanda("prueba", "p_base", 1.0), "completa": correr.completa, "pares": correr.pares}[orden]
    monkeypatch.setattr(entorno, "versiones", lambda: VERS)
    monkeypatch.setattr(entorno, "descripcion", lambda: PLAT | {"cuda": "13.3"})
    with pytest.raises(CongeladoInvalido, match="la máquina no es la de"):
        llamar()
    monkeypatch.setattr(entorno, "descripcion", lambda: PLAT)
    (listo / "datos" / "prueba" / "p2.json").write_text("otro")
    with pytest.raises(CongeladoInvalido, match="p2.json no coincide"):
        llamar()
    (listo / "datos" / "prueba" / "p2.json").write_text("contenido p2")
    with pytest.raises(AssertionError, match="abrir una persona"):  # con todo en regla sí llega a leer
        llamar()


def test_el_estado_de_cada_tanda_guarda_la_vm(correr, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(correr, "RAIZ", tmp_path)
    monkeypatch.setattr(entorno, "id_vm", lambda: "abc-123")
    correr.escribir_estado("prueba", "p_base", {"completo": False})
    assert json.loads((tmp_path / "resultados" / "prueba" / "estado" / "p_base.json").read_text())["vm"] == "abc-123"


# --- C: las cifras fijas del informe son las oficiales -----------------------------------------------------

def test_las_cifras_fijas_de_desarrollo_son_las_de_los_archivos_oficiales():
    from memoria_interna.bloques import Trabajo, trabajos
    from tests.test_entorno import RAIZ

    cfg = json.loads((RAIZ / "config" / "desarrollo.json").read_text())
    elegidos = {t.brazo: t for t in trabajos("reanudacion", cfg)}

    def pct(brazo, examen, **k):
        regs = []
        for p in ("d1", "d2"):
            t = elegidos.get(brazo)
            regs += informe._leer(Trabajo(brazo, p, examen, cfg["plantilla"], t and t.config_c, config_e=t and t.config_e, **k), RAIZ)
        return float(f"{100 * (sum(r['acierto'] for r in regs) / len(regs)):.1f}")  # mismo redondeo que las tablas oficiales

    assert {b: (pct(b, "T1"), pct(b, "T2")) for b in informe_prueba_md.DESARROLLO} == informe_prueba_md.DESARROLLO
    assert {n: pct("E0N", "T1", n_notas=n) for n in informe_prueba_md.DOSIS_E0} == informe_prueba_md.DOSIS_E0


def test_el_informe_cuenta_las_desviaciones_y_cabe_en_dos_paginas(tmp_path):
    from memoria_interna import informe_prueba
    from tests import test_informe_prueba as T

    T._prueba(tmp_path, T.T1_OK, T.T2_OK, {})
    x = {"n": 200, "misma_opcion": 200, "dif_max": 2e-5}
    (tmp_path / "resultados" / "reanudacion").mkdir()
    (tmp_path / congelar.PUERTA).write_text(json.dumps(
        {"pasa": True, "tolerancia": 1e-4, "hora_utc": "2026-12-22T00:00:00Z", "por_brazo": {b: x for b in "ABCE"}}))
    texto = informe_prueba_md.a_informe(informe_prueba.tabla_prueba(tmp_path))
    for frase in ("Desviaciones del plan y enmiendas", "iap-dev-01", "0,001", "es una enmienda", "ya conocido E0 del piloto",
                  "Pausa del 29 nov al 21 dic", "pasó (2026-12-22: misma opción en 800 de 800", "Brazo F", "En D el antes/después",
                  "88,2 % con 1, 80,0 % con 10, 68,5 % con 50, 26,5 % con 200", "E0 26,5 / 50,1", "Latencia", "Tokens de prompt"):
        assert frase in texto, frase
    assert len(texto.splitlines()) < 80
