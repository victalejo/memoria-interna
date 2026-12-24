"""Prueba con personas: el formato, y sobre todo que ningún texto salga del programa. Solo textos inventados."""

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_personas as cper  # noqa: E402
import personas_formato as pf  # noqa: E402
from memoria_interna import plantillas  # noqa: E402
from memoria_interna.modelos import modelo_diminuto  # noqa: E402
from personas_mudo import mudo  # noqa: E402
from tests.toy import Toy, embeddings_falsos  # noqa: E402

# Palabras que no existen: si alguna aparece fuera del archivo de la persona, se filtró un texto.
CANARIO = re.compile(r"zorv\w*", re.IGNORECASE)
NOTAS = {k: f"Yo zorvnota{k} siempre zorvo{k} de noche." for k in range(1, 9)}


def archivo(notas=NOTAS, preguntas=6, cambio=lambda t: t) -> bytes:
    L = ["NOTAS"] + [f"{k}. {t}" for k, t in notas.items()] + ["PREGUNTAS"]
    for q in range(1, preguntas + 1):
        L += [f"Pregunta {q}: ¿zorvpregunta{q}?"] + [f"{x}) zorvopcion{q}{x}" for x in "ABCD"] + [f"Correcta: {'ABCD'[q % 4]}", f"Nota: {q}"]
    return cambio("\n".join(L)).encode()


def test_la_persona_inventada_pasa_sin_avisos_y_la_plantilla_vacia_no():
    p, fallos, avisos = pf.leer_archivo(cper.MATERIAL / "inventada.txt")
    assert fallos == avisos == [] and len(p.notas) == 70 and len(p.preguntas) == 35 and len({q.nota for q in p.preguntas}) == 35
    p, fallos, _ = pf.leer_archivo(cper.MATERIAL / "plantilla.txt")
    assert p is None and fallos == ["faltan las notas", "faltan las preguntas"]


def test_tolera_lo_que_hace_un_editor_de_texto():
    p, fallos, _ = pf.leer(b"\xef\xbb\xbf" + archivo(cambio=lambda t: t.replace("\n", "\r\n\r\n").replace("A)", "a.").replace("Correcta", "CORRECTA")))
    assert fallos == [] and len(p.notas) == 8 and [q.correcta for q in p.preguntas] == [1, 2, 3, 0, 1, 2]


@pytest.mark.parametrize("cambio, dice", [
    (lambda t: t.replace("Correcta: B", "Correcta: zorvx", 1), "tiene que ser A, B, C o D"),
    (lambda t: t.replace("Nota: 1", "Nota: 99", 1), "número de una nota escrita"),
    (lambda t: t.replace("Nota: 1", "Nota: zorvy", 1), "número de una nota escrita"),
    (lambda t: t.replace("A) zorvopcion1A", "A)"), "pregunta 1: falta A"),
    (lambda t: t.replace("zorvopcion1A", "zorvopcion1B"), "opciones repetidas"),
    (lambda t: t.replace("2. Yo", "1. Yo", 1), "la nota 1 ya estaba"),
    (lambda t: t.replace("Pregunta 2", "Pregunta 1"), "la pregunta 1 ya estaba"),
    (lambda t: t.replace("3. Yo", "Yo", 1), "línea 4: no se entiende"),
    (lambda t: t.replace("zorvnota2 siempre zorvo2", "zorvnota1 siempre zorvo1"), "notas iguales entre sí: 1, 2"),
])
def test_cada_fallo_dice_donde_y_nunca_que(cambio, dice):
    p, fallos, _ = pf.leer(archivo(cambio=cambio))
    assert p is None and any(dice in f for f in fallos) and not CANARIO.search(" ".join(fallos))


def test_los_avisos_tampoco_llevan_textos():
    notas = NOTAS | {1: "Yo zorvopcion1B y ya. Zorvotro dato aparte.", 7: "zorv " * 40}
    p, fallos, avisos = pf.leer(archivo(notas))
    todo = " ".join(avisos)
    assert fallos == [] and "pregunta 1: la opción correcta repite 1 palabra" in todo and "nota 1: quizá" in todo and "nota 7: quizá" in todo and not CANARIO.search(todo)
    assert pf.leer("NOTAS\n1. zorvñ".encode("latin-1"))[1][0].startswith("el archivo no está en UTF-8")


def test_el_orden_de_opciones_reparte_las_letras():
    p = pf.leer_archivo(cper.MATERIAL / "inventada.txt")[0]
    o = pf.ordenes(p)
    letras = [o[q.numero].index(q.correcta) for q in p.preguntas]
    assert all(sorted(x) == [0, 1, 2, 3] for x in o.values()) and sorted(letras.count(k) for k in range(4)) == [8, 9, 9, 9] and o == pf.ordenes(p)


@pytest.fixture
def falsos(monkeypatch):
    import correr_final as cf

    puntuar = lambda q, n: embeddings_falsos(q) @ embeddings_falsos(n).T  # noqa: E731
    monkeypatch.setattr(cper, "buscadores", lambda: {cf.PESOS: puntuar, cf.QWEN: puntuar})
    monkeypatch.setattr(cper, "cargar_lector", lambda: (modelo_diminuto(torch.float32, ventana=2048), Toy()))
    monkeypatch.setattr(cper, "plantilla", lambda: next(p for p in plantillas.CANDIDATAS if p.nombre == "asistente-a"))


def test_medir_solo_deja_numeros(falsos, tmp_path, capfd):
    (tmp_path / "plantilla.txt").write_bytes(archivo())
    assert mudo(lambda decir: cper.medir_archivo(tmp_path / "plantilla.txt", tmp_path / "r", decir)) == 0
    fuera, err = capfd.readouterr()
    guardado = "".join(f.read_text() for f in (tmp_path / "r").iterdir())
    assert "8 notas, 6 preguntas" in fuera and err == "" and not CANARIO.search(fuera + guardado)
    regs = [json.loads(l) for l in (tmp_path / "r" / "registros.jsonl").read_text().splitlines()]
    assert len(regs) == 36 and all(re.fullmatch(r"q\d{3}", r["item"]) and all(re.fullmatch(r"n\d{3}", n) for n in [r["nota"], *(r["notas"] or [])]) for r in regs)
    por = {t: [r for r in regs if r["tipo"] == t] for t in cper.TIPOS}
    assert [r["elegido"] for r in por["B"]] == [r["elegido"] for r in por["E0-1-justo"]] and [r["notas"] for r in por["M"]] == [r["notas"] for r in por["P"]]
    assert all(r["nota"] not in r["notas"] and len(r["notas"]) == 2 for r in por["M-sin"])


def test_un_error_con_el_texto_dentro_no_lo_muestra(falsos, tmp_path, capfd, monkeypatch):
    def revienta(_q, notas):
        print("biblioteca parlanchina", notas)
        print(notas, file=sys.stderr)
        subprocess.run(["echo", notas[0]], check=True)
        raise ValueError(f"no pude con {notas}")

    monkeypatch.setattr(cper, "buscadores", lambda: {"x": revienta})
    (tmp_path / "plantilla.txt").write_bytes(archivo())
    assert mudo(lambda decir: cper.medir_archivo(tmp_path / "plantilla.txt", tmp_path / "r", decir)) == 2
    fuera, err = capfd.readouterr()
    assert not CANARIO.search(fuera + err) and "parlanchina" not in fuera and re.search(r"ERROR ValueError en \w+\.py:\d+", fuera)
    print("la salida vuelve")
    assert "la salida vuelve" in capfd.readouterr()[0]


def _programa(*args, codigo=None):
    orden = [sys.executable, *(["-c", codigo] if codigo else [str(RAIZ / "scripts/exploracion/correr_personas.py"), *map(str, args)])]
    return subprocess.run(orden, capture_output=True, text=True, cwd=RAIZ)


def test_por_consola_nueva_y_validar(tmp_path):
    base = tmp_path / "personas"
    assert _programa("nueva", "persona-01", "--carpeta", base).returncode == 0
    assert sorted(f.name for f in (base / "persona-01").iterdir()) == ["GUIA.md", "plantilla.txt"] and base.stat().st_mode & 0o077 == 0
    assert _programa("nueva", "persona-01", "--carpeta", base).returncode == 1
    (base / "persona-01" / "plantilla.txt").write_bytes(archivo(cambio=lambda t: t.replace("Nota: 1", "Nota: zorvy", 1)))
    r = _programa("validar", "persona-01", "--carpeta", base)
    assert r.returncode == 1 and "FALLO pregunta 1" in r.stdout and not CANARIO.search(r.stdout + r.stderr)
    (base / "persona-01" / "plantilla.txt").write_bytes(archivo())
    r = _programa("validar", "persona-01", "--carpeta", base)
    assert r.returncode == 0 and "se puede medir" in r.stdout and not CANARIO.search(r.stdout + r.stderr)


def test_ni_nombres_ni_carpetas_dentro_del_repo(tmp_path):
    for malo in ("maria", "persona-1", "../persona-01"):
        with pytest.raises(SystemExit, match="nunca un nombre"):
            cper.ruta_de(malo, tmp_path)
    with pytest.raises(SystemExit, match="dentro del repo"):
        cper.ruta_de("persona-01", RAIZ / "resultados")
    assert not cper.PERSONAS.is_relative_to(RAIZ)


def test_sin_red():
    r = _programa(codigo="import sys, socket; sys.path.insert(0, 'scripts/exploracion')\nfrom personas_mudo import sin_red\nsin_red()\n"
                         "for f in (lambda: socket.create_connection(('127.0.0.1', 9), 1), lambda: socket.getaddrinfo('localhost', 80)):\n"
                         "    try: f(); print('HAY RED')\n    except PermissionError: print('sin red')")
    assert r.stdout.split("\n")[:2] == ["sin red", "sin red"]


def test_claude_tiene_bloqueada_la_carpeta():
    reglas = json.loads((RAIZ / ".claude" / "settings.json").read_text())["permissions"]["deny"]
    assert any(r.startswith("Read(~/") and cper.PERSONAS.name in r for r in reglas) and any(r.startswith("Bash(*") for r in reglas)
    assert cper.PERSONAS.name in (RAIZ / "CLAUDE.md").read_text()


def test_la_muestra_de_repetir_usa_los_pares_del_diagnostico(falsos, tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(cper, "ENSAYO", tmp_path)
    assert mudo(cper.repetir) == 0
    r = json.loads((tmp_path / "repetir.json").read_text())
    assert r["muestra"] == len(r["items"]) == 20 and set(r["opciones_iguales"]) == set(cper.TIPOS) and all(":T1:lec" in i for i in r["items"])
    assert SimpleNamespace(**r).ms_por_respuesta > 0
