import json
from pathlib import Path

import pytest

from memoria_interna import prefeval
from memoria_interna.prefeval import TEMAS, Unidad


def _item(i: int) -> dict:
    return {
        "preference": f"I like thing {i}.",
        "question": f"What about thing {i}?",
        "classification_task_options": [f"yes {i}", f"no {i}", f"maybe {i}", f"never {i}"],
    }


def _escribir(destino: Path, por_tema: int = 3, cambios: dict | None = None) -> None:
    destino.mkdir(parents=True, exist_ok=True)
    for t, tema in enumerate(TEMAS):
        items = [_item(t * 100 + i) for i in range(por_tema)]
        for k, v in (cambios or {}).get(tema, {}).items():
            items[0][k] = v
        (destino / f"{tema}.json").write_text(json.dumps(items), encoding="utf-8")


def test_hay_20_temas_y_se_excluye_la_copia_travel_hotel():
    assert len(TEMAS) == 20 and "travel_hotel copy" not in TEMAS


def test_cargar_devuelve_unidades_con_ids_estables(tmp_path):
    _escribir(tmp_path)
    unidades = prefeval.cargar(tmp_path)
    assert len(unidades) == 60
    assert unidades[0] == Unidad(
        id=f"{TEMAS[0]}:0", tema=TEMAS[0], preferencia="I like thing 0.",
        pregunta="What about thing 0?", opciones=("yes 0", "no 0", "maybe 0", "never 0"),
    )
    assert unidades[3].id == f"{TEMAS[1]}:0"


@pytest.mark.parametrize(
    "cambio",
    [
        {"classification_task_options": ["a", "b", "c"]},
        {"classification_task_options": ["a", "b", "c", "c"]},
        {"classification_task_options": ["a", "b", "c", "  "]},
        {"preference": "   "},
        {"question": ""},
    ],
)
def test_cargar_rechaza_items_mal_formados(tmp_path, cambio):
    _escribir(tmp_path, cambios={TEMAS[5]: cambio})
    with pytest.raises(ValueError, match=TEMAS[5]):
        prefeval.cargar(tmp_path)


def test_cargar_falla_si_falta_un_tema(tmp_path):
    _escribir(tmp_path)
    (tmp_path / f"{TEMAS[7]}.json").unlink()
    with pytest.raises(FileNotFoundError):
        prefeval.cargar(tmp_path)


def test_descargar_pide_los_20_archivos_al_commit_fijado(tmp_path):
    pedidos = []

    class Respuesta:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"[]"

    def abrir(url, timeout=None):
        pedidos.append(url)
        return Respuesta()

    prefeval.descargar(tmp_path, abrir=abrir)
    assert len(pedidos) == 20
    assert all(prefeval.COMMIT in u and "mcq_options" in u for u in pedidos)
    assert all((tmp_path / f"{t}.json").exists() for t in TEMAS)


def test_normalizar_ignora_mayusculas_y_espacios():
    assert prefeval.normalizar("  I   Dislike  X. ") == "i dislike x."
