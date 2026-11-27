"""Datos de PrefEval (Amazon Science, CC BY-NC 4.0): tarea de opción múltiple.

Los datos no se copian al repositorio; se descargan fijados a un commit.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

COMMIT = "50795054b5ff5f418d2b768a331d71e480f93331"
# `travel_hotel copy.json` existe en el repositorio original y no se usa.
TEMAS = (
    "education_learning_styles", "education_resources", "entertain_games",
    "entertain_music_book", "entertain_shows", "entertain_sports", "lifestyle_beauty",
    "lifestyle_dietary", "lifestyle_fit", "lifestyle_health", "pet_ownership",
    "professional_work_location_style", "shop_fashion", "shop_home", "shop_motors",
    "shop_technology", "travel_activities", "travel_hotel", "travel_restaurant",
    "travel_transportation",
)
_BASE = (
    "https://raw.githubusercontent.com/amazon-science/PrefEval/"
    f"{COMMIT}/benchmark_dataset/mcq_options/"
)


@dataclass(frozen=True)
class Unidad:
    """Una preferencia, una pregunta que no la menciona y 4 opciones (la primera es la correcta)."""

    id: str
    tema: str
    preferencia: str
    pregunta: str
    opciones: tuple[str, str, str, str]


def normalizar(texto: str) -> str:
    return " ".join(texto.lower().split())


def descargar(destino: Path, abrir=urllib.request.urlopen) -> None:
    destino.mkdir(parents=True, exist_ok=True)
    for tema in TEMAS:
        with abrir(f"{_BASE}{tema}.json", timeout=60) as r:
            (destino / f"{tema}.json").write_bytes(r.read())


def _unidad(tema: str, i: int, crudo: dict) -> Unidad:
    pref, preg = crudo.get("preference"), crudo.get("question")
    opciones = crudo.get("classification_task_options")
    if not isinstance(pref, str) or not pref.strip() or not isinstance(preg, str) or not preg.strip():
        raise ValueError(f"{tema}:{i}: preferencia o pregunta vacía")
    if (
        not isinstance(opciones, list) or len(opciones) != 4
        or not all(isinstance(o, str) and o.strip() for o in opciones)
        or len({normalizar(o) for o in opciones}) != 4
    ):
        raise ValueError(f"{tema}:{i}: se esperaban 4 opciones distintas y no vacías")
    return Unidad(f"{tema}:{i}", tema, pref.strip(), preg.strip(), tuple(o.strip() for o in opciones))


def cargar(destino: Path) -> tuple[Unidad, ...]:
    unidades = []
    for tema in TEMAS:
        crudo = json.loads((destino / f"{tema}.json").read_text(encoding="utf-8"))
        unidades += [_unidad(tema, i, c) for i, c in enumerate(crudo)]
    return tuple(unidades)
