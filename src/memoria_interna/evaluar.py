"""Evaluador reanudable: una tanda corre un brazo sobre ítems y escribe un registro por ítem."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from memoria_interna.brazos import NoCabe, Recursos, responder
from memoria_interna.examen import Item
from memoria_interna import limites
from memoria_interna.limites import ALERTA_ANON_GB, MedidorAnon, Reloj, devolver_memoria


@dataclass(frozen=True)
class Resumen:
    hechos: int
    nuevos: int
    restantes: int
    agotado: bool
    no_cabe: int = 0
    pico_anon_gb: float = 0.0


def _leer_registros(salida: Path) -> list[dict]:
    """Lee el JSONL; si el último registro quedó a medias (corte), lo descarta del archivo."""
    if not salida.exists():
        return []
    datos = salida.read_bytes()
    if datos and not datos.endswith(b"\n"):
        corte = datos.rfind(b"\n") + 1
        os.truncate(salida, corte)
        datos = datos[:corte]
    return [json.loads(l) for l in datos.decode().splitlines() if l.strip()]


def avance(salida: Path, config_hash: str) -> int:
    """Ítems ya hechos en un archivo. Falla si algún registro es de otra configuración (p. ej. CPU en una corrida de
    GPU): un archivo ajeno nunca se da por hecho."""
    previos = _leer_registros(salida)
    if any(r.get("config") != config_hash for r in previos):
        raise ValueError(f"{salida} tiene registros de otra configuración; no se cuentan como hechos")
    return len(previos)


def correr_tanda(
    brazo: str, items, rec: Recursos, salida: Path, max_minutos: float, config_hash: str,
    fase: str = "base", reloj: Reloj | None = None, tope_anon_gb: float = ALERTA_ANON_GB,
    gpu: str | None = None,
) -> Resumen:
    reloj = reloj or Reloj(max_minutos)
    salida.parent.mkdir(parents=True, exist_ok=True)
    previos = _leer_registros(salida)
    if any(r["config"] != config_hash for r in previos):
        raise ValueError(f"{salida} tiene registros de otra configuración; no se mezclan")
    hechos = {r["item_id"] for r in previos}
    pendientes = [i for i in items if i.id not in hechos]
    nuevos = no_cabe = 0
    limites.reiniciar_vram()
    devolver_memoria()  # que la medida parta de memoria viva, no de lo que el asignador retiene
    with MedidorAnon() as medidor, salida.open("a", encoding="utf-8") as f:
        for item in pendientes:
            if reloj.agotado():
                break
            r = responder(brazo, item, rec)
            base = {"item_id": item.id, "brazo": brazo, "fase": fase, "persona": item.persona,
                    "examen": item.examen, "correcta": item.correcta, "config": config_hash,
                    "hora": limites.ahora_utc()}
            if isinstance(r, NoCabe):
                base |= {"no_cabe": r.motivo, "tokens_prompt": r.tokens}
                no_cabe += 1
            else:
                base |= {"elegido": r.indice, "acierto": r.indice == item.correcta,
                         "logprobs": list(r.logprobs), "tokens_prompt": r.tokens_prompt,
                         "tokens_procesados": r.tokens_procesados, "latencia_ms": r.latencia_ms}
                if r.memoria_notas is not None:
                    base |= {"memoria_notas": r.memoria_notas}
                if gpu:
                    base["gpu"] = gpu
                if r.recuperadas is not None:
                    base |= {"recuperadas": list(r.recuperadas)}
                if r.posicion_nota is not None:
                    base |= {"posicion_nota": r.posicion_nota, "nota_en_ventana": r.nota_en_ventana}
            f.write(json.dumps(base) + "\n")
            f.flush()
            nuevos += 1
            medidor.verificar(tope_anon_gb)  # si se pasa, lanza y la cadena para
            limites.verificar_vram()
    restantes = len(pendientes) - nuevos
    return Resumen(len(hechos) + nuevos, nuevos, restantes, restantes > 0, no_cabe, round(medidor.pico_gb, 3))
