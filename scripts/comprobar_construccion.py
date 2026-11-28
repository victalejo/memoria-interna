"""Comprueba con Gemma real que `construir_almacen` (reserva única) = añadir las notas una a una (cat)."""

import time
from pathlib import Path

import torch

import memoria_interna  # noqa: F401
from memoria_interna import brazos, entorno, limites, modelos, personas, plantillas
from memoria_interna.almacen import Almacen
from memoria_interna.lectura import codificar_nota, construir_almacen

RAIZ = Path(__file__).resolve().parent.parent
entorno.fijar_hilos()
entorno.comprobar_marcas()
modelo, tok = modelos.cargar_real()
pl = plantillas.CANDIDATAS[2]
pre = plantillas.pre_ids(tok, pl)
us = personas.cargar_persona("d2", RAIZ)[:12]
notas = {u.id: brazos._ids_nota(tok, u.preferencia) for u in us}
t0 = time.time()
nuevo = construir_almacen(modelo, pre, notas)
a = Almacen.vacio(modelo, len(pre))
for i, ids in notas.items():
    a = a.con_nota(i, *codificar_nota(modelo, pre, ids))
iguales = all(torch.equal(x, y) for x, y in zip(nuevo.llaves + nuevo.valores, a.llaves + a.valores))
print({"plantilla": pl.nombre, "notas": len(notas), "tokens": nuevo.total_tokens(), "iguales_bit_a_bit": iguales,
       "notas_iguales": nuevo.notas == a.notas, "hueco_igual": nuevo.hueco == a.hueco,
       "segundos": round(time.time() - t0, 1), "pico_anon_gb": round(limites.ram_proceso_gb(), 2)})
raise SystemExit(0 if iguales and nuevo.notas == a.notas and nuevo.hueco == a.hueco else 1)
