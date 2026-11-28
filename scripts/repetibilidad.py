"""Huella (SHA-256) de los logits del modelo diminuto sobre entradas fijas, para comparar dos procesos.

Uso: correr dos veces, en procesos distintos, y comparar. Si las huellas coinciden, los bits se repiten
entre ejecuciones en este dispositivo. El dispositivo sale de MEMORIA_DISPOSITIVO (cpu por defecto).
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # para importar tests.toy

import torch

import memoria_interna  # noqa: F401
from memoria_interna import brazos, entorno, modelos, plantillas
from memoria_interna.atencion import Filtro
from memoria_interna.lectura import construir_almacen, logits_con_memoria
from memoria_interna.modelos import modelo_diminuto
from tests.toy import Toy, embeddings_falsos, item_t1, item_t2, unidades


def huella(*tensores: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in tensores:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main() -> dict:
    entorno.fijar_hilos()
    tok, us, pl = Toy(), unidades(12), plantillas.CANDIDATAS[2]
    salida = {"dispositivo": modelos.dispositivo_por_defecto(), "torch": torch.__version__, "huellas": {}}
    for nombre, dtype in (("float32", torch.float32), ("float64", torch.float64)):
        modelo = modelo_diminuto(dtype, semilla=0, ventana=2048)
        rec = brazos.preparar(
            modelo, tok, pl, us, brazos={"A", "B", "D", "E0", "E"}, semilla=3,
            filtro=Filtro(k=8, umbral=None, puntaje="nativo"), trozo_prefijo=50,
        )
        items = [item_t1(us[i]) for i in range(6)] + [item_t2(us[i].preferencia, us[i].id) for i in range(6, 10)]
        for brazo in ("A", "B", "D", "E0", "E"):
            salida["huellas"][f"{nombre}/{brazo}"] = huella(*[brazos.logits_ultimo(brazo, it, rec) for it in items])
        completa = construir_almacen(modelo, rec.ids_pre, {u.id: brazos._ids_nota(tok, u.preferencia) for u in us})
        salida["huellas"][f"{nombre}/memoria_kv"] = huella(*completa.llaves, *completa.valores)
        sin = completa.sin_notas({us[2].id, us[5].id})
        p = plantillas.piezas(tok, pl, items[0], [])
        salida["huellas"][f"{nombre}/borrado"] = huella(
            logits_con_memoria(modelo, p.ids_pre, p.ids_ask, sin, solo_ultimo=True), *sin.llaves
        )
    salida["huella_total"] = hashlib.sha256(json.dumps(salida["huellas"], sort_keys=True).encode()).hexdigest()
    return salida


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
