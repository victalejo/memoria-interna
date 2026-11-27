"""Valida que la ruta de producción (tandas reanudables y JSONL) da, bit a bit, los mismos números
que la prueba de humo (referencia: resultados/humo/ref.json) sobre los mismos 20 ítems."""

import json
from pathlib import Path

from memoria_interna import evaluar, modelos
from memoria_interna.atencion import Filtro
from memoria_interna.bloques import ConfigC, Trabajo
from memoria_interna.ejecucion import Ejecutor, items_de
from memoria_interna.limites import Reloj

RAIZ = Path(__file__).resolve().parent.parent
PL = "sin-encabezado-a"


def validar() -> int:
    from memoria_interna import entorno

    entorno.fijar_hilos()
    entorno.comprobar_marcas()
    ref = json.loads((RAIZ / "resultados" / "humo" / "ref.json").read_text())
    items = items_de(Trabajo("A", "d1", "T1", PL), RAIZ)[:10] + items_de(Trabajo("A", "d1", "T2", PL), RAIZ)[:10]
    assert [i.id for i in items] == ref["items"], "no son los mismos 20 ítems"
    modelo, tok = modelos.cargar_real()
    ej = Ejecutor(modelo, tok, RAIZ)
    filtro = Filtro(k=16, umbral=None, puntaje="nativo")
    recursos = {
        "A": ej.para("A", "d1", PL), "B": ej.para("B", "d1", PL),
        "C": ej.para("C", "d1", PL, ConfigC("small", 5, True)),
        "D": ej.para("D", "d1", PL),
        "E0": ej.para("E0", "d1", PL), "E": ej.para("E", "d1", PL, filtro=filtro, filtro_nombre="k16"),
    }
    destino = RAIZ / "resultados" / "humo-validar"
    todo_igual = True
    for brazo, rec in recursos.items():
        ruta = destino / f"{brazo}.jsonl"
        ruta.unlink(missing_ok=True)
        # dos tandas: la primera se corta en 7 ítems (como un reloj agotado), la segunda reanuda
        evaluar.correr_tanda(brazo, items[:7], rec, ruta, 28, "validacion", "humo", Reloj(28))
        r = evaluar.correr_tanda(brazo, items, rec, ruta, 28, "validacion", "humo", Reloj(28))
        regs = [json.loads(l) for l in ruta.read_text().splitlines()]
        esperados = ref["brazos"][brazo]
        iguales = sum(
            g["item_id"] == e["item_id"] and g["elegido"] == e["elegido"] and g["logprobs"] == e["logprobs"]
            and g["tokens_prompt"] == e["tokens_prompt"] and g["tokens_procesados"] == e["tokens_procesados"]
            for g, e in zip(regs, esperados)
        )
        print(f"{brazo}: {iguales}/20 ítems idénticos bit a bit | reanudó {r.hechos - r.nuevos} + {r.nuevos} nuevos "
              f"| pico anónimo {r.pico_anon_gb} GB", flush=True)
        todo_igual &= iguales == 20 and len(regs) == 20
    print("RESULTADO:", "idéntico bit a bit en los 6 brazos" if todo_igual else "HAY DIFERENCIAS")
    return 0 if todo_igual else 1
