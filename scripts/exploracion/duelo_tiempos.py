"""Tiempo y tamaño del duelo (descriptivo): notas inventadas de unos 15, 200 y 1.000 tokens y una pregunta fija.

El reloj no cuenta la tokenización, que es de los dos lados. Sí cuenta llevar los ids a la GPU, juntar las notas y elegir el token.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

import pares_examen as pe
from memoria_interna import lectura, plantillas
from memoria_interna.almacen import Almacen, Nota

LARGOS, KS_TIEMPO, REPETICIONES, CALENTAMIENTO, AHORRO = (15, 200, 1000), (1, 3), 20, 3, 20.0
FRASES = ("the blue bicycle stays behind the shed until spring", "every second Tuesday the small market sells fresh bread", "my neighbour repairs old radios in the garage",
          "the long meeting ended before the rain started", "we painted the kitchen door green last summer", "a quiet train leaves the station at half past six")

KV = tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]


def nota_inventada(tok, tokens: int, cual: int) -> tuple[torch.Tensor, int]:
    """Ids de una nota con su envoltorio, del largo pedido o el más próximo por encima, palabra a palabra."""
    palabras = [p for k in range(len(FRASES)) for p in FRASES[(cual + k) % len(FRASES)].split()]
    n = 1
    while True:
        texto = " ".join(palabras[j % len(palabras)] for j in range(n))
        ids = tok(plantillas.nota(texto), add_special_tokens=False)["input_ids"]
        if len(ids) >= tokens:
            return torch.tensor(ids), len(ids)
        n += max(1, (tokens - len(ids)) // 2)


def primer_token_prompt(modelo, pre, notas: Sequence[torch.Tensor], ask) -> int:
    ids = torch.cat([pre, *notas, ask])[None].to(modelo.device)
    with torch.no_grad():
        return int(modelo(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].argmax())


def primer_token_memoria(modelo, pre, guardadas: Sequence[KV], ask) -> int:
    """`guardadas`: K/V de cada nota, en la GPU o en la RAM. Llevarlas a la GPU y juntarlas entra en el tiempo."""
    guardadas = [tuple(tuple(t.to(modelo.device) for t in x) for x in kv) for kv in guardadas]
    largos, notas, inicio = [kv[0][0].shape[1] for kv in guardadas], [], 0
    for i, n in enumerate(largos):
        notas.append(Nota(str(i), inicio, inicio + n))
        inicio += n
    llaves, valores = (tuple(torch.cat([kv[x][c] for kv in guardadas], dim=1) for c in range(len(guardadas[0][x]))) for x in (0, 1))
    al = Almacen(llaves, valores, tuple(notas), len(pre), max(largos))
    return int(lectura.logits_con_memoria(modelo, pre, ask, al, None, solo_ultimo=True)[-1].argmax())


def _sincronizar() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cronometrar(f: Callable, repeticiones: int = REPETICIONES, calentamiento: int = CALENTAMIENTO) -> dict:
    """Mediana en ms de `repeticiones` tras `calentamiento`, sincronizando la GPU antes y después."""
    ms, ultimo = [], None
    for i in range(calentamiento + repeticiones):
        _sincronizar()
        t = time.perf_counter()
        ultimo = f()
        _sincronizar()
        if i >= calentamiento:
            ms.append((time.perf_counter() - t) * 1000)
    return {"mediana_ms": statistics.median(ms), "min_ms": min(ms), "max_ms": max(ms), "resultado": ultimo if isinstance(ultimo, int) else None}


def medir(modelo, tok, plantilla, item, largos: Sequence[int] = LARGOS, ks: Sequence[int] = KS_TIEMPO, **kw) -> dict:
    p = plantillas.piezas(tok, plantilla, item, [])
    pre, ask, filas, guardar = p.ids_pre, p.ids_ask, [], []
    for largo in largos:
        notas = [nota_inventada(tok, largo, i)[0] for i in range(max(ks))]
        kv = [lectura.codificar_nota(modelo, pre, n) for n in notas]
        en_ram = [tuple(tuple(t.cpu() for t in x) for x in nota) for nota in kv]
        guardar.append({"largo": largo, "tokens": len(notas[0]), **cronometrar(lambda n=notas[0]: lectura.codificar_nota(modelo, pre, n), **kw),
                        "mb": sum(t.numel() * t.element_size() for x in kv[0] for t in x) / 1e6})
        for k in ks:
            filas.append({"largo": largo, "k": k, "tokens_notas": sum(map(len, notas[:k])), "tokens_pregunta": len(pre) + len(ask),
                          "prompt": cronometrar(lambda: primer_token_prompt(modelo, pre, notas[:k], ask), **kw),  # noqa: B023
                          "memoria_gpu": cronometrar(lambda: primer_token_memoria(modelo, pre, kv[:k], ask), **kw),  # noqa: B023
                          "memoria_ram": cronometrar(lambda: primer_token_memoria(modelo, pre, en_ram[:k], ask), **kw)})  # noqa: B023
    for f in filas:
        for m in ("memoria_gpu", "memoria_ram"):
            f[f"ahorro_{m}"] = 100 * (1 - f[m]["mediana_ms"] / f["prompt"]["mediana_ms"])
    return {"pregunta": item.id, "primer_token": filas, "guardar": guardar}


def _item_fijo(seleccion: Path):
    import lectura_preguntas as lp

    reparto = pe.leer(seleccion / "seleccion.json")
    return next(i for i in pe.items_examen(pe.leer(lp.CANDIDATAS), reparto, pe.PERSONAS[0]) if i.id_nota == min(reparto["preguntas"]))


def medir_real(plantilla, seleccion: Path) -> dict:
    from memoria_interna import modelos

    r = medir(*modelos.cargar_real(), plantilla, _item_fijo(seleccion))
    for f in r["primer_token"]:
        print(f["largo"], f["k"], {m: round(f[m]["mediana_ms"], 1) for m in ("prompt", "memoria_gpu", "memoria_ram")}, flush=True)
    return r


def medir_selector(seleccion: Path) -> dict:
    """C-final-s0, en bfloat16 como se midió: codificar la pregunta y compararla con 200 vectores de notas ya guardados en la GPU."""
    import correr_cruzada as cc
    import correr_entrenamiento as en

    d = cc.cargar_datos()
    pesos = en.carpeta_de_trabajo() / "C-final-s0.pt"
    if pe.sha256(pesos) != pe.leer(cc.SALIDA / "eleccion.json")["sha256_pesos"]["C-final-s0"]:
        raise RuntimeError("los pesos no son los de C-final-s0")
    brazo, preparar = cc.cargar_brazo("C", d, "cuda")
    cc.bs.cargar(brazo, torch.load(pesos, weights_only=True))
    brazo.modo(False)
    item = _item_fijo(seleccion)
    pregunta, notas = preparar([item.texto], True), preparar(list(d.notas.values())[:200], False)
    _, n = brazo.codificar(pregunta, notas)

    @torch.no_grad()
    def buscar() -> int:
        q = brazo._vector(brazo.crudos(pregunta, 1), brazo.media_q)
        return int((q @ n.T)[0].topk(3).indices[0])

    r = {"pregunta": item.id, "notas": len(n), "tokens_pregunta": len(pregunta[0]), "buscar": cronometrar(buscar)}
    print(r, flush=True)
    return r
