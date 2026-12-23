"""Tiempo hasta el primer token y tamaño (descriptivo): prompt entero, prompt con caché de prefijo y memoria E0 en 32, 16 y 8 bits.

Con las notas largas de la primera pregunta. No se cuenta la tokenización, que es de los dos lados. La caché del prompt ya está en la GPU,
en float32; el encabezado, que es siempre el mismo, está en caché en los tres casos.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

import duelo_compresion as dc
import duelo_largo_datos as dl
import duelo_tiempos as dt
import pares_examen as pe
from memoria_interna import brazos, lectura, plantillas

KS_TIEMPO, CASOS = (1, 2, 3), ("mismas", "primera", "ninguna")


def con_cache(modelo, prefijo: brazos.PrefijoD, resto: torch.Tensor) -> int:
    with torch.no_grad(), prefijo.usar(modelo) as cache:
        return int(modelo(input_ids=resto[None].to(modelo.device), cache=cache, use_cache=True, logits_to_keep=1).logits[0, -1].argmax())


def primer_token_memoria(modelo, pre, guardadas: Sequence[dc.Guardado], ask) -> int:
    """Llevarlas a la GPU, descomprimirlas y juntarlas entra en el tiempo."""
    al = dc.juntar([dc.descomprimir(g, modelo.device, modelo.dtype) for g in guardadas], [str(i) for i in range(len(guardadas))], len(pre))
    return int(lectura.logits_con_memoria(modelo, pre, ask, al, None, solo_ultimo=True)[-1].argmax())


def medir(d, largos=dl.LARGOS, ks=KS_TIEMPO, **kw) -> dict:
    m, tok = d.base.modelo, d.base.tokenizador
    persona, item = pe.PERSONAS[0], d.items(pe.PERSONAS[0])[0]
    p = plantillas.piezas(tok, d.base.plantilla, item, [])
    pre, ask, filas, tamanos = p.ids_pre, p.ids_ask, [], []
    for largo in map(str, largos):
        textos = [d.nota(largo, persona, item.id_nota, papel)[1] for papel in range(max(ks))]
        notas = [brazos._ids_nota(tok, t) for t in textos]
        kv = [lectura.codificar_nota(m, pre, n) for n in notas]
        gpu = {b: [dc.comprimir(x, b) for x in kv] for b in dc.FORMATOS}
        ram = {b: [dc.en_ram(g) for g in gs] for b, gs in gpu.items()}
        tamanos.append({"largo": largo, "tokens": len(notas[0]), "bytes_texto": len(textos[0].encode()), "mb": {b: dc.bytes_de(gs[0]) / 1e6 for b, gs in gpu.items()},
                        "guardar": dt.cronometrar(lambda: lectura.codificar_nota(m, pre, notas[0]), **kw)})  # noqa: B023
        for k in ks:
            f = {"prompt": dt.cronometrar(lambda: dt.primer_token_prompt(m, pre, notas[:k], ask), **kw)}  # noqa: B023
            for caso, n in zip(CASOS, (k, 1, 0)):
                pref = brazos.construir_prefijo_d(m, pre, notas[:n])
                resto = torch.cat([*notas[n:k], ask])
                f[f"cache_{caso}"] = dt.cronometrar(lambda: con_cache(m, pref, resto), **kw)  # noqa: B023
            for b in dc.FORMATOS:
                for sitio, donde in (("gpu", gpu), ("ram", ram)):
                    f[f"memoria_{b}_{sitio}"] = dt.cronometrar(lambda: primer_token_memoria(m, pre, donde[b][:k], ask), **kw)  # noqa: B023
            filas.append({"largo": largo, "k": k, "tokens_notas": sum(map(len, notas[:k])), "tokens_pregunta": len(pre) + len(ask), "ms": f})
            print(largo, k, {n: round(x["mediana_ms"], 1) for n, x in f.items()}, flush=True)
    return {"pregunta": item.id, "primer_token": filas, "tamanos": tamanos}
