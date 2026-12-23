"""Tres selectores que se entrenan partiendo del modelo original: en la época 0 puntúan exactamente igual que él.

  A  corrección de rango bajo sobre los vectores de qwen3-embedding congelado
  B  LoRA sobre qwen3-embedding
  C  LoRA sobre los primeros bloques de Gemma, con el promedio de los tokens menos una media fija

El LoRA se escribe aquí para no añadir una dependencia. El diseño se declaró en BITACORA.md antes de medir.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence

import torch
from torch import nn
from torch.nn.functional import cross_entropy, dropout, normalize

import selectores as se

TEMPERATURA, LOTE, DECAIMIENTO = 0.05, 128, 0.01
EPOCAS = (0, 1, 2, 4, 6, 10, 15)
RANGO_A, RANGO, ALFA, ABANDONO = 64, 16, 32, 0.05
BLOQUE_C = 18
TASAS = {"A": 1e-3, "B": 2e-4, "C": 2e-4}


class Correccion(nn.Module):
    """v' = normalizar(v + U·D·v), con U en cero."""

    def __init__(self, dim: int, rango: int = RANGO_A) -> None:
        super().__init__()
        self.baja, self.sube = nn.Parameter(torch.empty(rango, dim)), nn.Parameter(torch.empty(dim, rango))
        self.reiniciar()

    def reiniciar(self) -> None:
        nn.init.kaiming_uniform_(self.baja, a=math.sqrt(5))
        nn.init.zeros_(self.sube)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return normalize(v + v @ self.baja.T @ self.sube.T, dim=-1)


class Lora(nn.Module):
    """La capa original, congelada, más una corrección de rango bajo en float32. La parte que sube empieza en cero."""

    def __init__(self, base: nn.Linear, rango: int = RANGO, alfa: float = ALFA, abandono: float = ABANDONO) -> None:
        super().__init__()
        self.base, self.escala, self.abandono = base.requires_grad_(False), alfa / rango, abandono
        d = base.weight.device
        self.baja = nn.Parameter(torch.empty(rango, base.in_features, device=d, dtype=torch.float32))
        self.sube = nn.Parameter(torch.empty(base.out_features, rango, device=d, dtype=torch.float32))
        self.reiniciar()

    def reiniciar(self) -> None:
        nn.init.kaiming_uniform_(self.baja, a=math.sqrt(5))
        nn.init.zeros_(self.sube)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        delta = dropout(x.float(), self.abandono, self.training) @ self.baja.T @ self.sube.T * self.escala
        return (y.float() + delta).to(y.dtype)


def poner_lora(cuerpo: nn.Module, **kw) -> list[Lora]:
    """En q_proj y v_proj de todas las capas de `cuerpo`; todo lo demás queda congelado."""
    cuerpo.requires_grad_(False)
    out = []
    for capa in cuerpo.layers:
        for nombre in ("q_proj", "v_proj"):
            lora = Lora(getattr(capa.self_attn, nombre), **kw)
            setattr(capa.self_attn, nombre, lora)
            out.append(lora)
    return out


class BrazoA:
    """`q` y `n`: vectores normalizados de qwen3-embedding, de todas las preguntas y todas las notas."""

    def __init__(self, q: torch.Tensor, n: torch.Tensor, rango: int = RANGO_A) -> None:
        self.q, self.n = q, n
        self.modulo = nn.ModuleDict({"pregunta": Correccion(q.shape[1], rango), "nota": Correccion(n.shape[1], rango)}).to(q.device)

    def reiniciar(self, semilla: int, filas_q: Sequence[int], filas_n: Sequence[int]) -> None:
        torch.manual_seed(semilla)
        for m in self.modulo.values():
            m.reiniciar()

    def preguntas(self, filas: Sequence[int]) -> torch.Tensor:
        return self.modulo["pregunta"](self.q[filas])

    def notas(self, filas: Sequence[int]) -> torch.Tensor:
        return self.modulo["nota"](self.n[filas])

    def modo(self, entrenando: bool) -> None:
        self.modulo.train(entrenando)

    def entrenables(self) -> dict[str, nn.Parameter]:
        return dict(self.modulo.named_parameters())

    @torch.no_grad()
    def todos(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.modulo["pregunta"](self.q), self.modulo["nota"](self.n)


class BrazoLora:
    """`resumen`: «ultimo» (el último token, a la salida del modelo) o «promedio» (los tokens sin <bos>, a la salida del último bloque, sin su
    normalización final). `ahorrar`: al entrenar, recalcula cada bloque en vez de guardarlo; ocupa menos memoria y da los mismos gradientes. Con `centrar`, a los vectores se les resta una media fija: la de los textos de entrenamiento con el modelo sin entrenar.
    """

    def __init__(self, cuerpo: nn.Module, sec_q: Sequence[list[int]], sec_n: Sequence[list[int]], resumen: str, centrar: bool, ahorrar: bool = False, **kw) -> None:
        self.cuerpo, self.sec_q, self.sec_n, self.resumen, self.centrar = cuerpo, list(sec_q), list(sec_n), resumen, centrar
        self.loras = poner_lora(cuerpo, **kw)
        if ahorrar:
            cuerpo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.media_q = self.media_n = None
        self._sin_entrenar = None

    def crudos(self, secuencias: Sequence[list[int]], tam: int) -> torch.Tensor:
        salida: list[torch.Tensor] = []
        gancho = self.cuerpo.layers[-1].register_forward_hook(lambda _m, _e, s: salida.append(s[0] if isinstance(s, tuple) else s))
        partes, orden = [], []
        try:
            for idx, x in se.lotes(secuencias, tam):
                salida.clear()
                fin = self.cuerpo(**{k: v.to(self.cuerpo.device) for k, v in x.items()}, use_cache=False).last_hidden_state
                if self.resumen == "ultimo":
                    v = fin[:, -1].float()
                else:
                    peso = x["attention_mask"].clone().float()
                    peso[torch.arange(len(idx)), peso.argmax(1)] = 0  # <bos>
                    peso = peso.to(fin.device)
                    v = (salida[0].float() * peso[..., None]).sum(1) / peso.sum(1, keepdim=True)
                partes.append(v)
                orden += idx
        finally:
            gancho.remove()
        return torch.cat(partes)[torch.argsort(torch.tensor(orden)).to(partes[0].device)]

    def reiniciar(self, semilla: int, filas_q: Sequence[int], filas_n: Sequence[int]) -> None:
        """Vuelve al modelo original y fija las medias con esas preguntas y notas, que tienen que ser las de entrenamiento."""
        torch.manual_seed(semilla)
        for m in self.loras:
            m.reiniciar()
        if self.centrar:
            if self._sin_entrenar is None:
                self.modo(False)
                with torch.no_grad():
                    self._sin_entrenar = self.crudos(self.sec_q, 32), self.crudos(self.sec_n, 32)
            q, n = self._sin_entrenar
            self.media_q, self.media_n = q[list(filas_q)].mean(0), n[list(filas_n)].mean(0)

    def _vector(self, crudo: torch.Tensor, media: torch.Tensor | None) -> torch.Tensor:
        return normalize(crudo if media is None else crudo - media, dim=-1)

    def preguntas(self, filas: Sequence[int]) -> torch.Tensor:
        return self._vector(self.crudos([self.sec_q[i] for i in filas], len(filas)), self.media_q)

    def notas(self, filas: Sequence[int]) -> torch.Tensor:
        return self._vector(self.crudos([self.sec_n[i] for i in filas], len(filas)), self.media_n)

    def modo(self, entrenando: bool) -> None:
        self.cuerpo.train(entrenando)

    def entrenables(self) -> dict[str, nn.Parameter]:
        return {f"{k}.{p}": x for k, m in enumerate(self.loras) for p, x in (("baja", m.baja), ("sube", m.sube))}

    @torch.no_grad()
    def codificar(self, sec_q: Sequence[list[int]], sec_n: Sequence[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        return self._vector(self.crudos(sec_q, 32), self.media_q), self._vector(self.crudos(sec_n, 32), self.media_n)

    def todos(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.codificar(self.sec_q, self.sec_n)


def recortar(cuerpo: nn.Module, bloques: int) -> nn.Module:
    """Quita los bloques que no se usan."""
    cuerpo.layers = cuerpo.layers[:bloques]
    cuerpo.config.num_hidden_layers = bloques
    return cuerpo


def estado(brazo) -> dict[str, torch.Tensor]:
    out = {k: v.detach().cpu().clone() for k, v in brazo.entrenables().items()}
    if getattr(brazo, "media_q", None) is not None:
        out |= {"media_q": brazo.media_q.cpu().clone(), "media_n": brazo.media_n.cpu().clone()}
    return out


@torch.no_grad()
def cargar(brazo, pesos: Mapping[str, torch.Tensor]) -> None:
    ps = brazo.entrenables()
    if set(ps) != set(pesos) - {"media_q", "media_n"}:
        raise ValueError("los pesos no son de este brazo")
    for k, p in ps.items():
        p.copy_(pesos[k])
    if "media_q" in pesos:
        d = next(iter(ps.values())).device
        brazo.media_q, brazo.media_n = pesos["media_q"].to(d), pesos["media_n"].to(d)


def lotes_de_epoca(ids: Sequence[str], notas_de: Mapping[str, Sequence[str]], g: torch.Generator, tam: int = LOTE) -> Iterator[tuple[list[str], list[str]]]:
    """(preguntas, notas) en orden sorteado: cada pregunta lleva UNA de sus dos notas, así que la opuesta no puede salir como negativo."""
    orden = torch.randperm(len(ids), generator=g).tolist()
    mitad = torch.randint(0, 2, (len(ids),), generator=g).tolist()
    for k in range(0, len(orden), tam):
        idx = orden[k : k + tam]
        yield [ids[i] for i in idx], [notas_de[ids[i]][mitad[i]] for i in idx]


def perdida(q: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Contrastiva: la nota k es de la pregunta k, y las demás notas del lote son sus negativos."""
    return cross_entropy(q @ n.T / TEMPERATURA, torch.arange(len(q), device=q.device))


def entrenar(brazo, ids: Sequence[str], notas_de: Mapping[str, Sequence[str]], sitio_q: Mapping[str, int], sitio_n: Mapping[str, int], medir: Callable[[int], None], *,
             semilla: int, tasa: float, epocas: Sequence[int] = EPOCAS, tam: int = LOTE) -> list[float]:
    """Llama a `medir(época)` en cada época de `epocas`, empezando por la 0. Devuelve la pérdida media de cada época."""
    brazo.reiniciar(semilla, [sitio_q[i] for i in ids], [sitio_n[n] for i in ids for n in notas_de[i]])
    g = torch.Generator().manual_seed(semilla)
    opt = torch.optim.AdamW(brazo.entrenables().values(), lr=tasa, weight_decay=DECAIMIENTO)
    out = []
    for e in range(max(epocas) + 1):
        if e:
            brazo.modo(True)
            suma = 0.0
            for qs, ns in lotes_de_epoca(ids, notas_de, g, tam):
                error = perdida(brazo.preguntas([sitio_q[i] for i in qs]), brazo.notas([sitio_n[n] for n in ns]))
                opt.zero_grad()
                error.backward()
                opt.step()
                suma += error.item() * len(qs)
            out.append(suma / len(ids))
        if e in epocas:
            brazo.modo(False)
            medir(e)
    return out
