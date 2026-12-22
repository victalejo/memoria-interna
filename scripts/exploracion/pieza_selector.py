"""Pieza pequeña y entrenable sobre vectores congelados: dos torres (pregunta y nota), cada una con un resumen por atención y una proyección.

Gemma (o qwen3-embedding) no se toca: sus vectores por token se calculan una vez y se guardan. Cada nota se codifica sola, así que
añadir una no obliga a recalcular las demás. El diseño se declaró en BITACORA.md antes de entrenar con los datos reales.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.functional import normalize

import selectores as se

CAPAS = (12, 15, 18, 21)
DIM, TEMPERATURA = 256, 0.05


@dataclass(frozen=True)
class Tokens:
    """Vectores por token de varios textos, con relleno a la derecha. `mascara` es verdadera en los tokens que cuentan."""

    h: torch.Tensor  # [textos, tokens, dim]
    mascara: torch.Tensor  # [textos, tokens]

    def __getitem__(self, idx) -> Tokens:
        m = self.mascara[idx]
        largo = int(m.sum(1).max())
        return Tokens(self.h[idx][:, :largo], m[:, :largo])

    def a(self, dispositivo) -> Tokens:
        return Tokens(self.h.to(dispositivo), self.mascara.to(dispositivo))


def juntar(por_texto: Sequence[torch.Tensor]) -> Tokens:
    h = nn.utils.rnn.pad_sequence(list(por_texto), batch_first=True)
    largos = torch.tensor([len(x) for x in por_texto])
    return Tokens(h, torch.arange(h.shape[1])[None] < largos[:, None])


@torch.no_grad()
def tokens_de(cuerpo, secuencias: Sequence[list[int]], capas: Sequence[int] | None, quitar: int, tam: int = 32) -> dict[int, Tokens]:
    """Por capa, los vectores de cada token a la salida de ese bloque, sin los `quitar` primeros (<bos>). `None`: solo la salida final.

    `cuerpo` es el modelo sin la cabeza de lenguaje. Se guardan en float16 y en CPU.
    """
    salidas: dict[int, torch.Tensor] = {}
    ganchos = [cuerpo.layers[c].register_forward_hook(lambda _m, _e, s, c=c: salidas.__setitem__(c, s[0] if isinstance(s, tuple) else s)) for c in capas or ()]
    claves = tuple(capas) if capas else (-1,)
    out = {c: [None] * len(secuencias) for c in claves}
    try:
        for idx, x in se.lotes(secuencias, tam):
            y = cuerpo(**{k: v.to(cuerpo.device) for k, v in x.items()}, use_cache=False).last_hidden_state
            for c in claves:
                h = (salidas[c] if capas else y).float().cpu()
                for j, i in enumerate(idx):
                    out[c][i] = h[j, h.shape[1] - len(secuencias[i]) + quitar :].half().clone()
    finally:
        for g in ganchos:
            g.remove()
    return {c: juntar(v) for c, v in out.items()}


class Torre(nn.Module):
    """Normaliza cada token, lo resume con una consulta aprendida (softmax sobre los tokens) y proyecta el resumen."""

    def __init__(self, dim: int, salida: int = DIM, abandono: float = 0.1) -> None:
        super().__init__()
        self.norma = nn.LayerNorm(dim)
        self.puntaje = nn.Linear(dim, 1)
        nn.init.zeros_(self.puntaje.weight)  # empieza siendo el promedio de los tokens
        nn.init.zeros_(self.puntaje.bias)
        self.abandono = nn.Dropout(abandono)
        self.proyeccion = nn.Linear(dim, salida, bias=False)

    def forward(self, t: Tokens) -> torch.Tensor:
        h = self.norma(t.h.float())
        a = self.puntaje(h).squeeze(-1).masked_fill(~t.mascara, float("-inf")).softmax(-1)
        return normalize(self.proyeccion(self.abandono((a[..., None] * h).sum(1))), dim=-1)


class Pieza(nn.Module):
    def __init__(self, dim: int, salida: int = DIM, abandono: float = 0.1) -> None:
        super().__init__()
        self.pregunta, self.nota = Torre(dim, salida, abandono), Torre(dim, salida, abandono)

    def forward(self, q: Tokens, n: Tokens) -> torch.Tensor:
        """[preguntas, notas]: cosenos."""
        return self.pregunta(q) @ self.nota(n).T


def perdida(cosenos: torch.Tensor, correctas: torch.Tensor, validas: torch.Tensor, temperatura: float = TEMPERATURA) -> torch.Tensor:
    """Contrastiva con varias correctas: cada nota correcta compite por separado contra los negativos, nunca contra la otra correcta.

    `correctas` y `validas` son [preguntas, notas]; las no válidas no cuentan ni a favor ni en contra.
    """
    if not (correctas.any(1).all() and (validas | ~correctas).all()):
        raise ValueError("cada pregunta necesita una nota correcta, y las correctas tienen que ser válidas")
    z = cosenos / temperatura
    negativos = z.masked_fill(correctas | ~validas, float("-inf")).logsumexp(1, keepdim=True)
    por_nota = torch.logaddexp(z, negativos) - z
    return (por_nota * correctas).sum() / correctas.sum()


def negativos_dificiles(puntajes: Mapping[str, Mapping[str, float]], de: Mapping[str, str], tambien_sirven: Mapping[str, Collection[str]], k: int) -> dict[str, list[str]]:
    """Por pregunta, las `k` notas de ENTRENAMIENTO mejor puntuadas que no son suyas y que tampoco servirían para responderla.

    `puntajes[pregunta][nota]`; `de[nota]`: la pregunta de la que salió; `tambien_sirven[pregunta]`: notas descartadas por el juez.
    """
    out = {}
    for q, x in puntajes.items():
        fuera = set(tambien_sirven.get(q, ()))
        out[q] = [n for n in sorted(x, key=lambda n: (-x[n], n)) if de[n] != q and n not in fuera][:k]
    return out


def descartar(juez: Mapping[str, float], peor_correcta: float, tope: int) -> tuple[list[str], int]:
    """(descartadas, cuántas llegaban): las candidatas que igualan o superan a la peor correcta, solo las `tope` mejores según el juez."""
    llegan = sorted((n for n, x in juez.items() if x >= peor_correcta), key=lambda n: (-juez[n], n))
    return llegan[:tope], len(llegan)


def suma_normalizada(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[preguntas, notas]: cada puntaje con media 0 y desviación 1 dentro de las notas de cada pregunta, y sumados con peso 1 y 1."""
    def z(x):
        x = x.double()
        return (x - x.mean(1, keepdim=True)) / x.std(1, correction=0, keepdim=True).clamp(min=1e-12)

    return z(a) + z(b)


def lote(preguntas: Sequence[str], notas_de: Mapping[str, Sequence[str]], dificiles: Mapping[str, Sequence[str]],
         tambien_sirven: Mapping[str, Collection[str]]) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """(notas del lote, correctas, válidas): las dos notas de cada pregunta y sus negativos difíciles, que sirven de negativo a todas."""
    notas = list(dict.fromkeys(n for q in preguntas for n in (*notas_de[q], *dificiles.get(q, ()))))
    correctas = torch.tensor([[n in notas_de[q] for n in notas] for q in preguntas])
    validas = torch.tensor([[n in notas_de[q] or n not in tambien_sirven.get(q, ()) for n in notas] for q in preguntas])
    return notas, correctas, validas


def entrenar(q: Tokens, n: Tokens, ids_q: Sequence[str], ids_n: Sequence[str], notas_de: Mapping[str, Sequence[str]], dificiles: Mapping[str, Sequence[str]],
             tambien_sirven: Mapping[str, Collection[str]], validar, *, epocas: int, tam: int, tasa: float, decaimiento: float, semilla: int, dispositivo: str = "cpu",
             paciencia: int | None = None, salida: int = DIM, abandono: float = 0.1) -> tuple[Pieza, list[float], list[float]]:
    """Entrena con AdamW y se queda con la época de mejor `validar(pieza)` (la primera, si empatan). Todo sale de la semilla.

    Devuelve la pieza y, por época, lo que dio `validar` y la pérdida media de los lotes.
    """
    torch.manual_seed(semilla)
    g = torch.Generator().manual_seed(semilla)
    pieza = Pieza(q.h.shape[-1], salida, abandono).to(dispositivo)
    opt = torch.optim.AdamW(pieza.parameters(), lr=tasa, weight_decay=decaimiento)
    sitio, q, n = {i: k for k, i in enumerate(ids_n)}, q.a(dispositivo), n.a(dispositivo)
    historia, perdidas, mejor, estado = [], [], float("-inf"), None
    for epoca in range(epocas):
        pieza.train()
        orden = torch.randperm(len(ids_q), generator=g).tolist()
        suma = 0.0
        for k in range(0, len(orden), tam):
            idx = orden[k : k + tam]
            notas, correctas, validas = lote([ids_q[i] for i in idx], notas_de, dificiles, tambien_sirven)
            cos = pieza(q[torch.tensor(idx, device=dispositivo)], n[torch.tensor([sitio[i] for i in notas], device=dispositivo)])
            opt.zero_grad()
            error = perdida(cos, correctas.to(dispositivo), validas.to(dispositivo))
            error.backward()
            opt.step()
            suma += error.item() * len(idx)
        perdidas.append(suma / len(orden))
        pieza.eval()
        with torch.no_grad():
            historia.append(float(validar(pieza)))
        if historia[-1] > mejor:
            mejor, estado, cuando = historia[-1], {k: v.detach().clone() for k, v in pieza.state_dict().items()}, epoca
        elif paciencia is not None and epoca - cuando >= paciencia:
            break
    pieza.load_state_dict(estado)
    return pieza.eval(), historia, perdidas
