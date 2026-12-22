"""Selectores de notas: cada uno puntúa todas las notas para cada pregunta, sin ver las opciones. Nada se entrena.

Los modelos, sus revisiones y los textos de instrucción se fijaron en BITACORA.md antes de medir.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import torch
from torch.nn.functional import normalize

from memoria_interna import modelos, plantillas
from memoria_interna.buscador import CodificadorBge

# Fuera del repo: la caché del proyecto tiene un tope de 10 GB y Gemma ya ocupa la mitad.
CACHE = Path.home() / ".cache" / "huggingface" / "hub"
QWEN = ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3")
ARCTIC = ("Snowflake/snowflake-arctic-embed-l-v2.0", "ac6544c8a46e00af67e330e85a9028c66b8cfd9a")
REORDENADOR = ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473")
NUEVOS = (QWEN, ARCTIC, REORDENADOR)
ARCHIVOS = ["*.json", "*.txt", "model.safetensors", "sentencepiece.bpe.model"]

INSTRUCCION = "Given a question the user asks their assistant, retrieve what the user said earlier that matters for answering it"
JUEZ = 'I told you earlier: "{nota}"\nNow I ask you: "{pregunta}"\nDoes what I told you earlier matter for answering my question? Answer Yes or No.'
RERANK_PRE = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. '
              'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
RERANK_POS = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

CAPAS = (0, 6, 12, 18, 25)
RESUMENES = ("ultimo", "promedio")


def _ids(tok, texto: str) -> list[int]:
    return list(tok(texto, add_special_tokens=False)["input_ids"])


def lotes(secuencias: Sequence[list[int]], tam: int) -> Iterator[tuple[list[int], dict[str, torch.Tensor]]]:
    """(índices, entradas) con relleno a la izquierda. Agrupa por largo para rellenar poco."""
    orden = sorted(range(len(secuencias)), key=lambda i: len(secuencias[i]))
    for k in range(0, len(orden), tam):
        idx = orden[k : k + tam]
        largo = max(len(secuencias[i]) for i in idx)
        ids = torch.tensor([[0] * (largo - len(secuencias[i])) + secuencias[i] for i in idx])
        mascara = torch.tensor([[0] * (largo - len(secuencias[i])) + [1] * len(secuencias[i]) for i in idx])
        yield idx, {"input_ids": ids, "attention_mask": mascara, "position_ids": (mascara.cumsum(1) - 1).clamp(min=0)}


# --- buscadores: un vector por texto ---


class Bge(CodificadorBge):
    """El de C, sin cambios: bge-base en CPU."""

    def __init__(self, prefijo: bool) -> None:
        super().__init__(*modelos.BGE["base"], prefijo_consulta=prefijo)


class Arctic:
    """snowflake-arctic-embed-l-v2.0 como en su ficha: vector CLS y «query: » delante de la pregunta."""

    def __init__(self, dispositivo: str) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(ARCTIC[0], revision=ARCTIC[1], cache_dir=CACHE)
        self.modelo = AutoModel.from_pretrained(ARCTIC[0], revision=ARCTIC[1], cache_dir=CACHE, add_pooling_layer=False, dtype=torch.float32)
        self.modelo = self.modelo.to(dispositivo).eval()

    @torch.no_grad()
    def documentos(self, textos: Sequence[str]) -> torch.Tensor:
        out = []
        for i in range(0, len(textos), 32):
            lote = self.tok(list(textos[i : i + 32]), padding=True, return_tensors="pt").to(self.modelo.device)
            out.append(normalize(self.modelo(**lote).last_hidden_state[:, 0], dim=-1).cpu())
        return torch.cat(out)

    def consulta(self, textos: Sequence[str]) -> torch.Tensor:
        return self.documentos(["query: " + t for t in textos])


class QwenEmbedding:
    """Qwen3-Embedding-0.6B como en su ficha: último token e instrucción solo en la pregunta."""

    def __init__(self, dispositivo: str) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(QWEN[0], revision=QWEN[1], cache_dir=CACHE)
        self.modelo = AutoModel.from_pretrained(QWEN[0], revision=QWEN[1], cache_dir=CACHE, dtype=torch.float32).to(dispositivo).eval()

    @torch.no_grad()
    def documentos(self, textos: Sequence[str]) -> torch.Tensor:
        secuencias = [list(self.tok(t)["input_ids"]) for t in textos]  # con el token final que añade su tokenizador
        out = [None] * len(textos)
        for idx, x in lotes(secuencias, 32):
            h = self.modelo(**{k: v.to(self.modelo.device) for k, v in x.items()}).last_hidden_state[:, -1]
            for i, v in zip(idx, normalize(h, dim=-1).cpu()):
                out[i] = v
        return torch.stack(out)

    def consulta(self, textos: Sequence[str]) -> torch.Tensor:
        return self.documentos([f"Instruct: {INSTRUCCION}\nQuery:{t}" for t in textos])


# --- Gemma por dentro ---


def cargar_gemma(dispositivo: str):
    """Gemma en bfloat16: en float32 no cabe en los 16 GB del Mac. Atención «eager», la que aplica su recorte de puntajes."""
    from transformers import AutoTokenizer, Gemma2ForCausalLM

    tok = AutoTokenizer.from_pretrained(modelos.GEMMA, revision=modelos.GEMMA_REV)
    m = Gemma2ForCausalLM.from_pretrained(modelos.GEMMA, revision=modelos.GEMMA_REV, dtype=torch.bfloat16, attn_implementation="eager")
    return m.to(dispositivo).eval(), tok


@torch.no_grad()
def vectores_ocultos(modelo, tok, textos: Sequence[str], capas: Sequence[int] = CAPAS, tam: int = 32) -> dict[tuple[int, str], torch.Tensor]:
    """Por (capa, resumen), un vector por texto, a la salida del bloque de esa capa. El promedio no cuenta <bos>.

    La pregunta y la nota se leen por separado, tal cual, con <bos> delante y sin plantilla.
    """
    secuencias = [[tok.bos_token_id, *_ids(tok, t)] for t in textos]
    salidas: dict[int, torch.Tensor] = {}

    def guardar(capa):
        return lambda _m, _e, s: salidas.__setitem__(capa, s[0] if isinstance(s, tuple) else s)

    ganchos = [modelo.model.layers[c].register_forward_hook(guardar(c)) for c in capas]
    out = {(c, r): [None] * len(textos) for c in capas for r in RESUMENES}
    try:
        for idx, x in lotes(secuencias, tam):
            modelo.model(**{k: v.to(modelo.device) for k, v in x.items()}, use_cache=False)
            peso = x["attention_mask"].clone().float()
            peso[torch.arange(len(idx)), peso.argmax(1)] = 0  # <bos>
            for c in capas:
                h = salidas[c].float().cpu()
                promedio = (h * peso[..., None]).sum(1) / peso.sum(1, keepdim=True)
                for j, i in enumerate(idx):
                    out[c, "ultimo"][i], out[c, "promedio"][i] = h[j, -1], promedio[j]
    finally:
        for g in ganchos:
            g.remove()
    return {k: torch.stack(v) for k, v in out.items()}


def cosenos(preguntas: torch.Tensor, notas: torch.Tensor, centrar: bool = False) -> torch.Tensor:
    """[preguntas, notas]. Al centrar, se resta a las notas la media de las notas dadas y a las preguntas la de las preguntas dadas."""
    if centrar:
        preguntas, notas = preguntas - preguntas.mean(0), notas - notas.mean(0)
    return normalize(preguntas.float(), dim=-1) @ normalize(notas.float(), dim=-1).T


# --- modelos que leen la pregunta y la nota juntas ---


class Si:
    """Puntaje de «sí»: logit de sí − logit de no, que ordena igual que la probabilidad y no se satura.

    El producto final va en float32: en bfloat16 los logits se redondean tanto que habría muchos empates.
    """

    def __init__(self, modelo, tok, si: str, no: str) -> None:
        self.modelo, self.tok = modelo, tok
        (a,), (b,) = _ids(tok, si), _ids(tok, no)
        self.salida = modelo.get_output_embeddings().weight[[a, b]].detach().float()
        self.tope = getattr(modelo.config, "final_logit_softcapping", None)

    def secuencia(self, pregunta: str, nota: str) -> list[int]:
        raise NotImplementedError

    @torch.no_grad()
    def puntuar(self, pregunta: str, notas: Sequence[str], tam: int = 40) -> list[float]:
        out = [0.0] * len(notas)
        for idx, x in lotes([self.secuencia(pregunta, n) for n in notas], tam):
            h = self.modelo.model(**{k: v.to(self.modelo.device) for k, v in x.items()}, use_cache=False).last_hidden_state[:, -1]
            z = h.float() @ self.salida.T
            if self.tope:
                z = self.tope * torch.tanh(z / self.tope)
            for i, v in zip(idx, (z[:, 0] - z[:, 1]).tolist()):
                out[i] = v
        return out


class Juez(Si):
    def __init__(self, modelo, tok) -> None:
        super().__init__(modelo, tok, "Yes", "No")

    def secuencia(self, pregunta: str, nota: str) -> list[int]:
        texto = plantillas.INICIO_TURNO + JUEZ.format(nota=nota, pregunta=pregunta) + plantillas.CIERRE
        return [self.tok.bos_token_id, *_ids(self.tok, texto)]


class Reordenador(Si):
    """Qwen3-Reranker-0.6B con el formato exacto de su ficha."""

    def __init__(self, dispositivo: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(REORDENADOR[0], revision=REORDENADOR[1], cache_dir=CACHE)
        m = AutoModelForCausalLM.from_pretrained(REORDENADOR[0], revision=REORDENADOR[1], cache_dir=CACHE, dtype=torch.bfloat16)
        super().__init__(m.to(dispositivo).eval(), tok, "yes", "no")

    def secuencia(self, pregunta: str, nota: str) -> list[int]:
        cuerpo = f"<Instruct>: {INSTRUCCION}\n<Query>: {pregunta}\n<Document>: {nota}"
        return [*_ids(self.tok, RERANK_PRE), *_ids(self.tok, cuerpo), *_ids(self.tok, RERANK_POS)]


def puesto(puntajes: Sequence[float], correcta: int) -> int:
    """Puesto de la nota correcta, desde 1. Los empates cuentan en contra."""
    return sum(p >= puntajes[correcta] for p in puntajes)


def primeras(puntajes: Sequence[float], n: int) -> list[int]:
    return sorted(range(len(puntajes)), key=lambda i: -puntajes[i])[:n]  # estable: a igual puntaje, el orden de la memoria
