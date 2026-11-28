"""Modelo diminuto de pesos aleatorios para las pruebas de cordura."""

from __future__ import annotations

import os

import torch
from transformers import Gemma2Config, Gemma2ForCausalLM

from memoria_interna import atencion


def dispositivo_por_defecto() -> str:
    """"cpu" salvo que `MEMORIA_DISPOSITIVO` diga otra cosa (en Colab, "cuda")."""
    return os.environ.get("MEMORIA_DISPOSITIVO", "cpu")


def modelo_diminuto(
    dtype: torch.dtype,
    semilla: int = 0,
    con_memoria: bool = True,
    ventana: int = 64,
    dispositivo: str | None = None,
) -> Gemma2ForCausalLM:
    """Gemma-2 en miniatura, sin descargas. Mismos pesos para la misma semilla."""
    atencion.registrar()
    config = Gemma2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        query_pre_attn_scalar=16,
        sliding_window=ventana,
        max_position_embeddings=2048,
        initializer_range=0.2,
    )
    torch.manual_seed(semilla)
    impl = atencion.NOMBRE if con_memoria else "eager"
    modelo = Gemma2ForCausalLM._from_config(config, attn_implementation=impl)
    return modelo.to(dtype).to(dispositivo or dispositivo_por_defecto()).eval()

GEMMA = "google/gemma-2-2b-it"
GEMMA_REV = "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"
BGE = {
    "small": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    "base": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"),
}


def cargar_real(nombre: str = GEMMA, revision: str = GEMMA_REV, dtype: torch.dtype = torch.float32,
                dispositivo: str | None = None):
    """Modelo y tokenizador reales, en CPU y float32, con la atención registrada."""
    from transformers import AutoTokenizer

    from memoria_interna import limites

    limites.verificar_carga()  # no se carga con menos de 15 GB disponibles
    atencion.registrar()
    tokenizador = AutoTokenizer.from_pretrained(nombre, revision=revision)
    modelo = Gemma2ForCausalLM.from_pretrained(
        nombre, revision=revision, dtype=dtype, attn_implementation=atencion.NOMBRE
    )
    return modelo.to(dispositivo or dispositivo_por_defecto()).eval(), tokenizador
