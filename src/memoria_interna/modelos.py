"""Modelo diminuto de pesos aleatorios para las pruebas de cordura."""

from __future__ import annotations

import torch
from transformers import Gemma2Config, Gemma2ForCausalLM

from memoria_interna import atencion


def modelo_diminuto(
    dtype: torch.dtype,
    semilla: int = 0,
    con_memoria: bool = True,
    ventana: int = 64,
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
    return modelo.to(dtype).eval()
