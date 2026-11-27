"""Pruebas con Gemma real. Se corren aparte: `scripts/lanzar.sh .venv/bin/python -m pytest -m real`."""

import json

import pytest
import torch

from memoria_interna import modelos

pytestmark = pytest.mark.real


def test_config_oficial_de_gemma():
    from transformers import AutoConfig

    c = AutoConfig.from_pretrained(modelos.GEMMA, revision=modelos.GEMMA_REV)
    assert (c.num_hidden_layers, c.hidden_size, c.num_attention_heads, c.num_key_value_heads) == (26, 2304, 8, 4)
    assert (c.head_dim, c.attn_logit_softcapping, c.sliding_window, c.max_position_embeddings) == (256, 50.0, 4096, 8192)


def test_cargar_real_exige_memoria_disponible(monkeypatch):
    from memoria_interna import limites

    monkeypatch.setattr(limites, "memoria_disponible_gb", lambda: 10.0)
    with pytest.raises(limites.PresupuestoExcedido):
        modelos.cargar_real()
