"""El modelo mayor sobre un Gemma 4 de expertos diminuto: la cuenta agrupada, el orden de las notas, los cortes por tiempo y las lecturas en el límite."""

import json
import sys
from pathlib import Path

import memoria_interna  # noqa: F401  (antes que transformers: fija la caché)
import numpy as np
import pytest
import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig
from transformers.models.gemma4 import modeling_gemma4 as g4

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_modelo_mayor as cmm  # noqa: E402
import modelo_mayor_analisis as mm  # noqa: E402
from tests.test_exploracion_lista_larga import PorPalabras  # noqa: E402

ORIGINAL = g4.Gemma4TextExperts.forward


def diminuto(dtype=torch.float32):
    torch.manual_seed(0)
    c = Gemma4TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=16, sliding_window=64, hidden_size_per_layer_input=0,
                         num_kv_shared_layers=0, layer_types=["sliding_attention", "full_attention"] * 2, enable_moe_block=True, num_experts=8, top_k_experts=2, moe_intermediate_size=16)
    return Gemma4ForConditionalGeneration._from_config(Gemma4Config(text_config=c, vision_config=None, audio_config=None)).to(dtype).eval()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_los_expertos_agrupados_dan_lo_mismo_bit_a_bit(monkeypatch, dtype):
    m = diminuto(dtype)
    for x in (torch.randint(3, 120, (1, n), generator=torch.Generator().manual_seed(n)) for n in (1, 5, 300)):
        with torch.no_grad():
            monkeypatch.setattr(g4.Gemma4TextExperts, "forward", ORIGINAL)
            a = m(input_ids=x, use_cache=False).logits
            monkeypatch.setattr(g4.Gemma4TextExperts, "forward", cmm.expertos)
            b = m(input_ids=x, use_cache=False).logits
        assert torch.isfinite(a).all() and torch.equal(a, b)


@pytest.fixture(scope="module")
def lector():
    datos, reparto, diez, _ = cmm.cm.entrada()
    return cmm.LectorMayor(diminuto(), PorPalabras(), datos, reparto, diez, cmm.cm.cd.notas_elegidas(cmm.ll.LISTA_N))


def test_notas_y_orden(lector):
    p, i = cmm.pe.PERSONAS[0], sorted(lector.preguntas)[0]
    assert lector.notas("B", p, i) == [i] and lector.notas("P-N10", p, i) == lector.de_n[p, i][::-1]
    a, b = lector.notas("P-200", p, i), lector.notas(cmm.BIS, p, i)
    assert a == json.loads((cmm.ll.SALIDA / "corrida.json").read_text())["orden_p200"]
    assert a != b and sorted(a) == sorted(b) and len(set(b)) == 200


def test_corta_en_pares_completos_y_sigue(lector, tmp_path, monkeypatch):
    assert cmm.correr(lector, "B", tmp_path, "c", 0.0, None, 3) == 6
    monkeypatch.setattr(cmm.time, "time", iter([1, 1, 9]).__next__)
    assert cmm.correr(lector, "B", tmp_path, "c", 5, None, 3) == 2
    monkeypatch.undo()
    assert cmm.correr(lector, "B", tmp_path, "c", float("inf"), None, 3) == 0
    regs = cmm.ll.registros("B", tmp_path)
    assert len(regs) == 6 == len({r["item_id"] for r in regs}) and all(r["trae_la_nota"] and r["notas"] == [r["par"]] for r in regs)
    with pytest.raises(ValueError, match="otra configuración"):
        cmm.correr(lector, "B", tmp_path, "otra", float("inf"), None, 3)
    assert cmm.correr(lector, "P-200", tmp_path, "c", float("inf"), None, 1) == 0
    assert all(len(r["notas"]) == 200 for r in cmm.ll.registros("P-200", tmp_path))


def _pares(n):
    return np.array([[i < n] * 2 for i in range(100)], dtype=float)


def test_lecturas_en_el_limite():
    leer = lambda a, b: [x["pasa"] for x in mm.lecturas({"P-200": _pares(a), "P-N10": _pares(b)}).values()]  # noqa: E731
    assert leer(80, 85) == [True, False] and leer(79, 85) == [False, True]


def test_analisis_con_la_bis_a_medias(tmp_path):
    """Con las respuestas guardadas de E4B en lugar de las del modelo mayor, todas las diferencias contra E4B son cero."""
    for t in cmm.TIPOS:
        for p in cmm.pe.PERSONAS:
            c = cmm.cp.Corrida(t, p)
            c.ruta(tmp_path).parent.mkdir(parents=True, exist_ok=True)
            regs = cmm.cp.leer(cmm.cp.Corrida("P-200" if t == cmm.BIS else t, p), cmm.ll.SALIDA)[: 7 if t == cmm.BIS else None]
            if t == cmm.BIS:
                regs[0] = regs[0] | {"elegido": (regs[0]["elegido"] + 1) % 4}
            c.ruta(tmp_path).write_text("".join(json.dumps(r) + "\n" for r in regs))
    (tmp_path / "corrida.json").write_text(json.dumps({"carga": {"segundos": 40.0}, "vram_pico_gb": 55.0}))
    r = mm.escribir(tmp_path)
    assert all(r["diferencias"][f"{t} − {mm.E4B(t)}"]["pares"]["puntos"] == 0 for t in mm.GUARDADAS)
    assert r["lecturas"]["Basta un modelo mayor"]["pasa"] is False and "22.8" in r["lecturas"]["Basta un modelo mayor"]["valor"]
    assert r["otro_orden"]["cambian"] == 2 and r["otro_orden"]["pares"] == 7 and r["costo"][cmm.BIS]["preguntas"] == 14
    assert r["diferencias"]["P-N10 − P-200"]["pares"]["puntos"] > 0
