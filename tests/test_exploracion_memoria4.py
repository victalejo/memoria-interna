"""La memoria interna en un Gemma 4 diminuto y la corrida de punta a punta. No usa los 160 pares del examen."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import memoria_interna  # noqa: F401  (antes que transformers: fija la caché)
from safetensors.torch import save_file
from transformers import Gemma4Config, Gemma4ForCausalLM, Gemma4ForConditionalGeneration, Gemma4TextConfig
from transformers.models.gemma4 import modeling_gemma4 as g4

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts" / "exploracion"))

import correr_envoltorio as ce  # noqa: E402
import correr_espanol as es  # noqa: E402
import correr_final as cf  # noqa: E402
import correr_memoria4 as c4m  # noqa: E402
import gemma4_mac as gm  # noqa: E402
import memoria4_analisis as ma  # noqa: E402
import memoria_gemma4 as mg  # noqa: E402
import pares_examen as pe  # noqa: E402
from memoria_interna import atencion  # noqa: E402
from tests.test_exploracion_leer import ToyChat  # noqa: E402

S, F = "sliding_attention", "full_attention"
CAPAS = [S, F, S, S, F, S, F, S, S, F]  # propias: 0 a 5; reutilizan: 6 a 9, de la 5 (deslizante) y la 4 (completa)
P1, P2 = pe.PERSONAS


def config(ventana=64):
    return Gemma4TextConfig(vocab_size=128, vocab_size_per_layer_input=128, hidden_size=64, intermediate_size=128, num_hidden_layers=len(CAPAS), layer_types=CAPAS, num_kv_shared_layers=4,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=32, hidden_size_per_layer_input=8, sliding_window=ventana, max_position_embeddings=4096,
                            initializer_range=0.2, final_logit_softcapping=30.0, pad_token_id=0,
                            rope_parameters={F: {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1e6}, S: {"rope_type": "default", "rope_theta": 1e4}})


def diminuto(dtype=torch.float64, ventana=64, completo=False):
    torch.manual_seed(0)
    c = config(ventana)
    if completo:
        m = Gemma4ForConditionalGeneration._from_config(Gemma4Config(text_config=c, vision_config=None, audio_config=None), attn_implementation="eager")
    else:
        m = Gemma4ForCausalLM._from_config(c, attn_implementation="eager")
    return m.to(dtype).eval()


@pytest.fixture
def norma64(monkeypatch):
    """La norma original baja a float32 y fija un suelo de ~1e-6: aquí se queda en float64."""
    monkeypatch.setattr(g4.Gemma4RMSNorm, "forward", lambda self, x: self._norm(x) * (self.weight if self.with_scale else 1.0))


def ids(n, semilla):
    return torch.randint(3, 120, (n,), generator=torch.Generator().manual_seed(semilla))


PRE, NOTA, OTRA, ASK = ids(5, 1), ids(12, 2), ids(9, 4), ids(20, 3)


def test_las_capas_que_reutilizan_apuntan_a_la_ultima_propia_de_su_tipo():
    assert mg.fuentes(config()) == (0, 1, 2, 3, 4, 5, 4, 5, 5, 4)
    real = Gemma4TextConfig(num_hidden_layers=42, num_kv_shared_layers=18, layer_types=([S] * 5 + [F]) * 7)
    f = mg.fuentes(real)
    assert mg.capas_propias(real) == 24 and f[:24] == tuple(range(24))
    assert [f[i] for i in range(24, 42)] == [23 if real.layer_types[i] == F else 22 for i in range(24, 42)]


@pytest.mark.parametrize("completo", [False, True])
def test_una_nota_en_memoria_da_los_logits_del_prompt(norma64, completo):
    m = mg.activar(diminuto(completo=completo))
    al = mg.construir(m, PRE, {"n": NOTA})
    esperado = mg.logits_con_memoria(m, PRE, torch.cat([NOTA, ASK]), None)
    assert (mg.logits_con_memoria(m, PRE, ASK, al) - esperado).abs().max() < 1e-9
    sin = mg.logits_con_memoria(m, PRE, ASK, None)
    assert (sin - esperado).abs().max() > 1e-3 and (mg.logits_con_memoria(m, PRE, ASK, replace(al, hueco=al.hueco + 3)) - esperado).abs().max() > 1e-6


def test_la_paridad_se_mantiene_contra_el_original_dentro_del_suelo_de_float32():
    al = mg.construir(m := mg.activar(diminuto()), PRE, {"n": NOTA})
    with torch.no_grad():
        original = diminuto()(torch.cat([PRE, NOTA, ASK])[None]).logits[0, -1]
    assert (mg.logits_con_memoria(m, PRE, ASK, al) - original).abs().max() < 1e-4


@pytest.mark.parametrize("dtype,tolerancia", [(torch.float64, 1e-4), (torch.float32, 0.0), (torch.bfloat16, 0.0)])
@pytest.mark.parametrize("completo", [False, True])
def test_con_memoria_vacia_no_cambia_nada(dtype, tolerancia, completo):
    """En float32 y bfloat16, bit a bit. En float64 la original hace el softmax en float32."""
    with torch.no_grad():
        original = diminuto(dtype, completo=completo)(torch.cat([PRE, ASK])[None], logits_to_keep=torch.tensor([24])).logits[0, -1]
    assert (mg.logits_con_memoria(mg.activar(diminuto(dtype, completo=completo)), PRE, ASK, None) - original).abs().max() <= tolerancia


def test_cada_capa_lee_la_memoria_de_su_fuente_y_ninguna_otra(monkeypatch):
    m, leidas, leer = mg.activar(diminuto()), {}, atencion._leer_memoria
    al = mg.construir(m, PRE, {"n": NOTA})
    assert len(al.llaves) == 6 and [k.shape[-1] for k in al.llaves] == [16, 32, 16, 16, 32, 16]

    def espia(ctx, module, *a):
        leidas[module.layer_idx] = [i for i in range(6) if ctx.almacen.llaves[module.layer_idx] is al.llaves[i] and ctx.almacen.valores[module.layer_idx] is al.valores[i]]
        r = leer(ctx, module, *a)
        assert r is not None and r[0].shape[2] == len(PRE) + len(ASK)  # la secuencia completa también en las que reutilizan
        return r

    monkeypatch.setattr(atencion, "_leer_memoria", espia)
    mg.logits_con_memoria(m, PRE, ASK, al)
    assert leidas == {i: [f] for i, f in enumerate((0, 1, 2, 3, 4, 5, 4, 5, 5, 4))}


def test_si_las_que_reutilizan_leen_otra_memoria_se_nota(norma64, monkeypatch):
    m = mg.activar(diminuto())
    al = mg.construir(m, PRE, {"n": NOTA})
    bien = mg.logits_con_memoria(m, PRE, ASK, al)
    for mal in ((0, 1, 2, 3, 4, 5, 1, 5, 5, 4), (0, 1, 2, 3, 4, 5, 4, 5, 3, 4)):  # una capa completa y una deslizante equivocadas
        monkeypatch.setattr(mg, "fuentes", lambda c, mal=mal: mal)
        assert (mg.logits_con_memoria(m, PRE, ASK, al) - bien).abs().max() > 1e-6


def test_dos_notas_se_guardan_por_separado_y_elegir_no_las_recodifica():
    m = mg.activar(diminuto())
    al = mg.construir(m, PRE, {"a": NOTA, "b": OTRA})
    solo = mg.construir(m, PRE, {"b": OTRA})
    e = cf.cd.elegir(al, ["b"], solo.hueco)
    assert al.hueco == 12 and all(torch.equal(x, y) for x, y in zip(e.llaves + e.valores, solo.llaves + solo.valores))
    assert mg.bytes_por_token(al) == 8 * 2 * 2 * (4 * 16 + 2 * 32)
    with pytest.raises(ValueError, match="encabezado"):
        mg.logits_con_memoria(m, PRE[:3], ASK, al)
    with pytest.raises(ValueError, match="se ignoraría"):
        mg.construir(diminuto(), PRE, {"a": NOTA})


def test_solo_texto_con_la_tabla_en_disco_da_lo_mismo(tmp_path):
    """Lo del Mac: los mismos logits, bit a bit, que el modelo completo cargado del mismo archivo como en la L4."""
    m = diminuto(torch.bfloat16, completo=True)
    m.config.save_pretrained(tmp_path)
    save_file({k: v.clone().contiguous() for k, v in m.state_dict().items() if k != "lm_head.weight"}, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    m = Gemma4ForConditionalGeneration.from_pretrained(tmp_path, dtype=torch.bfloat16).eval()
    solo = gm.cargar(tmp_path / "model.safetensors", m.config.text_config, "cpu", lambda: None)
    assert isinstance(solo.model.embed_tokens_per_layer, gm.TablaEnDisco) and not any("per_layer.weight" in k for k in solo.state_dict())
    a, b = mg.activar(m), solo
    assert torch.equal(mg.logits_con_memoria(a, PRE, ASK, None), mg.logits_con_memoria(b, PRE, ASK, None))
    assert torch.equal(*(mg.logits_con_memoria(x, PRE, ASK, mg.construir(x, PRE, {"n": NOTA})) for x in (a, b)))


def test_las_corridas_de_punta_a_punta(tmp_path, monkeypatch):
    """Todo lo que corre en la GPU, en su orden, y el análisis. Solo se cambian el modelo y los datos de la máquina."""
    correr, salida = ce.correr, tmp_path / "salida"
    monkeypatch.setattr(c4m, "SALIDA", salida)
    monkeypatch.setattr(c4m.cl, "maquina", lambda: ({"gpu": "ninguna"}, {}))
    monkeypatch.setattr(c4m.cl, "cargar_gemma4", lambda orden, disp: (diminuto(torch.float32, ventana=2048, completo=True), ToyChat()))
    monkeypatch.setattr(ce, "correr", lambda *a: correr(*a, limite=3))
    monkeypatch.setattr(c4m, "control_y_puerta", lambda s: {"pasa": True})
    assert c4m.medir(20.0) == 0
    regs = {t: {(r["persona"], r["par"]): r for p in pe.PERSONAS for r in cf.leer(cf.Corrida(t, p), salida)} for t in c4m.TIPOS}
    diez = cf.leer_diez(es.SALIDA / "posiciones")
    for (p, i), r in regs["O-E0"].items():
        assert r["notas"] == [i, next(n for n in diez[cf.PESOS][p, i] if n != i)] == regs["O-P"][p, i]["notas"]
        assert regs["M-D"][p, i]["notas"] == list(diez[cf.PESOS][p, i][:2]) == regs["P-D"][p, i]["notas"]
        assert regs["M-Q"][p, i]["notas"] == list(diez[cf.QWEN][p, i][:2]) == regs["P-Q"][p, i]["notas"]
        assert regs["E0-1-justo"][p, i]["hueco"] == regs["E0-1-justo"][p, i]["tokens_memoria"] and r["hueco"] == regs["M-Q"][p, i]["hueco"]
        assert max(abs(x - y) for x, y in zip(regs["B"][p, i]["logprobs"], regs["E0-1-justo"][p, i]["logprobs"])) < 1e-3
        assert regs["O-P"][p, i]["tokens_prompt"] == regs["B"][p, i]["tokens_prompt"] - regs["E0-1-justo"][p, i]["tokens_memoria"] + r["tokens_memoria"]
    c = json.loads((salida / "corrida.json").read_text())
    assert set(c["vram_pico_gb"]) == set(c4m.TIPOS) and c["memoria"]["bytes_por_token"] == 4 * 2 * 2 * (4 * 16 + 2 * 32)


def test_si_la_puerta_no_pasa_no_se_mide_nada_mas(tmp_path, monkeypatch):
    correr = ce.correr
    monkeypatch.setattr(c4m, "SALIDA", tmp_path)
    monkeypatch.setattr(c4m.cl, "maquina", lambda: ({"gpu": "ninguna"}, {}))
    monkeypatch.setattr(c4m.cl, "cargar_gemma4", lambda orden, disp: (diminuto(torch.float32, ventana=2048, completo=True), ToyChat()))
    monkeypatch.setattr(ce, "correr", lambda *a: correr(*a, limite=1))
    monkeypatch.setattr(c4m, "control_y_puerta", lambda s: {"pasa": False})
    assert c4m.medir(20.0) == 3 and {x.name for x in tmp_path.iterdir() if x.is_dir()} == {"B-guardada", "B", "E0-1-justo"}


def _regs(aciertos, elegidos=None):
    """100 pares; acierta los dos lados en los primeros `aciertos`."""
    a = np.array([[i < aciertos] * 2 for i in range(100)])
    e = np.where(a, 1, 0) if elegidos is None else elegidos
    lp = np.log(np.where(np.arange(4) == e[..., None], 0.7, 0.1))
    return {"acierto": a, "elegido": e, "correcta": np.ones((100, 2), dtype=int), "logprobs": lp, "latencia_ms": np.full((100, 2), 50.0)}


def test_lecturas_en_el_limite():
    base = {"B-guardada": 90, "B": 90, "E0-1-justo": 90, "O-P": 85, "O-E0": 80, "P-D": 40, "M-D": 40, "P-Q": 40, "M-Q": 40}
    r = ma.analizar({t: _regs(n) for t, n in base.items()}, [f"p{i}" for i in range(100)])
    assert {k: v["pasa"] for k, v in r["lecturas"].items()} == {"La memoria funciona": True, "Aguanta dos notas": True, "El estorbo ya no pesa": False} and r["sigue_al_selector"]
    assert not ma.analizar({t: _regs(n) for t, n in (base | {"O-E0": 79}).items()}, [f"p{i}" for i in range(100)])["sigue_al_selector"]
    x = {t: _regs(n) for t, n in base.items()}
    distinto = x["B"]["elegido"].copy()
    distinto[:3, 0] = 2
    x["E0-1-justo"] = _regs(90, distinto)  # 197 de 200: 98,5 %
    r = ma.analizar(x, [f"p{i}" for i in range(100)])
    d = r["memoria_contra_b"]["desacuerdos"]
    assert not r["lecturas"]["La memoria funciona"]["pasa"] and not r["sigue_al_selector"] and len(d) == 3
    assert d[0] == {"par": "p0", "persona": P1, "correcta": 1, "elige_b": 1, "elige_memoria": 2, "p_b": [0.7, 0.1], "p_memoria": [0.1, 0.7], "dif_max": 0.6}
    assert "p0" in ma.a_markdown(r, {"vram": dict.fromkeys(base, 1.0), "memoria": {"bytes_por_token": 1024, "mb": 1.0, "notas": 1, "tokens": 1}})


@pytest.mark.skipif(sys.platform != "darwin", reason="las medidas de memoria son de macOS")
@pytest.mark.parametrize("swap,sale", [(0.0, 0), (1.0, 4)])
def test_la_orden_del_mac_compara_con_la_l4_y_para_si_escribe_en_swap(tmp_path, monkeypatch, swap, sale):
    m, escrito = mg.activar(diminuto(torch.float32, ventana=2048)), iter([0.0])
    monkeypatch.setattr(c4m, "SALIDA", tmp_path)
    monkeypatch.setattr(gm, "MUESTRA", 3)
    monkeypatch.setattr(gm, "_escrito_en_swap_gb", lambda: next(escrito, swap))
    monkeypatch.setattr(gm, "cargar", lambda ruta, config, disp, vigilar: vigilar() or m)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: "x")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: ToyChat())
    monkeypatch.setattr("transformers.AutoConfig.from_pretrained", lambda *a, **k: Gemma4Config())
    datos, reparto, diez, _ = c4m.entrada()
    lector, muestra = c4m.Lector(m, ToyChat(), datos, reparto, diez), gm.preguntas_de_muestra(reparto)
    lector.construir({p: [i for q, i in muestra if q == p] for p in pe.PERSONAS})
    for t in ("B", "E0-1-justo"):
        for p in pe.PERSONAS:
            c = cf.Corrida(t, p)
            c.ruta(tmp_path).parent.mkdir(exist_ok=True)
            c.ruta(tmp_path).write_text("".join(json.dumps(lector.responder(c, i)) + "\n" for i in lector.items(c) if (p, i.id_nota) in muestra))
    assert gm.medir() == sale
    r = json.loads((tmp_path / "mac.json").read_text())
    assert r["cabe"] == (not sale) and r["pico_proceso_gb"] > 0 and (sale or (r["B"]["iguales"] == r["E0-1-justo"]["iguales"] == 3 and r["B"]["dif_max"] == 0))
