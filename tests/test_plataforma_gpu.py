import pytest

from memoria_interna import entorno
from memoria_interna.limites import PresupuestoExcedido


def _colab(**cambios):
    base = {
        "plataforma": "colab-gpu", "gpu": "NVIDIA L4", "cuda": "13.0", "torch": "2.15.0+cu130",
        "capacidad": "8.9", "vram_gb": 22.5, "tf32_matmul": False, "tf32_cudnn": False,
        "precision_matmul": "highest", "deterministico": True, "cublas_workspace": ":4096:8", "hilos_torch": 6,
    }
    return base | cambios


@pytest.fixture
def colab(monkeypatch):
    monkeypatch.setenv("MEMORIA_PLATAFORMA", "colab-gpu")
    monkeypatch.setenv("MEMORIA_GPU_ESPERADA", "L4")
    monkeypatch.setattr(entorno, "marcas_colab", lambda: _colab())


def test_la_plataforma_por_defecto_es_el_servidor_cpu(monkeypatch):
    monkeypatch.delenv("MEMORIA_PLATAFORMA", raising=False)
    assert entorno.plataforma() == "servidor-cpu"
    monkeypatch.setenv("MEMORIA_PLATAFORMA", "colab-gpu")
    assert entorno.plataforma() == "colab-gpu"


def test_comprobar_marcas_de_colab_pasa_con_todo_aplicado(colab):
    assert entorno.comprobar_marcas()["gpu"] == "NVIDIA L4"


@pytest.mark.parametrize(
    "cambio,texto",
    [
        ({"gpu": "Tesla T4"}, "GPU"),
        ({"tf32_matmul": True}, "tf32"),
        ({"tf32_cudnn": True}, "tf32"),
        ({"precision_matmul": "high"}, "precisión"),
        ({"deterministico": False}, "determin"),
        ({"cublas_workspace": None}, "CUBLAS"),
        ({"hilos_torch": 12}, "hilos"),
    ],
)
def test_comprobar_marcas_de_colab_falla_si_algo_no_esta_aplicado(monkeypatch, cambio, texto):
    monkeypatch.setenv("MEMORIA_PLATAFORMA", "colab-gpu")
    monkeypatch.setenv("MEMORIA_GPU_ESPERADA", "L4")
    monkeypatch.setattr(entorno, "marcas_colab", lambda: _colab(**cambio))
    with pytest.raises(PresupuestoExcedido, match=texto):
        entorno.comprobar_marcas()


def test_sin_gpu_esperada_declarada_no_se_arranca(monkeypatch):
    monkeypatch.setenv("MEMORIA_PLATAFORMA", "colab-gpu")
    monkeypatch.delenv("MEMORIA_GPU_ESPERADA", raising=False)
    monkeypatch.setattr(entorno, "marcas_colab", lambda: _colab())
    with pytest.raises(PresupuestoExcedido, match="MEMORIA_GPU_ESPERADA"):
        entorno.comprobar_marcas()


def test_configurar_gpu_apaga_tf32_y_pide_precision_maxima_en_cpu_tambien(monkeypatch):
    import torch

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    entorno.configurar_gpu()
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    assert torch.get_float32_matmul_precision() == "highest"
    assert torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)


def test_la_descripcion_de_plataforma_en_cpu_dice_cpu(monkeypatch):
    monkeypatch.delenv("MEMORIA_PLATAFORMA", raising=False)
    d = entorno.descripcion()
    assert d["plataforma"] == "servidor-cpu" and d["gpu"] is None
