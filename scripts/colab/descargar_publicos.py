"""Descarga en la VM los modelos públicos (bge) en sus revisiones fijadas. No usa ningún token.

Los pesos de Gemma NO se descargan aquí: se suben desde el Mac (`scripts/colab/subir_pesos.sh`).
Lanzar con HF_HUB_OFFLINE=0.
"""

import memoria_interna  # noqa: F401  (fija la caché de Hugging Face dentro del proyecto)
from huggingface_hub import snapshot_download

from memoria_interna import modelos

for clave, (nombre, revision) in modelos.BGE.items():
    ruta = snapshot_download(nombre, revision=revision, allow_patterns=["*.json", "*.txt", "model.safetensors"])
    print(clave, nombre, revision[:8], "->", ruta)
