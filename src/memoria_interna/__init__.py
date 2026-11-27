"""Memoria interna en modelos pequeños."""

from pathlib import Path

from memoria_interna import limites

# Antes de que nadie importe transformers: la caché de Hugging Face vive dentro del
# proyecto para que el tope de 10 GB de disco cuente el modelo descargado.
limites.configurar_cache(Path(__file__).resolve().parents[2])
