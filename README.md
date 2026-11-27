# memoria-interna

Primer experimento de memoria interna en modelos pequeños. Diseño en `docs/2026-11-27-memoria-interna-design.md`, plan en `docs/2026-11-27-plan-implementacion.md`, desviaciones en `BITACORA.md`.

## Datos

PrefEval (Amazon Science), licencia CC BY-NC 4.0: https://github.com/amazon-science/prefeval. Uso no comercial. Los datos no se copian al repositorio; se descargan fijados a un commit.

## Entorno

```
uv sync
export HF_HOME="$PWD/.cache/hf"
uv run pytest
```
