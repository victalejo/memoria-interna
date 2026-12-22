## Puerta de reanudación: **PASA**

T1 de d1 contra los archivos oficiales. Regla: misma opción y diferencia de log-probabilidad ≤ 0.0001 en todas.

| Brazo | Preguntas | Misma opción | Diferencia máxima | Idénticas bit a bit | Superan la tolerancia | GPU | Resultado |
|---|---|---|---|---|---|---|---|
| A | 200 | 200 | 0 | 200 | 0 | NVIDIA L4 | pasa |
| B | 200 | 200 | 0 | 200 | 0 | NVIDIA L4 | pasa |
| C | 200 | 200 | 0 | 200 | 0 | NVIDIA L4 | pasa |
| E | 200 | 200 | 0 | 200 | 0 | NVIDIA L4 | pasa |

Máquina: NVIDIA L4, CUDA 13.2, torch 2.15.0+cu132; torch 2.15.0, transformers 5.24.1, safetensors 0.8.0, numpy 2.5.5, huggingface-hub 2.5.0. VM `1e98ce21-8d5d-4799-8d46-bb694971e228`. Igual a la oficial de desarrollo.
