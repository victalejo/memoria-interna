# El selector N: la receta de D sobre Gemma 4 E4B, en español

## Lecturas declaradas

| Lectura | Valor | |
|---|---|---|
| Aprende | N − qwen3-embedding, entre 2, en las 1260 preguntas: +6.4 [+4.6; +8.1] | **sí** |
| El sistema mejora | M-N − M-D: +4.9 [-3.3; +13.0] puntos de pares; M-N, 46.3 % | **no** |
| La memoria aguanta (informativa) | M-N − P-N: +4.1 [-2.4; +10.6] puntos de pares | **sí** |

Se pasa a un examen nuevo: **no**.

## Validación cruzada: 5 partes por tema, semilla 0

Época elegida en cada parte con las otras cuatro: 10, 10, 10, 10, 10.

### Total: 1260 preguntas

| Selector | Puesto 1 | Entre 2 | Entre 3 |
|---|---|---|---|
| qwen3-embedding | 25.3 % [23.2; 27.5] | 30.5 % [28.3; 32.9] | 32.8 % [30.6; 35.2] |
| N | 29.8 % [27.7; 32.0] | 36.9 % [34.7; 39.2] | 42.1 % [39.8; 44.4] |
| Diferencia, en puntos | +4.5 [+2.9; +6.2] | +6.4 [+4.6; +8.1] | +9.3 [+7.5; +11.1] |

### Literales: 390 preguntas

| Selector | Puesto 1 | Entre 2 | Entre 3 |
|---|---|---|---|
| qwen3-embedding | 74.9 % [71.4; 78.3] | 84.5 % [81.4; 87.4] | 88.5 % [85.6; 91.2] |
| N | 70.9 % [67.2; 74.5] | 79.6 % [76.3; 82.8] | 84.6 % [81.8; 87.4] |
| Diferencia, en puntos | -4.0 [-7.6; -0.4] | -4.9 [-7.9; -1.8] | -3.8 [-6.7; -1.0] |

### De deducir: 870 preguntas

| Selector | Puesto 1 | Entre 2 | Entre 3 |
|---|---|---|---|
| qwen3-embedding | 3.0 % [2.2; 3.9] | 6.3 % [5.1; 7.5] | 7.9 % [6.6; 9.3] |
| N | 11.4 % [9.8; 13.0] | 17.8 % [15.9; 19.7] | 23.0 % [21.0; 25.2] |
| Diferencia, en puntos | +8.3 [+6.7; +10.1] | +11.4 [+9.4; +13.6] | +15.2 [+13.0; +17.5] |

### Curva de N por época: puesto 1 / entre 2 / entre 3, en %

| Época | Total | Literales | De deducir |
|---|---|---|---|
| 0 | 7.1 / 9.1 / 11.5 | 21.8 / 27.1 / 32.1 | 0.5 / 1.1 / 2.2 |
| 1 | 9.5 / 12.7 / 15.1 | 28.5 / 36.2 / 41.4 | 1.0 / 2.2 / 3.3 |
| 2 | 17.7 / 21.9 / 24.4 | 52.1 / 61.4 / 67.1 | 2.4 / 4.1 / 5.2 |
| 4 | 24.4 / 30.2 / 34.1 | 66.9 / 75.8 / 79.6 | 5.3 / 9.8 / 13.7 |
| 6 | 27.9 / 34.5 / 38.4 | 72.2 / 80.5 / 83.6 | 8.0 / 13.9 / 18.2 |
| 10 | 29.8 / 36.9 / 42.1 | 70.9 / 79.6 / 84.6 | 11.4 / 17.8 / 23.0 |

## La nota exacta entre las 2 primeras, en los 123 pares del diagnóstico

| Selector | Preguntas | Pares con la nota en las dos mitades |
|---|---|---|
| N-final-s0 | 130 de 246 (52.8 %) | 50 de 123 (40.7 %) |
| N-final-s1 | 129 de 246 (52.4 %) | 53 de 123 (43.1 %) |
| N-final-s2 | 120 de 246 (48.8 %) | 46 de 123 (37.4 %) |
| D-final-s0 | 114 de 246 (46.3 %) | 41 de 123 (33.3 %) |
| qwen3-embedding | 101 de 246 (41.1 %) | 40 de 123 (32.5 %) |

| Diferencia, en puntos | Preguntas | Pares |
|---|---|---|
| N-final-s0 − D-final-s0 | +6.5 [+0.4; +13.0] | +7.3 [-1.6; +16.3] |
| N-final-s0 − qwen3-embedding | +11.8 [+4.9; +18.7] | +8.1 [+0.8; +16.3] |

## Respuesta en los 123 pares

B, P-N, M-N y M-D son de esta corrida, en la A100. P-D, P-Q y la M-D guardada son de la prueba anterior, en la L4.

| Corrida | Pares | Preguntas |
|---|---|---|
| B | 90.2 % [84.6; 95.1] | 94.7 % [91.5; 97.6] |
| P-N | 42.3 % [33.3; 51.2] | 63.4 % [56.9; 69.9] |
| M-N | 46.3 % [37.4; 55.3] | 65.4 % [58.9; 71.5] |
| M-D | 41.5 % [32.5; 50.4] | 61.4 % [54.9; 67.9] |
| M-D guardada (L4) | 41.5 % [33.3; 50.4] | 61.0 % [54.5; 67.5] |
| P-D | 43.1 % [34.1; 52.0] | 63.4 % [56.9; 69.9] |
| P-Q | 38.2 % [29.3; 47.2] | 55.3 % [48.0; 62.6] |

| Diferencia, en puntos | Pares | Preguntas |
|---|---|---|
| M-N − M-D | +4.9 [-3.3; +13.0] | +4.1 [-2.0; +10.2] |
| M-N − P-N | +4.1 [-2.4; +10.6] | +2.0 [-2.4; +6.5] |
| P-N − P-D | -0.8 [-9.8; +8.1] | +0.0 [-5.7; +5.7] |
| M-N − B | -43.9 [-52.9; -34.1] | -29.3 [-35.8; -23.2] |

- B, L4 contra A100: cambian 0 de 246 respuestas (iguales, 100.0 %).
- M-D, L4 contra A100: cambian 4 de 246 respuestas (iguales, 98.4 %).

Bootstrap de 10.000 remuestreos, semilla 0: por pregunta en la validación cruzada y por pares en los 123 pares. Sin corregir por comparaciones múltiples.
