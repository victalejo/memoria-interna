# ¿Funciona la memoria interna en Gemma 4 E4B?

123 pares, 246 preguntas, todo en español. Gemma 4 E4B en bfloat16.

## Lecturas declaradas

| Lectura | Valor | |
|---|---|---|
| La memoria funciona | elige lo mismo que B en 245 de 246 (99.6 %) | **sí** |
| Aguanta dos notas | O-E0 − O-P: -1.6 [-7.3; +4.1] puntos de pares; cumple por el valor puntual, pero el intervalo llega a -7.3: no descarta una pérdida mayor que 5 | **sí** |
| El estorbo ya no pesa (informativa) | O-E0 − B: -10.6 [-17.1; -4.1] puntos de pares | **no** |

Se sigue al selector: **sí**.

## Corridas

| Corrida | Pares | Preguntas | Por respuesta (mediana) | Pico de memoria de la GPU |
|---|---|---|---|---|
| B, por el mismo camino que la medida guardada | 90.2 % [84.6; 95.1] | 94.7 % [91.5; 97.6] | 102 ms | 15.9 GB |
| B: la nota exacta en el prompt | 90.2 % [84.6; 95.1] | 94.7 % [91.5; 97.6] | 116 ms | 15.9 GB |
| E0-1-justo: la nota exacta en memoria | 91.1 % [85.4; 95.9] | 95.1 % [91.9; 97.6] | 136 ms | 16.5 GB |
| O-P: la exacta y un estorbo, en el prompt | 81.3 % [74.0; 87.8] | 89.8 % [85.8; 93.5] | 120 ms | 16.5 GB |
| O-E0: la exacta y un estorbo, en memoria | 79.7 % [72.4; 86.2] | 89.0 % [85.0; 92.7] | 137 ms | 16.5 GB |
| P-D: las 2 de D-final-s0, en el prompt | 43.1 % [34.1; 52.0] | 63.4 % [56.9; 69.9] | 120 ms | 16.5 GB |
| M-D: las 2 de D-final-s0, en memoria | 41.5 % [33.3; 50.4] | 61.0 % [54.5; 67.5] | 138 ms | 16.5 GB |
| P-Q: las 2 de qwen, en el prompt | 38.2 % [29.3; 47.2] | 55.3 % [48.0; 62.6] | 122 ms | 16.5 GB |

## Diferencias pareadas

| | Pares | Preguntas |
|---|---|---|
| E0-1-justo − B | +0.8 [+0.0; +2.4] | +0.4 [+0.0; +1.2] |
| O-E0 − O-P | -1.6 [-7.3; +4.1] | -0.8 [-3.7; +2.0] |
| O-E0 − B | -10.6 [-17.1; -4.1] | -5.7 [-8.9; -2.4] |
| O-P − B | -8.9 [-15.4; -2.4] | -4.9 [-8.1; -1.6] |
| M-D − P-D | -1.6 [-4.9; +1.6] | -2.4 [-5.3; +0.4] |
| P-D − P-Q | +4.9 [-4.1; +13.8] | +8.1 [+0.8; +15.9] |

En puntos; 10.000 remuestreos por pares, semilla 0. Sin corregir por comparaciones múltiples.

## La nota en memoria contra la nota en el prompt

Mayor diferencia de probabilidad en una opción: 17.6 puntos; mediana, 0.00.

| Par | Persona | Correcta | Elige B | Elige la memoria | Probabilidad de las dos en B | En memoria | Mayor diferencia |
|---|---|---|---|---|---|---|---|
| lec149 | espejo-1 | D | A | D | 50.8 % y 44.9 % | 33.3 % y 62.1 % | 17.6 |

## Tamaño de la memoria

56.0 KiB por token. Las 400 notas de las dos personas: 9403 tokens, 539 MB. Calculado con las capas, las cabezas y los tokens.

## Corridas incompletas

- M-Q: las 2 de qwen, en memoria: 32 de 246 preguntas. No entra en las tablas.
