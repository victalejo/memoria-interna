# Selector de notas, paso 2, parte B: pieza entrenada

Pares de desarrollo, medidos una sola vez con la configuración ya elegida. **Límite:** entrenamiento, validación y diagnóstico los escribió Claude; un buen resultado no demuestra que funcione con notas de personas reales.

## Lecturas declaradas (solo la pieza sobre Gemma)

- **«Mejora»** sobre la marca, en el total y sin palabras compartidas: **no**.
- **«Basta»** (≥ 85 % y ≥ 75 %): **no**.
- **Curva:** **faltan datos**.

## Diagnóstico: 320 preguntas, promedio de tres semillas

| Selector | Grupo | Puesto 1 | Entre 3 | Entre 10 |
|---|---|---|---|---|
| qwen3-embedding | total (160 pares) | 43.4 % [36.6; 50.6] | 56.2 % [49.4; 63.1] | 69.7 % [63.4; 75.9] |
| qwen3-embedding | sin palabras compartidas (90 pares) | 10.0 % [6.1; 14.4] | 26.7 % [19.4; 34.4] | 47.8 % [39.4; 56.1] |
| qwen3-embedding | con palabras compartidas (70 pares) | 86.4 % [79.3; 92.9] | 94.3 % [90.0; 97.9] | 97.9 % [94.3; 100.0] |
| pieza-gemma | total (160 pares) | 12.5 % [9.2; 16.1] | 23.3 % [19.0; 28.0] | 41.1 % [35.9; 46.7] |
| pieza-gemma | sin palabras compartidas (90 pares) | 8.3 % [4.4; 12.6] | 17.4 % [12.2; 23.0] | 32.8 % [25.9; 40.0] |
| pieza-gemma | con palabras compartidas (70 pares) | 17.9 % [12.4; 23.8] | 31.0 % [23.8; 38.8] | 51.9 % [44.3; 59.8] |
| referencia-qwen | total (160 pares) | 8.2 % [5.7; 10.8] | 16.4 % [12.8; 20.1] | 32.5 % [27.5; 37.6] |
| referencia-qwen | sin palabras compartidas (90 pares) | 4.1 % [2.2; 6.3] | 9.4 % [6.1; 13.0] | 23.3 % [17.8; 29.1] |
| referencia-qwen | con palabras compartidas (70 pares) | 13.6 % [8.8; 18.6] | 25.2 % [19.0; 31.9] | 44.3 % [36.4; 52.6] |
| pieza-gemma-suma | total (160 pares) | 44.1 % [37.5; 50.8] | 59.8 % [53.4; 66.2] | 72.9 % [67.4; 78.4] |
| pieza-gemma-suma | sin palabras compartidas (90 pares) | 14.3 % [9.1; 19.8] | 32.6 % [25.7; 39.8] | 53.1 % [45.6; 60.7] |
| pieza-gemma-suma | con palabras compartidas (70 pares) | 82.4 % [76.0; 88.3] | 94.8 % [90.7; 98.1] | 98.3 % [96.2; 99.8] |
| referencia-qwen-suma | total (160 pares) | 42.1 % [35.5; 48.6] | 54.0 % [47.3; 60.4] | 67.8 % [61.7; 73.8] |
| referencia-qwen-suma | sin palabras compartidas (90 pares) | 12.2 % [7.8; 17.2] | 23.9 % [17.8; 30.2] | 45.2 % [37.4; 53.0] |
| referencia-qwen-suma | con palabras compartidas (70 pares) | 80.5 % [73.8; 86.9] | 92.6 % [87.6; 96.7] | 96.9 % [93.3; 99.5] |

Diferencia contra la marca (qwen3-embedding sin entrenar), en puntos:

| Selector | Grupo | Puesto 1 | Entre 3 | Entre 10 |
|---|---|---|---|---|
| pieza-gemma | total | -30.9 [-38.1; -23.8] | -32.9 [-40.4; -25.3] | -28.5 [-35.4; -21.6] |
| pieza-gemma | sin palabras compartidas | -1.7 [-8.0; +4.4] | -9.3 [-18.7; -0.0] | -15.0 [-25.2; -5.2] |
| pieza-gemma | con palabras compartidas | -68.6 [-76.4; -60.2] | -63.3 [-71.2; -55.0] | -46.0 [-54.0; -37.9] |
| referencia-qwen | total | -35.2 [-42.1; -28.3] | -39.9 [-46.6; -33.3] | -37.2 [-43.5; -31.0] |
| referencia-qwen | sin palabras compartidas | -5.9 [-10.7; -1.3] | -17.2 [-24.8; -10.0] | -24.4 [-32.8; -16.5] |
| referencia-qwen | con palabras compartidas | -72.9 [-81.0; -64.5] | -69.0 [-76.2; -61.4] | -53.6 [-61.7; -45.2] |
| pieza-gemma-suma | total | +0.6 [-2.8; +4.1] | +3.5 [+0.2; +7.2] | +3.2 [+0.3; +6.4] |
| pieza-gemma-suma | sin palabras compartidas | +4.3 [+0.6; +8.3] | +5.9 [+0.2; +11.9] | +5.4 [+0.4; +10.6] |
| pieza-gemma-suma | con palabras compartidas | -4.0 [-9.5; +1.4] | +0.5 [-1.7; +3.1] | +0.5 [-1.0; +2.1] |
| referencia-qwen-suma | total | -1.4 [-4.2; +1.5] | -2.3 [-5.5; +0.8] | -1.9 [-5.0; +1.1] |
| referencia-qwen-suma | sin palabras compartidas | +2.2 [-1.1; +5.7] | -2.8 [-8.0; +2.2] | -2.6 [-8.0; +2.6] |
| referencia-qwen-suma | con palabras compartidas | -6.0 [-10.7; -1.4] | -1.7 [-5.0; +1.7] | -1.0 [-2.6; +0.2] |

Entre las 3 primeras, por semilla (total / sin / con):

| Selector | Semilla 0 | Semilla 1 | Semilla 2 |
|---|---|---|---|
| pieza-gemma | 21.6 / 16.1 / 28.6 | 24.1 / 17.8 / 32.1 | 24.4 / 18.3 / 32.1 |
| referencia-qwen | 16.9 / 10.6 / 25.0 | 15.9 / 7.8 / 26.4 | 16.2 / 10.0 / 24.3 |
| pieza-gemma-suma | 59.7 / 32.2 / 95.0 | 60.6 / 34.4 / 94.3 | 59.1 / 31.1 / 95.0 |
| referencia-qwen-suma | 54.1 / 23.9 / 92.9 | 54.4 / 25.6 / 91.4 | 53.4 / 22.2 / 93.6 |

## Elección, solo con la validación

Capa **c21**. Épocas elegidas (desde 0): c21-n500-s0: 14, c21-n500-s1: 10, c21-n500-s2: 6, qwen-n500-s0: 14, qwen-n500-s1: 7, qwen-n500-s2: 28.

| Capa | Entre 3 | Promedio de 1/puesto |
|---|---|---|
| c12 | 103 de 600 (17.2 %) | 0.177 |
| c15 | 75 de 600 (12.5 %) | 0.141 |
| c18 | 113 de 600 (18.8 %) | 0.198 |
| c21 | 121 de 600 (20.2 %) | 0.202 |

## Curva, en la validación

No se compara con el diagnóstico ni con los listones: las notas ajenas de la validación son más fáciles de descartar.

| Base | Preguntas | Entre 3 | 1/puesto | Con la suma, entre 3 | Entre 3 en entrenamiento | Épocas |
|---|---|---|---|---|---|---|
| c21 | 125 | 11.7 % [8.3; 15.2] | 0.118 | 30.7 % [24.8; 36.7] | 92.1 % | 8, 8, 6 |
| c21 | 250 | 14.7 % [11.2; 18.3] | 0.148 | 33.3 % [27.2; 39.8] | 88.9 % | 7, 22, 4 |
| c21 | 500 | 20.2 % [15.8; 24.8] | 0.202 | 36.8 % [30.5; 43.3] | 99.9 % | 14, 10, 6 |
| qwen | 125 | 6.3 % [4.2; 8.8] | 0.076 | 23.7 % [18.3; 29.3] | 49.9 % | 13, 13, 6 |
| qwen | 250 | 13.2 % [9.5; 17.2] | 0.139 | 29.3 % [23.2; 35.8] | 76.5 % | 8, 20, 10 |
| qwen | 500 | 15.3 % [11.2; 19.8] | 0.155 | 31.7 % [25.3; 38.3] | 99.7 % | 14, 7, 28 |

- c21, 500 menos 250, entre las 3 primeras: +5.5 [+1.0; +10.0].
- qwen, 500 menos 250, entre las 3 primeras: +2.2 [-2.5; +7.0].

## Descartes del juez, por pregunta

| Preguntas | Descartadas: mediana | p90 | Actúa el tope de 10 en | Llegaban, sin tope: mediana | p90 |
|---|---|---|---|---|---|
| 125 | 10 | 10 | 79 | 14 | 36 |
| 250 | 10 | 10 | 182 | 17 | 40 |
| 500 | 10 | 10 | 378 | 22 | 44 |
