# Selector de notas, paso 3: validación cruzada por tema

600 preguntas en 5 partes por tema, cada una medida con modelos que no vieron sus temas: 1.200 medidas por selector y semilla. Las preguntas y las notas las escribió Claude: un buen resultado no demuestra que funcione con notas de personas reales.

## Lecturas declaradas (entre las 3 primeras)

- **«Mejora»** sobre qwen3-embedding sin entrenar, en cuatro comparaciones: A, **sí**; B, **sí**; C, **sí**; cascada, **sí**.
- **Mejor brazo entrenado:** C.
- **«Vale la pena seguir entrenando»** (el mejor brazo mejora y suma 10 puntos o más): **sí**.
- **«No rompe lo literal»** en el diagnóstico: **sí**.

## Total: 600 preguntas

| Selector | Puesto 1 | Entre 3 | Entre 10 | Contra la marca, entre 1 | entre 3 | entre 10 |
|---|---|---|---|---|---|---|
| qwen3-embedding | 8.8 % [7.1; 10.4] | 18.8 % [16.4; 21.1] | 41.5 % [38.5; 44.4] | – | – | – |
| C sin entrenar | 6.8 % [5.3; 8.4] | 18.1 % [15.9; 20.2] | 39.8 % [36.8; 42.7] | -1.9 [-3.8; +0.0] | -0.7 [-3.2; +1.8] | -1.8 [-5.1; +1.4] |
| A | 11.1 % [9.5; 12.8] | 24.2 % [21.8; 26.6] | 44.8 % [41.9; 47.7] | +2.4 [+0.9; +3.9] | +5.4 [+3.4; +7.6] | +3.3 [+0.7; +6.0] |
| B | 16.4 % [14.4; 18.5] | 33.1 % [30.5; 35.9] | 56.3 % [53.3; 59.2] | +7.6 [+5.6; +9.7] | +14.4 [+11.8; +17.1] | +14.8 [+11.8; +17.8] |
| C | 24.3 % [21.9; 26.7] | 44.1 % [41.2; 46.9] | 70.1 % [67.5; 72.7] | +15.5 [+12.9; +18.2] | +25.4 [+22.3; +28.5] | +28.6 [+25.2; +31.9] |
| cascada | 14.2 % [12.2; 16.3] | 28.8 % [26.2; 31.4] | 41.5 % [38.5; 44.4] | +5.5 [+3.8; +7.2] | +10.1 [+8.1; +12.2] | +0.0 [+0.0; +0.0] |
| cascada-mejor-brazo | 26.6 % [24.1; 29.1] | 46.8 % [44.0; 49.6] | 70.1 % [67.5; 72.7] | +17.9 [+15.3; +20.4] | +28.1 [+25.0; +31.2] | +28.6 [+25.2; +31.9] |

## Sin palabras compartidas: 576 preguntas

| Selector | Puesto 1 | Entre 3 | Entre 10 | Contra la marca, entre 1 | entre 3 | entre 10 |
|---|---|---|---|---|---|---|
| qwen3-embedding | 8.3 % [6.7; 10.0] | 18.1 % [15.8; 20.4] | 41.1 % [38.0; 44.2] | – | – | – |
| C sin entrenar | 6.5 % [5.0; 8.1] | 17.5 % [15.4; 19.9] | 39.0 % [36.1; 41.9] | -1.8 [-3.7; +0.1] | -0.5 [-3.1; +2.1] | -2.1 [-5.4; +1.2] |
| A | 10.6 % [9.0; 12.3] | 23.6 % [21.3; 26.1] | 44.1 % [41.2; 47.0] | +2.3 [+0.8; +3.8] | +5.6 [+3.4; +7.8] | +3.1 [+0.3; +5.8] |
| B | 16.4 % [14.3; 18.6] | 32.9 % [30.1; 35.8] | 56.0 % [53.0; 59.0] | +8.1 [+6.0; +10.2] | +14.9 [+12.2; +17.6] | +14.9 [+11.8; +18.0] |
| C | 24.2 % [21.7; 26.6] | 43.8 % [40.9; 46.6] | 70.1 % [67.4; 72.7] | +15.8 [+13.2; +18.5] | +25.7 [+22.5; +28.8] | +29.0 [+25.6; +32.4] |
| cascada | 13.9 % [11.9; 16.0] | 28.5 % [25.7; 31.2] | 41.1 % [38.0; 44.2] | +5.6 [+3.8; +7.3] | +10.4 [+8.3; +12.6] | +0.0 [+0.0; +0.0] |
| cascada-mejor-brazo | 26.6 % [24.1; 29.2] | 46.6 % [43.8; 49.6] | 70.1 % [67.4; 72.7] | +18.2 [+15.6; +20.9] | +28.6 [+25.4; +31.7] | +29.0 [+25.6; +32.4] |

`cascada-mejor-brazo` es descriptiva: la misma cascada sobre el brazo C. `C sin entrenar` son los vectores de C en la época 0.

## Por parte: puesto 1 / entre 3 / entre 10, en %

| Selector | Parte 0 | Parte 1 | Parte 2 | Parte 3 | Parte 4 |
|---|---|---|---|---|---|
| qwen3-embedding | 6.7 / 19.6 / 42.9 | 11.2 / 18.3 / 43.3 | 7.1 / 15.0 / 36.2 | 9.6 / 24.2 / 45.8 | 9.2 / 16.7 / 39.2 |
| C sin entrenar | 6.2 / 14.6 / 32.5 | 5.0 / 20.4 / 40.0 | 7.9 / 16.7 / 40.0 | 6.2 / 18.8 / 45.0 | 8.8 / 20.0 / 41.2 |
| A | 9.2 / 22.1 / 42.2 | 15.1 / 27.4 / 49.2 | 10.6 / 20.7 / 36.9 | 11.4 / 28.2 / 50.6 | 9.4 / 22.6 / 45.3 |
| B | 16.4 / 33.1 / 56.5 | 20.6 / 38.2 / 60.7 | 12.4 / 28.2 / 51.9 | 15.3 / 35.0 / 59.2 | 17.4 / 31.2 / 53.1 |
| C | 26.4 / 46.4 / 72.4 | 22.9 / 43.1 / 68.6 | 22.4 / 42.4 / 66.4 | 29.7 / 47.6 / 74.0 | 20.0 / 41.1 / 69.2 |
| cascada | 12.5 / 27.5 / 42.9 | 14.6 / 30.8 / 43.3 | 13.3 / 25.0 / 36.2 | 17.9 / 35.4 / 45.8 | 12.9 / 25.4 / 39.2 |
| cascada-mejor-brazo | 30.0 / 48.9 / 72.4 | 25.1 / 43.8 / 68.6 | 28.6 / 46.1 / 66.4 | 28.1 / 51.0 / 74.0 | 21.4 / 44.3 / 69.2 |

## Por semilla: puesto 1 / entre 3 / entre 10, en %

| Selector | Grupo | Semilla 0 | Semilla 1 | Semilla 2 |
|---|---|---|---|---|
| A | total | 11.2 / 24.2 / 44.9 | 11.0 / 23.7 / 45.7 | 11.2 / 24.7 / 43.9 |
| A | sin palabras compartidas | 10.5 / 23.8 / 44.4 | 10.5 / 23.1 / 44.9 | 10.9 / 24.0 / 43.1 |
| B | total | 16.2 / 33.7 / 56.5 | 16.8 / 33.4 / 56.0 | 16.2 / 32.3 / 56.3 |
| B | sin palabras compartidas | 16.2 / 33.5 / 56.2 | 16.8 / 33.2 / 55.8 | 16.1 / 32.1 / 55.9 |
| C | total | 24.8 / 44.6 / 70.1 | 23.8 / 43.8 / 70.6 | 24.2 / 43.9 / 69.7 |
| C | sin palabras compartidas | 24.7 / 44.2 / 70.0 | 23.6 / 43.6 / 70.7 | 24.2 / 43.5 / 69.6 |
| cascada-mejor-brazo | total | 26.8 / 47.1 / 70.1 | 26.7 / 46.7 / 70.6 | 26.4 / 46.7 / 69.7 |
| cascada-mejor-brazo | sin palabras compartidas | 26.8 / 46.8 / 70.0 | 26.6 / 46.5 / 70.7 | 26.3 / 46.5 / 69.6 |

## Épocas elegidas, cada una con las otras cuatro partes

| Brazo | Parte 0 | Parte 1 | Parte 2 | Parte 3 | Parte 4 |
|---|---|---|---|---|---|
| A | 10 | 10 | 10 | 10 | 10 |
| B | 6 | 6 | 6 | 6 | 6 |
| C | 10 | 10 | 10 | 10 | 10 |

## Curva por época, promedio de partes y semillas: puesto 1 / entre 3 / entre 10, en %

En entrenamiento se busca entre las 960 notas de entrenamiento, no entre 200: las dos columnas no se comparan entre sí.

| Brazo | Época | Medida | Entrenamiento | Pérdida |
|---|---|---|---|---|
| A | 0 | 8.8 / 18.8 / 41.5 | 2.2 / 6.2 / 15.7 | – |
| A | 1 | 8.8 / 20.1 / 42.6 | 2.8 / 6.6 / 17.1 | 3.99 |
| A | 2 | 9.3 / 20.4 / 41.4 | 3.1 / 8.4 / 19.3 | 3.80 |
| A | 4 | 9.6 / 22.4 / 45.2 | 3.8 / 10.5 / 24.4 | 3.54 |
| A | 6 | 10.4 / 23.3 / 45.7 | 5.8 / 14.8 / 32.0 | 3.19 |
| A | 10 | 11.1 / 24.2 / 44.8 | 13.1 / 29.5 / 53.0 | 2.47 |
| A | 15 | 11.3 / 22.5 / 43.1 | 30.3 / 55.4 / 78.0 | 1.57 |
| B | 0 | 8.8 / 18.8 / 41.5 | 2.2 / 6.2 / 15.7 | – |
| B | 1 | 11.0 / 23.9 / 47.2 | 4.0 / 10.3 / 23.5 | 3.89 |
| B | 2 | 13.3 / 27.8 / 50.0 | 5.8 / 14.3 / 29.0 | 3.50 |
| B | 4 | 16.1 / 31.5 / 54.3 | 10.1 / 21.4 / 39.2 | 2.98 |
| B | 6 | 16.4 / 33.1 / 56.3 | 14.7 / 29.1 / 49.1 | 2.56 |
| B | 10 | 16.3 / 31.0 / 53.9 | 30.4 / 52.1 / 72.0 | 1.71 |
| B | 15 | 15.0 / 28.6 / 51.1 | 57.1 / 80.5 / 92.1 | 0.79 |
| C | 0 | 6.8 / 18.1 / 39.8 | 2.4 / 6.7 / 16.6 | – |
| C | 1 | 9.6 / 23.2 / 46.4 | 3.3 / 10.2 / 22.5 | 3.98 |
| C | 2 | 13.4 / 29.7 / 54.9 | 6.1 / 14.8 / 31.3 | 3.59 |
| C | 4 | 20.3 / 39.2 / 65.9 | 12.5 / 26.5 / 46.9 | 2.81 |
| C | 6 | 22.3 / 42.7 / 69.3 | 18.2 / 35.7 / 58.8 | 2.23 |
| C | 10 | 24.3 / 44.1 / 70.1 | 33.0 / 56.6 / 77.7 | 1.49 |
| C | 15 | 23.8 / 42.1 / 67.4 | 56.9 / 81.4 / 92.5 | 0.77 |

## Control de daño: el brazo C con las 600 preguntas, época 10, en los pares del diagnóstico

Desarrollo, medido una sola vez: no confirma nada.

| Selector | Grupo | Puesto 1 | Entre 3 | Entre 10 |
|---|---|---|---|---|
| qwen3-embedding | total (160 pares) | 43.4 % [36.6; 50.6] | 56.2 % [49.4; 63.1] | 69.7 % [63.4; 75.9] |
| qwen3-embedding | sin palabras compartidas (90 pares) | 10.0 % [6.1; 14.4] | 26.7 % [19.4; 34.4] | 47.8 % [39.4; 56.1] |
| qwen3-embedding | con palabras compartidas (70 pares) | 86.4 % [79.3; 92.9] | 94.3 % [90.0; 97.9] | 97.9 % [94.3; 100.0] |
| brazo | total (160 pares) | 47.5 % [41.5; 53.4] | 66.9 % [61.0; 72.7] | 82.8 % [78.1; 87.3] |
| brazo | sin palabras compartidas (90 pares) | 28.7 % [22.0; 35.4] | 48.5 % [40.9; 56.1] | 71.9 % [64.4; 78.7] |
| brazo | con palabras compartidas (70 pares) | 71.7 % [64.3; 78.8] | 90.5 % [84.5; 95.5] | 96.9 % [93.6; 99.3] |
| diferencia | total | +4.1 [-1.8; +10.1] | +10.6 [+5.2; +16.2] | +13.1 [+8.2; +18.2] |
| diferencia | sin palabras compartidas | +18.7 [+12.4; +25.0] | +21.9 [+14.1; +29.6] | +24.1 [+15.9; +32.2] |
| diferencia | con palabras compartidas | -14.8 [-24.0; -5.5] | -3.8 [-9.3; +1.4] | -1.0 [-3.6; +1.0] |

Entre las 3 primeras, por semilla (total / sin / con): 67.8 / 50.0 / 90.7; 67.5 / 47.8 / 92.9; 65.3 / 47.8 / 87.9.
