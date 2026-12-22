# Selector de notas, paso 2, parte A: expansión al guardar

Gemma escribe 12 preguntas por nota al guardarla. Puntaje de una nota: el mayor coseno entre la pregunta y {la nota, sus 12 preguntas}. Nada se entrenó. Pares de desarrollo: sirven para elegir, no para confirmar.

**Aviso:** ya son 28 variantes sobre las mismas preguntas, así que el mejor número sale algo optimista. Con preguntas nuevas cabe esperar menos.

Control: sin expansión, puestos distintos de los del paso 1 en 0 de 320 preguntas (bge-base) y 0 de 320 preguntas (qwen3-embedding).

Preguntas generadas: 4283 para 360 notas; 16 notas con menos de 12 (la que menos, 5).

## Lecturas declaradas

- **«Basta»** (entre las 3 primeras: ≥ 85 % del total y ≥ 75 % sin palabras compartidas): **no**, no llega ninguna.
- **La marca, contando el paso 1:** qwen3-embedding, con 56.2 % [49.4; 63.1] entre las 3 primeras del total y 26.7 % [19.4; 34.4] sin palabras compartidas.

## Las 320 preguntas

| Selector | Preguntas | Puesto 1 | Entre 3 | Entre 10 |
|---|---|---|---|---|
| qwen3-embedding | 320 | 43.4 % [36.6; 50.6] | 56.2 % [49.4; 63.1] | 69.7 % [63.4; 75.9] |
| qwen3-embedding-expansion | 320 | 30.9 % [25.0; 37.2] | 44.4 % [37.8; 51.2] | 57.2 % [50.9; 63.7] |
| bge-base | 320 | 34.1 % [27.5; 40.9] | 46.9 % [40.0; 53.8] | 59.7 % [52.8; 66.2] |
| bge-base-expansion | 320 | 23.8 % [18.4; 29.1] | 34.4 % [28.4; 40.6] | 49.1 % [42.8; 55.3] |

Según si alguna nota del par comparte palabras de contenido con la pregunta:

| Selector | Sin (90 pares): puesto 1 | entre 3 | entre 10 | Con (70 pares): puesto 1 | entre 3 | entre 10 |
|---|---|---|---|---|---|---|
| qwen3-embedding | 10.0 % [6.1; 14.4] | 26.7 % [19.4; 34.4] | 47.8 % [39.4; 56.1] | 86.4 % [79.3; 92.9] | 94.3 % [90.0; 97.9] | 97.9 % [94.3; 100.0] |
| qwen3-embedding-expansion | 11.1 % [6.1; 16.7] | 19.4 % [13.3; 26.1] | 36.7 % [29.4; 43.9] | 56.4 % [47.1; 65.7] | 76.4 % [67.1; 85.0] | 83.6 % [75.7; 90.7] |
| bge-base | 6.7 % [3.3; 10.6] | 17.8 % [11.7; 24.4] | 34.4 % [26.7; 42.8] | 69.3 % [60.0; 78.6] | 84.3 % [77.1; 90.7] | 92.1 % [86.4; 97.1] |
| bge-base-expansion | 8.3 % [4.4; 12.8] | 16.7 % [11.1; 22.8] | 34.4 % [27.2; 41.7] | 43.6 % [35.0; 52.9] | 57.1 % [47.9; 66.4] | 67.9 % [58.6; 76.4] |

Con expansión menos sin ella, en puntos:

| Variante | Grupo | Puesto 1 | Entre 3 | Entre 10 |
|---|---|---|---|---|
| qwen3-embedding-expansion | total | -12.5 [-18.1; -6.9] | -11.9 [-17.5; -6.6] | -12.5 [-17.8; -7.5] |
| qwen3-embedding-expansion | sin palabras compartidas | +1.1 [-3.9; +6.1] | -7.2 [-14.4; +0.0] | -11.1 [-18.3; -3.9] |
| qwen3-embedding-expansion | con palabras compartidas | -30.0 [-39.3; -20.7] | -17.9 [-26.4; -10.0] | -14.3 [-21.4; -7.9] |
| bge-base-expansion | total | -10.3 [-15.9; -4.7] | -12.5 [-18.8; -6.2] | -10.6 [-17.2; -3.8] |
| bge-base-expansion | sin palabras compartidas | +1.7 [-3.9; +7.2] | -1.1 [-9.4; +6.7] | +0.0 [-9.4; +9.4] |
| bge-base-expansion | con palabras compartidas | -25.7 [-35.7; -15.7] | -27.1 [-36.4; -17.9] | -24.3 [-32.9; -15.7] |

## Solo los 123 pares en que B acertó

| Selector | Preguntas | Puesto 1 | Entre 3 | Entre 10 |
|---|---|---|---|---|
| qwen3-embedding | 246 | 41.1 % [32.9; 49.2] | 54.5 % [46.3; 62.6] | 67.9 % [60.6; 74.8] |
| qwen3-embedding-expansion | 246 | 29.3 % [22.8; 36.2] | 42.3 % [34.6; 50.0] | 55.7 % [48.4; 63.0] |
| bge-base | 246 | 30.5 % [23.2; 38.2] | 44.3 % [36.2; 52.4] | 57.3 % [49.6; 65.0] |
| bge-base-expansion | 246 | 22.4 % [16.3; 28.9] | 34.1 % [27.2; 41.5] | 47.6 % [40.2; 54.5] |

Según si alguna nota del par comparte palabras de contenido con la pregunta:

| Selector | Sin (72 pares): puesto 1 | entre 3 | entre 10 | Con (51 pares): puesto 1 | entre 3 | entre 10 |
|---|---|---|---|---|---|---|
| qwen3-embedding | 9.7 % [5.6; 14.6] | 25.7 % [17.4; 34.0] | 47.2 % [38.2; 56.2] | 85.3 % [76.5; 93.1] | 95.1 % [90.2; 99.0] | 97.1 % [92.2; 100.0] |
| qwen3-embedding-expansion | 9.7 % [4.9; 15.3] | 18.8 % [11.8; 25.7] | 36.8 % [28.5; 45.1] | 56.9 % [46.1; 67.6] | 75.5 % [64.7; 85.3] | 82.4 % [72.5; 91.2] |
| bge-base | 5.6 % [2.1; 9.7] | 16.7 % [10.4; 23.6] | 34.0 % [25.0; 43.1] | 65.7 % [53.9; 76.5] | 83.3 % [74.5; 91.2] | 90.2 % [83.3; 96.1] |
| bge-base-expansion | 6.2 % [2.8; 10.4] | 16.0 % [9.7; 22.9] | 33.3 % [25.0; 41.7] | 45.1 % [34.3; 55.9] | 59.8 % [49.0; 70.6] | 67.6 % [56.9; 77.5] |

Con expansión menos sin ella, en puntos:

| Variante | Grupo | Puesto 1 | Entre 3 | Entre 10 |
|---|---|---|---|---|
| qwen3-embedding-expansion | total | -11.8 [-18.3; -5.7] | -12.2 [-18.7; -6.1] | -12.2 [-18.3; -6.1] |
| qwen3-embedding-expansion | sin palabras compartidas | +0.0 [-5.6; +5.6] | -6.9 [-14.6; +0.7] | -10.4 [-18.8; -2.1] |
| qwen3-embedding-expansion | con palabras compartidas | -28.4 [-39.2; -17.6] | -19.6 [-30.4; -9.8] | -14.7 [-23.5; -6.9] |
| bge-base-expansion | total | -8.1 [-14.2; -2.0] | -10.2 [-17.1; -3.3] | -9.8 [-17.5; -2.0] |
| bge-base-expansion | sin palabras compartidas | +0.7 [-4.2; +5.6] | -0.7 [-9.0; +8.3] | -0.7 [-11.1; +9.7] |
| bge-base-expansion | con palabras compartidas | -20.6 [-32.4; -8.8] | -23.5 [-34.3; -12.7] | -22.5 [-32.4; -12.7] |

## Tiempos en NVIDIA L4

Mediana de una en una. No son comparables con los del paso 1, que se midieron en el Mac; bge-base va en CPU. Una nota nueva no obliga a recalcular las anteriores.

| Variante | Por pregunta, con 200 notas | Por nota nueva | De eso, generar | De eso, codificar |
|---|---|---|---|---|
| qwen3-embedding-expansion | 43.4 ms | 9.8 s | 9.7 s | 100.4 ms |
| bge-base-expansion | 26.0 ms | 9.9 s | 9.7 s | 141.9 ms |
