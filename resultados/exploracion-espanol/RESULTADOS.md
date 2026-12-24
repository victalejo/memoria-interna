# El sistema final en español

D-final-s0, sus 2 primeras notas y memoria E0, sin cambios. Solo cambian los textos de notas, preguntas y opciones; la plantilla sigue en inglés.

## Controles

| Condición | Valor | |
|---|---|---|
| E0-1-justo elige lo mismo que B en el 99 % o más | 100.0 % | pasa |
| M-sin da 15 % o menos de los pares | 3.3 % | pasa |

## Lecturas declaradas

| Lectura | Valor | |
|---|---|---|
| Gemma lee español | B: 69.9 % de los pares | **no** |
| El selector aguanta | D, entre 2: -22.2 [-28.8; -15.9] puntos contra el inglés | **no** |
| Sigue ganando a qwen | D − qwen, entre 2: +0.3 [-6.6; +7.2] puntos | **no** |

## Respuesta: 123 pares

| Corrida | Pares | Pares, español | Pares, inglés | Diferencia | Preguntas, español | Preguntas, inglés | Diferencia |
|---|---|---|---|---|---|---|---|
| B: nota exacta en el prompt | todos (123) | 69.9 % [61.8; 78.0] | 91.1 % | -21.1 [-29.3; -13.0] | 83.7 % [79.3; 88.2] | 95.5 % | -11.8 [-16.7; -6.9] |
| B: nota exacta en el prompt | con palabras compartidas (51) | 76.5 % [64.7; 88.2] | 96.1 % | -19.6 [-31.4; -7.8] | 86.3 % [78.4; 93.1] | 98.0 % | -11.8 [-19.6; -4.9] |
| B: nota exacta en el prompt | sin palabras compartidas (72) | 65.3 % [54.2; 76.4] | 87.5 % | -22.2 [-33.3; -11.1] | 81.9 % [76.4; 87.5] | 93.8 % | -11.8 [-18.1; -5.6] |
| M: D y memoria E0, sistema final | todos (123) | 29.3 % [21.1; 37.4] | 49.6 % | -20.3 [-30.1; -10.6] | 54.5 % [48.4; 60.6] | 68.3 % | -13.8 [-21.1; -6.5] |
| M: D y memoria E0, sistema final | con palabras compartidas (51) | 43.1 % [29.4; 56.9] | 70.6 % | -27.5 [-43.1; -13.7] | 66.7 % [57.8; 75.5] | 83.3 % | -16.7 [-27.5; -6.9] |
| M: D y memoria E0, sistema final | sin palabras compartidas (72) | 19.4 % [11.1; 29.2] | 34.7 % | -15.3 [-27.8; -2.8] | 45.8 % [38.2; 53.5] | 57.6 % | -11.8 [-22.2; -1.4] |
| P: D y prompt | todos (123) | 28.5 % [20.3; 36.6] | 42.3 % | -13.8 [-23.6; -3.3] | 53.3 % [47.2; 59.3] | 66.3 % | -13.0 [-20.3; -5.7] |
| P: D y prompt | con palabras compartidas (51) | 43.1 % [29.4; 56.9] | 60.8 % | -17.6 [-35.3; +0.0] | 65.7 % [55.9; 74.5] | 78.4 % | -12.7 [-23.5; -2.0] |
| P: D y prompt | sin palabras compartidas (72) | 18.1 % [9.7; 27.8] | 29.2 % | -11.1 [-23.6; +1.4] | 44.4 % [36.8; 52.1] | 57.6 % | -13.2 [-22.9; -2.8] |
| Q: qwen3-embedding y prompt | todos (123) | 27.6 % [20.3; 35.8] | 39.0 % | -11.4 [-21.1; -1.6] | 50.4 % [43.9; 56.9] | 61.4 % | -11.0 [-18.3; -3.3] |
| Q: qwen3-embedding y prompt | con palabras compartidas (51) | 47.1 % [33.3; 60.8] | 66.7 % | -19.6 [-37.3; -2.0] | 65.7 % [55.9; 75.5] | 83.3 % | -17.6 [-28.4; -6.9] |
| Q: qwen3-embedding y prompt | sin palabras compartidas (72) | 13.9 % [6.9; 22.2] | 19.4 % | -5.6 [-16.7; +5.6] | 39.6 % [31.9; 47.2] | 45.8 % | -6.2 [-16.7; +4.2] |
| M-sin: M sin la nota exacta | todos (123) | 3.3 % [0.8; 6.5] | 4.1 % | -0.8 [-4.9; +3.3] | 31.7 % [26.8; 36.6] | 28.0 % | +3.7 [-2.4; +9.8] |
| M-sin: M sin la nota exacta | con palabras compartidas (51) | 3.9 % [0.0; 9.8] | 0.0 % | +3.9 [+0.0; +9.8] | 31.4 % [23.5; 39.2] | 26.5 % | +4.9 [-3.9; +12.7] |
| M-sin: M sin la nota exacta | sin palabras compartidas (72) | 2.8 % [0.0; 6.9] | 6.9 % | -4.2 [-11.1; +1.4] | 31.9 % [25.7; 38.2] | 29.2 % | +2.8 [-6.2; +11.8] |
| E0-1-justo: nota exacta en memoria | todos (123) | 69.9 % [61.8; 78.0] | 91.1 % | -21.1 [-29.3; -13.0] | 83.7 % [79.3; 88.2] | 95.5 % | -11.8 [-16.7; -6.9] |
| E0-1-justo: nota exacta en memoria | con palabras compartidas (51) | 76.5 % [64.7; 88.2] | 96.1 % | -19.6 [-31.4; -7.8] | 86.3 % [78.4; 93.1] | 98.0 % | -11.8 [-19.6; -4.9] |
| E0-1-justo: nota exacta en memoria | sin palabras compartidas (72) | 65.3 % [54.2; 76.4] | 87.5 % | -22.2 [-33.3; -11.1] | 81.9 % [76.4; 87.5] | 93.8 % | -11.8 [-18.1; -5.6] |

## Selección: la nota exacta, 160 pares

| Selector | Pares | Entre | Pares, español | Pares, inglés | Diferencia | Preguntas, español | Preguntas, inglés | Diferencia |
|---|---|---|---|---|---|---|---|---|
| D-final-s0 | todos (160) | 1 | 20.0 % [13.8; 26.2] | 36.9 % | -16.9 [-23.8; -10.0] | 34.4 % [28.4; 40.3] | 52.5 % | -18.1 [-23.8; -12.5] |
| D-final-s0 | todos (160) | 2 | 30.0 % [23.1; 36.9] | 53.8 % | -23.8 [-31.9; -16.2] | 44.1 % [37.5; 50.6] | 66.2 % | -22.2 [-28.8; -15.9] |
| D-final-s0 | todos (160) | 3 | 35.0 % [27.5; 42.5] | 61.9 % | -26.9 [-35.0; -18.8] | 47.8 % [41.2; 54.4] | 74.4 % | -26.6 [-33.1; -20.0] |
| D-final-s0 | todos (160) | 10 | 52.5 % [45.0; 60.0] | 78.8 % | -26.2 [-33.8; -18.8] | 65.9 % [59.7; 72.2] | 87.5 % | -21.6 [-27.5; -15.9] |
| D-final-s0 | con palabras compartidas (70) | 1 | 40.0 % [28.6; 51.4] | 67.1 % | -27.1 [-40.0; -14.3] | 57.1 % [47.9; 66.4] | 77.9 % | -20.7 [-30.0; -11.4] |
| D-final-s0 | con palabras compartidas (70) | 2 | 51.4 % [40.0; 62.9] | 85.7 % | -34.3 [-45.7; -22.9] | 65.7 % [56.4; 75.0] | 89.3 % | -23.6 [-32.9; -15.0] |
| D-final-s0 | con palabras compartidas (70) | 3 | 57.1 % [45.7; 68.6] | 90.0 % | -32.9 [-44.3; -21.4] | 69.3 % [60.0; 78.6] | 93.6 % | -24.3 [-32.9; -16.4] |
| D-final-s0 | con palabras compartidas (70) | 10 | 72.9 % [62.9; 82.9] | 97.1 % | -24.3 [-34.3; -14.3] | 82.1 % [74.3; 89.3] | 98.6 % | -16.4 [-24.3; -9.3] |
| D-final-s0 | sin palabras compartidas (90) | 1 | 4.4 % [1.1; 8.9] | 13.3 % | -8.9 [-15.6; -2.2] | 16.7 % [11.1; 22.8] | 32.8 % | -16.1 [-23.3; -8.9] |
| D-final-s0 | sin palabras compartidas (90) | 2 | 13.3 % [6.7; 21.1] | 28.9 % | -15.6 [-25.6; -4.4] | 27.2 % [20.0; 35.0] | 48.3 % | -21.1 [-30.0; -12.2] |
| D-final-s0 | sin palabras compartidas (90) | 3 | 17.8 % [10.0; 25.6] | 40.0 % | -22.2 [-33.3; -11.1] | 31.1 % [23.3; 38.9] | 59.4 % | -28.3 [-37.8; -18.9] |
| D-final-s0 | sin palabras compartidas (90) | 10 | 36.7 % [26.7; 46.7] | 64.4 % | -27.8 [-38.9; -16.7] | 53.3 % [45.0; 61.7] | 78.9 % | -25.6 [-33.9; -17.2] |
| qwen3-embedding | todos (160) | 1 | 28.7 % [21.9; 35.6] | 35.0 % | -6.2 [-11.9; -1.2] | 35.9 % [29.1; 42.8] | 43.4 % | -7.5 [-11.9; -3.1] |
| qwen3-embedding | todos (160) | 2 | 35.0 % [27.5; 42.5] | 41.2 % | -6.2 [-11.9; -0.6] | 43.8 % [36.9; 50.9] | 51.6 % | -7.8 [-12.2; -3.8] |
| qwen3-embedding | todos (160) | 3 | 38.8 % [31.2; 46.2] | 46.9 % | -8.1 [-14.4; -2.5] | 48.1 % [40.9; 55.3] | 56.2 % | -8.1 [-12.5; -4.1] |
| qwen3-embedding | todos (160) | 10 | 50.0 % [42.5; 57.5] | 60.0 % | -10.0 [-15.6; -5.0] | 60.3 % [53.4; 66.9] | 69.7 % | -9.4 [-14.1; -5.0] |
| qwen3-embedding | con palabras compartidas (70) | 1 | 64.3 % [52.9; 75.7] | 80.0 % | -15.7 [-27.1; -4.3] | 75.0 % [66.4; 83.6] | 85.7 % | -10.7 [-18.6; -2.9] |
| qwen3-embedding | con palabras compartidas (70) | 2 | 75.7 % [65.7; 85.7] | 84.3 % | -8.6 [-18.6; +1.4] | 85.0 % [77.9; 91.4] | 90.0 % | -5.0 [-11.4; +0.7] |
| qwen3-embedding | con palabras compartidas (70) | 3 | 82.9 % [74.3; 91.4] | 88.6 % | -5.7 [-15.7; +4.3] | 89.3 % [82.9; 95.0] | 92.9 % | -3.6 [-9.3; +1.4] |
| qwen3-embedding | con palabras compartidas (70) | 10 | 91.4 % [84.3; 97.1] | 95.7 % | -4.3 [-10.0; +0.0] | 94.3 % [89.3; 98.6] | 97.1 % | -2.9 [-5.7; -0.7] |
| qwen3-embedding | sin palabras compartidas (90) | 1 | 1.1 % [0.0; 3.3] | 0.0 % | +1.1 [+0.0; +3.3] | 5.6 % [2.2; 9.4] | 10.6 % | -5.0 [-10.0; +0.0] |
| qwen3-embedding | sin palabras compartidas (90) | 2 | 3.3 % [0.0; 7.8] | 7.8 % | -4.4 [-10.0; +1.1] | 11.7 % [6.7; 17.2] | 21.7 % | -10.0 [-15.6; -4.4] |
| qwen3-embedding | sin palabras compartidas (90) | 3 | 4.4 % [1.1; 8.9] | 14.4 % | -10.0 [-17.8; -3.3] | 16.1 % [10.6; 22.2] | 27.8 % | -11.7 [-18.3; -5.0] |
| qwen3-embedding | sin palabras compartidas (90) | 10 | 17.8 % [10.0; 25.6] | 32.2 % | -14.4 [-23.3; -6.7] | 33.9 % [26.1; 41.7] | 48.3 % | -14.4 [-22.2; -6.7] |

## D contra qwen3-embedding, en español

| Pares | Entre | Preguntas | Pares |
|---|---|---|---|
| todos (160) | 1 | -1.6 [-7.8; +4.7] | -8.8 [-16.2; -1.2] |
| todos (160) | 2 | +0.3 [-6.6; +7.2] | -5.0 [-12.5; +2.5] |
| todos (160) | 3 | -0.3 [-7.2; +6.6] | -3.8 [-11.9; +4.4] |
| todos (160) | 10 | +5.6 [-1.6; +12.8] | +2.5 [-5.6; +10.6] |
| con palabras compartidas (70) | 1 | -17.9 [-27.9; -7.1] | -24.3 [-38.6; -10.0] |
| con palabras compartidas (70) | 2 | -19.3 [-27.9; -10.7] | -24.3 [-37.1; -11.4] |
| con palabras compartidas (70) | 3 | -20.0 [-28.6; -11.4] | -25.7 [-38.6; -12.9] |
| con palabras compartidas (70) | 10 | -12.1 [-19.3; -5.7] | -18.6 [-28.6; -8.6] |
| sin palabras compartidas (90) | 1 | +11.1 [+5.0; +17.8] | +3.3 [-1.1; +7.8] |
| sin palabras compartidas (90) | 2 | +15.6 [+6.7; +24.4] | +10.0 [+3.3; +17.8] |
| sin palabras compartidas (90) | 3 | +15.0 [+6.1; +24.4] | +13.3 [+4.4; +22.2] |
| sin palabras compartidas (90) | 10 | +19.4 [+8.3; +30.0] | +18.9 [+7.8; +30.0] |

Diferencias en puntos, pareadas; 10.000 remuestreos por pares, semilla 0. Las palabras compartidas se cuentan en español, y el inglés de cada grupo es el de esos mismos pares.

## Límites

- Los 123 pares se eligieron porque B los acertaba en inglés: que B baje algo en español es esperable, aunque con este segundo orden de opciones el inglés tampoco llega al 100 %.
- La traducción la hizo Claude, igual que los textos en inglés; está por revisar a ciegas.
- La plantilla del prompt y la instrucción de qwen3-embedding siguen en inglés.
- Son los pares del diagnóstico, ya usados muchas veces en inglés.
