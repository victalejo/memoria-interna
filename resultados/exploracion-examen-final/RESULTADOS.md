# Examen final: los 160 pares, una sola vez

Sistema final: D-final-s0, sin palabras, sus 2 primeras notas, en memoria E0.

## Validez

| Condición | Valor | |
|---|---|---|
| B llega al 70 % de los pares | 90.6 % | pasa |
| M-sin da 15 % o menos | 8.1 % | pasa |
| E0-1-justo elige lo mismo que B en el 99 % o más | 100.0 % | pasa |

El examen vale.

## Corridas: 160 pares, dos personas espejo

| Corrida | Pares con las dos mitades correctas | Acierto por pregunta | Referencia, A100 (pares) |
|---|---|---|---|
| B: nota exacta en el prompt | 90.6 % [86.2; 95.0] (145) | 95.0 % [92.5; 97.2] | 90.6 % |
| C: bge-base y prompt, congelado | 47.5 % [40.0; 55.0] (76) | 71.6 % [67.2; 75.9] | 47.5 % |
| E: memoria interna, congelada | 15.0 % [9.4; 20.6] (24) | 39.1 % [33.8; 44.4] | 15.0 % |
| M: D y memoria E0, sistema final | 62.5 % [55.0; 70.0] (100) | 80.3 % [76.2; 84.4] | – |
| P: D y prompt | 58.1 % [50.6; 65.6] (93) | 78.4 % [74.4; 82.5] | – |
| Q: qwen3-embedding y prompt | 50.0 % [42.5; 57.5] (80) | 71.2 % [66.2; 75.9] | – |
| M-sin: M sin la nota exacta | 8.1 % [4.4; 12.5] (13) | 32.8 % [28.1; 37.8] | – |
| E0-1-justo: nota exacta en memoria | 90.6 % [86.2; 95.0] (145) | 95.0 % [92.5; 97.2] | – |

## Lecturas declaradas

«Gana»: 10 puntos o más con el intervalo por encima de 0; «pierde», lo contrario. **Son cuatro comparaciones, sin corregir.**

| Comparación | Pares, en puntos | Acierto por pregunta | Resultado de M |
|---|---|---|---|
| M − C. Principal. ¿El sistema nuevo supera al buscador original con prompt? | +15.0 [+5.6; +24.4] | +8.8 [+3.4; +14.1] | **gana** |
| M − Q. ¿Supera a un buscador moderno sin entrenar? | +12.5 [+2.5; +22.5] | +9.1 [+3.4; +15.0] | **gana** |
| M − E. ¿Cuánto mejoró la memoria interna? | +47.5 [+37.5; +56.9] | +41.2 [+34.7; +48.1] | **gana** |
| M − P. ¿Memoria o prompt, con las mismas notas? | +4.4 [-1.9; +10.6] | +1.9 [-1.6; +5.3] | **sin diferencia demostrada** |

## Descriptivo: la nota exacta

| Selector | Pares | Puesto 1: preguntas / pares | Entre 2: preguntas / pares |
|---|---|---|---|
| D-final-s0 | todos (160) | 80.9 % / 68.8 % | 91.2 % / 85.0 % |
| D-final-s0 | con palabras compartidas (148) | 80.7 % / 68.9 % | 91.2 % / 85.1 % |
| D-final-s0 | sin palabras compartidas (12) | 83.3 % / 66.7 % | 91.7 % / 83.3 % |
| qwen3-embedding | todos (160) | 73.8 % / 62.5 % | 80.9 % / 70.6 % |
| qwen3-embedding | con palabras compartidas (148) | 77.7 % / 65.5 % | 84.1 % / 73.6 % |
| qwen3-embedding | sin palabras compartidas (12) | 25.0 % / 25.0 % | 41.7 % / 33.3 % |

| Corrida | Pares | Acierto por pregunta con la exacta entre las 2 | Sin ella |
|---|---|---|---|
| M | todos | 84.9 % (n = 292) | 32.1 % (n = 28) |
| M | con palabras compartidas | 84.8 % (n = 270) | 30.8 % (n = 26) |
| M | sin palabras compartidas | 86.4 % (n = 22) | 50.0 % (n = 2) |
| P | todos | 82.2 % (n = 292) | 39.3 % (n = 28) |
| P | con palabras compartidas | 82.6 % (n = 270) | 38.5 % (n = 26) |
| P | sin palabras compartidas | 77.3 % (n = 22) | 50.0 % (n = 2) |
| Q | todos | 81.1 % (n = 259) | 29.5 % (n = 61) |
| Q | con palabras compartidas | 80.7 % (n = 249) | 27.7 % (n = 47) |
| Q | sin palabras compartidas | 90.0 % (n = 10) | 35.7 % (n = 14) |

## Límites

- Es la segunda vez que se usan estos pares: ya se corrieron con C y E.
- Las preguntas y las notas las escribió Claude.
- La mayoría de las notas comparte palabras con su pregunta: en 148 de los 160 pares, al menos una de las dos.
- Los números de la A100 son solo referencia: las comparaciones son todas de esta corrida.
