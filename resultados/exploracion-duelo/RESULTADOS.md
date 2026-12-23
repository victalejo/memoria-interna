# Duelo: las mismas notas en el prompt o en la memoria interna

123 pares de desarrollo: sirven para elegir configuración, no para confirmar. Azar: 6.25 % de los pares.

Controles: A, 100.0 % de 246 iguales (pasa); B, 100.0 % de 246 iguales (pasa); E0-1-justo, 100.0 % de 246 iguales (pasa); P-1 contra B, 100.0 % de 113 iguales (pasa); memorias, pasa.

| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |
|---|---|---|
| A | 0.0 % [0.0; 0.0] | 34.6 % [30.5; 38.6] |
| B | 91.1 % [85.4; 95.9] | 95.5 % [92.7; 98.0] |
| E0-1-justo | 91.1 % [85.4; 95.9] | 95.5 % [92.7; 98.0] |
| P-1 | 42.3 % [33.3; 51.2] | 65.0 % [58.9; 70.7] |
| E-1 | 42.3 % [33.3; 51.2] | 65.0 % [58.9; 70.7] |
| E0-1 | 43.1 % [34.1; 52.0] | 65.0 % [58.9; 71.1] |
| P-2 | 48.0 % [39.0; 56.9] | 68.7 % [62.6; 74.4] |
| E-2 | 47.2 % [38.2; 56.1] | 68.7 % [62.6; 74.4] |
| E0-2 | 50.4 % [41.5; 59.3] | 69.9 % [63.8; 75.6] |
| P-3 | 43.9 % [35.0; 52.8] | 66.3 % [60.2; 72.0] |
| E-3 | 43.1 % [34.1; 52.0] | 67.1 % [61.4; 72.8] |
| E0-3 | 48.0 % [39.0; 56.9] | 69.5 % [63.8; 75.2] |

| Memoria − prompt | Diferencia en pares, puntos | Eligen lo mismo |
|---|---|---|
| E-1 − P-1 | +0.0 [-3.3; +3.3] | 93.1 % |
| E0-1 − P-1 | +0.8 [-1.6; +4.1] | 96.7 % |
| E-2 − P-2 | -0.8 [-8.1; +6.5] | 83.7 % |
| E0-2 − P-2 | +2.4 [-4.9; +9.8] | 83.7 % |
| E-3 − P-3 | -0.8 [-8.9; +7.3] | 81.7 % |
| E0-3 − P-3 | +4.1 [-4.1; +12.2] | 84.1 % |

## Lecturas declaradas (seis comparaciones, sin corregir por ello)

| Memoria − prompt | Diferencia | Lectura |
|---|---|---|
| E-1 − P-1 | +0.0 [-3.3; +3.3] | empata |
| E0-1 − P-1 | +0.8 [-1.6; +4.1] | empata |
| E-2 − P-2 | -0.8 [-8.1; +6.5] | empata |
| E0-2 − P-2 | +2.4 [-4.9; +9.8] | empata |
| E-3 − P-3 | -0.8 [-8.9; +7.3] | empata |
| E0-3 − P-3 | +4.1 [-4.1; +12.2] | no demostrado |

- **Configuración de memoria elegida:** E0-2.
- **Mejor prompt:** P con k = 2.

## Descriptivo, por grupos

### k = 1: las notas traen la exacta en las dos mitades (35 pares)

| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |
|---|---|---|
| P-1 | 100.0 % [100.0; 100.0] | 100.0 % [100.0; 100.0] |
| E-1 | 100.0 % [100.0; 100.0] | 100.0 % [100.0; 100.0] |
| E0-1 | 100.0 % [100.0; 100.0] | 100.0 % [100.0; 100.0] |

| Memoria − prompt | Diferencia en pares, puntos | Eligen lo mismo |
|---|---|---|
| E-1 − P-1 | +0.0 [+0.0; +0.0] | 100.0 % |
| E0-1 − P-1 | +0.0 [+0.0; +0.0] | 100.0 % |

### k = 1: las notas traen la exacta solo en una mitad o en ninguna (88 pares)

| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |
|---|---|---|
| P-1 | 19.3 % [11.4; 27.3] | 51.1 % [44.9; 57.4] |
| E-1 | 19.3 % [11.4; 27.3] | 51.1 % [44.9; 57.4] |
| E0-1 | 20.5 % [12.5; 28.4] | 51.1 % [44.3; 57.4] |

| Memoria − prompt | Diferencia en pares, puntos | Eligen lo mismo |
|---|---|---|
| E-1 − P-1 | +0.0 [-4.5; +4.5] | 90.3 % |
| E0-1 − P-1 | +1.1 [-2.3; +5.7] | 95.5 % |

### k = 2: las notas traen la exacta en las dos mitades (58 pares)

| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |
|---|---|---|
| P-2 | 72.4 % [60.3; 82.8] | 85.3 % [78.4; 91.4] |
| E-2 | 81.0 % [70.7; 89.7] | 90.5 % [85.3; 94.8] |
| E0-2 | 82.8 % [72.4; 91.4] | 91.4 % [86.2; 95.7] |

| Memoria − prompt | Diferencia en pares, puntos | Eligen lo mismo |
|---|---|---|
| E-2 − P-2 | +8.6 [-1.7; +19.0] | 89.7 % |
| E0-2 − P-2 | +10.3 [-1.7; +22.4] | 88.8 % |

### k = 2: las notas traen la exacta solo en una mitad o en ninguna (65 pares)

| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |
|---|---|---|
| P-2 | 26.2 % [15.4; 36.9] | 53.8 % [46.2; 61.5] |
| E-2 | 16.9 % [7.7; 26.2] | 49.2 % [42.3; 56.2] |
| E0-2 | 21.5 % [12.3; 32.3] | 50.8 % [43.1; 58.5] |

| Memoria − prompt | Diferencia en pares, puntos | Eligen lo mismo |
|---|---|---|
| E-2 − P-2 | -9.2 [-18.5; +0.0] | 78.5 % |
| E0-2 − P-2 | -4.6 [-13.8; +4.6] | 79.2 % |

### k = 3: las notas traen la exacta en las dos mitades (66 pares)

| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |
|---|---|---|
| P-3 | 66.7 % [54.5; 77.3] | 83.3 % [77.3; 88.6] |
| E-3 | 69.7 % [59.1; 80.3] | 84.8 % [79.5; 90.2] |
| E0-3 | 74.2 % [63.6; 84.8] | 87.1 % [81.8; 92.4] |

| Memoria − prompt | Diferencia en pares, puntos | Eligen lo mismo |
|---|---|---|
| E-3 − P-3 | +3.0 [-9.1; +15.2] | 84.1 % |
| E0-3 − P-3 | +7.6 [-4.5; +19.7] | 85.6 % |

### k = 3: las notas traen la exacta solo en una mitad o en ninguna (57 pares)

| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |
|---|---|---|
| P-3 | 17.5 % [8.8; 28.1] | 46.5 % [37.7; 55.3] |
| E-3 | 12.3 % [5.3; 21.1] | 46.5 % [39.5; 53.5] |
| E0-3 | 17.5 % [8.8; 28.1] | 49.1 % [41.2; 57.0] |

| Memoria − prompt | Diferencia en pares, puntos | Eligen lo mismo |
|---|---|---|
| E-3 − P-3 | -5.3 [-15.8; +5.3] | 78.9 % |
| E0-3 − P-3 | +0.0 [-10.5; +8.8] | 82.5 % |

### Ninguna nota del par comparte palabras con la pregunta (72 pares)

| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |
|---|---|---|
| A | 0.0 % [0.0; 0.0] | 35.4 % [29.9; 40.3] |
| B | 87.5 % [79.2; 94.4] | 93.8 % [89.6; 97.2] |
| E0-1-justo | 87.5 % [79.2; 94.4] | 93.8 % [89.6; 97.2] |
| P-1 | 22.2 % [12.5; 31.9] | 52.1 % [45.1; 59.0] |
| E-1 | 20.8 % [12.5; 30.6] | 52.1 % [45.1; 59.0] |
| E0-1 | 22.2 % [12.5; 31.9] | 52.1 % [44.4; 59.0] |
| P-2 | 34.7 % [23.6; 45.8] | 59.0 % [51.4; 67.4] |
| E-2 | 27.8 % [18.1; 38.9] | 56.2 % [48.6; 63.9] |
| E0-2 | 31.9 % [20.8; 43.1] | 57.6 % [50.0; 65.3] |
| P-3 | 23.6 % [13.9; 33.3] | 53.5 % [46.5; 60.4] |
| E-3 | 23.6 % [13.9; 33.3] | 54.9 % [47.9; 61.8] |
| E0-3 | 31.9 % [20.8; 43.1] | 59.7 % [52.1; 67.4] |

| Memoria − prompt | Diferencia en pares, puntos | Eligen lo mismo |
|---|---|---|
| E-1 − P-1 | -1.4 [-5.6; +2.8] | 91.0 % |
| E0-1 − P-1 | +0.0 [-4.2; +4.2] | 95.8 % |
| E-2 − P-2 | -6.9 [-15.3; +1.4] | 81.9 % |
| E0-2 − P-2 | -2.8 [-11.1; +5.6] | 80.6 % |
| E-3 − P-3 | +0.0 [-11.1; +11.1] | 79.2 % |
| E0-3 − P-3 | +8.3 [-2.8; +19.4] | 79.2 % |

### Alguna nota del par comparte palabras con la pregunta (51 pares)

| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |
|---|---|---|
| A | 0.0 % [0.0; 0.0] | 33.3 % [26.5; 40.2] |
| B | 96.1 % [90.2; 100.0] | 98.0 % [95.1; 100.0] |
| E0-1-justo | 96.1 % [90.2; 100.0] | 98.0 % [95.1; 100.0] |
| P-1 | 70.6 % [58.8; 82.4] | 83.3 % [75.5; 90.2] |
| E-1 | 72.5 % [60.8; 84.3] | 83.3 % [74.5; 91.2] |
| E0-1 | 72.5 % [60.8; 84.3] | 83.3 % [74.5; 91.2] |
| P-2 | 66.7 % [52.9; 78.4] | 82.4 % [74.5; 89.2] |
| E-2 | 74.5 % [62.7; 86.3] | 86.3 % [79.4; 92.2] |
| E0-2 | 76.5 % [64.7; 88.2] | 87.3 % [80.4; 93.1] |
| P-3 | 72.5 % [58.8; 84.3] | 84.3 % [76.5; 91.2] |
| E-3 | 70.6 % [56.9; 82.4] | 84.3 % [77.5; 91.2] |
| E0-3 | 70.6 % [56.9; 82.4] | 83.3 % [75.5; 90.2] |

| Memoria − prompt | Diferencia en pares, puntos | Eligen lo mismo |
|---|---|---|
| E-1 − P-1 | +2.0 [+0.0; +5.9] | 96.1 % |
| E0-1 − P-1 | +2.0 [+0.0; +5.9] | 98.0 % |
| E-2 − P-2 | +7.8 [-3.9; +21.6] | 86.3 % |
| E0-2 − P-2 | +9.8 [-2.0; +21.6] | 88.2 % |
| E-3 − P-3 | -2.0 [-13.7; +9.8] | 85.3 % |
| E0-3 − P-3 | -2.0 [-13.7; +9.8] | 91.2 % |

## Tiempo y tamaño (descriptivo)

NVIDIA L4, float32. Mediana de 20 tras 3 de calentamiento, en ms hasta el primer token.

| Tokens por nota | k | Prompt | Memoria en GPU | Memoria desde RAM | Ahorro en GPU | Ahorro desde RAM |
|---|---|---|---|---|---|---|
| 15 | 1 | 82.3 | 80.7 | 82.8 | +2 % | -1 % |
| 15 | 3 | 90.0 | 82.5 | 86.6 | +8 % | +4 % |
| 200 | 1 | 191.9 | 84.7 | 92.8 | +56 % | +52 % |
| 200 | 3 | 426.2 | 86.9 | 125.2 | +80 % | +71 % |
| 1000 | 1 | 650.9 | 90.4 | 134.4 | +86 % | +79 % |
| 1000 | 3 | 2159.1 | 114.9 | 266.3 | +95 % | +88 % |

Ahorra más del 20 % en la GPU: 200 tokens y k = 1; 200 tokens y k = 3; 1000 tokens y k = 1; 1000 tokens y k = 3.

Ahorra más del 20 % desde la RAM: 200 tokens y k = 1; 200 tokens y k = 3; 1000 tokens y k = 1; 1000 tokens y k = 3.

| Tokens de la nota | Guardarla, ms | MB |
|---|---|---|
| 15 | 60.9 | 3.2 |
| 200 | 197.2 | 42.6 |
| 1000 | 761.0 | 213.0 |

El selector, igual en los dos lados: 48.2 ms para la pregunta contra 200 notas ya codificadas.
