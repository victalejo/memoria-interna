# Duelo con notas largas: memoria interna, prompt, compresión y caché

123 pares de desarrollo: no confirman nada. Azar: 6.25 % de los pares.

| Control | Resultado | |
|---|---|---|
| corta: E0-1-justo contra B | 100.0 % de 246 iguales | pasa |
| corta: R | 0 pares correctos de 123 | pasa |
| corta: B | 91.1 % de los pares | pasa |
| 200: E0-1-justo contra B | 100.0 % de 246 iguales | pasa |
| 200: R | 0 pares correctos de 123 | pasa |
| 200: B | 57.7 % de los pares | pasa |
| 1000: E0-1-justo contra B | 100.0 % de 246 iguales | pasa |
| 1000: R | 0 pares correctos de 123 | pasa |
| 1000: B | 30.1 % de los pares | pasa |
| memorias | 1476 memorias, 30 con K/V repetidas | pasa |

**Con notas de largo 200, B baja del 60 %: Gemma ya lee mal el texto y la comparación informa poco.**

**Con notas de largo 1000, B baja del 60 %: Gemma ya lee mal el texto y la comparación informa poco.**

## % de pares con las dos mitades correctas

| Corrida | corta | 200 | 1000 |
|---|---|---|---|
| B | 91.1 % [85.4; 95.9] | 57.7 % [48.8; 66.7] | 30.1 % [22.0; 38.2] |
| E0-1-justo | 91.1 % [85.4; 95.9] | 57.7 % [48.8; 66.7] | 30.1 % [22.0; 38.2] |
| R | 0.0 % [0.0; 0.0] | 0.0 % [0.0; 0.0] | 0.0 % [0.0; 0.0] |
| P-2 | 73.2 % [65.0; 80.5] | 37.4 % [29.3; 46.3] | 18.7 % [12.2; 26.0] |
| E0-2 | 76.4 % [69.1; 83.7] | 39.8 % [30.9; 48.8] | 23.6 % [16.3; 31.7] |
| E0-16-2 | 76.4 % [69.1; 83.7] | 39.8 % [30.9; 48.8] | 23.6 % [16.3; 31.7] |
| E0-8-2 | 76.4 % [69.1; 83.7] | 39.8 % [30.9; 48.8] | 23.6 % [16.3; 31.7] |
| P-3 | 71.5 % [63.4; 79.7] | 35.8 % [27.6; 44.7] | 15.4 % [9.8; 22.0] |
| E0-3 | 67.5 % [59.3; 75.6] | 37.4 % [29.3; 46.3] | 22.0 % [14.6; 29.3] |
| E0-16-3 | 67.5 % [59.3; 75.6] | 37.4 % [29.3; 46.3] | 22.0 % [14.6; 29.3] |
| E0-8-3 | 67.5 % [59.3; 75.6] | 37.4 % [29.3; 46.3] | 22.0 % [14.6; 29.3] |

## % de acierto por pregunta

| Corrida | corta | 200 | 1000 |
|---|---|---|---|
| B | 95.5 % [92.7; 98.0] | 78.0 % [73.6; 82.5] | 60.6 % [55.3; 65.9] |
| E0-1-justo | 95.5 % [92.7; 98.0] | 78.0 % [73.6; 82.5] | 60.6 % [55.3; 65.9] |
| R | 34.6 % [30.5; 38.6] | 35.0 % [30.9; 39.0] | 35.0 % [30.9; 39.0] |
| P-2 | 85.8 % [81.3; 89.8] | 66.7 % [61.8; 71.5] | 52.8 % [48.0; 57.7] |
| E0-2 | 88.2 % [84.6; 91.9] | 68.3 % [63.4; 73.2] | 57.7 % [52.8; 62.6] |
| E0-16-2 | 88.2 % [84.6; 91.9] | 68.3 % [63.4; 73.2] | 57.7 % [52.8; 62.6] |
| E0-8-2 | 88.2 % [84.6; 91.9] | 68.3 % [63.4; 73.2] | 57.3 % [52.4; 62.2] |
| P-3 | 85.4 % [81.3; 89.4] | 65.9 % [61.0; 70.7] | 48.8 % [43.9; 54.1] |
| E0-3 | 83.3 % [78.9; 87.4] | 65.4 % [60.2; 70.7] | 55.3 % [50.4; 60.6] |
| E0-16-3 | 83.3 % [78.9; 87.4] | 65.4 % [60.2; 70.7] | 55.3 % [50.4; 60.6] |
| E0-8-3 | 83.3 % [78.9; 87.4] | 65.9 % [61.0; 70.7] | 55.3 % [50.4; 60.6] |

## E0 contra el prompt (seis comparaciones, sin corregir por ello)

| Notas | E0 − P, puntos | Lectura | Eligen lo mismo |
|---|---|---|---|
| corta, k = 2 | +3.3 [-4.1; +10.6] | no demostrado | 90.2 % |
| corta, k = 3 | -4.1 [-12.2; +4.1] | no demostrado | 86.2 % |
| 200, k = 2 | +2.4 [-4.1; +8.9] | empata | 91.1 % |
| 200, k = 3 | +1.6 [-5.7; +8.9] | empata | 86.2 % |
| 1000, k = 2 | +4.9 [-1.6; +11.4] | no demostrado | 82.1 % |
| 1000, k = 3 | +6.5 [-0.8; +13.8] | no demostrado | 78.0 % |

## Compresión contra E0 (doce comparaciones, sin corregir por ello)

| Notas | Diferencia, puntos | Lectura | Eligen lo mismo |
|---|---|---|---|
| corta, k = 2, E0-16 | +0.0 [+0.0; +0.0] | aguanta | 100.0 % |
| corta, k = 2, E0-8 | +0.0 [+0.0; +0.0] | aguanta | 100.0 % |
| corta, k = 3, E0-16 | +0.0 [+0.0; +0.0] | aguanta | 100.0 % |
| corta, k = 3, E0-8 | +0.0 [+0.0; +0.0] | aguanta | 100.0 % |
| 200, k = 2, E0-16 | +0.0 [+0.0; +0.0] | aguanta | 100.0 % |
| 200, k = 2, E0-8 | +0.0 [+0.0; +0.0] | aguanta | 100.0 % |
| 200, k = 3, E0-16 | +0.0 [+0.0; +0.0] | aguanta | 100.0 % |
| 200, k = 3, E0-8 | +0.0 [+0.0; +0.0] | aguanta | 99.6 % |
| 1000, k = 2, E0-16 | +0.0 [+0.0; +0.0] | aguanta | 100.0 % |
| 1000, k = 2, E0-8 | +0.0 [+0.0; +0.0] | aguanta | 99.6 % |
| 1000, k = 3, E0-16 | +0.0 [+0.0; +0.0] | aguanta | 100.0 % |
| 1000, k = 3, E0-8 | +0.0 [+0.0; +0.0] | aguanta | 100.0 % |

## Orden de las notas en el prompt (notas del duelo anterior; descriptivo)

Elegir el mejor orden después de verlo favorece al prompt.

| k | P de más a menos | P inverso | Inverso − anterior | E0 | Mejor orden | E0 − mejor orden |
|---|---|---|---|---|---|---|
| 2 | 48.0 % [39.0; 56.9] | 47.2 % [38.2; 56.1] | -0.8 [-8.1; +6.5] | 50.4 % [41.5; 59.3] | anterior | +2.4 [-4.9; +9.8] |
| 3 | 43.9 % [35.0; 52.8] | 45.5 % [36.6; 54.5] | +1.6 [-7.3; +10.6] | 48.0 % [39.0; 56.9] | inverso | +2.4 [-4.9; +9.8] |

## Según el puesto de la nota exacta (descriptivo, % de pares)

| k = 2 | puesto 1 (62 pares) | puesto 2 (61 pares) |
|---|---|---|
| corta/P-2 | 61.3 | 85.2 |
| corta/E0-2 | 77.4 | 75.4 |
| 200/P-2 | 37.1 | 37.7 |
| 200/E0-2 | 41.9 | 37.7 |
| 1000/P-2 | 12.9 | 24.6 |
| 1000/E0-2 | 22.6 | 24.6 |

| k = 3 | puesto 1 (41 pares) | puesto 2 (41 pares) | puesto 3 (41 pares) |
|---|---|---|---|
| corta/P-3 | 63.4 | 73.2 | 78.0 |
| corta/E0-3 | 56.1 | 75.6 | 70.7 |
| 200/P-3 | 31.7 | 39.0 | 36.6 |
| 200/E0-3 | 24.4 | 43.9 | 43.9 |
| 1000/P-3 | 12.2 | 17.1 | 17.1 |
| 1000/E0-3 | 17.1 | 26.8 | 22.0 |

## Según el tercio de la nota en que cae la frase clave (descriptivo, % de pares)

| 200 tokens | tercio 1 (47 pares) | tercio 2 (49 pares) | tercio 3 (27 pares) |
|---|---|---|---|
| 200/B | 55.3 | 55.1 | 66.7 |
| 200/P-2 | 36.2 | 36.7 | 40.7 |
| 200/E0-2 | 34.0 | 38.8 | 51.9 |
| 200/P-3 | 29.8 | 38.8 | 40.7 |
| 200/E0-3 | 38.3 | 36.7 | 37.0 |

| 1000 tokens | tercio 1 (39 pares) | tercio 2 (50 pares) | tercio 3 (34 pares) |
|---|---|---|---|
| 1000/B | 38.5 | 26.0 | 26.5 |
| 1000/P-2 | 25.6 | 12.0 | 20.6 |
| 1000/E0-2 | 38.5 | 14.0 | 20.6 |
| 1000/P-3 | 20.5 | 10.0 | 17.6 |
| 1000/E0-3 | 33.3 | 18.0 | 14.7 |


## Tiempo hasta el primer token (descriptivo)

NVIDIA L4. Mediana de 20 tras 3 de calentamiento, en ms; entre paréntesis, ahorro frente al prompt entero.

| Forma | 200 tokens, k = 1 | 200 tokens, k = 2 | 200 tokens, k = 3 | 1000 tokens, k = 1 | 1000 tokens, k = 2 | 1000 tokens, k = 3 |
|---|---|---|---|---|---|---|
| Prompt entero | 193 | 311 | 436 | 677 | 1458 | 2384 |
| Caché: mismas notas y orden | 66 (+66 %) | 69 (+78 %) | 70 (+84 %) | 74 (+89 %) | 83 (+94 %) | 94 (+96 %) |
| Caché: solo la primera | 66 (+66 %) | 201 (+35 %) | 303 (+30 %) | 73 (+89 %) | 751 (+49 %) | 1580 (+34 %) |
| Caché: ninguna | 194 (-0 %) | 305 (+2 %) | 432 (+1 %) | 669 (+1 %) | 1439 (+1 %) | 2219 (+7 %) |
| E0 32 bits, GPU | 86 (+55 %) | 87 (+72 %) | 88 (+80 %) | 91 (+87 %) | 102 (+93 %) | 116 (+95 %) |
| E0 16 bits, GPU | 87 (+55 %) | 87 (+72 %) | 89 (+80 %) | 92 (+86 %) | 102 (+93 %) | 117 (+95 %) |
| E0 8 bits, GPU | 88 (+54 %) | 88 (+72 %) | 90 (+79 %) | 93 (+86 %) | 105 (+93 %) | 119 (+95 %) |
| E0 32 bits, RAM | 94 (+52 %) | 107 (+66 %) | 123 (+72 %) | 135 (+80 %) | 198 (+86 %) | 265 (+89 %) |
| E0 16 bits, RAM | 91 (+53 %) | 97 (+69 %) | 106 (+76 %) | 114 (+83 %) | 155 (+89 %) | 201 (+92 %) |
| E0 8 bits, RAM | 91 (+53 %) | 95 (+69 %) | 104 (+76 %) | 106 (+84 %) | 139 (+90 %) | 173 (+93 %) |

| Nota | Texto, bytes | MB en 32 bits | MB en 16 | MB en 8, con escalas | Guardarla, ms |
|---|---|---|---|---|---|
| 200 tokens | 897 | 42.6 | 21.3 | 10.8 | 199 |
| 1005 tokens | 4567 | 214.1 | 107.0 | 54.4 | 798 |
