# Diagnóstico de lectura

123 pares. Azar: 6.25 % de los pares. Exploratorio: no cambia el veredicto «A medias».

Control: A da 0 pares exactos; E0-1-justo elige lo mismo que B en 100.0 % de las preguntas (diferencia máxima de log-probabilidad: 4.3e-05).

| Corrida | Pares con las dos mitades correctas | Acierto por pregunta |
|---|---|---|
| A | 0.0 % [0.0; 0.0] | 34.6 % [30.5; 38.6] |
| B | 91.1 % [85.4; 95.9] | 95.5 % [92.7; 98.0] |
| C | 30.9 % [22.8; 39.0] | 59.8 % [54.1; 65.4] |
| E-200 | 13.0 % [7.3; 19.5] | 41.5 % [35.8; 47.2] |
| E-50-azar | 30.1 % [22.0; 38.2] | 55.7 % [49.6; 61.8] |
| E-10-azar | 60.2 % [51.2; 69.1] | 79.3 % [74.4; 83.7] |
| E-1 | 87.0 % [80.5; 92.7] | 93.5 % [90.2; 96.3] |
| E-10-C | 32.5 % [24.4; 40.7] | 57.3 % [51.2; 63.4] |
| E0-1-justo | 91.1 % [85.4; 95.9] | 95.5 % [92.7; 98.0] |
| E0-1 | 91.1 % [85.4; 95.9] | 95.5 % [92.7; 98.0] |
| E0-10-C | 23.6 % [16.3; 30.9] | 50.4 % [44.3; 56.5] |

## Lecturas declaradas

| Lectura | Diferencia | Valor | Resultado |
|---|---|---|---|
| El filtro estropea la lectura | E0-1 − E-1 | +4.1 [+0.8; +8.1] | no demostrado |
| La multitud estorba | E-1 − E-200 | +74.0 [+65.9; +81.3] | sí |
| Buscar fuera ayuda sin entrenar | E-10-C − E-200 | +19.5 [+9.8; +29.3] | sí |
| El mismo contenido se lee peor desde la memoria que como texto | C − E-10-C | -1.6 [-8.9; +5.7] | no demostrado |

Curva de E según las notas en memoria: 1: 87.0 % [80.5; 92.7]; 10: 60.2 % [51.2; 69.1]; 50: 30.1 % [22.0; 38.2]; 200: 13.0 % [7.3; 19.5].

## Descriptivo, sin umbral

C trae la nota exacta en 57.3 % de las preguntas.

Coste del desplazamiento, B − E0-1: +0.0 [-3.3; +3.3].

### Pares en que C trae la nota exacta en las dos mitades: 56

| Corrida | Pares con las dos mitades correctas |
|---|---|
| C | 62.5 % [50.0; 75.0] |
| E-10-C | 57.1 % [44.6; 69.6] |
| E0-10-C | 37.5 % [25.0; 50.0] |

### Pares en que ninguna nota comparte palabras con la pregunta

72 pares. C trae la nota exacta en 34.0 % de las preguntas.

| Corrida | Pares con las dos mitades correctas |
|---|---|
| A | 0.0 % [0.0; 0.0] |
| B | 87.5 % [79.2; 94.4] |
| C | 9.7 % [4.2; 16.7] |
| E-200 | 16.7 % [8.3; 25.0] |
| E-50-azar | 29.2 % [19.4; 40.3] |
| E-10-azar | 58.3 % [47.2; 69.4] |
| E-1 | 79.2 % [69.4; 87.5] |
| E-10-C | 16.7 % [8.3; 26.4] |
| E0-1-justo | 87.5 % [79.2; 94.4] |
| E0-1 | 86.1 % [77.8; 93.1] |
| E0-10-C | 16.7 % [8.3; 25.0] |

| Diferencia | Valor |
|---|---|
| E0-1 − E-1 | +6.9 [+1.4; +13.9] |
| E-1 − E-200 | +62.5 [+51.4; +73.6] |
| E-10-C − E-200 | +0.0 [-9.7; +9.7] |
| C − E-10-C | -6.9 [-15.3; +1.4] |

### Pares en que alguna nota comparte palabras con la pregunta

51 pares. C trae la nota exacta en 90.2 % de las preguntas.

| Corrida | Pares con las dos mitades correctas |
|---|---|
| A | 0.0 % [0.0; 0.0] |
| B | 96.1 % [90.2; 100.0] |
| C | 60.8 % [47.1; 74.5] |
| E-200 | 7.8 % [2.0; 15.7] |
| E-50-azar | 31.4 % [19.6; 45.1] |
| E-10-azar | 62.7 % [49.0; 76.5] |
| E-1 | 98.0 % [94.1; 100.0] |
| E-10-C | 54.9 % [41.2; 68.6] |
| E0-1-justo | 96.1 % [90.2; 100.0] |
| E0-1 | 98.0 % [94.1; 100.0] |
| E0-10-C | 33.3 % [19.6; 47.1] |

| Diferencia | Valor |
|---|---|
| E0-1 − E-1 | +0.0 [+0.0; +0.0] |
| E-1 − E-200 | +90.2 [+82.4; +98.0] |
| E-10-C − E-200 | +47.1 [+31.4; +62.7] |
| C − E-10-C | +5.9 [-9.8; +19.6] |
