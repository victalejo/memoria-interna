# Resultados de la prueba (p1, p2, p3)

Veredicto: **A medias**

Máquina: Colab (NVIDIA L4, float32). Plantilla `asistente-a`; C `base-n10-sinpref`; E `coseno-k4-sin-c0-12`. Intervalos al 95 % por bootstrap (10.000 remuestreos dentro de cada persona, semilla 0).

## Criterios (6.5, con las correcciones y la enmienda de C2)

| Criterio | Qué exige | Medido | Cumple |
|---|---|---|---|
| V0 el examen sirve | B − A en T1 ≥ 20 puntos | +47.2 puntos [+43.0; +51.3] | sí |
| V1 hay espacio | B − C en T1 ≥ 10 puntos | +13.8 puntos [+10.5; +17.2] | sí |
| ventaja demostrada | E − C en T1 ≥ 10 puntos y el intervalo excluye el cero | -2.7 puntos [-6.7; +1.2] | **no** |
| C2 (i) exactitud en T2 | exactitud de E ≥ exactitud de C − 5 puntos en T2 | +38.2 puntos [+35.4; +41.2] | sí |
| C2 (ii) AUC en T2 | AUC de E ≥ AUC de C − 0,05 en T2 | +0.066 (AUC) | sí |
| C2 no pierde en lo directo | (i) exactitud de E ≥ C − 5 puntos y (ii) AUC de E ≥ AUC de C − 0,05, ambas en T2 | +38.2 puntos [+35.4; +41.2] | sí |
| C3 borrar borra | P2 real pasa; notas no borradas: sin bajas de 2 puntos o más con intervalo que excluya el cero | +0.0 puntos | sí |

AUC de T2: E 0.971, C 0.905. P2 con el modelo real: pasa.

## Todos los brazos

| Brazo | T1 (azar 25 %) | T2 (azar 50 %) | AUC de T2 | «sí» si se guardó / si nunca |
|---|---|---|---|---|
| A | 42.2 % [38.3; 46.2] | 50.2 % [47.3; 53.0] | 0.509 | 99.7 % / 99.3 % |
| B | 89.3 % [86.8; 91.7] | 86.7 % [84.7; 88.6] | 1.000 | 100.0 % / 26.7 % |
| C | 75.5 % [72.0; 78.8] | 52.9 % [50.1; 55.7] | 0.905 | 100.0 % / 94.2 % |
| D | 53.2 % [49.3; 57.2] | 50.0 % [47.2; 52.8] | 0.413 | 100.0 % / 100.0 % |
| E0 | 26.8 % [23.3; 30.5] | 50.0 % [47.2; 52.8] | 0.512 | 99.8 % / 99.8 % |
| E | 72.8 % [69.2; 76.3] | 91.2 % [89.6; 92.8] | 0.971 | 97.2 % / 14.8 % |

Acierto por persona (T1 / T2):

| Brazo | p1 | p2 | p3 |
|---|---|---|---|
| A | 46.0 % / 50.0 % | 38.0 % / 50.0 % | 42.5 % / 50.5 % |
| B | 89.0 % / 88.2 % | 90.0 % / 85.0 % | 89.0 % / 86.8 % |
| C | 74.5 % / 54.2 % | 76.0 % / 53.2 % | 76.0 % / 51.2 % |
| D | 54.0 % / 50.0 % | 48.0 % / 50.0 % | 57.5 % / 50.0 % |
| E0 | 29.5 % / 50.0 % | 26.0 % / 50.0 % | 25.0 % / 50.0 % |
| E | 73.0 % / 93.8 % | 73.5 % / 91.0 % | 72.0 % / 88.8 % |

## E − C por persona (puntos)

| Persona | T1 | T2 |
|---|---|---|
| p1 | -1.5 [-8.0; +5.0] | +39.5 [+34.5; +44.5] |
| p2 | -2.5 [-9.5; +4.5] | +37.8 [+32.8; +43.0] |
| p3 | -4.0 [-10.5; +2.5] | +37.5 [+32.5; +42.2] |
| Las tres | -2.7 [-6.7; +1.2] | +38.2 [+35.4; +41.2] |

## A frente al azar

T1: A 42.2 % [38.3; 46.2], +17.2 puntos sobre el azar. Azar: 25 %. T2: A 50.2 % [47.3; 53.0], +0.2 puntos. Azar: 50 %.

## T3 completo: borrar 50 notas por persona

### Borradas (se reportan, no deciden)

| Brazo | T1 antes | T1 después | A en las mismas | Después − A | «sí» en T2 antes → después | «sí» en nunca guardados (después) |
|---|---|---|---|---|---|---|
| C | 76.0 % [68.7; 82.7] | 56.7 % [48.7; 64.7] | 37.3 % [30.0; 45.3] | +19.3 [+11.3; +27.3] | 100.0 % → 94.0 % | 93.5 % |
| D | 53.3 % [45.3; 61.3] | 52.7 % [44.7; 60.7] | 37.3 % [30.0; 45.3] | +15.3 [+8.0; +22.7] | 100.0 % → 98.7 % | 99.7 % |
| E | 76.0 % [69.3; 82.7] | 68.0 % [60.7; 75.3] | 37.3 % [30.0; 45.3] | +30.7 [+20.7; +40.0] | 94.7 % → 9.3 % | 11.7 % |

### No borradas (C3 mira las de E; en T2 incluyen los enunciados nunca guardados)

| Brazo | Examen | n | Antes | Después | Después − antes |
|---|---|---|---|---|---|
| C | T1 | 450 | 75.3 % [71.3; 79.1] | 74.4 % [70.4; 78.4] | -0.9 [-3.8; +2.0] |
| C | T2 | 1050 | 46.2 % [43.2; 49.1] | 46.6 % [43.6; 49.5] | +0.4 [-0.6; +1.3] |
| D | T1 | 450 | 53.1 % [48.4; 57.6] | 60.9 % [56.4; 65.3] | +7.8 [+4.4; +11.3] |
| D | T2 | 1050 | 42.9 % [39.9; 45.8] | 43.0 % [40.1; 46.0] | +0.2 [+0.0; +0.5] |
| E | T1 | 450 | 71.8 % [67.3; 75.8] | 72.0 % [67.6; 76.0] | +0.2 [-2.0; +2.7] |
| E | T2 | 1050 | 90.7 % [88.9; 92.4] | 92.1 % [90.4; 93.7] | +1.4 [+0.0; +2.9] |

> En D el antes/después mezcla dos efectos: hay menos notas y el prefijo vuelve a caber en la ventana de 4.096 tokens.

## Costos

| Brazo | Latencia media por pregunta (T1 / T2) | Tokens de prompt (T1 / T2) | Tokens procesados (T1 / T2) |
|---|---|---|---|
| A | 0.091 s / 0.062 s | 112 / 45 | 112 / 45 |
| B | 0.106 s / 0.072 s | 133 / 67 | 133 / 67 |
| C | 0.244 s / 0.199 s | 340 / 256 | 340 / 256 |
| D | 0.134 s / 0.102 s | 4466 / 4399 | 101 / 34 |
| E0 | 0.146 s / 0.110 s | 112 / 45 | 112 / 45 |
| E | 0.132 s / 0.097 s | 112 / 45 | 112 / 45 |

Tamaño de la memoria, en MB por nota (RAM / disco): p1 4.59 / 4.59 (200 notas, 4314 tokens); p2 4.76 / 4.76 (200 notas, 4467 tokens); p3 4.56 / 4.56 (200 notas, 4282 tokens).

Preferencias contradictorias, pares candidatos (coseno ≥ 0,8 con el codificador de C; conteo automático, sin revisar a mano): p1 80; p2 84; p3 80.

## Análisis secundarios (no deciden el veredicto)

### (a) T2 sin sesgo: AUC del margen logp(sí) − logp(no), guardados contra nunca guardados

| Brazo | AUC | IC 95 % | «sí» si la nota existe | «sí» si nunca se guardó | n guardadas / nunca |
|---|---|---|---|---|---|
| A | 0.509 | [0.477, 0.542] | 99.7 % | 99.3 % | 600 / 600 |
| B | 1.000 | [1.000, 1.000] | 100.0 % | 26.7 % | 600 / 600 |
| C | 0.905 | [0.888, 0.921] | 100.0 % | 94.2 % | 600 / 600 |
| D | 0.413 | [0.382, 0.444] | 100.0 % | 100.0 % | 600 / 600 |
| E0 | 0.512 | [0.485, 0.538] | 99.8 % | 99.8 % | 600 / 600 |
| E | 0.971 | [0.961, 0.980] | 97.2 % | 14.8 % | 600 / 600 |

> C2 tiene dos condiciones (enmienda del 29 nov: exactitud de E en T2 ≥ C − 5 puntos y AUC de E ≥ AUC de C − 0,05). Un brazo que dice «sí» casi siempre queda cerca del 50 % de exactitud en T2 aunque su AUC sea alto; por eso la exactitud sola es fácil de cumplir cuando C está casi en el azar y la segunda condición mira el AUC.

### (b) Premisa de la apuesta: ¿la nota correcta está entre las recuperadas por C? (T1)

- La nota correcta estaba entre las recuperadas en el **75.8 %** de 600 preguntas (IC [72.3 %, 79.2 %]).

| C | n | Acierto | IC 95 % |
|---|---|---|---|
| la trajo | 455 | 79.6 % | [75.8 %, 83.1 %] |
| no la trajo | 145 | 62.8 % | [55.2 %, 70.3 %] |

### (c) Fuga de T1: acierto según A acierte o falle

| Brazo | A acierta: n | acierto | IC 95 % | A falla: n | acierto | IC 95 % |
|---|---|---|---|---|---|---|
| B | 253 | 97.6 % | [95.7 %, 99.2 %] | 347 | 83.3 % | [79.3 %, 87.0 %] |
| C | 253 | 91.7 % | [88.1 %, 94.9 %] | 347 | 63.7 % | [58.5 %, 68.6 %] |
| D | 253 | 88.9 % | [85.0 %, 92.5 %] | 347 | 27.1 % | [22.5 %, 31.7 %] |
| E0 | 253 | 19.8 % | [15.0 %, 24.9 %] | 347 | 32.0 % | [27.1 %, 36.9 %] |
| E | 253 | 85.8 % | [81.4 %, 90.1 %] | 347 | 63.4 % | [58.2 %, 68.6 %] |

### (d) Sesgo de letra en T1 (la posición de la correcta sí se barajó, balanceada: n/4 por letra y persona)

| | A | B | C | D |
|---|---|---|---|---|
| letra correcta (n) | 150 | 150 | 150 | 150 |
| elegida por A | 12.7 % | 27.2 % | 34.5 % | 25.7 % |
| elegida por B | 22.0 % | 23.0 % | 27.5 % | 27.5 % |
| elegida por C | 20.2 % | 21.7 % | 32.8 % | 25.3 % |
| elegida por D | 18.2 % | 18.7 % | 42.3 % | 20.8 % |
| elegida por E0 | 92.7 % | 0.0 % | 0.7 % | 6.7 % |
| elegida por E | 20.8 % | 25.2 % | 30.5 % | 23.5 % |

### (b) ampliado: acierto en T1 según C trajo o no la nota correcta

| Brazo | La trajo: n | acierto | IC 95 % | No la trajo: n | acierto | IC 95 % |
|---|---|---|---|---|---|---|
| A | 455 | 43.3 % | [38.7 %, 47.9 %] | 145 | 38.6 % | [31.0 %, 46.2 %] |
| B | 455 | 90.5 % | [87.7 %, 93.2 %] | 145 | 85.5 % | [79.3 %, 91.0 %] |
| C | 455 | 79.6 % | [75.8 %, 83.1 %] | 145 | 62.8 % | [55.2 %, 70.3 %] |
| E | 455 | 73.8 % | [69.7 %, 77.8 %] | 145 | 69.7 % | [62.1 %, 77.2 %] |

### (e) Complementariedad de E y C en T1

| | n | Ambos | Solo E | Solo C | Ninguno | Al menos uno |
|---|---|---|---|---|---|---|
| p1 | 200 | 124 | 22 | 25 | 29 | 85.5 % |
| p2 | 200 | 123 | 24 | 29 | 24 | 88.0 % |
| p3 | 200 | 125 | 19 | 27 | 29 | 85.5 % |
| Las tres | 600 | 372 | 65 | 81 | 82 | 86.3 % |
