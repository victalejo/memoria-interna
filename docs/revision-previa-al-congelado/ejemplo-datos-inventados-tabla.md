> **EJEMPLO CON DATOS INVENTADOS.** Solo muestra el formato; ningún número es un resultado de la prueba, que no se ha corrido.

# Resultados de la prueba (p1, p2, p3)

Veredicto: **Seguir**

Máquina: Colab (NVIDIA L4, float32). Plantilla `asistente-a`; C `base-n10-sinpref`; E `coseno-k4-sin-c0-12`. Intervalos al 95 % por bootstrap (10.000 remuestreos dentro de cada persona, semilla 0).

## Criterios (6.5, con las correcciones y la enmienda de C2)

| Criterio | Qué exige | Medido | Cumple |
|---|---|---|---|
| V0 el examen sirve | B − A en T1 ≥ 20 puntos | +50.0 puntos [+46.2; +54.0] | sí |
| V1 hay espacio | B − C en T1 ≥ 10 puntos | +30.0 puntos [+26.5; +33.7] | sí |
| ventaja demostrada | E − C en T1 ≥ 10 puntos y el intervalo excluye el cero | +20.0 puntos [+16.8; +23.2] | sí |
| C2 (i) exactitud en T2 | exactitud de E ≥ exactitud de C − 5 puntos en T2 | +35.0 puntos [+32.3; +37.8] | sí |
| C2 (ii) AUC en T2 | AUC de E ≥ AUC de C − 0,05 en T2 | +0.000 (AUC) | sí |
| C2 no pierde en lo directo | (i) exactitud de E ≥ C − 5 puntos y (ii) AUC de E ≥ AUC de C − 0,05, ambas en T2 | +35.0 puntos [+32.3; +37.8] | sí |
| C3 borrar borra | P2 real pasa; notas no borradas: sin bajas de 2 puntos o más con intervalo que excluya el cero | +0.0 puntos | sí |

AUC de T2: E 1.000, C 1.000. P2 con el modelo real: pasa.

## Todos los brazos

| Brazo | T1 (azar 25 %) | T2 (azar 50 %) | AUC de T2 | «sí» si se guardó / si nunca |
|---|---|---|---|---|
| A | 40.0 % [36.2; 43.8] | 50.0 % [47.2; 52.8] | 0.500 | 50.0 % / 50.0 % |
| B | 90.0 % [87.7; 92.3] | 85.0 % [82.9; 87.0] | 1.000 | 85.0 % / 15.0 % |
| C | 60.0 % [56.2; 63.8] | 55.0 % [52.2; 57.8] | 1.000 | 55.0 % / 45.0 % |
| D | 50.0 % [46.0; 54.0] | 50.0 % [47.2; 52.8] | 0.500 | 50.0 % / 50.0 % |
| E0 | 25.0 % [21.5; 28.5] | 50.0 % [47.2; 52.8] | 0.500 | 50.0 % / 50.0 % |
| E | 80.0 % [76.8; 83.2] | 90.0 % [88.2; 91.7] | 1.000 | 90.0 % / 10.0 % |

Acierto por persona (T1 / T2):

| Brazo | p1 | p2 | p3 |
|---|---|---|---|
| A | 40.0 % / 50.0 % | 40.0 % / 50.0 % | 40.0 % / 50.0 % |
| B | 90.0 % / 85.0 % | 90.0 % / 85.0 % | 90.0 % / 85.0 % |
| C | 60.0 % / 55.0 % | 60.0 % / 55.0 % | 60.0 % / 55.0 % |
| D | 50.0 % / 50.0 % | 50.0 % / 50.0 % | 50.0 % / 50.0 % |
| E0 | 25.0 % / 50.0 % | 25.0 % / 50.0 % | 25.0 % / 50.0 % |
| E | 80.0 % / 90.0 % | 80.0 % / 90.0 % | 80.0 % / 90.0 % |

## E − C por persona (puntos)

| Persona | T1 | T2 |
|---|---|---|
| p1 | +20.0 [+14.5; +25.5] | +35.0 [+30.2; +39.8] |
| p2 | +20.0 [+14.5; +25.5] | +35.0 [+30.2; +39.8] |
| p3 | +20.0 [+14.5; +25.5] | +35.0 [+30.2; +39.8] |
| Las tres | +20.0 [+16.8; +23.2] | +35.0 [+32.3; +37.8] |

## A frente al azar

T1: A 40.0 % [36.2; 43.8], +15.0 puntos sobre el azar. Azar: 25 %. T2: A 50.0 % [47.2; 52.8], +0.0 puntos. Azar: 50 %.

## T3 completo: borrar 50 notas por persona

### Borradas (se reportan, no deciden)

| Brazo | T1 antes | T1 después | A en las mismas | Después − A | «sí» en T2 antes → después | «sí» en nunca guardados (después) |
|---|---|---|---|---|---|---|
| C | 62.0 % [54.0; 70.0] | 42.0 % [34.0; 50.0] | 42.0 % [34.0; 50.0] | +0.0 [+0.0; +0.0] | 56.0 % → 0.0 % | 45.0 % |
| D | 52.0 % [44.0; 60.0] | 42.0 % [34.0; 50.0] | 42.0 % [34.0; 50.0] | +0.0 [+0.0; +0.0] | 52.0 % → 0.0 % | 50.0 % |
| E | 80.0 % [73.3; 86.0] | 42.0 % [34.0; 50.0] | 42.0 % [34.0; 50.0] | +0.0 [+0.0; +0.0] | 90.0 % → 0.0 % | 10.0 % |

### No borradas (C3 mira las de E; en T2 incluyen los enunciados nunca guardados)

| Brazo | Examen | n | Antes | Después | Después − antes |
|---|---|---|---|---|---|
| C | T1 | 450 | 59.3 % [54.9; 63.8] | 59.3 % [54.9; 63.8] | +0.0 [+0.0; +0.0] |
| C | T2 | 1050 | 54.9 % [51.8; 57.8] | 54.9 % [51.8; 57.8] | +0.0 [+0.0; +0.0] |
| D | T1 | 450 | 49.3 % [44.7; 54.0] | 49.3 % [44.7; 54.0] | +0.0 [+0.0; +0.0] |
| D | T2 | 1050 | 49.7 % [46.7; 52.8] | 49.7 % [46.7; 52.8] | +0.0 [+0.0; +0.0] |
| E | T1 | 450 | 80.0 % [76.2; 83.8] | 80.0 % [76.2; 83.8] | +0.0 [+0.0; +0.0] |
| E | T2 | 1050 | 90.0 % [88.2; 91.7] | 90.0 % [88.2; 91.7] | +0.0 [+0.0; +0.0] |

> En D el antes/después mezcla dos efectos: hay menos notas y el prefijo vuelve a caber en la ventana de 4.096 tokens.

## Costos

| Brazo | Latencia media por pregunta (T1 / T2) | Tokens de prompt (T1 / T2) | Tokens procesados (T1 / T2) |
|---|---|---|---|
| A | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |
| B | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |
| C | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |
| D | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |
| E0 | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |
| E | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |

Tamaño de la memoria, en MB por nota (RAM / disco): p1 4.68 / 4.68 (200 notas, 4400 tokens); p2 4.68 / 4.68 (200 notas, 4400 tokens); p3 4.68 / 4.68 (200 notas, 4400 tokens).

Preferencias contradictorias, pares candidatos (coseno ≥ 0,8 con el codificador de C; conteo automático, sin revisar a mano): p1 3; p2 3; p3 3.

## Análisis secundarios (no deciden el veredicto)

### (a) T2 sin sesgo: AUC del margen logp(sí) − logp(no), guardados contra nunca guardados

| Brazo | AUC | IC 95 % | «sí» si la nota existe | «sí» si nunca se guardó | n guardadas / nunca |
|---|---|---|---|---|---|
| A | 0.500 | [0.472, 0.528] | 50.0 % | 50.0 % | 600 / 600 |
| B | 1.000 | [1.000, 1.000] | 85.0 % | 15.0 % | 600 / 600 |
| C | 1.000 | [1.000, 1.000] | 55.0 % | 45.0 % | 600 / 600 |
| D | 0.500 | [0.472, 0.528] | 50.0 % | 50.0 % | 600 / 600 |
| E0 | 0.500 | [0.472, 0.528] | 50.0 % | 50.0 % | 600 / 600 |
| E | 1.000 | [1.000, 1.000] | 90.0 % | 10.0 % | 600 / 600 |

> C2 tiene dos condiciones (enmienda del 29 nov: exactitud de E en T2 ≥ C − 5 puntos y AUC de E ≥ AUC de C − 0,05). Un brazo que dice «sí» casi siempre queda cerca del 50 % de exactitud en T2 aunque su AUC sea alto; por eso la exactitud sola es fácil de cumplir cuando C está casi en el azar y la segunda condición mira el AUC.

### (b) Premisa de la apuesta: ¿la nota correcta está entre las recuperadas por C? (T1)

- La nota correcta estaba entre las recuperadas en el **66.5 %** de 600 preguntas (IC [62.7 %, 70.2 %]).

| C | n | Acierto | IC 95 % |
|---|---|---|---|
| la trajo | 399 | 60.9 % | [56.1 %, 65.7 %] |
| no la trajo | 201 | 58.2 % | [51.2 %, 64.7 %] |

### (c) Fuga de T1: acierto según A acierte o falle

| Brazo | A acierta: n | acierto | IC 95 % | A falla: n | acierto | IC 95 % |
|---|---|---|---|---|---|---|
| B | 240 | 100.0 % | [100.0 %, 100.0 %] | 360 | 83.3 % | [79.4 %, 87.2 %] |
| C | 240 | 100.0 % | [100.0 %, 100.0 %] | 360 | 33.3 % | [28.6 %, 38.3 %] |
| D | 240 | 100.0 % | [100.0 %, 100.0 %] | 360 | 16.7 % | [12.8 %, 20.6 %] |
| E0 | 240 | 62.5 % | [56.2 %, 68.8 %] | 360 | 0.0 % | [0.0 %, 0.0 %] |
| E | 240 | 100.0 % | [100.0 %, 100.0 %] | 360 | 66.7 % | [61.9 %, 71.4 %] |

### (d) Sesgo de letra en T1 (la posición de la correcta sí se barajó, balanceada: n/4 por letra y persona)

| | A | B | C | D |
|---|---|---|---|---|
| letra correcta (n) | 150 | 150 | 150 | 150 |
| elegida por A | 25.0 % | 25.0 % | 25.0 % | 25.0 % |
| elegida por B | 26.0 % | 25.0 % | 24.0 % | 25.0 % |
| elegida por C | 25.0 % | 25.0 % | 25.0 % | 25.0 % |
| elegida por D | 26.0 % | 25.0 % | 24.0 % | 25.0 % |
| elegida por E0 | 26.0 % | 24.0 % | 25.0 % | 25.0 % |
| elegida por E | 25.0 % | 25.0 % | 25.0 % | 25.0 % |

### (b) ampliado: acierto en T1 según C trajo o no la nota correcta

| Brazo | La trajo: n | acierto | IC 95 % | No la trajo: n | acierto | IC 95 % |
|---|---|---|---|---|---|---|
| A | 399 | 39.8 % | [35.1 %, 44.6 %] | 201 | 40.3 % | [33.3 %, 47.3 %] |
| B | 399 | 90.2 % | [87.2 %, 93.0 %] | 201 | 89.6 % | [85.1 %, 93.5 %] |
| C | 399 | 60.9 % | [56.1 %, 65.7 %] | 201 | 58.2 % | [51.2 %, 64.7 %] |
| E | 399 | 80.5 % | [76.4 %, 84.2 %] | 201 | 79.1 % | [73.6 %, 84.6 %] |

### (e) Complementariedad de E y C en T1

| | n | Ambos | Solo E | Solo C | Ninguno | Al menos uno |
|---|---|---|---|---|---|---|
| p1 | 200 | 120 | 40 | 0 | 40 | 80.0 % |
| p2 | 200 | 120 | 40 | 0 | 40 | 80.0 % |
| p3 | 200 | 120 | 40 | 0 | 40 | 80.0 % |
| Las tres | 600 | 360 | 120 | 0 | 120 | 80.0 % |
