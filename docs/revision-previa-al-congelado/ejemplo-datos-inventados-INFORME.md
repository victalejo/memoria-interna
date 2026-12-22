> **EJEMPLO CON DATOS INVENTADOS.** Solo muestra el formato; ningún número es un resultado de la prueba, que no se ha corrido.

# Memoria interna en modelos pequeños: informe

## Veredicto (6.5): Seguir

Prueba corrida una sola vez con tres personas ficticias de 200 notas. Gemma-2 2B, Colab (NVIDIA L4, float32). E = `coseno-k4-sin-c0-12`, C = `base-n10-sinpref`, elegidas en desarrollo y congeladas antes de abrir la prueba. Brazos: A sin memoria; B nota exacta; C buscador; D todas las notas; E0 memoria sin filtro; E memoria con filtro.

| Criterio | Qué exige | Medido | Cumple |
|---|---|---|---|
| V0 el examen sirve | B − A en T1 ≥ 20 puntos | +50.0 puntos [+46.2; +54.0] | sí |
| V1 hay espacio | B − C en T1 ≥ 10 puntos | +30.0 puntos [+26.5; +33.7] | sí |
| ventaja demostrada | E − C en T1 ≥ 10 puntos y el intervalo excluye el cero | +20.0 puntos [+16.8; +23.2] | sí |
| C2 (i) exactitud en T2 | exactitud de E ≥ exactitud de C − 5 puntos en T2 | +35.0 puntos [+32.3; +37.8] | sí |
| C2 (ii) AUC en T2 | AUC de E ≥ AUC de C − 0,05 en T2 | +0.000 (AUC) | sí |
| C2 no pierde en lo directo | (i) exactitud de E ≥ C − 5 puntos y (ii) AUC de E ≥ AUC de C − 0,05, ambas en T2 | +35.0 puntos [+32.3; +37.8] | sí |
| C3 borrar borra | P2 real pasa; notas no borradas: sin bajas de 2 puntos o más con intervalo que excluya el cero | +0.0 puntos | sí |

## Resultados

| Brazo | T1 (azar 25 %) | T2 (azar 50 %) | AUC de T2 | «sí» si se guardó / si nunca |
|---|---|---|---|---|
| A | 40.0 % [36.2; 43.8] | 50.0 % [47.2; 52.8] | 0.500 | 50.0 % / 50.0 % |
| B | 90.0 % [87.7; 92.3] | 85.0 % [82.9; 87.0] | 1.000 | 85.0 % / 15.0 % |
| C | 60.0 % [56.2; 63.8] | 55.0 % [52.2; 57.8] | 1.000 | 55.0 % / 45.0 % |
| D | 50.0 % [46.0; 54.0] | 50.0 % [47.2; 52.8] | 0.500 | 50.0 % / 50.0 % |
| E0 | 25.0 % [21.5; 28.5] | 50.0 % [47.2; 52.8] | 0.500 | 50.0 % / 50.0 % |
| E | 80.0 % [76.8; 83.2] | 90.0 % [88.2; 91.7] | 1.000 | 90.0 % / 10.0 % |

E − C por persona, en puntos:

| Persona | T1 | T2 |
|---|---|---|
| p1 | +20.0 [+14.5; +25.5] | +35.0 [+30.2; +39.8] |
| p2 | +20.0 [+14.5; +25.5] | +35.0 [+30.2; +39.8] |
| p3 | +20.0 [+14.5; +25.5] | +35.0 [+30.2; +39.8] |
| Las tres | +20.0 [+16.8; +23.2] | +35.0 [+32.3; +37.8] |

A frente al azar. T1: A 40.0 % [36.2; 43.8], +15.0 puntos sobre el azar. Azar: 25 %. T2: A 50.0 % [47.2; 52.8], +0.0 puntos. Azar: 50 %.

Borrado de 50 notas por persona (notas borradas; se reporta, no decide):

| Brazo | T1 antes | T1 después | A en las mismas | Después − A | «sí» en T2 antes → después | «sí» en nunca guardados (después) |
|---|---|---|---|---|---|---|
| C | 62.0 % [54.0; 70.0] | 42.0 % [34.0; 50.0] | 42.0 % [34.0; 50.0] | +0.0 [+0.0; +0.0] | 56.0 % → 0.0 % | 45.0 % |
| D | 52.0 % [44.0; 60.0] | 42.0 % [34.0; 50.0] | 42.0 % [34.0; 50.0] | +0.0 [+0.0; +0.0] | 52.0 % → 0.0 % | 50.0 % |
| E | 80.0 % [73.3; 86.0] | 42.0 % [34.0; 50.0] | 42.0 % [34.0; 50.0] | +0.0 [+0.0; +0.0] | 90.0 % → 0.0 % | 10.0 % |

## Costos

| Brazo | Latencia media por pregunta (T1 / T2) | Tokens de prompt (T1 / T2) | Tokens procesados (T1 / T2) |
|---|---|---|---|
| A | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |
| B | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |
| C | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |
| D | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |
| E0 | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |
| E | 0.100 s / 0.100 s | 70 / 70 | 70 / 70 |

Tamaño de la memoria, en MB por nota (RAM / disco): p1 4.68 / 4.68 (200 notas, 4400 tokens); p2 4.68 / 4.68 (200 notas, 4400 tokens); p3 4.68 / 4.68 (200 notas, 4400 tokens). Preferencias contradictorias, pares candidatos (coseno ≥ 0,8 con el codificador de C; conteo automático, sin revisar a mano): p1 3; p2 3; p3 3.

## Lo que no funcionó

- Todos los criterios se cumplieron.
- La memoria sin filtro (E0) da 25.0 % en T1, frente a 40.0 % sin memoria (A). En desarrollo se degradaba al crecer la memoria: 88 % con 1 nota, 80 % con 10, 69 % con 50 y 27 % con 200.
- En T2, C da 55.0 % de exactitud con AUC 1.000. Cuanto más cerca esté del azar (50 %), más fácil es la parte (i) de C2; por eso existe la parte (ii), sobre el AUC.
- El examen deja ver parte de la respuesta: sin memoria, A acierta 40.0 % en T1. Azar: 25 %.

## Límites

- Con una sola nota, leer la memoria equivale a tenerla en el prompt (P1). Con varias notas es una aproximación (6.2): cada nota se codifica por separado y no ve a las demás.
- E lee toda la memoria en las capas de ventana deslizante; D queda recortado a los últimos 4.096 tokens.
- T2 mide reconocimiento literal, no paráfrasis. Todo está en inglés y con un solo modelo.

## Qué se probaría después

- Si el filtro trae la nota correcta (análisis ya declarado para después del veredicto).
- Valores de k menores que 4: el mejor fue el más bajo de la rejilla y no se exploró por debajo.
- Español y preguntas directas parafraseadas.

Tabla completa y análisis secundarios (a)–(e): `resultados/prueba/tabla_prueba.md`.
