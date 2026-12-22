# Memoria interna en modelos pequeños: informe

## Veredicto (6.5): A medias

Prueba corrida una sola vez con tres personas ficticias de 200 notas. Gemma-2 2B, Colab (NVIDIA L4, float32). E = `coseno-k4-sin-c0-12`, C = `base-n10-sinpref`, elegidas en desarrollo y congeladas antes de abrir la prueba. Brazos: A sin memoria; B nota exacta; C buscador; D todas las notas; E0 memoria sin filtro; E memoria con filtro.

| Criterio | Qué exige | Medido | Cumple |
|---|---|---|---|
| V0 el examen sirve | B − A en T1 ≥ 20 puntos | +47.2 puntos [+43.0; +51.3] | sí |
| V1 hay espacio | B − C en T1 ≥ 10 puntos | +13.8 puntos [+10.5; +17.2] | sí |
| ventaja demostrada | E − C en T1 ≥ 10 puntos y el intervalo excluye el cero | -2.7 puntos [-6.7; +1.2] | **no** |
| C2 (i) exactitud en T2 | exactitud de E ≥ exactitud de C − 5 puntos en T2 | +38.2 puntos [+35.4; +41.2] | sí |
| C2 (ii) AUC en T2 | AUC de E ≥ AUC de C − 0,05 en T2 | +0.066 (AUC) | sí |
| C2 no pierde en lo directo | (i) exactitud de E ≥ C − 5 puntos y (ii) AUC de E ≥ AUC de C − 0,05, ambas en T2 | +38.2 puntos [+35.4; +41.2] | sí |
| C3 borrar borra | P2 real pasa; notas no borradas: sin bajas de 2 puntos o más con intervalo que excluya el cero | +0.0 puntos | sí |

## Resultados y costos

| Brazo | T1 (azar 25 %) | T2 (azar 50 %) | AUC de T2 | Latencia por pregunta (T1 / T2) | Tokens de prompt (T1 / T2) |
|---|---|---|---|---|---|
| A | 42.2 % [38.3; 46.2] | 50.2 % [47.3; 53.0] | 0.509 | 0.091 / 0.062 s | 112 / 45 |
| B | 89.3 % [86.8; 91.7] | 86.7 % [84.7; 88.6] | 1.000 | 0.106 / 0.072 s | 133 / 67 |
| C | 75.5 % [72.0; 78.8] | 52.9 % [50.1; 55.7] | 0.905 | 0.244 / 0.199 s | 340 / 256 |
| D | 53.2 % [49.3; 57.2] | 50.0 % [47.2; 52.8] | 0.413 | 0.134 / 0.102 s | 4466 / 4399 |
| E0 | 26.8 % [23.3; 30.5] | 50.0 % [47.2; 52.8] | 0.512 | 0.146 / 0.110 s | 112 / 45 |
| E | 72.8 % [69.2; 76.3] | 91.2 % [89.6; 92.8] | 0.971 | 0.132 / 0.097 s | 112 / 45 |

En desarrollo (d1 y d2), T1 / T2: A 39,5 / 50,0; B 88,2 / 84,9; C 73,0 / 53,5; D 51,7 / 50,0; E0 26,5 / 50,1; E 70,5 / 92,0 %.

Tamaño de la memoria, en MB por nota (RAM / disco): p1 4.59 / 4.59 (200 notas, 4314 tokens); p2 4.76 / 4.76 (200 notas, 4467 tokens); p3 4.56 / 4.56 (200 notas, 4282 tokens). Preferencias contradictorias, pares candidatos (coseno ≥ 0,8 con el codificador de C; conteo automático, sin revisar a mano): p1 80; p2 84; p3 80.

E − C por persona, en puntos:

| Persona | T1 | T2 |
|---|---|---|
| p1 | -1.5 [-8.0; +5.0] | +39.5 [+34.5; +44.5] |
| p2 | -2.5 [-9.5; +4.5] | +37.8 [+32.8; +43.0] |
| p3 | -4.0 [-10.5; +2.5] | +37.5 [+32.5; +42.2] |
| Las tres | -2.7 [-6.7; +1.2] | +38.2 [+35.4; +41.2] |

A frente al azar. T1: A 42.2 % [38.3; 46.2], +17.2 puntos sobre el azar. Azar: 25 %. T2: A 50.2 % [47.3; 53.0], +0.2 puntos. Azar: 50 %.

Borrado de 50 notas por persona (notas borradas; se reporta, no decide). En D el antes/después mezcla dos efectos: hay menos notas y el prefijo vuelve a caber en la ventana de 4.096 tokens.

| Brazo | T1 antes | T1 después | A en las mismas | Después − A | «sí» en T2 antes → después | «sí» en nunca guardados (después) |
|---|---|---|---|---|---|---|
| C | 76.0 % [68.7; 82.7] | 56.7 % [48.7; 64.7] | 37.3 % [30.0; 45.3] | +19.3 [+11.3; +27.3] | 100.0 % → 94.0 % | 93.5 % |
| D | 53.3 % [45.3; 61.3] | 52.7 % [44.7; 60.7] | 37.3 % [30.0; 45.3] | +15.3 [+8.0; +22.7] | 100.0 % → 98.7 % | 99.7 % |
| E | 76.0 % [69.3; 82.7] | 68.0 % [60.7; 75.3] | 37.3 % [30.0; 45.3] | +30.7 [+20.7; +40.0] | 94.7 % → 9.3 % | 11.7 % |

## Desviaciones del plan y enmiendas

- **Plataforma:** del Mac a iap-dev-01 con CPU (27 nov 2026) y de ahí a Colab con L4 (28 nov). Lo de CPU quedó como piloto y no se mezcla.
- **P1:** la tolerancia bajó de 0,05 a 0,001 el 29 nov, antes de la corrida en GPU: en el piloto, un control con el hueco corrido en 1 no se detectaba (mediana 0,06) y la diferencia honesta era de 1,6e-5.
- **C3 y veredictos sin nombre:** corregidos por Victor el 27 nov, antes de correr nada.
- **C2 (ii), la condición del AUC, es una enmienda.** Se propuso el 28 nov, tras ver los resultados de A–D y antes de existir un número de E0, pero se registró el 29 nov, ya conocido E0 del piloto (T2 50,1 %, AUC 0,505) y antes de cualquier número de E con filtro. Solo puede endurecer el veredicto.
- **Pausa del 29 nov al 21 dic:** el equipo se formateó y el repositorio se restauró de un respaldo. La prueba no se había corrido (declaración de Victor; el respaldo no traía etiqueta, `congelada.json` ni `resultados/prueba/`); la puerta de reanudación en la VM nueva pasó (2026-12-22: misma opción en 800 de 800 preguntas de d1, diferencia máxima de log-probabilidad 0.0e+00, tolerancia 1e-04).
- **Brazo F (Doc-to-LoRA, opcional):** no se corrió.

## Lo que no funcionó

- Criterios que no se cumplieron: ventaja demostrada.
- La memoria sin filtro (E0) da 26.8 % en T1, frente a 42.2 % sin memoria (A). En desarrollo se degradaba al crecer la memoria: 88,2 % con 1, 80,0 % con 10, 68,5 % con 50, 26,5 % con 200 notas.
- En T2, C da 52.9 % de exactitud con AUC 0.905. Cuanto más cerca esté del azar (50 %), más fácil es la parte (i) de C2; por eso existe la parte (ii), sobre el AUC.
- El examen deja ver parte de la respuesta: sin memoria, A acierta 42.2 % en T1. Azar: 25 %.

## Límites

- Con una sola nota, leer la memoria equivale a tenerla en el prompt (P1). Con varias notas es una aproximación (6.2): cada nota se codifica por separado y no ve a las demás.
- E lee toda la memoria en las capas de ventana deslizante; D queda recortado a los últimos 4.096 tokens.
- T2 mide reconocimiento literal, no paráfrasis. Todo está en inglés y con un solo modelo.

## Qué se probaría después

- Si el filtro trae la nota correcta (análisis ya declarado para después del veredicto).
- Valores de k menores que 4: el mejor fue el más bajo de la rejilla y no se exploró por debajo.
- Español y preguntas directas parafraseadas.

Tabla completa y análisis secundarios (a)–(e): `resultados/prueba/tabla_prueba.md`.
