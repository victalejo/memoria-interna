# Tabla de desarrollo A–D

Máquina: **iap-dev-01 (CPU, float32, 6 hilos)**. Plantilla: `asistente-a`. Configuración de C elegida: `base-n10-sinpref`. Personas de desarrollo d1 y d2. IC 95 % por bootstrap (10.000 remuestreos dentro de cada persona, semilla 0).

## Elección de plantilla (A y B en T1 de desarrollo, las 4 candidatas; la elegida marcada con ★)

| Plantilla | n | A | IC 95 % A | B | IC 95 % B | B por persona |
|---|---|---|---|---|---|---|
| sin-encabezado-a | 400 | 40.5 % | [35.8 %, 45.2 %] | 86.0 % | [82.5 %, 89.2 %] | d1 85.0 % · d2 87.0 % |
| sin-encabezado-b | 400 | 27.0 % | [22.8 %, 31.2 %] | 79.8 % | [75.8 %, 83.5 %] | d1 80.5 % · d2 79.0 % |
| ★ asistente-a | 400 | 39.5 % | [34.8 %, 44.2 %] | 88.2 % | [85.0 %, 91.2 %] | d1 87.0 % · d2 89.5 % |
| asistente-b | 400 | 30.5 % | [26.0 %, 35.0 %] | 85.5 % | [82.0 %, 88.8 %] | d1 86.0 % · d2 85.0 % |

## Acierto por brazo y examen

| Brazo | Examen | n | Acierto | IC 95 % | Por persona |
|---|---|---|---|---|---|
| A | T1 | 400 | 39.5 % | [34.8 %, 44.2 %] | d1 41.0 % (n=200) · d2 38.0 % (n=200) |
| A | T2 | 800 | 50.0 % | [46.5 %, 53.4 %] | d1 49.8 % (n=400) · d2 50.2 % (n=400) |
| B | T1 | 400 | 88.2 % | [85.0 %, 91.2 %] | d1 87.0 % (n=200) · d2 89.5 % (n=200) |
| B | T2 | 800 | 84.9 % | [82.4 %, 87.2 %] | d1 84.8 % (n=400) · d2 85.0 % (n=400) |
| C | T1 | 400 | 73.0 % | [68.5 %, 77.2 %] | d1 69.5 % (n=200) · d2 76.5 % (n=200) |
| C | T2 | 800 | 53.5 % | [50.1 %, 56.9 %] | d1 53.2 % (n=400) · d2 53.8 % (n=400) |
| D | T1 | 400 | 51.7 % | [46.8 %, 56.8 %] | d1 53.0 % (n=200) · d2 50.5 % (n=200) |
| D | T2 | 800 | 50.0 % | [46.5 %, 53.4 %] | d1 50.0 % (n=400) · d2 50.0 % (n=400) |

## A frente al azar

- T1: A = 39.5 % (n=400), IC [34.8 %, 44.2 %]; azar = 25.0 %; el IC no incluye el azar.
- T2: A = 50.0 % (n=800), IC [46.5 %, 53.4 %]; azar = 50.0 %; el IC incluye el azar.

## Tasa de «sí» en T2

| Brazo | Total | Si la nota existe | Si nunca se guardó |
|---|---|---|---|
| A | 99.8 % | 99.8 % | 99.8 % |
| B | 65.1 % | 100.0 % | 30.2 % |
| C | 96.5 % | 100.0 % | 93.0 % |
| D | 100.0 % | 100.0 % | 100.0 % |

## Diferencias pareadas (puntos porcentuales)

| Diferencia | Examen | n | Puntos | IC 95 % |
|---|---|---|---|---|
| B-A | T1 | 400 | +48.8 | [+43.8, +53.5] |
| B-A | T2 | 800 | +34.9 | [+31.6, +38.2] |
| B-C | T1 | 400 | +15.2 | [+11.0, +19.8] |
| B-C | T2 | 800 | +31.4 | [+28.1, +34.8] |

## Las 12 configuraciones de C (la elegida marcada con ★)

| Configuración | n T1 | T1 | IC T1 | Por persona T1 | T2 |
|---|---|---|---|---|---|
| small-n3-pref | 400 | 68.0 % | [63.5 %, 72.5 %] | d1 68.0 % (n=200) · d2 68.0 % (n=200) | no corrida |
| small-n3-sinpref | 400 | 70.0 % | [65.5 %, 74.2 %] | d1 68.5 % (n=200) · d2 71.5 % (n=200) | no corrida |
| small-n5-pref | 400 | 70.8 % | [66.2 %, 75.2 %] | d1 69.0 % (n=200) · d2 72.5 % (n=200) | no corrida |
| small-n5-sinpref | 400 | 71.2 % | [66.8 %, 75.8 %] | d1 71.5 % (n=200) · d2 71.0 % (n=200) | no corrida |
| small-n10-pref | 400 | 70.8 % | [66.2 %, 75.2 %] | d1 70.5 % (n=200) · d2 71.0 % (n=200) | no corrida |
| small-n10-sinpref | 400 | 72.8 % | [68.2 %, 77.0 %] | d1 72.5 % (n=200) · d2 73.0 % (n=200) | no corrida |
| base-n3-pref | 400 | 71.2 % | [66.8 %, 75.8 %] | d1 70.5 % (n=200) · d2 72.0 % (n=200) | no corrida |
| base-n3-sinpref | 400 | 71.0 % | [66.5 %, 75.2 %] | d1 69.5 % (n=200) · d2 72.5 % (n=200) | no corrida |
| base-n5-pref | 400 | 70.2 % | [65.8 %, 74.8 %] | d1 71.5 % (n=200) · d2 69.0 % (n=200) | no corrida |
| base-n5-sinpref | 400 | 70.8 % | [66.2 %, 75.2 %] | d1 69.5 % (n=200) · d2 72.0 % (n=200) | no corrida |
| base-n10-pref | 400 | 70.8 % | [66.2 %, 75.2 %] | d1 70.0 % (n=200) · d2 71.5 % (n=200) | no corrida |
| ★ base-n10-sinpref | 400 | 73.0 % | [68.5 %, 77.2 %] | d1 69.5 % (n=200) · d2 76.5 % (n=200) | 53.5 % (n=800) |

## Tokens de prompt y latencia (medidos en iap-dev-01 (CPU, float32, 6 hilos))

| Brazo | n | Tokens de prompt (media) | Tokens procesados (media) | Latencia s (media / mediana) |
|---|---|---|---|---|
| A | 1200 | 68 | 68 | 2.23 / 2.10 |
| B | 1200 | 90 | 90 | 2.55 / 2.30 |
| C | 1200 | 289 | 289 | 6.11 / 5.96 |
| D | 1200 | 4501 | 57 | 3.31 / 2.97 |

## D según la nota esté dentro o fuera de la ventana deslizante

| Examen | Nota | n | Acierto | IC 95 % | Por persona |
|---|---|---|---|---|---|
| T1 | dentro | 362 | 53.0 % | [47.8 %, 58.3 %] | d1 54.1 % (n=181) · d2 51.9 % (n=181) |
| T1 | fuera | 38 | 39.5 % | [23.7 %, 55.3 %] | d1 42.1 % (n=19) · d2 36.8 % (n=19) |
| T2 | dentro | 367 | 100.0 % | [100.0 %, 100.0 %] | d1 100.0 % (n=184) · d2 100.0 % (n=183) |
| T2 | fuera | 33 | 100.0 % | [100.0 %, 100.0 %] | d1 100.0 % (n=16) · d2 100.0 % (n=17) |

> Al borrar 50 notas el prefijo de D pierde ~1.100 tokens y vuelve a caber en la ventana de 4.096: el antes/después de D en T3 mezcla dos efectos (hay menos notas y las notas más viejas pasan a verse en las capas deslizantes).

## Reglas de selección (fijadas antes de ver resultados; commit = donde quedó escrita)

### Plantilla

> Gana la plantilla con mayor exactitud de B en T1 de desarrollo (d1 + d2, 400 ítems). Empate: la primera de las cuatro candidatas.

- plan: commit `20dfb97` (2026-11-27T14:31:29-05:00)
- código (seleccion.py): commit `4e304bd` (2026-11-27T23:37:38+00:00)
- bitácora: commit `949cf15` (2026-11-27T23:57:21+00:00)

### C

> Gana la configuración de C (de las 12) con mayor exactitud en T1 de desarrollo (d1 + d2, 400 ítems). Empate exacto: se corre T2 de las empatadas y gana la mayor. Empate otra vez: menor n, luego bge-small antes que bge-base, luego sin prefijo de consulta.

- plan: commit `20dfb97` (2026-11-27T14:31:29-05:00)
- código (seleccion.py): commit `4e304bd` (2026-11-27T23:37:38+00:00)
- bitácora: commit `949cf15` (2026-11-27T23:57:21+00:00)

### E

> Búsqueda por etapas, como máximo 13 configuraciones más E0, todas sobre la misma memoria guardada:
> 1. `k` en {4, 8, 16, 32} con puntaje nativo, sin umbral, todas las capas.
> 2. Con el mejor `k`: nativo con umbral en {μ, μ + σ} (media y desviación del puntaje de memoria medidas en 20 preguntas de `d1`); coseno con umbral en {ninguno, 0,25, 0,5}.
> 3. Con lo mejor: capas en {0–12, 13–25, 9–17}.
> Las etapas se deciden con T1 de desarrollo. T2 se corre para las 3 mejores y para E0.
> Regla de selección, fija desde ahora: entre las que tienen T2 de desarrollo no más de 5 puntos por debajo de C, la de mayor T1. Si ninguna lo cumple, la de mayor T1. Empate dentro de 0,5 puntos: menor `k`, luego menos capas. E0 compite como candidata.

- plan: commit `20dfb97` (2026-11-27T14:31:29-05:00)
