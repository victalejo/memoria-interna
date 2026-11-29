# P1–P4 reales y E0 en desarrollo

Máquina: **Colab (NVIDIA L4, float32)**. Plantilla: `asistente-a`. C de referencia: `base-n10-sinpref`. IC 95 % por bootstrap (10.000 remuestreos dentro de cada persona, semilla 0).

## P1–P4 reales (d1, 20 ítems; tolerancia de P2–P4 0.05, de P1 0.001, d prompt-entero/caché = 3.2e-05)

Resultado: **PASAN**; controles negativos detectados todos.

- **P1** pasa: diferencia honesta máxima 4.97e-05; misma opción 20/20 con margen > tol.
  - control hueco_corrido_en_1: supera la tolerancia en 20/20 ítems (mediana 0.0599, 1.21e+03× la honesta): detectado.
  - control nota_con_un_token_menos: supera la tolerancia en 20/20 ítems (mediana 0.452, 9.1e+03× la honesta): detectado.
  - control nota_de_otro_item: supera la tolerancia en 20/20 ítems (mediana 6.51, 1.31e+05× la honesta): detectado.
- **P2** pasa: tensores iguales, logits iguales bit a bit 5/5, repetible True.
  - control (la memoria completa (sin borrar) difiere de la que se borró): logits distintos 5/5: detectado.
- **P3** pasa: memoria vacía igual a la original bit a bit 20/20.
  - control (con una nota en memoria): logits distintos 20/20, supera la tolerancia en 20/20: detectado.
- **P4** pasa: filtro neutro igual a E0 bit a bit 10/10 (memoria de 4391 tokens), E0 repetible True.
  - control (k = 1 (nativo) difiere de E0): logits distintos 5/5: detectado.

## E0 en desarrollo

| Examen | n | Acierto | IC 95 % | Por persona |
|---|---|---|---|---|
| T1 | 400 | 26.5 % | [22.2 %, 31.0 %] | d1 27.0 % (n=200) · d2 26.0 % (n=200) |
| T2 | 800 | 50.1 % | [46.6 %, 53.5 %] | d1 50.2 % (n=400) · d2 50.0 % (n=400) |

## Diferencias pareadas (puntos porcentuales)

| Diferencia | Examen | n | Puntos | IC 95 % |
|---|---|---|---|---|
| E0-C | T1 | 400 | -46.5 | [-52.8, -40.0] |
| E0-C | T2 | 800 | -3.4 | [-4.8, -2.1] |
| E0-D | T1 | 400 | -25.2 | [-32.0, -18.5] |
| E0-D | T2 | 800 | +0.1 | [+0.0, +0.4] |

## Tasa de «sí» en T2

| Brazo | Total | Si la nota existe | Si nunca se guardó |
|---|---|---|---|
| A | 99.8 % | 99.8 % | 99.8 % |
| B | 65.1 % | 100.0 % | 30.2 % |
| C | 96.5 % | 100.0 % | 93.0 % |
| D | 100.0 % | 100.0 % | 100.0 % |
| E0 | 99.9 % | 100.0 % | 99.8 % |

## Tokens de prompt y latencia (medidos en Colab (NVIDIA L4, float32))

| Brazo | n | Tokens de prompt (media) | Tokens procesados (media) | Latencia s (media / mediana) |
|---|---|---|---|---|
| A | 1200 | 68 | 68 | 0.07 / 0.06 |
| B | 1200 | 90 | 90 | 0.09 / 0.08 |
| C | 1200 | 289 | 289 | 0.23 / 0.23 |
| D | 1200 | 4501 | 57 | 0.12 / 0.11 |
| E0 | 1200 | 68 | 68 | 0.12 / 0.11 |

## Análisis secundarios (A–D y E0; no deciden el veredicto)

### (a) T2 sin sesgo: AUC del margen logp(sí) − logp(no), guardados contra nunca guardados

| Brazo | AUC | IC 95 % | «sí» si la nota existe | «sí» si nunca se guardó | n guardadas / nunca |
|---|---|---|---|---|---|
| A | 0.500 | [0.462, 0.540] | 99.8 % | 99.8 % | 400 / 400 |
| B | 1.000 | [1.000, 1.000] | 100.0 % | 30.2 % | 400 / 400 |
| C | 0.892 | [0.869, 0.914] | 100.0 % | 93.0 % | 400 / 400 |
| D | 0.492 | [0.453, 0.531] | 100.0 % | 100.0 % | 400 / 400 |
| E0 | 0.505 | [0.472, 0.538] | 100.0 % | 99.8 % | 400 / 400 |

> C2 tiene dos condiciones (enmienda del 29 nov: exactitud de E en T2 ≥ C − 5 puntos y AUC de E ≥ AUC de C − 0,05). Un brazo que dice «sí» casi siempre queda cerca del 50 % de exactitud en T2 aunque su AUC sea alto; por eso la exactitud sola es fácil de cumplir cuando C está casi en el azar y la segunda condición mira el AUC.

### (b) Premisa de la apuesta: ¿la nota correcta está entre las recuperadas por C? (T1)

- La nota correcta estaba entre las recuperadas en el **76.5 %** de 400 preguntas (IC [72.2 %, 80.5 %]).

| C | n | Acierto | IC 95 % |
|---|---|---|---|
| la trajo | 306 | 76.8 % | [71.9 %, 81.4 %] |
| no la trajo | 94 | 60.6 % | [51.1 %, 70.2 %] |

### (c) Fuga de T1: acierto según A acierte o falle

| Brazo | A acierta: n | acierto | IC 95 % | A falla: n | acierto | IC 95 % |
|---|---|---|---|---|---|---|
| B | 158 | 99.4 % | [98.1 %, 100.0 %] | 242 | 81.0 % | [76.0 %, 86.0 %] |
| C | 158 | 88.0 % | [82.9 %, 93.0 %] | 242 | 63.2 % | [57.0 %, 69.4 %] |
| D | 158 | 82.9 % | [76.6 %, 88.6 %] | 242 | 31.4 % | [25.6 %, 37.2 %] |
| E0 | 158 | 19.6 % | [13.9 %, 25.9 %] | 242 | 31.0 % | [25.2 %, 36.8 %] |

### (d) Sesgo de letra en T1 (la posición de la correcta sí se barajó, balanceada: n/4 por letra y persona)

| | A | B | C | D |
|---|---|---|---|---|
| letra correcta (n) | 100 | 100 | 100 | 100 |
| elegida por A | 13.8 % | 28.5 % | 32.8 % | 25.0 % |
| elegida por B | 22.8 % | 24.5 % | 26.5 % | 26.2 % |
| elegida por C | 23.8 % | 18.0 % | 27.8 % | 30.5 % |
| elegida por D | 19.8 % | 19.2 % | 43.8 % | 17.2 % |
| elegida por E0 | 91.0 % | 0.0 % | 1.5 % | 7.5 % |
