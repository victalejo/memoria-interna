# Punto 3 de revisión: ajuste del filtro E en desarrollo (antes de congelar)

Máquina: **Colab (NVIDIA L4, float32)**. Plantilla `asistente-a`. C de referencia `base-n10-sinpref`. Umbrales calibrados: μ = -4.0147, σ = 2.9859. IC 95 % por bootstrap (10.000 remuestreos dentro de cada persona, semilla 0). **E elegida por la regla: `coseno-k4-sin-c0-12`.**

## Todas las configuraciones en T1 (d1 + d2, 400 preguntas)

| Etapa | Configuración | k | Puntaje | Umbral | Capas | n | Acierto T1 | IC 95 % | Por persona | letra elegida (A/B/C/D) | Latencia s | T2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `nativo-k4-sin-todas` | 4 | nativo | ninguno | todas (26) | 400 | 66.8 % | [62.3 %, 71.2 %] | d1 64.0 % (n=200) · d2 69.5 % (n=200) | 30 % / 25 % / 23 % / 22 % | 0.15 | – |
| 1 | `nativo-k8-sin-todas` | 8 | nativo | ninguno | todas (26) | 400 | 65.8 % | [61.3 %, 70.2 %] | d1 62.0 % (n=200) · d2 69.5 % (n=200) | 32 % / 20 % / 23 % / 25 % | 0.15 | – |
| 1 | `nativo-k16-sin-todas` | 16 | nativo | ninguno | todas (26) | 400 | 63.2 % | [58.5 %, 68.0 %] | d1 63.5 % (n=200) · d2 63.0 % (n=200) | 28 % / 21 % / 23 % / 28 % | 0.15 | – |
| 1 | `nativo-k32-sin-todas` | 32 | nativo | ninguno | todas (26) | 400 | 61.8 % | [57.0 %, 66.5 %] | d1 61.5 % (n=200) · d2 62.0 % (n=200) | 20 % / 20 % / 24 % / 36 % | 0.15 | – |
| 2 | `nativo-k4-mu-todas` | 4 | nativo | mu | todas (26) | 400 | 67.8 % | [63.0 %, 72.2 %] | d1 65.5 % (n=200) · d2 70.0 % (n=200) | 29 % / 24 % / 24 % / 23 % | 0.15 | – |
| 2 | `nativo-k4-mumassigma-todas` | 4 | nativo | mu+sigma | todas (26) | 400 | 66.5 % | [61.8 %, 71.0 %] | d1 62.5 % (n=200) · d2 70.5 % (n=200) | 30 % / 24 % / 24 % / 23 % | 0.16 | – |
| 2 | `coseno-k4-sin-todas` | 4 | coseno | ninguno | todas (26) | 400 | 69.2 % | [64.8 %, 73.8 %] | d1 67.5 % (n=200) · d2 71.0 % (n=200) | 27 % / 25 % / 23 % / 25 % | 0.18 | sí |
| 2 | `coseno-k4-0.25-todas` | 4 | coseno | 0.25 | todas (26) | 400 | 67.0 % | [62.5 %, 71.5 %] | d1 69.0 % (n=200) · d2 65.0 % (n=200) | 25 % / 22 % / 30 % / 23 % | 0.18 | – |
| 2 | `coseno-k4-0.5-todas` | 4 | coseno | 0.5 | todas (26) | 400 | 41.0 % | [36.2 %, 45.8 %] | d1 42.0 % (n=200) · d2 40.0 % (n=200) | 16 % / 27 % / 32 % / 25 % | 0.18 | – |
| 3 | `coseno-k4-sin-c0-12` ★ | 4 | coseno | ninguno | 0-12 (13) | 400 | 70.5 % | [66.0 %, 75.0 %] | d1 68.0 % (n=200) · d2 73.0 % (n=200) | 22 % / 26 % / 25 % / 26 % | 0.13 | sí |
| 3 | `coseno-k4-sin-c13-25` | 4 | coseno | ninguno | 13-25 (13) | 400 | 53.0 % | [48.2 %, 58.0 %] | d1 52.0 % (n=200) · d2 54.0 % (n=200) | 10 % / 19 % / 40 % / 31 % | 0.14 | – |
| 3 | `coseno-k4-sin-c9-17` | 4 | coseno | ninguno | 9-17 (9) | 400 | 67.5 % | [63.0 %, 72.0 %] | d1 70.0 % (n=200) · d2 65.0 % (n=200) | 24 % / 22 % / 27 % / 26 % | 0.12 | sí |
| – | `E0` (sin filtro) | – | – | – | todas (26) | 400 | 26.5 % | [22.2 %, 31.0 %] | d1 27.0 % (n=200) · d2 26.0 % (n=200) | 91 % / 0 % / 2 % / 8 % | 0.15 | sí |

Referencias en los mismos ítems (T1 / T2): A 39.5 % / 50.0 %; B 88.2 % / 84.9 %; C 73.0 % / 53.5 %; D 51.7 % / 50.0 %; E0 26.5 % / 50.1 %.

## T2, AUC y tasa de «sí» de las 3 mejores y de E0

| Configuración | n | Acierto T2 | IC 95 % | Por persona | AUC | IC 95 % | «sí» si la nota existe | «sí» si nunca se guardó |
|---|---|---|---|---|---|---|---|---|
| `coseno-k4-sin-c0-12` | 800 | 92.0 % | [90.0 %, 93.9 %] | d1 92.8 % (n=400) · d2 91.2 % (n=400) | 0.975 | [0.965, 0.984] | 97.0 % | 13.0 % |
| `coseno-k4-sin-todas` | 800 | 89.0 % | [86.8 %, 91.1 %] | d1 88.2 % (n=400) · d2 89.8 % (n=400) | 0.979 | [0.969, 0.988] | 99.0 % | 21.0 % |
| `coseno-k4-sin-c9-17` | 800 | 50.7 % | [47.4 %, 54.1 %] | d1 50.5 % (n=400) · d2 51.0 % (n=400) | 0.766 | [0.734, 0.798] | 100.0 % | 98.5 % |
| `E0` | 800 | 50.1 % | [46.6 %, 53.5 %] | d1 50.2 % (n=400) · d2 50.0 % (n=400) | 0.505 | [0.472, 0.538] | 100.0 % | 99.8 % |
| C `base-n10-sinpref` (referencia) | 800 | 53.5 % | [50.1 %, 56.9 %] | – | 0.892 | [0.869, 0.914] | – | – |

## Traza de la regla de selección y C2 en sus dos partes

Regla (BITACORA.md, `daf0d5f` + corrección del 29 nov): entre las que cumplen en desarrollo (i) exactitud de T2 ≥ C − 5 puntos y (ii) AUC de T2 ≥ AUC de C − 0,05, la de mayor T1; si ninguna cumple, la de mayor T1; empate dentro de 0,5 puntos: menor k, luego menos capas; E0 compite.

C de referencia: exactitud T2 53.5 %, AUC 0.892.

| Candidata | k | Capas | T1 | T2 | AUC T2 | (i) T2 − C (puntos) | (ii) AUC − AUC de C | C2 |
|---|---|---|---|---|---|---|---|---|
| `coseno-k4-sin-c0-12` | 4 | 13 | 70.5 | 92.0 | 0.975 | +38.5 ✓ | +0.083 ✓ | **cumple** |
| `coseno-k4-sin-todas` | 4 | 26 | 69.2 | 89.0 | 0.979 | +35.5 ✓ | +0.087 ✓ | **cumple** |
| `coseno-k4-sin-c9-17` | 4 | 9 | 67.5 | 50.8 | 0.766 | -2.8 ✓ | -0.126 ✗ | no cumple |
| `E0` | – | 26 | 26.5 | 50.1 | 0.505 | -3.4 ✓ | -0.387 ✗ | no cumple |

- Cumplen C2: `coseno-k4-sin-c0-12`, `coseno-k4-sin-todas`. Regla aplicada: entre las que cumplen C2.
- Mayor T1 del grupo: 70.5 puntos; empatadas dentro de 0,5: `coseno-k4-sin-c0-12`.
- **Gana `coseno-k4-sin-c0-12`**: mayor T1 (70.5 puntos).

## E − C pareado (puntos porcentuales)

| Candidata | Examen | n | Puntos | IC 95 % |
|---|---|---|---|---|
| `coseno-k4-sin-c0-12` | T1 | 400 | -2.5 | [-7.2, +2.2] |
| `coseno-k4-sin-c0-12` | T2 | 800 | +38.5 | [+34.9, +42.0] |
| `coseno-k4-sin-todas` | T1 | 400 | -3.8 | [-8.5, +1.2] |
| `coseno-k4-sin-todas` | T2 | 800 | +35.5 | [+32.1, +38.9] |
| `coseno-k4-sin-c9-17` | T1 | 400 | -5.5 | [-10.0, -1.0] |
| `coseno-k4-sin-c9-17` | T2 | 800 | -2.8 | [-4.1, -1.5] |
| `E0` | T1 | 400 | -46.5 | [-52.8, -40.0] |
| `E0` | T2 | 800 | -3.4 | [-4.8, -2.1] |

