# Un modelo mayor, con las 200 notas en el prompt

Gemma 4 26B A4B, sin memoria interna. Los 123 pares están muy vistos, se eligieron porque Gemma 2 2B los acertaba en inglés y sus textos son sintéticos: es una señal, no una confirmación.

## Lecturas declaradas

| Lectura | Valor | |
|---|---|---|
| Basta un modelo mayor | P-200, 48.0 % de los pares; se pedía 80 % | **no** |
| Buscar todavía ayuda (informativa) | P-N10, 59.3 %; P-200, 48.0 %: +11.4 puntos | **sí** |

## Respuesta

| Corrida | Pares | Preguntas |
|---|---|---|
| B | 97.6 % [94.3; 100.0] | 98.8 % [97.2; 100.0] |
| P-200 | 48.0 % [39.0; 56.9] | 69.5 % [63.8; 75.2] |
| P-N10 | 59.3 % [50.4; 67.5] | 75.2 % [69.1; 80.9] |
| B (E4B) | 90.2 % [84.6; 95.1] | 94.7 % [91.5; 97.6] |
| P-N10 (E4B) | 52.8 % [43.9; 61.8] | 71.1 % [65.0; 76.8] |
| P-200 (E4B) | 22.8 % [15.4; 30.1] | 50.4 % [44.7; 56.1] |

| Diferencia, en puntos | Pares | Preguntas |
|---|---|---|
| B − B (E4B) | +7.3 [+1.6; +13.0] | +4.1 [+1.2; +7.3] |
| P-N10 − P-N10 (E4B) | +6.5 [-1.6; +14.6] | +4.1 [-1.2; +9.3] |
| P-200 − P-200 (E4B) | +25.2 [+15.4; +35.0] | +19.1 [+12.2; +26.0] |
| P-N10 − P-200 | +11.4 [-0.8; +22.8] | +5.7 [-2.0; +13.0] |
| P-200 − B | -49.6 [-58.5; -40.7] | -29.3 [-35.0; -23.6] |

**Otro orden.** En P-200-bis cambian 44 de 246 respuestas. Pares correctos: 59 con el primer orden y 60 con el otro, de 123; diferencia, +0.8 [-6.5; +8.1] puntos.

## Tokens, tiempo y probabilidad de las letras

Tokens, en promedio; tiempo, la mediana.

| Corrida | Preguntas | Tokens | ms | A+B+C+D por debajo de 0,5 | La menor |
|---|---|---|---|---|---|
| B | 246 | 98 | 181 | 0 | 1.000 |
| P-200 | 246 | 4776 | 644 | 1 | 0.018 |
| P-N10 | 246 | 311 | 197 | 2 | 0.001 |
| B (E4B) | 246 | 94 | 116 | 1 | 0.328 |
| P-N10 (E4B) | 246 | 307 | 88 | 0 | 0.516 |
| P-200 (E4B) | 246 | 4772 | 615 | 18 | 0.236 |
| P-200-bis | 246 | 4776 | 644 | 1 | 0.000 |

Carga del modelo, ya bajado: 16 s. Pico de memoria de la GPU: 53.2 GB.

Diferencias pareadas; bootstrap de 10.000 remuestreos por pares, semilla 0. Sin corregir por comparaciones múltiples.
