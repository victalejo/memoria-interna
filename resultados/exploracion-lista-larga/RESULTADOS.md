# La lista larga: 10 notas, 2 elegidas por Gemma 4 o las 200

Los 123 pares están muy vistos: esto sirve para escoger el diseño, no para confirmarlo.

## Lecturas declaradas

| Lectura | Valor | |
|---|---|---|
| La lista larga mejora | P-N10 − M-N: +6.5 [-3.3; +16.3] puntos de pares; P-N10, 52.8 % | **no** |
| Que elija Gemma mejora | M-J2 − M-N: -4.9 [-14.6; +4.9] puntos de pares; M-J2, 41.5 % | **no** |
| Hace falta buscar | P-200, 22.8 %; la mejor entre P-N10 y M-J2 es P-N10, 52.8 %: -30.1 puntos | **sí** |
| La memoria aguanta 10 (informativa) | M-N10 − P-N10: -12.2 [-21.1; -4.1] puntos de pares | **no** |

## Respuesta

M-N y P-N son las guardadas, de la misma GPU.

| Corrida | Pares | Preguntas | Recibe la nota exacta |
|---|---|---|---|
| B | 90.2 % [84.6; 95.1] | 94.7 % [91.5; 97.6] | 246 de 246 |
| P-N10 | 52.8 % [43.9; 61.8] | 71.1 % [65.0; 76.8] | 187 de 246 |
| M-N10 | 40.7 % [32.5; 49.6] | 64.2 % [58.1; 69.9] | 187 de 246 |
| P-Q10 | 39.8 % [30.9; 48.8] | 59.8 % [53.3; 66.3] | 137 de 246 |
| P-J2 | 43.9 % [35.0; 52.8] | 67.1 % [61.4; 72.8] | 137 de 246 |
| M-J2 | 41.5 % [32.5; 50.4] | 63.8 % [57.7; 69.9] | 137 de 246 |
| M-J1 | 30.9 % [22.8; 39.0] | 56.5 % [50.4; 62.6] | 92 de 246 |
| P-200 | 22.8 % [15.4; 30.1] | 50.4 % [44.7; 56.1] | 246 de 246 |
| M-N | 46.3 % [37.4; 55.3] | 65.4 % [58.9; 71.5] | 130 de 246 |
| P-N | 42.3 % [33.3; 51.2] | 63.4 % [56.9; 69.9] | 130 de 246 |

| Contra M-N, en puntos | Pares | Preguntas |
|---|---|---|
| B | +43.9 [+34.1; +52.9] | +29.3 [+23.2; +35.8] |
| P-N10 | +6.5 [-3.3; +16.3] | +5.7 [+0.0; +11.8] |
| M-N10 | -5.7 [-14.6; +4.1] | -1.2 [-7.7; +4.9] |
| P-Q10 | -6.5 [-16.3; +3.3] | -5.7 [-12.6; +0.8] |
| P-J2 | -2.4 [-13.0; +8.1] | +1.6 [-4.9; +8.1] |
| M-J2 | -4.9 [-14.6; +4.9] | -1.6 [-8.5; +5.3] |
| M-J1 | -15.4 [-26.0; -4.9] | -8.9 [-16.7; -1.2] |
| P-200 | -23.6 [-33.3; -13.8] | -15.0 [-21.5; -8.5] |
| P-N | -4.1 [-10.6; +2.4] | -2.0 [-6.5; +2.4] |

| Otras, descriptivas, en puntos | Pares | Preguntas |
|---|---|---|
| M-N10 − P-N10 | -12.2 [-21.1; -4.1] | -6.9 [-11.8; -2.0] |
| P-N10 − P-Q10 | +13.0 [+4.1; +22.0] | +11.4 [+4.9; +17.9] |
| P-N10 − P-N | +10.6 [+1.6; +20.3] | +7.7 [+2.0; +13.8] |
| M-J2 − P-J2 | -2.4 [-8.9; +3.3] | -3.3 [-7.3; +0.8] |
| M-J2 − M-J1 | +10.6 [+2.4; +18.7] | +7.3 [+2.0; +12.6] |

## Tokens y tiempo por respuesta

Tokens, en promedio; tiempo, la mediana.

| Corrida | En el prompt | Leídos de la memoria | De J | ms | ms con J |
|---|---|---|---|---|---|
| B | 94 | 0 | 0 | 116 | 116 |
| P-N10 | 307 | 0 | 0 | 88 | 88 |
| M-N10 | 71 | 236 | 0 | 101 | 101 |
| P-Q10 | 308 | 0 | 0 | 88 | 88 |
| P-J2 | 118 | 0 | 748 | 87 | 966 |
| M-J2 | 71 | 48 | 748 | 101 | 981 |
| M-J1 | 71 | 24 | 748 | 101 | 981 |
| P-200 | 4772 | 0 | 0 | 615 | 615 |
| M-N | 71 | 47 | 0 | 104 | 104 |
| P-N | 118 | 0 | 0 | 91 | 91 |

Guardar las notas, aparte y una sola vez: 400 notas, 9403 tokens, 36.8 s (92 ms por nota).

Diferencias pareadas; bootstrap de 10.000 remuestreos por pares, semilla 0. Sin corregir por comparaciones múltiples.
