# ¿Qué arregla la lectura en español?

Solo la nota exacta en el prompt, sin memoria interna. La base es Gemma 2 2B con textos en español y plantilla en inglés; el inglés, Gemma 2 2B con todo en inglés.

## Control: sin ninguna nota, 0 pares correctos

| Salida | Pares correctos | |
|---|---|---|
| L1: Gemma 2 2B, todo en español | 0 | pasa |
| L2: Gemma 2 2B, textos traducidos por opus-mt | 0 | pasa |
| L3: Gemma 4 E2B, todo en español | 0 | pasa |
| L3: Gemma 4 E2B, todo en inglés | 0 | pasa |
| L4: Gemma 4 E4B, todo en español | 0 | pasa |
| L4: Gemma 4 E4B, todo en inglés | 0 | pasa |

## Lecturas declaradas

| Lectura | Valor | |
|---|---|---|
| L1 lee español | 74.0 % de los pares | **no** |
| L2 lee español | 63.4 % de los pares | **no** |
| L3 lee español | 77.2 % de los pares | **no** |
| L4 lee español | 90.2 % de los pares | **sí** |
| Traducir basta | L2 no lee español; D, entre 2: -17.5 [-22.8; -12.2] puntos contra el inglés | **no** |

## Lectura: 123 pares

| Salida | Pares | Contra la base en español | Contra el inglés | Preguntas | Contra la base en español | Contra el inglés |
|---|---|---|---|---|---|---|
| L1: Gemma 2 2B, todo en español | 74.0 % [65.9; 81.3] | +4.1 [-1.6; +9.8] | -17.1 [-25.2; -8.9] | 86.2 % | +2.4 [-0.8; +6.1] | -9.3 [-13.8; -5.3] |
| L2: Gemma 2 2B, textos traducidos por opus-mt | 63.4 % [54.5; 71.5] | -6.5 [-15.4; +2.4] | -27.6 [-36.6; -17.9] | 79.3 % | -4.5 [-9.3; +0.4] | -16.3 [-22.0; -11.0] |
| L3: Gemma 4 E2B, todo en español | 77.2 % [69.9; 84.6] | +7.3 [-1.6; +16.3] | -13.8 [-22.0; -5.7] | 87.8 % | +4.1 [-0.8; +8.5] | -7.7 [-11.8; -3.7] |
| L3: Gemma 4 E2B, todo en inglés | 87.0 % [80.5; 92.7] | +17.1 [+7.3; +26.8] | -4.1 [-11.4; +2.4] | 92.7 % | +8.9 [+3.7; +14.2] | -2.8 [-6.5; +0.8] |
| L4: Gemma 4 E4B, todo en español | 90.2 % [84.6; 95.1] | +20.3 [+11.4; +29.3] | -0.8 [-7.3; +5.7] | 94.7 % | +11.0 [+5.7; +16.3] | -0.8 [-4.5; +2.8] |
| L4: Gemma 4 E4B, todo en inglés | 96.7 % [93.5; 99.2] | +26.8 [+17.9; +35.8] | +5.7 [+0.8; +11.4] | 98.0 % | +14.2 [+8.9; +19.5] | +2.4 [-0.4; +5.3] |

Español − inglés dentro de cada Gemma 4: L3, -9.8 [-18.7; -0.8] puntos de pares y -4.9 [-9.3; +0.0] de preguntas; L4, -6.5 [-11.4; -1.6] puntos de pares y -3.3 [-5.7; -0.8] de preguntas.

## L2, el sistema entero con los textos traducidos

### Respuesta: 123 pares

| Corrida | Pares | Contra la base en español | Contra el inglés | Preguntas | Contra la base en español | Contra el inglés |
|---|---|---|---|---|---|---|
| M | 29.3 % [21.1; 37.4] | +0.0 [-8.9; +8.9] | -20.3 [-30.1; -10.6] | 57.3 % | +2.8 [-4.1; +9.8] | -11.0 [-17.9; -4.1] |
| P | 26.0 % [18.7; 34.1] | -2.4 [-11.4; +7.3] | -16.3 [-26.0; -5.7] | 54.1 % | +0.8 [-6.5; +8.1] | -12.2 [-18.7; -5.3] |
| Q | 22.0 % [14.6; 29.3] | -5.7 [-13.8; +2.4] | -17.1 [-26.0; -8.1] | 50.0 % | -0.4 [-7.7; +6.9] | -11.4 [-17.9; -4.9] |

### Selección: la nota exacta, 160 pares

| Selector | Entre | Pares | Contra la base en español | Contra el inglés | Preguntas | Contra la base en español | Contra el inglés |
|---|---|---|---|---|---|---|---|
| D-final-s0 | 1 | 25.0 % [18.8; 31.9] | +5.0 [-1.2; +11.2] | -11.9 [-18.8; -5.0] | 39.4 % | +5.0 [+0.0; +10.0] | -13.1 [-18.8; -7.8] |
| D-final-s0 | 2 | 32.5 % [25.6; 40.0] | +2.5 [-5.0; +10.0] | -21.2 [-29.4; -13.1] | 48.8 % | +4.7 [-1.2; +10.6] | -17.5 [-22.8; -12.2] |
| D-final-s0 | 3 | 37.5 % [30.0; 45.0] | +2.5 [-5.6; +10.6] | -24.4 [-32.5; -16.2] | 54.1 % | +6.2 [+0.3; +12.2] | -20.3 [-25.6; -14.7] |
| D-final-s0 | 10 | 60.0 % [52.5; 67.5] | +7.5 [+0.0; +15.0] | -18.8 [-25.6; -11.9] | 71.6 % | +5.6 [-0.3; +11.6] | -15.9 [-21.2; -10.9] |
| qwen3-embedding | 1 | 28.7 % [21.9; 36.2] | +0.0 [-5.6; +5.6] | -6.2 [-11.2; -1.2] | 37.5 % | +1.6 [-2.5; +5.9] | -5.9 [-10.6; -1.6] |
| qwen3-embedding | 2 | 38.1 % [30.6; 45.6] | +3.1 [-0.6; +6.9] | -3.1 [-8.8; +2.5] | 45.9 % | +2.2 [-1.6; +6.2] | -5.6 [-10.0; -1.2] |
| qwen3-embedding | 3 | 40.6 % [33.1; 48.1] | +1.9 [-1.9; +6.2] | -6.2 [-12.5; -0.6] | 48.8 % | +0.6 [-3.4; +4.4] | -7.5 [-11.9; -3.1] |
| qwen3-embedding | 10 | 54.4 % [46.9; 61.9] | +4.4 [-0.6; +10.0] | -5.6 [-10.0; -1.2] | 64.1 % | +3.8 [-0.6; +7.8] | -5.6 [-9.7; -1.9] |

## ¿Se lee la respuesta en el token de la letra?

Probabilidad que suman A, B, C y D sobre todo el vocabulario, con la nota.

| Salida | Media | Mínimo | El token más probable es una de las cuatro |
|---|---|---|---|
| L1: Gemma 2 2B, todo en español | 48.00 % | 1.97 % | 51.6 % |
| L2: Gemma 2 2B, textos traducidos por opus-mt | 85.95 % | 0.08 % | 88.6 % |
| L3: Gemma 4 E2B, todo en español | 100.00 % | 99.94 % | 100.0 % |
| L3: Gemma 4 E2B, todo en inglés | 100.00 % | 99.67 % | 100.0 % |
| L4: Gemma 4 E4B, todo en español | 99.26 % | 34.58 % | 99.6 % |
| L4: Gemma 4 E4B, todo en inglés | 99.98 % | 98.09 % | 100.0 % |

## Tiempo y memoria

| Salida | Por respuesta (mediana) | Pico de memoria de la GPU |
|---|---|---|
| L1: Gemma 2 2B, todo en español | 81 ms | 10.6 GB |
| L2: Gemma 2 2B, textos traducidos por opus-mt | 83 ms | 10.6 GB |
| L3: Gemma 4 E2B, todo en español | 85 ms | 10.3 GB |
| L3: Gemma 4 E2B, todo en inglés | 84 ms | 10.3 GB |
| L4: Gemma 4 E4B, todo en español | 102 ms | 15.9 GB |
| L4: Gemma 4 E4B, todo en inglés | 101 ms | 15.9 GB |

Traducir, texto por texto: una nota, 185 ms; una pregunta con sus cuatro opciones, 394 ms (medianas). Búsqueda en haz de 4; pico de 0.4 GB.

Diferencias en puntos, pareadas; 10.000 remuestreos por pares, semilla 0.

## Límites

- Los 123 pares se eligieron porque Gemma 2 2B los acertaba en inglés: eso la favorece frente a Gemma 4.
- Los textos en español salieron del inglés: devolverlos al inglés puede ser más fácil que traducir a una persona real.
- Son pares de desarrollo muy vistos, y varias comparaciones sin corregir.
- Gemma 2 corre en float32 y Gemma 4 en bfloat16: los tiempos y la memoria no comparan solo los modelos.
