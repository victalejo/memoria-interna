# Diagnóstico secundario de E0: notas en memoria (T1, desarrollo)

Máquina: **Colab (NVIDIA L4, float32)**. Plantilla: `asistente-a`. E0 = memoria entera, **sin filtro**. En cada pregunta la memoria incluye siempre la nota correcta; las demás, al azar con semilla y anidadas. Es descriptivo: **no decide el veredicto ni la selección de E**. IC 95 % por bootstrap (10.000 remuestreos dentro de cada persona, semilla 0).

## Acierto por número de notas en memoria

| Notas | n | Acierto | IC 95 % | Por persona | letra elegida (A / B / C / D) |
|---|---|---|---|---|---|
| 1 nota | 400 | 88.2 % | [85.0 %, 91.2 %] | d1 87.0 % (n=200) · d2 89.5 % (n=200) | 23 % / 24 % / 26 % / 26 % |
| 10 notas | 400 | 80.0 % | [76.0 %, 83.8 %] | d1 78.5 % (n=200) · d2 81.5 % (n=200) | 20 % / 23 % / 27 % / 30 % |
| 50 notas | 400 | 68.5 % | [63.7 %, 73.0 %] | d1 68.5 % (n=200) · d2 68.5 % (n=200) | 11 % / 20 % / 37 % / 32 % |
| 200 notas | 400 | 26.5 % | [22.2 %, 31.0 %] | d1 27.0 % (n=200) · d2 26.0 % (n=200) | 91 % / 0 % / 2 % / 8 % |

Referencias en los mismos ítems: A 39.5 % (IC [34.8 %, 44.2 %]); B 88.2 % (IC [85.0 %, 91.2 %]); E0 26.5 % (IC [22.2 %, 31.0 %]).

## Comprobaciones del mecanismo

- **1 nota contra B** (es P1): misma opción en 400 de 400 ítems con margen de B > 0.001; diferencia máxima de log-probabilidad 7.47e-05; **0 de 400 ítems superan la tolerancia de P1 (0.001)**.
- **200 notas contra E0 de T1**: idénticos bit a bit en 400 de 400 ítems (comprueba que el mecanismo de subconjuntos no cambia nada con la memoria entera).

