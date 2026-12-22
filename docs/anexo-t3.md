# Anexo a T3: acierto de T1 en las notas borradas

**Análisis posterior, no declarado antes de la prueba. No cambia el veredicto («A medias»).** `resultados/prueba/INFORME.md` no se edita.

Son las 150 preguntas de T1 cuya nota se borró en T3 (50 por persona, p1–p3), antes y después de borrar. Sin memoria (A), el acierto en esas mismas preguntas es 37,3 %.

| Brazo | Antes | Después | Cambio, en puntos [IC 95 %] |
|---|---|---|---|
| E | 76,0 % | 68,0 % | −8,0 [−12,7; −3,3] |
| C | 76,0 % | 56,7 % | −19,3 [−26,7; −12,7] |

Diferencias pareadas por pregunta con el bootstrap del proyecto (`estadistica.bootstrap_pareado`: 10.000 remuestreos dentro de cada persona, semilla 0). Fuentes, en `resultados/prueba/`: `A`, `E__coseno-k4-sin-c0-12` y `C__base-n10-sinpref` (`p*__T1__asistente-a.jsonl` y `…__borrado.jsonl`) y `borradas_p*.json`.

**Qué se observa.** Al borrar la nota, los dos brazos bajan, E menos que C, y los dos siguen por encima de A. Las notas borradas no quedan en la memoria (comprobación estructural en `BITACORA.md`, 2026-12-22), así que el acierto que se conserva no sale de la nota exacta. Este análisis no dice de dónde sale: puede ser de otras notas del mismo tema o de tener cualquier nota. Lo estudia, solo con d1 y d2, el experimento exploratorio declarado en `BITACORA.md`.
