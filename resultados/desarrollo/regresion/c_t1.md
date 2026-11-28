## Regresión CPU ↔ GPU: bloque `c_t1` — **PASA**

Regla: si el margen de CPU supera 0.05 (entre las dos mayores log-probabilidades), la opción elegida en GPU debe ser la misma; un solo desacuerdo es fallo.

- Ítems comparados: 4800. Diferencia de log-probabilidad CPU↔GPU por ítem (máximo entre sus opciones): exactamente 0 en 1 (0.02 %); mediana 9.53e-06; p95 2.93e-05; máxima 0.000107.
- Comprobaciones de origen: sospecha de comparar el piloto consigo mismo: no; registros de GPU sin modelo de GPU u hora: 0; ítems con la misma configuración en CPU y GPU: 0.
- Desacuerdos con margen de CPU > 0.05 (fallos): 0.
- Cambios de opción con margen ≤ 0.05 (solo se reportan): 0.
- Ítems solo en CPU: 0; solo en GPU: 0; archivos sin referencia de CPU: 0.

| Brazo | Ítems | Exactamente 0 | Mediana | Dif. máx. logp | Fallos | Cambios bajo margen |
|---|---|---|---|---|---|---|
| C__base-n10-pref | 400 | 0 | 1.03e-05 | 5.45e-05 | 0 | 0 |
| C__base-n10-sinpref | 400 | 0 | 9.53e-06 | 7.79e-05 | 0 | 0 |
| C__base-n3-pref | 400 | 0 | 9.54e-06 | 5.5e-05 | 0 | 0 |
| C__base-n3-sinpref | 400 | 0 | 9.54e-06 | 5.5e-05 | 0 | 0 |
| C__base-n5-pref | 400 | 0 | 9.63e-06 | 7.53e-05 | 0 | 0 |
| C__base-n5-sinpref | 400 | 1 | 1.05e-05 | 7.16e-05 | 0 | 0 |
| C__small-n10-pref | 400 | 0 | 1.02e-05 | 7.94e-05 | 0 | 0 |
| C__small-n10-sinpref | 400 | 0 | 8.95e-06 | 9.51e-05 | 0 | 0 |
| C__small-n3-pref | 400 | 0 | 9.45e-06 | 0.000107 | 0 | 0 |
| C__small-n3-sinpref | 400 | 0 | 9.5e-06 | 6.92e-05 | 0 | 0 |
| C__small-n5-pref | 400 | 0 | 9.7e-06 | 5.89e-05 | 0 | 0 |
| C__small-n5-sinpref | 400 | 0 | 9.54e-06 | 9.81e-05 | 0 | 0 |
