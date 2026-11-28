## Regresión CPU ↔ GPU: bloque `c_t1` — **PASA**

Regla: si el margen de CPU supera 0.05 (entre las dos mayores log-probabilidades), la opción elegida en GPU debe ser la misma; un solo desacuerdo es fallo.

- Ítems comparados: 4800; diferencia máxima de log-probabilidad: 0.000107.
- Desacuerdos con margen de CPU > 0.05 (fallos): 0.
- Cambios de opción con margen ≤ 0.05 (solo se reportan): 0.
- Ítems solo en CPU: 0; solo en GPU: 0; archivos sin referencia de CPU: 0.

| Brazo | Ítems | Dif. máx. logp | Fallos | Cambios bajo margen |
|---|---|---|---|---|
| C__base-n10-pref | 400 | 5.45e-05 | 0 | 0 |
| C__base-n10-sinpref | 400 | 7.79e-05 | 0 | 0 |
| C__base-n3-pref | 400 | 5.5e-05 | 0 | 0 |
| C__base-n3-sinpref | 400 | 5.5e-05 | 0 | 0 |
| C__base-n5-pref | 400 | 7.53e-05 | 0 | 0 |
| C__base-n5-sinpref | 400 | 7.16e-05 | 0 | 0 |
| C__small-n10-pref | 400 | 7.94e-05 | 0 | 0 |
| C__small-n10-sinpref | 400 | 9.51e-05 | 0 | 0 |
| C__small-n3-pref | 400 | 0.000107 | 0 | 0 |
| C__small-n3-sinpref | 400 | 6.92e-05 | 0 | 0 |
| C__small-n5-pref | 400 | 5.89e-05 | 0 | 0 |
| C__small-n5-sinpref | 400 | 9.81e-05 | 0 | 0 |
