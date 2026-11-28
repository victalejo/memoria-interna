## Regresión CPU ↔ GPU: bloque `d` — **PASA**

Regla: si el margen de CPU supera 0.05 (entre las dos mayores log-probabilidades), la opción elegida en GPU debe ser la misma; un solo desacuerdo es fallo.

- Ítems comparados: 1200. Diferencia de log-probabilidad CPU↔GPU por ítem (máximo entre sus opciones): exactamente 0 en 16 (1.33 %); mediana 1.33e-05; p95 3.59e-05; máxima 7.38e-05.
- Comprobaciones de origen: sospecha de comparar el piloto consigo mismo: no; registros de GPU sin modelo de GPU u hora: 0; ítems con la misma configuración en CPU y GPU: 0.
- Desacuerdos con margen de CPU > 0.05 (fallos): 0.
- Cambios de opción con margen ≤ 0.05 (solo se reportan): 0.
- Ítems solo en CPU: 0; solo en GPU: 0; archivos sin referencia de CPU: 0.

| Brazo | Ítems | Exactamente 0 | Mediana | Dif. máx. logp | Fallos | Cambios bajo margen |
|---|---|---|---|---|---|---|
| D | 1200 | 16 | 1.33e-05 | 7.38e-05 | 0 | 0 |
