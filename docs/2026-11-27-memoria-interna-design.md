# Memoria interna en modelos pequeños: diseño del primer experimento

- **Fecha:** 2026-11-27
- **Para:** Victor Alejandro
- **Estado:** propuesta, pendiente de aprobación
- **Nombre provisional del proyecto:** `memoria-interna`

## 1. Intención y porqué

Victor quiere que la memoria de un agente sea parte del modelo y no una carpeta de archivos MD que el agente tiene que salir a buscar, y que guardar un recuerdo nuevo no exija reentrenar. La idea primaria es recordar hechos. El uso que imagina, todavía sin precisar, son agentes de verdad personalizados para personas o empresas. Su hipótesis adicional: la ventaja debería notarse más en modelos pequeños (alrededor de 2B), que manejan mal una memoria en archivos.

Este experimento es una exploración barata. No busca un paper ni un producto. Busca responder una pregunta y terminar en "vale la pena seguir" o "no", con lo aprendido por escrito.

Incorpora cuatro lecciones de la revisión del trabajo de abril (RSM-Net):

1. Los criterios de éxito se escriben antes de correr nada.
2. El rival tiene que ser fuerte.
3. Siempre hay un control que nunca vio el dato.
4. Se miran los valores absolutos, no solo las diferencias.

## 2. La pregunta

En un modelo de unos 2B, ¿una memoria que la propia atención del modelo consulta recuerda hechos sobre una persona mejor que un buscador que le entrega notas?

Sobre todo cuando la tarea no avisa qué había que recordar:

```
Hace tres semanas:  "Andrés es celíaco."
Hoy:                "Organiza la cena del equipo."

Buscador + notas  ->  busca "cena equipo" y puede no traer nada de Andrés.
Memoria interna   ->  al procesar "cena", el recuerdo se activa solo.   <- la apuesta
```

Con dos condiciones: no perder en preguntas directas, y que borrar un recuerdo lo borre de verdad.

## 3. Objetivos, no-objetivos y anti-objetivos

**Objetivos**

1. Un mecanismo de memoria interna funcionando sobre el modelo elegido, en el Mac de Victor: guardar en una pasada, leer por atención, borrar.
2. Una comparación justa contra cuatro referencias, con el mismo modelo y las mismas preguntas.
3. Un examen fijo con tres tipos de prueba: no avisada, directa y borrado.
4. Un veredicto según los criterios de la sección 6.5, y un informe corto.
5. Con tope de 4 horas: probar Doc-to-LoRA como segundo brazo.

**No-objetivos** (quedan fuera a propósito)

- Paper, producto o demo para clientes.
- Entrenar o afinar cualquier peso.
- Modelos de más de ~3B, GPUs alquiladas o APIs de pago.
- El escenario de empresa. Se empieza por una persona; el perfil de un cliente es el mismo problema.
- Español. Queda como siguiente paso si el resultado es "seguir".
- Consolidación ("sueño") y señal de relevancia ("emoción"). Son la continuación natural, no este experimento.
- Escalar a miles de recuerdos.

**Anti-objetivos** (lo harían un fracaso aunque "funcione")

- Ganarle a un rival débil.
- Cambiar criterios, umbrales o métrica después de ver resultados. Lo que no pase se reporta como que no pasó.
- Reportar diferencias sin los valores absolutos de todos los brazos.
- Ajustar parámetros mirando el conjunto de prueba.
- Forzar el Mac: swap, disco lleno o corridas largas sin pausa.
- Usar datos reales de clientes o de personas.
- Afirmar novedad sin haber buscado antes qué existe.

## 4. Restricciones

- **Máquina:** MacBook Air M4, 16 GB de RAM, 256 GB de disco, sin ventilador. Solo inferencia.
- **Presupuestos:** RAM del proceso hasta 10 GB; disco total del proyecto hasta 10 GB, modelo incluido; cada tanda hasta 30 minutos y reanudable; nada corriendo en segundo plano de forma permanente.
- **Gasto:** cero. Todo local. Colab gratuito solo para el brazo F y solo si Victor lo aprueba.
- **Modelo:** `google/gemma-2-2b-it`. Sus archivos en Hugging Face exigen aceptar las condiciones de Google con la cuenta de Victor.
- **Modelo alternativo:** `Qwen/Qwen2.5-1.5B-Instruct`, si Gemma da problemas técnicos en el Mac o su arquitectura complica el mecanismo. Cambiar de modelo se anota en la bitácora; no es un cambio de criterio.
- **Stack:** Python 3.11 o superior, PyTorch con MPS y `transformers`. Sin MLX en esta fase. Precisión float16 en MPS; si hay inestabilidad numérica, float32 en CPU para las pruebas de cordura.
- **Reproducibilidad:** semillas fijas, versiones fijadas, puntuación determinista, resultados en JSON junto a la configuración usada.
- **Datos:** solo públicos o sintéticos.

## 5. Enfoques considerados

| | 1. Recuerdos en la atención | 2. Documento a pesos (Doc-to-LoRA) | 3. Mezcla en la salida (kNN-LM) |
|---|---|---|---|
| Guardar | El texto pasa una vez por el modelo y se guardan sus vectores llave-valor | Una red auxiliar ya entrenada lo convierte en adaptador en una pasada | Se guarda el vector final y la palabra siguiente de cada token |
| Recordar | Cada cabeza de atención mira también las pocas llaves guardadas que más se le parecen | Nada: el adaptador queda siempre puesto | Se empuja la probabilidad de la siguiente palabra hacia los vecinos |
| Olvidar | Borrar esos vectores | Quitar ese adaptador | Borrar esas entradas |
| A favor | Corre seguro en el Mac, cada pieza queda a la vista, borrado exacto | Es literalmente "en los pesos, sin reentrenar"; el mecanismo ya existe | Se construye en una tarde |
| En contra | Hay que escribirlo para un modelo chico; el código público es para 7B o más | Puede no correr en un Mac; los recuerdos pueden pisarse | Documentado que recuerda bien y razona mal |

También se descartaron antes de esta tabla: editar pesos directamente (tipo ROME), por interferencia y porque el hecho se recita pero no se usa; y un adaptador entrenado por recuerdo, porque es reentrenar en pequeño.

**Elección de Victor (27 nov 2026):** el enfoque 1 como camino principal. Al enfoque 2 se le da una tarde: si su demo corre, entra como segundo brazo; si no, queda fuera. El mismo modelo de 2B en ambos.

## 6. Diseño

### 6.1 Brazos: qué se compara

Todos usan el mismo modelo, las mismas preguntas y el mismo formato de pregunta. Solo cambia de dónde sale la memoria.

| Brazo | Qué recibe el modelo | Papel |
|---|---|---|
| A. Sin memoria | Solo la pregunta | Piso. Es el control que nunca vio el dato |
| B. Nota exacta | La pregunta más la nota correcta, puesta a mano | Techo: lo que el modelo logra si la recuperación fuera perfecta |
| C. Buscador + notas | La pregunta más las notas que trae una búsqueda por similitud | **El rival.** Equivale a "MD con buena búsqueda" |
| D. Todas las notas | La pregunta más todas las notas, mientras quepan en el contexto | Referencia. Si no caben, se reporta "no cabe" |
| E0. Memoria interna sin filtro | Solo la pregunta; todas las notas disponibles como vectores | Paso intermedio y control del filtro |
| E. Memoria interna | Solo la pregunta; cada cabeza elige las pocas llaves más parecidas | **El mecanismo** |
| F. Doc-to-LoRA | Solo la pregunta; las notas convertidas en adaptador | Opcional, tope de 4 horas |

Reglas de justicia:

- El texto de cada nota es idéntico en todos los brazos, con la misma plantilla (por ejemplo: `The user told me: "<preferencia>"`).
- En B, C y D las notas van en el mismo lugar del prompt.
- En el brazo C la consulta de búsqueda es la pregunta del usuario, sin las opciones. En T2 es el enunciado.
- En el brazo B, las preguntas de T2 cuyo enunciado nunca se guardó reciben una nota al azar de la misma persona, para que la sola presencia de una nota no delate la respuesta.
- Al rival también se le ajusta: el número de notas que trae (3, 5 o 10) se elige en el conjunto de desarrollo y se usa su mejor configuración.
- El brazo E que cuenta para el veredicto es la configuración elegida en desarrollo, que puede resultar ser E0.

### 6.2 El mecanismo (brazos E0 y E)

- **Guardar.** Cada nota se pasa una vez por el modelo. Se guardan, por capa, las llaves y los valores de atención de sus tokens, sin tokens especiales, con un índice de qué rango pertenece a qué nota.
- **Leer.** Al procesar la pregunta, cada capa atiende a los recuerdos más el contexto local. En E0 ve todos los recuerdos. En E, cada cabeza y cada token de consulta se quedan con los `k` recuerdos de mayor puntaje, por encima de un umbral mínimo.
- **Borrar.** Se eliminan los vectores de la nota y su entrada del índice. No se toca nada más.
- **Pesos del modelo.** No se modifican ni se entrenan.
- **Parámetros que se eligen solo en desarrollo:** `k` en {4, 8, 16, 32}; el umbral; el puntaje (el nativo de la atención, o coseno con umbral como en Extended Mind Transformers); y en qué capas se inyecta la memoria.
- **Aproximación asumida.** Cada nota se codifica por separado, así que las notas no se "ven" entre sí al guardarse. Con una sola nota el resultado debe ser exacto (prueba P1); con varias es una aproximación y así se reporta.

Tamaño estimado, a verificar: alrededor de 0,1 MB por token guardado en float16. Unas 200 notas de unos 30 tokens son cerca de 0,6 GB por persona.

### 6.3 Pruebas de cordura (antes de cualquier examen)

- **P1. Paridad.** Con una sola nota en memoria y sin filtro, la distribución del siguiente token coincide con la de tener esa nota al inicio del prompt. Se corre primero con un modelo diminuto de pesos aleatorios, que no requiere descargas, y luego con el real.
- **P2. Borrado exacto.** Tras borrar una nota, la salida es idéntica a la de una memoria construida sin ella.
- **P3. Memoria vacía.** Sin recuerdos, la salida es idéntica a la del modelo original.
- **P4. Filtro neutro.** Con `k` mayor o igual al total de tokens guardados, E da lo mismo que E0.

Si P1 a P4 no pasan, no se corre ningún examen.

### 6.4 El examen

- **Fuente:** PrefEval, un benchmark público en inglés. Cada unidad es una preferencia que el usuario declaró y una pregunta posterior que no la menciona, donde una respuesta genérica la viola.
- **Personas:** 5 personas ficticias con 200 preferencias cada una, repartidas entre temas con semilla fija. 2 personas para desarrollo y 3 para prueba. La memoria de cada persona se guarda y se evalúa por separado.
- **T1. No avisada (la principal).** La pregunta de PrefEval con sus opciones, una sola compatible con la preferencia. Azar: 25%.
- **T2. Directa.** Reconocimiento: "¿Te dije esto?" seguido de un enunciado. La mitad son preferencias guardadas de esa persona y la mitad son de otras personas, nunca guardadas. Azar: 50%.
- **T3. Borrado.** Por persona se borran 50 notas en bloque, elegidas con semilla, y se repiten T1 y T2. Lo esperado es que el modelo se comporte como si nunca se las hubieran dicho.
- **Formato de la pregunta:** igual en todos los brazos. Puede decir que el modelo es el asistente personal del usuario. No puede mencionar la preferencia, su tema, ni que exista una preferencia o una memoria que consultar.
- **Puntuación:** por los logits del siguiente token sobre las opciones, sin generar texto. Es determinista y rápida. El orden de las opciones se baraja con semilla y la letra correcta queda balanceada.
- **Desarrollo y prueba:** todo lo que se ajusta, en cualquier brazo, se ajusta con las 2 personas de desarrollo. La configuración se congela en un commit y las 3 personas de prueba se corren una sola vez.

Volumen estimado de la prueba: 3 personas, 600 preguntas cada una y 6 brazos son unas 10.800 pasadas del modelo. A medio segundo por pasada son cerca de hora y media, repartida en tandas.

### 6.5 Criterios de éxito (escritos antes de correr)

Sobre el conjunto de prueba, con intervalo de confianza al 95% por bootstrap pareado.

| Criterio | Qué exige | Si no se cumple |
|---|---|---|
| **V0. El examen sirve** | En T1, B supera a A por 20 puntos o más | Se detiene todo. El modelo no usa el dato ni teniéndolo delante; hay que replantear el examen, no el mecanismo |
| **V1. Hay espacio** | En T1, B supera a C por 10 puntos o más | Se reporta "sin espacio": el buscador ya casi no falla y este examen no puede mostrar ventaja. El veredicto no puede ser "seguir" |
| **C1. Gana donde debe** | En T1, E supera a C por 10 puntos o más y el intervalo de la diferencia excluye el cero | No hay ventaja en lo que justificaba la idea |
| **C2. No pierde en lo directo** | En T2, E queda a no más de 5 puntos por debajo de C | La memoria interna paga un costo donde las notas son fuertes |
| **C3. Borrar borra** | Tras borrar: en T1 de las notas borradas, E queda a 5 puntos o menos de A. En T2, la proporción de "sí" sobre enunciados borrados queda a 5 puntos o menos de la proporción de "sí" sobre enunciados nunca guardados. En las notas no borradas, T1 y T2 cambian 2 puntos o menos | El borrado no es limpio |

**Veredicto**

- **Seguir:** se cumplen V0, V1, C1, C2 y C3.
- **A medias:** se cumplen C2 y C3, y en T1 la diferencia entre E y C es menor de 10 puntos en cualquier sentido. Empate: decide el costo. Si V1 no se cumple, este es el veredicto máximo posible.
- **No seguir:** en T1 E queda 10 puntos o más por debajo de C, o falla C3.

La prueba se corre una vez aunque el conjunto de desarrollo pinte mal. Un "no seguir" medido vale más que uno supuesto.

Siempre se reporta, pase lo que pase: la tabla completa con los valores absolutos de todos los brazos y pruebas, la latencia por pregunta, el tamaño en disco y RAM por nota, y los tokens de prompt que gasta cada brazo.

### 6.6 Brazo F: Doc-to-LoRA (tope de 4 horas)

1. Clonar `SakanaAI/doc-to-lora`, instalar y bajar el checkpoint de demostración. Verificar antes que su modelo base es el mismo Gemma de 2B y que cabe en el presupuesto de disco.
2. Probar `internalize` y una pasada del modelo en el Mac.
3. Si corre: convertir las 200 notas de cada persona y evaluar T1, T2 y T3 con la misma puntuación. Su borrado consiste en volver a convertir sin la nota; se documenta que no es borrado por fila.
4. Si no corre dentro del tope: se anota el motivo exacto y se cierra el brazo.

El brazo F no cuenta para el veredicto principal.

### 6.7 Entregables

- Repositorio `memoria-interna/` con el mecanismo, los brazos, el cargador del examen, un script de evaluación reanudable, las pruebas P1 a P4, la configuración congelada y los resultados en JSON.
- `INFORME.md`, de una o dos páginas: la tabla, el veredicto según 6.5, lo que no funcionó y qué se probaría después.
- `BITACORA.md`: cada cambio respecto a este documento, con fecha y razón.

### 6.8 Orden de trabajo y puntos de parada

| Día | Trabajo | Punto de parada |
|---|---|---|
| 1 | Examen, brazos A a D, V0 y V1 en desarrollo | Si V0 falla en desarrollo, se para y se habla con Victor |
| 2 | Mecanismo sin filtro (E0) y pruebas P1 a P4 | Si P1 no pasa, no se avanza |
| 3 | Filtro por cabeza (E) y ajuste en desarrollo | |
| 4 | Congelar configuración, correr la prueba una vez, informe | |
| Media jornada aparte | Brazo F | Tope de 4 horas |

## 7. Quién decidió qué

**Decidido por Victor**

- Hechos primero; las formas de actuar quedan para después.
- Empezar por una persona.
- Exploración de pocos días y casi sin gasto.
- Modelo de unos 2B, en su Mac, sin forzarla.
- Enfoque 1 como principal y enfoque 2 con una tarde, sobre el mismo Gemma de 2B.
- La forma del éxito: gana en lo no avisado, no pierde en lo directo, borrar borra.

**Decisiones de Claude, para que Victor las revise**

- Examen en inglés con PrefEval, porque ya existe y no lo escribimos nosotros.
- Opción múltiple puntuada por logits, para no depender de un juez ni generar texto.
- 5 personas de 200 notas: 2 para desarrollo y 3 para prueba.
- Los umbrales numéricos de la sección 6.5.
- Los presupuestos del Mac de la sección 4.
- El rival es un buscador que entrega 3, 5 o 10 notas, y no el modelo administrando archivos solo.
- Los brazos B y D como referencias.
- Qwen2.5-1.5B como modelo alternativo.
- El nombre provisional `memoria-interna`.

## 8. Lo que queda al constructor

- Cómo intervenir la atención del modelo, y el manejo de posiciones.
- Formato de almacenamiento, tandas y reanudación.
- El modelo de embeddings del brazo C: pequeño y local.
- El texto exacto de las plantillas de prompt, elegido en desarrollo.
- Estructura del repositorio y herramientas de prueba.

Verificaciones obligatorias al empezar:

- El formato y la licencia de la tarea de opción múltiple de PrefEval. **Plan B** si no sirve: un examen propio de 60 a 100 preguntas escritas a mano con plantillas, cuatro opciones y una sola compatible con la nota. Los criterios no cambian.
- Las dimensiones reales del modelo, tomadas de su configuración.
- El modelo base y el tamaño del checkpoint de Doc-to-LoRA.

## 9. Riesgos conocidos

- **Posiciones.** Es el riesgo técnico principal al inyectar llaves guardadas. Lo cubre P1.
- **Arquitectura de Gemma-2.** Tiene particularidades en la atención que pueden complicar la inyección. Salida: el modelo alternativo.
- **MPS con float16.** Puede haber operaciones no soportadas o valores inválidos. Salida: float32 en CPU.
- **Un modelo de 2B puede no aplicar una preferencia ni teniéndola delante.** Lo detecta V0.
- **Preferencias contradictorias dentro de una misma persona.** Meten ruido por igual en C, D y E. Se cuentan y se reportan.
- **T2 mide reconocimiento literal,** no paráfrasis.
- **El resultado es en inglés.** No dice nada todavía sobre español.

## 10. Lo que se necesita de Victor

- Aceptar las condiciones de Gemma en Hugging Face y tener un token de lectura en el Mac.
- Unos 10 GB libres en disco.
- Decidir quién construye: Claude Code en su Mac, o Claude desde esta conversación con una carpeta conectada.

## Fuentes

- Extended Mind Transformers: https://arxiv.org/abs/2406.02332 y https://github.com/normal-computing/extended-mind-transformers
- Memorizing Transformers: https://arxiv.org/abs/2203.08913
- PrefEval: https://arxiv.org/abs/2502.09597 y https://github.com/amazon-science/prefeval
- Doc-to-LoRA: https://arxiv.org/abs/2602.15902 y https://github.com/SakanaAI/doc-to-lora
- kNN-LM: https://arxiv.org/abs/1911.00172
- Model Editing at Scale leads to Gradual and Catastrophic Forgetting: https://arxiv.org/abs/2401.07453
- MQuAKE: https://arxiv.org/abs/2305.14795
