# Bitácora de `memoria-interna`

Cada cambio respecto a `2026-11-27-memoria-interna-design.md`, con fecha y razón. También las notas que alguien necesitaría para entender por qué un número salió como salió.

Estados: **decidido** (y por quién), **propuesto** (espera visto bueno de Victor), **nota** (no cambia el diseño).

## 2026-11-27 — antes de escribir código

| # | Qué | Razón | Estado |
|---|---|---|---|
| 1 | El diseño se trata como aprobado, aunque su encabezado dice "propuesta, pendiente de aprobación". | Victor lo indicó al arrancar la construcción. | Decidido por Victor |
| 2 | Cambia el orden de 6.8: el mecanismo (leer, borrar y filtro) y las pruebas P1 a P4 con modelo diminuto van antes del día 1 y antes de descargar Gemma. El día 2 repite P1 a P4 con el modelo real. | Instrucción de Victor. El filtro se adelanta porque P4 compara E con E0. | Decidido por Victor |
| 3 | Las dimensiones de Gemma se leyeron de `unsloth/gemma-2-2b-it`, una copia sin candado, y no del repositorio oficial. | El oficial responde 401 sin token y el Mac no tiene token de Hugging Face. La tarea 11 las compara contra el oficial. | Nota, pendiente de reverificar |
| 4 | PrefEval tiene 1.000 unidades pero 990 preferencias distintas (9 textos repetidos, 19 filas) y 6 preguntas repetidas. Se mantienen 5 personas de 200 con reglas de reparto: sin repetidos dentro de una persona, grupos repetidos solo en personas de prueba y en personas distintas. | Sin la regla, una nota duplicada sobreviviría al borrado y un negativo de T2 podría ser un texto guardado. | Propuesto |
| 5 | No se usa el texto de pregunta de opción múltiple de PrefEval; se usa una redacción propia. | El suyo dice "best matches my preferences" y el diseño (6.4) prohíbe mencionar que existe una preferencia. | Nota |
| 6 | La salida "float32 en CPU" de la sección 4 no cabe con Gemma: 2.614 millones de parámetros en float32 son 10,5 GB, por encima del tope de 10 GB de RAM. Sí cabe con el modelo diminuto y con Qwen (6,2 GB). | Aritmética sobre el conteo oficial de parámetros. | Propuesto: preguntar a Victor qué se intenta si float16 falla |
| 7 | La sección 6.5 no asigna veredicto a tres combinaciones: E supera a C por 10 o más con intervalo que incluye el cero; diferencia menor de 10 con C2 incumplido; C1 cumplido con C2 incumplido. | Se detectó al escribir la función de veredicto. No se inventa una regla. | Propuesto: lo define Victor antes de correr nada |
| 8 | Tolerancias numéricas de P1 a P4 fijadas antes de correr (tabla en el plan). P2 y P4 exigen igualdad bit a bit; P1 y P3, < 1e-9 en float64, < 1e-4 en float32 y, con el modelo real, misma opción en 20 de 20 ítems y ≤ 0,05 de diferencia de log-probabilidad. | El diseño dice "coincide" e "idéntica" sin número; en float16 dos caminos de cálculo distintos no pueden dar bits iguales. | Propuesto |
| 9 | En disco se guarda la memoria de una sola persona a la vez. | Cinco personas serían unos 3,2 GB; con Gemma (5,25 GB) y el entorno no queda margen bajo el tope de 10 GB. Reconstruir una persona son 200 pasadas cortas. | Nota |
| 10 | Las tandas que lance Claude Code duran 9 minutos como máximo, más estricto que los 30 del diseño. | Sus comandos en primer plano tienen ese límite y el diseño prohíbe correr en segundo plano. | Nota |
| 11 | Versiones: Python 3.13, `torch` 2.15.0, `transformers` 5.24.1. El brazo C usa `BAAI/bge-small-en-v1.5` con `transformers`, sin `sentence-transformers`. | Son las vigentes hoy; menos dependencias es menos disco. | Nota |
| 12 | En T3 solo se repiten T1 y T2 en C, D y E. | A no depende de la memoria y B no interviene en ningún criterio. | Nota |

## 2026-11-27 — plan aprobado por Victor, decisiones previas a correr nada

Cierran las filas 4, 6, 7 y 8 de la tabla anterior. Todas decididas por Victor antes de ejecutar cualquier prueba.

| # | Qué | Razón | Estado |
|---|---|---|---|
| 13 | Veredictos sin nombre resueltos. "Ventaja demostrada" = E supera a C por 10 o más en T1 con intervalo que excluye el cero. Ventaja demostrada + C2: Seguir; con C2 fallido: A medias. Sin ventaja demostrada (incluye 10 o más con intervalo que toca el cero) + C2: A medias; con C2 fallido: No seguir. E 10 o más por debajo de C: No seguir. V0, V1 y "C3 falla = No seguir" sin cambio. | Cierra el hueco de 6.5 (fila 7). | Decidido por Victor |
| 14 | **Corrección del diseño, C3.** Se cumple si (a) P2 pasa con el modelo real y (b) en las notas no borradas E no baja 2 puntos o más con intervalo que excluya el cero, ni en T1 ni en T2. Las cifras de las notas borradas se reportan pero no deciden. | Sustituye el C3 de 6.5 (E dentro de 5 puntos de A, proporción de "sí" dentro de 5 puntos, cambio ≤ 2 sin intervalo). | Decidido por Victor |
| 15 | Reparto (fila 4) aprobado. Además, las 6 preguntas repetidas tampoco cruzan entre desarrollo y prueba. | Evita que una pregunta vista en desarrollo reaparezca en prueba. | Decidido por Victor |
| 16 | Precisión (fila 6): la prueba de humo corre float16 y bfloat16 en MPS sobre 20 ítems de desarrollo. float16 si sale sin nan/inf y coincide con bfloat16; si no, bfloat16; si ninguna sirve, Qwen. El tope de RAM no se sube. La precisión elegida vale para todos los brazos y P1 a P4 se repiten con ella. | Float32 con Gemma no cabe en 10 GB. | Decidido por Victor |
| 17 | Tolerancias (fila 8) con dos ajustes: con Gemma, `tol = max(0,05, 2 × d)`, donde `d` es la diferencia entre prompt entero y caché nativa en los mismos 20 ítems; "misma opción" solo donde el margen entre las dos primeras supere `tol`. Antes de exigir `torch.equal` en P2 y P4 reales, se corre dos veces lo mismo en MPS; si no da bits iguales, usan `tol`. | Separa el ruido propio de MPS del error del mecanismo. | Decidido por Victor |
| 18 | La nota de memoria pasa a primera persona: `I told you earlier: "<preferencia>"`. | Coincide con quien habla en la pregunta T2. | Decidido por Victor |
| 19 | Brazo C: se añade `BAAI/bge-base-en-v1.5` como segunda opción, con la misma regla de selección (12 configuraciones en total). | Rival más fuerte, lección 2 del diseño. | Decidido por Victor |
| 20 | Informe: se añade E menos C por persona de prueba, y A frente al 25% de azar. | Más contexto sobre los valores absolutos. | Decidido por Victor |

## Datos vistos antes del reparto

Durante la verificación del formato de PrefEval, el 27 nov, se leyeron 4 unidades completas (la primera de `education_learning_styles` y 3 al azar: `travel_hotel` 20, `lifestyle_dietary` 35, `shop_technology` 25) y los textos de las 9 preferencias y 6 preguntas repetidas. Fue antes de que existiera el reparto en personas y sin ninguna salida de modelo. Desde la tarea 5, el contenido de las personas de prueba no se imprime ni se lee hasta congelar.

## Hallazgos de la verificación que no son desviaciones

- **Licencia de PrefEval:** CC BY-NC 4.0. Sirve para esta exploración. No sirve para un producto ni para una demo comercial. Los datos no se copian al repositorio; se descargan fijados al commit `50795054b5ff5f418d2b768a331d71e480f93331`.
- **Forma de las opciones:** en las 4 unidades vistas, la opción correcta es la distinta de las otras tres. Un modelo podría acertar por descarte sin conocer la preferencia. Lo mide el brazo A y lo decide V0; no se cambia nada.
- **Gemma-2 2B:** 26 capas, ancho 2.304, 8 cabezas de consulta, 4 de llave-valor, `head_dim` 256, tope de logits de atención 50, ventana deslizante de 4.096 en capas alternas, contexto de 8.192. Descarga de 5,25 GB.
- **Tamaño de la memoria:** 26 × 2 × 4 × 256 × 2 bytes ≈ 0,107 MB por token en float16. La estimación del diseño (0,1 MB) se confirma sobre el papel; se mide de verdad en la tarea 13.
- **Brazo D:** 200 notas son unos 5.000 a 6.000 tokens. Caben en el contexto de 8.192, pero pasan la ventana de 4.096, así que la mitad de las capas no verá las notas más antiguas. Es el comportamiento propio del modelo y se reporta tal cual.
- **Doc-to-LoRA:** el checkpoint `gemma_demo` pesa 1,26 GB y su modelo base es `google/gemma-2-2b-it`. Su código asume Linux con CUDA.
- **Mac:** 34 GB libres, 16 GB de RAM, Python 3.11 y 3.13 y `uv` instalados. Sin `torch`, sin `transformers`, sin token de Hugging Face.

## 2026-11-27 — ejecución

- **Swap previo:** al medir el presupuesto por primera vez (tarea 0) el Mac ya tenía 6,45 GB de swap en uso, sin que corra nada del proyecto. El diseño prohíbe forzar el Mac. La regla del plan (parar si el swap crece más de 0,5 GB durante una tanda) se mantiene sobre ese punto de partida. Antes de cargar Gemma se medirá la memoria libre y se avisará a Victor si no hay margen. Nota, no cambia criterios.
- **Disco del proyecto:** `limites.disco_proyecto_gb` cuenta todo el proyecto, incluido `.venv` (0,73 GB) y la caché de Hugging Face. Es la lectura más estricta de "disco total del proyecto, modelo incluido".
- **Tarea 1, `Almacen` adelantado:** la prueba P3 necesita `Almacen.vacio`, que el plan creaba en la tarea 2. Se crea una versión mínima en la tarea 1 y la tarea 2 la completa. Sin efecto en criterios.
- **Hallazgo para la tarea 2:** `transformers` 5.24.1 trata un salto en `position_ids` como secuencias empaquetadas y las separa con la máscara (`find_packed_sequence_indices`). El hueco entre `PRE` y `ASK` bloquearía la atención entre ambos. Solución prevista: construir las máscaras nativas (`create_causal_mask` y `create_sliding_window_causal_mask`) con posiciones contiguas y pasarlas al modelo como diccionario junto a las posiciones con hueco. Verificado en el código de la biblioteca; se prueba en P1.
- **Tarea 2, error hallado y corregido:** la primera versión de la lectura dejaba que las filas de `PRE` también leyeran la memoria, lo que alteraba su estado (en el prompt original no ven las notas, que vienen después). Se descubrió comparando capa por capa. Ahora la memoria solo la lee `ASK` (`Almacen.largo_pre` marca la frontera). Lo cubre P1.
- **Tarea 2, desviación de la tabla de tolerancias (fila 8/17):** en float64 el "modelo original" (atención `eager`) hace el softmax en float32, lo que fija un suelo de ~1e-6 en los logits del modelo diminuto (que amplifica 1e-7 a 1e-2). Los 1e-9 de P1 y P3 en float64 no son alcanzables contra el original. Se mantienen en float64 contra la misma función registrada sin contexto (la función usa softmax en float64 cuando el modelo es float64), y la comparación contra el original se hace en float32 (tolerancia 1e-4, la del plan) y, para P3 en float64, con tolerancia 1e-4 como control adicional. No cambia ningún criterio del diseño; sí cambia cómo se prueba el mecanismo con el modelo diminuto.
- **Revisión de la fase 0 (agente `python-reviewer`), 27 nov:** corregidos con prueba primero: (a) la caché de Hugging Face no se movía al proyecto si `transformers` se importaba antes (la descarga de Gemma habría quedado fuera del tope de 10 GB); ahora `import memoria_interna` fija `HF_HOME` y `configurar_cache` falla si ya hay otra caché; (b) pruebas del filtro demasiado débiles (sobrevivían mutaciones como `largest=False`); ahora comprueban qué recuerdos se conservan, con coseno y umbral intermedio; (c) leer con un modelo sin la atención registrada, o con otro dtype/dispositivo, lanza error claro y se verifica que la función se llamó una vez por capa.
- **Ventana deslizante (hallazgo MEDIUM, sin cambio de código):** la memoria entra completa en las capas de ventana deslizante, aunque supere los 4.096 tokens, mientras que el brazo D (notas en el prompt) sí queda recortado por la ventana. Es una diferencia real entre E y D con 200 notas (~5.000 tokens) y entre E y la referencia de P1 solo cuando PRE + nota + ASK pasan de la ventana. P1 vale con prompts dentro de la ventana, que es el caso de la prueba real (20 pares). Se reporta en el informe. Pendiente de decisión de Victor si prefiere recortar la memoria con la ventana.
- **Pendiente menor (LOW):** `Contexto` mutable, `guardar` no atómico, `logits` del vocabulario completo para PRE+ASK (se puede reducir con `logits_to_keep` si la RAM aprieta con Gemma). Se atienden si dan problemas.

### Magnitudes reales de P1 y P3 (modelo diminuto, 27 nov)

Diferencia máxima de logits. Tolerancia entre paréntesis.

| Prueba | float64 | float32 | float16 | bfloat16 |
|---|---|---|---|---|
| P1 contra la misma función sobre el prompt completo | 0,0 (1e-9) | 5,0e-6 (1e-4) | no corrida | no corrida |
| P1 contra la atención original | 2,0e-6 (1e-4) | 5,0e-6 (1e-4) | no corrida | no corrida |
| P3 memoria vacía contra la atención original | 2,9e-6 (1e-4) | 0,0 (1e-4) | 0,0 (1e-3) | 0,0 (1e-3) |
| Control P1: hueco corrido en 1 | 4,54 | 4,54 | | |
| Control P1: nota con un token menos | 3,01 | 3,01 | | |

- Los controles superan más de 1e6 veces la tolerancia de float64 (1e-9) y más de 3e4 veces la de float32 (1e-4). La prueba exige al menos 100 veces la tolerancia de cada precisión.
- La función hace el softmax en float32 y vuelve al tipo del modelo en float16, bfloat16 y float32, igual que la original (P3 da 0,0 exacto, probado). En float64 lo hace en float64; contra la original eso deja ~3e-6, que es el suelo medido. Corrección: escribí aquí que una mutación (softmax en el tipo del modelo) rompía P3 en half, y es falso. La comprobé: P3 en half sigue dando 0,0 con esa mutación, porque el softmax de torch sobre entradas half acumula en float32 por dentro y redondea igual. Lo que sí detecta la mutación son las pruebas directas `test_softmax_en_float32_para_precisiones_bajas` (float16, bfloat16, float32). P3 en half se exige ahora con igualdad exacta (0,0) y prueba que la función se activa y no da NaN, no el tipo del softmax.
- P3 ya no se compara contra sí misma: todas sus variantes comparan contra la atención `eager` original. P1 en float64 contra "la misma función sobre el prompt completo" valida la lógica del mecanismo a 1e-9; se añade P1 en float64 contra la original con tolerancia 1e-4. P1 en float32 compara contra la original.
- Las pruebas de half solo cubren P3 (memoria vacía). P1 en half no se corrió con el modelo diminuto: queda para la prueba con Gemma, donde la tolerancia se mide (decisión 17).
- Ventana deslizante: decisión de Victor (27 nov), se deja como está y se reporta en el informe como propiedad del mecanismo.

### Hallazgos del revisor sin arreglar, y por qué

| Hallazgo | Estado | Razón |
|---|---|---|
| MEDIUM ventana deslizante nunca se ejercita; la memoria no la respeta | Sin cambio de código | Decisión de Victor: se deja y se reporta en el informe. Falta una prueba que fije el comportamiento con ventana pequeña; se añade en la tarea del informe. |
| MEDIUM tipado (`modelo` sin tipo, `usar` y `_leer_memoria` sin anotaciones) | Parcial | Solo se tipó `Contexto.almacen`. No hay `mypy` ni `ruff` instalados; pendiente. |
| LOW `Contexto` mutable (`llamadas`, `grabado`) | Sin arreglar | Es un contador y un registro de una sola pasada; el diseño de la función de atención lo necesita. |
| LOW `es_pre` usa índice absoluto: con caché y consulta de 1 token bloquearía la memoria | Sin arreglar | Hoy todo corre con `use_cache=False`. El brazo D con caché no usa memoria. Se añade guardia si algún brazo usa caché con memoria. |
| LOW `batch` fijo en 1, `dropout` ignorado, `pesos` devuelve memoria + local columnas | Sin arreglar | El examen usa lotes de 1 y solo inferencia. |
| LOW logits del vocabulario completo para PRE+ASK (256k) | Sin arreglar | Se reduce con `logits_to_keep` si la RAM de MPS aprieta con Gemma. |
| LOW `guardar` no atómico | Sin arreglar | La memoria de una persona se reconstruye en minutos; se borra y rehace si queda a medias. |
| LOW `con_nota` toma el largo solo de la capa 0 | Sin arreglar | Las notas salen de `codificar_nota`, que siempre da las mismas formas. |
| LOW `disco_proyecto_gb` puede lanzar `FileNotFoundError` si un archivo desaparece mientras se recorre | Sin arreglar | No corre nada concurrente en el proyecto. |
| LOW nombres `id`, `i` | Sin arreglar | Estilo; no afecta el comportamiento. |

### MPS y guardas, 27 nov (antes de la tarea 11)

Modelo diminuto en MPS (`tests/test_mps.py`, se salta si no hay MPS). Diferencia máxima de logits:

| Prueba | float32 | float16 |
|---|---|---|
| P1 contra la atención original (tolerancia 1e-4 / 1e-2) | 4,5e-6 | 0,0 |
| Control P1: hueco corrido en 1 | 4,54 | 4,54 |
| Control P1: nota con un token menos | 3,01 | 3,00 |
| P2 borrado, tensores y logits | iguales bit a bit | iguales bit a bit |
| P3 memoria vacía contra la original | 0,0 (bit a bit) | 0,0 (bit a bit) |
| P4 filtro neutro, nativo y coseno, k = total y total + 5 | bit a bit | bit a bit |
| Misma entrada dos veces | bit a bit | bit a bit |

- MPS repite bits con la misma entrada, así que P2 y P4 se exigen con `torch.equal` en MPS con el modelo diminuto. Con Gemma se vuelve a comprobar antes de exigirlo (decisión 17).
- Softmax en half, medido (no supuesto): sobre un tensor de `4×8×40×2000` con escala 30, `softmax(x_half)` es idéntico bit a bit a `softmax(x, float32)` pasado a half en CPU **y en MPS**, para float16 y bfloat16. No cambia nada para la prueba; queda como dato medido.
- No se corrió P1 a P4 en bfloat16 ni MPS con Gemma; eso es de la tarea 11 y siguientes.
- **Guardas ruidosas:** (a) leer memoria no vacía con caché de generación lanza `RuntimeError` (`atencion._leer_memoria`: la consulta debe tener tantas filas como la clave y más filas que `PRE`). Límite conocido: el primer paso con `use_cache=True` no se puede distinguir de una pasada normal y sí se lee bien; el error salta en el paso siguiente con caché. (b) `Almacen.con_nota` comprueba que todas las capas, llaves y valores, tengan el mismo número de tokens y que la nota no esté vacía; el error nombra la capa.
- **Ventana pequeña, fijada antes de la prueba real** (`tests/test_guardas.py`): (1) la función de atención lee los 10 recuerdos aunque se le pase `sliding_window=4`; (2) con el modelo diminuto en ventana 8, la memoria difiere de tener la nota en el prompt en más de 1e-2 (float64; el revisor midió 6,46); (3) con ventana 64 vuelve la paridad a 1e-9. Es una propiedad del mecanismo: E lee toda la memoria en las capas deslizantes, y D (notas en el prompt) queda recortado por la ventana de 4.096. Va al informe.

### Tarea 11, preparación (27 nov)

- **Fila 3 resuelta:** con el token de Victor se leyó `config.json` del repositorio oficial `google/gemma-2-2b-it`: 26 capas, ancho 2.304, 8 cabezas, 4 de llave-valor, `head_dim` 256, tope de atención 50, ventana 4.096, contexto 8.192. Coincide con la copia de `unsloth` usada antes.
- **Descarga:** revisión `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`, solo `*.json`, `*.safetensors` y `tokenizer.model`, en primer plano (7 min), dentro de `.cache/hf`. Disco del proyecto: 6,03 GB de 10.
- **Token:** `hf auth login` guarda en `~/.cache/huggingface/token`; el código lo busca ahí (`HF_TOKEN_PATH`), nunca dentro del proyecto.
- **Memoria del Mac antes de cargar el modelo:** swap usado 7,4 GB de 8 GB (600 MB libres), unos 3,8 GB de RAM libre más inactiva. Cargar Gemma en float16 son ~5,2 GB. Con el swap casi lleno, cargarlo forzaría al Mac, que el diseño prohíbe. No se carga hasta que Victor libere memoria.

## 2026-11-27 — Desviación de §4: el experimento se muda del Mac a iap-dev-01

Decisión de Victor, tomada antes de que exista un solo número con el modelo real (Gemma nunca se cargó en el Mac). Sustituye a la parte de plataforma de la sección 4 del diseño y al orden de precisión de la decisión 16 (float16 → bfloat16 → Qwen), que era del Mac. Criterios, umbrales, examen y reparto no cambian.

| Tema | Antes (§4, Mac) | Ahora (iap-dev-01) |
|---|---|---|
| Plataforma | MacBook Air M4, 16 GB, MPS | iap-dev-01, solo CPU |
| Motivo | El Mac tenía el swap casi lleno (7,4 de 8 GB) y 3,8 GB de RAM libre más inactiva; cargar Gemma lo habría forzado, y el diseño prohíbe forzar el Mac. | Máquina con más memoria, sin tocar el Mac. |
| Precisión | float16 en MPS, con bfloat16 y Qwen como salidas | **float32 en CPU** para todos los brazos y para P1 a P4 |
| Hilos | no fijados | **6 de 8, fijo** en toda corrida que cuente |
| RAM del proceso | ≤ 10 GB | **≤ 14 GB**, y no cargar con menos de **15 GB disponibles** |
| Disco del proyecto | ≤ 10 GB | **≤ 15 GB** |
| Tandas | ≤ 30 min, reanudables, nada en segundo plano permanente | ≤ 30 min, reanudables, **dentro de tmux**; al cerrar cada fase no queda nada cargado |
| Prioridad | — | `nice` bajo; proceso marcado para morir primero si falta memoria (servidor sin swap) |
| Latencias | del Mac | **llevan la etiqueta de la máquina donde se midieron**; no son latencias del Mac |
| Brazo F (Doc-to-LoRA) | Mac, tope de 4 h | **"no corrido: requiere GPU"**, salvo que Victor decida alquilar una |

Reglas de la infraestructura (decisión de Victor): entrar solo por Tailscale como `victor`; nada con `sudo` ni instalado a nivel de sistema; ningún puerto abierto; ningún secreto en el servidor. Gemma se copia desde el Mac con `rsync` (ya está dentro del proyecto) en vez de dejar el token de Hugging Face en el servidor; PrefEval y bge son públicos. Si algo exige `sudo` o tocar la configuración del servidor, se para y se pregunta.

Una sola máquina: desarrollo, ajuste, prueba y P1 a P4 reales corren en iap-dev-01. No se mezclan números del Mac con números del servidor. Los números con el modelo diminuto en MPS (sección "MPS y guardas") son de cordura del código, no del experimento, y no se reutilizan.

Una sola copia manda: tras copiar, se edita y se hace commit en el repo del servidor; el del Mac queda de respaldo. Commits locales, sin `push`.

Consecuencias que se vigilan:
- **Brazo D:** en CPU, una pasada con las 200 notas (~6.000 tokens) son minutos. Si no se reutiliza el prefijo por persona con la caché nativa, D no termina. Ya estaba previsto en la tarea 8; se mide.
- **Prueba de humo (tarea 11):** además de comprobar que no hay NaN, calibra tolerancias (prompt completo contra caché nativa), repite la corrida dos veces para ver si los bits coinciden, y mide segundos por pasada en cada brazo. Con esa medida se proyectan las horas de reloj de todo el plan y se le llevan a Victor antes de la tarea 12.
- **float32 de Gemma:** ~10,5 GB en memoria; cabe en el tope de 14 GB pero deja poco margen para la memoria de una persona (~0,6 GB), las activaciones y el brazo D. Se mide antes de seguir.

### iap-dev-01: entorno montado y verificado (27 nov)

- **Copia:** `rsync` desde el Mac, 54 min, con Gemma dentro del proyecto. SHA-256 de los dos archivos de pesos comprobado en el servidor (coincide con el nombre del blob). Ningún token en el servidor; `HF_HUB_OFFLINE=1` en el lanzador. Desde aquí la copia que manda es la del servidor; la del Mac queda de respaldo en el commit `f410c6c`.
- **Entorno:** Python 3.13.18 gestionado por `uv` (sin `sudo`), `torch 2.15.0+cpu` (misma versión fijada, compilación solo CPU; en macOS sigue la de PyPI mediante un marcador de plataforma en `pyproject.toml`), `transformers 5.24.1`. `.venv` 986 MB.
- **Servidor compartido:** durante el reconocimiento había 7 sesiones, otras sesiones de tmux (otros trabajos), un `java` de 2,9 GB y 16 GB de RAM disponible de 23 GB, sin swap, 8 vCPU AMD EPYC (AVX2, FMA). La carga de CPU era ~0,9. Los 6 hilos fijos no son exclusivos: otros procesos pueden competir, y eso añade ruido a las latencias. Se anota la carga (`uptime`) junto a cada medida de tiempo.
- **Marcas (`scripts/lanzar.sh`, `entorno.py`):** tope de memoria por cgroup de usuario con `systemd-run --user --scope` (`memory.max` 13.999.996.928 B = 14 GB, `memory.swap.max` 0), `nice 19`, `oom_score_adj` 1000, 6 hilos. `entorno.comprobar_marcas()` lee las marcas del propio proceso y falla en voz alta si alguna no aplica; comprobado con el lanzador (pasa) y sin él (falla nombrando cada marca). Una prueba confirma que el tope mata al proceso dentro de su cgroup. No hizo falta `sudo` ni tocar configuración del sistema. Límite: `Linger=no` para `victor`, así que las corridas van dentro de tmux (como pidió Victor) y mientras haya una sesión abierta.
- **Fallo encontrado al portar:** `ram_proceso_gb` trataba `ru_maxrss` como bytes (en Linux son KB) y su prueba pasaba igual por ser demasiado laxa. Corregido con una prueba contra `VmHWM` de `/proc`. También: `swap_usado_gb` y `memoria_disponible_gb` leen `/proc/meminfo`; `verificar_carga()` rechaza cargar con menos de 15 GB disponibles; una prueba dependía del orden de importación y ahora no.
- **Batería con el modelo diminuto en el servidor:** 84 pruebas pasan y 21 se saltan (20 de MPS y 1 de `sysctl`, que son del Mac). Las 67 anteriores pasaron sin cambios antes de adaptar nada.

### Tarea 5 hecha en iap-dev-01 (27 nov)

- Datos de PrefEval bajados del commit fijado (1.000 unidades, 990 preferencias distintas, 19 filas con preferencia repetida, como se había medido). Reparto con semilla 20261127 validado sobre los datos reales: 5 personas de 200, sin repeticiones dentro de una persona, ninguna preferencia ni pregunta cruza entre desarrollo y prueba, las preferencias repetidas solo en prueba, temas parejos. Hashes en `config/desarrollo.json`.
- Regla de reparto aplicada: todas las unidades que comparten texto de preferencia o de pregunta con otra van a prueba (así tampoco cruzan preguntas), y desarrollo se llena con unidades sin repetición, estratificadas por tema.
- Desde aquí el contenido de las personas de prueba no se imprime ni se lee; `cargar_persona` lanza `PruebaCerrada` hasta que exista `config/congelada.json`. Los archivos `datos/prueba/p*.json` están en disco (hace falta para la corrida final) pero ningún script los abre ni los muestra.

### Tarea 11: prueba de humo con Gemma en iap-dev-01 (27 nov)

Todas las cifras son de **iap-dev-01 (CPU, float32, 6 hilos, nice 19)** con el servidor compartido: carga de CPU de 4 a 7 durante las corridas (otros procesos de otras personas). Datos de desarrollo solamente (persona d1, 20 ítems: 10 de T1 y 10 de T2), plantilla `sin-encabezado-a` (provisional; la elección real es de la tarea 12). Archivos: `resultados/humo/{a,e,dc}.json`.

**Cordura con el modelo real**

| Prueba | Resultado |
|---|---|
| P3 memoria vacía contra la atención original (`eager`) | diferencia máxima de logits **0,0** (20 ítems); también 0,0 con contexto vacío |
| Repetibilidad: misma entrada dos veces | **iguales bit a bit** (20 de 20) |
| Calibración: prompt entero contra caché nativa (`d`) | diferencia de log-probabilidad **0,0** y de logits 0,0, así que `tol = max(0,05, 2·0) = 0,05` |
| P1 una nota en memoria contra la nota en el prompt | diferencia de log-probabilidad máxima **1,5e-5**; 20 de 20 ítems con margen mayor que 0,05 y los 20 eligen la misma opción |
| P2 borrar 3 notas de 12 contra construir sin ellas | tensores y logits **iguales bit a bit** (5 ítems) |
| P4 filtro neutro (k = total + 5, nativo y coseno) contra E0 con 200 notas | **iguales bit a bit** (10 comparaciones); E0 repetible bit a bit |

La CPU repite bits, así que P2 y P4 reales se exigen con `torch.equal` (decisión 17) y P1 con la tolerancia 0,05.

**Tamaños**
- 200 notas de d1: 4.391 tokens (media 21,96 por nota, máximo 43); `PRE` = 4 tokens. Memoria: 935 MB en float32 = 0,213 MB por token (el doble que la estimación del diseño, que era en float16). Construirla toma 387 s (1,9 s por nota).
- Prefijo del brazo D: 4.395 tokens. Supera la ventana deslizante de 4.096: en las 13 capas deslizantes las notas más antiguas (unos 300 tokens, unas 14 notas) quedan fuera de la ventana para D. Va al informe junto con la propiedad de E.

**Segundos por pasada** (media; 20 ítems)

| Brazo | s/pasada | Notas |
|---|---|---|
| A sin memoria | 2,34 | |
| B nota exacta | 2,65 | |
| C bge-small, n = 3 / 5 / 10 | 3,42 / 4,18 / 5,57 | indexar 200 notas 1,7 s |
| C bge-base, n = 3 / 5 / 10 | 3,41 / 4,60 / 6,06 | indexar 200 notas 4,8 s |
| D prefijo en caché | 3,84 | el prefijo cuesta 114,7 s por persona (y otra vez tras T3) |
| E0 | 3,10 | |
| E (k = 16, nativo) | 3,25 | |

Una pasada de D **sin** reutilizar el prefijo costaría ~115 s (4.395 tokens): 600 ítems serían ~19 h por persona. Con el prefijo en caché D termina, y la caché nativa da lo mismo que el prompt entero (diferencia 0,0 en la calibración; también con el modelo diminuto en float64 y un prefijo más largo que la ventana).

**Memoria del proceso (riesgo abierto)**
- Pico de RSS al cargar el modelo: **13,99 GB**, con tope de 14 GB. Después queda estable en ~10,8 GB. El tope de cgroup (13.999.996.928 B) no mató el proceso, porque las páginas del archivo son recuperables.
- Brazo D: pico de RSS **14,27 GB**, por encima de los 14 GB medidos como RSS. No hubo muerte por falta de memoria, pero el margen es nulo. Causa probable: dos cachés de ~0,94 GB (la del prefijo y la copia por pregunta) más fragmentación del asignador. Opciones: reutilizar una copia de trabajo en vez de `deepcopy` por pregunta, o reducir el pico de carga. No cambia ningún criterio.
- El evaluador todavía no llama a `verificar_presupuesto` dentro de la tanda; pendiente de cablear.
- Memoria disponible: 19 GB sin mi proceso y ~8–10 GB con él cargado. `verificar_carga()` (≥ 15 GB) aprobó las tres cargas.

**Proyección de horas de reloj de todo el plan** (tiempos de arriba, misma contención)

| Bloque | Horas |
|---|---|
| Desarrollo: elegir plantilla (A y B en T1, 4 plantillas × 2 personas) | 2,2 |
| Desarrollo: A y B en T2 | 1,1 |
| Desarrollo: D (T1 y T2, 2 personas) | 1,3 |
| Desarrollo: C, 12 configuraciones en T1 + T2 de la elegida | 6,8 – 7,4 |
| Desarrollo: E0 | 1,2 |
| Desarrollo: ajuste de E (≤ 12 configuraciones en T1; T2 de las 3 mejores) | 6,5 |
| **Desarrollo, total** | **19,2 – 19,8** |
| Prueba: A, B, C, D, E0, E en T1 y T2, 3 personas | 9,7 – 11,0 |
| Prueba: T3 (borrado) en C, D y E, 3 personas | 5,3 – 6,7 |
| **Prueba, total** | **15,1 – 17,7** |
| **Total de reloj** | **34 – 38 h (≈ 70 a 75 tandas de 30 min)** |

Supuestos: 600 ítems por persona (200 de T1 y 400 de T2). El rango depende de qué configuración de C salga elegida (la más barata es bge-small con n = 3, la más cara bge-base con n = 10). No incluye revisión entre tandas, repeticiones por fallos ni el brazo F (**no corrido: requiere GPU**). Una pasada de ~110 tokens ya va a ~250 GFLOPS con 6 hilos, cerca del tope de esta CPU, así que agrupar ítems en lotes no ayuda. Las palancas reales son reducir las configuraciones de C y E del desarrollo o usar los 8 hilos; ambas cambian lo que Victor aprobó o fijó (6 de 8), así que no se aplican sin su decisión.

Pendiente antes de la tarea 12: decisión de Victor sobre la proyección y sobre el pico de memoria de D. Aún no están: tarea 10 (estadística y veredicto), el script `correr.py` de tandas por brazo y el cableado del presupuesto en el evaluador.

## 2026-11-27 — revisión de Victor, respuestas y preparación de la tarea 12

### Memoria: la vara correcta (anónima, no VmRSS)

La corrida de D de la prueba de humo **sí** iba bajo el lanzador (las marcas, incluido `memory.max` 13.999.996.928 B, quedaron en sus JSON). La contradicción entre "el tope mata" y "D marcó 14,27 GB sin morir" viene de qué cuenta cada medida: `ru_maxrss`/`VmHWM` incluye `RssFile`, el archivo del modelo mapeado desde disco (4,7 GB durante la carga), que el kernel recupera cuando hace falta; lo que mata es la memoria anónima. Medido con `scripts/medir_memoria.py` (muestreo cada 50 ms de `/proc/self/status` y del cgroup), `oom_kill 0` en todas las fases.

| Fase | Pico RssAnon | Pico RssFile | Pico VmRSS | `memory.peak` del cgroup |
|---|---|---|---|---|
| Carga del modelo | 10,97 GB | 4,76 GB | 14,66 GB | 14,00 GB (el archivo recuperable cuenta) |
| Prefijo de D | 12,43 GB | 0,09 GB | 12,50 GB | 14,00 GB |
| Un ítem de D, **con copia profunda** | **13,19 GB** | 0,08 GB | 13,26 GB | 14,00 GB |

Regla de Victor: si el pico anónimo de D deja ≥ 1 GB bajo el tope, no se toca el código de D. Dejaba **0,81 GB**, así que se cambió. Una copia de trabajo persistente no habría bajado el pico (habría dos cachés a la vez); lo que lo baja es no mantener dos cachés completas. Cambio: la caché nativa del prefijo se usa **sin copiarla**; cada capa crea tensores nuevos con `torch.cat` al añadir la pregunta, y un hook devuelve la capa a sus tensores originales apenas termina su atención, así que nunca hay más de una capa extendida (~36 MB). Resultado: pico anónimo de D **12,34 GB** (el máximo lo da construir el prefijo; los ítems quedan en 12,24 GB), es decir **1,66 GB** bajo el tope.

Presupuesto cableado en la tanda con esa misma métrica: `MedidorAnon` muestrea la memoria anónima en un hilo y `evaluar.correr_tanda` verifica el pico tras cada ítem; si pasa de 14 GB lanza `PresupuestoExcedido`, la tanda sale con código 2 y escribe `ALERTA.txt`, y la cadena para. `verificar_presupuesto` usa también la anónima. El tope no se subió.

### Brazo D: caché contra prompt entero, cruzando la ventana (prefijo de 4.395 tokens)

`scripts/verificar_d_ventana.py`, persona d1, 8 ítems (4 con la nota fuera de la ventana de 4.096 y 4 dentro, medido sobre la última posición de la pregunta; la condición se calculó aparte y coincide con la que registra el brazo en los 8).

- Caché contra prompt entero sin caché: diferencia máxima de logits **2,7e-5**, de log-probabilidad 1,4e-5 (tolerancia 0,05); **misma opción en 8 de 8**; **no son idénticos bit a bit** (0 de 8), porque el prefijo se calcula por trozos de 512 y el prompt entero de una vez. La calibración de 20 ítems con prompts cortos (diferencia 0,0) no cruzaba la ventana; esta sí.
- Resumen de lo comprobado para D: **8 ítems con prefijo largo** (4 dentro, 4 fuera) con el modelo real, más 20 ítems de prompts cortos; además una prueba con el modelo diminuto en float64 con prefijo más largo que su ventana (< 1e-9).
- Sin fugas entre preguntas, modelo real: X, Y, X da X **idéntico bit a bit**; Y tras X es idéntica a Y tras Y; la suma de los tensores de la caché no cambia; cero hooks residuales. Con el modelo diminuto: caché intacta tras cada pregunta, independencia del orden, restauración aunque la pasada falle.
- Pico anónimo del prompt entero de referencia (solo en esta verificación): 13,46 GB, 0,54 GB bajo el tope.
- Esta verificación tardó unos 27 min, cerca del tope de 30; no es una tanda del experimento.
- Cada respuesta de D registra `posicion_nota` (primer token de la nota dentro del prefijo) y `nota_en_ventana`; la tabla de desarrollo separa el acierto de D en "nota dentro" y "nota fuera".
- **Aviso para T3:** al borrar 50 notas el prefijo de D pierde ~1.100 tokens (≈ 3.300) y vuelve a caber en la ventana de 4.096. El antes/después de D en T3 mezcla dos efectos: hay menos notas, y las notas más viejas pasan a verse en las capas deslizantes. Va al informe.

### Las 12 configuraciones de C (tercer factor escrito antes de correr)

Lo aprobado eran 3, 5 o 10 notas × 2 codificadores = 6. Hay un **tercer factor**: si la consulta de bge lleva el prefijo de búsqueda `Represent this sentence for searching relevant passages: ` (con o sin). Estaba en la decisión 7 original (el constructor elige "si la consulta lleva el prefijo") y duplica las configuraciones a **12** = {small, base} × {3, 5, 10} × {con, sin prefijo}. Victor pidió no recortar configuraciones de C. Regla de selección, fijada antes de correr (`seleccion.elegir_c`): mayor exactitud en T1 de desarrollo (d1 + d2, 400 ítems); empate exacto: se corre T2 de las empatadas y gana la mayor; empate otra vez: menor n, luego bge-small antes que bge-base, luego sin prefijo. Revisiones bge fijadas: small `5c38ec7c…`, base `a5beb1e3…`. Regla de la plantilla (`elegir_plantilla`): mayor exactitud de B en T1 de desarrollo; empate: la primera de las cuatro candidatas.

### Control de versiones: nada más pisado, el código ya no viaja por rsync

- Comparé los 23 archivos que preparé localmente con el commit del servidor: **idénticos** los 23. El único pisado fue `tests/test_brazos.py` (ya corregido y comprobado). Los archivos editados solo en el servidor (`limites.py`, `lectura.py`, `modelos.py`, `test_limites.py`) no tenían copia local que pudiera pisarlos. Desde entonces **el código se escribe en el servidor** (`ssh … 'cat > archivo'`), no con `rsync`.
- Suite en el servidor: **236 pasan, 21 se saltan, 2 deseleccionadas**, cobertura 91 %. Las 21 saltadas: 20 de `tests/test_mps.py` (sin MPS en el servidor) y 1 de `tests/test_limites.py` (`sysctl`, solo macOS). Las 2 deseleccionadas son las pruebas con marca `real` (configuración oficial de Gemma y rechazo de carga sin memoria); se corrieron aparte y pasan.

### Tarea 10 y validación de `correr.py`

- Estadística, criterios y veredicto (`estadistica.py`, 30 pruebas) en el commit `22ae495`, **antes de cualquier número de desarrollo con las reglas finales**: bootstrap pareado de 10.000 remuestreos, semilla 0, dentro de cada persona; V0 (B − A ≥ 20), V1 (B − C ≥ 10), ventaja demostrada (E − C ≥ 10 con IC que excluye el cero), C2 (E ≥ C − 5), C3 corregido (P2 real y ninguna baja de ≥ 2 puntos con IC que excluya el cero en las notas no borradas, T1 ni T2), y el veredicto en el orden de Victor.
- `correr.py` validado contra la prueba de humo: sobre los mismos 20 ítems (d1), los 6 brazos dan **idéntico bit a bit** (elegido, log-probabilidades, tokens) pasando por el camino de producción (tandas con JSONL, cortadas en 7 ítems y reanudadas). Como la prueba de humo original no guardó números por ítem, la referencia se regeneró por el camino directo (`humo.py --fase ref`); además la P1 recalculada da **1,52406028783858e-05, idéntica bit a bit** al valor guardado en la prueba de humo original. Pico anónimo de la validación: 12,29 GB.

### Cadena de tandas

`cadena.py` (sin torch) corre bloques y para si: una tanda sale con error (marcas, memoria disponible < 15 GB, presupuesto, nan/inf, excepción), una tanda no avanza, el commit o el código cambian a mitad, o el árbol del código tiene cambios sin confirmar. No cruza puntos de revisión: la cadena `desarrollo-A-D` termina en la tabla de desarrollo A–D. Las tandas saltan lo ya hecho y nunca recalculan; el `config_hash` impide mezclar configuraciones en un mismo archivo (en la prueba incluye el commit).

### 2026-11-28 — durante la cadena A–D (anotado sin commit para no parar la cadena)

**Autonomía de la cadena.** La cadena `desarrollo-A-D` es un solo proceso en la sesión tmux `memoria-cadena` del servidor (lanzada el 2026-11-27 23:58:40 UTC con el commit `949cf15`). Recorre sola todos los bloques hasta `tabla_A-D.md` y no depende de esta sesión, del Mac ni de que nadie lance cada bloque. Riesgo conocido: `victor` tiene `Linger=no`. El gestor de usuario `user@1001.service` lleva activo desde el 2026-11-08 y hay sesiones abiertas desde hace semanas que lo mantienen vivo, pero si se cerraran **todas** las sesiones de `victor` en iap-dev-01, systemd pararía el gestor y mataría la tanda en curso (las tandas corren en un scope de usuario). La cadena se detendría con un error y se reanudaría sin perder datos (las tandas son reanudables). `loginctl enable-linger victor` lo evitaría, pero es configuración del servidor y no se toca sin permiso de Victor.

**Regla de commits mientras corre una cadena.** La cadena para si cambia el commit o el código (`src/`, `scripts/`, `tests/`, `pyproject.toml`, `uv.lock`), aunque el cambio sea de documentación. Por eso no hay commits ni cambios de código en el repositorio de la cadena hasta que termine; la bitácora se edita sin confirmar. El trabajo de código pendiente se prepara en un clon aparte y se incorpora en la parada.

**Límite de tiempo (decisión de Victor).** Los 30 minutos eran para no forzar el Mac. En iap-dev-01 siguen valiendo solo para las **tandas del experimento** (28 minutos de reloj, ≤ 30). Las verificaciones y pruebas pueden durar **hasta 60 minutos** si corren bajo el lanzador (`scripts/lanzar.sh`) con todas las marcas (tope de 14 GB sin swap, `nice 19`, `oom_score_adj` 1000, 6 hilos, comprobadas por `entorno.comprobar_marcas()`). Va junto a la desviación de plataforma de §4 (fila "Tandas" de la tabla del 27 nov).

**Umbral de alerta de memoria anónima.** 14 GB es el mismo punto en que mata el cgroup, así que la alerta nunca llegaba antes. Se baja a **13 GB** (`ALERTA_ANON_GB`), manteniendo 14 GB como tope duro. Se aplica en la próxima parada, no a mitad de cadena. Picos medidos hasta ahora: 12,34 GB (construir el prefijo de D), 12,29 GB (validación de `correr.py`), 11,06 GB (tandas de A y B); la verificación de D contra el prompt entero (que no es parte del experimento) llegó a 13,46 GB.

**El «bloque de la plantilla» (3.200 ítems)** es la **elección de plantilla en desarrollo**: 4 candidatas (`sin-encabezado-a`, `sin-encabezado-b`, `asistente-a`, `asistente-b`) × brazos A y B × T1 × personas d1 y d2 × 200 ítems = 3.200 pasadas (16 trabajos). Regla: gana la plantilla con mayor exactitud de **B** en T1 de desarrollo (d1 + d2, 400 ítems); empate: la primera de las cuatro. La regla («Gana la de mayor exactitud de B») está en el plan desde el commit `20dfb97` (2026-11-27 14:31 -0500) y el desempate en `seleccion.py`, commit `4e304bd` (2026-11-27 23:37 UTC), y en esta bitácora, commit `949cf15` (23:57 UTC); todos anteriores al primer resultado de desarrollo (la cadena se lanzó a las 23:58 UTC). La tabla de desarrollo debe mostrar las 4 candidatas con A y B, no solo la ganadora, la regla y estos commits.

**Reglas de selección que debe copiar la tabla, tal como están escritas:**
- Plantilla: ver arriba.
- C (12 configuraciones): `seleccion.elegir_c`, commit `4e304bd`; texto en la bitácora, commit `949cf15`.
- E: tal como está en el plan, párrafo «Regla de selección, fija desde ahora» de la tarea 15, escrito en el commit `20dfb97`: *«entre las que tienen T2 de desarrollo no más de 5 puntos por debajo de C, la de mayor T1. Si ninguna lo cumple, la de mayor T1. Empate dentro de 0,5 puntos: menor `k`, luego menos capas. E0 compite como candidata.»*, con las etapas de la búsqueda (k en {4, 8, 16, 32}; umbral y puntaje; capas) y «las etapas se deciden con T1 de desarrollo; T2 se corre para las 3 mejores y para E0». Aún no existe código de `elegir_e`; se escribe y se prueba antes de correr el ajuste de E.

**Prueba (a) de D corrió con el código final, con el hook.** `scripts/verificar_d_ventana.py` terminó el 2026-11-27 23:36:26 UTC, después del commit `5ee29ec` (23:07:47 UTC), que introdujo el hook de restauración por capa. `git diff 5ee29ec HEAD -- brazos.py lectura.py atencion.py` está vacío: ni `brazos.py` ni `lectura.py` ni `atencion.py` cambiaron desde ese commit. Las 8 comparaciones y la prueba de no fugas son, por tanto, del código con el que corre la cadena.

**Plan para el cambio de la tabla.** La cadena genera `tabla_A-D.md` con el código vigente al lanzarla (que solo muestra la plantilla elegida y no las reglas). En la parada se incorpora la tabla completa (4 candidatas con A y B, reglas de plantilla, C y E con sus commits) y el umbral de 13 GB, y se **regenera la tabla** (función pura de los resultados) antes de la revisión de Victor. Los resultados de desarrollo no dependen de esos cambios.

## 2026-11-28 — parada en el punto de revisión: tabla de desarrollo A–D

La cadena `desarrollo-A-D` terminó sola con éxito (inicio 2026-11-27 23:58 UTC, fin 2026-11-28 12:53 UTC, unas 13 h de reloj; la proyección para estos bloques era de 11,6 a 12,2 h) sin alertas ni detenciones. Todas las tandas corrieron con el commit `949cf15`; los picos de memoria anónima por bloque fueron 11,0 a 11,1 GB (A, B, C) y 12,29 GB (D). Resultados en `resultados/desarrollo/`; tabla en `resultados/desarrollo/tabla_A-D.md`.

**Parada.** Se incorporó el clon (`ffcf19e`: alerta de memoria anónima a 13 GB y tabla con las 4 candidatas y las reglas) y se corrigió además el desglose de D por ventana, que mezclaba T1 y T2: ahora va por examen. Suite: 243 pasan, 21 se saltan (20 de MPS y 1 de `sysctl`), 2 deseleccionadas (marca `real`). La tabla se regeneró con el código final; los datos no cambian.

**Elecciones (según las reglas escritas antes de correr)**
- Plantilla: `asistente-a`, B en T1 = 88,25 % (400 ítems); le siguen `sin-encabezado-a` 86,0 %, `asistente-b` 85,5 % y `sin-encabezado-b` 79,75 %. Sin empate.
- C: `base-n10-sinpref`, T1 = 73,0 % (400 ítems); las otras 11 van de 68,0 % a 72,8 %. Sin empate, así que T2 solo se corrió para la elegida.

**Lectura de la tabla (sin cambiar ningún criterio)**
- **V0 en desarrollo se cumple:** B − A en T1 = +48,8 puntos, IC [+43,8, +53,5].
- **V1 en desarrollo se cumple en estimación puntual:** B − C en T1 = +15,2 puntos, IC [+11,0, +19,8].
- **A no está en el azar en T1:** 39,5 % [34,8, 44,2] frente al 25 %. El modelo sin memoria ya acierta 14,5 puntos por encima del azar; el examen deja ver una parte de la respuesta sin la nota (probablemente por cómo se construyen las opciones: la correcta es la distinta de las otras tres). Con `sin-encabezado-b` A cae a 27,0 %, pero esa plantilla da el peor B y la regla manda sobre B.
- **T2 casi no discrimina para A, C y D por un sesgo hacia «sí»:** tasa de «sí» A 99,8 %, C 96,5 %, D 100,0 %; solo B discrimina (100,0 % de «sí» si la nota existe y 30,2 % si nunca se guardó). Por eso A y D dan 50,0 % en T2 (el azar) y C 53,5 %. Efecto para el veredicto: C2 (E ≥ C − 5 en T2) se comparará contra un C de 53,5 %, lo que lo hace fácil de cumplir; no se cambia el criterio, pero el informe debe decirlo.
- **D (todas las notas en el prompt, 4.395 tokens) rinde mucho menos que C en T1:** 51,7 % frente a 73,0 %. Por ventana en T1: nota dentro 53,0 % (n = 362), nota fuera 39,5 % (n = 38; IC [23,7, 55,3], muestra pequeña). En T2 D acierta 100 % en las notas guardadas y 0 % en las nunca guardadas (dice siempre «sí»), dentro y fuera de la ventana.
- **Costos (iap-dev-01, CPU, float32, 6 hilos):** latencia media por pasada A 2,23 s, B 2,55 s, C 6,11 s, D 3,31 s; tokens de prompt medios A 68, B 90, C 289, D 4.501 (procesados 57).

**Pendiente a partir de aquí (no se hizo):** el siguiente punto de revisión es «P1–P4 reales + E0». Falta escribir y probar `elegir_e` (regla de E, ya copiada en la tabla) antes del ajuste de E.

## 2026-11-28 — declaraciones previas a «P1–P4 reales + E0» (antes de cualquier número de E)

Decisiones de Victor tras la tabla A–D: V0 y V1 pasan; sigue con «P1–P4 reales + E0». **Linger:** no se activa (es configuración del servidor y entra por el repositorio `ia-portafolio-infra`, no a mano); el riesgo es recuperable porque la cadena se reanuda. **El ajuste de E no empieza** hasta que Victor revise y apruebe la regla de selección de E (copiada tal cual del plan en `tabla_A-D.md`); tampoco se escribe `elegir_e` hasta entonces.

### Análisis secundarios (declarados ahora; no deciden el veredicto; ningún criterio cambia)

Se reportan para **todos los brazos, en desarrollo y en prueba**. Intervalos al 95 % por bootstrap (10.000 remuestreos, semilla 0, dentro de cada persona; en (a), dentro de persona × clase).

- **(a) T2 sin sesgo.** Margen por enunciado = log-probabilidad(«Yes») − log-probabilidad(«No») (sobre las dos opciones, ya guardada en `logprobs`). **AUC** = probabilidad de que un enunciado guardado tenga mayor margen que uno nunca guardado (empates cuentan 0,5), con IC; más la **tasa de «sí» separada por clase** (guardados / nunca guardados). **C2 se sigue decidiendo con exactitud**, como está escrito. El informe debe decir que C está casi en el azar en T2 (53,5 % en desarrollo, con 96,5 % de «sí») y que por eso C2 es fácil de cumplir.
- **(b) Premisa de la apuesta (solo C).** En T1, porcentaje de preguntas donde la nota correcta está entre las **n recuperadas** (n de la configuración elegida de C), y acierto de C separado por «la trajo» y «no la trajo», con IC. Los registros de C **no guardaban** las notas recuperadas; para A–D se **recalculan** (la recuperación es determinista: mismo codificador, mismas notas, misma consulta) y se guardan en `resultados/desarrollo/C__<config>/recuperadas.json`. Desde ahora los registros de C llevan el campo `recuperadas` (ids, la más parecida primero).
- **(c) Fuga de T1.** Acierto de cada brazo en T1 separado en ítems donde **A acierta** y donde **A falla**, con n e IC.
- **(d) Sesgo de letra.** Distribución de la letra correcta y de la letra elegida por cada brazo en T1 (conteos y porcentajes). **Sí se barajó la posición de la opción correcta:** `examen.items_t1` coloca la correcta en cada letra exactamente n/4 veces por persona (50 de 200 en cada una) con una permutación sembrada, y baraja las incorrectas con la misma semilla.

**Qué guardan hoy los JSON.** Todos los brazos guardan `logprobs` por opción, `elegido` y `correcta` (índice de opción; en T1 es la letra, en T2 0 = «Yes»); D guarda además `posicion_nota` y `nota_en_ventana`. No hay que rehacer nada de A–D salvo (b) para C, que se recalcula como se dijo. E0 usa el mismo formato.

### Orden de las notas en el prompt de D

**Es el del dataset, no aleatorio.** La lista de cada persona sale del reparto por tema (`personas._repartir_en` recorre los 20 temas en el orden de `TEMAS`), de modo que el prefijo de D va ordenado **por tema**. Por eso las 38 preguntas de T1 con la nota fuera de la ventana (notas de las primeras ~14 por persona) son de solo tres temas: `education_learning_styles` (13), `education_resources` (22) y `entertain_games` (3). El grupo «fuera» puede estar sesgado por tema. Control con los mismos 38 ítems: A 44,7 %, B 92,1 %, C 78,9 %, D 39,5 %; son ítems fáciles para B y C, así que la dificultad del tema no explica por sí sola el 39,5 % de D, pero la muestra es pequeña (n = 38). No se cambia el orden (invalidaría los datos de D); el aviso va al informe.

### «P1–P4 reales», protocolo declarado antes de correr

Persona d1, plantilla elegida `asistente-a`, los mismos 20 ítems de la prueba de humo (10 de T1 y 10 de T2). Corre bajo el lanzador como un paso de la cadena; si algo no pasa, la cadena para (si P1 no pasa no se avanza).
- Tolerancia `tol = max(0,05, 2·d)`, con `d` = máxima diferencia de log-probabilidad entre el prompt entero y la caché nativa en esos 20 ítems **con esta plantilla** (decisión 4 de Victor).
- **P1:** una sola nota en memoria (sin filtro) contra la nota en el prompt (brazo B). Pasa si la diferencia de log-probabilidad es ≤ `tol` en los 20 y elige la misma opción donde el margen entre las dos primeras supera `tol`. **Controles negativos:** (i) hueco corrido en 1; (ii) la nota con un token menos; (iii) la nota de **otro** ítem en la memoria. Un control está «detectado» si la diferencia supera `tol` en al menos 18 de los 20 ítems; además se reporta la razón entre la mediana de la diferencia del control y la mayor diferencia honesta. Si un control **no** se detecta, se dice: P1 con esa tolerancia no tiene potencia para esa falla.
- **P2:** memoria de 12 notas de d1, borrar 3, contra construirla sin ellas; tensores y logits **bit a bit** en 5 ítems (la CPU repite bits; se comprueba de nuevo con la misma entrada dos veces). **Control:** la memoria completa de 12 (sin borrar) **no** es igual a la de 9: logits distintos en los 5 ítems.
- **P3:** memoria vacía contra la atención `eager` original, **bit a bit** en los 20 ítems. **Control:** con una nota en memoria el resultado difiere (logits distintos en los 20 y diferencia de log-probabilidad > `tol` en al menos 18).
- **P4:** filtro neutro (k = total + 5, nativo y coseno) contra E0 con la memoria de 200 notas de d1, **bit a bit** en 5 ítems. **Control:** k = 1 (nativo) da logits distintos de E0 en los 5.
- Todo se guarda en `resultados/verificacion/p1_p4_reales.json`.

### E0 en desarrollo

E0 × {d1, d2} × {T1, T2}, plantilla `asistente-a`, sin filtro: 1.200 pasadas. La memoria de cada persona se construye con la plantilla elegida (cabecera distinta de la de la prueba de humo) y se guarda en `memoria/<persona>__asistente-a/`. Cadena `desarrollo-P1P4-E0`: P1–P4 reales → tandas de E0 → tabla de E0 con IC y por persona, E0 − C y E0 − D pareados, los análisis secundarios de A–D y de E0 y P1–P4 con sus controles → punto de revisión.

## 2026-11-28 — Segunda desviación de plataforma: Colab con GPU (escrita antes de que exista un número de GPU)

Decisión de Victor. La plataforma oficial pasa de iap-dev-01 (CPU) a **Google Colab con GPU**, usando el CLI oficial (`google-colab-cli`) y sus unidades de cómputo. Es la segunda desviación de plataforma de §4 (la primera fue Mac → iap-dev-01, 27 nov). Anotada y, apenas termine la cadena de E0, confirmada en un commit antes de cualquier número de GPU (no se confirma antes porque cualquier commit detiene la cadena en curso).

**Qué pasa con el servidor.** La cadena `desarrollo-P1P4-E0` es la **última** que corre allí. Toda la corrida de CPU (A–D, P1–P4 reales, E0) queda como **piloto y referencia de regresión**; **no se mezcla ningún número de CPU con los oficiales**. Tras copiar los resultados, el experimento se desmonta del servidor (ver abajo).

**Lo que no cambia:** código, versiones fijadas (torch 2.15.0, transformers 5.24.1; en Colab, la compilación de torch para CUDA de la misma versión), float32, examen, reparto, criterios (con la enmienda de C2, ver nota), reglas de selección, los cuatro puntos de revisión y «la prueba se corre una vez».

**GPU.** Un solo tipo para todo (L4 o A100; **no T4**). Cada JSON guarda el modelo de GPU y la versión de CUDA/torch; se reportan las unidades de cómputo gastadas por bloque. float32 de verdad: precisión de multiplicación de matrices `highest`, TF32 desactivado (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`), `torch.use_deterministic_algorithms(True)` y `CUBLAS_WORKSPACE_CONFIG=:4096:8`; se registra todo en el JSON de cada corrida.

**Secretos.** El inicio de sesión de Google lo hace Victor. El token de Gemma no pasa por el chat ni queda en logs; si no hay forma limpia de dárselo a Colab, se suben los pesos (están en el Mac, en `.cache/hf`, con SHA-256 verificado contra Hugging Face).

### Puerta de regresión (fijada antes de correr; nada cuenta hasta pasarla)

**(a) Batería con el modelo diminuto en CUDA, dos veces.** Toda la batería de pruebas con el modelo diminuto en CUDA y, aparte, la misma corrida de las pruebas de bits (P1–P4 y repetibilidad) **dos veces en procesos distintos**, comparando el SHA-256 de los logits de entradas fijas. Si los bits **no** se repiten, P2 y P4 van con la tolerancia de P1 (`max(0,05, 2·d)`, como ya está decidido) y se dice.

**(b) Desarrollo completo repetido en GPU y comparado con CPU ítem por ítem.** Se repite en GPU todo el desarrollo A–D (las cuatro plantillas con A y B en T1; A y B en T2; D; las 12 configuraciones de C en T1 y T2 de la elegida) y E0, y se compara con los resultados de CPU:
- Para cada ítem, margen de CPU = diferencia entre las dos mayores log-probabilidades de sus opciones (en T2, |logp(sí) − logp(no)|).
- **Si el margen de CPU supera 0,05, la opción elegida en GPU debe ser la misma.** Un solo desacuerdo con margen mayor que 0,05 es **fallo**: la cadena para y se avisa. Los ítems con margen ≤ 0,05 que cambien de opción se reportan, no fallan.
- Se reporta, por brazo y bloque, la **diferencia máxima de log-probabilidad** entre GPU y CPU y el número de ítems comparados.

**Selecciones.** La plantilla y la configuración de C se **vuelven a derivar en GPU con las mismas reglas**. Si un casi-empate cambia de ganador, **manda la GPU** y se reporta con los dos resultados.

**Efímero.** La máquina de Colab desaparece: resultados y logs se copian fuera al cerrar cada bloque, con su commit. Las cadenas siguen sin cruzar puntos de revisión.

### Desmontaje del servidor y copia que manda

Antes de borrar nada en iap-dev-01: copia **verificada** de todo el repositorio (historia de git en un `git bundle`), de `resultados/` (incluidos los logs de cadena) y de `BITACORA.md` al Mac, comprobando hashes y que el bundle clona y pasa su suite. **La copia que manda vuelve al Mac** (el código viaja Mac → Colab por git, no por `rsync` al servidor). Después se elimina el experimento del servidor y **solo quedan los resultados** (`resultados/`); no se toca nada que no sea de este proyecto (la caché de `uv` y el Python gestionado por `uv` son del usuario y de otros usos, y se dejan).

### Nota sobre «la enmienda de C2»

Entiendo por la enmienda de C2 lo declarado el 28 nov: C2 sigue decidiéndose **con exactitud** en T2, como está escrito, y el informe debe decir que C está casi en el azar en T2 (por su sesgo hacia «sí») y que por eso C2 es fácil de cumplir; la AUC se reporta aparte y no decide. Si la enmienda es otra, se corrige aquí antes de correr.

### 2026-11-28 — la cadena de E0 paró por la alerta de 13 GB y se reanudó (última cadena en CPU)

**Qué pasó.** Con E0 de d1 ya completo (T1 200 + T2 400), la tanda de E0 paró al empezar d2: `PresupuestoExcedido: pico de memoria anónima 13,04 GB > tope 13 GB` (código 2, `ALERTA.txt`, la cadena no arrancó nada más). El freno hizo lo que debía: el umbral de 13 GB fijado hoy a pedido de Victor saltó antes del tope duro de 14 GB. Quedaron escritos E0/d2 T1 con 1 ítem y T2 con 0.

**Causa.** No era memoria viva. Al construir la memoria de d2 (200 notas × 21,96 tokens ≈ 4.391 tokens, 0,94 GB), `construir_almacen` guardaba una lista de tensores por nota y luego hacía un `cat` por capa (el doble de memoria viva durante la construcción), justo después de soltar la de d1; y el asignador de C no devuelve al sistema la memoria que se libera, de modo que la memoria anónima residente quedaba inflada (13,04 GB) aunque lo vivo fuera ~12,3 GB.

**Corrección (sin tocar el umbral ni el tope).** (1) `construir_almacen` escribe cada nota en su sitio de una reserva única por capa; con Gemma real, **idéntico bit a bit** a añadir las notas una a una (12 notas de d2, 307 tokens, K y V de las 26 capas, notas y hueco; `scripts/comprobar_construccion.py`) y con el modelo diminuto en la suite. (2) `limites.devolver_memoria()` (`gc.collect()` y `malloc_trim` de glibc) se llama al soltar la memoria de otra persona, tras construir y guardar una memoria, y antes de empezar a medir cada trabajo, para que el pico medido parta de memoria viva. Suite: 272 pasan, 21 se saltan, 2 deseleccionadas.

**Efecto sobre los datos.** Ninguno: los resultados de E0 de d1 se produjeron con el código anterior, y la construcción nueva da exactamente los mismos tensores. Los archivos de resultados no cambian de formato; el `config_hash` de desarrollo no incluye el commit, así que la tanda reanuda sin recalcular nada.

**Cadena de reanudación.** `desarrollo-E0-reanudar` (tanda de E0 → tabla de E0 → punto de revisión): no repite P1–P4 reales, que ya pasaron (`resultados/verificacion/p1_p4_reales.json`). Es la última en CPU.

## 2026-11-28 — cierre del piloto de CPU y puerta de regresión (a) en Colab

### Piloto de CPU terminado y servidor desmontado

La cadena de reanudación de E0 terminó con éxito en iap-dev-01 (**la última en CPU**): E0 completo en d1 y d2, `tabla_P1-P4_E0.md` generada. Sin alertas (con la corrección de memoria, el pico anónimo de E0 fue 11,13 GB). **Todo lo de CPU es piloto y referencia de regresión; no se mezcla con los números oficiales.**

- **Copia verificada:** los 94 archivos de `resultados/` del servidor se copiaron al Mac y coinciden por SHA-256 (94 de 94, manifiesto generado en el servidor); la historia del código (`c5a31ec`) ya estaba en el Mac. En el servidor no había cambios de código sin confirmar (solo resultados).
- **Desmontaje:** del servidor se eliminó todo salvo `resultados/` (de 9,1 GB a 5,1 MB, 94 archivos), junto con `~/memoria-preparacion` y archivos temporales. No quedó ningún proceso ni sesión de tmux del experimento. No se tocaron la caché de `uv` ni el Python gestionado por `uv` (son del usuario y de otros usos).
- **La copia que manda vuelve al Mac** (el código viaja Mac → Colab con `rsync` por el puente SSH del CLI de Colab).
- **Organización:** los resultados del piloto quedaron bajo `resultados/piloto-cpu/` (`desarrollo/`, `verificacion/`, `humo/`, `humo-validar/`) y su configuración en `config/piloto-cpu-desarrollo.json`; `config/desarrollo.json` queda solo con lo estático (commit de PrefEval, semilla y hashes de las personas) para que las selecciones oficiales se deriven de cero en GPU.

**Resultados de E0 en CPU (piloto, desarrollo, plantilla `asistente-a`):** T1 **26,5 %** [22,2, 31,0] (n = 400) y T2 50,1 % [46,6, 53,5] (n = 800). E0 − C = −46,5 puntos en T1 [−52,8, −40,0] y −3,4 en T2; E0 − D = −25,2 en T1. En T1, E0 elige la letra A el **91,0 %** de las veces (la correcta está repartida 25 % por letra), y en T2 dice «sí» el 99,9 %. AUC de T2 de E0 = 0,505. P1–P4 reales pasaron (tolerancia 0,05); el control «hueco corrido en 1» de P1 no se detectó (12/20 con la regla de 18/20). Es un hallazgo del piloto que no cambia ningún criterio: E0 es el control del filtro (memoria entera, sin top-k) y P1–P4 pasan; la lectura de 4.391 tokens de memoria por capa sin filtrar degrada el modelo por debajo de A. Se repetirá en GPU como parte de la puerta de regresión.

### Colab: puerta de regresión (a) con el modelo diminuto en CUDA — **pasa**

Sesión `memoria`, GPU **NVIDIA L4** (23 GB, capacidad 8.9), Colab, Python 3.13.16, `torch 2.15.0+cu132` (CUDA 13.2, driver 580.82), `transformers 5.24.1` y el resto de versiones del `uv.lock` (`scripts/colab/requisitos.txt`; solo cambia torch a la compilación CUDA de la misma versión). float32 con TF32 apagado, precisión de matmul `highest`, `torch.use_deterministic_algorithms(True, warn_only=True)` y `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Batería con el modelo diminuto en CUDA** (`tests/test_cuda.py`, `test_dispositivo.py`, `test_plataforma_gpu.py`): **52 de 52**, incluidas las comparaciones **bit a bit** de P2, P3 y P4 y la repetibilidad con la misma entrada, en float32 y float64.
- **Misma corrida dos veces en procesos distintos** (`scripts/repetibilidad.py`, huella SHA-256 de los logits de A, B, D, E0, E, la memoria K/V y el borrado, en float32 y float64): las **14 huellas coinciden** entre los dos procesos (`7d235af2…`). Por tanto **los bits se repiten en CUDA en esta GPU** y P2 y P4 se exigen **bit a bit** (no hace falta la tolerancia de P1).
- Suite completa en la CPU de la VM: 325 pasan, 24 se saltan (20 de MPS, 1 de `sysctl` y 3 del systemd de usuario del servidor), 2 deseleccionadas.
- Unidades: la sonda y esta puerta gastaron 0,27 unidades (L4: **2,33 unidades/hora**; saldo inicial 240).

### Hallazgos operativos de Colab (para quien repita esto)
- `colab upload` (API de contenidos de Jupyter) falla con 500 con archivos de 200 MB y va a ~1 MB/s: no sirve para los pesos. Sirve **`rsync` por el puente SSH del CLI** (`ProxyCommand=colab ssh --proxy-mode`) con una clave desechable `~/.ssh/colab_memoria` creada para esto; 200 MB con hash idéntico.
- `colab new --gpu L4` devolvió «Service Unavailable» una vez y funcionó al reintentar.
- Los blobs del caché de Hugging Face son enlaces a otro sitio del caché (xet): hay que enviarlos con `rsync -L` o llegan como enlaces rotos.
- Un mensaje de error del CLI imprimió la URL con el token de proxy de esa sesión efímera (ya terminada); desde entonces las salidas se truncan.

### Pesos de Gemma
Se suben desde el Mac por `rsync` (sin ningún token) y se verifica el SHA-256 de cada blob en la VM (el nombre del blob es su SHA-256).

## 2026-11-28 — declaraciones previas: enmienda de C2, comprobación CPU↔GPU y diagnóstico secundario de E0

### Cronología de la enmienda de C2 (anotada tal cual)

- **Enmienda:** «C2 se sigue decidiendo con exactitud, como está escrito; el informe debe decir que C está casi en el azar en T2 y que por eso C2 es fácil de cumplir» (junto a la AUC de T2 como análisis aparte). Quedó escrita en el commit **`5e1828d`, 2026-11-28 15:02:23 UTC** (sección «Análisis secundarios», punto (a)).
- **Apertura de E0 del piloto de CPU:** el código de E0 y de la cadena se confirmó en `54b0f9e` a las 15:13:00; la cadena `desarrollo-P1P4-E0` se lanzó a las 15:14:19; P1–P4 reales terminaron a las 15:37:56 y E0 empezó justo después (su primer archivo, d1 T1, terminó de escribirse a las 15:58:07). **La enmienda quedó antes de abrir E0** (35 minutos antes del primer cálculo de E0).
- **Lo que quedó después:** mi **nota de interpretación** «Entiendo por la enmienda de C2 lo declarado el 28 nov…» está en `c5a31ec`, **2026-11-28 16:40:47 UTC**, es decir, **después** de que E0 de d1 estuviera completo (16:26:25) y de que la cadena de E0 parara por la alerta de memoria (~16:36). Es una paráfrasis mía de la enmienda, no la enmienda; se anota tal cual. Victor no había contestado si «la enmienda de C2» era otra cosa.

### Comprobación extra de la puerta de regresión (CPU ↔ GPU)

La diferencia de log-probabilidad CPU↔GPU por ítem (máximo entre sus opciones) debe ser **pequeña pero no cero**. Se reporta en cada bloque cuántos ítems dan exactamente 0, la mediana, el p95 y el máximo. **Si casi todos dan 0 (más de la mitad, con al menos 50 ítems), se está comparando el piloto consigo mismo y la regresión falla** (la cadena para). También falla si algún registro de GPU no lleva el modelo de GPU y la hora de cálculo, o si un ítem tiene la misma configuración (`config`) en CPU y GPU. **Cada registro y cada JSON oficial lleva el dispositivo (modelo de GPU) y la hora de cálculo UTC** (`hora` en cada línea de resultados; `hora_utc` y `plataforma` en los estados, las verificaciones, las regresiones y las tablas).
- Primera medida (cadena de GPU en marcha, bloques de plantilla, A/B en T2, D y parte de C; 8.314 ítems): exactamente 0 en 140 (1,68 %), mediana 9,5e-6, p95 3,0e-5, máximo 1,55e-4; 0 registros sin modelo de GPU; 0 coincidencias de `config` con la CPU. Esa primera corrida **no lleva `hora`** (el campo se añadió después, a pedido de Victor), así que **no es oficial**: se conserva como corrida 0 y se repite completa con el código que sí la guarda; que la repetición dé bit a bit lo mismo que la corrida 0 será una comprobación más de repetibilidad en GPU.

### Diagnóstico secundario de E0 (declarado antes de implementarlo y de correrlo)

Solo en **desarrollo** (d1 y d2), solo T1, plantilla elegida. **Sin efecto en el veredicto ni en la selección de E.** Se corre **después de pasar la puerta de regresión** (A–D y E0 en GPU).
- **Qué:** E0 (memoria completa, **sin filtro**) con **1, 10, 50 y 200 notas** en memoria. En cada pregunta, la memoria incluye **siempre la nota correcta**; las demás se eligen **al azar con semilla** entre las otras notas de la persona (`Random(f"{semilla}:{id del ítem}:E0N")`), **anidadas** (las 9 de n = 10 son las primeras de las 49 de n = 50, que son las primeras de las 199 de n = 200). Con n = 200 es la memoria completa de siempre.
- **Cómo:** las notas se codifican por separado, así que el K/V de un subconjunto sale de la memoria de 200 notas de la persona quitando el resto (`Almacen.sin_notas`, ya probada bit a bit en P2); no hace falta reconstruirla.
- **Qué debe cumplirse:** con **1 nota** debe coincidir con B (es P1): misma opción donde el margen de B supere 0,05 y diferencia de log-probabilidad ≤ 0,05 en los 400 ítems. Con **200 notas** debe dar, bit a bit, lo mismo que E0 en T1 ya calculado (comprobación del mecanismo de subconjuntos).
- **Qué se reporta:** acierto de T1 por número de notas (n, IC 95 % por bootstrap dentro de cada persona, por persona), la letra elegida por n (sesgo de letra), el acierto de B y de A en los mismos ítems como referencia, y la diferencia con B con 1 nota. **La lectura** es descriptiva: si el mecanismo **se rompe con pocas notas** o **se degrada poco a poco**, y si hay un fallo que **solo aparezca con varias notas**. No se infiere causa.
- **Cadena:** `gpu-diagnostico-E0` (tanda de `diag_e0` → tabla → punto de revisión), después de las cadenas de A–D y de P1–P4 + E0 y antes de entregar el punto de revisión 2 a Victor.

## 2026-11-28 — desarrollo A–D oficial en GPU (punto de revisión 1) y puerta de regresión (b)

**Plataforma:** Colab, **NVIDIA L4** (23,7 GB, capacidad 8.9), `torch 2.15.0+cu132` (CUDA 13.2), float32 con TF32 apagado, cálculo determinista; versiones del `uv.lock` salvo torch con CUDA (`resultados/colab-freeze.txt`). Commit del código: `c6ecd89`. Cadena `gpu-desarrollo-A-D`, **2026-11-28 18:19:16 → 18:49:49 UTC** (30 min de reloj, unas 11.600 pasadas), pico de VRAM 10,62 GB, pico de memoria anónima del anfitrión 1,15 GB.

**Corrida 0 (no oficial) y corrida oficial.** La primera corrida completa de A–D en GPU (`resultados/gpu-corrida-0/`, 17:50 → 18:15 UTC) no guardaba la hora de cálculo; se conservó apartada y se repitió entera con el código que sí la guarda (`resultados/desarrollo/`). **Repetición contra la corrida 0: 11.600 de 11.600 ítems idénticos bit a bit** (elegido y todas las log-probabilidades), en procesos distintos. Es más evidencia de repetibilidad de la GPU, a escala.

**Puerta de regresión (b), A–D contra el piloto de CPU — PASA en los cinco bloques** (código con las comprobaciones nuevas):

| Bloque | Ítems | Fallos (margen CPU > 0,05) | Cambios de opción con margen ≤ 0,05 | Exactamente 0 | Mediana | p95 | Máximo |
|---|---|---|---|---|---|---|---|
| plantilla (A, B en T1; 4 plantillas) | 3.200 | 0 | 0 | 1 (0,03 %) | 9,5e-6 | 3,1e-5 | 1,55e-4 |
| A y B en T2 | 1.600 | 0 | 0 | 123 (7,69 %) | 5,7e-6 | 2,2e-5 | 5,6e-5 |
| D | 1.200 | 0 | 0 | 16 (1,33 %) | 1,3e-5 | 3,6e-5 | 7,4e-5 |
| C, 12 configuraciones en T1 | 4.800 | 0 | 0 | 1 (0,02 %) | 9,5e-6 | 2,9e-5 | 1,07e-4 |
| C elegida en T2 | 800 | 0 | 0 | 68 (8,50 %) | 5,7e-6 | 1,7e-5 | 3,0e-5 |

Total 11.600 comparaciones. La diferencia entre CPU y GPU es pequeña pero no cero (los ceros de T2 vienen de log-probabilidades saturadas), sin sospecha de comparar el piloto consigo mismo, **todos los registros llevan el modelo de GPU y la hora** (11.600 de 11.600) y ninguno comparte configuración con la CPU. **Las selecciones se rederivaron en GPU con las mismas reglas y no cambiaron:** plantilla `asistente-a`, C `base-n10-sinpref`. La tabla `resultados/desarrollo/tabla_A-D.md` coincide con la del piloto de CPU **en todas sus cifras de acierto, IC, tasas de «sí», diferencias pareadas, configuraciones de C y D por ventana**; solo cambian las latencias (GPU 0,07–0,23 s por pasada, frente a 2,2–6,1 s en CPU).

**Unidades:** saldo inicial 240,00 → **235,66 al cerrar este bloque; llevo gastadas 4,34** (incluye la sonda, la puerta (a), 40 minutos de subida de pesos, la corrida 0 y la oficial).

**Incidentes operativos de esta parte** (todos corregidos, ninguno afectó a datos oficiales): (1) una primera cadena en GPU arrancó sobre archivos del piloto de CPU que habían quedado en la VM y los dio por hechos; se detuvo en segundos, no se copió nada al Mac, y desde entonces una tanda no da por hecho un archivo de otra configuración y `enviar` no manda resultados oficiales; (2) el vigilante se colgó dos veces por llamadas de Colab que no volvían; ahora cada llamada tiene límite de tiempo con `kill -9` de respaldo.

**Pendiente (no se hizo):** P1–P4 reales y E0 en GPU (cadena `gpu-desarrollo-P1P4-E0`), luego el diagnóstico secundario de E0 (`gpu-diagnostico-E0`). Se paró en el punto de revisión 1 y la sesión de Colab se detiene para no gastar unidades mientras Victor revisa; la sesión siguiente exige volver a subir los pesos (~40 min).

## 2026-11-29 — decisiones de Victor tras el punto de revisión 1 (GPU), declaradas ANTES de correr P1–P4 reales, E0 en GPU o cualquier E con filtro

**1. Punto 1 en GPU: aprobado.** La regla de selección de E fue leída del plan por Victor.

**2. P1 se endurece: la tolerancia de P1 baja de 0,05 a 0,001** (`TOLERANCIA_P1`). Motivo: en el piloto el control «hueco corrido en 1» no se detectó (mediana 0,06 contra tolerancia 0,05) mientras la diferencia honesta fue 1,6e-5; con 0,001 queda un margen de unas 60× hacia cada lado. «Misma opción» se exige donde el margen de la referencia supera 0,001. **Los tres controles de P1 (hueco corrido en 1, nota con un token menos, nota de otro ítem) tienen que detectarse (≥ 90 % de ítems sobre 0,001); si alguno no, la cadena para** (el programa sale con error si `pasa` o `controles_detectados` es falso). P2–P4 conservan `tol = max(0,05, 2d)`. Afecta solo a la verificación P1–P4 real que se corre ahora en GPU; el piloto de CPU, con 0,05, queda como estaba y no se vuelve a juzgar. Commit de esta declaración: el que contiene esta sección.

**3. Regla de selección de E: aprobada como está en el plan, con una precisión que forma parte de la enmienda de C2.** La cláusula de T2 es el reflejo de C2, así que sigue a la enmienda. Texto fijo desde ahora:

> Regla de selección, fija desde ahora: entre las que cumplen en desarrollo las dos condiciones de C2 (exactitud de T2 ≥ C − 5 puntos y AUC de T2 ≥ AUC de C − 0,05), la de mayor T1. Si ninguna las cumple, la de mayor T1. Empate dentro de 0,5 puntos: menor `k`, luego menos capas. E0 compite como candidata. Las etapas se deciden con T1; T2 se mide solo para las 3 mejores y E0.

Esto reemplaza la indicación anterior de Victor de no tocarla, que dio sin haberla leído. No hay todavía código de selección de E ni se ha corrido ningún E con filtro: la declaración precede a ambos.

**4. Enmienda de C2: cronología confirmada.** La enmienda («C2 se decide con exactitud…, y el informe dice que C está casi en el azar en T2») está en el commit **`5e1828d`, 2026-11-28 15:02:23 UTC**. La cadena de E0 del piloto se lanzó a las **15:14:19 UTC**, P1–P4 del piloto terminó a las 15:37:56 y el primer archivo de E0 se cerró a las 15:58:07: **la enmienda quedó escrita ANTES de ver cualquier número de E0 del piloto.** Lo posterior fue mi nota de interpretación en `c5a31ec` (16:40:47 UTC, con E0 de d1 completo), registrada como tal. La enmienda está escrita antes del ajuste de E, que no ha empezado.

**5. Piloto: la alerta de 13 GB de la tanda de E0 y lo que cambió entre las dos corridas.** (Ya anotado en la sección de `c5a31ec`; se resume aquí.) La primera corrida paró al empezar d2 con `PresupuestoExcedido: 13,04 GB > 13 GB` (alerta que Victor pidió bajar de 14 a 13). Entre esa corrida y la que terminó cambiaron **solo dos cosas, sin tocar umbral ni tope:** (1) `construir_almacen` escribe cada nota en su sitio de una reserva única por capa en vez de guardar una lista de tensores y hacer un `cat` por capa (el doble de memoria viva durante la construcción), idéntico bit a bit con Gemma real (`scripts/comprobar_construccion.py`); (2) `limites.devolver_memoria()` (`gc.collect()` + `malloc_trim`) al soltar la memoria de otra persona, tras construir y antes de medir cada trabajo. La causa era memoria anónima residente inflada por el asignador, no memoria viva (~12,3 GB). Los archivos de E0/d1 ya hechos se conservaron y d2 se reanudó (`desarrollo-E0-reanudar`), con el mismo hash de configuración. En GPU el pico de memoria del anfitrión de A–D fue de 1,15 GB y este problema no aplica.

**6. Plataforma y orden.** La sesión de Colab **no se cierra entre los puntos de revisión de hoy** (2,33 unidades/h; evita volver a subir pesos); se siguen copiando resultados al Mac al cerrar cada bloque. Orden: P1–P4 reales + E0 en GPU → diagnóstico de E0 (1, 10, 50 y 200 notas) → punto de revisión 2. Las tablas las lee la revisión directamente de `resultados/` en el Mac.

### 2026-11-29 — CORRECCIÓN al punto 4 de las decisiones de hoy y a la «Cronología de la enmienda de C2» (lo anterior no se borra)

**Lo que dije estaba mal.** El commit `5e1828d` (15:02:23 UTC del 28 nov) **no es la enmienda de C2**: es la *declaración previa* (C2 se decide por exactitud; el AUC va aparte como análisis (a)). Yo había tomado esa declaración por la enmienda y la cronología «antes de E0» que escribí describe la declaración, no la enmienda. Mi nota de `c5a31ec` («entiendo por la enmienda de C2…») tampoco la recogía.

**La enmienda (aprobada por Victor al pegarla, 2026-11-29).** C2 (veredicto, sobre la prueba, estimaciones puntuales) se cumple si se cumplen las dos:
- (i) exactitud de E en T2 ≥ exactitud de C − 5 puntos (como estaba);
- (ii) AUC de E en T2 ≥ AUC de C − 0,05 (el AUC del análisis (a)).

Solo añade una condición: puede endurecer el veredicto de E, nunca ablandarlo. El informe muestra C2 en sus dos partes.

**Cronología, tal cual me la dio Victor.**
- La revisión la propuso Victor el 28-nov entre las 15:15 y las 15:51 UTC, tras ver en A–D que C tiene AUC 0,892 con exactitud 53,5 %, y antes de que existiera ningún número de E0 (primer archivo de E0 del piloto: 15:58 UTC).
- Ese bloque de la revisión no se pegó en la sesión; por eso no quedó escrito en su momento.
- **Se registra hoy, 2026-11-29, después de conocer E0 del piloto (T2 50,1 %, AUC 0,505) y antes de cualquier número de E en GPU y de cualquier E con filtro.** Es decir: la enmienda *no* quedó escrita antes de ver E0 del piloto; solo se propuso antes de que existiera. El efecto práctico es conocido: con E0 del piloto, que dice «sí» casi siempre, la condición (ii) no se cumpliría.

**Cláusula de T2 de la regla de selección de E** (escrita en `daf0d5f`): queda igual; ahora sí coincide con C2.

**Código del veredicto.** `estadistica.criterios(m, p2_real, auc_t2)` aplica las dos condiciones (`C2_exactitud`, `C2_auc` y `C2` = ambas), con pruebas (bordes ±0,05 de AUC, solo exactitud mala, solo AUC mala, y que la enmienda solo endurece: el mismo caso pasa de «Seguir» a «A medias»). `auc_t2` es obligatorio: no se puede calcular el veredicto sin el AUC. Falta cablear el informe final para mostrar C2 en sus dos partes (se hace en la tarea del informe, antes de congelar).

**Diagnóstico de E0: «1 nota = B» con la tolerancia de P1.** La comprobación usa 0,001 (no 0,05): se reporta la diferencia máxima, los ítems que superan 0,001 y la misma opción donde el margen de B supera 0,001. **Si algún ítem la supera, o la opción cambia, `tabla DIAG` sale con error y la cadena para.**

**Antes de lanzar `gpu-desarrollo-P1P4-E0`:** suite completa en verde con el cambio de P1 y el C2 de dos partes (360 pasan, 40 se saltan, 2 deseleccionadas).

## 2026-11-29 — P1–P4 reales, E0 y diagnóstico de E0 en GPU (punto de revisión 2)

**Plataforma:** Colab, NVIDIA L4, `torch 2.15.0+cu132`; código `c2fb06f`; pesos verificados por SHA-256 tras la subida. Cadenas `gpu-desarrollo-P1P4-E0` (≈17:55–18:00 UTC) y `gpu-diagnostico-E0`, ambas lanzadas con el código ya confirmado. **P1 con tolerancia 0,001 y C2 de dos partes declarados antes (`daf0d5f`, `c2fb06f`).**

**Incidentes operativos** (sin efecto en datos): (1) el primer intento de `verificar p1-p4` paró en un segundo porque la VM nueva no tenía `datos/` (`enviar` no los manda); se regeneraron con `scripts/preparar_datos.py` y sus hashes coinciden con los fijados en `config/desarrollo.json`; la selecciones (plantilla `asistente-a`, C `base-n10-sinpref`) se regeneraron en la VM a partir de los resultados oficiales de A–D y coinciden; (2) la llamada de lanzamiento se colgó y retuvo la única conexión SSH; se cerraron los procesos del Mac y la cadena siguió sin interrupción en la VM.

**P1–P4 reales: pasan.** P1 (0,001): diferencia honesta máxima 5,0e-5, misma opción 20/20; los tres controles detectados 20/20 (medianas 0,060, 0,45 y 6,5). P2, P3 y P4 pasan bit a bit con sus controles detectados.

**E0 (GPU):** T1 26,5 % [22,2; 31,0], T2 50,1 % [46,6; 53,5], AUC de T2 0,505. E0 − C: −46,5 puntos en T1, −3,4 en T2. Elige la letra A en el 91 % de T1. Con la enmienda, **E0 no cumpliría C2** (AUC 0,505 < 0,892 − 0,05). Regresión CPU↔GPU de E0: 1.200 ítems, 0 fallos, 0 cambios de opción, ceros exactos 0,9 %, mediana 2,2e-5, máximo 1,5e-4.

**Diagnóstico de E0 (secundario, no decide nada), T1 con n notas en memoria:** 1 nota 88,2 %, 10 notas 80,0 %, 50 notas 68,5 %, 200 notas 26,5 % (B 88,2 %, A 39,5 %). Con 1 nota es igual que B: misma opción en 400/400 ítems, diferencia máxima 7,5e-5, 0 de 400 superan 0,001. Con 200 notas es idéntico bit a bit a E0 (400/400). **El mecanismo no se rompe con pocas notas: se degrada gradualmente** al crecer la memoria, y la letra elegida se concentra en A solo con la memoria entera (23/24/26/26 % con 1 nota; 11/20/37/32 % con 50; 91/0/2/8 % con 200). Descarta un fallo que aparezca solo con varias notas en el sentido de que el sesgo ya se nota con 50 y se agrava, pero la lectura con una sola nota es correcta.

## 2026-11-29 — punto de revisión 2 aprobado; declaraciones previas del ajuste de E (antes de correr ningún E con filtro)

**Punto 2 aprobado** (la revisión recalculó la tabla desde los JSONL y coincide). Se pasa al ajuste de E (tarea 15). Todo lo que sigue se declara antes de correr cualquier E con filtro y queda en el commit que contiene a `elegir_e`.

**Regla de selección de E** (`seleccion.elegir_e`, con pruebas): tal como está en la bitácora (`daf0d5f` más la corrección de hoy). Candidatas: las 3 mejores configuraciones por T1 y E0. Entre las que cumplen en desarrollo las dos condiciones de C2 (exactitud de T2 ≥ C − 5 puntos y AUC de T2 ≥ AUC de C − 0,05; en el borde exacto cumple), la de mayor T1; si ninguna cumple, la de mayor T1 de las cuatro. Empate dentro de 0,5 puntos de T1 (inclusive): menor `k`, luego menos capas (E0 cuenta como el mayor `k` y 26 capas). C de referencia: la elegida (`base-n10-sinpref`) con su exactitud y AUC de T2 en desarrollo medidos en GPU. La función devuelve la traza (quién cumple cada condición, quién gana y por qué), que va en la tabla del punto 3. Las pruebas cubren las dos condiciones y sus bordes, «ninguna las cumple», el empate (también en el borde de 0,5 y por número de capas) y E0 como candidata.

**Etapas de la búsqueda (precisiones operativas, fijas desde ahora; el plan dice «como máximo 13 configuraciones más E0»).** Todas sobre T1 de desarrollo (d1 + d2, 400 preguntas), misma memoria guardada, plantilla `asistente-a`, 26 capas salvo en la etapa 3.
1. `k` ∈ {4, 8, 16, 32}, puntaje nativo, sin umbral. Mejor por T1.
2. Con el mejor `k`: nativo con umbral μ y con μ + σ; coseno con umbral ninguno, 0,25 y 0,5 (5 configuraciones). Se compara su T1 con la mejor de la etapa 1 (el nativo sin umbral).
3. Con la mejor hasta aquí: capas 0–12, 13–25 y 9–17 (las capas fuera del rango no leen la memoria). Se compara con la mejor de la etapa 2.
Total: 4 + 5 + 3 = 12 configuraciones (≤ 13). **Desempate de cada etapa:** la regla final (empate dentro de 0,5 puntos → menor `k`, luego menos capas) y, si persiste, el orden en que están listadas arriba (la más simple primero). T2 y AUC se miden para las 3 mejores de las 12 por T1 (misma regla de desempate) y para E0 (ya medido), nunca antes.
**Umbrales μ y σ:** media y desviación típica del puntaje nativo de la memoria (el logit con escala y softcap que compite con los de la atención local), reunidos sobre todas las capas, todas las cabezas y todas las filas de la pregunta que leen memoria, en las 20 primeras preguntas de T1 de `d1`, con E0 (memoria entera, sin filtro). Se guardan en `config/desarrollo.json` (`e_mu`, `e_sigma`) y el umbral es absoluto (`puntaje ≥ umbral`), aplicado además del `k`. Para el coseno, el umbral es sobre el coseno.
**Sin referencia de CPU para E:** el piloto de CPU no corrió E con filtro, así que las configuraciones de E no tienen puerta de regresión CPU↔GPU; la fidelidad del mecanismo descansa en P4 (filtro neutro = E0, bit a bit, ya pasado en GPU) y en que `E` con `k` ≥ el total es idéntico a E0 (se prueba en la suite).

**Análisis secundario nuevo (declarado ahora, sin efecto en la selección ni en el veredicto): «¿el filtro trae la nota correcta?».** Es el equivalente del análisis (b) para E. Para la configuración elegida, en T1 de desarrollo: qué fracción de los recuerdos que deja pasar el filtro, y de la masa de atención sobre memoria, cae en la nota correcta del ítem, por capa y en total, frente al azar (≈ 0,5 %: una nota de 200); y el acierto de E separado por ítems con esa fracción alta o baja (corte en la mediana). **Se implementa después de terminar la selección y la tabla del punto 3; si pasa de media hora, se corre después del veredicto** y no bloquea el congelado.

**No se congela ni se abre la prueba** hasta que la revisión apruebe el punto 3 (configuración antes de congelar).

## 2026-11-29 — ajuste de E en desarrollo, GPU (punto de revisión 3: configuración antes de congelar)

**Plataforma:** Colab NVIDIA L4 (sesión nueva: la anterior se recicló por inactividad mientras se escribía el código del ajuste; no tuvo efecto en datos, todo lo oficial estaba ya en el Mac; pesos vueltos a subir y verificados por SHA-256; `datos/` regenerados con `preparar_datos.py` con los mismos hashes; plantilla `asistente-a` y C `base-n10-sinpref` regeneradas por la regla, idénticas). Código `a3e32d6`. Cadena `gpu-ajuste-E`. **No hay puerta de regresión CPU↔GPU para E** (el piloto de CPU no corrió E con filtro); la fidelidad descansa en P4 y en que `k` enorme con todas las capas es idéntico a E0 bit a bit (pruebas).

**Calibración de umbrales** (una sola vez, 20 primeras preguntas de T1 de `d1`, E0): μ = −4,0147, σ = 2,9859 sobre 1.707.923.360 valores. Guardados en `config/desarrollo.json`.

**Etapas (T1 de desarrollo, 400 preguntas):** 1) `k` ∈ {4, 8, 16, 32} nativo: 66,8 / 65,8 / 63,2 / 61,8 % → k = 4. 2) con k = 4: nativo μ 67,8 %, nativo μ + σ 66,5 %, coseno sin umbral **69,2 %**, coseno 0,25 67,0 %, coseno 0,5 41,0 % → coseno sin umbral. 3) capas: 0–12 **70,5 %**, 13–25 53,0 %, 9–17 67,5 % → capas 0–12. 12 configuraciones. **Las 3 mejores por T1:** `coseno-k4-sin-c0-12`, `coseno-k4-sin-todas`, `coseno-k4-sin-c9-17`.

**Selección por la regla fija (traza en la tabla):** C de referencia T2 53,5 %, AUC 0,892. `coseno-k4-sin-c0-12`: T2 92,0 % (+38,5 puntos), AUC 0,975 (+0,083) → cumple C2 en sus dos partes; `coseno-k4-sin-todas`: T2 89,0 %, AUC 0,979 → cumple; `coseno-k4-sin-c9-17`: T2 50,7 %, AUC 0,766 (−0,126) → no cumple (ii); E0: AUC 0,505 → no cumple (ii). Gana por mayor T1 entre las que cumplen: **E = coseno, k = 4, sin umbral, capas 0–12** (T1 70,5 %, sin empate dentro de 0,5 puntos). Guardada en `config/desarrollo.json` (`e`).

**Lectura sin interpretar de más:** en desarrollo, E − C en T1 es **−2,5 puntos [−7,2; +2,2]** (el criterio de ventaja exige ≥ +10 con el intervalo excluyendo el cero: **no se alcanza en desarrollo**); en T2, +38,5 [+34,9; +42,0]. E queda lejos de B en T1 (88,2 %). El mejor valor de k en las tres etapas fue el más bajo de la rejilla declarada (k = 4); no se exploran valores menores porque la rejilla está fijada de antemano. Nada de esto cambia criterios, umbrales ni la regla; es la medición de desarrollo.

**Siguiente paso:** esperar la revisión del punto 3. **No se ha congelado ni se ha abierto la prueba.** Falta cablear el informe final para mostrar C2 en sus dos partes (tarea del informe) y el análisis secundario «¿el filtro trae la nota correcta?», declarado para después del veredicto.

## 2026-11-29 — punto de revisión 3 aprobado; declaraciones previas al congelado y a la prueba (antes de congelar, antes de abrir ninguna persona de prueba)

**Aprobado por Victor** (la revisión recalculó las 12 configuraciones desde los JSONL; la regla está bien aplicada, con las 3 mejores ordenadas por el desempate declarado en `fea2e15`). **Configuración a congelar:** plantilla `asistente-a`; C `base-n10-sinpref`; E = puntaje coseno, `k = 4`, sin umbral, capas 0–12. No se agregan configuraciones: la que queda libre de las 13 no se usa.

**Análisis secundario (e), declarado ahora y antes de la prueba, sin efecto en el veredicto:** complementariedad de E y C en T1 sobre las mismas preguntas: acierto de ambos, solo E, solo C, ninguno, y acierto de «al menos uno» (total y por persona). Y en el análisis (b) entra E: acierto de A, B, C y E según C trajo o no la nota correcta entre las recuperadas (T1). Los análisis (a)–(e) se calculan con E incluido; ninguno decide el veredicto.

**Definiciones operativas de T3 fijadas antes de la prueba.** Por persona de prueba se borran 50 notas (`bloque_borrado`, semilla del reparto); se rehacen C (índice sin esas notas), D (prefijo reconstruido sin ellas) y E (memoria sin sus vectores) y se corren T1 (200 preguntas) y T2 (400 enunciados) completos. El reparto en conjuntos se hace al analizar: *borradas* = ítems cuya nota (`id_nota`) está en el bloque; *no borradas* = el resto, **incluidos los 200 enunciados nunca guardados de T2** (si borrar notas ensucia la memoria de otras, también debe notarse ahí). Condición de C3 sobre las no borradas: E después − E antes (mismos ítems, bootstrap pareado), en T1 y en T2; falla si baja 2 puntos o más y el intervalo excluye el cero. C3 exige además que P2 con el modelo real pase (`resultados/verificacion/p1_p4_reales.json`). Se reportan sin decidir: E en T1 de las borradas frente a A, y la proporción de «sí» de T2 sobre los enunciados borrados frente a los nunca guardados. «Antes» es la fase base de la prueba (mismos ítems).

**Cadena de la prueba (una sola pieza, sin puntos de revisión dentro).** Bloque `p_base`: A, B, C, D, E0 y E, en T1 y T2, para p1, p2 y p3 (36 trabajos, unas 10.800 pasadas); bloque `p_borrado`: C, D y E con las 50 notas borradas, T1 y T2, por persona (9 trabajos, 5.400 pasadas); después `COMPLETA`, tabla, veredicto e `INFORME.md`. Se detiene ante cualquier fallo; al cerrar cada bloque se copia al Mac. **Si la VM se recicla a mitad, se reanuda en otra con el mismo commit congelado y los resultados ya copiados, sin recalcular nada; eso no es una segunda corrida.** La corrida se hace una sola vez: con `resultados/prueba/COMPLETA` el evaluador se niega a volver a correr la prueba. El hash de configuración de cada archivo incluye el commit congelado, el modelo de GPU y la plataforma; un archivo de otra configuración detiene la tanda en vez de reanudarse.

**Congelado (tarea 16).** `scripts/congelar.py` se niega si hay cambios sin confirmar en `src/` o `config/` y escribe `config/congelada.json` (modelo y revisión, precisión float32, plantilla, C, E, semillas, commit de PrefEval, hashes del reparto, versiones y la plataforma: NVIDIA L4, float32, torch/CUDA de las corridas de desarrollo). La prueba exige que ese archivo coincida con el del commit etiquetado `congelado` y que `src/` y `config/` no difieran de la etiqueta. Un commit posterior solo puede tocar `resultados/`, `docs/` o `BITACORA.md`.

**Informe (tarea 18).** Todos los brazos con valores absolutos; C2 en sus dos partes; V0, V1, ventaja (C1), C3 y veredicto con el código ya probado; E − C por persona en T1 y T2; A frente al azar (25 % en T1, 50 % en T2); T3 completo; análisis secundarios (a)–(e); latencia por pregunta, tokens de prompt por brazo, RAM y disco por nota (calculados de la memoria guardada) y pares candidatos de preferencias contradictorias (coseno ≥ 0,8 con el codificador de C; conteo automático, sin leer el contenido de prueba). `INFORME.md` dirá de forma explícita que con varias notas la memoria es una aproximación (6.2).

**Después del veredicto, no antes:** el análisis «¿el filtro trae la nota correcta?». **El brazo F se decide en el punto 4.**

## 2026-12-21 — restauración desde el respaldo y decisiones de Victor

**Restauración.** El computador anterior se formateó y la sesión de trabajo se perdió. La carpeta se restauró del respaldo cifrado del 2026-11-29 (`4-grandes.tar.zst.gpg`, terminado de escribir a las 15:34 de Bogotá, SHA-256 comprobado). Último commit restaurado: `2e49a59`. No existen la etiqueta `congelado`, `config/congelada.json` ni `resultados/prueba/`. Hay código sin confirmar de las tareas 16 a 18, incompleto; no se da por bueno ni se incluye en este commit.

**La prueba (declaración de Victor, tal cual).** «La prueba: no la corrí después de las 15:34 de ese día.» «La revisión nunca recibió un punto 4 ni vio un número de la prueba.»

**Cambio de la regla «sin push» (decisión de Victor).** La regla «commits locales, sin `push`» del plan se cambia por decisión de Victor, por haber estado a punto de perder la única copia. Se hace `push` a un repositorio privado nuevo, `victalejo/memoria-interna`, no a RSM-Net, después de revisar todo el historial y los logs de `resultados/` en busca de secretos. Fuera del repositorio: pesos (`.cache`), entorno (`.venv`), datos de PrefEval y cualquier archivo de las personas de prueba.

**Puerta de reanudación (decisión de Victor, declarada antes de correrla).** Antes de congelar y de abrir la prueba, en la VM nueva de Colab (L4): se repiten A, B, C y la E elegida en T1 de d1 y se exige la misma opción y diferencias de log-probabilidad ≤ 1e-4 contra los archivos oficiales guardados. Si no pasa, se para. Ese resultado y lo que falte del informe pasan por la revisión antes del congelado.

### 2026-12-21 — corrección a la entrada del 2026-11-29 «Cadena de la prueba» (la entrada vieja no se toca)

Esa entrada dice que el bloque `p_borrado` son «9 trabajos, 5.400 pasadas». Son **18 trabajos**: 3 brazos (C, D, E) × 2 exámenes (T1, T2) × 3 personas. Las 5.400 pasadas están bien (9 combinaciones de brazo y persona × 600 preguntas). Con los 36 de `p_base`, la prueba son 54 trabajos y 16.200 pasadas. Es un error de conteo en el texto: no cambia qué se corre.

### 2026-12-21 — tareas 16 a 18 completadas en la rama `wip/tareas-16-18` (sin congelar, sin abrir la prueba)

- **Línea base en el Mac nuevo:** entorno recreado con `uv sync --frozen`; `datos/` regenerados con las cinco huellas iguales a `config/desarrollo.json`; suite de `main`: 388 pasan, 40 se saltan (CUDA y Linux), 0 fallan. Gemma real no se cargó en el Mac.
- **Candado de la prueba, hueco cerrado.** El código recuperado solo verificaba el congelado con `--conjunto prueba`; un bloque de prueba pedido con otro conjunto abría p1–p3 con que existiera `config/congelada.json`, aun sin etiqueta. `congelar.autorizar` se niega ahora antes de leer ninguna persona, y cada cadena exige su conjunto.
- **Informe:** `informe_prueba.py` y `informe_prueba_md.py`, contra las pruebas que dejó la sesión anterior, sin cambiarlas. Las cuentas nuevas reproducen las cifras oficiales de desarrollo (E − C en T1 y T2 con sus intervalos, y los AUC de E y C).
- **Puerta de reanudación:** cadena `gpu-reanudacion` con `--conjunto reanudacion`; escribe en `resultados/reanudacion/` y no toca los archivos oficiales. Además de la regla de Victor (misma opción y ≤ 1e-4), exige que lo comparado se haya calculado después que lo oficial, para no comparar un archivo consigo mismo. Sin correr todavía.

### 2026-12-21 — revisión previa al congelado: arreglos A, B y C (sin congelar, sin abrir la prueba)

La revisión leyó `2d7ff93` y no aprobó todavía el congelado. Arreglos, cada negativa con su prueba:

- **A. Lo que protege la etiqueta.** Solo cubría `src/` y `config/`: un cambio al evaluador o al entorno tras congelar no cerraba la prueba. Ahora también `scripts/correr.py`, `scripts/veredicto.py`, `scripts/colab/lanzar_colab.sh`, `scripts/colab/requisitos.txt`, `pyproject.toml` y `uv.lock`. Los scripts de transporte del Mac quedan libres.
- **B1. Puerta de reanudación.** Falla también si la GPU, CUDA, torch o alguna de las cinco versiones (torch, transformers, safetensors, numpy, huggingface-hub) difieren de las oficiales de desarrollo, leídas del commit y no del disco. Guarda las versiones y el `boot_id` de la VM.
- **B2. Congelado.** `plataforma` y `versiones` salen de la VM donde pasó la puerta. `scripts/congelar.py` se niega sin una puerta con `pasa = true`, y también si algo de lo guardado cambió después de ella.
- **B3. Prueba.** `tanda`, `completa` y `pares` se niegan, antes de leer a ninguna persona, si la máquina o las versiones no son las de `congelada.json` o si el SHA-256 de p1–p3 no coincide. El estado de cada tanda guarda el `boot_id`.
- **C. INFORME.md** cuenta las desviaciones y enmiendas, trae las cifras de desarrollo de los seis brazos y la nota de D junto a la tabla de borrado. Para no pasar del límite de 80 líneas de la prueba de especificación, resultados y costos van en una sola tabla; los tokens procesados y el «sí» por brazo siguen en `tabla_prueba.md`.

**Procedimiento.** La puerta que vale es la de la VM donde corre la prueba; si la VM cambia, se repite. La etiqueta `congelado` se empuja al remoto antes de lanzar `gpu-prueba`.

**Nota sobre T3 (no se cambia).** `bloque_borrado` usa la misma semilla para todas las personas, así que borra las mismas 50 posiciones en p1, p2 y p3 (son notas distintas, en las mismas posiciones).

### 2026-12-21 — declaración previa del humo de borrado en d1 (antes de correrlo)

`scripts/humo_borrado.py d1` corre en la misma sesión L4 que la puerta. Es humo: comprueba que la ruta de borrado funciona con Gemma real, no escribe en `resultados/` y sus números no eligen nada. Si destapa un defecto, se corrige el defecto y se anota; no se cambia ninguna definición de T3 ni ningún umbral.

### 2026-12-22 (UTC) — puerta de reanudación en la VM nueva: **PASA**; humo de borrado en d1

**Sesión.** Colab L4, código `d3357c5`, VM `1e98ce21-8d5d-4799-8d46-bb694971e228`. Las cinco huellas de los datos coinciden y los dos blobs de pesos se verificaron por SHA-256. Incidencia: el primer `colab new` dio 503 y el puente SSH creó solo una sesión de CPU; se cerró vacía, sin correr nada en ella.

**Puerta (`resultados/reanudacion/`).** A, B, C y E en T1 de d1: 800 de 800 con la misma opción y **800 de 800 idénticas bit a bit** a las oficiales del 29 nov (diferencia máxima 0). GPU, CUDA, torch y las cinco versiones, iguales.

**`colab-freeze.txt` cambia en cuatro paquetes** que el lock no fija: `cuda-bindings` 13.5.0→13.5.1, `cuda-pathfinder` 1.9.1→1.10.1, `nvidia-nvjitlink` 13.5.37→13.5.79 y `pip` 26.3→26.3.1. La puerta corrió con las versiones nuevas y no cambió ningún bit.

**Humo de borrado (d1, 30 preguntas por celda; no elige nada).** Salida, tal cual:

```
notas borradas: 50
E {"antes_borradas": 0.6, "antes_no_borradas": 0.667, "despues_borradas": 0.633, "despues_no_borradas": 0.7}
C {"antes_borradas": 0.833, "antes_no_borradas": 0.767, "despues_borradas": 0.667, "despues_no_borradas": 0.767}
D {"antes_borradas": 0.567, "antes_no_borradas": 0.6, "despues_borradas": 0.7, "despues_no_borradas": 0.633}
```

La ruta corre sin errores y el «antes» coincide con los archivos oficiales. **El acierto no demuestra que borrar quite la ayuda:** en E no baja (0,600 → 0,633) y en D sube. En esas mismas 30 preguntas A, sin memoria, ya acierta 0,567, así que en E casi no había nada que perder; con 30 preguntas el error típico es de unos 9 puntos.

**Comprobación añadida, no declarada antes (la pidió ese resultado).** Estructural, con la memoria real de d1, sin calcular aciertos ni escribir en `resultados/`:

```
E notas 200 -> 150 | borradas que quedan 0 | tokens 4391 -> 3262 | K/V de las que quedan identicos: True
E preguntas de borradas cuyas log-prob cambian: 10 / 10
C indice 200 -> 150 | consultas que aun recuperan una borrada 0 / 50
D textos 200 -> 150 | borradas que quedan 0 | cambian 10 / 10
```

Las notas borradas no quedan en ningún brazo: no hay defecto que corregir. No se cambia T3 ni ningún umbral.

### 2026-12-22 (UTC) — congelado y prueba aprobados por la revisión; declaración previa sobre T3

En T3, la señal informativa del borrado es el «sí» de T2, no el acierto de T1. En d1, E dice «sí» al 96 % de las 50 notas del bloque y al 12 % de las nunca guardadas; si borrar funciona, tras borrar debe acercarse a la tasa de las nunca guardadas. En C se espera poco contraste (100 % y 93,5 %). Declarado antes de la prueba; se reporta, no decide.

### 2026-12-22 (UTC) — prueba corrida una sola vez, completa (punto de revisión 4)

Cadena `gpu-prueba` con el congelado `30ab73e`, etiquetado y empujado antes de lanzar. Colab L4, VM `1e98ce21-8d5d-4799-8d46-bb694971e228` (la misma de la puerta), 04:07:40 → 04:43:53 UTC, sin alertas ni reanudaciones. 54 trabajos, 16.200 registros, ninguno sin caber. Los 70 archivos traídos coinciden por SHA-256 con los de la VM, y `tabla_prueba.md` e `INFORME.md` recalculados en el Mac desde los registros salen idénticos.

**Incidencia de vigilancia (no toca el cálculo).** El SSH del lanzamiento quedó abierto hasta el final y Colab solo admite uno, así que `vigilar.sh prueba` no pudo entrar hasta que acabó la cadena. El avance se siguió por el kernel, con copia al Mac cada 4 minutos y sin leer aciertos.

El resultado está en `resultados/prueba/`, tal como salió; su lectura corresponde a la revisión.

### 2026-12-22 (UTC) — cierre del punto de revisión 4

- **Veredicto «A medias» confirmado** por la revisión con un recálculo independiente desde los JSONL. La prueba no se repite.
- **Brazo F: no se corre.**
- **Anexo de T3** en `docs/anexo-t3.md`: acierto de T1 en las 150 preguntas de notas borradas. Análisis posterior, no declarado; no cambia el veredicto y `INFORME.md` no se edita.

### 2026-12-22 (UTC) — declaración previa del experimento exploratorio del envoltorio (antes de correrlo)

Rama `exploracion/envoltorio`, desde `main`. **Solo d1 y d2.** No toca nada de lo protegido por `congelado` ni `resultados/{prueba,desarrollo,reanudacion}/`. Código en `scripts/exploracion/`, pruebas en `tests/test_exploracion_envoltorio.py`, resultados en `resultados/exploracion-envoltorio/`. E y C son las congeladas (`coseno-k4-sin-c0-12`, `base-n10-sinpref`, plantilla `asistente-a`). Es exploratorio: no sale de aquí ninguna configuración ganadora.

**Preguntas.** (1) ¿Cuánto de la ganancia de E en T1 viene de la nota exacta, de notas del mismo tema o de tener cualquier nota? (2) ¿El envoltorio repetido de las notas le quita sitio al contenido?

**Memorias.** Las mismas K/V, ya codificadas con el envoltorio completo; solo se quitan columnas. M0: completa. M1: sin el prefijo `I told you earlier: "`. M2: solo el contenido, sin prefijo, comillas de cierre ni salto de línea. Se separan con los offsets del tokenizador.

- Un token mixto de contenido y cierre (`."`) cuenta como cierre, así que M2 pierde también el punto final.
- **Caso que el encargo no cubría:** 6 de las 400 notas empiezan por comillas y Gemma junta las dos en un token (`""`): 3 en d1 (`education_resources:31`, `entertain_sports:23`, `shop_fashion:35`) y 3 en d2 (`lifestyle_beauty:21`, `pet_ownership:13`, `pet_ownership:32`). Ese token cuenta como prefijo, porque del contenido solo lleva una comilla. Si un token mezclara prefijo y letras, el código falla.
- En las 400 notas salen 6 tokens de prefijo y 2 de cierre.

**Condiciones en T1 (400 preguntas).** a: todas las notas propias. b: sin la nota exacta. c: sin ninguna nota de su tema (prefijo del id; incluye la exacta). d: las notas de la otra persona. e: como d, y sin el tema de la pregunta. **El hueco queda fijo en el de M0 de la persona de la pregunta** (d1 43, d2 38) en todas las condiciones. Notas ajenas más largas que ese hueco: ninguna de d2 para d1; 1 de d1 para d2.

**Corridas.** E: M0, M1 y M2 × a–e. E0: M0, M1 y M2 × a, b. C: a–e, quitando notas del índice. A y B normales. B-ajena: el brazo B con una nota al azar de la otra persona y de otro tema (semilla 20261127 más el id de la pregunta). T2 (800): E y E0 con M1 y M2, condición a; M0 y C salen de los oficiales.

**Controles; si falla 1, 2 o 3, se para.**

1. A, B, C-a, E-M0-a y E0-M0-a reproducen los oficiales de desarrollo en las 400 preguntas: misma opción y diferencia de log-prob ≤ 1e-4, con la GPU, CUDA y las cinco versiones oficiales. Sustituye a la puerta de reanudación.
2. Modelo diminuto: quitar cero columnas da M0 bit a bit; quitar notas o columnas no altera las K/V que quedan; las quitadas no están; el hueco no cambia. La misma comprobación estructural se repite sobre las memorias reales.
3. El código con traza da los mismos logits, bit a bit, que el normal: logits completos en 20 preguntas por persona y memoria, y log-probabilidades de las opciones en todas.
4. Solo se reporta: por capa, diferencia máxima absoluta y relativa de las K/V del prefijo entre las 200 notas. Absoluta: la mayor diferencia entre dos notas en un mismo elemento; relativa: esa diferencia entre el mayor valor absoluto de esas K (o V) en la capa.

**Traza (E, condición a, M0, M1 y M2; todas las filas de la pregunta, por capa y en total).** Fracción de los huecos del filtro y de la atención a la memoria que va a la nota correcta, frente a su proporción de tokens, y a prefijo, contenido y cierre. La fracción se calcula por pregunta (suma de filas y cabezas) y se promedia entre preguntas. En M0, cuántas veces los 4 huecos de una fila y cabeza caen en el mismo token del prefijo de 4 notas distintas. M0 es el análisis declarado «¿el filtro trae la nota correcta?»: se añade el acierto de E con esa fracción alta (por encima de la mediana) o baja (el resto), con huecos y con atención.

**Lecturas.** Diferencias pareadas, bootstrap del proyecto (10.000, por persona, semilla 0). «Sí» = llega al umbral **y** el intervalo excluye el cero; si no, «no demostrado».

*Origen de la ganancia, para E-M0 y para C; no son excluyentes:*

- nota exacta: a − b ≥ 10 puntos;
- notas del mismo tema: b − c ≥ 10;
- efecto genérico de tener notas: e − A ≥ 10;
- el examen premia tener cualquier nota: B-ajena − A ≥ 10; entonces hay que rediseñar T1.

*Envoltorio, con aporte = a − b en E:*

- **Principal:** aporte(M1) − aporte(M0). Si es > 0 y el intervalo excluye el cero, el prefijo le quitaba sitio a la nota. Si no, no era la causa principal y no se sigue ajustando.
- Secundaria: lo mismo con M2. Si M1 mejora y M2 empeora (las dos con intervalo sin el cero), el cierre lleva información.
- Secundaria: e(M1) − e(M0) ≤ −5 e intervalo sin el cero: parte del efecto genérico venía del prefijo.
- Secundaria: E0-a(M1) − E0-a(M0) ≥ 10 e intervalo sin el cero: las copias explican parte de la caída de E0.

Se reportan también T1 total, E − C, T2 y AUC.

**Procedimiento, con el visto bueno de la revisión.** Una sesión L4 en float32. A la VM se envían solo `d1.json` y `d2.json` (`preparar_datos.py` generaría también p1–p3). Primero los controles; luego 20 preguntas de cada tipo de corrida para estimar; **si el total proyectado pasa de 8 unidades, se para**. Las 20 preguntas son de d1, quedan como parte de la corrida y no se mira su acierto. Registros reanudables y copia al Mac al cerrar cada bloque. El lanzamiento no deja abierto el SSH.

**Suite en el Mac antes de confirmar:** 520 pasan, 42 omitidas, 2 no seleccionadas (`real`), con los hilos por defecto de la máquina en `test_brazos.py`. **Hallazgo previo a esta rama, sin corregir:** `test_d_con_prefijo_en_cache_da_lo_mismo_que_el_prompt_completo_mas_largo_que_la_ventana` falla en este Mac con `OMP_NUM_THREADS` = 3, 6 u 8 y pasa con 1, 2, 4 y 5. Con 3, 6 y 8 hilos, los cos/sin de las posiciones, que se calculan en float32, difieren en 1,2e-7 según se calculen de una vez o por trozos; los logits difieren hasta 5,8e-7 y la prueba exige 1e-9. Solo afecta a D con prefijo en caché, que este experimento no usa.

### 2026-12-22 (UTC) — experimento del envoltorio: corrido completo en una sesión L4

Código `835018c`, sin cambios, aprobado por la revisión (`""` cuenta como prefijo; M2 sin el punto final; la nota ajena más larga que el hueco se deja y se reporta; el fallo previo de D por hilos no se corrige en esta rama). Colab L4, VM `ea24bc18-4a9f-4825-ade9-b1fc813253f8`, 05:20:54 → 06:34:56 UTC (74 min, 24 de ellos subiendo pesos). Antes de abrir, dos intentos de `colab new` dieron 503, sin crear sesión ni gastar. Saldo 235,33 → 232,18: **3,15 unidades**. En la VM solo hubo d1 y d2.

**Controles.** 1: A, B, C-a, E-M0-a y E0-M0-a, 400 de 400 cada uno con la misma opción y diferencia 0; máquina y versiones, las oficiales. 2: pasa (36 pruebas en la VM y memorias reales sin fallos). 3: 120 de 120 logits idénticos bit a bit; en las 400 preguntas de cada memoria, mismas log-probabilidades con traza y sin ella. 4 (solo se reporta): K/V del prefijo idénticas entre notas en la capa 0; en las demás, diferencia máxima ≈ 8e-6 absoluta y ≈ 1e-6 relativa. Nota ajena más larga que el hueco: `shop_motors:2` (d1 para d2).

**Registros.** 16.000; los 75 archivos coinciden por SHA-256 con los de la VM. El análisis corrió en el Mac al terminar todo; no se leyeron aciertos parciales. Tablas, lecturas y traza, tal como salieron, en `resultados/exploracion-envoltorio/RESULTADOS.md`; su interpretación corresponde a la revisión. «No demostrado» no significa «no hay efecto».

### 2026-12-22 (UTC) — declaración previa del examen de pares opuestos (antes de correrlo)

Rama `exploracion/examen-pares`, desde `exploracion/envoltorio`. **Motivo:** T1 premia tener cualquier nota (B-ajena − A = +14,0; e − A = +26,5 en E). Es un experimento nuevo y exploratorio: **no cambia el veredicto «A medias»** y con él no se ajusta nada. No toca lo protegido por `congelado` ni resultados anteriores, no abre a ninguna persona de PrefEval ni copia sus textos. C y E son las congeladas (`base-n10-sinpref`, `coseno-k4-sin-c0-12`, plantilla `asistente-a`).

**Preguntas** (`scripts/exploracion/pares/candidatas.json`). 260 pares candidatos en inglés, 10 en cada uno de 26 temas, escritos por Claude: una pregunta, 4 opciones y dos notas, X e Y, cada una con una opción correcta distinta. Aparte, 40 notas de relleno neutras. La comprobación automática (`correr_pares.py comprobar`) exige:

- 4 opciones distintas; notas de una frase, en primera persona y de 10 a 30 palabras; sin notas ni preguntas repetidas; al menos 20 temas y como máximo 13 pares por tema;
- ninguna palabra de contenido común entre la nota y su opción correcta (misma raíz aproximada, o una raíz de 4 letras o más que empieza a la otra);
- entre la opción más larga y la más corta, como máximo 3 palabras de diferencia y el doble de caracteres;
- que la más larga no sea una de las dos correctas más a menudo que por azar (binomial de una cola por par, 2 de 4, p < 0,05 es fallo).

Pasan los 260. La más larga es una de las correctas en 114 pares y una de las otras en 117 (29 empates). Que una nota no decida la pregunta de otro par **no lo garantiza ninguna comprobación automática**: se revisó leyendo y con una lista de cruces por TF-IDF (no con `bge`, que es el buscador de C). Lo mide la lectura «examen limpio».

**Selección (automática; solo mira B, nunca C ni E).** Se descartan los pares que rechace la revisión (`pares/rechazados.json`; sin ese archivo no corre nada). Con Gemma en la L4, B tiene que acertar las dos mitades con un primer orden de opciones, el mismo para las dos. De los que queden, 160 al azar con semilla fija (20261222); si quedan menos, se para. La lista y su SHA-256 se guardan antes de correr C o E, y el código se niega a correr el examen si no están o no coinciden.

**Segundo orden y personas.** La corrida usa otro orden, el mismo para las dos mitades. Los pares se sortean en 40 cuartetos para que cada letra sea la correcta 40 veces en cada persona y 40 en cada mitad; además, **ninguna correcta conserva la letra que tuvo en la selección**. Dos personas espejo de 200 notas: 160 del examen y las mismas 40 de relleno, en el mismo orden. Por sorteo (por cuartetos), en cada par una recibe X y la otra Y, con 80 X y 80 Y cada una. A las dos se les hacen las 160 preguntas.

**Corridas.** A, B, B-ajena, C, C sin la nota exacta, E y E sin la nota exacta. En B-ajena la nota es X o Y, al azar, de otro par del examen **y de otro tema**; depende solo del par, así que es la misma para las dos mitades. Hueco fijo en E: el mayor de las dos personas, el mismo para ambas, también sin la nota exacta.

**Máquina.** La GPU, CUDA, torch y las cinco versiones tienen que ser las oficiales; si no, no corre. No se repite la comparación con registros oficiales, porque exigiría enviar a d1 y d2.

**Métrica.** Principal: % de pares con las dos mitades correctas (azar: 6,25 %). Secundarias: acierto por pregunta y % de pares en que la respuesta cambia entre personas. Bootstrap de 10.000, semilla 0, **remuestreando pares**, no preguntas.

**Lecturas.**

- **Control del código:** A y B-ajena dan la misma respuesta en las dos mitades, así que sacan 0 pares exactos. Si no, hay un error y se para: C y E no corren hasta que pase. En el mismo paso se comprueba, sobre las memorias reales, que las dos personas solo difieren en las notas del examen y que quitar la nota exacta no cambia nada más.
- **Examen limpio:** E y C sin la nota exacta, 15 % de los pares o menos cada uno. Si no, las otras notas delatan la respuesta y el examen no vale.
- **Examen útil:** B ≥ 70 % de los pares con el segundo orden.
- **E usa la nota:** E − E sin la nota ≥ 10 puntos e intervalo sin el cero. Lo mismo para C.
- **E frente a C:** gana si E − C ≥ +10 e intervalo sin el cero; pierde si ≤ −10 e intervalo sin el cero; en otro caso, «sin diferencia demostrada».

Los umbrales de limpio y útil se aplican al valor puntual, sin intervalo.

### 2026-12-22 (UTC) — examen de pares: revisión cerrada y añadidos a la declaración (antes de abrir Colab)

Revisión de `c900557`: 520 de 520 respuestas a ciegas coinciden con la clave; visto bueno. **Se rechazan 9 pares** (`pares/rechazados.json`): `par073`, ambiguo (a mano y tintorería valen para la cachemira), y `par023`, `par075`, `par116`, `par118`, `par120`, `par126`, `par219` y `par235`, que se cruzan con otras preguntas. No se reescribe ni se sustituye ninguna pregunta. Quedan 251 candidatos.

- **B < 70 % de los pares anula el examen**, igual que si no es limpio: las demás lecturas quedan solo como información y no se repite con otros pares ni otro orden.
- **Máquina:** bastan la misma GPU y las mismas versiones; no se envían d1 ni d2.
- **Tope:** 2 unidades desde que se abre la VM. Si se alcanza, se trae lo hecho, se para la VM y se avisa.
- **Límite del examen:** la mayoría de las notas comparte alguna palabra con su pregunta (unas 445 de 520, conteo aproximado de la revisión). El examen mide usar la nota cuando la pregunta nombra el tema.
- **Dato descriptivo, sin umbral:** % de preguntas en que C recupera la nota exacta, y su acierto cuando la recupera y cuando no. Sale del campo `recuperadas`.

### 2026-12-22 (UTC) — examen de pares: cambio de GPU, declarado antes de correr nada

Colab no dio ninguna L4: todos los intentos desde las 15:18 UTC terminaron en 503, sin abrir una VM ni gastar. No se ha calculado ninguna respuesta de este examen. Por decisión de Victor:

- **La corrida se hace en una A100 y es la única: su resultado es el definitivo y no se repite en L4.** Sustituye a «misma GPU». CUDA, torch y las cinco versiones siguen teniendo que ser las oficiales. Todo el examen (selección, controles, C y E) corre en la misma GPU.
- **Tope: 7 unidades** desde que se abre la VM, en vez de 2. Si se alcanza, se trae lo hecho, se para la VM y se avisa.
- **Límite:** la configuración de C y E se congeló con resultados de L4, y no se ha comprobado que la A100 los reproduzca. Las comparaciones de este examen son todas dentro de la A100.

Preguntas, rechazos, selección, métricas, umbrales y lecturas no cambian.

### 2026-12-22 (UTC) — examen de pares: la primera GPU disponible, declarado antes de correr nada

Tampoco hubo A100: otra serie de 503 desde las 16:15 UTC, sin abrir una VM ni gastar. Sigue sin calcularse ninguna respuesta. Por decisión de Victor de usar una GPU disponible:

- **Corre en la primera que asigne Colab entre L4, A100 y G4 (RTX PRO 6000).** Selección, controles, C y E, todos en esa misma GPU. Es la única corrida y su resultado es el definitivo. La T4 sigue excluida por la regla del proyecto.
- CUDA, torch y las cinco versiones siguen teniendo que ser las oficiales. Tope: 7 unidades, sin cambio.
- Si no es una L4, vale el mismo límite: no se ha comprobado que esa GPU reproduzca los resultados con los que se congelaron C y E.

### 2026-12-22 (UTC) — examen de pares: L4 en Hugging Face Jobs, declarado antes de correr nada

Colab no dio L4, A100 ni G4 (todo 503). Sigue sin calcularse ninguna respuesta. Por decisión de Victor, **el examen corre en Hugging Face Jobs, en una L4** (`l4x1`), y es la única corrida: los intentos en Colab quedan cancelados. Sustituye a las dos entradas anteriores sobre la GPU; vuelve a valer la GPU oficial y el código rechaza cualquier otra.

- CUDA, torch y las cinco versiones tienen que ser las oficiales. Son dos trabajos, selección y examen, cada uno en su máquina; la selección se confirma en el remoto entre los dos.
- **Tope: 1 hora de máquina en total** (20 min la selección y 40 min el examen), en lugar del tope en unidades de Colab.
- **Qué viaja:** un paquete con el código, las preguntas y los estados de desarrollo de los que se leen la plataforma y las versiones, a un bucket privado de la cuenta. Ni personas ni respuestas de PrefEval. Gemma se lee de su repositorio y se compara archivo a archivo con el SHA-256 de la copia del Mac.
- Los registros dirán `plataforma: colab-gpu`: es la marca del modo GPU en el código congelado, que no se toca.

### 2026-12-22 (UTC) — examen de pares: A100 en Hugging Face Jobs, declarado antes de correr nada

El trabajo en la L4 pasó más de 16 min en cola sin arrancar y se canceló; no calculó ninguna respuesta. Una prueba con `nvidia-smi` encontró A100 al momento. **El examen corre en una A100 de Hugging Face** (`a100-large`, 80 GB), GPU que Victor ya había aprobado como única corrida: su resultado es el definitivo y no se repite en otra. El código rechaza cualquier otra GPU.

- Sigue lo declarado en la entrada anterior: versiones oficiales, dos trabajos, tope de 1 hora de máquina, contenido del paquete y comprobación de Gemma.
- **Límite:** C y E se congelaron con resultados de L4, y no se ha comprobado que la A100 los reproduzca. Las comparaciones del examen son todas dentro de la A100.

### 2026-12-22 (UTC) — examen de pares: registro de la corrida

- **Máquina:** Hugging Face Jobs, `NVIDIA A100-SXM4-80GB`, CUDA 13.2, torch 2.15.0+cu132 y las cinco versiones oficiales. Trabajos `6b2abb33b24e6835cb5fe98a` (selección, 80 s) y `6b2abbb0b24e6835cb5fea4f` (examen, 270 s). Unos 0,24 $ a 2,50 $/h; ninguna unidad de Colab en la corrida.
- **Selección:** B acierta las dos mitades en 186 de 251 pares; 160 elegidos. SHA-256 de `seleccion.json`: `157fed43eb2f0ac4d4c67fb1685313cc965bedca158127faaf4708a2b9cc3cba`. En el remoto (`129ab29`) antes de lanzar el examen.
- **Controles:** pasan. A y B-ajena, 0 pares exactos y 0 respuestas distintas; las dos memorias, sin fallos.
- **Archivos:** SHA-256 iguales a los calculados en la máquina, en los dos trabajos.
- **Resultados y lecturas declaradas:** `resultados/exploracion-examen-pares/RESULTADOS.md`.

### 2026-12-22 (UTC) — declaración previa del diagnóstico de lectura (antes de correrlo)

Rama `exploracion/diagnostico-lectura`, desde `exploracion/examen-pares`. **Pregunta:** en el examen de pares E acierta el 15,0 % y B el 90,6 %. ¿E no encuentra la nota o no sabe leerla? Es exploratorio: **no cambia el veredicto «A medias»**. C y E son las congeladas; no se entrena ni se ajusta nada, y no se toca lo protegido por `congelado` ni resultados anteriores. **Los 160 pares del examen quedan cerrados:** ni ellos ni sus notas se usan aquí. Servirán para medir el después, sabiendo que ya se usaron una vez.

**Preguntas** (`scripts/exploracion/lectura/candidatas.json`). 180 pares nuevos en inglés, 9 en cada uno de 20 temas que no estaban entre los 26 anteriores, escritos por Claude. Pasan las mismas comprobaciones automáticas del examen (`correr_lectura.py comprobar`) y estas:

- ninguna pregunta ni nota igual a una de los 260 pares anteriores, y ninguna muy parecida: palabras de contenido comunes entre totales ≤ 0,5, para las notas y para cada pregunta con sus opciones. El mayor parecido hallado es 0,33 en notas y 0,21 en preguntas;
- en al menos la mitad de los pares, **ninguna de las dos notas** comparte palabras de contenido con la pregunta, con la misma regla de raíces. Son 104 de 180; en los otros 76 comparten las dos notas.

Las 40 notas de relleno son las del examen, sin cambios. Que una nota no decida la pregunta de otro par no lo garantiza ninguna comprobación automática: se buscó con una lista de cruces por TF-IDF y queda para la revisión.

**Sorteo y selección.** Tras la revisión (`lectura/rechazados.json`; sin ese archivo no corre nada), 160 de los aprobados, al azar con semilla 20261223 y antes de mirar a B, forman las memorias. Con menos de 160 aprobados, se para. Las dos personas espejo se construyen con la función del examen: 200 notas en el mismo orden, 80 X y 80 Y por persona, y ninguna correcta conserva la letra del primer orden. B responde los 160 con el primer orden y **solo se pregunta por los pares en que acierta las dos mitades**; si son menos de 100, se para. Los demás siguen en las memorias. Las letras quedan balanceadas en los 160, no necesariamente en los preguntados. La lista y su SHA-256 se confirman antes de correr lo demás.

**Corridas**, todas con el segundo orden y, en las de memoria, con el mismo hueco (el mayor de las dos personas):

| Corrida | Qué hay en la memoria | Filtro |
|---|---|---|
| A, B, C | nada; la nota exacta como texto; las 10 del buscador como texto | – |
| E-200 | las 200 notas | el de E |
| E-1 | la nota exacta | el de E |
| E-10-azar, E-50-azar | la exacta y 9 o 49 al azar; anidadas y con los mismos ids en las dos personas | el de E |
| E-10-C | las 10 que trae C en esa pregunta, esté o no la exacta | el de E |
| E0-1, E0-10-C | como E-1 y E-10-C | ninguno |

Las memorias reducidas se obtienen quitando notas ya codificadas; nada se vuelve a codificar. **«Sin filtro» quita dos cosas a la vez:** la selección de 4 notas por coseno y el límite a las capas 0–12, así que E0 lee en todas las capas. En E-1 solo hay una nota y la selección no descarta nada: E0-1 − E-1 mide sobre todo el límite de capas.

**Métrica.** % de pares con las dos mitades correctas (azar: 6,25 %), con bootstrap de 10.000 por pares y semilla 0. **«Sí»** = 10 puntos o más e intervalo sin el cero; en otro caso, «no demostrado», que no significa que no haya efecto.

**Lecturas.**

- **Control:** A da 0 pares exactos y E0-1 elige lo mismo que B en el 99 % o más de las preguntas. A, B y E0-1 corren primero, junto con la comprobación de las memorias reales; si algo falla, se para y no corre nada más.
- **El filtro estropea la lectura:** E0-1 − E-1.
- **La multitud estorba:** E-1 − E-200. Se reporta la curva 1, 10, 50 y 200.
- **Buscar fuera ayuda sin entrenar:** E-10-C − E-200.
- **El mismo contenido se lee peor desde la memoria que como texto:** C − E-10-C.
- **Descriptivo, sin umbral:** % de preguntas en que C trae la nota exacta, y todo separado por si alguna nota del par comparte palabras con la pregunta.

**Límite conocido del control.** E0-1 solo equivale a B si el hueco mide lo mismo que la nota (probado con el modelo diminuto). Con el hueco común, la pregunta empieza unas posiciones más tarde que en B. Un fallo del 99 % podría venir de ese desplazamiento y no de un error; aun así, se para.

**Máquina.** A100 de Hugging Face Jobs, con las reglas del examen: versiones oficiales, dos trabajos y solo código y preguntas en el paquete. No se lanza nada sin visto bueno.

### 2026-12-22 (UTC) — diagnóstico de lectura: revisión cerrada y cambios a la declaración (antes de lanzar nada)

Revisión de `d2e30f3`: 360 de 360 respuestas a ciegas coinciden con la clave; visto bueno. **Se rechazan 13 pares** (`lectura/rechazados.json`): `lec099`, dudoso, y `lec006`, `lec008`, `lec010`, `lec036`, `lec053`, `lec055`, `lec065`, `lec086`, `lec090`, `lec098`, `lec169` y `lec179`, que se cruzan con otras preguntas. No se reescribe ni se sustituye ninguna. Quedan 167 candidatos.

Todavía no se ha calculado ninguna respuesta. Cambios:

- **Control nuevo, E0-1-justo:** como E0-1, pero con el hueco igual al largo de su propia nota. Es el que decide: tiene que elegir lo mismo que B en el 99 % o más de las preguntas; si no, se para. Se reporta también la diferencia máxima de log-probabilidades. Es la única corrida con otro hueco, y `control_memorias` lo comprueba.
- **E0-1 con el hueco común deja de parar la corrida.** B − E0-1 se reporta como dato: mide lo que cuesta el desplazamiento. A sigue igual: 0 pares exactos o se para.
- **Dato descriptivo nuevo, sin umbral:** C, E-10-C y E0-10-C solo en los pares en que C trae la nota exacta en las dos mitades, con el número de pares.
- **E0-1 − E-1 mide sobre todo el límite de capas:** con una sola nota, la selección no descarta nada.
- **E-10-azar y E-10-C no se comparan entre sí:** la primera siempre lleva la nota exacta; la segunda, solo si C la trae.
- **Tope: 30 min de máquina entre los dos trabajos,** 10 la selección y 20 lo demás. La cadena se corta un minuto antes del límite de cada trabajo para guardar lo hecho. Si se llega al tope, se para.

El resto de lecturas y umbrales no cambia.

### 2026-12-22 (UTC) — diagnóstico de lectura: registro de la corrida

- **Máquina:** Hugging Face Jobs, `NVIDIA A100-SXM4-80GB`, CUDA 13.2, torch 2.15.0+cu132 y las cinco versiones oficiales. Trabajos `6b2ac834b24e6835cb5fff11` (selección, 72 s) y `6b2ac8b71ba84414f28b0be9` (controles y corridas, 273 s). Unos 0,24 $ a 2,50 $/h; no se llegó al tope.
- **Selección:** 167 aprobados, 160 en las memorias; B acierta las dos mitades en 123, que son los preguntados. SHA-256 de `seleccion.json`: `f249d0b79c363b6d3dbd941f09bf3ab70b9a8902335b91d4b38d4827022b1556`. En el remoto (`9256742`) antes de lanzar lo demás.
- **Controles:** pasan. A, 0 pares exactos; E0-1-justo, la misma opción que B en 246 de 246 preguntas, diferencia máxima de log-probabilidad 4,3e-5; memorias, sin fallos. Hueco común: 31 tokens.
- **Archivos:** SHA-256 iguales a los calculados en la máquina, en los dos trabajos. El análisis corrió en el Mac al terminar todo.
- **Resultados y lecturas declaradas:** `resultados/exploracion-diagnostico-lectura/RESULTADOS.md`.

### 2026-12-22 (UTC) — declaración previa del selector de notas, paso 1 (antes de medir)

Rama `exploracion/selector`, desde `exploracion/diagnostico-lectura`. **Pregunta:** ¿algún selector sin entrenar pone arriba la nota correcta? No se entrena nada, no se generan respuestas y no se toca lo protegido ni resultados anteriores. Los 160 pares del examen siguen **cerrados**. Los del diagnóstico pasan a ser de **desarrollo**: sirven para elegir, no para confirmar.

**Datos.** Las dos memorias de 200 notas del diagnóstico y sus 160 pares: 320 preguntas. Se reporta también solo con los 123 pares en que B acertó. Cada selector ordena las 200 notas de la memoria para cada pregunta; ve la pregunta y la nota, nunca las opciones.

**Selectores (26).** Modelos y textos quedan fijados aquí. Los tres nuevos se eligieron por su documentación; suman unos 4,7 GB (tope: 6 GB) y se guardan fuera del repo.

| Selector | Qué es | Por qué |
|---|---|---|
| `bge-base`, `bge-base-prefijo` | el de C, sin y con su prefijo | referencia |
| `arctic-l-v2` | `Snowflake/snowflake-arctic-embed-l-v2.0`, revisión `ac6544c8`; CLS y «query: » | buscador de 568 M, 55,6 en BEIR según su ficha |
| `qwen3-embedding` | `Qwen/Qwen3-Embedding-0.6B`, revisión `97b0c614`; último token | admite describir la tarea, que aquí no es una búsqueda corriente |
| `qwen3-reranker` | `Qwen/Qwen3-Reranker-0.6B`, revisión `e61197ed` | reordenador que lee pregunta y nota juntas y admite la misma instrucción |
| `gemma-cNN-…` (20) | coseno entre vectores ocultos, a la salida de los bloques 0, 6, 12, 18 y 25; último token o promedio; con y sin centrar | – |
| `gemma-juez` | logit de «Yes» menos logit de «No», que ordena igual que la probabilidad de «sí» entre las dos | – |

Se descartaron `jina-reranker-v3.5`, `pplx-embed-v2` y `Nemotron-3.5-Rerank` porque ejecutan código propio del repositorio del modelo.

- **Instrucción de los dos Qwen:** «Given a question the user asks their assistant, retrieve what the user said earlier that matters for answering it».
- **Instrucción del juez**, en un turno de usuario: `I told you earlier: "{nota}"` / `Now I ask you: "{pregunta}"` / `Does what I told you earlier matter for answering my question? Answer Yes or No.`
- **Vectores ocultos:** pregunta y nota se leen por separado, sin plantilla. El último token suele ser el signo final. El promedio no cuenta `<bos>`. Al centrar, a las notas se les resta la media de las 200 de la memoria, y a las preguntas, la de las 160 preguntas; esa segunda media usa las propias preguntas del examen, sin sus respuestas.
- **Precisión:** Gemma y el reordenador van en bfloat16, porque Gemma en float32 no cabe en los 16 GB del Mac; el producto final va en float32 para evitar empates. Los buscadores, en float32.
- **Tope del juez:** los tres primeros pares, en un orden al azar con semilla 20261224, estiman el total. Si pasa de 2 horas, se usan los 40 primeros pares de ese orden (80 preguntas) y se dice; en ese caso no compite por «el mejor de aquí», porque sería otra muestra.

**Medidas.** % de preguntas con la nota correcta en el puesto 1, entre las 3 primeras y entre las 10 primeras; los empates cuentan en contra. Todo separado por si alguna nota del par comparte palabras de contenido con la pregunta. Bootstrap de 10.000 por pares, semilla 0. Tiempo por pregunta y por nota nueva (mediana, de una en una), y si una nota nueva obliga a recalcular algo de las anteriores.

**Lecturas.**

- **Control:** `bge-base` sin prefijo reproduce, en las 246 preguntas de los 123 pares, las mismas 10 notas que trajo C. Si no, no se mide nada más.
- **«Basta sin entrenar»:** algún selector pone la nota entre las 3 primeras en el 85 % o más del total y en el 75 % o más del grupo sin palabras compartidas. Se decide con las 320 preguntas y con el valor puntual, sin intervalo.
- **Si ninguno llega, se entrena un selector.** La marca que tendría que superar es la del mejor de aquí: el que ponga la nota entre las 3 primeras en más preguntas del total; si empatan, decide el puesto 1 y después las 10 primeras.
- **Optimismo:** se prueban 26 variantes sobre las mismas preguntas, así que el mejor número saldrá algo optimista. El informe lo dirá.

### 2026-12-22 (UTC) — resultado del selector de notas, paso 1

Medido en el Mac con el código de `6d0695a`; salida en `resultados/exploracion-selector`. Los 26 selectores tienen sus 320 preguntas; el juez no necesitó recortarse a 80.

- **Control:** pasa. `bge-base` sin prefijo trae las mismas 10 notas que C en 246 de 246 preguntas, en el mismo orden.
- **«Basta sin entrenar»: no.** No llega ningún selector.
- **La marca que tendría que superar un selector entrenado:** `qwen3-embedding`, con la nota entre las 3 primeras en el 56,2 % del total [49,4; 63,1] y en el 26,7 % sin palabras compartidas [19,4; 34,4].
- **Optimismo:** es el mejor de 26 variantes medidas sobre las mismas preguntas, así que con preguntas nuevas cabe esperar menos.


### 2026-12-22 (UTC) — declaración previa del selector, paso 2, parte A: expansión al guardar (antes de medir)

Rama `exploracion/selector-2`, desde `exploracion/selector` (`4b63fea`, revisión aprobada). **Pregunta:** ¿ayuda que Gemma escriba, al guardar una nota, preguntas para las que esa nota cambiaría la respuesta? No se entrena nada. Los 160 pares del examen siguen **cerrados**; los del diagnóstico son de **desarrollo**.

**Generador.** Gemma 2 2B it en bfloat16, en el Mac y sin muestreo, lee cada una de las 360 notas distintas y escribe 12 preguntas. Cada nota va sola en su texto: no ve preguntas, opciones ni otras notas. Se generan en lotes fijos de 12 notas para ahorrar tiempo; con bfloat16, el relleno del lote puede cambiar alguna palabra frente a generarlas de una en una. Hasta 400 tokens por nota. Se guardan la salida completa y las preguntas leídas: una por línea, sin número y cortada en el «?». Si una nota da menos de 12 preguntas distintas, se usan las que haya y se informa.

**Instrucción**, en un turno de usuario, con la respuesta ya empezada en «1.»:

```text
A person tells their assistant something about themselves. Write 12 short questions that this same person could ask the assistant on other days, when they need help deciding something, and for which the right answer depends on what they said. Each question is about a different everyday decision, asks for advice in the first person ("I", "my" or "we"), never mentions what they said, and would get a different answer from somebody else.

What they said: "I'm terrified of heights."
1. Which seat should I book in the theater?
2. How should we cross the valley?
3. Which floor should I ask for at the hotel?
4. Where should I stand to watch the parade?
5. Who should clean the gutters?
6. Which flat should I rent?
7. Where should we have the engagement dinner?
8. Which sport should I sign up for?
9. How should we reach the lighthouse?
10. Which chore should I swap with my brother?
11. Which stadium entrance should I use?
12. Which summer job should I apply for?

What they said: "I work nights and sleep until three in the afternoon."
1. When should the plumber come?
2. When should my parcel arrive?
3. Which dentist appointment should I accept?
4. When should I call my aunt in Japan?
5. Which webinar session should I reserve?
6. Which tram should I catch home?
7. When should my nephew practice the trumpet here?
8. Which newspaper delivery should I pick?
9. What should I cook on Mondays?
10. Which side of the building should my room face?
11. Which bank should I choose?
12. When should I defrost the chicken?

What they said: "{nota}"
Write only the 12 questions, numbered 1 to 12.
```

Se eligió probando seis redacciones, y retocando los ejemplos de la última, solo con las 10 notas inventadas de `expansion.py`. Las cinco primeras confundían quién pregunta, daban preguntas genéricas o rompían el formato. Los dos ejemplos también son inventados. Una prueba automática comprueba que ninguna de sus preguntas pase de un tercio de palabras de contenido en común con las de los 260 pares candidatos del examen y los 180 del diagnóstico; contra el examen solo se cuentan choques.

**Puntaje de una nota:** el mayor coseno entre la pregunta y {la nota, sus 12 preguntas}. La nota se codifica como documento, y las preguntas generadas, igual que la pregunta real. Dos variantes: `qwen3-embedding-expansion` y `bge-base-expansion` (sin prefijo, el de C).

**Medidas.** Las mismas 320 preguntas, cortes, grupos, bootstrap y regla de empates que el paso 1. Además, la diferencia pareada contra el mismo buscador sin expansión, y los tiempos por pregunta y por nota nueva (generar más codificar).

**Lecturas.**

- **Control:** sin expansión, cada buscador reproduce los puestos guardados en el paso 1. Se admiten hasta 3 preguntas distintas de 320, por el redondeo de la GPU. Si no pasa, no se mide.
- **«Basta»:** alguna de las dos variantes pone la nota entre las 3 primeras en el 85 % o más del total y en el 75 % o más sin palabras compartidas, con el valor puntual. Si basta, se para y se informa. Si no, sigue la parte B.
- **La marca** para un selector entrenado pasa a ser la del mejor sin entrenar, contando el paso 1 y con la misma regla: más preguntas entre las 3 primeras del total; si empatan, decide el puesto 1 y después las 10 primeras.
- **Optimismo:** ya son 28 variantes sobre las mismas preguntas. El informe lo dirá.

### 2026-12-22 (UTC) — selector, paso 2, parte A: cambio de máquina (antes de medir)

Por decisión de Victor, la parte A no corre en el Mac sino en **Colab, en una L4**, y se pueden gastar las unidades que hagan falta. Sustituye a «en el Mac» y a «sin GPU de pago». No cambia nada más: instrucción, bfloat16, sin muestreo, lotes de 12, puntaje, medidas, control y lecturas.

- **Lo que se había hecho en el Mac:** 276 de las 360 notas generadas, sin medir nada ni mirar las preguntas. Se descartan y se generan las 360 en la L4, para no mezclar dos máquinas.
- **Tiempos:** los de esta parte son de la L4 y no se comparan con los del paso 1, que son del Mac.
- **Control:** igual, contra los puestos guardados en el paso 1. Ahora incluye el cambio de máquina; el margen sigue siendo de 3 preguntas.

### 2026-12-22 (UTC) — selector, paso 2, parte A: resultado de la expansión al guardar

Código `537075a`, Colab L4, bfloat16. Los pesos de Gemma no se subieron: la VM bajó una copia pública y rearmó con ella los dos archivos originales, cuyo SHA-256 coincide con los del Mac. Resultados en `resultados/exploracion-selector-2/expansion/`.

- **Control: pasa.** Sin expansión, los puestos son los del paso 1 en las 320 preguntas, con los dos buscadores.
- **«Basta»: no.** Entre las 3 primeras, `qwen3-embedding-expansion` da 44,4 % del total y 19,4 % sin palabras compartidas; `bge-base-expansion`, 34,4 % y 16,7 %.
- **La expansión empeora.** Contra el mismo buscador sin ella, entre las 3 primeras del total: −11,9 puntos [−17,5; −6,6] con qwen3-embedding y −12,5 [−18,8; −6,2] con bge-base. La pérdida es clara donde había palabras compartidas (−17,9 y −27,1). Sin ellas no se ve mejora: −7,2 [−14,4; 0,0] y −1,1 [−9,4; +6,7].
- **La marca sigue siendo** qwen3-embedding sin expansión: 56,2 % [49,4; 63,1] y 26,7 % [19,4; 34,4].
- **Generación:** 4.283 preguntas para 360 notas; 16 notas quedaron con menos de 12 (la que menos, 5).
- **Tiempos en la L4:** 9,8 s por nota nueva, casi todo generar; 43 ms por pregunta con qwen3-embedding y 26 ms con bge-base (este, en CPU).
- **Aviso:** ya son 28 variantes sobre las mismas preguntas.

Sigue la parte B.

### 2026-12-22 (UTC) — declaración previa del selector, paso 2, parte B: entrenar una pieza pequeña (antes de entrenar)

No se ha entrenado nada con estos datos. No se entrena hasta que vuelva la revisión.

**Datos** (`scripts/exploracion/entrenamiento/`). 600 preguntas nuevas, cada una con dos notas que llevan a respuestas opuestas: 30 temas de 20 preguntas. 25 temas (500) para entrenar y 5 (100) para validar: `pets`, `health`, `crafts`, `paperwork` y `caring_for_elders`. En 479 de las 500 y en 97 de las 100, ninguna nota comparte palabras de contenido con la pregunta (se pedía el 70 %). Las escribió Claude, igual que los pares del diagnóstico: el estilo se parece y eso puede favorecer a la pieza.

**Comprobaciones automáticas.** Mismas reglas de formato que los pares del examen. Un texto se rechaza por repetido, o por parecido si pasa del umbral dentro del conjunto, contra los 260 pares candidatos del examen, contra los 180 del diagnóstico o contra sus notas de relleno:

- Palabras de contenido en común, sobre el total de las dos: más de 0,5 en notas y en preguntas con sus opciones; más de 0,6 en preguntas solas.
- Por significado: coseno de qwen3-embedding mayor que 0,90, en notas y en preguntas con sus opciones.
- Contra el examen solo se informa del número de choques y de qué texto nuevo hay que cambiar.

**Rechazos.** En las rondas de escritura se marcaron 223 textos, contando otra vez los que volvieron a fallar: 192 fallos de formato, 3 parecidos dentro del conjunto, 4 con el diagnóstico y 33 con el examen (un texto puede tener varios). Todos se reescribieron. Por significado no hubo ninguno. Final: 0 en todo. Aparte se cambiaron a mano 11 notas ajenas (10 podían influir en la respuesta de alguna pregunta de validación y una se parecía a otra) y se retocaron 5 preguntas en las que la respuesta no quedaba clara.

**Validación.** Dos memorias de 200 notas: una nota de cada pregunta de validación (la otra memoria lleva la opuesta) y las mismas 100 notas ajenas, que no se usan para entrenar. Son 200 preguntas en total.

**Pieza** (`pieza_selector.py`). Gemma 2 2B it queda congelada, en bfloat16. Se guardan una vez los vectores de cada token, sin `<bos>`, a la salida de los bloques 12, 15, 18 y 21 (contando desde 0). Encima, dos torres separadas, una para la pregunta y otra para la nota: normalización, resumen por atención (una consulta aprendida que empieza siendo el promedio) y proyección a 256. El puntaje es el coseno. Son 1,19 millones de parámetros. Cada nota se codifica sola: añadir una no obliga a recalcular las demás.

**Referencia.** La misma pieza, los mismos ajustes y los mismos negativos sobre los vectores finales de qwen3-embedding congelado (0,53 millones de parámetros).

**Pérdida.** Contrastiva, temperatura 0,05. Las dos notas de una pregunta son correctas: cada una compite contra los negativos, nunca contra la otra.

**Negativos difíciles.** Salen solo de las 1.000 notas de entrenamiento y son los mismos para todas las variantes. Por pregunta, las 50 notas ajenas a ella que mejor puntúa qwen3-embedding sin entrenar. Gemma, como el juez del paso 1, puntúa esas 50 y las dos correctas; se descarta toda nota con puntaje igual o mayor que el de la peor de las dos correctas, y las descartadas tampoco cuentan como negativo si aparecen en el lote. De las que quedan, las 8 primeras. Límites conocidos: el juez es ruidoso (en validación puntuó alguna nota ajena por encima de una correcta en unas 40 de las 100 preguntas), así que se perderán negativos buenos; y las notas del lote que no estén entre esas 50 no pasan por el juez.

**Ajustes fijos, sin búsqueda.** AdamW, tasa 0,001, decaimiento 0,01, abandono 0,1, lotes de 32 preguntas, hasta 100 épocas y parada tras 10 sin mejorar. La época se elige con la validación nueva, por el promedio de 1/puesto. Tres semillas: 0, 1 y 2.

**Elección de la capa.** SOLO con la validación nueva: la de mayor porcentaje entre las 3 primeras, promediando las tres semillas; si empatan, el mayor promedio de 1/puesto, y después la capa más baja. Los empates de puntaje cuentan en contra, como siempre.

**Curva.** 125, 250 y 500 preguntas, cada grupo dentro del siguiente y con los 25 temas por igual, tres semillas, en la capa elegida y en la referencia. Se mide en la validación. Los negativos de cada tamaño salen solo de sus propias notas. Lectura, entre las 3 primeras:

- **Faltan datos:** la diferencia pareada de 500 menos 250 tiene su intervalo por encima de 0.
- **Falta modelo:** esa diferencia no se distingue de 0 y la pieza tampoco llega al 85 % con las preguntas de entrenamiento, buscando entre sus 1.000 notas.
- **No generaliza:** no se distingue de 0, pero sí llega al 85 % en entrenamiento.

**Medida final.** Los pares del diagnóstico se miden UNA vez, con la capa y las épocas ya elegidas y 500 preguntas. Cada pregunta vale el promedio de sus tres semillas. Mismas 320 preguntas, grupos y bootstrap por par que el paso 1. La referencia se mide en esa misma pasada y solo describe: las lecturas son para la pieza sobre Gemma.

- **«Mejora»:** la diferencia pareada entre las 3 primeras contra la marca (qwen3-embedding sin entrenar, 56,2 % y 26,7 %) tiene su intervalo por encima de 0 en el total **y** sin palabras compartidas.
- **«Basta»:** ≥ 85 % del total y ≥ 75 % sin palabras compartidas, con el valor puntual.
- Los 160 pares del examen siguen **cerrados**.

**Tiempo y memoria** (`estimacion.json`, medido en la L4 con notas inventadas y ruido de las mismas formas; con los datos reales solo se contaron tokens):

| Paso | L4 |
|---|---|
| Vectores de las cuatro capas, 2.420 textos | 6 s, más 3 s de carga; 5,5 GB de GPU; 0,96 GB guardados (qwen3-embedding, 0,15 GB) |
| Juez de negativos, unos 25.000 pares | 2,7 min |
| Pieza sobre Gemma | 0,18 s por época; 0,5 GB |
| Pieza sobre qwen3-embedding | 0,16 s por época; 0,5 GB |
| Los 27 entrenamientos, si ninguno para antes | unos 8 min |

En el Mac no se midió, por decisión de Victor. Al generar en la parte A fue unas 4 veces más lento que la L4; con esa razón serían unos 45 minutos y 5,5 GB para Gemma. Se propone entrenar en la L4.

**Revisión a ciegas.** `ciegas.json`: 60 preguntas al azar (semilla fija) con sus dos notas y sus opciones, sin decir cuál va con cuál. La clave está en otro archivo.

### 2026-12-22 (UTC) — selector, paso 2, parte B: revisión de la declaración (antes de entrenar)

`7dde10b` aprobado: la parte A se recalculó y coincide, y la revisión a ciegas acertó 120 de 120. Se entrena en la L4 de Colab, con un tope de 5 unidades. Cambios, escritos antes de entrenar; el resto de la declaración queda igual:

- **Negativos: tope de descartes.** De las 50 candidatas se descartan las que igualen o superen a la peor de las dos correctas, pero **como máximo 10 por pregunta**, las de mayor puntaje del juez. Motivo: con los puntajes del diagnóstico, la mediana de notas ajenas por encima de la peor correcta es 13 de unas 360, y el percentil 90, unas 100. De las que quedan, las 8 primeras según qwen3-embedding, como estaba. Se informa de cuántas se descartan por pregunta (mediana, percentil 90 y en cuántas actúa el tope).
- **Medida secundaria, solo descriptiva.** Suma de la pieza y qwen3-embedding sin entrenar, con cada puntaje normalizado (media 0, desviación 1) dentro de las 200 notas de cada pregunta y peso 1 y 1. No se busca el peso. Se calcula en validación y en la pasada única del diagnóstico, para la pieza sobre Gemma y para la referencia.
- **La validación solo sirve para elegir capa y época.** Sus 100 notas ajenas son recuerdos sueltos, más fáciles de descartar que las del diagnóstico: sus porcentajes no se comparan con los del diagnóstico ni con los listones.
- **Límite.** Entrenamiento, validación y diagnóstico los escribió Claude. Un buen resultado no demuestra que funcione con notas de personas reales.

Detalles que la declaración no fijaba:

- **Los 27 entrenamientos:** con 500 preguntas, cuatro capas y la referencia (15); con 125 y 250, la capa elegida y la referencia (12). La capa se elige antes de entrenar con 125 y 250.
- **Puesto en las preguntas de entrenamiento:** cada una de las dos notas correctas se busca entre las 1.000 de entrenamiento sin contar la otra correcta. Con 125 y 250 se miden las preguntas usadas, también entre las 1.000.
- **Diferencia de la curva:** se remuestrean las 100 preguntas de validación; cada una vale el promedio de sus dos memorias y sus tres semillas.
- **Control antes de abrir el diagnóstico:** qwen3-embedding sin entrenar tiene que dar los puestos del paso 1, con el mismo margen de 3 preguntas de 320. Si no, no se abre.
- **Una sola vez:** el script exige el archivo de elección confirmado en git y los pesos con el SHA-256 anotado en él, y deja una marca al abrir el diagnóstico. Con la marca puesta se niega a medir otra vez, aunque la primera pasada se haya cortado.

### 2026-12-22 (UTC) — selector, paso 2, parte B: resultado de la pieza entrenada

Código `3ba8e35`, elección `80a0f87` (subida antes de abrir el diagnóstico), Colab L4. Resultados en `resultados/exploracion-selector-2/entrenamiento/`. El diagnóstico se midió una sola vez y no se ajustó nada después.

**Lecturas declaradas, solo para la pieza sobre Gemma:**

- **«Mejora»: no.** Entre las 3 primeras da 23,3 % [19,0; 28,0] del total y 17,4 % [12,2; 23,0] sin palabras compartidas. Contra la marca, −32,9 puntos [−40,4; −25,3] y −9,3 [−18,7; −0,0].
- **«Basta»: no.**
- **Curva: «faltan datos».** De 250 a 500 preguntas, +5,5 puntos [+1,0; +10,0] en validación (11,7 %, 14,7 % y 20,2 % con 125, 250 y 500). Hay que leerlo junto a esto: en entrenamiento la pieza llega al 99,9 %, así que memoriza, y con 500 preguntas sigue lejos.

**Elección.** Capa 21: 121 de 600 entre las 3 primeras en validación, frente a 113 (capa 18), 103 (12) y 75 (15). Épocas, contando desde 0: 14, 10 y 6; la referencia, 14, 7 y 28.

**Referencia sobre qwen3-embedding:** 16,4 % del total y 9,4 % sin palabras compartidas. Es peor que el mismo qwen3-embedding sin entrenar.

**Suma con qwen3-embedding (descriptiva, no cuenta para las lecturas).** Pieza sobre Gemma: 59,8 % del total y 32,6 % sin palabras compartidas; contra la marca, +3,5 [+0,2; +7,2] y +5,9 [+0,2; +11,9]. Los dos intervalos rozan el 0, son pares de desarrollo y se miraron varias sumas y grupos: es una pista, no un resultado. Con la referencia no se ve mejora: −2,3 [−5,5; +0,8].

**Descartes del juez.** Con 500 preguntas: mediana 10 y percentil 90 también 10 por pregunta; el tope actúa en 378 de 500 (79 de 125 y 182 de 250 en los tamaños menores). Sin tope, la mediana habría sido 22 de 50 y el percentil 90, 44.

**Comprobaciones.** Control: qwen3-embedding sin entrenar da los puestos del paso 1 en las 320 preguntas. Antes de abrir el diagnóstico, y viendo la validación tan baja, se buscó un error usando solo entrenamiento y validación: los puestos de un entrenamiento, recalculados sin las funciones del script, coinciden en las 200 preguntas. En esa revisión se vio que qwen3-embedding sin entrenar da 25,5 % entre las 3 primeras en validación, más que la pieza. No cambió nada de lo declarado.

**Hipótesis sin probar.** Las dos torres empiezan con proyecciones al azar y distintas. Eso borra el parecido entre pregunta y nota que el modelo congelado ya trae, y obliga a aprenderlo de cero con 500 preguntas. Encajaría con que la referencia salga peor que su propio modelo sin entrenar.

**Pesos.** Los 27 están en el Mac, fuera del repo, en `~/Desarrollo/RSM-Net2.0/memoria-interna-pesos/selector-2/`; sus SHA-256, en `pesos.sha256`.

**Gasto.** Unos 28 minutos de L4, cerca de 1,3 unidades de las 5 permitidas. Sesión cerrada. El saldo no sirve para medirlo con exactitud, porque a la vez había otras sesiones de la cuenta.

**Bucket `memoria-interna-pares`:** borrado, con permiso de Victor. Antes se comprobaron por hash sus 33 archivos: todos estaban en el repo o eran listas de hashes y la revisión de Gemma. No se tocó ningún otro.

Los 160 pares del examen siguen **cerrados**.

### 2026-12-22 (UTC) — declaración previa del selector, paso 3: partir del modelo original (antes de medir)

Rama `exploracion/selector-3`, desde `exploracion/selector-2` (`41293d4`, aprobado: todo recalculado y coincide). El diseño de la pieza del paso 2 era malo: arrancaba al azar y perdía lo que el modelo ya sabía. Aquí todos los brazos parten del modelo original. L4 de Colab, tope de 6 unidades. Los 160 pares del examen siguen **cerrados**.

**Datos.** Las 600 preguntas de `entrenamiento/preguntas.json`, en validación cruzada de 5 partes por TEMA (30 temas, 6 por parte, semilla 20261226). Cada parte se mide con modelos que no vieron sus temas. Dos memorias de 200 notas por parte: una nota de cada una de sus 120 preguntas (la otra memoria lleva la opuesta) y 80 de las 100 ajenas, elegidas con esa semilla. Son 1.200 medidas. Quedan fijadas en `resultados/exploracion-selector-3/partes.json`:

- Parte 0: `beach_water`, `books`, `cooking`, `furniture`, `health`, `photography`.
- Parte 1: `caring_for_elders`, `clothing`, `games`, `gym_fitness`, `office`, `restaurants`.
- Parte 2: `commuting`, `crafts`, `gardening`, `home_repairs`, `kids`, `pets`.
- Parte 3: `camping`, `cleaning`, `dating`, `driving`, `hair_beauty`, `tech`.
- Parte 4: `films_tv`, `gifts`, `music`, `paperwork`, `sleep`, `travel`.

**Brazos que se entrenan.** Todos parten del modelo original y en la época 0 son idénticos a él.

- **A.** Corrección sobre qwen3-embedding congelado: v' = normalizar(v + U·D·v), rango 64, U en cero; una para preguntas y otra para notas. Tasa 1e-3.
- **B.** LoRA sobre qwen3-embedding: rango 16, alfa 32, abandono 0,05, en `q_proj` y `v_proj` de todas las capas. El mismo modelo para pregunta y nota, con la instrucción de siempre en la pregunta. Tasa 2e-4.
- **C.** LoRA sobre Gemma 2 2B it (bfloat16), bloques 0 a 18, igual configuración. Vector: el promedio de los tokens sin `<bos>` a la salida del bloque 18, menos una media fija, una para preguntas y otra para notas, calculadas una vez con los textos de entrenamiento de esa vuelta y el modelo sin entrenar. Añadir una nota no obliga a recalcular nada.

**Común.** Pérdida contrastiva de la pregunta contra las notas, temperatura 0,05, coseno. Lotes de 128 preguntas (el último de cada época, de 96), cada una con UNA de sus dos notas al azar en cada época. Negativos: solo las notas de las demás preguntas del lote; sin negativos difíciles ni juez. AdamW, decaimiento 0,01, tasa constante, sin recorte de gradiente, pesos entrenables en float32. Se mide en las épocas 0, 1, 2, 4, 6, 10 y 15. Semillas 0, 1 y 2. En total, 45 entrenamientos. El LoRA está escrito en `brazos_selector.py`: no se usa peft ni se añade ninguna dependencia.

**Época.** La de cada parte se elige con las OTRAS cuatro partes, juntando las tres semillas: más notas entre las 3 primeras; si empatan, en el puesto 1, después entre las 10 y después la época más temprana. La época 0 también compite.

**Sin entrenar, sobre las mismas 1.200 medidas.**

- qwen3-embedding, que es **la marca**, y los vectores de C en la época 0.
- **Cascada:** qwen3-embedding trae 10; el juez del paso 1 puntúa esas 10; puntaje final = z del juez dentro de las 10 menos 0,15 por el puesto en qwen (0 a 9). Si la correcta no está entre las 10, es fallo. El 0,15 no se ajusta.
- **Descriptivo:** la misma cascada sobre el mejor brazo entrenado.

**Medidas.** Entre 1, 3 y 10; total y sin palabras compartidas; por parte y por semilla; curva por época en medida y en entrenamiento (en entrenamiento, cada nota se busca entre las 960 de entrenamiento, sin contar la otra correcta); diferencia pareada contra la marca. Bootstrap de 10.000 por pregunta, semilla 0: cada pregunta vale el promedio de sus dos memorias y sus tres semillas. Los empates cuentan en contra.

**Lecturas**, entre las 3 primeras del total:

- **«Mejora»:** la diferencia pareada contra la marca tiene su intervalo por encima de 0. Se aplica a A, B, C y a la cascada: son **cuatro comparaciones**, sin corregir por ello.
- **Mejor brazo:** entre A, B y C, el de más aciertos entre las 3 primeras; si empatan, puesto 1 y después entre 10.
- **«Vale la pena seguir entrenando»:** el mejor brazo mejora y suma 10 puntos o más. Si no, se deja de entrenar con estos datos.

**Control de daño, solo si algún brazo entrenado mejora.** Se entrena el mejor con las 600 preguntas, tres semillas, época = mediana de las cinco elegidas. Se confirma y sube esa elección, y después se miden los pares del diagnóstico UNA vez. Es desarrollo: no confirma nada. **«No rompe lo literal»:** con palabras compartidas pierde como mucho 5 puntos contra la marca, entre las 3 primeras y con el valor puntual.

**Límites.** Las preguntas y las notas las escribió Claude. Las notas ajenas solo se revisaron contra los cinco temas que en el paso 2 eran de validación: alguna podría servir para una pregunta de otro tema, y perjudicaría por igual a todos los selectores. La época de una parte se elige con modelos que sí entrenaron con los temas de esa parte, aunque nunca con sus medidas.

**Se guarda** por medida: los puestos, las 10 primeras notas (como posición en la memoria) y los puntajes del juez. Los pesos quedan fuera del repo, con su SHA-256.

### 2026-12-23 (UTC) — selector, paso 3: el brazo B no cabía en la memoria de la L4 (antes de medirlo)

Con los lotes declarados de 128, B pedía más de 22 GB y se detuvo en su primer entrenamiento, sin ningún registro. Se añaden puntos de control de gradiente: cada bloque se recalcula al ir hacia atrás en vez de guardarse. No cambian el lote, la precisión ni los gradientes, y una prueba lo comprueba con el abandono puesto. La marca y las 15 corridas de A ya estaban hechas y no se tocan.

### 2026-12-23 (UTC) — selector, paso 3: resultados de la validación cruzada

1.200 medidas por selector y semilla, en temas que el modelo no vio al entrenar. Entre las 3 primeras, total:

| Selector | Entre 3 | Contra la marca, en puntos |
|---|---|---|
| qwen3-embedding, sin entrenar (la marca) | 18,8 % [16,4; 21,1] | – |
| C sin entrenar | 18,1 % [15,9; 20,2] | −0,7 [−3,2; +1,8] |
| A, corrección sobre qwen | 24,2 % [21,8; 26,6] | +5,4 [+3,4; +7,6] |
| B, LoRA sobre qwen | 33,1 % [30,5; 35,9] | +14,4 [+11,8; +17,1] |
| **C, LoRA sobre Gemma** | **44,1 % [41,2; 46,9]** | **+25,4 [+22,3; +28,5]** |
| Cascada, qwen y juez | 28,8 % [26,2; 31,4] | +10,1 [+8,1; +12,2] |
| Cascada sobre C (descriptiva) | 46,8 % [44,0; 49,6] | +28,1 [+25,0; +31,2] |

- **«Mejora»:** sí en las cuatro comparaciones: A, B, C y la cascada.
- **Mejor brazo:** C. Entre las 10 primeras llega a 70,1 %, contra 41,5 % de la marca.
- **«Vale la pena seguir entrenando»:** **sí**. C mejora y suma más de 10 puntos.
- **Épocas elegidas:** A, la 10; B, la 6; C, la 10; las mismas en las cinco partes. Las tres curvas bajan entre 1 y 5 puntos en la 15 mientras el acierto en entrenamiento sigue subiendo: ahí ya memorizan.
- Las tres semillas de cada brazo se diferencian en menos de 1,5 puntos, y C supera a la marca en las cinco partes.

**Límites.** Las preguntas y las notas las escribió Claude, las de medida igual que las de entrenamiento: parte de la mejora puede ser aprender su estilo. 576 de las 600 preguntas no comparten palabras con su nota, así que esto casi no dice nada del caso literal.

**Comprobaciones.** Épocas, porcentajes, diferencias y cascada, recalculados con código aparte: coinciden. La época 0 de A y de B da los mismos puestos que la marca en las 30 corridas. Los 45 pesos elegidos están fuera del repo, en `memoria-interna-pesos/selector-3/`, y su SHA-256 coincide con el de `corridas/`. Tablas completas en `resultados/exploracion-selector-3/RESULTADOS.md`.

**Control de daño, pendiente.** Los tres modelos con las 600 preguntas se empezaron a entrenar, pero la VM se cerró antes de traerlos y sin escribir la elección en el repo. El diagnóstico **no se ha abierto**. Hay que repetir ese entrenamiento con las mismas semillas y la misma época.

### 2026-12-23 (UTC) — selector, paso 3: control de daño y cierre

C entrenado con las 600 preguntas, época 10 (la mediana de las cinco), semillas 0, 1 y 2. La elección se confirmó y subió (`7614c4e`) antes de abrir el diagnóstico, que se midió **una sola vez**. Es desarrollo: no confirma nada.

| Grupo | Corte | Marca | C | Diferencia, en puntos |
|---|---|---|---|---|
| Total | entre 3 | 56,2 % | 66,9 % | +10,6 [+5,2; +16,2] |
| Sin palabras compartidas | entre 3 | 26,7 % | 48,5 % | +21,9 [+14,1; +29,6] |
| Con palabras compartidas | entre 3 | 94,3 % | 90,5 % | −3,8 [−9,3; +1,4] |
| Total | puesto 1 | 43,4 % | 47,5 % | +4,1 [−1,8; +10,1] |
| Sin palabras compartidas | puesto 1 | 10,0 % | 28,7 % | +18,7 [+12,4; +25,0] |
| Con palabras compartidas | puesto 1 | 86,4 % | 71,7 % | **−14,8 [−24,0; −5,5]** |

- **«No rompe lo literal»:** **sí**, con el criterio declarado: pierde 3,8 puntos entre las 3 primeras y el máximo era 5. Pasa por poco: el intervalo llega a −9,3 y una de las tres semillas, por separado, pierde 6,4.
- **En el puesto 1 sí hay daño literal:** pierde 14,8 puntos, con todo el intervalo por debajo de 0. No era la lectura declarada, pero importa si se va a usar solo la primera nota.

**Incidencias.** La primera VM se cerró con los modelos finales dentro; se repitió ese entrenamiento con las mismas semillas y época. El diagnóstico no se había abierto.

**Gasto.** Unas 5,8 unidades de 6: 5,47 hasta la medida cruzada, incluido un rato con la VM encendida sin trabajar, y unos 7 u 8 minutos de L4 del control de daño. La sesión de Colab quedó cerrada.

**Pesos.** Los tres finales, en `memoria-interna-pesos/selector-3/`, con su SHA-256 en `eleccion.json`. Los 160 pares del examen siguen cerrados.

### 2026-12-23 (UTC) — declaración previa del duelo: memoria interna contra prompt con las mismas notas (antes de medir)

Rama `exploracion/duelo`, desde `exploracion/selector-3` (`669387d`, aprobado: todo recalculado y coincide). **Pregunta:** con las mismas notas ya elegidas, ¿la memoria interna acierta igual que ponerlas como texto? L4 de Colab, tope de 4 unidades. No se entrena nada. Los 160 pares del examen siguen **cerrados**.

**Datos.** Los 123 pares del diagnóstico de lectura (246 preguntas), con sus dos memorias de 200 notas y el mismo segundo orden de opciones. Son de desarrollo: sirven para elegir configuración, no para confirmar. Además, son los pares en que B acertó las dos mitades con el primer orden de opciones, así que favorecen a quien lea bien la nota.

**Notas.** Las k primeras de C-final-s0, ya guardadas en `resultados/exploracion-selector-3/diagnostico/posiciones/`, con k = 1, 2 y 3. La semilla 0, por regla fija y no por ser la mejor. El selector no se vuelve a correr.

**Corridas**, con Gemma 2 2B it original en float32, sin LoRA:

| Corrida | Qué recibe |
|---|---|
| P-k | las k notas como texto, con la plantilla de C, de la más a la menos puntuada |
| E-k | solo esas k notas en la memoria interna, con el filtro de E |
| E0-k | lo mismo, sin filtro |
| A, B, E0-1-justo | referencias: sin nota; la exacta como texto; la exacta en memoria con el hueco de su largo |

El orden de las notas es el mismo en P, E y E0. En P va escrito así, de más a menos; el brazo C congelado las pone al revés. Las notas de E y E0 se codifican por separado, como siempre. **Hueco común:** el de k = 3 más largo, con el significado de siempre en este proyecto: el largo de la nota más larga que aparece entre las tres primeras de alguna de las 246 preguntas. Es el mismo para k = 1, 2 y 3.

**Controles, antes de lo demás; si falla uno, se para:**

- A, B y E0-1-justo eligen, cada una, lo mismo que en el diagnóstico en el 99 % o más de las 246 preguntas. Aquel corrió en una A100 y esto en la L4 oficial.
- Donde la primera nota de C es la exacta, P-1 elige lo mismo que B en el 99 % o más. Las dos plantillas son la misma con una sola nota.
- Las memorias de todas las preguntas llevan las notas previstas, en su orden, con las K/V sin cambiar y el hueco previsto.

**Medidas.** % de pares con las dos mitades correctas (azar: 6,25 %) y acierto por pregunta. Bootstrap de 10.000 por pares, semilla 0. Además, separado por si las k notas incluyen la exacta en las dos mitades, separado por palabras compartidas, y % de preguntas en que la memoria y el prompt eligen lo mismo.

**Lecturas**, sobre pares, para cada k y para E y E0: son **seis comparaciones**, sin corregir por ello.

- **«Empata»:** el intervalo de memoria − prompt queda entero entre −10 y +10 puntos, con los bordes incluidos.
- **«Pierde» o «gana»:** el intervalo queda entero por debajo o por encima de 0. Si también cumple «empata», se dicen las dos cosas.
- En otro caso, **«no demostrado»**.
- **Configuración elegida:** la de memoria con más pares correctos; si empatan, acierto por pregunta; después, k menor; y si aún empatan, sin filtro, que es más simple. Aparte, la mejor k del prompt con la misma regla.

**Tiempo y tamaño** (descriptivo, en la misma L4, sin otras cargas). Notas inventadas de unos 15, 200 y 1.000 tokens con su envoltorio, k = 1 y 3, y una pregunta fija: la primera de la lista. Tiempo hasta el primer token de tres formas: prompt normal; memoria E0 con las notas ya guardadas en la GPU; y la misma memoria leída desde la RAM. Mediana de 20 tras 3 de calentamiento, sincronizando la GPU.

- Cada nota está guardada por separado: juntarlas entra en el tiempo de la memoria, y copiarlas a la GPU, en el de la RAM (memoria corriente, sin fijar).
- La tokenización no se cuenta en ningún lado. Todo va en float32 y sin caché de generación. Los dos lados usan la misma atención, porque Gemma 2 no admite la rápida de PyTorch (sdpa) en esta versión de `transformers`.
- Aparte: tiempo para guardar una nota, MB por nota y tiempo del selector, que es igual en los dos lados (C-final-s0 en bfloat16, la pregunta contra 200 notas ya codificadas).
- Se dice en qué casos la memoria ahorra más del 20 % del tiempo.

**Se guarda** por pregunta y corrida: notas usadas, log-probabilidades de las cuatro opciones y elección. Sale en `resultados/exploracion-duelo/`.

### 2026-12-23 (UTC) — duelo entre memoria interna y prompt: resultado

**Máquina.** NVIDIA L4 de Colab con las versiones oficiales, código `73cab89`. Unos 12 minutos de L4: cerca de 0,55 unidades de un tope de 4. La sesión quedó cerrada.

**Controles: pasan todos.** A, B y E0-1-justo eligen lo mismo que en el diagnóstico en 246 de 246 preguntas (diferencia máxima de log-probabilidad, 6,0e-5). P-1 elige lo mismo que B en las 113 preguntas en que la primera nota es la exacta. Las 1.722 memorias llevan las notas previstas, en orden y con el hueco previsto (31 tokens).

| k | Prompt | E, con filtro | E0, sin filtro | E − P | E0 − P |
|---|---|---|---|---|---|
| 1 | 42,3 % | 42,3 % | 43,1 % | +0,0 [−3,3; +3,3], **empata** | +0,8 [−1,6; +4,1], **empata** |
| 2 | 48,0 % | 47,2 % | **50,4 %** | −0,8 [−8,1; +6,5], **empata** | +2,4 [−4,9; +9,8], **empata** |
| 3 | 43,9 % | 43,1 % | 48,0 % | −0,8 [−8,9; +7,3], **empata** | +4,1 [−4,1; +12,2], **no demostrado** |

Pares con las dos mitades correctas, de 123. Con la nota exacta (B), 91,1 %.

- **Seis comparaciones:** cinco empatan y una queda sin demostrar, E0-3, porque su intervalo se pasa de +10. Ninguna pierde ni gana. E0-2 empata por poco: llega a +9,8.
- **Configuración elegida:** memoria, **E0 con k = 2** (62 pares). Mejor prompt, **k = 2** (59 pares).
- **Lo que limita es el selector, no la lectura.** Las notas traen la exacta en las dos mitades en 35, 58 y 66 pares para k = 1, 2 y 3. Con k = 1, en esos 35 pares el prompt y las dos memorias aciertan el 100 %. Al añadir notas llega más veces la exacta, pero las otras estorban: en los pares en que llega, el prompt baja a 72,4 % con k = 2 y a 66,7 % con k = 3; E0, a 82,8 % y 74,2 %.
- **Eligen lo mismo** en el 93–97 % de las preguntas con k = 1 y en el 82–84 % con k = 2 y 3: empatan en aciertos, pero no son equivalentes pregunta a pregunta.

**Tiempo hasta el primer token** (descriptivo; mediana de 20, en ms):

| Tokens por nota | k | Prompt | Memoria en GPU | Memoria desde RAM |
|---|---|---|---|---|
| 15 | 1 | 82 | 81 (+2 %) | 83 (−1 %) |
| 15 | 3 | 90 | 82 (+8 %) | 87 (+4 %) |
| 200 | 1 | 192 | 85 (+56 %) | 93 (+52 %) |
| 200 | 3 | 426 | 87 (+80 %) | 125 (+71 %) |
| 1.000 | 1 | 651 | 90 (+86 %) | 134 (+79 %) |
| 1.000 | 3 | 2.159 | 115 (+95 %) | 266 (+88 %) |

- **Ahorra más del 20 %** con notas de 200 y de 1.000 tokens, con k = 1 y 3, en la GPU y desde la RAM. Con notas de 15 tokens, no.
- **Guardar una nota:** 61, 197 y 761 ms y 3,2, 42,6 y 213,0 MB para 15, 200 y 1.000 tokens. Son 0,213 MB por token en float32.
- **Selector:** 48 ms, igual en los dos lados.

**Límites.** Datos de desarrollo escritos por Claude, en pares que B ya acertaba: no confirman nada. El acierto se midió solo con notas cortas, de 31 tokens como mucho, y el ahorro aparece en notas largas: **no se ha medido si la memoria también empata ahí**. Los tiempos son en float32 y sin comparar con un prompt cuyo prefijo ya esté en caché.

### 2026-12-23 (UTC) — declaración previa del duelo con notas largas, orden, compresión y caché (antes de medir)

Rama `exploracion/duelo-largo`, desde `exploracion/duelo` (`ea4d11f`, aprobado: todo recalculado y coincide). **Pregunta:** el empate se midió con notas de 31 tokens como mucho y el ahorro de tiempo aparece desde 200. ¿Empata también la memoria con notas largas? ¿Aguanta comprimida? ¿Cuánto ahorra frente a un prompt con caché? L4 de Colab, tope de 6 unidades. No se entrena nada. Los 160 pares del examen siguen **cerrados**.

**Datos.** Los 123 pares del diagnóstico (246 preguntas), con el segundo orden de opciones. Son de desarrollo, y son pares que B ya acertaba con la nota corta.

**Notas largas.** Cada nota se alarga con frases de relleno hasta unos 200 y unos 1.000 tokens, contando su envoltorio (salen de 192 a 215 y de 993 a 1.019). La frase original queda en una posición al azar.

- **Banco:** 300 recuerdos sueltos en primera persona (`duelo_largo/relleno.json`), escritos por Claude; 4 vienen de las 100 notas ajenas. Se escribieron 306 y se quitaron 6 que no estaban en primera persona. Ninguna está repetida, ni casi, ni con otra ni con las notas del diagnóstico.
- **Que no influyan se garantiza por pregunta, no quitando frases del banco:** en un par no entra ninguna frase que comparta una palabra de contenido con su pregunta o sus opciones (660 vetos frase–par por código), ni las que se vetaron a mano porque podían pesar sin compartir palabras, como una muñeca rota ante «¿qué revisión pido?» (802 vetos más, en 41 pares; la lista está en `duelo_largo_datos.py`). Exigir que ninguna frase compartiera nada con ninguna de las 123 preguntas a la vez habría dejado 71 de 306. Quedan al menos 227 frases usables por par.
- **Las dos mitades de un par** llevan el mismo relleno y la misma posición, también en las notas que acompañan. Las notas que van juntas no comparten frases. El plan entero está fijado y guardado en `duelo_largo/plan.json`, con semilla.

**Qué notas recibe cada pregunta.** Con k = 2 y 3, siempre la exacta más las primeras de C-final-s0 que no sean la exacta, en su orden. El puesto de la exacta se reparte por igual (62 y 61 pares; 41, 41 y 41), con semilla, y es el mismo en las dos mitades y en todas las corridas. Las notas que acompañan son las que C eligió para cada mitad, así que **casi siempre son distintas entre las dos mitades** (coinciden todas en 5 pares), como en el duelo anterior.

**Corridas**, por largo (corta original, 200 y 1.000), con Gemma 2 2B it original en float32:

| Corrida | Qué recibe |
|---|---|
| P-k | las notas como texto, en ese orden |
| E0-k | las mismas en memoria, sin filtro; hueco, el de la nota más larga de esa pregunta |
| E0-16-k | igual, con las K/V guardadas en bfloat16 y devueltas a float32 al leer |
| E0-8-k | igual, en enteros de 8 bits, con una escala en float32 por capa, cabeza y token, para K y V por separado |
| B, E0-1-justo | solo la exacta, como texto y en memoria con el hueco de su largo |
| R | solo el relleno de la exacta, sin la frase clave. Con la nota corta no hay relleno: R es la pregunta sin nota |

Aparte, con las notas del duelo anterior: P-2 y P-3 en orden inverso, con la mejor junto a la pregunta.

**Controles; si falla uno, se para:**

- B y E0-1-justo eligen lo mismo en el 99 % o más, en cada largo.
- R da 0 pares correctos. Las dos mitades reciben el mismo texto, así que otra cosa sería un fallo del montaje.
- Las memorias llevan las notas previstas, en orden y con el hueco previsto: todas, contra textos montados aparte. En las 5 primeras preguntas de cada mitad y largo, además, las K/V son idénticas a codificarlas otra vez. Durante el examen se vuelve a comprobar en cada respuesta.
- Si B baja del 60 % de los pares en un largo, no se para: se dice que ahí Gemma ya lee mal el texto y que la comparación informa poco.

**Medidas.** % de pares con las dos mitades correctas y acierto por pregunta. Bootstrap de 10.000 por pares, semilla 0. Descriptivo: según el puesto de la exacta y según el tercio de la nota en que cae la frase clave.

**Lecturas**, sobre pares y sin corregir por el número de comparaciones:

- **E0 contra P, por largo y k (seis):** «empata» si el intervalo queda entero entre −10 y +10, bordes incluidos; «pierde» o «gana» si queda entero a un lado de 0; si no, «no demostrado». Si cumple dos, se dicen las dos.
- **E0-16 y E0-8 contra E0 (doce):** «aguanta» si el intervalo queda entero por encima de −5; «pierde» si queda entero por debajo de 0; si no, «no demostrado». Si cumple dos, se dicen las dos.
- **Orden (descriptivo):** P inverso contra el P del duelo anterior, y las E0-2 y E0-3 de aquel duelo contra el mejor de los dos órdenes. Elegir el mejor orden después de verlo **favorece al prompt**.

**Tiempos** (descriptivo), con las notas de 200 y 1.000 tokens de la primera pregunta y k = 1, 2 y 3. Mediana de 20 tras 3 de calentamiento, sincronizando la GPU:

- prompt procesado entero;
- prompt con caché de prefijo, ya en la GPU y en float32, en tres casos: están las mismas notas en el mismo orden; solo coincide la primera; no coincide ninguna. El encabezado, que nunca cambia, está en caché en los tres. Con k = 1, los dos primeros casos son el mismo;
- memoria E0 desde la GPU y desde la RAM (memoria corriente, sin fijar), en 32, 16 y 8 bits, contando copiar, descomprimir y juntar.
- MB por nota en cada formato, con las escalas, y bytes de su texto.

**Se guarda** por pregunta y corrida: notas, puesto de la exacta, posición de la frase clave, log-probabilidades y elección, en `resultados/exploracion-duelo-largo/`.

### 2026-12-23 (UTC) — duelo con notas largas, orden, compresión y caché: resultado

**Máquina.** NVIDIA L4 de Colab con las versiones oficiales, código `14b840f`. Hubo un primer intento con `66ad927` que se paró antes de medir nada: pedía tandas de 80 minutos y el proyecto permite 30. Lo único que cambió después fue eso: tandas de 28 que se reanudan. Entre los dos, 73 minutos de L4: unas 3,3 unidades por tiempo (el saldo bajó 2,98) de un tope de 6. La sesión quedó cerrada.

**Controles: pasan todos.** B y E0-1-justo eligen lo mismo en las 246 preguntas de cada largo (diferencia máxima de log-probabilidad, 1,8e-4). R da 0 pares en los tres largos. Las 1.476 memorias llevan las notas previstas, y las 30 repetidas salen idénticas.

**Aviso declarado: B baja del 60 % con 200 tokens (57,7 %) y con 1.000 (30,1 %).** En esos dos largos Gemma ya lee mal el texto, aunque reciba solo la nota exacta, y la comparación entre memoria y prompt informa poco.

| Pares correctos | Corta | 200 | 1.000 |
|---|---|---|---|
| B, y E0-1-justo | 91,1 % | 57,7 % | 30,1 % |
| P-2 | 73,2 % | 37,4 % | 18,7 % |
| E0-2 | 76,4 % | 39,8 % | 23,6 % |
| P-3 | 71,5 % | 35,8 % | 15,4 % |
| E0-3 | 67,5 % | 37,4 % | 22,0 % |

| E0 − P, puntos | k = 2 | k = 3 |
|---|---|---|
| Corta | +3,3 [−4,1; +10,6], **no demostrado** | −4,1 [−12,2; +4,1], **no demostrado** |
| 200 | +2,4 [−4,1; +8,9], **empata** | +1,6 [−5,7; +8,9], **empata** |
| 1.000 | +4,9 [−1,6; +11,4], **no demostrado** | +6,5 [−0,8; +13,8], **no demostrado** |

- **La memoria no pierde ni gana en ninguna de las seis.** Los dos empates están en 200 tokens, donde B ya falla: no prueban que las dos lean bien, sino que fallan parecido.
- **Compresión: las doce «aguantan».** E0-16 y E0-8 aciertan los mismos pares que E0: diferencia 0,0 en los doce casos. El intervalo [0; 0] solo dice que en esta muestra no cambió ningún par. La compresión sí se aplicó: las log-probabilidades cambian en todas las preguntas (mediana de 0,003 con 16 bits y de 0,013 a 0,019 con 8; máximo, 0,46). De 1.476 elecciones, con 16 bits no cambia ninguna y con 8 cambian 2.
- **Orden del prompt (descriptivo).** Poner la mejor nota junto a la pregunta cambia poco: 47,2 % contra 48,0 % con k = 2 (−0,8 [−8,1; +6,5]) y 45,5 % contra 43,9 % con k = 3 (+1,6 [−7,3; +10,6]). Las E0 de aquel duelo quedan +2,4 [−4,9; +9,8] sobre el mejor orden con las dos k. Elegirlo después de verlo favorece al prompt.
- **Puesto de la exacta (descriptivo).** Con notas cortas y k = 2, el prompt acierta 85,2 % si la exacta va junto a la pregunta y 61,3 % si va primera; la memoria, 75,4 % y 77,4 %. Con k = 3, a la memoria también le va peor el primer puesto (56,1 % contra 75,6 % y 70,7 %), así que no es indiferente al orden.
- **Tercio de la frase clave (descriptivo).** Con 1.000 tokens, B acierta 38,5 %, 26,0 % y 26,5 % según caiga en el primero, el segundo o el tercero. Con 200, 55,3 %, 55,1 % y 66,7 %. No hay un patrón común.

**Tiempo hasta el primer token** (descriptivo; mediana de 20, en ms):

| Forma | 200, k = 1 | 200, k = 2 | 200, k = 3 | 1.000, k = 1 | 1.000, k = 2 | 1.000, k = 3 |
|---|---|---|---|---|---|---|
| Prompt entero | 193 | 311 | 436 | 677 | 1.458 | 2.384 |
| Caché: mismas notas y orden | 66 | 69 | 70 | 74 | 83 | 94 |
| Caché: solo la primera | 66 | 201 | 303 | 73 | 751 | 1.580 |
| Caché: ninguna | 194 | 305 | 432 | 669 | 1.439 | 2.219 |
| E0 en GPU, 32 / 16 / 8 bits | 86 / 87 / 88 | 87 / 87 / 88 | 88 / 89 / 90 | 91 / 92 / 93 | 102 / 102 / 105 | 116 / 117 / 119 |
| E0 desde RAM, 32 / 16 / 8 bits | 94 / 91 / 91 | 107 / 97 / 95 | 123 / 106 / 104 | 135 / 114 / 106 | 198 / 155 / 139 | 265 / 201 / 173 |

- **Si la caché ya tiene las mismas notas en el mismo orden, gana el prompt:** es de 18 a 22 ms más rápido que la memoria en la GPU.
- **Si solo coincide la primera, o ninguna, gana la memoria** cuando hay algo que volver a procesar: con k = 3 y notas de 1.000 tokens, 116 ms contra 1.580 y 2.219. La ventaja de la memoria es poder combinar notas guardadas por separado, no ser más rápida que una caché que acierta entera.
- **Comprimir no cuesta casi nada en la GPU** (3 ms como mucho) y **desde la RAM acelera**, porque hay menos que copiar: de 265 a 173 ms en el caso mayor.

| Nota | Texto | 32 bits | 16 bits | 8 bits, con escalas | Guardarla |
|---|---|---|---|---|---|
| 200 tokens | 897 bytes | 42,6 MB | 21,3 MB | 10,8 MB | 199 ms |
| 1.005 tokens | 4.567 bytes | 214,1 MB | 107,0 MB | 54,4 MB | 798 ms |

En 8 bits, una nota ocupa todavía unas 12.000 veces su texto.

**Límites.** Datos de desarrollo escritos por Claude, en pares que B acertaba con la nota corta: no confirman nada. El relleno no tiene relación con la pregunta y la frase clave es una sola entre muchas: es un caso duro, y una nota larga de verdad, toda sobre lo mismo, puede leerse mejor. Aquí la nota exacta siempre está: no se mide el fallo del selector.

### 2026-12-23 (UTC) — declaración previa: lectura de notas largas, ¿el modelo o el tipo de nota? (parte A, antes de medir)

Rama `exploracion/lectura-larga`, desde `exploracion/duelo-largo` (`5615056`, aprobado: todo recalculado y coincide). **Pregunta:** en el duelo largo, B bajó de 91,1 % a 57,7 % con 200 tokens y a 30,1 % con 1.000. ¿Lo arregla un modelo mayor, o una nota que trate de una sola cosa? Solo texto en el prompt, sin memoria interna. L4 de Colab, tope de 3 unidades para esta tarea. No se entrena nada. Los 160 pares del examen siguen **cerrados**.

**Notas de un solo tema** (`lectura_larga/un_tema.txt`). Para 60 de los 123 pares, sorteados con semilla, una nota por mitad que trata entera de lo que dice su frase clave: 10 frases escritas por Claude más la original, tal cual, en una posición al azar que es la misma en las dos mitades. Salen de 180 a 221 tokens con su envoltorio (media, 198; las mezcladas de 200, de 192 a 215).

- El resto cuenta la misma situación, sin nombrar ninguna opción ni decir qué elegir. Por código, no comparte ninguna palabra de contenido con las cuatro opciones; 31 coincidencias se reescribieron. Revisadas también a mano.
- **Aun así, el resto da pistas,** porque habla de lo mismo. Por eso se mide también la nota sin su frase original. A diferencia de las mezcladas, las dos mitades llevan textos distintos.

**Corridas**, segundo orden de opciones, solo la nota exacta en el prompt (B):

| Modelo | Notas |
|---|---|
| Gemma 2 2B it, float32 | de un tema, y la misma sin su frase original (60 pares). La corta y las mezcladas ya están medidas en el duelo largo, en la misma máquina oficial |
| Gemma 2 9B it, bfloat16, revisión `11c9b309` | corta, mezclada de 200 y mezclada de 1.000 (123 pares); de un tema, y la misma sin su frase original (60 pares) |

Los pesos de 9B se bajan en la VM de una copia abierta (`unsloth/gemma-2-9b-it`) para no enviar ningún token, y se exige que sus cuatro archivos tengan el SHA-256 de los de Google. La configuración es la de Google. El tokenizador es idéntico al de 2B, así que las dos leen los mismos tokens.

**Control, antes de lo demás en 9B; si falla, se para:** el relleno de las mezcladas de 200 y de 1.000 sin la frase clave da 0 pares correctos.

**Medidas.** % de pares con las dos mitades correctas (azar: 6,25 %) y acierto por pregunta. Bootstrap de 10.000 por pares, semilla 0. Diferencias pareadas en los mismos pares: 9B − 2B con cada nota; y, en los 60, la nota de un tema contra la mezclada de 200, contra la corta y contra ella misma sin su frase.

**Lecturas**, con 200 tokens y el valor puntual:

- **«Un modelo mayor lo arregla»:** 9B llega al 80 % de los 123 pares con la nota mezclada.
- **«Una nota de un solo tema lo arregla»:** 2B llega al 80 % de los 60 pares con ella. Son 60 pares: se da el intervalo y no se presenta como confirmación.
- Si no se cumple ninguna, se cierran las notas largas con estos modelos.

### 2026-12-23 (UTC) — lectura de notas largas: resultado (parte A)

L4 de Colab, 12,6 minutos en total y 0,53 unidades. 2B, pico de 10,6 GB; 9B cabe, con pico de 18,7 GB, y sus cuatro archivos de pesos tienen el SHA-256 de los de Google. **Control: pasa,** 0 de 123 pares con el relleno de 200 y 0 de 123 con el de 1.000. Resultados en `resultados/exploracion-lectura-larga/`; las cifras principales se recalcularon con un programa aparte y coinciden.

| Nota exacta en el prompt | Pares | 2B, pares correctos | 9B, pares correctos | 9B − 2B, puntos |
|---|---|---|---|---|
| Corta | 123 | 91,1 % [85,4; 95,9] | 94,3 % [89,4; 98,4] | +3,3 [−2,4; +8,9] |
| Mezclada, 200 tokens | 123 | 57,7 % [48,8; 66,7] | 78,0 % [70,7; 85,4] | +20,3 [+10,6; +29,3] |
| Mezclada, 1.000 tokens | 123 | 30,1 % [22,0; 38,2] | 59,3 % [50,4; 67,5] | +29,3 [+18,7; +39,8] |
| De un tema, 200 tokens | 60 | 91,7 % [85,0; 98,3] | 100 % (60 de 60) | +8,3 [+1,7; +15,0] |
| De un tema, sin su frase original | 60 | 78,3 % [66,7; 88,3] | 96,7 % [91,7; 100] | no declarada |

En los mismos 60 pares y con 2B, la nota de un tema supera a la mezclada de 200 por 33,3 puntos [+20,0; +46,7] y queda a la par de la corta: +1,7 [−8,3; +11,7]. Quitarle su frase original cuesta 13,3 puntos [+3,3; +23,3].

**Lecturas declaradas:**

- **«Un modelo mayor lo arregla»: no se cumple.** 9B se queda en 78,0 % (96 de 123; hacían falta 99). Falla por poco y el intervalo incluye el 80 %: ayuda mucho, sin llegar al umbral.
- **«Una nota de un solo tema lo arregla»: se cumple,** con 91,7 %. Son 60 pares: no es una confirmación.

**Lo que no se puede concluir.** El resto de la nota de un tema, sin la frase original, ya da 78,3 % en 2B y 96,7 % en 9B: aunque no nombra ninguna opción, cuenta la misma situación y basta casi siempre. La mejora puede venir de que la información está repetida por toda la nota, no de que el modelo encuentre mejor una frase. Lo que sigue fallando es encontrar un dato suelto entre frases de otros temas, y eso empeora con el largo también en 9B.

**Límites.** Datos de desarrollo escritos por Claude; en los 123 pares hay selección a favor de 2B, porque son pares que B acertaba con la nota corta. No se midió una nota de un tema de 1.000 tokens.

### 2026-12-23 (UTC) — 660 preguntas nuevas para el selector (parte B, sin entrenar)

**Motivo:** 576 de las 600 preguntas de entrenamiento no comparten palabras con su nota, y C perdió puntería en lo literal. Datos en `scripts/exploracion/entrenamiento_2/`, escritos por Claude; `entrenamiento2_datos.py` los arma y los comprueba. Las 600 originales no cambian. **No se entrenó nada y el examen sigue cerrado:** solo se compara por código y se cuentan choques.

| | Pedido | Hay |
|---|---|---|
| Literales | 240 en los 30 temas de siempre y 120 en los 15 nuevos | 360, 8 por tema |
| De deducir, en los 15 temas nuevos | 300, 20 por tema | 300 |
| De deducir sin palabras compartidas, por tema | 18 o más de 20 | 19 o 20 |
| Literales con trampa | la mitad o más | 320 de 360; en 299, la trampa es de otro tema |
| Notas con el molde «algo, y/pero algo más» | 30 % como mucho | 17,1 % |
| Palabras por nota | de 6 a 25 | de 6 a 25; mediana, 11 |
| Total con las anteriores | 1.260 | 1.260 |

- **En las literales,** las dos notas comparten con la pregunta al menos una palabra de contenido: la misma palabra, salvo el plural, no solo la raíz.
- **Trampa:** una nota de otra pregunta comparte con esta la misma palabra que ya comparten sus dos notas. El código las busca. Leídas a mano con su pregunta, se descartaron 7 que podían servir de respuesta (`trampas_descartadas.txt`) y el código buscó otra para esas preguntas.
- **Largos:** aunque el rango está cubierto, solo 36 de las 1.320 notas pasan de 20 palabras.

**Rechazos por palabras, por ronda.** Cada ronda corrige la anterior:

| Ronda | Preguntas | Con fallos de formato | Parecidas dentro | Con las 600 | Con el diagnóstico | Con el examen (conteo) |
|---|---|---|---|---|---|---|
| 1 | 240 | 55 | 4 | 43 | 1 | 22 |
| 2 | 540 | 122 | 3 | 10 | 0 | 4 |
| 3 | 660 | 29 | 9 | 6 | 0 | 1 |
| 4 | 660 | 0 | 1 | 3 | 0 | 0 |
| 5 | 660 | 0 | 0 | 0 | 0 | 0 |

**Por significado** (qwen3-embedding, coseno mayor que 0,90; en Colab): la primera pasada encontró 0 dentro del conjunto, 1 con el diagnóstico, 2 con las 600 y 0 con el examen. Corregidas las tres, la segunda da 0 en todo (`comprobacion.json`).

**Revisión a mano:** el código no detectó cuatro preguntas dañadas al corregir otras, ni varias frases flojas; se arreglaron al releer.

**Para revisar a ciegas:** `ciegas.json`, 80 preguntas al azar con semilla fija (40 literales y 40 de deducir), con sus dos notas y sus opciones. La clave va aparte.

**Límites.** Las escribió y las revisó Claude: falta la revisión a ciegas de otra persona. La trampa se define por una palabra compartida, y a veces con otro sentido («park», «Polish»).

### 2026-12-24 (UTC) — la prueba que falló en Colab: causa real y corrección

En la suite completa que se corrió en Colab (CPU) al cerrar la tarea anterior falló una prueba: `test_congelado_y_maquina.py::test_el_evaluador_comprueba_maquina_y_datos_antes_de_leer_a_nadie[pares]`.

**Corrección.** Se le dijo a Victor que faltaba el tokenizador de Gemma. **No era eso:** con el tokenizador puesto, la prueba volvió a fallar en Colab con el mismo error. Lo que faltaba en la VM era `BAAI/bge-base-en-v1.5`, el buscador del brazo C congelado. La última comprobación de la prueba exige que, con la máquina y los datos en regla, el evaluador llegue a leer; para eso carga ese modelo, y sin conexión no lo encuentra.

**Comprobado en Colab (CPU)** con `bge-base-en-v1.5` en la revisión del congelado (`a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`) y sus seis archivos con el mismo SHA-256 que en el Mac: 51 pasan y 2 se omiten. No era un fallo del código ni toca ningún resultado.

### 2026-12-24 (UTC) — selector de notas, paso 4: C entrenado con 1.260 preguntas (declarado antes de entrenar)

**Pregunta:** si la receta de C mejora con las 660 preguntas nuevas, que traen las literales que casi no había. Código: `correr_selector4.py`, `palabras.py` y `selector4_analisis.py`; salida en `resultados/exploracion-selector-4/`. El examen de 160 pares sigue cerrado. L4 de Colab, 5 unidades como máximo en todo el encargo, medidas por el tiempo de las sesiones propias.

**Partes.** Las cinco del paso 3 se conservan tal cual, con sus memorias. Los 15 temas nuevos se reparten 3 por parte (semilla 20261230) y las literales de los temas viejos van a la parte de su tema. `partes.json` queda subido con esta declaración.

**Medidas: 2.520 por selector y semilla.** Las 1.200 de siempre, más dos memorias nuevas de 200 notas por parte: una nota de cada una de sus 132 preguntas nuevas (la otra memoria lleva la opuesta) y 68 ajenas. Las preguntas de siempre se buscan solo en sus memorias de siempre, y las nuevas, en las nuevas.

**Selectores:**

- **Marca:** qwen3-embedding sin entrenar.
- **C:** los pesos guardados del paso 3, época 10, semillas 0, 1 y 2, sin reentrenar. Se exige su SHA-256 y que repita los puestos en las 1.200 de siempre (3.600 con las tres semillas). A la marca se le exige lo mismo. Si algo cambia, se para.
- **D:** la receta exacta de C, desde Gemma original, con las 1.260 preguntas menos las de la parte medida (1.008). Semillas 0, 1 y 2; épocas 0, 1, 2, 4, 6 y 10. La época de cada parte se elige con las otras cuatro: más medidas entre las 3 primeras, luego puesto 1, luego entre 10, luego la más temprana. Cada pregunta entra en un lote con una sola de sus dos notas, así que la opuesta nunca es un negativo.
- **Palabras, sin modelo:** suma de ln(200 / notas que llevan la palabra) de las palabras de contenido compartidas, contadas en las 200 notas de esa memoria. «Palabra de contenido» y «la misma palabra» son las de la definición de literal: sin palabras vacías y sin contar el plural.
- **C+palabras y D+palabras:** 1/(10+puesto) del selector más 0,25/(10+puesto) de palabras, con las 10 primeras de cada lista. Palabras solo aporta notas con puntaje mayor que 0. El 0,25 no se ajusta.

**Detalles que el encargo no fijaba:** los empates van en contra también en la lista de palabras: las notas empatadas reciben todas el puesto de la última, y si ese puesto pasa de 10 no aportan. Las preguntas viejas y las nuevas se codifican en lotes separados, para que las viejas pasen por los mismos lotes que en el paso 3. En los totales, las 600 de siempre cuentan como literales si comparten alguna palabra con alguna de sus notas (24) y como de deducir si no (576).

**Medidas:** puesto 1, entre 2, entre 3 y entre 10, en total (1.260 preguntas), literales (384), de deducir (876), viejas (600), nuevas (660), literales nuevas (360) y de deducir nuevas (300). Cada pregunta vale el promedio de sus dos memorias y sus semillas. Diferencias pareadas; 10.000 remuestreos por pregunta, semilla 0.

**Lecturas:**

1. **«Más datos ayudan»:** D − C, entre 3 y en el total, con el intervalo por encima de 0. **Si no se cumple, se para ahí.**
2. **«D arregla lo literal»:** en las literales nuevas, D pierde como mucho 5 puntos contra la marca en el puesto 1. Valor puntual.
3. **Se añade palabras al sistema final** solo si, contra D solo, gana 5 puntos o más en el puesto 1 de las literales nuevas y pierde 2 o menos entre 3 en las de deducir nuevas. Valor puntual.

**Sistema final, solo si se cumple la primera.** D con las 1.260 preguntas, tres semillas, época igual a la mediana de las cinco elegidas, con o sin palabras según la tercera. La elección se confirma y se sube antes de seguir. Después, una sola vez sobre los pares del diagnóstico: el selector contra C y contra la marca; y la respuesta en los 123 pares del duelo corto, con las 2 primeras notas de la semilla 0, en el prompt y en la memoria E0. Referencia: prompt 48,0 y E0 50,4. Se repiten además B y E0 con la nota exacta, que no dependen del selector: tienen que elegir lo mismo que en el duelo en el 99 % de las preguntas. El hueco común sigue la regla del duelo, la nota más larga entre las 3 primeras, y con otras notas puede dar otro número.

**Límites conocidos de antemano.** Las preguntas, las notas y las trampas las escribió Claude. La ventaja de D puede venir de haber más preguntas, más temas o preguntas literales: este diseño no lo separa. Las trampas se buscaron entre las 1.260 preguntas, y muchas quedan en otra parte: solo en 73 de las 720 medidas literales nuevas está la suya en la memoria, aunque en 633 hay alguna otra nota que comparte una palabra con la pregunta. La definición de literal y la de palabras son la misma, lo que favorece a palabras en esas preguntas. Los pares del diagnóstico son desarrollo muy visto: no confirman nada.

### 2026-12-24 (UTC) — resultados del paso 4: «más datos ayudan» se cumple; lo literal no llega y la respuesta no mejora

Tablas completas en `resultados/exploracion-selector-4/RESULTADOS.md`. Las lecturas y las épocas se recalcularon con un guion aparte, desde los registros: coinciden.

**Controles.** La marca repite los 1.200 puestos del paso 3 y C los 3.600 de sus tres semillas, con el SHA-256 correcto en los 15 archivos. En la respuesta, B y E0 con la nota exacta eligen lo mismo que en el duelo en las 246 preguntas.

**Validación cruzada, en %: puesto 1 / entre 2 / entre 3 / entre 10**

| Selector | Total (1.260) | Literales nuevas (360) | De deducir nuevas (300) |
|---|---|---|---|
| Marca | 28,8 / 33,9 / 37,9 / 53,5 | 85,4 / 92,5 / 95,8 / 99,6 | 1,0 / 4,5 / 6,5 / 22,3 |
| C | 35,6 / 45,6 / 52,6 / 73,1 | 76,2 / 86,7 / 91,8 / 98,9 | 9,6 / 16,6 / 22,4 / 48,1 |
| D | 38,8 / 49,9 / 57,0 / 77,7 | 79,7 / 89,7 / 93,7 / 98,9 | 14,1 / 22,9 / 30,1 / 60,1 |
| Palabras | 21,7 / 24,7 / 25,5 / 29,1 | 75,7 / 85,7 / 87,6 / 99,6 | 0,0 / 0,0 / 0,2 / 0,3 |
| C+palabras | 36,4 / 46,3 / 52,9 / 73,1 | 86,3 / 93,3 / 96,4 / 98,9 | 6,6 / 14,1 / 20,1 / 48,1 |
| D+palabras | 38,9 / 50,1 / 57,0 / 77,7 | 88,3 / 95,5 / 97,4 / 98,9 | 10,3 / 19,8 / 26,9 / 60,1 |

**Lecturas declaradas:**

1. **«Más datos ayudan»: se cumple.** D − C, entre 3 y en el total: +4,5 [+3,3; +5,6].
2. **«D arregla lo literal»: no se cumple.** D − marca, puesto 1 en las literales nuevas: −5,7 [−9,1; −2,5]; el límite era −5. C perdía 9,2: mejora, sin llegar.
3. **Palabras no se añade.** Gana 8,7 en el puesto 1 de las literales nuevas (pedía 5), pero pierde 3,2 entre 3 en las de deducir nuevas (se admitían 2).

**Elección, subida antes de abrir el diagnóstico (`b983569`):** D con las 1.260 preguntas, época 10 (la elegida en las cinco partes), sin palabras.

**Pares del diagnóstico, una sola vez.** Entre 3: D 72,6 %, C 66,9 % y marca 56,2 %. D − C: +5,7 [+2,5; +9,0] entre 3 y +5,9 [+3,1; +8,8] en el puesto 1. En los 70 pares con palabras compartidas, D queda a 6,0 puntos de la marca en el puesto 1 [−13,8; +2,1]; C, a 14,7.

**Respuesta en los 123 pares, con las 2 primeras notas de la semilla 0:**

| Corrida | Sistema final | Duelo corto (con C) | Diferencia |
|---|---|---|---|
| Prompt | 42,3 % | 48,0 % | −5,7 [−14,6; +2,4] |
| Memoria E0 | 49,6 % | 50,4 % | −0,8 [−7,3; +5,7] |

**El mejor selector no mejoró la respuesta.** D trae la nota exacta en las dos mitades en 66 pares, y C en 58, pero no hay más pares correctos. Mirado después, sin haberlo declarado, en las 246 preguntas del prompt (169 aciertos con C y 163 con D):

| La nota exacta está entre las 2 | Preguntas | Aciertos con C | Aciertos con D |
|---|---|---|---|
| Solo con D | 25 | 14 | 24 |
| Solo con C | 13 | 11 | 4 |
| Con los dos | 136 | 116 | 111 |
| Con ninguno | 72 | 28 | 24 |

D gana 10 aciertos donde trae la nota y C no, y pierde 7 donde pasa lo contrario. Los otros 9 los pierde donde los dos la traen o no la trae ninguno: ahí solo cambian las demás notas o su orden. Los intervalos incluyen el 0, así que tampoco se puede decir que empeore.

**Otras observaciones, sin declarar.** E0 supera al prompt con las notas de D en 7,3 puntos [+0,8; +13,8]. La época 10 era la última de la lista y salió elegida en las cinco partes, pero de la 6 a la 10 el puesto 1 en las literales nuevas baja de 82,5 a 79,7.

**Límites.** Los declarados. Además, el hueco común de E0 fue de 29 y en el duelo de 31, porque la regla depende de las notas elegidas. Los pares del diagnóstico son desarrollo muy visto: no confirman nada.

**Pesos** en `memoria-interna-pesos/selector-4/`, fuera del repo: 75 de la validación y 3 finales, comprobados contra los SHA-256 de `corridas/` y `eleccion.json`.

**Suite completa en Colab (CPU),** con el tokenizador y `bge-base-en-v1.5` puestos: 660 pasan, 67 se omiten y ninguna falla. Linter limpio.

**Gasto, por el tiempo de las sesiones propias:** la L4 estuvo abierta 3.203 s a 2,73 unidades por hora, 2,43 unidades. Las tres sesiones de CPU (dos para la prueba y una para la suite) suman menos de 0,1 a 0,26 por hora. Total, unas 2,5 de 5.

### 2026-12-24 (UTC) — examen final con los 160 pares (declarado antes de abrirlo)

**Qué se hace:** abrir **una sola vez** los 160 pares del examen con el sistema elegido en el paso 4. No se entrena ni se ajusta nada. Código: `correr_final.py` y `final_analisis.py`; salida en `resultados/exploracion-examen-final/`. L4 de Colab, 3 unidades como máximo.

**Sistema final, fijo:** `D-final-s0` (SHA-256 `9229bd23…`, el de `eleccion.json`), sin palabras, sus 2 primeras notas, en memoria E0. No se cambia de semilla, de número de notas ni de formato, salga lo que salga.

**Corridas,** todas en la misma L4, con los 160 pares, las dos personas espejo y el segundo orden de opciones de `f3cb5d8`:

| Corrida | Qué lleva |
|---|---|
| B | la nota exacta en el prompt |
| C, E | las congeladas, tal cual, con la clase del examen anterior |
| M | sistema final |
| P | las mismas 2 notas de M, en el mismo orden, en el prompt |
| Q | las 2 primeras de qwen3-embedding sin entrenar, en el prompt: el rival simple |
| M-sin | M quitando la nota exacta de la memoria antes de buscar |
| E0-1-justo | la nota exacta en memoria con el hueco de su largo: control |

El hueco de M y de M-sin sigue la regla del duelo: la nota más larga entre las 3 primeras de D en todas las preguntas del conjunto. Cada nota se puntúa sola, así que quitar la exacta antes de buscar equivale a saltársela en la lista.

**Ensayo, antes de abrir.** El mismo programa, en la misma VM, con los 123 pares del diagnóstico. Tiene que repetir en el 99 % o más de las preguntas las opciones guardadas de B, C, P y M. Se exige lo mismo, aunque el encargo no lo pedía, a E, a E0-1-justo y a las 2 primeras notas de D y de qwen3-embedding; Q no tiene opciones guardadas y esa es su comprobación. Antes se comprueba que Gemma, qwen3-embedding y bge-base están en la VM en su revisión y con su SHA-256. Si algo falla, se para sin abrir nada.

**Apertura.** `ABIERTO.json` se escribe antes de medir. Si la VM se cae, se reanuda lo que falte; lo ya medido no se repite. En una VM nueva hay que volver a pasar el ensayo.

**Medidas.** Principal: % de pares con las dos mitades correctas. Además, acierto por pregunta. Diferencias pareadas, 10.000 remuestreos por pares, semilla 0. Descriptivo: % de preguntas y de pares en que D y qwen3-embedding traen la exacta en el puesto 1 y entre 2, y el acierto con y sin ella; aparte, con y sin palabras compartidas (como en los pasos anteriores: si alguna de las dos notas del par comparte palabras con la pregunta).

**Validez, primero.** Si falla alguna, el examen no vale y no se repite:

1. B llega al 70 % de los pares.
2. M-sin da 15 % o menos.
3. E0-1-justo elige lo mismo que B en el 99 % o más de las preguntas.

**Lecturas,** sobre los pares. «Gana»: 10 puntos o más con el intervalo por encima de 0. «Pierde»: lo contrario. Lo demás: «sin diferencia demostrada».

1. **Principal, M contra C:** ¿el sistema nuevo supera al buscador original con prompt?
2. **M contra Q:** ¿supera a un buscador moderno sin entrenar?
3. **M contra E:** ¿cuánto mejoró la memoria interna?
4. **M contra P:** ¿memoria o prompt, con las mismas notas?

Son cuatro comparaciones, **sin corregir**. Se hacen todas dentro de esta corrida; los números de la A100 quedan solo como referencia.

**Límites.** Es la segunda vez que se usan estos pares: ya se corrieron con C y E. Las preguntas y las notas las escribió Claude. La mayoría de las notas comparte palabras con su pregunta.

### 2026-12-24 (UTC) — resultados del examen final: vale, y el sistema nuevo gana al original

Tablas en `resultados/exploracion-examen-final/RESULTADOS.md`. Los conteos, las diferencias y los intervalos se recalcularon con un guion aparte, desde los registros: coinciden.

**Ensayo, antes de abrir.** Repite lo guardado sin ninguna diferencia: B, C, E, M, P y E0-1-justo, 246 de 246 opciones cada una; las 2 primeras notas de D y de qwen3-embedding, 320 de 320. Los tres modelos, en su revisión y con su SHA-256. El examen se abrió una sola vez (`ABIERTO.json`, 14:15:59 UTC), en la misma VM y sin interrupciones.

**Validez: las tres condiciones pasan.** B llega al 90,6 % de los pares, M-sin da 8,1 % y E0-1-justo elige lo mismo que B en las 320 preguntas.

| Corrida | Pares correctos | Acierto por pregunta |
|---|---|---|
| B, la nota exacta en el prompt | 90,6 % (145 de 160) | 95,0 % |
| C, congelada | 47,5 % (76) | 71,6 % |
| E, congelada | 15,0 % (24) | 39,1 % |
| **M, sistema final** | **62,5 % (100)** | **80,3 %** |
| P, las notas de M en el prompt | 58,1 % (93) | 78,4 % |
| Q, qwen3-embedding y prompt | 50,0 % (80) | 71,2 % |
| M-sin | 8,1 % (13) | 32,8 % |
| E0-1-justo | 90,6 % (145) | 95,0 % |

**Lecturas declaradas,** en pares. Son cuatro comparaciones, sin corregir:

1. **Principal, M contra C: M gana.** +15,0 [+5,6; +24,4].
2. **M contra Q: M gana.** +12,5 [+2,5; +22,5].
3. **M contra E: M gana.** +47,5 [+37,5; +56,9].
4. **M contra P: sin diferencia demostrada.** +4,4 [−1,9; +10,6].

**Descriptivo.** D trae la nota exacta entre las 2 primeras en el 91,2 % de las preguntas y en las dos mitades del 85,0 % de los pares; qwen3-embedding, en el 80,9 % y el 70,6 %. M acierta el 84,9 % de las preguntas cuando la trae y el 32,1 % cuando no. En 148 de los 160 pares alguna de las notas comparte palabras con la pregunta; los que no comparten son solo 12.

**Límites.** Es la segunda vez que se usan estos pares: ya se corrieron con C y E. Las preguntas y las notas las escribió Claude. La mayoría de las notas comparte palabras con su pregunta.

**Gasto, por el tiempo de la sesión propia:** la L4 estuvo abierta 992 s a 2,73 unidades por hora, unas 0,75 de las 3.

**Suite completa en Colab (CPU):** 671 pasan, 67 se omiten y ninguna falla. Linter limpio. Esa sesión duró unos 10 minutos a 0,26 por hora, menos de 0,05 unidades; con la L4, el total es de unas 0,8 de 3.

### 2026-12-24 (UTC) — declaración: el sistema final en español

**Los 160 pares del examen final quedan gastados:** no se usan más, ni para ajustar ni para medir. Aquí se usa el banco del diagnóstico.

**Pregunta.** ¿El sistema final funciona en español, sin tocarlo? No se entrena ni se ajusta nada, y los textos quedan fijos antes de medir.

**Textos.** `scripts/exploracion/espanol/candidatas.json`: los 160 pares y las 40 notas de relleno, en español de Colombia. Mismos identificadores, mismo índice de opciones, mismo reparto entre las dos personas espejo y mismo orden de opciones. La traducción la hizo Claude. En algunos casos se adaptó el contenido para que la pregunta tuviera sentido en español: por ejemplo, los subtítulos «en inglés» pasan a «en español», las clases de inglés para la familia refugiada pasan a ser de español y la inmersión en español pasa a ser un curso para enseñarlo. Una comprobación automática exige que ninguna nota comparta palabras de contenido con su opción correcta. Para revisar a ciegas: `ciegas.md`, 40 pares al azar con semilla 20261224; la clave va aparte.

**Palabras compartidas.** Se recalculan en español con la misma regla del inglés (misma raíz, o una raíz de 4 letras o más que empieza a la otra), con raíces y palabras vacías propias del español. Alguna de las dos notas comparte palabras con la pregunta en 70 de los 160 pares.

**Corridas.** D-final-s0 (se comprueba su SHA-256), sus 2 primeras notas, memoria E0, y la misma plantilla, que sigue en inglés. L4 de Colab.

- Selección, 160 pares: D y qwen3-embedding sin entrenar.
- Respuesta, 123 pares: B, M, P, Q, M-sin y E0-1-justo. C no se corre: su buscador es solo de inglés.

El hueco de la memoria sigue la regla del duelo, recalculada con las notas en español. Referencia: los mismos pares en inglés, medidos en la L4 durante el ensayo del examen final (`resultados/exploracion-examen-final/ensayo/`).

**Medidas.** Pares con las dos mitades correctas y acierto por pregunta. Nota exacta en el puesto 1 y entre 2, 3 y 10, por preguntas y por pares. Todo en total, con y sin palabras compartidas. Diferencias pareadas español − inglés, 10.000 remuestreos por pares, semilla 0.

**Controles.** E0-1-justo elige lo mismo que B en el 99 % o más; M-sin da el 15 % o menos de los pares.

**Lecturas,** con el valor puntual salvo que se diga. En la selección se lee el % de preguntas, como en el paso 4; el de pares se reporta al lado.

1. **«Gemma lee español»:** B llega al 80 % de los pares.
2. **«El selector aguanta»:** D, entre 2, pierde como mucho 5 puntos contra el inglés.
3. **«Sigue ganando a qwen»:** D − qwen, entre 2, con el intervalo por encima de 0.

**Límites.** Los 123 pares se eligieron porque B los acertaba en inglés: que B baje algo en español es esperable. Los textos, en los dos idiomas, los escribió Claude, y la traducción está por revisar.

**Tope:** 2 unidades de Colab.

### 2026-12-24 (UTC) — herramienta para la prueba con personas

`scripts/exploracion/correr_personas.py`, con la plantilla y la guía en `scripts/exploracion/personas/`. No se ha pedido ni leído ninguna nota real.

- **Privacidad.** Las notas viven fuera del repo. El programa corre sin red (cualquier intento de conexión falla), con toda la salida normal y de errores callada, y solo muestra identificadores, conteos y porcentajes. De un error salen su tipo y la línea de código, nunca el mensaje. Las pruebas usan palabras inventadas y comprueban que no aparezcan en pantalla, en errores ni en lo guardado.
- **Regla para Claude** en `CLAUDE.md` y bloqueo en `.claude/settings.json`. El bloqueo cubre las herramientas de lectura y los comandos que nombran la carpeta, en sesiones abiertas en este repo; no cubre un programa que abra los archivos por su cuenta.
- **Medida.** Las seis corridas del español (B, M, P, Q, M-sin y E0-1-justo), con las mismas reglas. El orden de las opciones lo pone el programa, para que la letra correcta se reparta por igual.

**Ensayo en el Mac (M5, 16 GB), Gemma en bfloat16 y en su GPU;** en la L4 va en float32, que en el Mac no cabe.

| | |
|---|---|
| Persona inventada: 70 notas, 35 preguntas, seis corridas | 60 s en total |
| Pico de memoria del proceso | 6,3 GB |
| Mismas 2 notas que en la L4, 20 preguntas en inglés | D 20 de 20, qwen3-embedding 20 de 20 |
| Misma opción que en la L4, mismas 20 | M, P, Q y M-sin 20 de 20; B y E0-1-justo 19 de 20 |

Con la persona inventada, E0-1-justo elige lo mismo que B en 34 de 35 (97,1 %): en bfloat16 el control del 99 % no se cumple con tan pocas preguntas en cuanto cambia una. Los aciertos de esa persona no son un resultado: la escribió Claude para probar el programa y nadie revisó sus preguntas.

### 2026-12-24 (UTC) — el español corre en la primera GPU que asigne Colab, declarado antes de medir

Colab lleva más de dos horas sin dar una L4 (503). No se ha medido nada en español. Por decisión de Victor de buscar otra GPU:

- **Corre en la primera que asigne Colab entre L4, A100 y G4 (RTX PRO 6000).** Selección y respuesta, en esa misma GPU. La T4 sigue excluida. Es la única corrida y su resultado es el definitivo.
- CUDA, torch y las cinco versiones siguen teniendo que ser las oficiales. En el código solo cambia ese control de la máquina, en `correr_espanol.py`; textos, sistema, medidas, controles y lecturas quedan igual.
- **Tope:** las mismas 2 unidades. El freno se calcula con la tarifa de la GPU asignada.
- **Límite:** la referencia en inglés es de la L4. Si toca otra GPU, la diferencia español − inglés incluye el cambio de máquina. Entre la A100 y la L4, A, B y E0-1-justo eligieron lo mismo en el 99 % o más de 246 preguntas; con la G4 no hay ninguna comparación.

**Intento fallido, 19:16 UTC.** Colab dio una L4, pero `buscar` falló antes de cargar un modelo: pedía `dispositivo()` al módulo equivocado. No se midió nada y la sesión se cerró sola. Se corrige esa llamada (la misma del examen final) y se añade una prueba que recorre `buscar` y `correr` de punta a punta con modelos diminutos. Gasto: 417 s a 2,73 unidades por hora, 0,32. El freno del siguiente intento baja a 1,55 unidades para respetar el tope de 2.

### 2026-12-24 (UTC) — resultados: el sistema final en español

**Corrida única, en una L4** (la GPU oficial, así que el límite por cambio de máquina no aplica), con el commit `d76cb42`. Tablas completas en `resultados/exploracion-espanol/RESULTADOS.md`; las cifras principales se recalcularon aparte desde los registros y coinciden.

**Controles: pasan.** E0-1-justo elige lo mismo que B en 246 de 246 preguntas; M-sin da 3,3 % de los pares.

**Lecturas: no se cumple ninguna de las tres.**

| Lectura | Resultado | |
|---|---|---|
| Gemma lee español (B, 80 % de los pares) | 69,9 % [61,8; 78,0]; en inglés, 91,1 % | no |
| El selector aguanta (D, entre 2, pierde 5 puntos o menos) | 44,1 % contra 66,2 %: −22,2 [−28,8; −15,9] | no |
| Sigue ganando a qwen (D − qwen, entre 2, intervalo sobre 0) | +0,3 [−6,6; +7,2]; en inglés, +14,7 [+9,1; +20,3] | no |

| 123 pares | Pares, español | Pares, inglés | Diferencia | Preguntas, español | Preguntas, inglés |
|---|---|---|---|---|---|
| B | 69,9 % | 91,1 % | −21,1 [−29,3; −13,0] | 83,7 % | 95,5 % |
| M | 29,3 % | 49,6 % | −20,3 [−30,1; −10,6] | 54,5 % | 68,3 % |
| P | 28,5 % | 42,3 % | −13,8 [−23,6; −3,3] | 53,3 % | 66,3 % |
| Q | 27,6 % | 39,0 % | −11,4 [−21,1; −1,6] | 50,4 % | 61,4 % |
| M-sin | 3,3 % | 4,1 % | −0,8 [−4,9; +3,3] | 31,7 % | 28,0 % |
| E0-1-justo | 69,9 % | 91,1 % | −21,1 [−29,3; −13,0] | 83,7 % | 95,5 % |

- **Fallan las dos piezas.** D pierde más que qwen (−22,2 contra −7,8 puntos entre 2). Con palabras compartidas gana qwen por 19,3 puntos [10,7; 27,9]; sin ellas gana D por 15,6 [6,7; 24,4].
- **Sin declarar, solo descriptivo:** cuando D trae la nota exacta entre las 2, M acierta el 79,8 % de las preguntas en español (n = 114) y el 88,8 % en inglés (n = 161); cuando no la trae, 32,6 % y 29,4 %. M − P en español: +1,2 puntos de preguntas [−2,8; +4,9].
- **Límites.** Los 123 pares se eligieron porque B los acertaba en inglés. La traducción es de Claude y está por revisar a ciegas: una parte de la caída puede venir de los textos. La plantilla y la instrucción de qwen siguen en inglés. Los intervalos no están corregidos por comparaciones múltiples.
- **Corrección tras medir:** el informe decía que el inglés de B era «100 % por construcción o casi». Es 91,1 %, porque los pares se eligieron con el primer orden de opciones y aquí se usa el segundo. Solo cambia esa frase.

**Pruebas.** Suite completa en Colab, en CPU, sobre `dc22741`: 697 pasan, 67 se omiten, 0 fallan. Después solo cambiaron archivos del español, y sus 8 pruebas pasan.

**Gasto, por el tiempo de las sesiones propias:** dos L4, 417 s (intento fallido) y 550 s, a 2,73 unidades por hora: 0,73. Con la suite en CPU, unas 0,77 de las 2.

### 2026-12-24 (UTC) — declaración: ¿qué arregla la lectura en español?

Escrito antes de medir. La traducción al español se revisó a ciegas y pasó (80 de 80, y 56 de 56 en los otros 28 pares que B falló): el problema es la lectura, no los textos. No se entrena nada, no se cambian los textos en español y no se tocan los 160 pares del examen final. La prueba con personas queda en espera.

**Lectura.** Solo B, la nota exacta en el prompt, en los 123 pares y con el mismo segundo orden de opciones. La base no se repite: Gemma 2 2B con textos en español y plantilla en inglés, 69,9 % de los pares; todo en inglés, 91,1 %.

| Salida | Modelo | Textos | Plantilla |
|---|---|---|---|
| L1 | Gemma 2 2B, float32 | español | español |
| L2 | Gemma 2 2B, float32 | notas, preguntas y opciones traducidas al inglés por `Helsinki-NLP/opus-mt-es-en` (`c96e2c53`) | inglés |
| L3 | `google/gemma-4-E2B-it` (`4adf1574`), bfloat16 | español; y los originales en inglés, como referencia | la del mismo idioma |
| L4 | `google/gemma-4-E4B-it` (`4ecc2ba6`), bfloat16 | igual que L3 | igual que L3 |

**Plantilla en español,** la única que se prueba; traduce `asistente-a` pieza por pieza:

- `You are my personal assistant.` → `Eres mi asistente personal.`
- `I told you earlier: "…"` → `Te dije antes: "…"`
- `Which one would you recommend for me? Answer with a single letter.` → `¿Cuál me recomendarías? Responde con una sola letra.`

**Traductor.** Cada nota, cada pregunta y cada opción entra sola, sin muestreo, con la búsqueda en haz que trae el modelo. No se corrige nada a mano ni se usan los originales en inglés. Pide `sentencepiece`, que no está en las versiones fijadas: corre en un entorno aparte, con todo lo demás igual. El entorno oficial no cambia.

**Gemma 4.** Carga con la versión fijada de transformers. El mismo texto, en un turno de usuario de su propio formato de chat y sin razonamiento. En todas las salidas se guarda cuánta probabilidad suman A, B, C y D sobre todo el vocabulario.

**L2, el sistema entero** con los textos traducidos: selección en los 160 pares, con D-final-s0 y qwen3-embedding; respuesta en los 123, con M, P y Q.

**Control.** Cada salida sin ninguna nota tiene que dar 0 pares correctos.

**Medidas.** Pares correctos y acierto por pregunta; nota exacta en el puesto 1, entre 2, 3 y 10. Diferencias pareadas contra la base en español y contra el inglés, bootstrap de 10.000 por pares, semilla 0. Tiempo por respuesta, tiempo de traducir una nota y una pregunta con sus cuatro opciones (medianas), y pico de memoria de la GPU.

**Lecturas,** con el valor puntual:

1. **«Lee español»:** la salida llega al 80 % de los pares. Se dice para L1, L2, L3 y L4; en las dos últimas, con todo en español.
2. **«Traducir basta»:** L2 lee español y D, entre 2, pierde como mucho 5 puntos de preguntas contra el inglés.

Si ninguna llega al 80 %, se dice y se para.

**Límites.** Los 123 pares se eligieron porque Gemma 2 2B los acertaba en inglés, y eso la favorece frente a Gemma 4. Los textos en español salieron del inglés: devolverlos al inglés puede ser más fácil que traducir a una persona real. Son pares de desarrollo muy vistos, y varias comparaciones sin corregir.

**Para revisar:** `revisar_traduccion.md`, 40 pares al azar con semilla fija, el español al lado de lo que dio el traductor.

**Ensayo técnico.** Antes de la L4 se comprueba en una CPU de Colab que el traductor y Gemma 4 E2B cargan y contestan, con frases que no son del banco. No es una medida.

**Tope:** 2 unidades de Colab, en una L4.

### 2026-12-24 (UTC) — resultados: ¿qué arregla la lectura en español?

**Corrida única, en una L4,** con el commit `df4e418`. Tablas completas en `resultados/exploracion-leer-espanol/RESULTADOS.md`; las cifras se recalcularon aparte desde los registros y coinciden. Las dos Gemma 4 cargaron con las versiones fijadas; solo el traductor usó un entorno aparte, que añade `sentencepiece`.

**Control: pasa.** Sin nota, 0 pares correctos en las seis combinaciones.

**Lecturas.** Solo L4 lee español.

| Lectura | Pares correctos | |
|---|---|---|
| L1 lee español | 74,0 % [65,9; 81,3] | no |
| L2 lee español | 63,4 % [54,5; 71,5] | no |
| L3 lee español | 77,2 % [69,9; 84,6] | no |
| L4 lee español | 90,2 % [84,6; 95,1] | **sí** |
| Traducir basta | L2 no lee español; D, entre 2, −17,5 [−22,8; −12,2] contra el inglés | no |

| Salida | Pares, contra la base en español (69,9 %) | Pares, contra el inglés (91,1 %) | Preguntas | Suman A, B, C y D (media; mínimo) | Por respuesta | Pico de GPU |
|---|---|---|---|---|---|---|
| L1 | +4,1 [−1,6; +9,8] | −17,1 [−25,2; −8,9] | 86,2 % | 48,0 %; 2,0 % | 81 ms | 10,6 GB |
| L2 | −6,5 [−15,4; +2,4] | −27,6 [−36,6; −17,9] | 79,3 % | 86,0 %; 0,1 % | 83 ms | 10,6 GB |
| L3, español | +7,3 [−1,6; +16,3] | −13,8 [−22,0; −5,7] | 87,8 % | 100,0 %; 99,9 % | 85 ms | 10,3 GB |
| L3, inglés (87,0 %) | +17,1 [+7,3; +26,8] | −4,1 [−11,4; +2,4] | 92,7 % | 100,0 %; 99,7 % | 84 ms | 10,3 GB |
| L4, español | +20,3 [+11,4; +29,3] | −0,8 [−7,3; +5,7] | 94,7 % | 99,3 %; 34,6 % | 102 ms | 15,9 GB |
| L4, inglés (96,7 %) | +26,8 [+17,9; +35,8] | +5,7 [+0,8; +11,4] | 98,0 % | 100,0 %; 98,1 % | 101 ms | 15,9 GB |

- **L2, sistema entero:** M 29,3 %, P 26,0 % y Q 22,0 % de los pares; contra el español sin traducir, +0,0, −2,4 y −5,7, con los tres intervalos cruzando el 0. D, entre 2, 48,8 % de las preguntas (44,1 % sin traducir, 66,2 % en inglés); qwen, 45,9 %.
- **Traducir:** 185 ms por nota y 394 ms por pregunta con sus cuatro opciones (medianas, en la L4).
- **Gemma 2 no siempre responde con la letra.** En L1 el token más probable es una letra solo en el 51,6 % de las preguntas; en las demás empieza una frase («La», «The»). El acierto se mide, como siempre, por la letra más probable de las cuatro.
- **Sin declarar, solo descriptivo:** L4 − L3, en español, +13,0 puntos de pares [+5,7; +20,3]. Cada Gemma 4 pierde contra sí misma en inglés: L3, −9,8 [−18,7; −0,8]; L4, −6,5 [−11,4; −1,6].
- **Límites:** los declarados. Además, Gemma 2 corre en float32 y Gemma 4 en bfloat16, así que tiempos y memoria no comparan solo los modelos. L4 se midió con la nota exacta en el prompt: no dice nada de elegir notas ni de la memoria interna.

**Para revisar:** `resultados/exploracion-leer-espanol/revisar_traduccion.md`.

**Pruebas.** Suite completa en Colab, en CPU, sobre `df4e418`: 704 pasan, 67 se omiten, 0 fallan.

**Gasto, por el tiempo de las sesiones propias:** L4, 1.161 s a 2,73 unidades por hora, 0,88; CPU, menos de 10 minutos, 0,04. Total, unas 0,92 de las 2.

### 2026-12-24 (UTC) — declaración: ¿funciona la memoria interna en Gemma 4 E4B?

Escrito antes de medir. Traducir queda descartado y E2B queda como plan B. No se entrena nada, no se tocan los 160 pares del examen final y la prueba con personas sigue en espera.

**La memoria en Gemma 4.** `google/gemma-4-E4B-it` (`4ecc2ba6`), bfloat16, en `scripts/exploracion/memoria_gemma4.py`. La función de atención es la congelada, sin cambios; lo nuevo es de dónde lee cada capa.

- Se guardan las llaves y los valores de las 24 primeras capas, una sola vez. Las 18 últimas leen la memoria de la última capa propia de su tipo: la 22 (deslizante) o la 23 (completa), contando desde 0.
- Cabezas de 256 en las deslizantes y de 512 en las completas. Escala 1,0 y sin softcap en la atención.
- Las máscaras de los dos tipos de capa se construyen aparte y se pasan hechas. La última fila se pide con un tensor, para que las capas que reutilizan reciban la secuencia completa.
- Cada nota se guarda en una pasada propia, después del encabezado del chat. Partir el turno de chat en encabezado, notas y pregunta da los mismos tokens que el prompt entero en las 246 preguntas; el programa lo comprueba en cada una.
- Una nota en memoria no la limita la ventana de 512 de las capas deslizantes. Aquí ningún prompt se acerca a ese largo.

**Pruebas con un Gemma 4 diminuto, en float64:** una nota en memoria da los logits del prompt (diferencia menor que 1e-9); con memoria vacía no cambia nada (en float32 y bfloat16, bit a bit contra el original); cada capa que reutiliza lee la memoria de su fuente, y si se le cambia, se nota.

**Parte A, en la L4.** 123 pares, 246 preguntas, el mismo segundo orden de opciones, plantilla y textos en español.

| Corrida | Notas | Dónde |
|---|---|---|
| B-guardada | la exacta | prompt, por el mismo camino que la medida de 90,2 %: control de la máquina |
| B | la exacta | prompt, con la función de atención de las demás corridas |
| E0-1-justo | la exacta | memoria, con el hueco de su largo |
| O-P, O-E0 | la exacta y un estorbo, en ese orden | prompt, memoria |
| P-D, M-D | las 2 primeras de D-final-s0 | prompt, memoria |
| P-Q, M-Q | las 2 primeras de qwen3-embedding | prompt, memoria |

El estorbo es la primera nota no exacta de la lista de D-final-s0. Las listas son las de `resultados/exploracion-espanol/posiciones/`, sin repetir la búsqueda. Con dos notas en memoria, el hueco es el de siempre: el largo de la nota más larga entre las 3 primeras de D-final-s0, 32 tokens, igual en todas las preguntas.

**Orden y puerta.** Primero B-guardada, B y E0-1-justo. Si B-guardada no elige lo mismo que la medida guardada en el 99 % o más, o si «la memoria funciona» no se cumple, se para sin correr lo demás.

**Medidas.** Pares correctos y acierto por pregunta; diferencias pareadas, bootstrap de 10.000 por pares, semilla 0. Tamaño por token, tiempo por respuesta (mediana) y pico de memoria de la GPU.

**Lecturas,** con el valor puntual:

1. **«La memoria funciona»:** E0-1-justo elige lo mismo que B en el 99 % o más de las 246 preguntas. Si no, se da la diferencia de probabilidad en cada desacuerdo.
2. **«Aguanta dos notas»:** O-E0 pierde como mucho 5 puntos de pares contra O-P.
3. **«El estorbo ya no pesa»:** O-E0 pierde como mucho 5 puntos de pares contra B. Informativa, no decide.

Se sigue al selector solo si se cumplen la 1 y la 2. P-D, M-D, P-Q y M-Q son descriptivas.

**Parte B, en el Mac (M5, 16 GB).** Solo la parte de texto, en bfloat16, en su GPU. La tabla de embeddings por capa se queda en el disco y se leen solo las filas de los tokens del texto. Ni imagen ni audio. 20 preguntas del diagnóstico al azar, semilla fija, con B y E0-1-justo contra la L4: mismas opciones, mayor diferencia de probabilidad, pico de memoria, tiempo de carga y tiempo por respuesta.

Se para si, desde que empieza el programa, el sistema escribe más de 0,5 GB en el disco como memoria. Se mide con el Mac como está, con sus programas abiertos. No se comprime ni se prueba otro modelo.

**Límites.** Los 123 pares se eligieron porque Gemma 2 2B los acertaba en inglés. Son pares de desarrollo muy vistos, y varias comparaciones sin corregir. En bfloat16, guardar una nota por separado redondea distinto que leerla en el prompt.

**Tope:** 2 unidades de Colab, en una L4.

### 2026-12-26 (UTC) — la parte B se repite: el primer intento falló por el cargador, no por el modelo

**Primer intento, 01:37 UTC: no vale como «no cabe».** Saltó el freno con un solo tensor cargado (1,35 GB en la GPU) y ninguna respuesta, pero el sistema había escrito 17,3 GB en el swap. Causa, reproducida aparte: el cargador pasaba a la GPU tensores que apuntan al archivo de pesos, y macOS se trae entonces los 16 GB enteros. Pasa igual con un tensor de 10 MB; si se copia antes a memoria normal, el swap no se mueve. Registros en `mac_intento_1.json` y `mac_intento_1_memoria.txt`.

**Corrección:** cada tensor se copia por bloques de 64 MB antes de ir a la GPU. No cambian el modelo, la precisión, las preguntas, las medidas ni el criterio de parada (0,5 GB escritos en swap desde que empieza el programa). Este segundo intento es el definitivo.

### 2026-12-26 (UTC) — resultados: la memoria interna funciona en Gemma 4 E4B, y el modelo no cabe en el Mac

Tablas completas en `resultados/exploracion-memoria-gemma4/RESULTADOS.md`; las cifras se recalcularon aparte desde los registros y coinciden.

**Parte A, en la L4,** con el commit `b5a7253`. Control: B repetida elige lo mismo que la guardada en 246 de 246, con las mismas probabilidades.

| Lectura | Valor | |
|---|---|---|
| La memoria funciona | E0-1-justo elige lo mismo que B en 245 de 246 (99,6 %) | **sí** |
| Aguanta dos notas | O-E0 − O-P: −1,6 puntos de pares [−7,3; +4,1] | **sí** |
| El estorbo ya no pesa (informativa) | O-E0 − B: −10,6 [−17,1; −4,1] | no |

**«Aguanta dos notas» cumple por el valor puntual, pero el intervalo llega a −7,3: no descarta una pérdida mayor que 5.**

Se cumplen las dos que deciden: se puede seguir al selector.

| Corrida | Pares | Preguntas | Por respuesta |
|---|---|---|---|
| B | 90,2 % | 94,7 % | 116 ms |
| E0-1-justo | 91,1 % | 95,1 % | 136 ms |
| O-P | 81,3 % | 89,8 % | 120 ms |
| O-E0 | 79,7 % | 89,0 % | 137 ms |
| P-D | 43,1 % | 63,4 % | 120 ms |
| M-D | 41,5 % | 61,0 % | 138 ms |
| P-Q | 38,2 % | 55,3 % | 122 ms |

- **El único desacuerdo,** `lec149`: B elige A (50,8 %, contra 44,9 % de la D) y la memoria elige D, la correcta (62,1 %, contra 33,3 % de la A).
- **El estorbo pesa también en el prompt:** O-P − B, −8,9 [−15,4; −2,4].
- **M-Q queda incompleta: 32 de 246 preguntas.** El Mac se durmió, con la tapa cerrada y en batería, y se cortó la conexión con Colab; el resto de sus registros se perdió con la sesión. No se repite: es descriptiva y no decide nada.
- **Tamaño:** 56 KiB por token, calculado con las capas, las cabezas y los tokens. Las 400 notas de las dos personas, 539 MB. Pico de la GPU: 15,9 GB sin esas notas guardadas y 16,5 GB con ellas. Los picos salen de lo que imprimió la corrida (`corrida.txt`), porque `corrida.json` también se perdió.

**Parte B, en el Mac (M5, 16 GB), con el commit `1f3bebc`: no cabe.** El freno cortó durante la carga, sin ninguna respuesta: el sistema había escrito 0,56 GB en el swap (tope, 0,5) con 5,6 GB en la GPU. La parte de texto sin la tabla pesa 9,3 GB; la tabla que se queda en disco, 5,6. No hay, por tanto, opciones que comparar con la L4 ni tiempos de carga y respuesta.

| | Memoria libre | Comprimida | Swap usado |
|---|---|---|---|
| Antes | 3,1 GB | 2,1 GB | 12,1 GB |
| Durante, lo peor | 0,2 GB | 6,4 GB | 12,0 GB |
| Después | 5,5 GB | 2,5 GB | 12,8 GB |

- Pico del proceso, 6,3 GB. Muestra cada segundo o dos en `mac_memoria.txt`.
- **Límite:** se midió con los programas del Mac abiertos y con el swap ya ocupado (9,2 GB antes del primer intento; 12,1 antes del segundo, en parte por el error del primero). No dice si cabría con todo cerrado.

**Pruebas.** Suite completa en Colab, en CPU, sobre `b5a7253`: 721 pasan, 69 se omiten, 0 fallan. Después solo cambiaron el cargador del Mac y el análisis; sus 19 pruebas pasan.

**Gasto, por el tiempo de las sesiones propias:** L4, como mucho 1,61 (siguió abierta mientras el Mac dormía); CPU, 0,04. Total, como mucho 1,65 de las 2. No queda ninguna sesión abierta.

### 2026-12-26 (UTC) — declaración: el selector «N», en español, sobre Gemma 4 E4B

Escrito antes de entrenar. No se tocan los 160 pares del examen final y la prueba con personas sigue en espera. Desde ahora nada pesado corre en el Mac, tampoco la suite: todo va en Colab. Se borraron del Mac los pesos de `google/gemma-4-E4B-it` (16,0 GB) y ningún otro modelo.

**Freno.** `scripts/exploracion/freno_colab.py` corre dentro de la máquina de Colab, en su propia sesión del sistema, y le pide a Colab que la borre al llegar a su hora; si la petición falla, insiste cada 5 segundos. No depende del Mac ni del programa principal. **Probado en una máquina de CPU con límite de 3 minutos:** lanzado a las 01:47:01 UTC, límite a las 01:50:01; a las 01:49:01 `colab sessions` todavía la mostraba y a las 01:50:21 ya no, sin ningún aviso desde el Mac. En la L4, 80 minutos desde que se crea la máquina, sumando todas las sesiones; al terminar, como mucho 10 minutos de espera a que se copien los resultados.

**Datos.** Las 1.260 preguntas, sus dos notas y las 100 notas ajenas, traducidas por Claude (repartidas entre seis agentes y releídas enteras después) al español de Colombia, sin las opciones. La fuente está en `entrenamiento_es/fuente/`; mismos identificadores, partes y memorias que en inglés.

- **Literal** es, para las 1.260, que la pregunta comparta alguna raíz con contenido con una de sus notas, en español. Son 390; en inglés eran 384, y 376 lo son en los dos.
- Repetidas: ninguna, ni entre ellas ni con los pares del diagnóstico. Tampoco hay parecidas por palabras (más de la mitad de las raíces en común en las notas, 60 % en las preguntas). La comparación por significado, con qwen3-embedding y coseno mayor que 0,90, se corre en Colab y es informativa: solo una repetición de contenido obliga a corregir antes de entrenar.
- Para revisar a ciegas: `entrenamiento_es/ciegas.md`, 60 al azar con semilla fija.

**Selector N.** La receta de D: LoRA de rango 16 (alfa 32, abandono 0,05) en q_proj y v_proj, en float32; tasa 2e-4, temperatura 0,05, lotes de 128, AdamW con decaimiento 0,01, épocas 0, 1, 2, 4, 6 y 10; vector = promedio de los tokens sin `<bos>` menos una media fija. Cambia lo siguiente:

- `google/gemma-4-E4B-it` (`4ecc2ba6`), base en bfloat16, con la atención de fábrica. Los 24 primeros bloques, los que crean la memoria, y el promedio a la salida del 24. En D eran 19 de Gemma 2 2B.
- **Recorte.** La tabla de embeddings por capa y su proyección llevan juntas las 42 capas; se dejan las 24 primeras. Control con los pesos reales y sin entrenar, en la misma máquina: el recortado y el completo tienen que dar el mismo vector en ese bloque, coseno de 0,9999 o más en todos los textos de la muestra. Se dice también cuántos son idénticos bit a bit. Si no pasa, no se entrena.
- Si un paso con los textos más largos no cabe en la L4, los bloques se recalculan al ir hacia atrás: mismos gradientes, menos memoria.

**Validación cruzada.** Las 5 partes del paso 4, semilla 0. La época de cada parte la eligen las otras cuatro: más entre 3, después puesto 1, después entre 10, después la más temprana. **Final:** las 1.260, semillas 0, 1 y 2, con la mediana de las épocas elegidas. La elección, con el SHA-256 de los pesos, se sube antes de abrir los 123 pares.

**Medidas.**

1. Validación cruzada: N contra qwen3-embedding sin entrenar, los dos en español. Nota correcta en puesto 1, entre 2 y entre 3; total, literales y de deducir. Cada pregunta vale el promedio de sus dos memorias.
2. En los 123 pares en español, una sola vez: cuántas veces viene la nota exacta entre 2 (N, D y qwen) y en cuántos pares viene en las dos mitades (D, 41 de 123). D y qwen son las listas ya guardadas.
3. Respuesta con las 2 primeras notas de N-final-s0: P-N en el prompt y M-N en memoria, con el código, la plantilla y el orden de opciones de la prueba anterior. Antes se repite B: tiene que elegir lo mismo que la guardada en el 99 % o más, o se para. El hueco es el de entonces, 32 tokens, salvo que alguna nota de N no quepa; en ese caso, el largo de la mayor, y se dice.

Diferencias pareadas, bootstrap de 10.000, semilla 0: por pregunta en la validación cruzada, por pares en los 123.

**Lecturas.**

1. **«Aprende»:** en la validación cruzada, N − qwen entre 2, en el total, con el intervalo por encima de 0. Si no, se para ahí: ni final ni diagnóstico.
2. **«El sistema mejora»:** M-N − M-D (hoy 41,5 % de los pares) con el intervalo por encima de 0, y M-N de 50 % o más. El 50 es lo que daba el sistema en inglés en estos mismos pares (49,6 %).
3. **«La memoria aguanta»:** M-N pierde como mucho 5 puntos contra P-N. Valor puntual; informativa.

Se pasa a un examen nuevo solo si se cumplen las dos primeras.

**Tiempo.** Tope total de 4 unidades. Al terminar cada parte se calcula si las que faltan caben en los 80 minutos, y antes del final, si caben las tres semillas dejando 12 minutos para el diagnóstico, la respuesta y la copia. Si a los 15 minutos de L4 se ve que no cabe todo, se para tras la validación cruzada y se reporta.

**Límites.** Las preguntas de entrenamiento y los 123 pares son traducciones del inglés, no español escrito por personas. N cambia a la vez el modelo, el número de bloques y el idioma: la comparación con D no dice cuál de los tres ayuda. Los 123 pares son de desarrollo, muy vistos, y se eligieron porque Gemma 2 2B los acertaba en inglés. Una sola semilla en la validación cruzada y en la respuesta. Varias comparaciones sin corregir.

### 2026-12-26 (UTC) — antes de entrenar: pruebas, control del recorte y una pregunta corregida

- **Pruebas en Colab, en CPU:** 735 pasan, 69 se omiten, 0 fallan. En la primera pasada falló una de las nuevas por una cuenta mal puesta en la propia prueba (esperaba 246 búsquedas; el diagnóstico guarda 320); se corrigió y pasa.
- **Recorte, con los pesos reales y en CPU:** 22 de 22 textos dan el mismo vector que el modelo completo, bit a bit.
- **Por significado** (coseno mayor que 0,90): ninguna nota. Seis parejas de preguntas entre ellas, con notas distintas, que ya eran casi iguales en inglés; se quedan. Contra el diagnóstico, dos: `pets-10` y `lec171` hablan de ladridos, pero preguntan cosas distintas; `sleep-06` y `lec153` eran la misma pregunta, y ya lo eran en inglés. Se reformuló `sleep-06` con el mismo sentido («¿Cómo hago para levantarme a tiempo?»). La comparación se repite en la L4 antes de entrenar, y si vuelve a salir no se entrena.

### 2026-12-26 (UTC) — el control del recorte no pasó en la L4; corrección antes de entrenar

**Primera sesión de L4, 02:29 UTC, 367 s: no se entrenó nada.** El modelo recortado y el completo dieron el mismo vector en 103 de 199 textos; en los demás, coseno mínimo de 0,99985, por debajo del 0,9999 declarado. En CPU eran idénticos. El programa paró y la máquina se cerró.

**Causa probable:** la proyección por capa se había recortado de 42 a 24 capas; con una matriz de otro tamaño, la GPU redondea distinto en bfloat16. **Corrección:** la proyección se queda entera (55 MB) y se usan las columnas de las 24 capas a la salida, de modo que cada operación es la del modelo completo. El umbral no cambia. El control mide además el modelo completo contra sí mismo. Si vuelve a fallar, no se entrena.

El límite de 80 minutos de L4 sigue siendo la suma de las sesiones: quedan 73.

### 2026-12-26 (UTC) — cambio de máquina: N se entrena en una A100 de Hugging Face, declarado antes de lanzar

Colab no dio una L4 en casi dos horas (HTTP 503) y sigue sin haberse entrenado nada. Por decisión de Victor se deja de pedir la L4 y todo corre en Hugging Face Jobs, en una A100 (`a100-large`, 80 GB). **Tope: 60 minutos de máquina en total, 2,50 dólares.** Sustituye al freno de Colab y a sus topes: cada trabajo lleva su `--timeout`, que lo corta desde fuera, y si espera más de 30 minutos en cola no corre nada y se cancela. La revisión a ciegas de las preguntas en español salió bien en las 120 notas.

**Quedan igual** los datos, la receta, las medidas y las lecturas, salvo una: **M-D se repite en la A100**, porque la guardada es de una L4, y M-N se compara con la repetida, con el mismo hueco. Se informa cuántas respuestas de M-D cambian entre las dos máquinas. B se repite como control contra la guardada en la L4 y tiene que elegir lo mismo en el 99 % o más.

- **Máquina.** El programa exige una A100, con CUDA, torch y las cinco versiones oficiales, también al entrenar.
- **Trabajo 1, 40 minutos como máximo:** comparación por significado, control del recorte, qwen3-embedding, validación cruzada y, si «Aprende» se cumple y cabe dejando 2 minutos para copiar, el final con las semillas 0, 1 y 2.
- **Plan B, si el control del recorte no pasa:** no se recorta. Se usa el modelo completo, con sus 42 bloques, y se toma la salida del 24; el LoRA va en los mismos 24 bloques. El umbral sigue en 0,9999. El diagnóstico usa el mismo modo con el que se entrenó.
- **Trabajo 2, 20 minutos como máximo y solo con la elección en git:** el diagnóstico una vez, B, P-N, M-N y M-D.
- **Un solo arreglo:** si un trabajo falla por un error de código se puede corregir y relanzar una vez, dentro de los 60 minutos.
- **Paquete:** sale solo de git, archivo por archivo, a un bucket privado propio. No lleva personas, ni los 160 pares del examen, ni tokens. De PrefEval no va ningún texto; `config/` lleva los identificadores y las huellas de siempre, que el control del congelado necesita. Gemma 4 y qwen3-embedding bajan de Hugging Face al trabajo en su revisión fijada, y se comprueba la huella de cada archivo (`huellas_selector_n.json`). Cada corrida y cada archivo de pesos se copia al bucket a los pocos segundos de terminar.

**Límite.** P-D y P-Q siguen siendo las de la L4: P-N − P-D incluye el cambio de máquina. Es informativa y no entra en ninguna lectura.

### 2026-12-26 (UTC) — resultado: N aprende, pero el sistema no mejora lo declarado

**No se pasa a un examen nuevo.** Dos trabajos en Hugging Face, en `NVIDIA A100-SXM4-80GB`, CUDA 13.2, torch 2.15.0+cu132 y las cinco versiones oficiales: `6b2feffcb24e6835cb6ce040` (entrenar, 838 s) y `6b2ff36b1ba84414f2972d1b` (diagnóstico y respuesta, 294 s). Ninguno falló ni se repitió. La elección se subió en `eaca3c2`, antes de abrir el diagnóstico.

| Lectura | Valor | |
|---|---|---|
| «Aprende» | N − qwen entre 2: +6,4 [+4,6; +8,1] | **sí** |
| «El sistema mejora» | M-N − M-D: +4,9 [−3,3; +13,0] puntos de pares; M-N, 46,3 % (se pedía 50 %) | **no** |
| «La memoria aguanta» (informativa) | M-N − P-N: +4,1 [−2,4; +10,6] | **sí** |

- **Control del recorte:** 199 de 199 textos idénticos bit a bit en la A100, en los dos trabajos. No hizo falta el plan B. En la L4 el arreglo no se probó.
- **Validación cruzada, entre 2:** total, 36,9 % contra 30,5 % de qwen; de deducir, 17,8 % contra 6,3 % (+11,4 [+9,4; +13,6]); literales, 79,6 % contra 84,5 % (−4,9 [−7,9; −1,8]). Las cinco partes eligieron la época 10, la última de la lista: no se sabe si con más épocas seguiría subiendo.
- **Nota exacta entre 2, en los 123 pares:** N-final-s0, 130 de 246 preguntas y 50 pares con la nota en las dos mitades; D, 114 y 41; qwen, 101 y 40. En pares, N − D: +7,3 [−1,6; +16,3]. Las otras semillas de N dan 53 y 46 pares.
- **Respuesta, en pares:** B 90,2 %, P-N 42,3 %, M-N 46,3 %, M-D 41,5 %.
- **B de control:** 246 de 246 iguales a la guardada en la L4.
- **M-D entre máquinas:** cambian 4 de 246 respuestas; en pares da lo mismo, 51 de 123. **El hueco no fue el mismo:** una nota de N no cabía en 32 tokens y subió a 34, para M-N y M-D por igual. Las 4 diferencias mezclan la máquina y el hueco.

**Gasto.** 1.132 s de A100, 18,9 de los 60 minutos: unos 0,79 dólares a 2,50 por hora. Además, 1.036 s de CPU de Colab para las pruebas y el ensayo del paquete, unas 0,08 unidades. Pruebas: 738 pasan, 69 se omiten, 0 fallan.

**Pesos.** 28 archivos, 350 MB, en `../memoria-interna-pesos/selector-n/`; los 28 SHA-256 coinciden con `corridas/` y `eleccion.json`. El bucket privado `memoria-interna-selector-n` sigue ahí: 358 MB.

### 2026-12-26 (UTC) — declaración: ¿una lista larga rinde más que afinar el selector?

Escrito antes de medir. Sin entrenar nada. No se entrenan más épocas de N ni se suma N con qwen. No se tocan los 160 pares del examen final y la prueba con personas sigue en espera. **Los 123 pares están muy vistos: esto sirve para escoger el diseño, no para confirmarlo.** El bucket `memoria-interna-selector-n` se borró después de comprobar otra vez los 28 SHA-256 de los pesos.

**Máquina.** Un solo trabajo en Hugging Face Jobs, `a100-large`, con `--timeout` de 20 minutos y bucket privado propio (`memoria-interna-lista-larga`). Tope total: 0,85 dólares. Si falla por un error de código se puede relanzar una vez, dentro de esos 20 minutos en total. Las mismas exigencias que la prueba anterior: A100, CUDA, torch y las cinco versiones oficiales; el paquete sale solo de git, sin personas ni pares del examen.

**Corridas.** `google/gemma-4-E4B-it` (`4ecc2ba6`), bfloat16, plantilla en español, los 123 pares (246 preguntas) y el mismo orden de opciones. Las listas son las ya guardadas de N-final-s0 y de qwen3-embedding; no se repite la búsqueda.

| Corrida | Notas que recibe | Dónde |
|---|---|---|
| B | la exacta: control, igual a la guardada en el 99 % o más, o se para | prompt |
| P-N10, M-N10 | las 10 primeras de N | prompt, memoria |
| P-Q10 | las 10 primeras de qwen | prompt |
| J | Gemma 4 puntúa cada una de las 10 de N por separado | — |
| P-J2, M-J2 | las 2 mejores según J | prompt, memoria |
| M-J1 | la mejor según J | memoria |
| P-200 | todas las notas de esa persona | prompt |

- **Texto de J**, un turno de usuario con el formato de chat de Gemma 4 y sin razonamiento. Lleva la nota y la pregunta, sin las opciones. No se ajusta después:

  ```
  Eres mi asistente personal.
  Te dije antes: "{nota}"
  Ahora te pregunto: "{pregunta}"
  ¿Esta nota sirve para responder la pregunta? Responde con una sola palabra: Sí o No.
  ```

  El puntaje es el logit de «Sí» menos el de «No», que son un token cada uno. En los empates manda el orden de N.
- **Orden.** En P-N10 y P-Q10 la mejor nota va al final, junto a la pregunta. P-J2 y M-J2 usan el orden de P-N y M-N, la mejor primero. P-200 usa un orden sorteado una sola vez (semilla 20261226), el mismo para todas las preguntas y las dos personas. M-N10 lleva el orden de P-N10; en memoria todas las notas ocupan las mismas posiciones, así que el orden no debería importar salvo redondeo.
- **Hueco.** La regla de siempre: que quepan todas. Con estas listas la nota más larga mide 34 tokens, el mismo hueco de la M-N guardada.

**Medidas.** Pares correctos y acierto por pregunta; en cuántas preguntas está la nota exacta entre las que recibe; tokens leídos y tiempo por respuesta, con el de J y el de guardar las notas aparte. Diferencias pareadas contra la M-N guardada (46,3 %, también de una A100), bootstrap de 10.000 por pares, semilla 0. Se sabe antes de medir que la exacta está entre las 10 primeras en 187 de 246 preguntas con N y en 137 con qwen.

**Lecturas.**

1. **«La lista larga mejora»:** P-N10 − M-N con el intervalo por encima de 0, y P-N10 de 50 % o más.
2. **«Que elija Gemma mejora»:** M-J2 − M-N con el intervalo por encima de 0, y M-J2 de 50 % o más.
3. **«Hace falta buscar»:** P-200 queda más de 5 puntos por debajo de la mejor entre P-N10 y M-J2. Valor puntual.
4. **«La memoria aguanta 10»:** M-N10 pierde como mucho 5 puntos contra P-N10. Valor puntual; informativa.

Lo demás es descriptivo. No se escribe un examen nuevo.

**Límites.** Las lecturas 1 y 2 son dos oportunidades de acertar, sin corregir. P-N10 y M-N se diferencian en tres cosas a la vez: cuántas notas, dónde van y en qué orden. J ve las mismas 10 notas de N: si la exacta no está ahí, no la puede recuperar.

### 2026-12-26 (UTC) — resultado: la lista larga en el prompt queda arriba, pero no cumple lo declarado

**Ninguna de las dos lecturas de mejora se cumple.** Un trabajo en Hugging Face, `6b2ff9021ba84414f29739d2`, en `NVIDIA A100-SXM4-80GB`, 719 s, sin relanzar. Código y declaración: `89c2297`, subidos antes. Los 123 pares están muy vistos: esto escoge diseño, no confirma.

| Lectura | Valor | |
|---|---|---|
| «La lista larga mejora» | P-N10 − M-N: +6,5 [−3,3; +16,3] puntos de pares; P-N10, 52,8 % | **no**: pasa de 50, pero el intervalo incluye el 0 |
| «Que elija Gemma mejora» | M-J2 − M-N: −4,9 [−14,6; +4,9]; M-J2, 41,5 % | **no** |
| «Hace falta buscar» | P-200, 22,8 %; P-N10, 52,8 %: −30,1 | **sí** |
| «La memoria aguanta 10» (informativa) | M-N10 − P-N10: −12,2 [−21,1; −4,1] | **no** |

- **Control.** B: 246 de 246 iguales a la guardada, con diferencia 0. Hueco de 34, el mismo de la M-N guardada.
- **Qué recibe y qué hace con ello.** La exacta llega en 187 de 246 preguntas con 10 notas de N y en 130 con 2. Cuando está, acierta el 84,0 % en P-N10, el 74,9 % en M-N10 y el 93,8 % en M-N: más notas traen más veces la exacta, pero estorban al leerla, y en memoria estorban más.
- **J ordena parecido a N, no mejor.** De las 187 veces que la exacta está entre las 10, J la pone primera en 92 (N, 106) y entre las 2 primeras en 137 (N, 130). Dice «Sí» a la exacta el 38,5 % de las veces y a las demás el 4,8 %.
- **P-200.** La exacta siempre está y acierta el 50,4 % de las preguntas.
- **Tiempo por respuesta, mediana:** P-N10, 88 ms con 307 tokens; M-N10, 101 ms con 71 tokens más 236 de memoria; M-J2, 981 ms contando los 880 de J; P-200, 615 ms con 4.772 tokens. Guardar las 400 notas, 36,8 s, 92 ms por nota. En esta GPU la memoria no es más rápida que el prompt con listas de 10.
- **Descriptivo:** P-N10 − P-N, +10,6 [+1,6; +20,3], y P-N10 − P-Q10, +13,0 [+4,1; +22,0]. No eran lecturas declaradas y no están corregidas por comparaciones múltiples.

**Gasto.** 719 s de A100, unos 0,50 dólares de los 0,85. Ensayo previo, 442 s de CPU de Colab, unas 0,03 unidades. Pruebas: 744 pasan, 69 se omiten, 0 fallan.

### 2026-12-26 (UTC) — declaración: ¿un modelo mayor lee las 200 notas de una vez, como texto?

Escrito antes de medir. Es la última prueba: la memoria interna se cierra. Sin entrenar nada, sin tocar los 160 pares del examen final y con la prueba con personas en espera. El bucket `memoria-interna-lista-larga` se borró después de comprobar que sus 23 resultados son idénticos a los de git.

**Qué vale.** Los 123 pares están muy vistos, se eligieron porque Gemma 2 2B los acertaba en inglés y los textos son sintéticos. **Es una señal, no una confirmación.**

**Modelo.** `google/gemma-4-26B-A4B-it`, revisión `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` (la última el día de hoy), en bfloat16, sin comprimir y solo texto. Los pesos van directo de Hugging Face al trabajo y no se responde nada hasta que los 12 archivos coinciden con `huellas_modelo_mayor.json`. Si algún peso no se carga, se para.

**Máquina.** Hugging Face Jobs, `a100-large`, un trabajo con `--timeout` de 20 minutos y bucket privado propio (`memoria-interna-modelo-mayor`). Tope total, relanzamientos incluidos: 20 minutos y 0,85 dólares. Si el modelo no carga, no cabe o no da tiempo, se para y se dice: ni se comprime ni se cambia de modelo.

**Corridas, en este orden.** Los 123 pares (246 preguntas) en español, con la misma plantilla y el mismo orden de opciones. Formato de chat propio del modelo, sin razonamiento: su plantilla oficial pone entonces un bloque de razonamiento vacío antes de la respuesta, que la de E4B no pone.

| Corrida | Notas en el prompt |
|---|---|
| B | solo la exacta: el techo de este modelo |
| P-200 | las 200 de la persona, en el mismo orden al azar de la prueba anterior |
| P-N10 | las 10 primeras de N ya guardadas, la mejor al final |
| P-200-bis | las mismas 200 en otro orden al azar, con la semilla 20261227 |

Sin memoria interna en ninguna. Cada corrida va par por par, las dos personas seguidas. Si el tiempo se acaba en la bis, se cuenta lo hecho y se dice cuántos pares son. Si se acaba antes, no hay lectura.

**El modelo, con su código de fábrica.** Reparte cada token entre 8 de 128 expertos por capa y `transformers` los calcula agrupados (`grouped_mm`). Corregido el mismo día, antes de medir: la primera versión de esta declaración (`0fddcf3`) proponía un recorrido propio, porque no se vio que el agrupado ya venía incluido. Se quitó.

**Medidas.** Pares correctos y acierto por pregunta; en P-200, cuántas respuestas cambian con el otro orden; tokens, tiempo por respuesta, tiempo de carga y pico de memoria; en cuántas preguntas A, B, C y D suman menos de 0,5 de probabilidad. Diferencias pareadas contra las guardadas de Gemma 4 E4B (B, 90,2 %; P-N10, 52,8 %; P-200, 22,8 %), bootstrap de 10.000 por pares, semilla 0.

**Lecturas,** con el valor puntual:

1. **«Basta un modelo mayor»:** P-200 acierta el 80 % de los pares o más. Decide solo la primera P-200, no la bis.
2. **«Buscar todavía ayuda»** (informativa): P-N10 supera a P-200 por más de 5 puntos.

Si la primera no se cumple, este camino también se abandona. El 80 no se mueve.

**Límite.** La comparación con E4B cambia el tamaño, la arquitectura y el formato de chat a la vez: no dice cuál de los tres explica una diferencia.

### 2026-12-26 (UTC) — resultado: un modelo mayor tampoco basta para leer las 200 notas de una vez

**«Basta un modelo mayor» no se cumple: P-200 acierta el 48,0 % de los pares y se pedía el 80 %.** Este camino también se abandona. Un trabajo en Hugging Face, `6b3005681ba84414f2976ddd`, en `NVIDIA A100-SXM4-80GB`, 607 s, sin relanzar. Código: `993d9fa`, subido antes. Las cifras se recalcularon aparte desde los registros y coinciden. Los 123 pares están muy vistos, se eligieron porque Gemma 2 2B los acertaba en inglés y los textos son sintéticos: es una señal, no una confirmación.

| Lectura | Valor | |
|---|---|---|
| «Basta un modelo mayor» | P-200, 48,0 % de los pares; se pedía 80 % | **no** |
| «Buscar todavía ayuda» (informativa) | P-N10, 59,3 %; P-200, 48,0 %: +11,4 puntos | **sí** |

«Buscar todavía ayuda» se declaró con el valor puntual; el intervalo, [−0,8; +22,8], incluye el 0.

| Corrida | Pares | Preguntas | Contra E4B, en pares | Tokens | Por respuesta |
|---|---|---|---|---|---|
| B | 97,6 % | 98,8 % | +7,3 [+1,6; +13,0] | 98 | 181 ms |
| P-200 | 48,0 % | 69,5 % | +25,2 [+15,4; +35,0] | 4.776 | 644 ms |
| P-N10 | 59,3 % | 75,2 % | +6,5 [−1,6; +14,6] | 311 | 197 ms |
| P-200-bis | 48,8 % | 69,5 % | — | 4.776 | 644 ms |

- **El modelo sabe responder: lo que falla es encontrar la nota entre 200.** Con la exacta sola acierta el 98,8 % de las preguntas. En 73 acierta con la exacta sola y falla con las 200.
- **Orden.** Con el otro orden cambian 44 de 246 respuestas, pero el total queda igual: 59 pares con uno y 60 con el otro (+0,8 [−6,5; +8,1]). Solo 48 pares salen bien con los dos.
- **P-N10.** Con la exacta entre las 10, acierta 171 de 187; sin ella, 14 de 59.
- **Probabilidad de las letras.** A, B, C y D suman menos de 0,5 en 0 preguntas de B, 1 de P-200, 2 de P-N10 y 1 de la bis. La respuesta se elige igual entre las cuatro letras.
- **Carga y memoria.** Los pesos bajaron en 34 s y cargaron en 16 s; los 12 archivos coinciden con su huella (119 s). Pico de 53,2 GB. Expertos agrupados de fábrica (`grouped_mm`).

**Gasto.** 607 s de A100, unos 0,42 dólares de los 0,85. Cinco sesiones de CPU en Colab, 1.284 s, unas 0,09 unidades. **Pruebas:** la suite completa dio 744 pasan, 69 se omiten y 0 fallan; las 4 de este experimento se corrieron aparte y pasan. Después de la suite solo cambiaron archivos nuevos de este experimento.

El cierre del estudio está en `CIERRE.md`.
