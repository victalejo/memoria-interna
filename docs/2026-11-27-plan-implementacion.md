# Memoria interna — plan de implementación

> **Para quien ejecute:** SUB-SKILL REQUERIDA: `superpowers:executing-plans` (o `superpowers:subagent-driven-development`) para ir tarea por tarea. Los pasos usan casillas `- [ ]`.

**Objetivo:** construir y medir, en el Mac de Victor, una memoria que la atención de Gemma-2 2B consulta sola, y compararla contra un buscador con notas según los criterios ya escritos.

**Arquitectura:** una función de atención propia, registrada en `transformers`, que añade a cada capa las llaves y valores guardados de las notas (sin tocar pesos). Un almacén inmutable guarda, lee y borra. Un evaluador reanudable por tandas corre los brazos A, B, C, D, E0 y E sobre un examen armado con PrefEval y puntúa por logits.

**Stack:** Python 3.13, `torch==2.15.0` (MPS), `transformers==5.24.1`, `safetensors`, `numpy`, `pytest`, `pytest-cov`, `uv`. Sin MLX, sin `sentence-transformers`, sin FAISS.

**Diseño:** `../2026-11-27-memoria-interna-design.md` (la tarea 0 deja una copia en `docs/`). Este plan no cambia criterios, umbrales ni alcance. Si el plan y el diseño chocan, manda el diseño y se para a preguntar.

## Restricciones globales

- Solo inferencia. Ningún peso se entrena ni se modifica.
- RAM del proceso hasta 10 GB. Disco total del proyecto hasta 10 GB, modelo incluido. Cada tanda hasta 30 minutos y reanudable. Nada en segundo plano.
- Gasto cero, todo local. Colab gratuito solo para el brazo F y solo si Victor lo aprueba.
- Modelo `google/gemma-2-2b-it`. Alternativo `Qwen/Qwen2.5-1.5B-Instruct`; cambiar se anota en la bitácora.
- Precisión (decisión 2 de Victor): float16 en MPS por defecto; la prueba de humo corre float16 y bfloat16 sobre 20 ítems de desarrollo. float16 si sale sin nan/inf y coincide con bfloat16; si no, bfloat16; si ninguna sirve, Qwen. El tope de RAM no se sube. La precisión elegida vale para todos los brazos y P1 a P4 se repiten con ella. Sin swap, sin disco lleno, sin corridas largas sin pausa.
- Semillas fijas, versiones fijadas, puntuación determinista, resultados en JSON junto a la configuración usada.
- Datos solo públicos o sintéticos.
- Todo lo que se ajusta, en cualquier brazo, se ajusta con las 2 personas de desarrollo. La prueba está cerrada hasta el commit de congelación y se corre una sola vez.
- Cada desviación del diseño entra en `BITACORA.md` con fecha y razón, antes de seguir.
- Puntos de parada: si P1 no pasa, no se avanza. Si V0 falla en desarrollo, se para y se habla con Victor. Si algo no se puede cumplir, se para y se pregunta.
- Commits locales, formato `<tipo>: <descripción>`, sin líneas de atribución, sin `push`.

## Orden

El diseño (6.8) pone el examen el día 1 y las pruebas P1 a P4 el día 2. Victor pidió el 27 nov que P1 a P4 vayan primero, con un modelo diminuto y antes de descargar Gemma. Queda así:

| Fase | Trabajo | Necesita Gemma | Punto de parada |
|---|---|---|---|
| 0 | Mecanismo completo (leer, borrar, filtro) y P1 a P4 con modelo diminuto | No | Si P1 no pasa, no se avanza |
| Día 1 | Examen, brazos A a D, V0 y V1 en desarrollo | Sí | Si V0 falla en desarrollo, se para |
| Día 2 | P1 a P4 con el modelo real, E0 en desarrollo | Sí | Si P1 no pasa, no se avanza |
| Día 3 | Filtro E y ajuste en desarrollo | Sí | |
| Día 4 | Congelar, correr la prueba una vez, informe | Sí | |
| Aparte | Brazo F | Sí | Tope de 4 horas |

P4 compara E con E0, así que el filtro se escribe en la fase 0. El día 3 conserva el ajuste del filtro.

## Decisiones del constructor (sección 8 del diseño)

1. **Cómo se interviene la atención.** Con `AttentionInterface.register("memoria", fn)` de `transformers` 5.24.1. Verificado en su código: `Gemma2Attention.forward` llama a `ALL_ATTENTION_FUNCTIONS.get_interface(config._attn_implementation, eager_attention_forward)` y le pasa `module` (con `layer_idx` y `num_key_value_groups`), `query`, `key`, `value` ya rotadas, `attention_mask`, `scaling` y `softcap`. No se copia ni se parchea el archivo del modelo. Todos los brazos usan esta función; A, B, C y D con memoria vacía.
2. **Guardar.** Una pasada de `PRE + nota`. Se guardan K (ya rotadas) y V del tramo de la nota, por capa. `PRE` (bos, inicio de turno, encabezado) no se guarda porque ya está en el contexto local.
3. **Posiciones.** `PRE` en `0…|PRE|−1`. Cada nota queda en `|PRE|…|PRE|+n−1`, donde se codificó. `ASK` empieza en `|PRE| + hueco`, con `hueco` = largo de la nota más larga del almacén. Con una sola nota es igual al prompt `PRE + nota + ASK`. Con memoria vacía `hueco` = 0.
4. **Máscaras.** La memoria no pasa por máscara causal ni por ventana deslizante. El contexto local usa las máscaras nativas.
5. **Filtro (E).** Por cabeza de consulta y por token de consulta: se conservan los `k` tokens de memoria de mayor puntaje que además alcancen el umbral. El contexto local nunca se filtra. Puntaje `nativo` = logit de atención después del softcap. Puntaje `coseno` = cos(q, k).
6. **Almacén.** Inmutable: guardar y borrar devuelven un almacén nuevo. En disco, `memoria/<persona>/kv.safetensors` más `indice.json`. Una sola persona en disco a la vez (5 personas serían unos 3,2 GB y no dejan margen).
7. **Brazo C.** `BAAI/bge-small-en-v1.5` (MIT, 133 MB) cargado con `transformers`, vector CLS normalizado, coseno exacto sobre las 200 notas. Segunda opción: `BAAI/bge-base-en-v1.5` (MIT, 438 MB), misma regla. En desarrollo se elige modelo en {small, base}, `n` en {3, 5, 10} y si la consulta lleva el prefijo de búsqueda de bge (12 configuraciones). Regla: mayor exactitud en T1 de desarrollo; empate, mayor T2; empate, menor `n`.
8. **Plantillas.** Nota (primera persona, decisión 6 de Victor): `I told you earlier: "<preferencia>"` más salto de línea. Prompt = `PRE` + notas + `ASK`, unido por ids de tokens, nunca por texto. Cuatro candidatas (encabezado con o sin `You are my personal assistant.`; dos redacciones de la pregunta T1), fijadas en la tarea 7. Se elige en desarrollo la de mayor exactitud del brazo B en T1 y se congela antes de que E entre al examen. No se usa el texto de PrefEval para la pregunta: dice "best matches my preferences" y el diseño prohíbe mencionar que existe una preferencia.
9. **Reparto.** PrefEval trae 1.000 unidades pero 990 preferencias distintas (9 textos repetidos, 19 filas) y 6 preguntas repetidas. Se mantienen 5 personas de 200 con estas reglas: ningún texto de preferencia ni de pregunta se repite dentro de una persona; los 9 grupos de preferencia repetida van a las personas de prueba, una fila por persona; los 6 grupos de pregunta repetida tampoco cruzan entre desarrollo y prueba (quedan enteros en un mismo conjunto); cada tema se reparte parejo. Los negativos de T2 salen de personas del mismo conjunto (desarrollo con desarrollo, prueba con prueba) y nunca coinciden con una nota guardada.
10. **T3.** Tras borrar 50 notas se repiten T1 y T2 en C, D y E. A no cambia y B no interviene en ningún criterio; no se repiten.
11. **Estadística.** Bootstrap pareado de 10.000 remuestreos, semilla 0, remuestreando preguntas dentro de cada persona, percentiles 2,5 y 97,5. Los umbrales de 6.5 se comparan contra la estimación puntual; C1 exige además que el intervalo excluya el cero, como dice el diseño.
12. **Tandas.** El evaluador corta solo al llegar a su tope (nunca más de 30 minutos). Las que lance Claude Code duran 9 minutos como máximo, porque sus comandos en primer plano tienen ese límite. Antes y después de cada tanda se anota el swap; si creció más de 0,5 GB, se para.
13. **Reutilización.** El código de Extended Mind Transformers (Apache-2.0, archivado en 2024) son copias completas de los modelos Llama y MPT para una versión vieja de `transformers`; no se reutiliza, se cita como referencia del puntaje coseno con umbral. De PrefEval se usan solo los datos (CC BY-NC 4.0), descargados por script y sin copiarlos al repositorio.

### Tolerancias de P1 a P4 (fijadas antes de correr)

| Prueba | Diminuto, float64, CPU | Diminuto, float32, CPU | Real, float16, MPS |
|---|---|---|---|
| P1 paridad | máx. diferencia de logits < 1e-9 en todas las posiciones de `ASK` | < 1e-4 | diferencia de log-probabilidad sobre las opciones ≤ `tol`, y misma opción elegida en los ítems cuyo margen entre las dos primeras supere `tol` |
| P2 borrado | `torch.equal` | `torch.equal` | `torch.equal` si MPS da bits iguales en dos corridas idénticas; si no, `tol` |
| P3 vacía | < 1e-9 | < 1e-4 | igual que P1 real |
| P4 filtro neutro | `torch.equal` | `torch.equal` | igual que P2 real |

Con Gemma, `tol = max(0,05, 2 × d)`, donde `d` es la máxima diferencia de log-probabilidad entre el prompt entero y la caché nativa de `transformers`, medida en los mismos 20 ítems de desarrollo (decisión 4 de Victor). Antes de exigir `torch.equal` en P2 y P4 reales se corre dos veces lo mismo en MPS; si no da bits iguales, esas pruebas usan `tol`.

P2 y P4 recorren el mismo código con los mismos tensores, por eso con el modelo diminuto se exige igualdad bit a bit. P1 y P3 comparan dos caminos de cálculo distintos; en float64 la igualdad es prácticamente exacta y en float16 solo puede ser numérica.

## Foco de revisión

1. **La función registrada no se activa y el modelo usa la atención de fábrica.** P3 pasaría sin probar nada. La tarea 1 exige que la función se haya llamado una vez por capa.
2. **Una prueba de paridad que no detecta errores.** La tarea 2 incluye dos controles que deben fallar: hueco corrido en 1 y nota con un token menos.
3. **Tanda cortada a mitad de escritura.** Al reanudar, la última línea incompleta se descarta y ningún ítem se cuenta dos veces (tarea 8).
4. **El conjunto de prueba se abre por descuido.** Cargar una persona de prueba sin configuración congelada lanza `PruebaCerrada` (tarea 5).
5. **Un negativo de T2 cuyo texto coincide con una nota guardada.** Quedaría mal etiquetado; la tarea 6 lo prohíbe con una prueba.
6. **Las letras de respuesta no son un solo token.** `ids_de_opciones` lanza error en vez de puntuar mal (tarea 7).

## Mapa de archivos

```
memoria-interna/
  BITACORA.md  INFORME.md  README.md  pyproject.toml  uv.lock  .gitignore
  docs/        diseño (copia) y este plan
  config/      desarrollo.json, congelada.json
  src/memoria_interna/
    limites.py      presupuestos de la sección 4: reloj de tanda, RAM, disco, swap
    modelos.py      modelo diminuto y carga del modelo real
    atencion.py     función de atención "memoria": leer, filtrar, grabar
    almacen.py      Almacen inmutable, codificar_nota, disco
    lectura.py      posiciones y logits_con_memoria
    prefeval.py     descarga fijada a un commit, validación, Unidad
    personas.py     reparto 5×200, desarrollo y prueba, candado
    examen.py       ítems T1 y T2, bloque de borrado de T3
    plantillas.py   PRE, nota, ASK; candidatas
    puntuacion.py   elección por logits del siguiente token
    buscador.py     embeddings y top-n (brazo C)
    brazos.py       A, B, C, D, E0, E
    evaluar.py      tandas reanudables a JSONL
    estadistica.py  exactitud, bootstrap pareado, criterios, veredicto
    informe.py      tabla completa a INFORME.md
  scripts/     preparar_datos.py correr.py ajustar_c.py ajustar_e.py congelar.py veredicto.py presupuesto.py
  tests/       una prueba por módulo; test_p1…test_p4; test_extremo_diminuto.py
  datos/ memoria/ .cache/     (fuera de git)
  resultados/                 (JSON y JSONL, dentro de git)
```

---

## Fase 0 — mecanismo y P1 a P4 con modelo diminuto

No se descarga ningún modelo. Solo se instalan librerías.

### Tarea 0: repositorio, entorno y límites

**Archivos:** crear `pyproject.toml`, `.gitignore`, `README.md`, `src/memoria_interna/limites.py`, `scripts/presupuesto.py`, `tests/test_limites.py`; copiar el diseño a `docs/`.

**Produce:** `RAM_MAX_GB = 10.0`, `DISCO_MAX_GB = 10.0`, `TANDA_MAX_MIN = 30.0`; `class PresupuestoExcedido(RuntimeError)`; `Reloj(max_minutos: float, ahora: Callable[[], float] = time.monotonic)` con `.agotado() -> bool`; `ram_proceso_gb() -> float` (pico de RSS más memoria del driver MPS); `disco_proyecto_gb(raiz: Path) -> float`; `swap_usado_gb() -> float`; `verificar_presupuesto(raiz: Path) -> None`.

- [ ] `git init` en `memoria-interna/`; `uv venv --python 3.13`; dependencias con versión exacta; `HF_HOME=.cache/hf` dentro del proyecto para que el disco medido incluya el modelo.
- [ ] Escribir las pruebas: `Reloj(31)` lanza `ValueError`; con reloj falso, `agotado()` pasa a `True` al cumplirse el tope; `verificar_presupuesto` lanza `PresupuestoExcedido` cuando `disco_proyecto_gb` devuelve 10,1; `HF_HOME` resuelve dentro de la raíz.
- [ ] `uv run pytest tests/test_limites.py -v` falla por módulo inexistente.
- [ ] Implementar `limites.py` y `scripts/presupuesto.py` (imprime RAM, disco, swap y estado térmico de `pmset -g therm`).
- [ ] Las pruebas pasan. `uv run python scripts/presupuesto.py` muestra disco del proyecto por debajo de 1,5 GB.
- [ ] Commit `chore: repositorio, entorno fijado y límites del Mac`.

### Tarea 1: modelo diminuto y atención registrada (P3)

**Archivos:** crear `src/memoria_interna/modelos.py`, `src/memoria_interna/atencion.py`, `tests/conftest.py`, `tests/test_p3_vacia.py`.

**Produce:**
- `modelo_diminuto(dtype: torch.dtype, semilla: int = 0, con_memoria: bool = True) -> Gemma2ForCausalLM`: `Gemma2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, query_pre_attn_scalar=16, sliding_window=64, max_position_embeddings=512, initializer_range=0.2)`, softcaps por defecto, pesos aleatorios, `eval()`, CPU.
- `NOMBRE = "memoria"`; `Filtro(k: int, umbral: float | None, puntaje: Literal["nativo", "coseno"])`; `Contexto(modo: Literal["leer", "grabar"], almacen, filtro, capas: frozenset[int] | None)` con `.llamadas: int` y `.grabado`; `registrar() -> None`; `usar(ctx) -> ContextManager`; `atencion_memoria(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kwargs) -> tuple[Tensor, Tensor]`.

- [ ] Escribir `test_p3_memoria_vacia`: logits del modelo con atención de fábrica (`con_memoria=False`) contra el mismo modelo con `"memoria"` y almacén vacío, sobre 30 ids aleatorios; diferencia máxima < 1e-9 en float64 y < 1e-4 en float32; `ctx.llamadas == 4`.
- [ ] La prueba falla por módulo inexistente.
- [ ] Implementar. En esta tarea `atencion_memoria` solo cubre memoria vacía y repite las operaciones de `eager_attention_forward` en el mismo orden (escala, softcap, máscara, softmax en float32, producto con los valores).
- [ ] La prueba pasa.
- [ ] Commit `feat: atención registrada equivalente a la original con memoria vacía (P3)`.

### Tarea 2: guardar y leer sin filtro (P1)

**Archivos:** crear `src/memoria_interna/almacen.py`, `src/memoria_interna/lectura.py`, `tests/test_p1_paridad.py`; modificar `atencion.py`.

**Produce:**
- `Nota(id: str, inicio: int, fin: int)`; `Almacen(llaves: tuple[Tensor, ...], valores: tuple[Tensor, ...], notas: tuple[Nota, ...], largo_pre: int, hueco: int)`, tensores por capa de forma `[cabezas_kv, tokens, dim_cabeza]`; `Almacen.vacio(modelo, largo_pre: int)`; `.con_nota(id, llaves, valores) -> Almacen`; `.total_tokens() -> int`.
- `codificar_nota(modelo, ids_pre: Tensor, ids_nota: Tensor) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]`.
- `posiciones(largo_pre: int, largo_ask: int, hueco: int) -> Tensor`; `logits_con_memoria(modelo, ids_pre, ids_ask, almacen, filtro=None, capas=None) -> Tensor` de forma `[len(ask), vocab]`.

Algoritmo de lectura dentro de `atencion_memoria` (lo único que firmas y pruebas no determinan):

```
s_loc = softcap((q · k_locᵀ) · escala) + máscara_nativa
s_mem = softcap((q · k_memᵀ) · escala)          # sin máscara causal ni ventana
pesos = softmax(cat[s_mem, s_loc], float32)
salida = pesos · cat[v_mem, v_loc]
```

- [ ] Escribir `test_p1_paridad_una_nota`: con `pre` de 5 ids, `nota` de 12 y `ask` de 20, los logits de `modelo(cat[pre, nota, ask])` en las posiciones de `ask` contra `logits_con_memoria(modelo, pre, ask, almacén con esa nota)`; < 1e-9 en float64, < 1e-4 en float32.
- [ ] Escribir los controles: `test_p1_falla_con_hueco_corrido` (hueco + 1 da diferencia > 1e-6) y `test_p1_falla_con_nota_recortada` (un token menos da diferencia > 1e-6).
- [ ] Las pruebas fallan.
- [ ] Implementar modo `grabar`, `Almacen`, `codificar_nota`, `posiciones` y la lectura.
- [ ] Las tres pruebas pasan y P3 sigue pasando.
- [ ] Commit `feat: guardar notas y leerlas por atención con paridad exacta (P1)`.

**Puerta:** si P1 no pasa en float64, se para. No se sigue con la tarea 3.

### Tarea 3: borrado (P2)

**Archivos:** modificar `almacen.py`; crear `tests/test_p2_borrado.py`.

**Produce:** `Almacen.sin_notas(ids: Collection[str]) -> Almacen` (recalcula `hueco`); `.guardar(ruta: Path) -> None`; `Almacen.cargar(ruta: Path, dispositivo: str) -> Almacen`.

- [ ] Escribir `test_p2_borrado_exacto`: almacén con n1, n2, n3 de largos 7, 15 y 9; `sin_notas({"n2"})` contra almacén construido desde cero con n1 y n3. `torch.equal` en llaves, valores y logits; `notas` y `hueco` iguales.
- [ ] Escribir `test_borrar_la_nota_mas_larga_ajusta_el_hueco`, `test_borrar_id_inexistente_lanza_KeyError` y `test_guardar_y_cargar_conserva_bits`.
- [ ] Fallan; implementar; pasan.
- [ ] Commit `feat: borrado exacto de notas (P2)`.

### Tarea 4: filtro por cabeza (P4)

**Archivos:** modificar `atencion.py`; crear `tests/test_p4_filtro.py`.

**Consume:** `Filtro`, `logits_con_memoria`. **Produce:** rama de filtro en `atencion_memoria`; con `filtro=None` es E0.

- [ ] Escribir `test_p4_filtro_neutro`: 3 notas; para `puntaje` en `("nativo", "coseno")` y `k` en `(total_tokens, total_tokens + 5)`, con `umbral=None`, `torch.equal` contra E0.
- [ ] Escribir `test_k1_deja_un_solo_recuerdo_por_cabeza_y_token` (los pesos de atención sobre la memoria tienen exactamente un valor mayor que cero por cabeza y token de consulta), `test_umbral_inalcanzable_equivale_a_memoria_vacia` (dentro de 1e-9 del almacén vacío con el mismo hueco) y `test_capas_restringe_la_inyeccion` (con `capas=frozenset()` da lo mismo que memoria vacía con el mismo hueco).
- [ ] Fallan; implementar; pasan.
- [ ] `uv run pytest --cov=memoria_interna --cov-fail-under=80` pasa.
- [ ] Commit `feat: filtro top-k con umbral por cabeza (P4)`.

**Puerta de la fase 0:** P1 a P4 en verde en float64 y float32. Revisión de código con el agente `python-reviewer`. Informe corto a Victor. Sin esto no se descarga Gemma.

---

## Día 1 — examen, brazos A a D, V0 y V1 en desarrollo

### Tarea 5: PrefEval, personas y candado de prueba

**Archivos:** crear `src/memoria_interna/prefeval.py`, `src/memoria_interna/personas.py`, `scripts/preparar_datos.py`, `tests/test_prefeval.py`, `tests/test_personas.py`.

**Produce:**
- `COMMIT = "50795054b5ff5f418d2b768a331d71e480f93331"`; `Unidad(id: str, tema: str, preferencia: str, pregunta: str, opciones: tuple[str, str, str, str])` con `opciones[0]` correcta; `descargar(destino: Path) -> None` (los 20 archivos de `benchmark_dataset/mcq_options/`, sin `travel_hotel copy.json`); `cargar(destino: Path) -> tuple[Unidad, ...]`.
- `SEMILLA = 20261127`; `DESARROLLO = ("d1", "d2")`; `PRUEBA = ("p1", "p2", "p3")`; `repartir(unidades, semilla) -> dict[str, tuple[Unidad, ...]]`; `class PruebaCerrada(RuntimeError)`; `cargar_persona(nombre: str, raiz: Path) -> tuple[Unidad, ...]`.

- [ ] Pruebas de `prefeval` con archivos sintéticos: rechaza un ítem sin 4 opciones distintas o con texto vacío; `cargar` devuelve ids estables `<tema>:<índice>`.
- [ ] Pruebas de `repartir` con datos sintéticos que incluyen textos repetidos: 5 personas de 200, disjuntas, unión de 1.000; ninguna preferencia ni pregunta repetida dentro de una persona; cada grupo de preferencia repetida queda entero en `PRUEBA` y en personas distintas; por tema, la diferencia entre la persona con más y con menos unidades es ≤ 2; misma semilla, mismo reparto.
- [ ] Prueba del candado: `cargar_persona("p1", raiz)` lanza `PruebaCerrada` si no existe `config/congelada.json`; `cargar_persona("d1", raiz)` funciona.
- [ ] Fallan; implementar; pasan.
- [ ] `uv run python scripts/preparar_datos.py` descarga, valida (1.000 unidades, 990 preferencias distintas) y escribe `datos/desarrollo/` y `datos/prueba/`. Imprime solo conteos y el hash de cada archivo; nunca el contenido de prueba. Los hashes van a `config/desarrollo.json`.
- [ ] `README.md` lleva la atribución y la licencia CC BY-NC 4.0 de PrefEval. `datos/` está en `.gitignore`.
- [ ] Commit `feat: datos de PrefEval, reparto en personas y candado de prueba`.

### Tarea 6: examen T1, T2 y bloque de T3

**Archivos:** crear `src/memoria_interna/examen.py`, `tests/test_examen.py`.

**Produce:** `Item(id: str, persona: str, examen: Literal["T1", "T2"], texto: str, opciones: tuple[str, ...], correcta: int, id_nota: str | None, guardada: bool)`; `items_t1(persona, unidades, semilla) -> tuple[Item, ...]`; `items_t2(persona, unidades, otras, semilla) -> tuple[Item, ...]`; `bloque_borrado(unidades, semilla, n: int = 50) -> frozenset[str]`.

- [ ] Pruebas: T1 da 200 ítems con las 4 opciones barajadas y la correcta 50 veces en cada letra; T2 da 400 ítems, 200 guardados y 200 no guardados, con `correcta` repartida mitad y mitad entre las dos posiciones de `("Yes", "No")`; ningún negativo coincide en texto con una nota de la persona; `bloque_borrado` devuelve 50 ids y es estable con la semilla.
- [ ] Fallan; implementar; pasan.
- [ ] Commit `feat: ítems de T1, T2 y bloque de borrado de T3`.

### Tarea 7: plantillas y puntuación

**Archivos:** crear `src/memoria_interna/plantillas.py`, `src/memoria_interna/puntuacion.py`, `tests/test_plantillas.py`, `tests/test_puntuacion.py`.

**Produce:** `Plantilla(nombre: str, encabezado: str, t1: str, t2: str)`; `CANDIDATAS: tuple[Plantilla, ...]` (4); `nota(preferencia: str) -> str`; `Piezas(ids_pre: Tensor, ids_notas: tuple[Tensor, ...], ids_ask: Tensor)`; `piezas(tokenizador, plantilla, item, textos_de_notas) -> Piezas`; `ids_de_opciones(tokenizador, etiquetas: Sequence[str]) -> list[int]`; `elegir(logits_ultimo: Tensor, ids: Sequence[int]) -> tuple[int, list[float]]`.

Texto fijo: T2 pregunta `Did I tell you this? "<enunciado>"` y pide `Yes` o `No`. T1 presenta la pregunta, las opciones `A.` a `D.` y pide una sola letra.

- [ ] Pruebas con un tokenizador de juguete: ninguna candidata contiene `preference`, `memory`, `remember` ni `note` en `encabezado`, `t1` ni `t2`; `piezas` con cero notas y con tres notas da el mismo `ids_pre` y el mismo `ids_ask`; `ids_de_opciones` lanza `ValueError` si una etiqueta ocupa más de un token; `elegir` devuelve el menor índice en empate y log-probabilidades que suman 1 al exponenciar.
- [ ] Fallan; implementar; pasan.
- [ ] Commit `feat: plantillas de prompt y puntuación por logits`.

### Tarea 8: evaluador reanudable y brazos A, B y D

**Archivos:** crear `src/memoria_interna/brazos.py`, `src/memoria_interna/evaluar.py`, `scripts/correr.py`, `tests/test_brazos.py`, `tests/test_evaluar.py`, `tests/test_extremo_diminuto.py`.

**Consume:** `logits_con_memoria`, `Almacen`, `piezas`, `elegir`, `Reloj`, `verificar_presupuesto`.

**Produce:** `Respuesta(indice: int, logprobs: tuple[float, ...], tokens_prompt: int, latencia_ms: float)`; `Recursos(modelo, tokenizador, plantilla, unidades, almacen, buscador, config)`; `responder(brazo: str, item: Item, recursos: Recursos) -> Respuesta | NoCabe`; `correr_tanda(brazo, persona, examen, borrado: bool, max_minutos: float, salida: Path, recursos) -> Resumen`.

Reglas: B recibe la nota del ítem; en T2 con enunciado nunca guardado recibe una nota al azar de la misma persona, elegida con semilla. D calcula una vez por persona el prefijo `PRE + todas las notas` con la caché nativa y la reutiliza; si los tokens pasan de `max_position_embeddings` o la RAM pasa de 10 GB, devuelve `NoCabe` y así se reporta. Cada línea del JSONL lleva id del ítem, brazo, persona, examen, elegido, correcta, log-probabilidades, tokens de prompt, latencia y hash de la configuración.

- [ ] Pruebas: los ids de B son exactamente `PRE + nota + ASK`; D con prefijo en caché da los mismos logits que el prompt completo (< 1e-9, float64), también con un prefijo de 200 tokens, más largo que la ventana de 64 del diminuto; `correr_tanda` con reloj falso se detiene al tope y deja el archivo consistente; al reanudar con una última línea truncada, la descarta y termina con cada ítem una sola vez; `max_minutos=31` lanza `ValueError`.
- [ ] `test_extremo_diminuto`: el examen sintético completo (2 personas de 8 notas) corre en A, B, D, E0 y E con el modelo diminuto y produce un JSONL por brazo.
- [ ] Fallan; implementar; pasan.
- [ ] Commit `feat: evaluador reanudable y brazos A, B y D`.

Si la prueba de caché de D falla por cómo `transformers` aplica la ventana con caché, D corre sin caché y se anota en la bitácora.

### Tarea 9: buscador y brazo C

**Archivos:** crear `src/memoria_interna/buscador.py`, `scripts/ajustar_c.py`, `tests/test_buscador.py`; modificar `brazos.py`.

**Produce:** `Buscador(vectores: Tensor, ids: tuple[str, ...])`; `Buscador.construir(codificar: Callable[[Sequence[str]], Tensor], notas: Mapping[str, str]) -> Buscador`; `.buscar(vector_consulta: Tensor, n: int) -> tuple[str, ...]`; `.sin(ids: Collection[str]) -> Buscador`; `codificador_bge(revision: str, prefijo: bool) -> Callable`.

- [ ] Pruebas con un codificador falso: `buscar` devuelve los `n` más parecidos en orden; `sin` quita notas y no devuelve ninguna borrada; la consulta de T1 es la pregunta sin opciones y la de T2 es el enunciado; en el prompt de C la nota más parecida queda junto a la pregunta.
- [ ] Fallan; implementar; pasan.
- [ ] Commit `feat: buscador por similitud y brazo C`.

### Tarea 10: estadística, criterios y veredicto

**Archivos:** crear `src/memoria_interna/estadistica.py`, `scripts/veredicto.py`, `tests/test_estadistica.py`.

**Produce:** `exactitud(aciertos: Sequence[bool]) -> float`; `bootstrap_pareado(a, b, estratos, n: int = 10_000, semilla: int = 0) -> tuple[float, float, float]`; `criterios(tabla) -> dict[str, Criterio]`; `veredicto(c: dict[str, Criterio]) -> str`.

Umbrales de 6.5 con las correcciones de Victor del 27 nov (bitácora, filas 13 y 14):

- V0 `B − A ≥ 20` en T1. V1 `B − C ≥ 10` en T1. C2 `E ≥ C − 5` en T2.
- "Ventaja demostrada" = `E − C ≥ 10` en T1 **e** intervalo de la diferencia que excluye el cero. Es lo que antes se llamaba C1.
- C3 (corregido): se cumple si (a) P2 pasa con el modelo real y (b) en las notas no borradas, `E` no baja 2 puntos o más con intervalo de la diferencia (después − antes) que excluya el cero, ni en T1 ni en T2. Las cifras de las notas borradas (T1 frente a A, y proporción de "sí" en T2) se reportan pero no deciden.
- Veredicto, por este orden:
  1. `No seguir` si falla C3, o si `E − C ≤ −10` en T1.
  2. Con ventaja demostrada: `Seguir` si C2 cumple, `A medias` si falla.
  3. Sin ventaja demostrada (incluye 10 o más con intervalo que toca el cero): `A medias` si C2 cumple, `No seguir` si falla.
  4. V0 incumplido detiene todo antes de llegar aquí. Con V1 incumplido el máximo es `A medias` (Seguir pasa a A medias).

`criterios` recibe `p2_real: bool` además de la tabla.

- [ ] Pruebas con tablas sintéticas en el borde: 19,9 no cumple V0 y 20,0 sí; lo mismo para 10, 5 y 2; ventaja no demostrada con `E − C = 12` e intervalo `[−1, 25]`; cada fila del veredicto con su caso (incluido `E − C = 12`, intervalo que toca el cero y C2 fallido → `No seguir`); C3 falla con `p2_real=False` aunque las cifras estén bien, y no falla con una baja de 3 puntos e intervalo que incluye el cero; `bootstrap_pareado` es estable con la semilla y da intervalo de ancho cero cuando `a == b`.
- [ ] Fallan; implementar; pasan.
- [ ] Commit `feat: bootstrap pareado, criterios y veredicto de la sección 6.5`.

Las combinaciones que 6.5 no nombraba quedaron resueltas por Victor el 27 nov (arriba).

### Tarea 11: descargar Gemma y prueba de humo

Requiere que Victor haya aceptado las condiciones de Gemma y que haya un token de lectura. El token llega por Klav o por `hf auth login` escrito por Victor; nunca por el chat ni al repositorio.

**Archivos:** modificar `modelos.py`; crear `tests/test_modelo_real.py` (marca `real`, fuera de la corrida normal).

**Produce:** `cargar_real(nombre: str, revision: str, dtype: torch.dtype, dispositivo: str) -> tuple[modelo, tokenizador]`.

- [ ] `scripts/presupuesto.py` confirma espacio. Descarga de `google/gemma-2-2b-it`, revisión `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8` (5,25 GB), en primer plano.
- [ ] `test_config_oficial`: 26 capas, 2.304 de ancho, 8 cabezas, 4 cabezas de llave-valor, `head_dim` 256, `attn_logit_softcapping` 50, `query_pre_attn_scalar` 256, `sliding_window` 4.096, `max_position_embeddings` 8.192. Si algo difiere de lo anotado, bitácora.
- [ ] `test_humo`: una pasada con `"memoria"` activa, 26 llamadas, RAM por debajo de 10 GB (el tope no se sube). Se anota la latencia.
- [ ] Selección de precisión (decisión 2 de Victor): float16 y bfloat16 en MPS sobre 20 ítems de desarrollo, con la misma regla de tolerancia `tol` de arriba. float16 si sale sin `nan`/`inf` y coincide con bfloat16; si no, bfloat16; si ninguna sirve, Qwen2.5-1.5B-Instruct. Se anota en la bitácora y se guarda en `config/desarrollo.json`.
- [ ] Commit `feat: carga del modelo real y prueba de humo`.

### Tarea 12: desarrollo de A a D, V0 y V1

- [ ] Contar tokens por nota con el tokenizador real, solo en `d1` y `d2`. Anotar si D cabe.
- [ ] Elegir plantilla: A y B en T1 de desarrollo con las 4 candidatas (3.200 pasadas). Gana la de mayor exactitud de B. Se guarda en `config/desarrollo.json`.
- [ ] Con esa plantilla: A y B en T2, D en T1 y T2, y `scripts/ajustar_c.py` para las 12 configuraciones de C (2 codificadores × 3 valores de `n` × con o sin prefijo).
- [ ] `uv run python scripts/veredicto.py --conjunto desarrollo` escribe `resultados/desarrollo/tabla.json` con valores absolutos de todos los brazos, V0 y V1.
- [ ] Commit `feat: resultados de desarrollo de los brazos A a D`.

**Puerta:** si V0 falla en desarrollo, se para y se habla con Victor. Si V1 falla en desarrollo, se le avisa y se sigue: el diseño manda correr la prueba aunque desarrollo pinte mal.

---

## Día 2 — P1 a P4 con el modelo real y E0

### Tarea 13: P1 a P4 con Gemma

**Archivos:** crear `tests/test_p_real.py` (marca `real`).

- [ ] Con la precisión elegida en la tarea 11: medir `d` (prompt entero contra caché nativa) y fijar `tol`; correr dos veces lo mismo en MPS para decidir si P2 y P4 exigen `torch.equal`; luego P1 a P4 con las tolerancias de la columna "Real" sobre 20 pares de nota y pregunta de `d1`.
- [ ] Medir MB por token guardado y GB por persona. Esperado por la configuración: 26 × 2 × 4 × 256 × 2 bytes ≈ 0,107 MB por token.
- [ ] Commit `test: P1 a P4 con el modelo real`.

**Puerta:** si P1 no pasa, no se avanza. Si la causa es precisión numérica, se para y se pregunta.

### Tarea 14: E0 en desarrollo

- [ ] `scripts/correr.py --brazo E0` en `d1` y `d2`, T1 y T2. La memoria de una persona se construye, se usa y se borra del disco antes de pasar a la siguiente.
- [ ] Actualizar `resultados/desarrollo/tabla.json`. Commit `feat: brazo E0 en desarrollo`.

## Día 3 — filtro E y ajuste en desarrollo

### Tarea 15: ajuste de E

**Archivos:** crear `scripts/ajustar_e.py`.

Búsqueda por etapas, como máximo 13 configuraciones más E0, todas sobre la misma memoria guardada:

1. `k` en {4, 8, 16, 32} con puntaje nativo, sin umbral, todas las capas.
2. Con el mejor `k`: nativo con umbral en {μ, μ + σ} (media y desviación del puntaje de memoria medidas en 20 preguntas de `d1`); coseno con umbral en {ninguno, 0,25, 0,5}.
3. Con lo mejor: capas en {0–12, 13–25, 9–17}.

Las etapas se deciden con T1 de desarrollo. T2 se corre para las 3 mejores y para E0.

Regla de selección, fija desde ahora: entre las que tienen T2 de desarrollo no más de 5 puntos por debajo de C, la de mayor T1. Si ninguna lo cumple, la de mayor T1. Empate dentro de 0,5 puntos: menor `k`, luego menos capas. E0 compite como candidata.

- [ ] Correr las etapas en tandas. Cada configuración deja su JSONL y una fila en `resultados/desarrollo/ajuste_e.json`.
- [ ] Aplicar la regla y escribir la elegida en `config/desarrollo.json`. Commit `feat: ajuste del filtro E en desarrollo`.

## Día 4 — congelar, prueba e informe

### Tarea 16: congelar

**Archivos:** crear `scripts/congelar.py`, `tests/test_congelar.py`; se genera `config/congelada.json`.

- [ ] Pruebas: `congelar.py` se niega si hay cambios sin commit en `src/` o `config/`; el evaluador se niega a tocar personas de prueba si el hash de `congelada.json` no coincide con el del commit etiquetado.
- [ ] `config/congelada.json` lleva modelo y revisión, precisión, plantilla, configuración de C y de E, semillas, commit de PrefEval, hashes del reparto y versiones.
- [ ] Commit `chore: configuración congelada` y etiqueta `congelado`. Desde aquí no cambia nada de `src/` ni `config/`.

### Tarea 17: la prueba, una vez

- [ ] Por cada persona de prueba: A, B, C, D, E0 y E en T1 y T2; luego el borrado de 50 notas y T1 y T2 en C, D y E. Unas 16.200 pasadas en tandas.
- [ ] Al completar, se escribe `resultados/prueba/COMPLETA`. Con ese archivo el evaluador se niega a volver a correr la prueba.
- [ ] Commit `feat: resultados de la prueba`.

### Tarea 18: veredicto e informe

**Archivos:** crear `src/memoria_interna/informe.py`, `tests/test_informe.py`, `INFORME.md`.

- [ ] Prueba: el informe incluye todos los brazos y pruebas con valores absolutos, latencia por pregunta, disco y RAM por nota y tokens de prompt por brazo, aunque algún criterio falle.
- [ ] `scripts/veredicto.py --conjunto prueba` y `INFORME.md` de una o dos páginas: tabla, veredicto según 6.5, lo que no funcionó y qué se probaría después. Dice de forma explícita que con varias notas la memoria es una aproximación (6.2). Añade (decisión 8 de Victor): `E − C` en T1 y T2 por persona de prueba, y A frente al 25% de azar en T1 (y 50% en T2).
- [ ] Preferencias contradictorias: por persona se cuentan los pares de notas con coseno ≥ 0,8 según el codificador del brazo C y se reportan como "pares candidatos". Es un conteo automático; no se revisa a mano el contenido de prueba.
- [ ] Commit `docs: informe y veredicto`.

## Aparte — brazo F (tope de 4 horas, reloj anotado en la bitácora)

### Tarea 19: Doc-to-LoRA

Ya verificado: el checkpoint `gemma_demo/checkpoint-80000/pytorch_model.bin` pesa 1,26 GB y su modelo base es `google/gemma-2-2b-it`. Obstáculos vistos al leer su código, sin probar: instalación solo para Linux con CUDA, `device="cuda"` por defecto, `torch.autocast(device_type="cuda")` fijo, codificador cuantizado a 4 bits con `bitsandbytes`, `transformers==4.51.3` y carga con `torch.load(weights_only=False)`.

- [ ] Antes de empezar: `scripts/presupuesto.py` con las memorias borradas; entorno aparte para sus versiones.
- [ ] Cargar el checkpoint con `weights_only=True`. Si no carga así, se para y se pregunta a Victor antes de usar `weights_only=False`, porque esa forma ejecuta el código que traiga el archivo.
- [ ] Probar `internalize` y una pasada en el Mac. Si exige cambios, cada uno va a la bitácora.
- [ ] Si corre: convertir las 200 notas por persona y evaluar T1, T2 y T3 con la misma puntuación. Su borrado es reconvertir sin la nota; se documenta que no es borrado por fila.
- [ ] Si no corre dentro del tope: motivo exacto en la bitácora y se cierra el brazo. Colab solo con aprobación de Victor.

## Preguntas abiertas

Ninguna. Victor resolvió las cuatro el 27 nov (bitácora, filas 13 a 20).
