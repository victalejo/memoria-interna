# Cierre de la memoria interna

La idea era guardar las notas de una persona dentro del modelo, ya procesadas, en vez de escribirlas en el prompt. **Funciona, pero no demostró ser mejor que el prompt.** Se cierra el 26 de diciembre de 2026.

Las cifras son «pares correctos»: la misma pregunta hecha a dos personas con gustos opuestos, y el modelo acierta las dos. Entre paréntesis, el commit de cada una. Los corchetes son intervalos del 95 %.

## Demostrado con estos datos

- **Una nota en memoria se lee como en el prompt:** misma respuesta en 245 de 246 preguntas con Gemma 4 E4B (`a0f7207`).
- **Con 10 notas la memoria pierde** 12,2 puntos [−21,1; −4,1] contra el prompt, y no es más rápida: 101 ms contra 88 (`1dd27f0`).
- **Entrenar el buscador ayuda a encontrar la nota, en inglés.** En el examen cerrado la trae entre las 2 primeras en 292 de 320 preguntas, contra 259 del buscador sin entrenar: +10,3 puntos [+4,7; +16,2] (`40cfd6c`). El sistema completo sube de 47,5 % a 62,5 %, pero a la vez cambiaron el buscador, el número de notas (de 10 a 2) y el lugar (del prompt a la memoria).
- **Gemma 4 E4B necesita buscar:** con las 200 notas en el prompt acierta el 22,8 %; con las 10 que elige el buscador, el 52,8 % (`1dd27f0`).

## No demostrado

- **Que la memoria supere al prompt.** Con las mismas notas, en el examen: +4,4 puntos [−1,9; +10,6] (`40cfd6c`).
- **Que entrenar el buscador mejore por sí solo la respuesta.** Con 2 notas en el prompt en los dos casos: 58,1 % contra 50,0 %, +8,1 puntos [−0,6; +16,9] (`40cfd6c`).
- **Que el sistema sirva en español.** Con memoria llegó al 46,3 % (`7de1c43`). Lo mejor fue sin memoria, con 10 notas en el prompt: 52,8 % con Gemma 4 E4B (`1dd27f0`) y 59,3 % con el modelo mayor (`ce9edb1`).
- **Que funcione con notas de personas reales.** Esa prueba no se hizo: todos los textos son sintéticos.

## Dónde podría servir aún

En textos largos de un tema, consultados muchas veces, por el ahorro de tiempo. Con 3 notas de 1.000 tokens, Gemma 2 2B tarda 119 ms con la memoria comprimida a 8 bits y 2.384 ms leyendo el prompt entero (`5615056`). Tres cuidados, de la misma medida:

- si el prompt ya está en caché con las mismas notas y en el mismo orden, gana el prompt: 94 ms;
- la memoria ocupa mucho: 54 MB por nota de 1.000 tokens, con esa misma compresión a 8 bits;
- se midió el tiempo, no que responda bien: con notas largas de temas mezclados ese modelo leía mal, con memoria o sin ella.

## La última prueba: ¿basta un modelo mayor?

**No.** Gemma 4 26B A4B, con las 200 notas en el prompt, acierta el 48,0 %; se pedía el 80 %. Con la nota exacta sola llega al 97,6 %: sabe responder, pero no encuentra la nota entre 200. Con las 10 del buscador sube a 59,3 %. Ese camino también se abandona (`ce9edb1`).

Es una señal, no una confirmación: esos 123 pares se usaron muchas veces y se eligieron porque un modelo anterior los acertaba en inglés. El detalle está en `BITACORA.md`.
