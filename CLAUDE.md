# memoria-interna

## Regla sobre las personas reales

Las notas y preguntas de personas reales viven fuera del repo, en `../memoria-interna-personas/`.

- **No abras, no listes, no busques ni leas nada de esa carpeta,** con ninguna herramienta, comando, guion o subagente. Tampoco sus copias.
- No pidas que te peguen su contenido en el chat, ni lo escribas en el repo, en la bitácora, en un commit o en una máquina externa.
- Lo único permitido es correr `scripts/exploracion/correr_personas.py` (`nueva`, `validar`, `medir`), que solo muestra identificadores, conteos y porcentajes. No lo cambies para que muestre textos.
- Si algo falla, trabaja con lo que imprime el programa o reproduce el fallo con la persona inventada (`correr_personas.py ensayo`). Si no alcanza, pregunta.

`.claude/settings.json` bloquea la lectura de la carpeta. El bloqueo no cubre un programa que abra los archivos por su cuenta: por eso la regla vale aunque el permiso no salte.
