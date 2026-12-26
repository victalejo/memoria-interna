#!/usr/bin/env bash
# hf_selector_n.sh para la lista larga: mismas órdenes, con su bucket, su salida y las listas y respuestas guardadas de N. Fase: lista.
export EXP_BUCKET=memoria-interna-lista-larga EXP_SALIDA=resultados/exploracion-lista-larga
export EXP_EXTRA="resultados/exploracion-selector-n/diagnostico/posiciones resultados/exploracion-selector-n/respuesta"
exec "$(dirname "$0")/hf_selector_n.sh" "$@"
