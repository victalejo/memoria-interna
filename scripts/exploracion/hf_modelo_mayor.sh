#!/usr/bin/env bash
# hf_selector_n.sh para el modelo mayor: mismas órdenes, con su bucket, su salida, las listas de N y las respuestas guardadas de Gemma 4 E4B. Fase: mayor.
export EXP_BUCKET=memoria-interna-modelo-mayor EXP_SALIDA=resultados/exploracion-modelo-mayor
export EXP_EXTRA="resultados/exploracion-selector-n/diagnostico/posiciones resultados/exploracion-selector-n/respuesta resultados/exploracion-lista-larga"
exec "$(dirname "$0")/hf_selector_n.sh" "$@"
