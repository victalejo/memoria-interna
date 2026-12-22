#!/usr/bin/env bash
# hf_pares.sh para el diagnóstico de lectura: mismas órdenes, con su salida, su programa, sus pruebas y su bucket.
export EXP_SALIDA=resultados/exploracion-diagnostico-lectura EXP_PROGRAMA=correr_lectura.py
export EXP_PRUEBAS=tests/test_exploracion_lectura.py EXP_BUCKET=memoria-interna-lectura
exec "$(dirname "$0")/hf_pares.sh" "$@"
