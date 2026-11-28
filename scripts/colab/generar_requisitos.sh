#!/usr/bin/env bash
# Regenera scripts/colab/requisitos.txt desde uv.lock (mismas versiones; torch con CUDA en lugar de +cpu).
set -euo pipefail
cd "$(dirname "$0")/../.."
uv export --frozen --no-hashes --no-emit-project 2>/dev/null | python3 -c '
import sys
out = ["# Generado de uv.lock: mismas versiones fijadas. Único cambio: torch 2.15.0 con CUDA (PyPI) en lugar de +cpu."]
for l in sys.stdin.read().splitlines():
    if l.startswith("#") or not l.strip() or l.startswith("torch==2.15.0+cpu"):
        continue
    out.append("torch==2.15.0" if l.startswith("torch==2.15.0 ;") else l)
print("\n".join(out))
' > scripts/colab/requisitos.txt
