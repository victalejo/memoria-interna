"""Regenera la tabla de la prueba, el veredicto y INFORME.md desde los JSONL de resultados/prueba/ (no carga el modelo).

  python scripts/veredicto.py --conjunto prueba
"""

import argparse
import json
import sys
from pathlib import Path

from memoria_interna import informe_prueba, informe_prueba_md

RAIZ = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", default="prueba", choices=["prueba"])
    ap.parse_args()
    t = informe_prueba.tabla_prueba(RAIZ)
    destino = RAIZ / "resultados" / "prueba"
    (destino / "tabla_prueba.md").write_text(informe_prueba_md.a_markdown_prueba(t))
    (destino / "INFORME.md").write_text(informe_prueba_md.a_informe(t))
    (destino / "veredicto.json").write_text(json.dumps({"veredicto": t["veredicto"], "criterios": t["criterios"], "auc_t2": t["auc_t2"]}, indent=1, default=list))
    (RAIZ / "INFORME.md").write_text(informe_prueba_md.a_informe(t))
    print("veredicto:", t["veredicto"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
