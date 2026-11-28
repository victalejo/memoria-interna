"""Descarga PrefEval, valida, reparte en 5 personas y guarda. Solo imprime conteos y hashes.

Nunca imprime el contenido de las personas de prueba.
"""

import json
from collections import Counter
from pathlib import Path

from memoria_interna import personas, prefeval

RAIZ = Path(__file__).resolve().parent.parent


def main() -> None:
    crudo = RAIZ / "datos" / "prefeval"
    prefeval.descargar(crudo)
    unidades = prefeval.cargar(crudo)
    prefs = Counter(prefeval.normalizar(u.preferencia) for u in unidades)
    print(f"unidades: {len(unidades)} | preferencias distintas: {len(prefs)} "
          f"| filas con preferencia repetida: {sum(v for v in prefs.values() if v > 1)}")
    reparto = personas.repartir(unidades, personas.SEMILLA)
    hashes = personas.guardar_reparto(reparto, RAIZ)
    for nombre, h in hashes.items():
        print(f"{nombre}: {len(reparto[nombre])} unidades, sha256 {h[:16]}")
    config = RAIZ / "config" / "desarrollo.json"
    config.parent.mkdir(exist_ok=True)
    actual = json.loads(config.read_text()) if config.exists() else {}
    if "hashes_personas" in actual:  # en otra máquina: el reparto debe salir idéntico bit a bit
        personas.comparar_hashes(hashes, actual["hashes_personas"])
        print("hashes idénticos a los guardados en config/desarrollo.json")
    actual |= {"prefeval_commit": prefeval.COMMIT, "semilla_reparto": personas.SEMILLA, "hashes_personas": hashes}
    config.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
    print("reparto válido y guardado")


if __name__ == "__main__":
    main()
