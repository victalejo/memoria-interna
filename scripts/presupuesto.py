"""Imprime RAM, disco, swap y estado térmico. Úsalo antes y después de cada tanda."""

import subprocess
from pathlib import Path

from memoria_interna import limites

RAIZ = Path(__file__).resolve().parent.parent


def main() -> None:
    print(f"RAM del proceso (pico): {limites.ram_proceso_gb():.2f} GB (tope {limites.RAM_MAX_GB})")
    print(f"Disco del proyecto:     {limites.disco_proyecto_gb(RAIZ):.2f} GB (tope {limites.DISCO_MAX_GB})")
    print(f"Swap usado:             {limites.swap_usado_gb():.2f} GB")
    termico = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    print("Térmico:", " | ".join(l.strip() for l in termico.splitlines() if l.strip()))
    limites.verificar_presupuesto(RAIZ)
    print("Presupuesto: OK")


if __name__ == "__main__":
    main()
