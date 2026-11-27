"""Mide la memoria con la vara correcta: anónima (la que mata) frente a la de archivo (recuperable).

Para la carga del modelo y para ítems de D: pico de RssAnon, de RssFile y de VmRSS (muestreados
cada 50 ms), `memory.peak` del cgroup y el desglose anon/file de `memory.stat`.
Lanzar con scripts/lanzar.sh. Solo personas de desarrollo.
"""

import copy
import json
import threading
import time
from pathlib import Path

import torch

import memoria_interna  # noqa: F401
from memoria_interna import brazos, entorno, examen, modelos, personas, plantillas

RAIZ = Path(__file__).resolve().parent.parent
GB = 1e9


def estado() -> dict:
    campos = {}
    for linea in Path("/proc/self/status").read_text().splitlines():
        k, _, v = linea.partition(":")
        if k in ("VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem"):
            campos[k] = int(v.split()[0]) * 1024
    return campos


def cgroup() -> dict:
    cg = entorno._cgroup_propio()
    stat = {}
    for l in (cg / "memory.stat").read_text().splitlines():
        k, v = l.split()
        if k in ("anon", "file", "file_mapped", "shmem", "kernel", "slab"):
            stat[k] = int(v)
    return {
        "memory.current": int((cg / "memory.current").read_text()),
        "memory.peak": int((cg / "memory.peak").read_text()),
        "memory.max": (cg / "memory.max").read_text().strip(),
        "oom_kill": [l for l in (cg / "memory.events").read_text().splitlines() if l.startswith("oom_kill")],
        **{f"stat.{k}": v for k, v in stat.items()},
    }


class Muestreador(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.pico = {"RssAnon": 0, "RssFile": 0, "VmRSS": 0, "cgroup.current": 0}
        self.parar = False

    def reiniciar(self):
        self.pico = {k: 0 for k in self.pico}

    def run(self):
        cg = entorno._cgroup_propio()
        while not self.parar:
            e = estado()
            for k in ("RssAnon", "RssFile", "VmRSS"):
                self.pico[k] = max(self.pico[k], e[k])
            self.pico["cgroup.current"] = max(self.pico["cgroup.current"], int((cg / "memory.current").read_text()))
            time.sleep(0.05)


def foto(nombre: str, m: Muestreador) -> dict:
    f = {"fase": nombre, "pico_muestreado_gb": {k: round(v / GB, 2) for k, v in m.pico.items()},
         "ahora_gb": {k: round(v / GB, 2) for k, v in estado().items()},
         "cgroup": {k: (round(v / GB, 2) if isinstance(v, int) else v) for k, v in cgroup().items()}}
    m.reiniciar()
    return f


if __name__ == "__main__":
    entorno.fijar_hilos()
    marcas = entorno.comprobar_marcas()
    m = Muestreador()
    m.start()
    fotos = []
    modelo, tok = modelos.cargar_real()
    fotos.append(foto("tras_cargar_el_modelo", m))
    d1 = personas.cargar_persona("d1", RAIZ)
    plantilla = plantillas.CANDIDATAS[0]
    rec = brazos.preparar(modelo, tok, plantilla, d1, brazos=set(), semilla=personas.SEMILLA)
    m.reiniciar()
    pref = brazos._prefijo(modelo, tok, rec.ids_pre, rec.textos, 512)
    fotos.append(foto("tras_construir_el_prefijo_de_D", m))
    rec = brazos.replace(rec, prefijo_d=pref)
    items = examen.items_t1("d1", d1, personas.SEMILLA)[:5]
    for i, it in enumerate(items, 1):
        brazos.responder("D", it, rec)
        if i in (1, 5):
            fotos.append(foto(f"tras_{i}_item(s)_de_D", m))
    m.parar = True
    print(json.dumps({"marcas": marcas, "fotos": fotos}, indent=1))
