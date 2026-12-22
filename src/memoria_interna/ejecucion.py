"""Ítems y recursos de cada trabajo: lo que `correr.py` necesita para ejecutar una tanda."""

from __future__ import annotations

import gc
import json
from pathlib import Path

from memoria_interna import brazos, examen, personas
from memoria_interna.almacen import Almacen
from memoria_interna.atencion import Filtro
from memoria_interna.bloques import RANGOS_CAPAS, ConfigC, ConfigE, Trabajo
from memoria_interna.lectura import construir_almacen
from memoria_interna.limites import devolver_memoria
from memoria_interna.plantillas import CANDIDATAS


def filtro_de(c: ConfigE, mu: float | None = None, sigma: float | None = None) -> Filtro:
    """El `Filtro` de una configuración de E. «mu» y «mu+sigma» se resuelven con la calibración del ajuste."""
    if c.umbral in ("mu", "mu+sigma"):
        if mu is None or sigma is None:
            raise ValueError("el umbral μ/σ no está calibrado (correr `correr.py calibrar-e`)")
        umbral = mu if c.umbral == "mu" else mu + sigma
    else:
        umbral = c.umbral
    capas = None if c.capas is None else frozenset(range(RANGOS_CAPAS[c.capas][0], RANGOS_CAPAS[c.capas][1] + 1))
    return Filtro(k=c.k, umbral=umbral, puntaje=c.puntaje, capas=capas)


def dispositivo_de(modelo) -> str:
    return next(modelo.parameters()).device.type


def plantilla_de(nombre: str):
    return next(p for p in CANDIDATAS if p.nombre == nombre)


def unidades_de(persona: str, raiz: Path):
    return personas.cargar_persona(persona, raiz)


def items_de(t: Trabajo, raiz: Path):
    us = unidades_de(t.persona, raiz)
    if t.examen == "T1":
        return examen.items_t1(t.persona, us, personas.SEMILLA)
    conjunto = personas.DESARROLLO if t.persona in personas.DESARROLLO else personas.PRUEBA
    otras = tuple(u for n in conjunto if n != t.persona for u in unidades_de(n, raiz))
    return examen.items_t2(t.persona, us, otras, personas.SEMILLA)


def calcular_recuperadas(raiz: Path, plantilla: str, n: int, codificador, conjunto=personas.DESARROLLO) -> dict:
    """Notas que C trae en cada pregunta de T1 (la más parecida primero), sin cargar el modelo de lenguaje.

    Es la misma operación que hace el brazo C (índice de la persona, consulta = la pregunta, top-n), por lo que
    reproduce lo que trajo en una corrida que no guardó las recuperadas.
    """
    from memoria_interna.buscador import Buscador

    salida = {}
    for persona in conjunto:
        buscador = Buscador.construir(codificador.documentos, {u.id: u.preferencia for u in unidades_de(persona, raiz)})
        for item in items_de(Trabajo("A", persona, "T1", plantilla), raiz):
            salida[item.id] = list(buscador.buscar(codificador.consulta([item.texto])[0], n))
    return salida


def guardar_recuperadas(raiz: Path, config_c: str, recuperadas: dict, conjunto: str = "desarrollo") -> Path:
    ruta = raiz / "resultados" / conjunto / f"C__{config_c}" / "recuperadas.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(recuperadas))
    return ruta


class Ejecutor:
    """Prepara y guarda los recursos de cada brazo; libera los pesados al cambiar de persona."""

    def __init__(self, modelo, tokenizador, raiz: Path, config: dict | None = None) -> None:
        self.modelo, self.tok, self.raiz = modelo, tokenizador, raiz
        self.config = config or {}  # e_mu y e_sigma para los umbrales relativos de E
        self._cache: dict = {}
        self._almacenes: dict = {}  # memoria completa por (persona, plantilla), compartida por E0, E y E0N
        self._codificadores: dict = {}
        self._borrados: dict = {}  # recursos tras el borrado de T3, por (brazo, persona, configuración)

    def codificador(self, c: ConfigC):
        from memoria_interna import modelos
        from memoria_interna.buscador import CodificadorBge

        clave = (c.modelo, c.prefijo)
        if clave not in self._codificadores:
            nombre, revision = modelos.BGE[c.modelo]
            self._codificadores[clave] = CodificadorBge(nombre, revision, prefijo_consulta=c.prefijo)
        return self._codificadores[clave]

    def _liberar_pesados(self, persona: str) -> None:
        for clave in [k for k in self._cache if k[0] in ("D", "E", "E0", "E0N") and k[1] != persona]:
            del self._cache[clave]
        for clave in [k for k in self._almacenes if k[1] != persona]:
            del self._almacenes[clave]
        for clave in [k for k in self._borrados if k[1] != persona]:
            del self._borrados[clave]
        devolver_memoria()

    def almacen(self, persona: str, plantilla: str) -> Almacen:
        """Memoria de una persona: se carga de disco si ya existe, si no se construye y se guarda."""
        carpeta = self.raiz / "memoria" / f"{persona}__{plantilla}"
        if (carpeta / "kv.safetensors").exists():
            return Almacen.cargar(carpeta, dispositivo_de(self.modelo))
        pl = plantilla_de(plantilla)
        pre = brazos.plantillas.pre_ids(self.tok, pl)
        notas = {u.id: brazos._ids_nota(self.tok, u.preferencia) for u in unidades_de(persona, self.raiz)}
        almacen = construir_almacen(self.modelo, pre, notas)
        almacen.guardar(carpeta)
        devolver_memoria()
        return almacen

    def _almacen_compartido(self, persona: str, plantilla: str):
        clave = ("ALM", persona, plantilla)
        if clave not in self._almacenes:
            self._almacenes[clave] = self.almacen(persona, plantilla)
        return self._almacenes[clave]

    def para(self, brazo: str, persona: str, plantilla: str, config_c: ConfigC | None = None,
             filtro: Filtro | None = None, filtro_nombre: str = "", n: int | None = None):
        clave = (brazo, persona, plantilla, config_c.nombre if config_c else None, filtro_nombre, n)
        if clave in self._cache:
            return self._cache[clave]
        if brazo in ("D", "E0", "E", "E0N"):
            self._liberar_pesados(persona)
        us, pl = unidades_de(persona, self.raiz), plantilla_de(plantilla)
        comun = dict(semilla=personas.SEMILLA)
        if brazo in ("A", "B"):
            rec = brazos.preparar(self.modelo, self.tok, pl, us, brazos=set(), **comun)
        elif brazo == "C":
            cod = self.codificador(config_c)
            rec = brazos.preparar(self.modelo, self.tok, pl, us, brazos={"C"}, codificar_docs=cod.documentos,
                                  codificar_consulta=cod.consulta, n_notas_c=config_c.n, **comun)
        elif brazo == "D":
            rec = brazos.preparar(self.modelo, self.tok, pl, us, brazos={"D"}, **comun)
        else:  # E0 / E
            base = brazos.preparar(self.modelo, self.tok, pl, us, brazos=set(), **comun)
            rec = brazos.replace(base, almacen=self._almacen_compartido(persona, plantilla), filtro=filtro, n_memoria=n)
        self._cache[clave] = rec
        return rec

    def borradas(self, persona: str) -> frozenset[str]:
        """Las 50 notas que se borran en T3 (fijas con la semilla del reparto)."""
        return examen.bloque_borrado(unidades_de(persona, self.raiz), personas.SEMILLA)

    def recursos(self, t: Trabajo):
        if t.fase == "borrado":
            nombre = t.config_c.nombre if t.config_c else (t.config_e.nombre if t.config_e else None)
            clave = (t.brazo, t.persona, t.plantilla, nombre)
            if clave not in self._borrados:
                from dataclasses import replace

                if t.brazo in ("D", "E0", "E"):
                    self._liberar_pesados(t.persona)
                base = self.recursos(replace(t, fase="base"))
                self._borrados[clave] = base.sin_notas(self.borradas(t.persona))
                devolver_memoria()
            return self._borrados[clave]
        if t.config_e is not None:
            f = filtro_de(t.config_e, self.config.get("e_mu"), self.config.get("e_sigma"))
            return self.para(t.brazo, t.persona, t.plantilla, filtro=f, filtro_nombre=t.config_e.nombre)
        return self.para(t.brazo, t.persona, t.plantilla, t.config_c, n=t.n_notas)
