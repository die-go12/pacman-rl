"""Partidas completas de evaluación. No guarda observaciones ni trayectorias."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import jax
import jax.numpy as jnp
import numpy as np

from pacman_az import env


FINAL = ((100, 34), (200, 33), (300, 33))
DESARROLLO = ((4242, 3),)
SEMILLAS_ENTRENAMIENTO = (0, 1, 2)


def _banco(distribucion):
    # Dividir cada grupo completo antes de formar lotes: cambiar la memoria
    # disponible en una laptop no debe cambiar el examen de ningún modelo.
    for semilla, cantidad in distribucion:
        agente, entorno = jax.random.split(jax.random.PRNGKey(semilla))
        inicios = np.asarray(jax.random.split(entorno, cantidad))
        acciones = np.asarray(jax.random.split(agente, cantidad))
        for i in range(cantidad):
            yield semilla, i, inicios[i], acciones[i]


def _partida(politica, inicio, clave):
    def paso(datos):
        estado, rng, muertes, pastillas, fantasmas, entradas, invalida, _ = datos
        rng, k = jax.random.split(rng)
        accion = jnp.asarray(politica(estado, k))
        if accion.shape != () or accion.dtype.kind not in "iu":
            raise TypeError("La política debe devolver una acción entera escalar.")
        fuera = (accion < 0) | (accion >= env.NUM_ACTIONS)
        nuevo, info = env.step(estado, jnp.where(fuera, 0, accion).astype(jnp.int32))
        entradas = jax.lax.cond(
            info.level_cleared,
            lambda v: v.at[estado.level - 1].set(nuevo.lives),
            lambda v: v,
            entradas,
        )
        return (nuevo, rng, muertes + info.died, pastillas + info.pellets_eaten,
                fantasmas + info.ghosts_eaten, entradas, invalida | fuera, info.stalled)

    # Cada tablero requiere al menos TOTAL_PELLETS movimientos. Conservar solo
    # las vidas al entrar a cada nivel, no un historial de MAX_STEPS imágenes.
    entradas = jnp.zeros(env.MAX_STEPS // env.TOTAL_PELLETS + 1, dtype=jnp.int32)
    cero = jnp.int32(0)
    estado, _, muertes, pastillas, fantasmas, entradas, invalida, sin_comer = jax.lax.while_loop(
        lambda datos: ~datos[0].terminated,
        paso, (env.reset(inicio), clave, cero, cero, cero, entradas, False, False),
    )
    return dict(puntaje=estado.score, pasos=estado.step, nivel=estado.level,
                muertes=muertes, pastillas=pastillas, fantasmas=fantasmas,
                vidas_restantes=estado.lives, entradas=entradas, invalida=invalida,
                truncada=estado.truncated, sin_comer=sin_comer)


def _filas(politica, banco, lote):
    simular = jax.jit(jax.vmap(lambda inicio, k: _partida(politica, inicio, k)))
    for offset in range(0, len(banco), lote):
        parte = banco[offset:offset + lote]
        _, _, inicios, acciones = zip(*parte)
        datos = jax.device_get(simular(np.stack(inicios), np.stack(acciones)))
        if datos["invalida"].any():
            raise ValueError("La política produjo una acción fuera del rango 0 a 3.")
        for i, (semilla, indice, inicio, _) in enumerate(parte):
            valores = {k: int(v[i]) for k, v in datos.items()
                       if k not in ("entradas", "invalida", "truncada", "sin_comer")}
            niveles = valores["nivel"] - 1
            vidas = {str(j+2): int(v) for j, v in enumerate(datos["entradas"][i, :niveles])}
            fin = "fin_vidas"
            if datos["truncada"][i]:
                fin = "sin_comer" if datos["sin_comer"][i] else "limite_pasos"
            yield dict(semilla_evaluacion=semilla, episodio=indice,
                       clave_inicio=f"{inicio[0]}:{inicio[1]}", **valores,
                       niveles_completados=niveles, vidas_al_entrar=vidas, fin=fin)


def _resumen(filas):
    maximo = max(f["nivel"] for f in filas)
    por_nivel = {}
    for nivel in range(2, max(3, maximo) + 1):
        vidas = [f["vidas_al_entrar"][str(nivel)] for f in filas if f["nivel"] >= nivel]
        por_nivel[str(nivel)] = dict(
            llegadas=len(vidas), porcentaje_llegadas=100 * len(vidas) / len(filas),
            vidas_promedio=mean(vidas) if vidas else None,
        )
    promedios = {campo + "_promedio": mean(f[campo] for f in filas)
                 for campo in ("puntaje", "niveles_completados", "pasos", "pastillas", "fantasmas")}
    return dict(**promedios, partidas=len(filas), nivel_maximo=maximo, por_nivel=por_nivel,
                truncamientos=sum(f["fin"] != "fin_vidas" for f in filas),
                muertes_por_1000_pasos=1000 * sum(f["muertes"] for f in filas) / sum(f["pasos"] for f in filas))


def evaluar(politica, *, algoritmo, semilla_entrenamiento, salida, final=False, lote=5, video=False):
    """Evalúa una política JAX (estado, clave) -> acción, sin modificar sus pesos.

    Por defecto usa tres partidas de desarrollo. Reservar final=True para el
    checkpoint definitivo. La carpeta de salida debe ser nueva para cada modelo.
    """
    if lote < 1:
        raise ValueError("El tamaño de lote debe ser positivo.")
    if final and (algoritmo not in ("dqn", "ppo", "gumbel")
                  or semilla_entrenamiento not in SEMILLAS_ENTRENAMIENTO):
        raise ValueError("Se requiere dqn, ppo o gumbel y semilla de entrenamiento 0, 1 o 2.")
    carpeta = Path(salida)
    if carpeta.exists():
        raise FileExistsError(f"Usa una carpeta de salida nueva: {carpeta}")
    banco = list(_banco(FINAL if final else DESARROLLO))
    modelo = dict(algoritmo=algoritmo, semilla_entrenamiento=semilla_entrenamiento,
                  conjunto="final" if final else "desarrollo")
    filas = [{**modelo, **f} for f in _filas(politica, banco, lote)]
    claves = [f["clave_inicio"] for f in filas]
    huella = hashlib.sha256(",".join(claves).encode("ascii")).hexdigest()
    resumen = dict(**modelo, banco=huella, version=1, jax=jax.__version__, **_resumen(filas))

    carpeta.mkdir(parents=True, exist_ok=False)
    with (carpeta / "evaluation.csv").open("x", encoding="utf-8", newline="") as archivo:
        tabla = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        tabla.writeheader()
        for fila in filas:
            tabla.writerow({**fila, "vidas_al_entrar": json.dumps(fila["vidas_al_entrar"])})
    with (carpeta / "summary.json").open("x", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, indent=2, ensure_ascii=False, allow_nan=False)
    if video:
        from visor import grabar_partida
        grabar_partida(politica, str(carpeta / "gameplay.mp4"), seed=4242, segundos=15)
    return resumen


def consolidar(resumenes):
    """Media y desviación muestral de las tres réplicas de un mismo algoritmo."""
    resumenes = list(resumenes)
    if sorted(r["semilla_entrenamiento"] for r in resumenes) != list(SEMILLAS_ENTRENAMIENTO):
        raise ValueError("Se necesita exactamente un resumen por semilla: 0, 1 y 2.")
    if any(r["conjunto"] != "final" or r["partidas"] != 100 for r in resumenes):
        raise ValueError("Se requieren tres evaluaciones finales de 100 partidas.")
    if len({(r["algoritmo"], r["banco"], r["version"]) for r in resumenes}) != 1:
        raise ValueError("No mezclar algoritmos, bancos o versiones del evaluador.")
    grupo = dict(algoritmo=resumenes[0]["algoritmo"], banco=resumenes[0]["banco"])
    for campo in ("puntaje", "niveles_completados"):
        valores = [r[campo + "_promedio"] for r in resumenes]
        grupo[campo] = dict(media=mean(valores), desviacion=stdev(valores))
    return grupo
