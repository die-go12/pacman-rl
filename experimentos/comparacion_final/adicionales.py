"""Recalcula los contrastes de la presentación sin reentrenar ni escribir archivos."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

BASE = Path(__file__).resolve().parents[2] / "resultados"
OFICIAL = BASE / "comparacion_final"
EXTRA = BASE / "adicionales"


def leer(ruta):
    return json.loads(ruta.read_text(encoding="utf-8-sig"))


def verificar(condicion, origen):
    if not condicion:
        raise ValueError(f"Evidencia inconsistente: {origen}")


def partidas(carpeta, semilla, banco):
    with (carpeta / "evaluation.csv").open(encoding="utf-8-sig", newline="") as archivo:
        filas = list(csv.DictReader(archivo))
    ficha = leer(carpeta / "summary.json")
    verificar(ficha["banco"] == banco and len(filas) == ficha["partidas"] == 100, carpeta)
    niveles = {}
    for fila in filas:
        clave = (fila["semilla_evaluacion"], fila["episodio"], fila["clave_inicio"])
        verificar(int(fila["semilla_entrenamiento"]) == semilla and clave not in niveles, carpeta)
        niveles[clave] = int(fila["niveles_completados"])
        verificar(niveles[clave] + 1 == int(fila["nivel"]), carpeta)
    verificar(abs(mean(niveles.values()) - ficha["niveles_completados_promedio"]) < 1e-8, carpeta)
    return niveles


def comparar(semilla, control, variantes):
    banco = leer(control / "summary.json")["banco"]
    base = partidas(control, semilla, banco)
    otros = [partidas(ruta, semilla, banco) for ruta in variantes]
    for ruta, datos in zip(variantes, otros):
        verificar(datos.keys() == base.keys(), ruta)
    return base, *otros


def estadisticas(grupos):
    medias = [mean(g.values()) for g in grupos]
    return {"por_semilla": medias, "media": mean(medias), "desv_muestral": stdev(medias),
            "llegadas_n2": [sum(n >= 1 for n in g.values()) for g in grupos]}


def dqn():
    raiz = EXTRA / "dqn"
    final, desarrollo = [], []
    for s in range(3):
        seed = f"seed{s}"
        pastillas, memoria = raiz / "pastillas20m" / seed, raiz / "memoria40k" / seed
        for carpeta, modo, capacidad in [(pastillas, "comparison-pellets", 20_000),
                                          (memoria, "comparison", 40_000)]:
            cfg = leer(carpeta / "config.json")
            verificar(cfg["seed"] == s and cfg["total_steps_requested"] == 19_988_480
                      and cfg["reward_mode"] == modo and cfg["reward_scale"] == 0.1
                      and cfg["buffer_capacity"] == capacidad, carpeta)
        final.append(comparar(s, OFICIAL / "dqn" / seed, [pastillas, memoria]))
        desarrollo.append(comparar(s, raiz / "comun_dev" / seed / "004997120",
                                    [raiz / "pastillas5m" / seed]))
    datos = {k: estadisticas(g) for k, g in zip(("comun", "pastillas", "memoria40k"), zip(*final))}
    datos["desarrollo_5m"] = {k: estadisticas(g)["llegadas_n2"]
                              for k, g in zip(("comun", "pastillas"), zip(*desarrollo))}
    return datos


def gumbel():
    pares, diferencias = [], []
    for s in range(3):
        control = OFICIAL / "gumbel" / f"seed{s}"
        directa = EXTRA / "gumbel" / "sin_busqueda" / f"seed{s}"
        modelo = leer(control / "complete.json")
        prueba = leer(directa / "verificacion.json")
        verificar(prueba["checkpoint_sha256"] == modelo["sha256"]
                  and modelo["config"]["num_simulations"] == 16
                  and prueba["evaluation_simulations"] == 0, directa)
        for archivo, llave in [("evaluation.csv", "csv_sha256"), ("summary.json", "summary_sha256")]:
            verificar(sha256((directa / archivo).read_bytes()).hexdigest() == prueba[llave], directa)
        con, sin = comparar(s, control, [directa])
        pares.append((con, sin))
        diferencias.extend(con[k] - sin[k] for k in con)
    con, sin = zip(*pares)
    return {"con_busqueda": estadisticas(con), "sin_busqueda": estadisticas(sin),
            "pares": len(diferencias), "diferencia_media": mean(diferencias)}


def ppo():
    datos = leer(EXTRA / "ppo_popart.json")
    salida = {}
    for brazo in ("control", "popart"):
        modelos = sorted((r for r in datos["per_model"] if r["arm"] == brazo),
                         key=lambda r: r["training_seed"])
        verificar([r["training_seed"] for r in modelos] == [0, 1, 2], brazo)
        total = sum(r["partidas_evaluadas"] for r in modelos)
        llegadas = [r["partidas_nivel_3"] for r in modelos]
        salida[brazo] = {"llegadas_n3": llegadas, "partidas": total, "porcentaje": 100 * sum(llegadas) / total}
    return salida


def resumen():
    return {"dqn": dqn(), "ppo": ppo(), "gumbel": gumbel()}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(resumen(), indent=2, ensure_ascii=False))
