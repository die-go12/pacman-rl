"""Genera figuras y datos del protocolo de Pac-Man sin ejecutar modelos."""
import argparse
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

from evaluacion.evaluador_comun import _resumen, consolidar

ROOT = Path(__file__).resolve().parents[2] / "resultados/comparacion_final"
BANCO = "6ff3525481b4a138952226c4ae16effaadf07cca1dbc6ad1245dd0a93bf87267"
PASOS = 19_988_480
NOMBRES = {"dqn": "DQN", "ppo": "PPO + PopArt", "gumbel": "Gumbel"}
TINTAS = ["#B8480E", "#007768", "#3C4DB9"]
TEXTO, GRIS = "#14253E", "#455D72"


def leer(ruta):
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        return list(csv.DictReader(archivo))


def estadisticas(valores):
    return dict(media=mean(valores), desviacion=stdev(valores))


def vidas(filas, nivel):
    entradas = [f["vidas_al_entrar"][str(nivel)] for f in filas if str(nivel) in f["vidas_al_entrar"]]
    return dict(n=len(entradas), media=mean(entradas) if entradas else None,
                conteos=[entradas.count(i) for i in (1, 2, 3)])


def validar_dqn(datos):
    if len(datos) != 3:
        raise ValueError("Se necesitan las tres semillas de DQN.")
    for s, d in enumerate(datos):
        if (d.get("size") != 20000 or d["seed"] != s or d["eval_seed"] != s or
                not d["name"].startswith(f"comparacion-final-20m-decay1m-seed{s}__") or
                d["steps"] != PASOS or d["bank"] != BANCO or d["games"] != 100 or
                not d["same"] or not d["checked"] or d["split"] != "100=34,200=33,300=33"):
            raise ValueError("DQN no corresponde al control oficial.")


def carpeta_dqn(semilla):
    datos = json.loads(Path(__file__).with_name("dqn_20k.json").read_text(encoding="utf-8"))
    validar_dqn(datos)
    carpeta = ROOT / "dqn" / f"seed{semilla}"
    cfg = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
    if (cfg["seed"], cfg["buffer_capacity"], cfg["epsilon_decay_steps"], cfg["total_steps_requested"]) != (
            semilla, 20_000, 1_000_000, PASOS):
        raise ValueError("Configuración DQN ajena al protocolo")
    return carpeta


def oficiales(metodo):
    grupo, total = [], []
    for s in range(3):
        base = carpeta_dqn(s) if metodo == "dqn" else ROOT / metodo / f"seed{s}"
        guardado = json.loads((base / "summary.json").read_text(encoding="utf-8"))
        filas = leer(base / "evaluation.csv")
        claves = ",".join(f["clave_inicio"] for f in filas)
        pares = [(int(f["semilla_evaluacion"]), int(f["episodio"])) for f in filas]
        if (hashlib.sha256(claves.encode("ascii")).hexdigest() != BANCO or guardado["banco"] != BANCO
                or pares != [(k, i) for k, n in [(100, 34), (200, 33), (300, 33)] for i in range(n)]
                or guardado["algoritmo"] != metodo or guardado["semilla_entrenamiento"] != s):
            raise ValueError(f"Banco o modelo inesperado en {base}")
        for f in filas:
            if (f["algoritmo"], f["semilla_entrenamiento"], f["conjunto"]) != (metodo, str(s), "final"):
                raise ValueError(f"Partida ajena en {base}")
            f["vidas_al_entrar"] = json.loads(f["vidas_al_entrar"])
            for k in ("nivel", "niveles_completados", "puntaje", "muertes", "pasos", "pastillas", "fantasmas"):
                f[k] = int(f[k])
        if any(guardado[k] != v for k, v in _resumen(filas).items()):
            raise ValueError(f"El resumen no coincide con las partidas de {base}")
        grupo.append(guardado)
        total.extend(filas)
    general = _resumen(total)
    return dict(**consolidar(grupo), maximo=general["nivel_maximo"], cortes=general["truncamientos"],
                semillas=[[s["puntaje_promedio"], s["niveles_completados_promedio"]] for s in grupo],
                llegadas=[vidas(total, i)["n"] for i in range(2, 7)],
                entradas={i: vidas(total, i) for i in range(2, general["nivel_maximo"] + 1)},
                secundarias={k: general[k] for k in ("muertes_por_1000_pasos", "pasos_promedio",
                                                     "pastillas_promedio", "fantasmas_promedio")})


def numero(valor, decimales=2):
    return f"{valor:,.{decimales}f}".translate(str.maketrans(",.", ".,"))


def pagina(titulo, subtitulo):
    fig = plt.figure(figsize=(16, 9), facecolor="#FAFBFD")
    fig.text(.055, .88, titulo, size=30, weight="bold", color=TEXTO)
    fig.text(.055, .817, subtitulo, size=17, color=GRIS)
    return fig


def eje(fig, rect, titulo):
    ax = fig.add_axes(rect, facecolor="none")
    ax.set_title(titulo, loc="left", fontsize=19, fontweight="bold", color=TEXTO, pad=17)
    for borde in ax.spines.values():
        borde.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9E1E9")
    ax.tick_params(labelsize=14, colors=GRIS, length=0, pad=10)
    return ax


def guardar(fig, ruta, nota):
    fig.text(.055, .048, nota, size=14, color=GRIS)
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def principales(datos, salida):
    fig = pagina("Gumbel logra el mayor puntaje y completa más niveles",
                 "Cada agente se entrenó tres veces. Las cifras muestran la media y la desviación estándar entre entrenamientos.")
    for i, (k, titulo) in enumerate([("puntaje", "Puntos por partida"), ("niveles_completados", "Niveles completados por partida")]):
        ax = eje(fig, [.08 + i * .48, .215, .38, .49], titulo)
        medias = [d[k]["media"] for d in datos.values()]
        ax.bar(range(3), medias, width=.56, color=TINTAS)
        ax.set_xticks(range(3), NOMBRES.values())
        ax.set_ylim(0, max(medias) * 1.23)
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: numero(x, 0)))
        for j, d in enumerate(datos.values()):
            m = d[k]
            etiqueta = numero(m["media"], i * 2) + " ± " + numero(m["desviacion"], i * 2)
            ax.annotate(etiqueta, (j, m["media"]), xytext=(0, 11), textcoords="offset points",
                        ha="center", weight="bold", color=TEXTO, size=14)
    guardar(fig, salida / "01_resultados.png",
            "100 partidas por modelo  •  19.988.480 transiciones reales por entrenamiento  •  Gumbel usa 16 simulaciones por decisión.")


def progresion(datos, salida):
    fig = pagina("Gumbel llegó al nivel 6 en el 80 % de las partidas",
                 "Para contar una llegada basta con entrar al nivel. Los porcentajes incluyen las 300 partidas de cada método.")
    ax = eje(fig, [.095, .20, .85, .505], "")
    for j, (nombre, d) in enumerate(datos.items()):
        x = [n + .23 * (j - 1) for n in range(2, 7)]
        y = [n / 3 for n in d["llegadas"]]
        barras = ax.bar(x, y, width=.21, color=TINTAS[j], label=NOMBRES[nombre])
        etiquetas = [numero(p, 0 if p.is_integer() else 1) + "%" for p in y]
        ax.bar_label(barras, labels=etiquetas, padding=7, fontsize=13, color=TINTAS[j], weight="bold")
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25), [f"{i}%" for i in range(0, 101, 25)])
    ax.set_xticks(range(2, 7), [f"Nivel {i}" for i in range(2, 7)])
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.025), fontsize=15)
    guardar(fig, salida / "02_progresion.png", "Llegaron al nivel 6: 0 partidas de DQN, 8 de PPO y 240 de Gumbel. Cada método registró un truncamiento.")


def estabilidad(datos, salida):
    fig = pagina("PPO presenta la menor variación entre entrenamientos",
                 "Cada marca representa la media de 100 partidas para una semilla. La distancia entre marcas muestra la dispersión.")
    for col, titulo in enumerate(["Puntaje", "Niveles completados"]):
        ax = eje(fig, [.08 + .485 * col, .21, .385, .475], titulo)
        for i, d in enumerate(datos.values()):
            puntos = [s[col] for s in d["semillas"]]
            ax.scatter(range(3), puntos, s=95, color=TINTAS[i], label=list(NOMBRES.values())[i])
            for semilla, valor in enumerate(puntos):
                ax.annotate(numero(valor, 2 * col), (semilla, valor), xytext=(0, -19 if i == col == 0 else 11),
                            textcoords="offset points", ha="center", fontsize=13, color=TINTAS[i], weight="bold")
        ax.set_xticks([0, 1, 2], ["Semilla 0", "Semilla 1", "Semilla 2"])
        ax.set_xlim(-.25, 2.25)
        ax.set_ylim((-7300, 76000) if col == 0 else (-.35, 9.8))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: numero(x, 0)))
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, frameon=False, loc="upper left",
               bbox_to_anchor=(.065, .79), fontsize=15)
    guardar(fig, salida / "03_semillas.png", "Las semillas son entrenamientos independientes. No son etapas de aprendizaje ni demuestran significancia estadística.")


def bloques(serie, pasos, campo, n):
    if len(serie) % n:
        raise ValueError("Los bloques deben cubrir la serie completa")
    tramo = len(serie) // n
    puntos = []
    for i in range(0, len(serie), tramo):
        bloque = serie[i:i + tramo]
        y = mean(float(f[campo]) for f in bloque if f[campo] != "")
        if not isfinite(y):
            raise ValueError(f"Valor no finito en {campo}")
        puntos.append((int(bloque[-1][pasos]), y))
    return puntos


def entrenamiento(metodo, salida):
    if metodo == "dqn":
        pasos, tiempo = "env_steps", "wall_time"
        campos = [("loss", "Pérdida TD (MSE)"), ("td_abs_mean", "Error TD absoluto"), ("q_mean", "Valor Q medio")]
    elif metodo == "ppo":
        pasos, tiempo = "pasos_entorno", "segundos_entrenamiento_acum"
        campos = [("perdida_actor", "Actor"), ("perdida_valor", "Crítico (escala log.)"), ("entropia", "Entropía")]
    else:
        pasos, tiempo = "env_steps", "wall_time"
        campos = [("policy_loss", "Política"), ("value_loss", "Valor")]
    fig = pagina(NOMBRES[metodo] + ": evolución del aprendizaje",
                 "Cada punto resume 163.840 transiciones reales. El eje horizontal indica los millones de transiciones acumuladas.")
    ancho = .92 / len(campos)
    ejes = [eje(fig, [.075 + i * ancho, .215, ancho - .076, .45], etiqueta) for i, (_, etiqueta) in enumerate(campos)]
    mediciones = []
    for s in range(3):
        carpeta = carpeta_dqn(s) if metodo == "dqn" else ROOT / metodo / f"seed{s}"
        registros = leer(carpeta / "training_metrics.csv")
        salto = {"dqn": 10240, "ppo": 1024, "gumbel": 16384}[metodo]
        if len(registros) != PASOS // salto or any(int(f[pasos]) != i * salto for i, f in enumerate(registros, 1)):
            raise ValueError("Registro incompleto o desordenado")
        detalle = dict(segundos=float(registros[-1][tiempo]))
        for ax, (campo, _) in zip(ejes, campos):
            if metodo == "dqn" and [i for i, f in enumerate(registros) if not f[campo]] != list(range(7)):
                raise ValueError("Revisar los registros de calentamiento de DQN")
            serie = bloques(registros, pasos, campo, 122)
            n = 1_638_400 // salto
            detalle[campo] = [mean(float(f[campo]) for f in ventana if f[campo] != "")
                              for ventana in (registros[:n], registros[-n:])]
            ax.plot([x / 1e6 for x, _ in serie], [y for _, y in serie], color=["#5641AE", "#007669", "#CF570D"][s],
                    lw=1.8, label=f"Semilla {s}")
            ax.set_xticks([0, 5, 10, 15, 20])
            ax.set_xlim(0, 20)
            if campo == "perdida_valor":
                ax.set_yscale("log")
                ax.set_yticks([.01, .03, .1, .3, 1, 3])
                ax.minorticks_off()
            else:
                ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.3g}".replace(".", ",")))
        mediciones.append(detalle)
    fig.legend(*ejes[0].get_legend_handles_labels(), ncol=3, loc="upper left", bbox_to_anchor=(.055, .79),
               fontsize=15, frameon=False)
    archivo = {"dqn": "07_dqn.png", "ppo": "04_ppo.png", "gumbel": "05_gumbel.png"}[metodo]
    nota = ("Los primeros siete registros de DQN aún no tienen actualizaciones. Se excluyen, sin asignarles una pérdida de cero."
            if metodo == "dqn" else "Cada eje tiene su propia escala. Las pérdidas de distintos algoritmos no miden el mismo objetivo.")
    guardar(fig, salida / archivo, nota)
    return mediciones


def supervivencia(datos, salida):
    fig = pagina("Gumbel conserva más vidas al avanzar",
                 "Promedio de vidas al entrar al nivel, solo entre las partidas que lo alcanzaron. Cada etiqueta incluye el número de llegadas.")
    ax = eje(fig, [.095, .215, .82, .47], "Vidas restantes")
    for nombre, color, dy in [("dqn", TINTAS[0], -24), ("ppo", TINTAS[1], 12), ("gumbel", TINTAS[2], 12)]:
        entradas = datos[nombre]["entradas"]
        niveles = range(2, min(6, datos[nombre]["maximo"]) + 1)
        ax.plot(niveles, [entradas[n]["media"] for n in niveles], color=color,
                marker="o", ms=10, lw=3, label=NOMBRES[nombre])
        for n in niveles:
            v = entradas[n]
            ax.annotate(f"{numero(v['media'])}  (n={v['n']})", (n, v["media"]), xytext=(0, dy),
                        textcoords="offset points", ha="center", fontsize=14, color=color, weight="bold")
    ax.set_xlim(1.56, 6.44)
    ax.set_ylim(.56, 3.22)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: numero(x, 1)))
    ax.set_xticks(range(2, 7), [f"Nivel {i}" for i in range(2, 7)])
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1.018), fontsize=15, frameon=False)
    guardar(fig, salida / "06_vidas.png", "DQN llegó al nivel 5 en cuatro partidas y nunca al 6. PPO llegó ocho veces al nivel 6; Gumbel, 240.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destino", type=Path, help="Directorio nuevo para las figuras y el resumen.")
    salida = parser.parse_args().destino
    datos = {metodo: oficiales(metodo) for metodo in NOMBRES}
    salida.mkdir(parents=True, exist_ok=False)
    principales(datos, salida)
    progresion(datos, salida)
    estabilidad(datos, salida)
    supervivencia(datos, salida)
    for nombre in NOMBRES:
        datos[nombre]["entrenamiento"] = entrenamiento(nombre, salida)
    (salida / "metricas.json").write_text(json.dumps(datos, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
