"""Genera las figuras de entrenamiento y evaluación de los experimentos de DQN."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator


RAIZ = Path(__file__).resolve().parents[2]
CORRIDAS = RAIZ / "experimentos/dqn/corridas-comparacion"
RUNS = RAIZ / "runs/dqn"
CONTROL_DESARROLLO = RUNS / "diagnostico-comun-hitos-dev123"
SEMILLAS = (0, 1, 2)
HITOS = (4_997_120, 9_994_240, 14_991_360, 19_988_480)
SEMILLAS_ORIGINAL = (0, 1, 3)
HITOS_ORIGINAL = tuple(range(19_200_000, 20_000_001, 200_000))
VENTANA_TASAS = 1_000_000
VENTANA_MEDIANA = 250_000
CAMPOS_ENTRENAMIENTO = (
    "env_steps", "levels_cleared", "reward_total_original", "deaths",
    "loss", "td_abs_mean", "q_mean",
)

COMUN = ("Común · replay 20k", "#27649B")
REPLAY_40K = ("Replay 40k", "#A84722")
EPSILON_4M = ("Decaimiento de ε de 4 M", "#586579")
PELLETS = ("Recompensa pellets", "#00775A")
RECOMPENSA_COMUN = ("Recompensa común", COMUN[1])
CONFIGURACION_COMUN = ("Configuración común", COMUN[1])
ORIGINAL = ("Recompensa original", "#754A82")
TINTA = "#152539"
SECUNDARIO = "#46586B"
ESTILOS_LINEA = ("-", "--", "-.")


def leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def buscar_corridas(prefijo, *, raiz=CORRIDAS, semillas=SEMILLAS):
    corridas = {}
    for ruta in sorted(raiz.glob(f"{prefijo}-seed*__*")):
        semilla = leer_json(ruta / "config.json")["seed"]
        if semilla in corridas:
            raise ValueError(f"Hay más de una corrida de {prefijo} para la semilla {semilla}.")
        corridas[semilla] = ruta
    if set(corridas) != set(semillas):
        raise ValueError(f"Se necesitan las semillas {semillas} para {prefijo}.")
    return corridas


def niveles_por_tramo(ruta):
    with (ruta / "training_metrics.csv").open(encoding="utf-8", newline="") as archivo:
        acumulados = {
            int(fila["env_steps"]): int(fila["levels_cleared"])
            for fila in csv.DictReader(archivo)
            if int(fila["env_steps"]) in HITOS
        }
    faltantes = set(HITOS) - acumulados.keys()
    if faltantes:
        raise ValueError(f"Faltan hitos en {ruta}: {sorted(faltantes)}")
    conteos = [0] + [acumulados[hito] for hito in HITOS]
    return [fin - inicio for inicio, fin in zip(conteos, conteos[1:])]


def leer_entrenamiento(ruta, campos=CAMPOS_ENTRENAMIENTO):
    registro_csv = ruta / "training_metrics.csv"
    if registro_csv.is_file():
        with registro_csv.open(encoding="utf-8", newline="") as archivo:
            filas = list(csv.DictReader(archivo))
    else:
        with (ruta / "metrics.jsonl").open(encoding="utf-8") as archivo:
            filas = [json.loads(linea) for linea in archivo]
    registros = {
        campo: np.array([
            float(fila[campo]) if fila[campo] not in ("", None) else np.nan
            for fila in filas
        ])
        for campo in campos
    }
    pasos = registros["env_steps"]
    if not pasos.size or not np.all(np.isfinite(pasos)) or not np.all(np.diff(pasos) > 0):
        raise ValueError(f"Las transiciones deben estar ordenadas en {ruta}.")
    return registros


def ruta_desarrollo(semilla, hito):
    return CONTROL_DESARROLLO / f"seed{semilla}/{hito:09d}/summary.json"


def ruta_evaluacion_original(corrida, hito):
    return corrida / f"evaluacion_comun_dev_seed123/{hito:09d}/summary.json"


def leer_evaluaciones(grupos, conjunto, *, semillas=SEMILLAS):
    evaluaciones = {}
    condiciones = set()
    for grupo, rutas in grupos.items():
        evaluaciones[grupo] = []
        for semilla in semillas:
            ruta = rutas[semilla]
            resumen = leer_json(ruta)
            observado = (
                resumen["algoritmo"],
                resumen["semilla_entrenamiento"],
                resumen["conjunto"],
                resumen["partidas"],
            )
            if observado != ("dqn", semilla, conjunto, 100):
                raise ValueError(f"Protocolo de evaluación inesperado en {ruta}: {observado}")
            condiciones.add((resumen["banco"], resumen["version"]))
            evaluaciones[grupo].append(resumen)
    if len(condiciones) != 1:
        raise ValueError(f"El gráfico de {conjunto} requiere el mismo banco y evaluador.")
    return evaluaciones


def entero(valor):
    return f"{valor:,.0f}".replace(",", ".")


def decimal(valor):
    return f"{valor:.2f}".replace(".", ",")


def porcentaje(valor):
    return f"{entero(valor)} %"


def figura(paneles, titulo, subtitulo, grupos, nota, *, filas=1, compartir_y=False, lineas=False):
    fig, ejes = plt.subplots(
        filas,
        paneles,
        figsize=(14 if paneles == 3 else 11, 5.8 if filas == 1 else 8.4),
        squeeze=False,
        sharey="row" if compartir_y else False,
    )
    fig.subplots_adjust(
        left=0.08,
        right=0.975,
        bottom=0.18 if filas == 1 else 0.14,
        top=0.71 if filas == 1 else 0.77,
        wspace=0.33,
        hspace=0.34,
    )
    fig.text(0.055, 0.94, titulo, fontsize=23, weight="bold", color=TINTA, va="top")
    fig.text(0.055, 0.859 if filas == 1 else 0.88, subtitulo, fontsize=12, color=SECUNDARIO, va="top")
    if lineas:
        leyenda = [
            Line2D([], [], color=color, linestyle=estilo, linewidth=2, label=nombre)
            for (nombre, color), estilo in zip(grupos, ESTILOS_LINEA[:len(grupos)], strict=True)
        ]
    else:
        leyenda = [Patch(facecolor=color, label=nombre) for nombre, color in grupos]
    fig.legend(
        handles=leyenda,
        loc="upper left",
        bbox_to_anchor=(0.053, 0.818 if filas == 1 else 0.843),
        borderaxespad=0,
        frameon=False,
        ncol=len(grupos),
        fontsize=11,
        labelcolor=TINTA,
    )
    fig.text(0.055, 0.068, nota, fontsize=10, color=SECUNDARIO, va="center")
    return fig, ejes


def estilo_eje(eje, formato):
    eje.set_axisbelow(True)
    eje.grid(axis="y", color="#DCE5EF", linewidth=0.8)
    eje.spines[["top", "right", "left"]].set_visible(False)
    eje.spines["bottom"].set_color("#ADBCCA")
    eje.tick_params(axis="both", which="both", length=0, labelsize=10, colors=SECUNDARIO)
    if eje.get_yscale() == "linear":
        eje.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=formato is entero))
    eje.yaxis.set_major_formatter(FuncFormatter(lambda valor, _: formato(valor)))


def barras(eje, series, etiquetas, formato, mostrar_ceros=True):
    ancho = 0.78 / len(series)
    for indice, ((_, color), valores) in enumerate(series.items()):
        desplazamiento = (indice - (len(series) - 1) / 2) * ancho
        posiciones = [x + desplazamiento for x in range(len(etiquetas))]
        barras_grupo = eje.bar(posiciones, valores, ancho * 0.9, color=color, zorder=3)
        eje.bar_label(
            barras_grupo,
            labels=[formato(v) if v or mostrar_ceros else "" for v in valores],
            padding=4,
            fontsize=10,
            color=TINTA,
        )

    eje.set_xticks(range(len(etiquetas)), etiquetas)
    estilo_eje(eje, formato)


def graficar_entrenamiento(grupos, salida):
    fig, ejes = figura(
        3,
        "Cómo evolucionó DQN durante el entrenamiento",
        "Niveles completados en cada tramo de entrenamiento con la recompensa común",
        grupos,
        "Cada tramo tiene 4.997.120 transiciones. La escala vertical cambia según la semilla. "
        "Un espacio sin barra indica cero niveles.",
    )
    tramos = ("0–5 M", "5–10 M", "10–15 M", "15–20 M")
    for semilla, eje in zip(SEMILLAS, ejes[0], strict=True):
        series = {grupo: niveles_por_tramo(rutas[semilla]) for grupo, rutas in grupos.items()}
        barras(eje, series, tramos, entero, mostrar_ceros=False)
        eje.set_title(f"Semilla {semilla}", loc="left", weight="bold", fontsize=13, color=TINTA)
        eje.set_ylim(0, max(1, 1.2 * max(max(valores) for valores in series.values())))
    ejes[0, 0].set_ylabel("Niveles completados", color=SECUNDARIO)
    fig.supxlabel("Tramo de entrenamiento (millones de transiciones)", y=0.12, color=SECUNDARIO)
    fig.savefig(salida, dpi=200, facecolor="white")
    plt.close(fig)


def graficar_evaluacion(
    evaluaciones, titulo, subtitulo, nota, metricas, salida, *, semillas=SEMILLAS, filas=1
):
    fig, ejes = figura(len(metricas) // filas, titulo, subtitulo, evaluaciones, nota, filas=filas)
    etiquetas = [f"Semilla {semilla}" for semilla in semillas]
    for eje, (nombre, medir, formato) in zip(ejes.flat, metricas, strict=True):
        series = {
            grupo: [medir(resumen) for resumen in resumenes]
            for grupo, resumenes in evaluaciones.items()
        }
        barras(eje, series, etiquetas, formato)
        eje.set_title(nombre, loc="left", weight="bold", fontsize=13, color=TINTA)
        if formato is porcentaje:
            eje.set_ylim(0, 100)
        else:
            eje.set_ylim(0, max(1, 1.2 * max(max(valores) for valores in series.values())))
    fig.savefig(salida, dpi=200, facecolor="white")
    plt.close(fig)


def tasa_movil(pasos, acumulado, unidad):
    # Los contadores parten en cero. Usar el registro anterior al comienzo
    # de la ventana evita interpolar eventos que el log no fecha por separado.
    pasos = np.r_[0, pasos]
    acumulado = np.r_[0, acumulado]
    fin = np.flatnonzero(pasos >= VENTANA_TASAS)
    inicio = np.searchsorted(pasos, pasos[fin] - VENTANA_TASAS, side="right") - 1
    tasas = unidad * (acumulado[fin] - acumulado[inicio]) / (pasos[fin] - pasos[inicio])
    return pasos[fin], tasas


def mediana_movil(pasos, valores):
    inicios = np.searchsorted(pasos, pasos - VENTANA_MEDIANA)
    return np.array([
        np.median(valores[inicio:fin + 1]) for fin, inicio in enumerate(inicios)
    ])


def numero_log(valor):
    return f"{valor:g}".replace(".", ",")


def graficar_curvas(
    grupos, metricas, salida, *, titulo, subtitulo, nota,
    semillas=SEMILLAS, logaritmica=False, compartir_y=True,
):
    fig, ejes = figura(
        len(semillas), titulo, subtitulo, grupos, nota,
        filas=len(metricas), compartir_y=compartir_y, lineas=True,
    )
    estilos = ESTILOS_LINEA[:len(grupos)]
    for fila, (campo, etiqueta, unidad, formato) in enumerate(metricas):
        for columna, semilla in enumerate(semillas):
            eje = ejes[fila, columna]
            if logaritmica:
                eje.set_yscale("log")
            for ((_, color), corridas), estilo in zip(grupos.items(), estilos, strict=True):
                registros = corridas[semilla]
                pasos, valores = registros["env_steps"], registros[campo]
                if unidad is None:
                    validos = np.isfinite(valores)
                    if logaritmica:
                        validos &= valores > 0
                    pasos, valores = pasos[validos], valores[validos]
                    eje.plot(pasos / 1_000_000, valores, color=color, alpha=0.18, linewidth=0.75)
                    valores = mediana_movil(pasos, valores)
                else:
                    pasos, valores = tasa_movil(pasos, valores, unidad)
                eje.plot(
                    pasos / 1_000_000, valores, color=color, linestyle=estilo,
                    linewidth=2, zorder=3,
                )
            estilo_eje(eje, formato)
            eje.set_xlim(0, 20)
            eje.set_xticks(range(0, 21, 5))
            if fila < len(metricas) - 1:
                eje.tick_params(labelbottom=False)
            if fila == 0:
                eje.set_title(f"Semilla {semilla}", loc="left", weight="bold", fontsize=13, color=TINTA)
            if columna == 0:
                eje.set_ylabel(etiqueta, color=SECUNDARIO)
        if unidad is not None:
            for eje in ejes[fila]:
                eje.set_ylim(bottom=0)
    fig.supxlabel(
        "Transiciones de entrenamiento (millones)",
        y=0.12 if len(metricas) == 1 else 0.104,
        color=SECUNDARIO,
    )
    fig.savefig(salida, dpi=200, facecolor="white")
    plt.close(fig)


def graficar_hitos(
    evaluaciones, metricas, salida, *, titulo, subtitulo, nota,
    semillas=SEMILLAS, decimales_pasos=0, etiquetar=True, acercar=False,
):
    colores = ("#27649B", "#A84722", "#00775A")
    leyenda = tuple(
        (f"Semilla {semilla}", color) for semilla, color in zip(semillas, colores, strict=True)
    )
    fig, ejes = figura(
        len(metricas), titulo, subtitulo, leyenda, nota, lineas=True,
    )
    hitos = tuple(evaluaciones)
    pasos = np.array(hitos) / 1_000_000
    etiquetas = [f"{paso:.{decimales_pasos}f} M".replace(".", ",") for paso in pasos]
    for eje, (nombre, medir, formato) in zip(ejes[0], metricas, strict=True):
        for indice, (color, estilo, marcador) in enumerate(
            zip(colores, ESTILOS_LINEA, ("o", "s", "D"), strict=True)
        ):
            valores = [medir(evaluaciones[hito][indice]) for hito in hitos]
            eje.plot(
                pasos, valores, color=color, linestyle=estilo, marker=marcador,
                linewidth=2, markersize=6, markerfacecolor="white", markeredgewidth=1.4,
            )
            for paso, valor in zip(pasos, valores, strict=True):
                if etiquetar and valor:
                    eje.annotate(
                        formato(valor), (paso, valor), xytext=(0, 8),
                        textcoords="offset points", ha="center", color=color, fontsize=10,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
                    )
        estilo_eje(eje, formato)
        eje.set_title(nombre, loc="left", weight="bold", fontsize=13, color=TINTA)
        eje.set_xticks(pasos, etiquetas)
        if formato is porcentaje:
            eje.set_ylim(-3, 100)
        elif not acercar:
            eje.margins(y=0.12)
            eje.set_ylim(bottom=-0.05)
    fig.supxlabel("Transiciones de entrenamiento por checkpoint", y=0.12, color=SECUNDARIO)
    fig.savefig(salida, dpi=200, facecolor="white")
    plt.close(fig)


def graficar_recompensa_original(entrenamiento_comun, avance, puntaje, salida):
    compartidas = (0, 1)
    originales = buscar_corridas(
        "baseline-original-20m", raiz=RUNS, semillas=SEMILLAS_ORIGINAL,
    )
    entrenamiento_original = {
        semilla: leer_entrenamiento(originales[semilla], ("env_steps", "reward_total_original"))
        for semilla in compartidas
    }
    tramo_final = leer_evaluaciones(
        {
            hito: {
                semilla: ruta_evaluacion_original(ruta, hito)
                for semilla, ruta in originales.items()
            }
            for hito in HITOS_ORIGINAL
        },
        "desarrollo",
        semillas=SEMILLAS_ORIGINAL,
    )
    cierre = leer_evaluaciones(
        {
            ORIGINAL: {
                semilla: ruta_evaluacion_original(originales[semilla], HITOS_ORIGINAL[-1])
                for semilla in compartidas
            },
            CONFIGURACION_COMUN: {
                semilla: ruta_desarrollo(semilla, HITOS[-1]) for semilla in compartidas
            },
        },
        "desarrollo",
        semillas=compartidas,
    )
    comportamiento = (
        puntaje,
        ("Pastillas por partida", lambda r: r["pastillas_promedio"], entero),
        ("Fantasmas por partida", lambda r: r["fantasmas_promedio"], decimal),
    )

    graficar_curvas(
        {ORIGINAL: entrenamiento_original, CONFIGURACION_COMUN: entrenamiento_comun},
        (("reward_total_original", "Puntos por 1.000 transiciones", 1_000, entero),),
        salida / "10_puntaje_entrenamiento_original_vs_comun_20m.png",
        titulo="Cómo evolucionó el puntaje de DQN",
        subtitulo="Puntos del juego por cada 1.000 transiciones durante el entrenamiento",
        nota="Cada punto resume aproximadamente el último millón de transiciones.",
        semillas=compartidas,
    )
    graficar_hitos(
        tramo_final, comportamiento, salida / "11_tramo_final_recompensa_original.png",
        titulo="DQN con recompensa original de 19,2 M a 20 M",
        subtitulo="Puntaje, pastillas y fantasmas en los últimos cinco checkpoints disponibles",
        nota="100 partidas por checkpoint y semilla. El eje vertical de cada panel se ajusta al rango observado.",
        semillas=SEMILLAS_ORIGINAL,
        decimales_pasos=1,
        etiquetar=False,
        acercar=True,
    )
    graficar_evaluacion(
        cierre,
        "Recompensa original frente a configuración común",
        "Semillas 0 y 1 · replay de 20k · evaluación al cierre de 20 M",
        "100 partidas por semilla en el mismo banco de desarrollo. "
        "El conteo de pastillas incluye todos los niveles alcanzados.\n"
        "La configuración común aplica escala 0,1, penaliza la muerte y corta el retorno al perder una vida.",
        (*comportamiento, avance[0]),
        salida / "12_recompensa_original_vs_comun_20m.png",
        semillas=compartidas,
        filas=2,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=RUNS / "graficos-experimentacion")
    args = parser.parse_args()

    comun = buscar_corridas("comparacion-final-20m-decay1m")
    replay = buscar_corridas("diagnostico-20m-replay40k")
    epsilon = buscar_corridas("diagnostico-20m-decay4m")
    pellets = buscar_corridas("diagnostico-pellets-5m-escala0.1-decay1m")
    grupos_entrenamiento = {COMUN: comun, REPLAY_40K: replay, EPSILON_4M: epsilon}
    entrenamientos = {
        grupo: {semilla: leer_entrenamiento(ruta) for semilla, ruta in corridas.items()}
        for grupo, corridas in grupos_entrenamiento.items()
    }

    final = leer_evaluaciones(
        {
            grupo: {
                semilla: ruta / "evaluacion_comun_final/summary.json"
                for semilla, ruta in corridas.items()
            }
            for grupo, corridas in ((COMUN, comun), (REPLAY_40K, replay))
        },
        "final",
    )
    desarrollo = leer_evaluaciones(
        {
            RECOMPENSA_COMUN: {
                semilla: ruta_desarrollo(semilla, HITOS[0]) for semilla in SEMILLAS
            },
            PELLETS: {
                semilla: ruta / "evaluacion_comun_dev_seed123/summary.json"
                for semilla, ruta in pellets.items()
            },
        },
        "desarrollo",
    )
    evaluaciones_por_hito = leer_evaluaciones(
        {
            hito: {semilla: ruta_desarrollo(semilla, hito) for semilla in SEMILLAS}
            for hito in HITOS
        },
        "desarrollo",
    )

    avance = (
        ("Completaron el nivel 1", lambda r: r["por_nivel"]["2"]["porcentaje_llegadas"], porcentaje),
        ("Niveles completados por partida", lambda r: r["niveles_completados_promedio"], decimal),
    )
    puntaje = ("Puntaje medio por partida", lambda r: r["puntaje_promedio"], entero)
    args.salida.mkdir(parents=True, exist_ok=True)
    graficar_entrenamiento(
        grupos_entrenamiento,
        args.salida / "01_entrenamiento_20m.png",
    )
    graficar_evaluacion(
        final,
        "El efecto del tamaño del replay a 20 M",
        "DQN con la recompensa común y el mismo banco final de evaluación",
        "100 partidas por semilla de entrenamiento, con política greedy. Puntaje en unidades originales.",
        (*avance, puntaje),
        args.salida / "02_evaluacion_final_20m.png",
    )
    graficar_evaluacion(
        desarrollo,
        "El efecto de la recompensa pellets en DQN",
        "Comparación a 4.997.120 transiciones y con escala de recompensa de 0,1",
        "100 partidas por semilla de entrenamiento, con el mismo banco de desarrollo y política greedy.",
        avance,
        args.salida / "03_recompensa_pellets_5m.png",
    )
    graficar_curvas(
        entrenamientos,
        (("levels_cleared", "Niveles completados por millón", 1_000_000, entero),),
        args.salida / "04_avance_entrenamiento_20m.png",
        titulo="Cuándo empezó DQN a completar niveles",
        subtitulo="Niveles completados por millón de transiciones durante el entrenamiento",
        nota=(
            "Cada punto resume el último millón de transiciones aproximadamente. "
            "La escala vertical cambia según la semilla."
        ),
        compartir_y=False,
    )
    graficar_curvas(
        entrenamientos,
        (
            ("reward_total_original", "Puntos por\n1.000 transiciones", 1_000, entero),
            ("deaths", "Muertes por\n1.000 transiciones", 1_000, decimal),
        ),
        args.salida / "05_puntaje_y_muertes_20m.png",
        titulo="Puntaje y muertes durante el entrenamiento",
        subtitulo="Tasas de entrenamiento con la recompensa común",
        nota=(
            "Cada punto resume el último millón de transiciones aproximadamente. "
            "Puntaje en unidades originales del juego."
        ),
    )
    graficar_curvas(
        entrenamientos,
        (
            ("loss", "Pérdida MSE", None, numero_log),
            ("td_abs_mean", "Error TD absoluto medio", None, numero_log),
        ),
        args.salida / "06_perdida_y_error_td_20m.png",
        titulo="Cómo variaron la pérdida y el error TD de DQN",
        subtitulo="Actualizaciones con la recompensa común y la misma pérdida MSE",
        nota=(
            "Registros en tenue y mediana móvil de 250.000 transiciones en grueso. "
            "Ejes verticales en escala logarítmica."
        ),
        logaritmica=True,
    )
    graficar_curvas(
        entrenamientos,
        (("q_mean", "Valor Q medio", None, entero),),
        args.salida / "07_valores_q_20m.png",
        titulo="Cómo cambiaron los valores Q de DQN",
        subtitulo="Estimaciones registradas durante el entrenamiento con la recompensa común",
        nota="Valores registrados en tenue y mediana móvil de 250.000 transiciones en grueso.",
    )
    graficar_hitos(
        evaluaciones_por_hito, avance, args.salida / "08_evaluacion_por_hito_20m.png",
        titulo="Cómo evolucionó la política de DQN",
        subtitulo="Checkpoints de la configuración común con replay de 20k",
        nota="100 partidas por checkpoint y semilla, sin exploración y con el mismo banco de desarrollo.",
    )
    conducta = (
        (
            "Pastillas por 1.000 pasos",
            lambda r: 1_000 * r["pastillas_promedio"] / r["pasos_promedio"],
            entero,
        ),
        (
            "Fantasmas por 1.000 pasos",
            lambda r: 1_000 * r["fantasmas_promedio"] / r["pasos_promedio"],
            decimal,
        ),
    )
    graficar_evaluacion(
        desarrollo,
        "Qué comió DQN con cada señal de recompensa",
        "Comparación a 4.997.120 transiciones y con escala de recompensa de 0,1",
        "Cada tasa usa los pasos de 100 partidas por semilla, en todos los niveles alcanzados.",
        conducta,
        args.salida / "09_pastillas_y_fantasmas_5m.png",
    )
    graficar_recompensa_original(entrenamientos[COMUN], avance, puntaje, args.salida)
    print(f"Figuras guardadas en {args.salida.resolve()}")


if __name__ == "__main__":
    main()
