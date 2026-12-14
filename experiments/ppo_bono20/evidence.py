"""Gráficos por semilla y clips independientes de las partidas puntuadas."""
import csv
import io
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import numpy as np


def render(root, lines, frozen, reserve, store):
    from visor import grabar_partida

    colors = ["#32648a", "#ba5223"]
    labels = ["Control", "Bono +20"]

    def save(fig, name):
        data = io.BytesIO()
        fig.savefig(data, format="png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        store(root / name, data.getvalue())

    reserve(18)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    fig.suptitle("PPO con PopArt a 10M · 100 partidas por semilla y condición")
    for ax, key, title in zip(axes, ("niveles", "puntaje", "L3"),
                              ("Niveles completados por partida", "Puntaje original medio", "Llegadas al nivel 3 (%)")):
        for i in range(2):
            vals = [r[key] for r in lines[3*i:3*i+3]]
            bars = ax.bar(np.arange(3) + (i-.5)*.4, vals, .38, color=colors[i], label=labels[i])
            ax.bar_label(bars, fmt="%.2f" if key == "niveles" else "%.0f", padding=3)
        ax.set(xticks=range(3), title=title, xlabel="Semilla de entrenamiento")
        ax.margins(y=.22)
    axes[0].legend(loc="upper center", ncol=2)
    save(fig, "comparacion.png")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
    fig.suptitle("Pérdidas de PPO · promedio de tres semillas por cada 249.856 pasos")
    for i, arm in enumerate(("control", "bono20")):
        histories = []
        for seed in range(3):
            with (root / arm / f"seed{seed}/training_metrics.csv").open(encoding="utf-8") as f:
                histories.append([[float(r[k]) for k in ("perdida_actor", "perdida_valor")]
                                  for r in csv.DictReader(f)])
        smooth = np.array(histories).reshape(3, 40, 244, 2).mean(axis=(0, 2))
        for j, ax in enumerate(axes):
            ax.plot(np.arange(1, 41)*.249856, smooth[:, j], color=colors[i], label=labels[i])
    for ax, title in zip(axes, ["Actor", "Crítico normalizado"]):
        ax.axvline(2.998272, color="#555555", linestyle="--")
        ax.set_ylabel(title)
        ax.legend()
    axes[1].set_xlabel("Millones de transiciones · línea vertical: inicio de la variante")
    save(fig, "perdidas.png")

    for row in lines:
        arm, seed = row["variante"], row["semilla"]
        clip = root / arm / f"seed{seed}/gameplay.mp4"
        if not clip.exists():
            reserve(8)
            with tempfile.TemporaryDirectory(dir=clip.parent) as tmp:
                grabar_partida(frozen(arm, seed), tmp + "/clip.mp4", seed=4242, segundos=15)
                store(clip, (Path(tmp) / "clip.mp4").read_bytes())
