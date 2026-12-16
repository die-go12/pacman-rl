"""Controles de PPO aislados: sin pesos entrenados ni rutas del equipo."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ppo import action_branch_diagnostic as action, level_progress_diagnostic as progress
from ppo import curriculum_experiment as curriculum, episodic_life_experiment as life
from ppo.replicate_ppo import digest, read_json, write_json

DATOS = Path(__file__).with_name("fixtures")


def preparar(caso):
    raiz = Path(caso.enterContext(TemporaryDirectory())).resolve()
    config = read_json(DATOS / "life.json")
    modelos = {i: raiz / f"seed{i}" for i in range(3)}
    base = raiz / "base"
    for i, carpeta in [*modelos.items(), (1, base)]:
        (carpeta / "evaluations").mkdir(parents=True)
        cfg = dict(config, SEED=i)
        if carpeta == base:
            del cfg["EPISODIC_LIFE_TARGETS"], cfg["ADAPTER_SHA256"]
        write_json(carpeta / "config.json", cfg)
        modelo = carpeta / "params.msgpack"
        modelo.write_bytes(f"test-{carpeta.name}".encode())
        final = carpeta / "evaluations/eval_009760.json"
        write_json(final, {"progreso": {"partidas_nivel_2": 44}})
        recibo = dict(model_sha256=digest(modelo), final_evaluation_sha256=digest(final))
        write_json(carpeta / "complete.json", recibo)

    fuentes = {n: digest(life.ROOT / n) for n in life.SOURCE_FILES}
    write_json(raiz / "plan.json", dict(config=config, source_sha256=fuentes))
    write_json(raiz / "complete.json", read_json(modelos[1] / "complete.json"))
    for modulo, nombre, valor in (
        (life, "CONTROL", base), (curriculum, "CONTROL", modelos[1]),
        (curriculum, "CONTROL_LEVEL2", DATOS / "level2.json"),
        (progress, "MODELS", modelos), (action, "MODELS", modelos), (action, "PRIOR", raiz),
    ):
        caso.enterContext(patch.object(modulo, nombre, valor))

    write_json(raiz / "manifest.json", progress.input_manifest())
    for i, carpeta in modelos.items():
        salida = carpeta / "greedy"
        salida.mkdir()
        (salida / "deaths.csv").write_bytes((DATOS / f"seed{i}.csv").read_bytes())
        estados = {}
        if i == 1:  # Solo se reproduce el evento real de la partida 48, tercera vida.
            for campo, (tipo, valor) in read_json(DATOS / "event48.json").items():
                estados[campo] = np.zeros((64, 3, *np.shape(valor)), dtype=tipo)
                estados[campo][48, 2] = valor
        np.savez(salida / "compact.npz", **estados)
