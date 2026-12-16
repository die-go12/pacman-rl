"""Prueba local: no abre el conjunto reservado para la comparación final."""

import argparse
import json
from pathlib import Path

from . import evaluar


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evalúa tres partidas de desarrollo. No entrena ni consume la evaluación final.")
    parser.add_argument("--salida", type=Path, required=True, help="Carpeta nueva para CSV y JSON.")
    parser.add_argument("--ppo", type=Path, help="Carpeta con config.json y params.msgpack de PPO. "
                        "Sin esta opción se prueba una política aleatoria legal.")
    parser.add_argument("--lote", type=int, default=5, help="Partidas simultáneas (predeterminado: 5).")
    parser.add_argument("--video", action="store_true", help="Graba aparte un clip de 15 segundos.")
    args = parser.parse_args(argv)
    if args.lote < 1:
        parser.error("--lote debe ser positivo")

    if args.ppo:
        from ppo.frozen_policy_diagnostic import load_params
        from ppo.ppo_pacman import politica

        config = json.loads((args.ppo / "config.json").read_text(encoding="utf-8"))
        agente = politica(load_params(args.ppo), greedy=True)
        nombre, semilla = "ppo", config["SEED"]
    else:
        from visor import politica_azar

        agente, nombre, semilla = politica_azar, "demo", None

    resumen = evaluar(agente, algoritmo=nombre, semilla_entrenamiento=semilla,
                      salida=args.salida, lote=args.lote, video=args.video)
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
