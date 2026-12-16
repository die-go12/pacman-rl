"""PPO con PopArt para la comparación común, separado del control sin penalización."""
import argparse
import hashlib
import json
from pathlib import Path

from flax import serialization

from experiments.popart20m_5704d8cb import popart_core
from ppo import checkpointed_ppo, episodic_life_experiment, ppo_pacman


OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "resultados/ppo/comparacion_popart_v1"
ROLLOUT = (8, 128)
PILOT_INTERVAL = 25


def _plan(runner, seed, pilot):
    interval = PILOT_INTERVAL if pilot else 976
    updates_per_milestone = interval if pilot else 4_880
    environments, steps = ROLLOUT
    block = environments * steps
    milestones = [n * updates_per_milestone * block for n in range(1, 5)]
    if updates_per_milestone % interval:
        raise ValueError("Los hitos deben coincidir con checkpoints completos.")
    # training_reward resta la magnitud de la penalización después del escalado.
    config = dict(
        ppo_pacman.CONFIG_BASE, SEED=seed, TOTAL_TIMESTEPS=milestones[-1],
        NUM_ENVS=environments, NUM_STEPS=steps, ENT_COEF=.01, ANNEAL_LR=True,
        GAMMA=.99, REWARD_SCALE=.1, DEATH_PENALTY=10., GHOST_REWARD_SCALE=1.,
        EPISODIC_LIFE_TARGETS=True,
        ADAPTER_SHA256=hashlib.sha256(Path(episodic_life_experiment.__file__).read_bytes()).hexdigest(),
        POPART_ENABLED=True, POPART_BETA=.001,
        POPART_STD_MIN=1e-4, POPART_STD_MAX=1e6, POPART_ADAM_MOMENTS="unchanged",
        POPART_ADAPTER_SHA256=popart_core.adapter_sha256(),
    )
    prepared, _, _ = runner.prepare_runner(config, interval)
    folder = OUTPUT_ROOT / ("piloto" if pilot else "final") / f"seed{seed}"
    return dict(directory=str(folder), milestones=milestones, config=prepared)


def _training_rows(folder, config):
    """Recuperar también las pérdidas de bloques anteriores a un reinicio."""
    interval = config["UPDATES_PER_CHECKPOINT"]
    block = config["NUM_ENVS"] * config["NUM_STEPS"]
    for end in range(interval, config["NUM_UPDATES"] + 1, interval):
        path = folder / "checkpoints" / f"checkpoint_{end:06d}.msgpack"
        payload = serialization.msgpack_restore(path.read_bytes())
        if payload["updates"] != end or payload["config"] != config:
            raise ValueError(f"Checkpoint incompatible: {path}")
        for index in range(interval):
            update = end - interval + index + 1
            row = {name: values[index].item() for name, values in payload["metrics"].items()}
            # El cronómetro del entrenador solo se consulta al cierre de cada bloque.
            seconds = payload["training_seconds"] if update == end else ""
            yield dict(actualizaciones=update, pasos_entorno=update * block,
                       segundos_entrenamiento_acum=seconds, **row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "train", "resume"),
                        help="Mostrar el plan sin escribir, entrenar desde cero o reanudar la misma corrida.")
    parser.add_argument("--seed", required=True, type=int, choices=(0, 1, 2),
                        help="Semilla de entrenamiento.")
    parser.add_argument("--pilot", action="store_true",
                        help="Prueba independiente de 102.400 transiciones, solo con semilla 0.")
    args = parser.parse_args(argv)
    if args.pilot and args.seed != 0:
        parser.error("El piloto utiliza la semilla 0.")

    _, runner = popart_core.isolated_modules()
    plan = _plan(runner, args.seed, args.pilot)
    if args.action == "plan":
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    folder, config = Path(plan["directory"]), plan["config"]
    runner.run_experiment(folder, config=config, resume=args.action == "resume",
                          updates_per_checkpoint=config["UPDATES_PER_CHECKPOINT"])
    checkpointed_ppo.save_progress(folder / "training_metrics.csv",
                                   list(_training_rows(folder, config)))


if __name__ == "__main__":
    main()
