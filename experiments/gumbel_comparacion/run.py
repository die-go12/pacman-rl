"""Preparación y ejecución local de Gumbel con el protocolo común."""
import argparse
import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent / "gumbel_luis/fuente"
OUT = ROOT / "resultados/gumbel/comparacion_v1"
STEPS = 256 * 64
MILESTONES = (305, 610, 915, 1220)
SEEDS = (0, 1, 2)


def plan(seed):
    if seed is None:
        return OUT / "piloto", 0, 20
    if seed not in SEEDS:
        raise ValueError("Semilla fuera del protocolo")
    return OUT / f"seed{seed}", seed, MILESTONES[-1]


def runtime():
    for name in ("env.py", "maze.py"):
        if (SOURCE / "pacman_az" / name).read_bytes() != (ROOT / "pacman_az" / name).read_bytes():
            raise ValueError(f"Entorno distinto: {name}")
    import jax
    import mctx
    from pacman_az import env, export, search, train
    from pacman_az.config import Config
    from evaluacion import evaluador_comun as common

    if any(Path(mod.__file__).resolve().parent != SOURCE / "pacman_az"
           for mod in (env, export, search, train)) or common.env is not env:
        raise RuntimeError("Usar el ejecutor en un proceso independiente")
    if jax.default_backend() != "gpu" or common.FINAL != ((100, 34), (200, 33), (300, 33)):
        raise RuntimeError("Se requiere GPU y el banco acordado")
    if not Path(mctx.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("Usar el entorno aislado de Gumbel")
    return SimpleNamespace(jax=jax, env=env, export=export, search=search, train=train,
                           Config=Config, common=common)


def config(api, seed):
    _, actual, _ = plan(seed)
    return api.Config(seed=actual, num_envs=256, unroll=64, num_simulations=16,
                      gumbel_scale=1.0, gamma=.99, reward_scale=.1, death_penalty=10.,
                      episodic_life=True, checkpoint_every=20 if seed is None else 61,
                      keep_ckpts=3, archive_every=0 if seed is None else 305,
                      keep_archived=4, keep_segments=2).validate()


def eval_config(cfg):
    return replace(cfg, gumbel_scale=0.0)


def verify_budget(iteration, steps, expected):
    if (iteration, steps) != (expected, expected * STEPS):
        raise ValueError(f"Presupuesto incorrecto: {iteration} iteraciones, {steps} pasos")


def policy(api, cfg, params):
    frozen = eval_config(cfg)
    c = api.train.build_components(frozen, api.env)
    search = api.search.make_search_fn(api.env, c.net.apply, c.support, frozen)

    def act(state, key):
        batch = api.jax.tree.map(lambda x: x[None], state)
        return search(params, key, batch).action[0]

    return act


def check():
    """Traza solo formas y tipos; nunca llama al entrenador ni al evaluador."""
    api = runtime()
    jax = api.jax
    cfg = config(api, 0)
    if (cfg.steps_per_iteration != STEPS or
            any(i % cfg.checkpoint_every or i % cfg.archive_every for i in MILESTONES)):
        raise ValueError("Hitos incompatibles")
    c = api.train.build_components(cfg, api.env)
    key = jax.ShapeDtypeStruct((2,), "uint32")
    params = jax.eval_shape(c.init_params, key)
    ts = jax.eval_shape(c.init_train_state, params)
    actor = jax.eval_shape(c.init_actor, key)
    buffer = jax.eval_shape(c.init_buffer)
    _, segment = jax.eval_shape(c.selfplay, params, actor, key)
    jax.eval_shape(c.add, buffer, segment.items)
    _, metrics = jax.eval_shape(c.train, ts, buffer, key)

    def action_shape(p, keys):
        states = jax.vmap(api.env.reset)(keys)
        return jax.vmap(policy(api, cfg, p))(states, keys)

    actions = jax.eval_shape(action_shape, params, jax.ShapeDtypeStruct((5, 2), "uint32"))
    if (actions.shape != (5,) or actions.dtype.kind not in "iu"
            or not {"policy_loss", "value_loss"}.issubset(metrics)):
        raise ValueError("Acciones o pérdidas incompatibles")
    print(f"CHECK OK | {jax.devices()[0].device_kind} | MCTS {cfg.num_simulations} | "
          f"acciones {actions} | {cfg.updates_per_iteration} actualizaciones por bloque")
    print("Piloto:", plan(None)[2] * STEPS, "| Hitos:", [i * STEPS for i in MILESTONES])
    print("Sin entrenamiento, partidas ni archivos de resultados.")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def launch(seed):
    folder, _, count = plan(seed)
    if folder.exists():
        raise FileExistsError(folder)
    if shutil.disk_usage(ROOT).free < 768 * 2**20:
        raise OSError("Reservar al menos 768 MiB antes del entrenamiento")
    api = runtime()
    cfg = config(api, seed)
    folder.mkdir(parents=True, exist_ok=False)
    trainer = api.train.Trainer(str(folder), api.env, overrides=cfg.to_dict(), new_run=True,
                                max_iterations=count, use_compilation_cache=False)
    trainer.train()
    verify_budget(trainer.iteration, trainer.env_steps, count)
    run = Path(trainer.run_dir)
    last, path = api.export.latest_checkpoint(str(run))
    verify_budget(last, trainer.env_steps, count)
    if seed is not None:
        for milestone in MILESTONES:
            archive = run / "ckpt/archive" / f"ckpt_{milestone:08d}.msgpack"
            if not archive.is_file():
                raise FileNotFoundError(archive)
    records = api.export.read_metrics(str(run))
    if len(records) != count:
        raise ValueError("Historial incompleto")
    for i, row in enumerate(records, 1):
        verify_budget(row["iteration"], row["env_steps"], i)
        if not all(math.isfinite(row[k]) for k in ("policy_loss", "value_loss", "iter_seconds")):
            raise ValueError(f"Métricas inválidas en la iteración {i}")
    with (folder / "training_metrics.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    checkpoint = Path(path).resolve()
    with (folder / "complete.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(config=cfg.to_dict(), checkpoint=str(checkpoint.relative_to(folder)),
                       sha256=digest(checkpoint), iterations=count, steps=count*STEPS), stream, indent=2)


def load_policy(api, seed):
    folder, _, count = plan(seed)
    cfg = config(api, seed)
    meta = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    verify_budget(meta["iterations"], meta["steps"], count)
    path = (folder / meta["checkpoint"]).resolve()
    if (not path.is_relative_to(folder) or meta["config"] != cfg.to_dict()
            or digest(path) != meta["sha256"]):
        raise ValueError("Configuración o pesos incompatibles")
    c = api.train.build_components(cfg, api.env)
    template = c.init_train_state(c.init_params(api.jax.random.PRNGKey(0)))
    ts, iteration, steps, _, _ = api.train.restore_checkpoint(template, path.read_bytes())
    verify_budget(iteration, steps, count)
    return policy(api, cfg, ts.params)


def evaluate(seed, final):
    if final and seed is None:
        raise ValueError("El piloto no puede usar el banco final")
    folder, actual, _ = plan(seed)
    target = folder / ("evaluacion_final" if final else "desarrollo")
    if target.exists():
        raise FileExistsError(target)
    api = runtime()
    act = load_policy(api, seed)
    result = api.common.evaluar(act, algoritmo="gumbel", semilla_entrenamiento=actual,
                                salida=target, final=final, lote=5, video=False)
    print(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="check",
                        choices=("check", "pilot", "train", "dev", "final"),
                        help="Solo validar (predeterminado), piloto, entrenamiento, desarrollo o final")
    parser.add_argument("--seed", type=int, choices=SEEDS,
                        help="Obligatoria para train y final; dev sin semilla usa el piloto")
    args = parser.parse_args(argv)
    if args.mode in ("train", "final") and args.seed is None:
        parser.error("Se necesita --seed")
    if args.mode in ("pilot", "check") and args.seed is not None:
        parser.error("Este modo no acepta --seed")
    if args.mode == "check":
        check()
    elif args.mode in ("pilot", "train"):
        launch(args.seed)
    else:
        evaluate(args.seed, args.mode == "final")


if __name__ == "__main__":
    # Los dos paquetes pacman_az comparten nombre. Priorizar la copia completa de Luis
    # únicamente en este proceso; el evaluador se importa del repositorio común.
    sys.path[:0] = [str(SOURCE), str(ROOT)]
    main()
