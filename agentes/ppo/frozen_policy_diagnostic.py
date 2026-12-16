"""Frozen-policy diagnosis only: python -m ppo.frozen_policy_diagnostic --output NEW_DIRECTORY."""
import argparse
from collections import deque
import csv
from functools import partial
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from . import checkpointed_ppo as checkpointed
from . import ppo_pacman as ppo


ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    0: ROOT / "resultados/ppo/batch8_20261111_0d8a9d4d/run",
    1: ROOT / "resultados/ppo/replicas_batch8_20261111_df696a5d/seeds/seed1",
    2: ROOT / "resultados/ppo/replicas_batch8_20261111_df696a5d/seeds/seed2",
}
NETWORK = ppo.ActorCritic(ppo.NUM_ACCIONES)
PROTOCOL = dict(eval_seed=1000, episodes=64, max_steps=10_000, modes=["greedy", "stochastic"])
COUNTERFACTUAL_NOTE = ("Una sola transición con el mismo estado y azar del entorno. No morir en este paso "
                       "no demuestra que la acción sea globalmente segura u óptima.")


def evaluation_keys(seed=1000, episodes=64):
    _, reset_key = jax.random.split(jax.random.PRNGKey(seed))
    return jax.random.split(reset_key, episodes)


def load_params(folder):
    state = ppo.env.reset(jax.random.PRNGKey(0))
    template = NETWORK.init(jax.random.PRNGKey(0), ppo.env.observe(state), ppo.env.legal_actions(state))
    params = serialization.from_bytes(template, (Path(folder) / "params.msgpack").read_bytes())
    if not all(np.isfinite(np.asarray(value)).all() for value in jax.tree.leaves(params)):
        raise ValueError("Non-finite frozen model parameters.")
    return params


def final_metrics(states):
    stalled = states.truncated & (states.since_pellet >= ppo.env.STALL_STEPS)
    return dict(puntaje=states.score, nivel=states.level,
        terminada=states.terminated & ~states.truncated, corte_sin_comer=stalled,
        corte_limite_entorno=states.truncated & ~stalled, corte_limite_evaluacion=~states.terminated,
        puntos_restantes=states.pellets_left, vidas_restantes=states.lives,
        muertes=ppo.env.START_LIVES - states.lives, pasos=states.step)


@partial(jax.jit, static_argnames=("episodes", "max_steps", "greedy"))
def _evaluate(params, seed, episodes, max_steps, greedy):
    rng, reset_key = jax.random.split(jax.random.PRNGKey(seed))
    states = jax.vmap(ppo.env.reset)(jax.random.split(reset_key, episodes))
    integer_fields = ("step", "action", "pellets_left_before", "pellets_left_after", "lives_before", "lives_after",
                      "frightened_timer", "power_pills_before", "power_pills_after", "level_before", "level_after")
    records = {name: jnp.full((episodes, ppo.env.START_LIVES), -1, jnp.int32) for name in integer_fields}
    records.update({name: jnp.full((episodes, ppo.env.START_LIVES), jnp.nan, jnp.float32)
                    for name in ("raw_reward", "chosen_probability", "entropy", "value")})
    records.update({name: jnp.full((episodes, ppo.env.START_LIVES, 2), -1, jnp.int32)
                    for name in ("pre_position", "target_position")})

    def select(state, key):
        pi, value = NETWORK.apply(params, ppo.env.observe(state), ppo.env.legal_actions(state))
        action = (jnp.argmax(pi.logits) if greedy else pi.sample(seed=key)).astype(jnp.int32)
        return action, pi.probs[action], pi.entropy(), value

    def tick(carry):
        number, states, rng, records, fatal_before, fatal_mask = carry
        rng, action_key = jax.random.split(rng)
        action, probability, entropy, value = jax.vmap(select)(states, jax.random.split(action_key, episodes))
        following, info = jax.vmap(ppo.env.step)(states, action)

        def record_deaths(records):
            flat = states.pacman[:, 0] * ppo.env.W + states.pacman[:, 1]
            target = jnp.take_along_axis(jnp.asarray(ppo.env.maze.NEIGHBOR_FLAT)[flat], action[:, None], axis=1)[:, 0]
            target = jnp.where(target >= 0, target, flat)
            event = dict(step=following.step, action=action, pre_position=states.pacman,
                target_position=jnp.stack((target // ppo.env.W, target % ppo.env.W), axis=-1),
                pellets_left_before=states.pellets_left, pellets_left_after=following.pellets_left,
                lives_before=states.lives, lives_after=following.lives, raw_reward=info.reward,
                chosen_probability=probability, entropy=entropy, value=value,
                frightened_timer=states.frightened_timer,
                power_pills_before=jnp.sum(states.pellets == 2, axis=(-2, -1)),
                power_pills_after=jnp.sum(following.pellets == 2, axis=(-2, -1)),
                level_before=states.level, level_after=following.level)
            slot = ppo.env.START_LIVES - states.lives
            mask = info.died[:, None] & (jnp.arange(ppo.env.START_LIVES)[None, :] == slot[:, None])
            return {name: jnp.where(mask.reshape(mask.shape + (1,) * (old.ndim - 2)),
                                    event[name][:, None, ...].astype(old.dtype), old) for name, old in records.items()}

        records = jax.lax.cond(jnp.any(info.died), record_deaths, lambda r: r, records)
        fatal = info.died & (following.lives <= 0)
        fatal_before = jax.tree.map(lambda new, old: jnp.where(
            fatal.reshape((episodes,) + (1,) * (new.ndim - 1)), new, old), states, fatal_before)
        return number + 1, following, rng, records, fatal_before, fatal_mask | fatal

    def continue_evaluation(carry):
        return (carry[0] < max_steps) & jnp.any(~carry[1].terminated)

    result = jax.lax.while_loop(continue_evaluation, tick,
        (jnp.int32(0), states, rng, records, states, jnp.zeros(episodes, bool)))
    _, final, _, records, fatal_before, fatal_mask = result
    return dict(metrics=final_metrics(final), final_states=final, death_records=records,
                last_fatal_prestates=fatal_before, fatal_mask=fatal_mask)


def evaluate_frozen(params, seed=1000, episodes=64, max_steps=10_000, greedy=True):
    """Keep only current/final states, at most three death records and one fatal prestate per game."""
    if episodes <= 0 or max_steps <= 0:
        raise ValueError("episodes and max_steps must be positive.")
    return _evaluate(params, seed, episodes, max_steps, greedy)


@jax.jit
def fatal_counterfactuals(states, fatal_mask):
    def one(state):
        _, info = jax.vmap(ppo.env.step, in_axes=(None, 0))(state, jnp.arange(4, dtype=jnp.int32))
        return ppo.env.legal_actions(state), info.died
    legal, died = jax.vmap(one)(states)
    return dict(legal=legal & fatal_mask[:, None], died=died & fatal_mask[:, None])


def failure_heatmap(states):
    failures = np.asarray(states.level) < 2
    return np.sum((np.asarray(states.pellets) > 0) & failures[:, None, None], axis=0), int(failures.sum())


def nearest_pellet_distance(state):
    pellets = np.asarray(state.pellets).reshape(-1) > 0
    start = int(state.pacman[0]) * ppo.env.W + int(state.pacman[1])
    queue, seen = deque([(start, 0)]), {start}
    while queue:
        node, distance = queue.popleft()
        if pellets[node]:
            return distance
        for neighbor in ppo.env.maze.NEIGHBOR_FLAT[node]:
            neighbor = int(neighbor)
            if neighbor >= 0 and neighbor not in seen:
                seen.add(neighbor)
                queue.append((neighbor, distance + 1))
    return None


def verify_greedy(metrics, cached):
    expected = cached["partidas"]
    if set(metrics) != set(expected):
        raise ValueError("Cached greedy evaluation fields differ.")
    for name, values in metrics.items():
        if not np.array_equal(np.asarray(values), np.asarray(expected[name])):
            raise ValueError(f"Frozen greedy evaluation differs per game: {name}")
    return dict(verified=True, fields=sorted(expected), games=len(expected["puntaje"]))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def input_manifest(models=None):
    models = MODELS if models is None else models
    inputs, details = {}, {}
    for seed, folder in models.items():
        folder = Path(folder).resolve()
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if (config["SEED"], config["EVAL_SEED"], config["EVAL_EPISODES"], config["EVAL_MAX_PASOS"]) != (seed, 1000, 64, 10_000):
            raise ValueError("A model does not match the fixed evaluation protocol.")
        for name, expected in config["SOURCE_SHA256"].items():
            if digest(ROOT / name) != expected:
                raise ValueError(f"A pinned model source changed: {name}")
        cache = folder / "evaluations" / f"eval_{config['NUM_UPDATES']:06d}.json"
        for path in (folder / "config.json", folder / "params.msgpack", cache):
            inputs[str(path)] = digest(path)
        details[str(seed)] = dict(folder=str(folder), cache=str(cache))
    sources = ("agentes/ppo/ppo_pacman.py", "agentes/ppo/checkpointed_ppo.py", "pacman_az/env.py",
               "pacman_az/maze.py", "agentes/ppo/frozen_policy_diagnostic.py")
    return dict(protocol=PROTOCOL, models=details, input_sha256=inputs,
                source_sha256={name: digest(ROOT / name) for name in sources})


def verify_inputs(manifest):
    for name, expected in manifest["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"A diagnostic source changed: {name}")
    for path, expected in manifest["input_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"A preserved input changed: {path}")


def write_json(path, document, replace=False):
    checkpointed.atomic_write(path, checkpointed.json_bytes(document), replace=replace)


def write_csv(path, rows):
    if not rows:
        path.write_text("game,life_index,step\n", encoding="utf-8")
        return
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_mode(folder, seed, mode, result, verification=None):
    folder.mkdir(parents=True, exist_ok=False)
    result = jax.device_get(result)
    metrics, final = result["metrics"], result["final_states"]
    summary = checkpointed.summarize_evaluation(metrics)
    write_json(folder / "evaluation.json", dict(training_seed=seed, mode=mode, eval_seed=1000,
        progreso=summary, partidas={k: np.asarray(v).tolist() for k, v in metrics.items()}, greedy_verification=verification))
    heatmap, failures = failure_heatmap(final)
    arrays = {f"final_{name}": np.asarray(getattr(final, name)) for name in final.__dataclass_fields__}
    arrays.update({f"fatal_before_{name}": np.asarray(getattr(result["last_fatal_prestates"], name))
                   for name in final.__dataclass_fields__})
    arrays.update({f"death_{name}": np.asarray(value) for name, value in result["death_records"].items()})
    arrays.update(fatal_mask=np.asarray(result["fatal_mask"]), failure_pellet_heatmap=heatmap)
    np.savez_compressed(folder / "compact.npz", **arrays)
    rows = [dict(game=i, **{name: np.asarray(value)[i].item() for name, value in metrics.items()})
            for i in range(len(metrics["puntaje"]))]
    write_csv(folder / "games.csv", rows)
    records = result["death_records"]
    deaths = []
    for game, life in zip(*np.where(np.asarray(records["step"]) >= 0)):
        row = dict(game=int(game), life_index=int(life + 1))
        for name, value in records.items():
            data = np.asarray(value)[game, life]
            row[name] = data.tolist() if data.ndim else data.item()
        deaths.append(row)
    write_csv(folder / "deaths.csv", deaths)
    outcomes = jax.device_get(fatal_counterfactuals(result["last_fatal_prestates"], result["fatal_mask"]))
    fatal_rows = []
    for game in np.flatnonzero(result["fatal_mask"]):
        before = jax.tree.map(lambda x: x[game], result["last_fatal_prestates"])
        after = jax.tree.map(lambda x: x[game], final)
        chosen = int(records["action"][game, ppo.env.START_LIVES - 1])
        if not outcomes["legal"][game, chosen] or not outcomes["died"][game, chosen]:
            raise ValueError("One-step counterfactual does not reproduce the observed fatal action.")
        for action in range(4):
            fatal_rows.append(dict(game=int(game), action=action, chosen=action == chosen,
                legal=bool(outcomes["legal"][game, action]), died_this_step=bool(outcomes["died"][game, action]),
                nearest_pellet_before=nearest_pellet_distance(before), nearest_pellet_after=nearest_pellet_distance(after)))
    write_csv(folder / "fatal_counterfactuals.csv", fatal_rows)
    write_json(folder / "counterfactual_scope.json", dict(note=COUNTERFACTUAL_NOTE, fatal_games=int(result["fatal_mask"].sum())))
    fatal_games = np.flatnonzero(result["fatal_mask"])
    avoids_immediate_death = np.asarray(outcomes["legal"]) & ~np.asarray(outcomes["died"])
    write_json(folder / "death_summary.json", dict(recorded_life_losses=len(deaths),
        last_life_deaths=len(fatal_games),
        last_life_deaths_before_first_clear=int((np.asarray(records["level_before"])[fatal_games, -1] < 2).sum()),
        last_life_deaths_with_legal_one_step_non_dying_action=int(avoids_immediate_death[fatal_games].any(axis=1).sum()),
        counterfactual_scope=COUNTERFACTUAL_NOTE))
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    image = ax.imshow(heatmap, cmap="magma", vmin=0, vmax=max(failures, 1))
    label = "voraz (greedy)" if mode == "greedy" else "estocástica"
    ax.set_title(f"Semilla {seed}, política {label}: puntos restantes\nSolo {failures} partidas sin completar el primer nivel")
    ax.set_axis_off()
    fig.colorbar(image, ax=ax, label="Partidas con un punto sin recoger")
    fig.savefig(folder / "remaining_pellets.png", dpi=140)
    plt.close(fig)
    return dict(training_seed=seed, mode=mode, **summary)


def run_diagnostic(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = input_manifest()
    write_json(output / "manifest.json", manifest)
    status = dict(phase="running", current_seed=None, mode=None, completed_evaluations=[])
    rows, verified = [], {}
    try:
        for seed, model in manifest["models"].items():
            params = load_params(model["folder"])
            for mode in PROTOCOL["modes"]:
                status.update(current_seed=int(seed), mode=mode)
                write_json(output / "status.json", status, replace=True)
                result = jax.block_until_ready(evaluate_frozen(params, greedy=mode == "greedy"))
                verification = None
                if mode == "greedy":
                    cached = json.loads(Path(model["cache"]).read_text(encoding="utf-8"))
                    verification = verified[seed] = verify_greedy(result["metrics"], cached)
                rows.append(save_mode(output / f"seed{seed}" / mode, int(seed), mode, result, verification))
                status["completed_evaluations"].append(f"seed{seed}/{mode}")
                print(f"Frozen seed{seed}/{mode}: nivel2 {rows[-1]['partidas_nivel_2']}/64", flush=True)
                del result
            del params
        verify_inputs(manifest)
        write_json(output / "verification.json", verified)
        write_csv(output / "summary.csv", rows)
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for ax, key, title in zip(axes, ("puntaje_medio", "partidas_nivel_2", "tablero_completado_pct"),
                ("Puntaje bruto medio", "Partidas que alcanzan nivel 2 (de 64)", "Primer tablero completado (%)")):
            for mode, offset, color in (("greedy", -.18, "#4169a1"), ("stochastic", .18, "#008675")):
                selected = [r for r in rows if r["mode"] == mode]
                label = "Voraz (greedy)" if mode == "greedy" else "Estocástica"
                ax.bar(np.arange(len(selected)) + offset, [r[key] for r in selected], width=.36, label=label, color=color)
            ax.set(title=title, xlabel="Semilla de entrenamiento", xticks=[0, 1, 2], xticklabels=["0", "1", "2"])
            ax.grid(axis="y", alpha=.2)
        axes[0].legend()
        fig.suptitle("Políticas congeladas: mismos 64 inicios, sin entrenamiento ni holdout")
        fig.savefig(output / "comparison.png", dpi=140)
        plt.close(fig)
        status.update(phase="completed", current_seed=None, mode=None)
        write_json(output / "status.json", status, replace=True)
        return rows
    except BaseException as exc:
        status.update(phase="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(output / "status.json", status, replace=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        run_diagnostic(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
