"""Frozen development-only life-loss audit; collect on GPU, report on CPU.

No training, optimizer state, reserved evaluation, supervisor or retry mechanism.
Imports and help are JAX-free. Existing helpers and environment remain unchanged.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import zipfile

from experiments.popart20m_5704d8cb import experiment as shared
from experiments.popart20m_5704d8cb.evidence import verify_archive
from ppo.replicate_ppo import atomic_write, digest, read_json, write_json

ROOT = Path(__file__).resolve().parents[3]
SOURCE = "experimentos/ppo/popart_l3_diagnostic_42a57331"
RUNTIME = shared.local_path("C:/Temp/pacman-rl-l3-diagnostic-20261116-021924-42a57331")
WINDOW, EPISODES, CAP = 32, 64, 10000
HISTORY_CAP = 256 * 1024**2
VIDEO = dict(width=1280, height=720, fps=30, seconds=36)
CONTEXT = dict(action=((), "int32"), probabilities=((4,), "float32"), legal=((4,), "bool"),
    entropy=((), "float32"), value=((), "float32"), raw_reward=((), "float32"), died=((), "bool"),
    valid=((), "bool"), step=((), "int32"), level=((), "int32"), lives=((), "int32"),
    pellets_left=((), "int32"), frightened_timer=((), "int32"), power_pills_left=((), "int32"))
NOTE = ("Alternativas de UN paso, condicionadas al estado fatal y al azar observado. "
        "No morir inmediatamente NO demuestra seguridad global, acción óptima ni causa del fallo.")
SOURCES = (f"{SOURCE}/diagnostic.py", f"{SOURCE}/test_diagnostic.py", f"{SOURCE}/README.md",
    "agentes/ppo/frozen_policy_diagnostic.py", "agentes/ppo/ppo_pacman.py", "agentes/ppo/checkpointed_ppo.py", "agentes/ppo/replicate_ppo.py",
    "pacman_az/env.py", "pacman_az/maze.py", "pacman_az/__init__.py", "dashboard/__init__.py",
    "dashboard/charts.py", "dashboard/data.py", "dashboard/game_view.py",
    "experimentos/ppo/popart20m_5704d8cb/experiment.py", "experimentos/ppo/popart20m_5704d8cb/evidence.py",
    "experimentos/ppo/popart20m_5704d8cb/popart_core.py")


def ring_indices(time, window=WINDOW, xp=None):
    if xp is None:
        import numpy as xp
    relative = time - (window - 1) + xp.arange(window)
    return relative % window, relative >= 0


def life_slot(lives_before):
    if lives_before not in (1, 2, 3):
        raise ValueError("A life-loss slot requires1,2or3 lives before the action.")
    return 3 - lives_before


def memory_estimate(one_state, episodes=EPISODES, window=WINDOW, max_steps=CAP):
    """Actual dtype/shape arithmetic before compiling or allocating histories."""
    import numpy as np
    state_fields = {name: dict(shape=list(getattr(one_state, name).shape), dtype=str(getattr(one_state, name).dtype),
        bytes=int(np.prod(getattr(one_state, name).shape, dtype=int)) * np.dtype(getattr(one_state, name).dtype).itemsize)
        for name in one_state.__dataclass_fields__}
    state_bytes = sum(v["bytes"] for v in state_fields.values())
    event_bytes = sum(int(np.prod(shape, dtype=int)) * np.dtype(dtype).itemsize for shape, dtype in CONTEXT.values())
    entries = max_steps // 244 + 2
    components = dict(current_and_final_states=2 * episodes * state_bytes,
        ring_states=episodes * window * state_bytes, saved_states=episodes * 3 * window * state_bytes,
        postdeath_states=episodes * 3 * state_bytes, ring_events=episodes * window * event_bytes,
        saved_events=episodes * 3 * window * event_bytes, masks=episodes * 3 * (window + 1),
        level_entries=episodes * entries * 2 * 4)
    total = sum(components.values())
    if episodes <= 0 or window <= 0 or max_steps <= 0 or total > HISTORY_CAP:
        raise ValueError("Requested logical history exceeds the fixed256MiB cap or has invalid dimensions.")
    return dict(logical_history_bytes=total, cap_bytes=HISTORY_CAP, episodes=episodes, window=window,
        max_steps=max_steps, state_fields=state_fields, state_bytes_per_game=state_bytes,
        event_bytes_per_decision=event_bytes, components=components,
        caveat="Logical history buffers only: excludes model, CNN/XLA intermediates, compiler/runtime and temporary copies; not a total GPU-fit guarantee.")


def initialize_buffers(states, max_steps=CAP, window=WINDOW):
    import jax.numpy as jnp
    episodes = states.step.shape[0]
    fields = {name: getattr(states, name) for name in states.__dataclass_fields__}
    levels = max_steps // 244 + 2
    result = dict(ring={k: jnp.zeros((window,) + v.shape, v.dtype) for k, v in fields.items()},
        states={k: jnp.zeros((episodes, 3, window) + v.shape[1:], v.dtype) for k, v in fields.items()},
        post={k: jnp.zeros((episodes, 3) + v.shape[1:], v.dtype) for k, v in fields.items()},
        ring_events={k: jnp.zeros((window, episodes) + shape, dtype) for k, (shape, dtype) in CONTEXT.items()},
        events={k: jnp.zeros((episodes, 3, window) + shape, dtype) for k, (shape, dtype) in CONTEXT.items()},
        mask=jnp.zeros((episodes, 3), bool), valid=jnp.zeros((episodes, 3, window), bool),
        entry_step=jnp.full((episodes, levels), -1, jnp.int32), entry_lives=jnp.full((episodes, levels), -1, jnp.int32))
    result["entry_step"] = result["entry_step"].at[jnp.arange(episodes), states.level - 1].set(states.step)
    result["entry_lives"] = result["entry_lives"].at[jnp.arange(episodes), states.level - 1].set(states.lives)
    return result


def record_transition(buffers, time, states, following, event):
    """Save the last32 decisions INCLUDING the fatal action, plus one postdeath state."""
    import jax
    import jax.numpy as jnp
    window = buffers["valid"].shape[-1]
    buffers = dict(buffers)
    buffers["ring"] = {k: old.at[time % window].set(getattr(states, k)) for k, old in buffers["ring"].items()}
    buffers["ring_events"] = {k: old.at[time % window].set(event[k].astype(old.dtype))
                              for k, old in buffers["ring_events"].items()}
    mask = event["died"][:, None] & event["valid"][:, None] & (jnp.arange(3)[None] == (3 - states.lives)[:, None])
    def capture(data):
        indices, padding = ring_indices(time, window, jnp)
        valid = jnp.swapaxes(data["ring_events"]["valid"][indices], 0, 1) & padding[None]
        def ordered(value):
            value = jnp.swapaxes(value[indices], 0, 1)
            return jnp.where(valid.reshape(valid.shape + (1,) * (value.ndim - 2)), value, jnp.zeros_like(value))
        def select(old, new):
            return jnp.where(mask.reshape(mask.shape + (1,) * (old.ndim - 2)), new[:, None], old)
        return dict(data, states={k: select(old, ordered(data["ring"][k])) for k, old in data["states"].items()},
            events={k: select(old, ordered(data["ring_events"][k])) for k, old in data["events"].items()},
            post={k: select(old, getattr(following, k)) for k, old in data["post"].items()},
            mask=data["mask"] | mask, valid=select(data["valid"], valid))
    buffers = jax.lax.cond(jnp.any(mask), capture, lambda b: b, buffers)
    entry = following.level > states.level
    columns = jnp.arange(buffers["entry_step"].shape[1])[None]
    first = entry[:, None] & (columns == (following.level - 1)[:, None]) & (buffers["entry_step"] < 0)
    buffers["entry_step"] = jnp.where(first, following.step[:, None], buffers["entry_step"])
    buffers["entry_lives"] = jnp.where(first, following.lives[:, None], buffers["entry_lives"])
    return buffers


def evaluate_windows(params, seed=1000, episodes=EPISODES, max_steps=CAP):
    """Original greedy evaluation/RNG with bounded additional instrumentation."""
    import jax
    import jax.numpy as jnp
    from ppo import frozen_policy_diagnostic as frozen
    from pacman_az import env
    if seed != 1000 or not 1 <= max_steps <= CAP:
        raise ValueError("Only the development key1000 and a positive cap<=10000 are permitted.")
    template = jax.eval_shape(env.reset, jax.ShapeDtypeStruct((2,), jnp.uint32))
    memory_estimate(template, episodes=episodes, max_steps=max_steps)
    @jax.jit
    def run(params):
        rng, reset_key = jax.random.split(jax.random.PRNGKey(seed))
        states = jax.vmap(env.reset)(jax.random.split(reset_key, episodes))
        buffers = initialize_buffers(states, max_steps)
        def tick(carry):
            time, states, rng, buffers = carry
            rng, action_key = jax.random.split(rng)
            def select(state, key):
                legal = env.legal_actions(state)
                pi, value = frozen.NETWORK.apply(params, env.observe(state), legal)
                return jnp.argmax(pi.logits).astype(jnp.int32), pi.probs, pi.entropy(), value, legal
            action, probability, entropy, value, legal = jax.vmap(select)(states, jax.random.split(action_key, episodes))
            following, info = jax.vmap(env.step)(states, action)
            event = dict(action=action, probabilities=probability, legal=legal, entropy=entropy,
                value=value, raw_reward=info.reward, died=info.died, valid=~states.terminated,
                step=states.step, level=states.level, lives=states.lives, pellets_left=states.pellets_left,
                frightened_timer=states.frightened_timer, power_pills_left=jnp.sum(states.pellets == 2, axis=(-2, -1)))
            buffers = record_transition(buffers, time, states, following, event)
            return time + 1, following, rng, buffers
        time, final, _, buffers = jax.lax.while_loop(lambda c: (c[0] < max_steps) & jnp.any(~c[1].terminated),
            tick, (jnp.int32(0), states, rng, buffers))
        # The ring itself is not persisted: only saved life-loss windows and scalar entry metadata.
        buffers = {k: v for k, v in buffers.items() if k not in ("ring", "ring_events")}
        return dict(metrics=frozen.final_metrics(final), buffers=buffers, ticks=time)
    return run(params)


def classify_actions(legal, died, chosen, probabilities):
    import numpy as np
    legal, died, probabilities = np.asarray(legal, bool), np.asarray(died, bool), np.asarray(probabilities, float)
    if (legal.shape != (4,) or died.shape != (4,) or probabilities.shape != (4,)
            or not np.isfinite(probabilities).all() or not 0 <= chosen < 4 or not legal[chosen]
            or not died[chosen] or chosen != int(np.argmax(probabilities))):
        raise ValueError("Recorded greedy action must be legal and reproduce the observed death.")
    survivors = legal & ~died
    return dict(legal_actions=int(legal.sum()), nonfatal_legal_actions=int(survivors.sum()),
        has_legal_nonfatal_immediate_alternative=bool(survivors.any()), no_legal_survivor=not bool(survivors.any()))


def choose_examples(rows):
    selected = []
    for seed in range(3):
        candidates = [r for r in rows if r["training_seed"] == seed and r["level"] >= 3]
        if not candidates:
            raise ValueError(f"No recorded L3+ death for seed{seed}; no example will be invented.")
        row = min(candidates, key=lambda r: (r["game"], r["life_index"]))
        selected.append({key: row[key] for key in ("training_seed", "game", "life_index", "level")})
    return selected


def input_manifest():
    paths = read_json(RUNTIME / "paths.json")
    inputs = {str(RUNTIME / name): digest(RUNTIME / name) for name in ("paths.json", "root_protocol.json", "protected_files.json")}
    models, copies = {}, {f"provenance/{name}": inputs[str(RUNTIME / name)] for name in ("paths.json", "root_protocol.json", "protected_files.json")}
    for seed in range(3):
        folder = ROOT / "resultados/ppo/popart20m_20261115_5704d8cb/seeds" / f"seed{seed}"
        cfg = read_json(folder / "config.json")
        if (cfg["SEED"] != seed or cfg["EVAL_SEED"] != 1000 or cfg["EVAL_EPISODES"] != 64
                or cfg["EVAL_MAX_PASOS"] != CAP or cfg.get("POPART_ENABLED") is not True
                or cfg["ACTUAL_TIMESTEPS"] != 19988480 or cfg["NUM_UPDATES"] != 19520):
            raise ValueError("A fixed final PopArt development protocol changed.")
        for name, sha in cfg["SOURCE_SHA256"].items():
            if digest(ROOT / name) != sha:
                raise ValueError(f"The model's preserved environment/PPO source changed: {name}")
        receipt = read_json(folder / "complete.json")
        if (receipt["model_sha256"] != digest(folder / "params.msgpack")
                or receipt["final_evaluation_sha256"] != digest(folder / "evaluations/eval_019520.json")
                or receipt["actual_interactions"] != 19988480 or receipt["updates"] != 19520):
            raise ValueError("A completed final-model receipt no longer matches its frozen inputs.")
        models[str(seed)] = str(folder)
        for name in ("config.json", "params.msgpack", "complete.json", "evaluations/eval_019520.json"):
            inputs[str(folder / name)] = digest(folder / name)
            if name != "params.msgpack":
                copies[f"provenance/models/seed{seed}/{Path(name).name}"] = inputs[str(folder / name)]
    return dict(version=1, feature=SOURCE, models=models, input_sha256=inputs,
        input_copy_sha256=copies,
        source_sha256={name: digest(ROOT / name) for name in SOURCES}, runtime_dir=str(RUNTIME),
        protocol=dict(eval_seed=1000, episodes=64, max_steps=CAP, greedy=True, start_level=1, start_lives=3,
            window=32, life_slots=3, no_training=True, no_reserved_evaluation=True),
        example_rule="First L3+ death per training seed in (game,life_index) order, before alternatives.",
        semantics=NOTE)


def verify_inputs(manifest, output=None):
    for name, sha in manifest["input_sha256"].items():
        if digest(shared.local_path(name)) != sha:
            raise ValueError(f"A frozen input changed: {name}")
    for name, sha in manifest["source_sha256"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"A frozen source changed: {name}")
        if output is not None and digest(Path(output) / "sources" / name) != sha:
            raise ValueError(f"A source snapshot changed: {name}")
    if output is not None:
        for name, sha in manifest.get("input_copy_sha256", {}).items():
            if digest(Path(output) / name) != sha:
                raise ValueError(f"An input/config/protocol snapshot changed: {name}")


def flatten_result(result):
    import numpy as np
    b = result["buffers"]
    arrays = {f"window_state_{k}": np.asarray(v) for k, v in b["states"].items()}
    arrays.update({f"post_state_{k}": np.asarray(v) for k, v in b["post"].items()})
    arrays.update({f"event_{k}": np.asarray(v) for k, v in b["events"].items()})
    arrays.update(mask=np.asarray(b["mask"]), valid=np.asarray(b["valid"]),
        entry_step=np.asarray(b["entry_step"]), entry_lives=np.asarray(b["entry_lives"]))
    if any(not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Non-finite history/context/padding is not a valid recorded event.")
    metrics = {k: np.asarray(v).tolist() for k, v in result["metrics"].items()}
    if (arrays["mask"].sum(axis=1).tolist() != metrics["muertes"]
            or not arrays["valid"][..., -1][arrays["mask"]].all()
            or not arrays["event_died"][..., -1][arrays["mask"]].all()):
        raise ValueError("Missing, duplicated or invalid life-loss windows.")
    return arrays, metrics


def death_rows(seed, arrays):
    import numpy as np
    from pacman_az import maze
    rows = []
    for game, slot in np.argwhere(arrays["mask"]):
        game, slot = int(game), int(slot)
        pre = arrays["window_state_pacman"][game, slot, -1]
        action = int(arrays["event_action"][game, slot, -1])
        target = int(maze.NEIGHBOR_FLAT[int(pre[0]) * maze.W + int(pre[1]), action])
        if target < 0:
            raise ValueError("A recorded fatal action was illegal.")
        row = dict(training_seed=seed, game=game, life_index=slot + 1,
            action=action, pre_row=int(pre[0]), pre_col=int(pre[1]), target_row=target // maze.W, target_col=target % maze.W)
        for key in ("step", "level", "lives", "pellets_left", "frightened_timer", "power_pills_left", "raw_reward", "entropy", "value"):
            row[key] = arrays["event_" + key][game, slot, -1].item()
        row["chosen_probability"] = float(arrays["event_probabilities"][game, slot, -1, action])
        row["window_valid_decisions"] = int(arrays["valid"][game, slot].sum())
        row.update(step_before=row["step"], death_step=int(arrays["post_state_step"][game, slot]),
            lives_after=int(arrays["post_state_lives"][game, slot]),
            pellets_left_after=int(arrays["post_state_pellets_left"][game, slot]))
        rows.append(row)
    return rows


def audit_alternatives(arrays):
    """Reproduce exact chosen transitions before classifying all legal alternatives."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from pacman_az import env
    from ppo.frozen_policy_diagnostic import fatal_counterfactuals
    episodes = arrays["mask"].shape[0]
    mask = arrays["mask"].reshape(-1)
    pre = env.EnvState(**{name: jnp.asarray(arrays["window_state_" + name][:, :, -1].reshape(
        (episodes * 3,) + arrays["window_state_" + name].shape[3:])) for name in env.EnvState.__dataclass_fields__})
    action = jnp.asarray(arrays["event_action"][:, :, -1].reshape(-1))
    following, info = jax.block_until_ready(jax.jit(jax.vmap(env.step))(pre, action))
    for name in env.EnvState.__dataclass_fields__:
        expected = arrays["post_state_" + name].reshape((episodes * 3,) + arrays["post_state_" + name].shape[2:])
        if not np.array_equal(np.asarray(getattr(following, name))[mask], expected[mask]):
            raise ValueError(f"Fatal chosen-action replay differs: poststate.{name}")
    if (not np.asarray(info.died)[mask].all()
            or not np.array_equal(np.asarray(info.reward)[mask], arrays["event_raw_reward"][:, :, -1].reshape(-1)[mask])):
        raise ValueError("Fatal chosen-action replay differs in death/reward.")
    result = jax.block_until_ready(fatal_counterfactuals(pre, jnp.asarray(mask)))
    legal, died = np.asarray(result["legal"]), np.asarray(result["died"])
    rows = []
    for flat in np.flatnonzero(mask):
        game, slot = divmod(int(flat), 3)
        if not np.array_equal(legal[flat], arrays["event_legal"][game, slot, -1]):
            raise ValueError("Saved legal mask differs from the exact pre-death state.")
        classification = classify_actions(legal[flat], died[flat], int(action[flat]), arrays["event_probabilities"][game, slot, -1])
        rows.append(dict(game=game, life_index=slot + 1, chosen_reproduced=True, **classification))
    return rows, dict(legal=legal.reshape(episodes, 3, 4), died=died.reshape(episodes, 3, 4))


def collect(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = dict(phase="collecting", current_seed=None, completed_seeds=[])
    write_json(output / "status.json", status)
    try:
        manifest = input_manifest()
        write_json(output / "manifest.json", manifest)
        for name in manifest["source_sha256"]:
            target = output / "sources" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(target, (ROOT / name).read_bytes())
        for name in ("paths.json", "root_protocol.json", "protected_files.json"):
            target = output / "provenance" / name
            target.parent.mkdir(exist_ok=True)
            atomic_write(target, (RUNTIME / name).read_bytes())
        for seed, model in manifest["models"].items():
            for name in ("config.json", "complete.json", "evaluations/eval_019520.json"):
                target = output / "provenance/models" / f"seed{seed}" / Path(name).name
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_write(target, (Path(model) / name).read_bytes())
        import jax
        import jax.numpy as jnp
        import numpy as np
        from pacman_az import env
        from ppo import frozen_policy_diagnostic as frozen
        template = jax.eval_shape(env.reset, jax.ShapeDtypeStruct((2,), jnp.uint32))
        estimate = memory_estimate(template)
        write_json(output / "memory_budget.json", estimate)
        rows, raw_hashes, verification = [], {}, {}
        for seed in range(3):
            status["current_seed"] = seed
            write_json(output / "status.json", status, replace=True)
            folder = output / f"seed{seed}"
            folder.mkdir()
            model = Path(manifest["models"][str(seed)])
            result = jax.block_until_ready(evaluate_windows(frozen.load_params(model)))
            verification[str(seed)] = frozen.verify_greedy(result["metrics"], read_json(model / "evaluations/eval_019520.json"))
            arrays, metrics = flatten_result(result)
            rows.extend(death_rows(seed, arrays))
            write_json(folder / "raw_evaluation.json", dict(partidas=metrics, verification=verification[str(seed)]))
            np.savez_compressed(folder / "compact.npz", **arrays)
            raw_hashes[f"seed{seed}/compact.npz"] = digest(folder / "compact.npz")
            raw_hashes[f"seed{seed}/raw_evaluation.json"] = digest(folder / "raw_evaluation.json")
            status["completed_seeds"].append(seed)
            print(f"Collected seed{seed}: raw64exact, deaths={int(arrays['mask'].sum())}", flush=True)
            del result, arrays
        selection = choose_examples(rows)
        write_json(output / "selection.json", dict(rule=manifest["example_rule"], cases=selection,
            chosen_before_alternative_outcomes=True))
        shared.csv_write(output / "deaths_before_alternatives.csv", rows)
        # Selection is committed before any one-step counterfactual inference.
        classified, alternative_rows = [], []
        for seed in range(3):
            folder = output / f"seed{seed}"
            with np.load(folder / "compact.npz", allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
            cases, outcomes = audit_alternatives(arrays)
            by_id = {(r["game"], r["life_index"]): r for r in cases}
            classified.extend(dict(row, **{k: v for k, v in by_id[(row["game"], row["life_index"])].items()
                if k not in ("game", "life_index")}) for row in rows if row["training_seed"] == seed)
            for row in cases:
                game, slot = row["game"], row["life_index"] - 1
                alternative_rows.extend(dict(training_seed=seed, game=game, life_index=slot + 1, action=a,
                    chosen=a == int(arrays["event_action"][game, slot, -1]),
                    policy_probability=float(arrays["event_probabilities"][game, slot, -1, a]),
                    legal=bool(outcomes["legal"][game, slot, a]), died_this_step=bool(outcomes["died"][game, slot, a])) for a in range(4))
            np.savez_compressed(folder / "alternatives.npz", **outcomes)
            raw_hashes[f"seed{seed}/alternatives.npz"] = digest(folder / "alternatives.npz")
            del arrays
        shared.csv_write(output / "deaths.csv", classified)
        shared.csv_write(output / "alternatives.csv", alternative_rows)
        verify_inputs(manifest, output)
        write_json(output / "collect_complete.json", dict(passed=True, all_raw_fields_exact=True,
            models=3, games_per_model=64, total_games=192, all_chosen_deaths_reproduced=True,
            raw_sha256=raw_hashes, selection_sha256=digest(output / "selection.json"),
            deaths_sha256=digest(output / "deaths.csv"), alternatives_sha256=digest(output / "alternatives.csv"),
            memory=estimate, verification=verification))
        status.update(phase="collected", current_seed=None)
        write_json(output / "status.json", status, replace=True)
    except BaseException as exc:
        status.update(phase="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(output / "status.json", status, replace=True)
        raise


def verify_collection(output):
    output = Path(output)
    manifest = read_json(output / "manifest.json")
    if manifest.get("feature") != SOURCE:
        raise ValueError("This is not the new frozen L3 diagnostic; existing studies are not modified.")
    verify_inputs(manifest, output)
    receipt = read_json(output / "collect_complete.json")
    if (receipt.get("passed") is not True or receipt.get("all_raw_fields_exact") is not True
            or receipt.get("all_chosen_deaths_reproduced") is not True
            or receipt.get("total_games") != 192 or receipt.get("models") != 3
            or receipt.get("games_per_model") != 64):
        raise ValueError("The complete, exactly verified development cohort is required.")
    expected_raw = {f"seed{seed}/{name}" for seed in range(3)
                    for name in ("compact.npz", "raw_evaluation.json", "alternatives.npz")}
    if set(receipt["raw_sha256"]) != expected_raw:
        raise ValueError("Missing raw history/evaluation/alternative input identities.")
    hashes = dict(receipt["raw_sha256"])
    hashes.update({"selection.json": receipt["selection_sha256"], "deaths.csv": receipt["deaths_sha256"],
                   "alternatives.csv": receipt["alternatives_sha256"]})
    for name, sha in hashes.items():
        if digest(output / name) != sha:
            raise ValueError(f"A committed diagnostic input changed: {name}")
    return manifest, receipt


def read_deaths(output):
    import csv
    with (Path(output) / "deaths.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    integers = ("training_seed", "game", "life_index", "action", "pre_row", "pre_col", "target_row", "target_col",
                "step", "level", "lives", "pellets_left", "frightened_timer", "power_pills_left", "window_valid_decisions",
                "legal_actions", "nonfatal_legal_actions", "step_before", "death_step", "lives_after", "pellets_left_after")
    for row in rows:
        for key in integers:
            row[key] = int(row[key])
        for key in ("raw_reward", "entropy", "value", "chosen_probability"):
            row[key] = float(row[key])
        for key in ("chosen_reproduced", "has_legal_nonfatal_immediate_alternative", "no_legal_survivor"):
            if row[key] not in ("True", "False"):
                raise ValueError("Invalid boolean death classification.")
            row[key] = row[key] == "True"
    return rows


def case_frames(output, case):
    """Only the selected short original window, never a newly replayed policy."""
    import numpy as np
    seed, game, slot = case["training_seed"], case["game"], case["life_index"] - 1
    with np.load(Path(output) / f"seed{seed}/compact.npz", allow_pickle=False) as data:
        valid = data["valid"][game, slot]
        indices = np.flatnonzero(valid)
        if not len(indices) or indices[-1] != WINDOW - 1 or not np.all(np.diff(indices) == 1):
            raise ValueError("A video window must have contiguous valid decisions ending at the fatal action.")
        fields = ("pellets", "pacman", "pacman_dir", "ghosts", "ghost_dir", "ghost_state", "frightened_timer",
                  "score", "lives", "level", "step")
        frames = {name: np.concatenate((data["window_state_" + name][game, slot, indices],
            data["post_state_" + name][game, slot][None]))[None] for name in fields}
        events = {name[6:]: data[name][game, slot, indices] for name in data.files if name.startswith("event_")}
        for name, source in (("action", "action"), ("policy", "probabilities"), ("prior", "probabilities"),
                             ("value", "value"), ("reward", "raw_reward"), ("done", "died"), ("legal", "legal")):
            value = events[source]
            frames[name] = np.concatenate((value, np.zeros((1,) + value.shape[1:], value.dtype)))[None]
        if (int(events["level"][-1]) != case["level"] or not events["died"][-1]
                or frames["lives"][0, -1] != frames["lives"][0, -2] - 1):
            raise ValueError("The selected window does not end in its recorded life loss.")
    return frames, events


def summarize(output, rows):
    import numpy as np
    import matplotlib.pyplot as plt
    from pacman_az import maze
    summaries, entry_rows, maps, model_summaries = [], [], {}, []
    for seed in range(3):
        raw = read_json(Path(output) / f"seed{seed}/raw_evaluation.json")["partidas"]
        levels = np.asarray(raw["nivel"])
        model_summaries.append(dict(training_seed=seed, games=64,
            raw_score_mean=float(np.mean(raw["puntaje"])), level_max=int(levels.max()),
            reached_level3=int((levels >= 3).sum()), completed_level3=int((levels >= 4).sum()),
            deaths=int(sum(raw["muertes"])), cuts={key: int(sum(raw[key])) for key in
                ("corte_sin_comer", "corte_limite_entorno", "corte_limite_evaluacion")}))
        with np.load(Path(output) / f"seed{seed}/compact.npz", allow_pickle=False) as data:
            step, lives = data["entry_step"], data["entry_lives"]
        for level in range(1, int(levels.max()) + 1):
            selected = [r for r in rows if r["training_seed"] == seed and r["level"] == level]
            mask = step[:, level - 1] >= 0
            if not np.array_equal(mask, levels >= level):
                raise ValueError("A reached level has missing or extraneous first-entry metadata.")
            for game in np.flatnonzero(mask):
                entry_rows.append(dict(training_seed=seed, game=int(game), level=level,
                    entry_step=int(step[game, level - 1]), entry_lives=int(lives[game, level - 1])))
            deaths = len(selected)
            avoidable = sum(r["has_legal_nonfatal_immediate_alternative"] for r in selected)
            hist = {str(n): int((lives[mask, level - 1] == n).sum()) for n in range(4)}
            summaries.append(dict(training_seed=seed, level=level, reached_games=int(mask.sum()),
                completed_games=int((levels > level).sum()), deaths=deaths,
                has_immediate_alternative=avoidable, no_legal_survivor=deaths - avoidable,
                immediate_alternative_fraction=avoidable / deaths if deaths else None,
                entry_lives_histogram=hist, entry_lives_mean=float(lives[mask, level - 1].mean()) if mask.any() else None))
            heatmap = np.zeros((maze.H, maze.W), np.int32)
            for row in selected:
                if maze.WALL[row["target_row"], row["target_col"]]:
                    raise ValueError("Death target lies in a wall; do not substitute the reset spawn.")
                heatmap[row["target_row"], row["target_col"]] += 1
            maps[f"seed{seed}_level{level}"] = heatmap
        fig, ax = plt.subplots(figsize=(6, 6.5), layout="constrained")
        heatmap = sum((value for key, value in maps.items() if key.startswith(f"seed{seed}_level")
                      and int(key.split("level")[-1]) >= 3), np.zeros((maze.H, maze.W), np.int32))
        image = ax.imshow(heatmap, cmap="magma")
        ax.set(title=f"PopArt semilla{seed}: muertes L3+\nCasilla destino fatal, no spawn tras perder vida")
        ax.set_axis_off()
        fig.colorbar(image, ax=ax, label="Muertes observadas")
        fig.savefig(Path(output) / f"death_targets_seed{seed}.png", dpi=145)
        plt.close(fig)
    np.savez_compressed(Path(output) / "death_heatmaps.npz", **maps)
    shared.csv_write(Path(output) / "per_level.csv", summaries)
    shared.csv_write(Path(output) / "level_entries.csv", entry_rows)
    write_json(Path(output) / "summary.json", dict(per_seed_level=summaries, per_model=model_summaries, evaluation_seed=1000,
        games_per_model=64, training_models=3, semantics=NOTE, reaching_vs_completing="ReachingL3 completesL2, notL3; completingL3 requires reachingL4."))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    for seed, color in enumerate(("#2878a9", "#008675", "#aa6f35")):
        selected = [r for r in summaries if r["training_seed"] == seed]
        axes[0].plot([r["level"] for r in selected], [r["reached_games"] for r in selected], "o-", color=color, label=f"S{seed} llegan")
        axes[0].plot([r["level"] for r in selected], [r["completed_games"] for r in selected], "--", color=color, label=f"S{seed} completan")
        axes[1].plot([r["level"] for r in selected], [r["deaths"] for r in selected], "o-", color=color, label=f"S{seed}")
        axes[2].plot([r["level"] for r in selected], [r["immediate_alternative_fraction"] for r in selected], "o-", color=color, label=f"S{seed}")
    for ax, title in zip(axes, ("Llegar no equivale a completar", "Vidas perdidas por nivel", "Muertes con alternativa legal no fatal\nSólo UN paso / mismo azar")):
        ax.set(title=title, xlabel="Nivel")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    axes[0].set_ylim(-1, 65)
    axes[2].set_ylim(-.03, 1.03)
    fig.suptitle("DESARROLLO key1000 · 64 partidas normales/modelo · tres políticas congeladas")
    fig.savefig(Path(output) / "per_level.png", dpi=145)
    plt.close(fig)
    lines = ["Diagnóstico congelado PopArt: muertes desde nivel3", "",
        "Sin entrenamiento, tuning, nuevas recompensas ni evaluación del test consumido1732050.",
        "Se verifican exactamente los10campos brutos de64partidas de desarrollo por modelo/key1000.",
        "Todas empiezan normalmente enL1 con3vidas. Llegar aL3 completaL2; completarL3 exige llegar aL4.",
        "Se registran TODAS las pérdidas de vida, no sólo gameover; ventanas de32decisiones incluyendo la fatal, más un estado posterior.",
        "Una ventana puede incluir niveles/vidas anteriores: cada estado conserva sus recursos reales; no se reinicia el anillo por muerte.",
        NOTE,
        "La selección de estados PORQUE hubo una muerte y el RNG oculto fijado introduce sesgo retrospectivo.",
        "Sin superviviente legal de un paso no demuestra un atrapamiento global inevitable: decisiones anteriores podrían cambiar la situación.",
        "Una alternativa inmediata no demuestra que el actor/recompensa esté mal ni que esa alternativa maximice retorno.",
        "V(s) estima retorno descontado del entrenamiento: reward original×0,1. Restaurar unidades originales de PopArt NO lo convierte en puntaje bruto.",
        "V(s) no esQ(s,a), probabilidad de morir ni confianza de la política; su magnitud no prueba sobreconfianza o balance de gradientes actor/crítico.",
        "Ghost_state, timer y recursos se guardan como hechos del entorno, sin inferir causas/modos adicionales.",
        "Cero muertes en un nivel deja fracciónNA, nunca0. Los estados/juegos no son semillas de entrenamiento independientes.",
        "Los tres videos muestran el primer caso L3+ por(game,vida) de cada semilla, elegido ANTES de alternativas.",
        "Son ejemplos descriptivos, no una muestra representativa ni comportamiento óptimo.",
        "Los histogramas de entrada usan vidas exactas al llegar; las muertes se ubican en la casilla destino, no el spawn.",
        "El presupuesto de memoria publicado cuenta buffers lógicos, no toda la memoria XLA/CNN/GPU.",
        "LosNPZ completos permanecen locales y se identifican porSHA; elZIP excluye pesos e historia grande."]
    atomic_write(Path(output) / "report.txt", ("\n".join(lines) + "\n").encode())
    return summaries


def decode_video(path, spec=VIDEO):
    import imageio_ffmpeg
    from experiments.popart20m_5704d8cb.evidence import decode_video as original_decode
    if spec == VIDEO:
        return original_decode(path)
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(reader)
        count = 0
        for frame in reader:
            if len(frame) != spec["width"] * spec["height"] * 3:
                raise ValueError("Invalid decoded frame size.")
            count += 1
        if count != round(spec["seconds"] * spec["fps"]) or tuple(metadata["size"]) != (spec["width"], spec["height"]):
            raise ValueError("Decoded video does not match the requested fixture dimensions/duration.")
        return dict(passed=True, frames=count, dimensions=[spec["width"], spec["height"]], fps=spec["fps"])
    finally:
        reader.close()


def render_video(output, cases, spec=VIDEO):
    import numpy as np
    import pygame
    import imageio_ffmpeg
    from dashboard.charts import BG, INK, INK2, YELLOW, FontBook
    from dashboard.data import Cursor, Frame, Segment, load_maze
    from dashboard.game_view import GameView
    class BoardView(GameView):
        @staticmethod
        def chrome(scale, mini):
            return dict(pad=0, top=0, bottom=0, meter=0, meter_gap=0)
        def _draw_hud(self, *args):
            pass
    # Draw at the full logical presentation size even for a short CPU fixture encode.
    pygame.display.init()
    pygame.font.init()
    pygame.display.set_mode((1, 1))
    fonts, canvas = FontBook(), pygame.Surface((1280, 720))
    loaded = [case_frames(output, case) for case in cases]
    segments = [Segment.from_arrays(frames, f"seed{case['training_seed']}") for (frames, _), case in zip(loaded, cases)]
    view = BoardView(fonts, 1., 0, mini=True)
    view.set_maze(load_maze())
    view.set_rect(pygame.Rect(32, 142, 432, 478))
    def text(value, x, y, size=22, color=INK, width=None):
        canvas.blit(fonts.fit(value, size, color, width or (1280 - x - 24), "regular"), (x, y))
    movie = Path(output) / "l3_death_windows.mp4"
    count = round(spec["seconds"] * spec["fps"])
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-n", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{spec['width']}x{spec['height']}", "-r", str(spec["fps"]), "-i", "-", "-an", "-c:v", "libx264",
        "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
    qa = set(min(count - 1, round(spec["fps"] * spec["seconds"] * (i + .5) / 3)) for i in range(3))
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            try:
                for number in range(count):
                    progress = number / max(count - 1, 1) * 3
                    index = min(int(progress), 2)
                    local = min((progress - index) * 12, 12)
                    case, seg, events = cases[index], segments[index], loaded[index][1]
                    decisions = len(events["action"])
                    position = min(local * decisions / 10, decisions)
                    frame_index = min(int(position), seg.T - 1)
                    frame = lambda k: Frame(seg, k) if 0 <= k < seg.T else None
                    canvas.fill(BG)
                    text(f"PopArt semilla {case['training_seed']} · muerte en nivel {case['level']} · partida {case['game']} / vida {case['life_index']}", 26, 18, 30)
                    text("DESARROLLO key1000 · historia original, sin replay ni cambios de política", 26, 62, 23, INK2)
                    text("Hasta 32 decisiones incluida la fatal + estado posterior", 26, 102, 22, YELLOW)
                    # Hold exact snapshots: no tween can mix predeath text with reset actors.
                    view.draw(canvas, Cursor(None, frame(frame_index), None, None, 0.), number / spec["fps"], {})
                    x = 520
                    text(f"Paso global {int(seg.step[0,frame_index])} · nivel {int(seg.level[0,frame_index])} · vidas {int(seg.lives[0,frame_index])}", x, 150, 27)
                    text(f"Puntaje {int(seg.score[0,frame_index])} · bolitas {np.count_nonzero(seg.pellets[0,frame_index])}", x, 195, 25)
                    if frame_index < decisions:
                        action = int(events["action"][frame_index])
                        names = ("ARRIBA", "IZQUIERDA", "ABAJO", "DERECHA")
                        text(f"Acción observada: {names[action]} · π={events['probabilities'][frame_index,action]:.4f}", x, 250, 27, YELLOW)
                        text(f"Entropía {events['entropy'][frame_index]:.3f} · V(s), retorno entren.: {events['value'][frame_index]:.2f}", x, 298, 25)
                        text(f"Reward bruto {events['raw_reward'][frame_index]:.0f} · fright timer {events['frightened_timer'][frame_index]} · power {events['power_pills_left'][frame_index]}", x, 342, 23)
                        for action_index in range(4):
                            legal = bool(events["legal"][frame_index, action_index])
                            probability = events["probabilities"][frame_index, action_index]
                            text(f"{names[action_index]:10}   {'legal' if legal else 'ilegal'}   π={probability:.4f}", x, 402 + 35 * action_index, 23)
                        text("V: retorno descontado de reward×0,1; no puntaje bruto.", x, 551, 20, INK2)
                        text("No es P(muerte), confianza ni balance de gradientes.", x, 584, 20, INK2)
                    else:
                        text("DESPUÉS DE PERDER LA VIDA", x, 275, 29, YELLOW)
                        text("No se muestra una acción ni política posterior ficticia.", x, 330, 23)
                    text("Ejemplo elegido antes de alternativas; no por puntaje ni evitabilidad.", 26, 646, 21, INK2)
                    text("No morir en UN paso ≠ seguridad global / acción óptima / prueba de causa. V(s) no es Q(s,a).", 26, 687, 19, INK2)
                    if number in qa:
                        pygame.image.save(canvas, str(Path(output) / f"qa_frame_{number:04d}.png"))
                    encoded = canvas if (spec["width"], spec["height"]) == (1280, 720) else pygame.transform.smoothscale(canvas, (spec["width"], spec["height"]))
                    process.stdin.write(pygame.image.tobytes(encoded, "RGB"))
            finally:
                process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("FFmpeg encoding failed.")
    finally:
        pygame.quit()
    return decode_video(movie, spec)


def _report(output, archive=None):
    output = Path(output).resolve()
    manifest, collection = verify_collection(output)
    # A failed render remains visible rather than silently retried/overwritten.
    write_json(output / "report_started.json", dict(collect_complete_sha256=digest(output / "collect_complete.json")))
    write_json(output / "status.json", dict(phase="reporting"), replace=True)
    rows = read_deaths(output)
    cases = read_json(output / "selection.json")["cases"]
    if cases != choose_examples(rows):
        raise ValueError("The predeclared examples changed after alternatives.")
    summarize(output, rows)
    for case in cases:
        import numpy as np
        frames, events = case_frames(output, case)
        path = output / f"example_seed{case['training_seed']}.npz"
        np.savez_compressed(path, **{f"frame_{k}": v for k, v in frames.items()}, **{f"event_{k}": v for k, v in events.items()})
    video = render_video(output, cases)
    verify_inputs(manifest, output)
    payload = {str(p.relative_to(output)): digest(p) for p in output.iterdir() if p.is_file()
               and p.suffix in (".png", ".txt", ".csv", ".json", ".mp4", ".npz") and p.name != "status.json"}
    write_json(output / "report_complete.json", dict(passed=True, video=video, payload_sha256=payload,
        collect_complete_sha256=digest(output / "collect_complete.json")))
    write_json(output / "status.json", dict(phase="completed", report_complete_sha256=digest(output / "report_complete.json")), replace=True)
    if archive is not None:
        return package(output, archive)


def report(output, archive=None):
    output = Path(output).resolve()
    started_before = (output / "report_started.json").exists()
    try:
        return _report(output, archive)
    except BaseException as exc:
        # Only an existing new diagnostic directory is updated; never create a recovery target.
        if (not started_before and (output / "manifest.json").is_file()
                and read_json(output / "manifest.json").get("feature") == SOURCE):
            write_json(output / "status.json", dict(phase="report_failed", error=f"{type(exc).__name__}: {exc}"), replace=True)
        raise


def package(output, archive):
    """Public recovery packager; no policy inference or file deletion."""
    output, archive = Path(output), Path(archive)
    manifest, collection = verify_collection(output)
    report_receipt = read_json(output / "report_complete.json")
    if (not report_receipt.get("passed")
            or report_receipt.get("collect_complete_sha256") != digest(output / "collect_complete.json")
            or report_receipt.get("video", {}).get("passed") is not True
            or report_receipt["video"].get("frames") != 1080):
        raise ValueError("Completed collection and report are required before packaging.")
    for name, sha in report_receipt["payload_sha256"].items():
        if digest(output / name) != sha:
            raise ValueError("A completed report payload changed.")
    # Full local histories and weights are excluded, but their identities remain in collect_complete.
    allowed = {".py", ".md", ".csv", ".json", ".png", ".txt", ".mp4", ".npz"}
    files = {str(p.relative_to(output)): p for p in output.rglob("*") if p.is_file() and p.suffix in allowed
        and p.name not in ("compact.npz", "archive_complete.json", "status.json")}
    hashes = {name: digest(path) for name, path in files.items()}
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as stream:
        for name, path in sorted(files.items()):
            stream.write(path, name)
        stream.writestr("ARCHIVE_MANIFEST.json", json.dumps(dict(payload_sha256=hashes,
            weights_excluded=True, full_histories_local_only=True), indent=2))
    verified = verify_archive(archive)
    if any(digest(files[name]) != sha for name, sha in hashes.items()):
        raise ValueError("A source/report payload changed during ZIP snapshot.")
    write_json(output / "archive_complete.json", dict(**verified, archive=str(archive)))
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh collection directory; report/package reuse only this new study.")
    parser.add_argument("--phase", choices=("collect", "report", "package"), required=True)
    parser.add_argument("--archive", type=Path, help="Exclusive new ZIP; optional for report, required for package.")
    args = parser.parse_args()
    if args.phase == "collect" and args.archive is not None:
        parser.error("--archive is report/package-only.")
    if args.phase == "package" and args.archive is None:
        parser.error("--archive is required for package.")
    try:
        if args.phase == "collect":
            collect(args.output)
        elif args.phase == "report":
            report(args.output, args.archive)
        else:
            package(args.output, args.archive)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


# Keep every public phase, including the recovery packager, above __main__.
if __name__ == "__main__":
    main()
