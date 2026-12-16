"""Three fixed, fresh PopArt PPO runs; import/help never initializes JAX."""
import argparse
import csv
from datetime import datetime, timezone
import io
import math
import os
from pathlib import Path
import statistics
import sys

from ppo.replicate_ppo import atomic_write, digest, exclusive_lock, read_json, write_json

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = "experiments.popart20m_5704d8cb"
SOURCE_DIR = "experimentos/ppo/popart20m_5704d8cb"
SOURCE_NAMES = ("popart_core.py", "test_popart_core.py", "README.md", "experiment.py",
                "evidence.py", "supervise.py", "test_experiment.py", "test_evidence.py",
                "test_supervise.py", "EXPERIMENT.md")
PROTOCOL_SHA = "681485ae1f0f92b7125b07fa103eb34447a67958e7f5f811dfe8ccbb825b963f"
PROTECTED_SHA = "c5683813d73c539ba9bca27f97dffe4e5d8323819487e14951dda3d5df4bd5b2"
ADAPTER_SHA = "88710d87a5ad1d80110e0935dfd4bd955bb76c48b417787f55edbbb029a14ba8"
POPART = dict(POPART_ENABLED=True, POPART_BETA=.001, POPART_STD_MIN=1e-4,
    POPART_STD_MAX=1e6, POPART_ADAM_MOMENTS="unchanged", POPART_ADAPTER_SHA256=ADAPTER_SHA)
STEPS, UPDATES, INTERVAL, HOLDOUT = 19_988_480, 19_520, 976, 1_732_050
RAW_FIELDS = ("puntaje", "nivel", "pasos", "vidas_restantes", "puntos_restantes", "muertes", "terminada",
              "corte_sin_comer", "corte_limite_entorno", "corte_limite_evaluacion")
DEPENDENCIES = ("agentes/ppo/episodic_life_experiment.py", "agentes/ppo/checkpointed_ppo.py", "agentes/ppo/ppo_pacman.py",
    "agentes/ppo/replicate_ppo.py", "agentes/ppo/batch_experiment.py", "agentes/ppo/level_progress_diagnostic.py",
    "agentes/ppo/frozen_policy_diagnostic.py", "pacman_az/env.py", "pacman_az/maze.py",
    "dashboard/charts.py", "dashboard/data.py", "dashboard/game_view.py", "dashboard/__init__.py",
    "pacman_az/__init__.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def local_path(value):
    text = str(value).replace("\\", "/")
    if os.name != "nt" and len(text) > 2 and text[1:3] == ":/":
        text = "/mnt/" + text[0].lower() + text[2:]
    return Path(text)


def source_hashes():
    return {f"{SOURCE_DIR}/{name}": digest(ROOT / SOURCE_DIR / name) for name in SOURCE_NAMES}


def csv_write(path, rows):
    if not rows:
        return
    with io.StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        atomic_write(path, stream.getvalue().encode(), replace=True)


def validate_evaluation(document, cfg, updates):
    """Validate raw games without changing the all-games denominator."""
    data, row = document["partidas"], document["progreso"]
    if set(data) != set(RAW_FIELDS) or any(len(data[k]) != cfg["EVAL_EPISODES"] for k in RAW_FIELDS):
        raise ValueError("Evaluation fields or denominator changed.")
    if (row["actualizaciones"] != updates or row["pasos_entorno"] != updates * cfg["NUM_ENVS"] * cfg["NUM_STEPS"]
            or row["partidas_evaluadas"] != cfg["EVAL_EPISODES"]):
        raise ValueError("Evaluation budget changed.")
    if any(not math.isfinite(float(value)) for values in data.values() for value in values):
        raise ValueError("Non-finite raw evaluation.")
    levels, scores = data["nivel"], data["puntaje"]
    if (row["partidas_nivel_2"] != sum(v >= 2 for v in levels)
            or not math.isclose(row["puntaje_medio"], statistics.mean(scores), abs_tol=1e-8)
            or row["nivel_maximo"] != max(levels)):
        raise ValueError("Evaluation summary disagrees with raw games.")
    result = dict(row, partidas_nivel_3=sum(v >= 3 for v in levels))
    if "partidas_nivel_3" in row and row["partidas_nivel_3"] != result["partidas_nivel_3"]:
        raise ValueError("Level3 summary disagrees with raw games.")
    result.update(level2_rate=result["partidas_nivel_2"] / len(levels),
                  level3_rate=result["partidas_nivel_3"] / len(levels))
    for name in ("popart_diagnostic", "death_trial_diagnostic"):
        for level in (2, 3):
            entries = document.get(name, {}).get(f"level{level}", {}).get("per_game")
            if entries is not None and (len(entries) != len(levels) or any(
                    r["game"] != i or bool(r["entered"]) != (levels[i] >= level)
                    or (r["entered"] and (r["entry_step"] is None or not 0 <= r["entry_lives"] <= 3))
                    for i, r in enumerate(entries))):
                raise ValueError("Level-entry metadata disagrees with raw games.")
    return result


def entry_histogram(document, level):
    diag = document.get("popart_diagnostic", document.get("death_trial_diagnostic", {}))
    rows = diag.get(f"level{level}", {}).get("per_game")
    if rows is None:
        return None
    return {str(lives): sum(r["entered"] and r["entry_lives"] == lives for r in rows) for lives in (0, 1, 2, 3)}


def build_plan(runtime_dir):
    runtime = local_path(runtime_dir).resolve()
    protocol = read_json(runtime / "root_protocol.json")
    if (protocol["training_seeds"] != [0, 1, 2] or protocol["actual_steps_per_model"] != STEPS
            or protocol["num_updates"] != UPDATES or protocol["updates_per_checkpoint"] != INTERVAL
            or protocol["evaluation"]["final_reserved_seed"] != HOLDOUT):
        raise ValueError("The declared protocol is not this fixed experiment.")
    original = protocol["original28configuration_values"]
    if len(original) != 28 or original.get("DEATH_PENALTY") != 0 or original.get("ANNEAL_LR") is not True:
        raise ValueError("The original control recipe changed.")
    controls, configs, inputs = {}, {}, {}
    for seed in range(3):
        ref = protocol["controls"][str(seed)]
        folder = local_path(ref["folder"]).resolve()
        controls[str(seed)] = str(folder)
        cfg = read_json(folder / "config.json")
        if cfg != dict(original, SEED=seed):
            raise ValueError("A control configuration changed beyond SEED.")
        configs[str(seed)] = dict(cfg, **POPART)
        for name, key in (("config.json", "config_sha256"), ("params.msgpack", "model_sha256"),
                          ("complete.json", "complete_sha256"),
                          ("evaluations/eval_019520.json", "final_evaluation_sha256")):
            path = folder / name
            if digest(path) != ref[key]:
                raise ValueError(f"A control identity changed: {path}")
            inputs[str(path)] = digest(path)
        receipt = read_json(folder / "complete.json")
        if (receipt["model_sha256"] != ref["model_sha256"] or receipt["actual_interactions"] != STEPS
                or receipt["optimizer_steps"] != UPDATES * 16):
            raise ValueError("A control receipt has an incompatible budget.")
        for updates in range(INTERVAL, UPDATES + 1, INTERVAL):
            path = folder / "evaluations" / f"eval_{updates:06d}.json"
            validate_evaluation(read_json(path), cfg, updates)
            if "evaluation_sha256" in receipt and receipt["evaluation_sha256"].get(path.name) != digest(path):
                raise ValueError("A preserved intermediate evaluation changed.")
            inputs[str(path)] = digest(path)
    sources = {name: digest(ROOT / name) for name in DEPENDENCIES}
    sources.update(source_hashes())
    if sources[f"{SOURCE_DIR}/popart_core.py"] != ADAPTER_SHA:
        raise ValueError("The frozen PopArt adapter changed.")
    for name, sha in original["SOURCE_SHA256"].items():
        if sources.get(name) != sha:
            raise ValueError(f"A pinned original source changed: {name}")
    if sources["agentes/ppo/episodic_life_experiment.py"] != original["ADAPTER_SHA256"]:
        raise ValueError("The episodic-life adapter changed.")
    return dict(version=1, runtime_dir=str(runtime), controls=controls, configs=configs,
        source_sha256=sources, input_sha256=inputs,
        runtime_sha256={name: digest(runtime / name) for name in
            ("root_protocol.json", "protected_files.json", "holdout_seed_audit.json", "paths.json")},
        protocol=protocol, seeds=[0, 1, 2], arm="popart", updates=UPDATES, actual_interactions=STEPS,
        checkpoint_interval=INTERVAL, development_seed=1000, heldout_seed=HOLDOUT,
        replication_unit="training_seed", primary="level3_rate", descriptive_guard="level2_rate",
        video_selection=dict(split="development", eval_seed=1000, game=0, seeds=[0, 1, 2], arms=["control", "popart"]))


def seed_config(plan, seed):
    if seed not in (0, 1, 2):
        raise ValueError("Only the three fixed training seeds are permitted.")
    return dict(plan["configs"][str(seed)])


def prepare(runtime_dir, experiment_dir):
    runtime, output = local_path(runtime_dir), local_path(experiment_dir)
    with exclusive_lock(runtime / "experiment.lock"):
        plan = build_plan(runtime)
        output.mkdir(parents=True, exist_ok=False)
        (output / "seeds").mkdir()
        for name in plan["source_sha256"]:
            target = output / "sources" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(target, (ROOT / name).read_bytes())
        for name in plan["runtime_sha256"]:
            target = output / "provenance" / name
            target.parent.mkdir(exist_ok=True)
            atomic_write(target, (runtime / name).read_bytes())
        write_json(output / "plan.json", plan)
        write_json(output / "status.json", dict(phase="prepared", created_utc=now(), current_seed=None))
    return plan


def load_plan(runtime_dir, experiment_dir):
    output = local_path(experiment_dir)
    plan = read_json(output / "plan.json")
    if build_plan(runtime_dir) != plan:
        raise ValueError("Pinned source, config or input changed; continuation is refused.")
    for name, sha in plan["source_sha256"].items():
        if digest(output / "sources" / name) != sha:
            raise ValueError(f"An immutable source copy changed: {name}")
    for name, sha in plan["runtime_sha256"].items():
        if digest(output / "provenance" / name) != sha:
            raise ValueError(f"An immutable protocol copy changed: {name}")
    return plan


def prepare_private_modules():
    from .popart_core import isolated_modules
    core, runner = isolated_modules()
    runner.save_evaluation = save_evaluation
    return core, runner


def validate_state(state, cfg, updates):
    """Host-only validation of every committed critical parameter and Adam leaf."""
    import numpy as np
    def finite(value):
        if isinstance(value, dict):
            return all(finite(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return all(finite(v) for v in value)
        return bool(np.isfinite(np.asarray(value)).all())
    if not finite(state):
        raise ValueError("Non-finite parameter, Adam or normalization state.")
    sigma = float(state["popart_sigma"])
    scalars = ("popart_mu", "popart_nu", "popart_sigma", "popart_updates")
    if (any(np.asarray(state[name]).shape != () for name in scalars)
            or np.asarray(state["popart_updates"]).dtype.kind not in "iu"
            or float(state["popart_nu"]) < 0
            or int(state["step"]) != updates * cfg["UPDATE_EPOCHS"] * cfg["NUM_MINIBATCHES"]
            or int(state["popart_updates"]) != updates
            or not float(np.float32(cfg["POPART_STD_MIN"])) <= sigma <= float(np.float32(cfg["POPART_STD_MAX"]))):
        raise ValueError("Invalid PopArt count, sigma or optimizer progress.")


def read_checkpoint(path, cfg, updates):
    from flax import serialization
    payload = serialization.msgpack_restore(Path(path).read_bytes())
    if payload["config"] != cfg or payload["updates"] != updates:
        raise ValueError("Checkpoint config or update mismatch.")
    validate_state(payload["runner"]["0"], cfg, updates)
    return payload


def save_evaluation(path, raw_params, config, updates, seconds):
    """Native callback: parameters ALREADY have an original-unit value head.

    This intentionally accepts a disposable/preflight path outside the cohort.
    Full production cohorts enforce their fixed protocol in train/holdout instead.
    """
    import jax
    import numpy as np
    from ppo import checkpointed_ppo, level_progress_diagnostic as levels
    result = jax.block_until_ready(levels.evaluate_levels(raw_params, seed=config["EVAL_SEED"],
        episodes=config["EVAL_EPISODES"], max_steps=config["EVAL_MAX_PASOS"], greedy=True))
    data = {k: np.asarray(v) for k, v in result["metrics"].items()}
    progress = dict(actualizaciones=updates,
        pasos_entorno=updates * config["NUM_ENVS"] * config["NUM_STEPS"],
        segundos_entrenamiento_acum=seconds, **checkpointed_ppo.summarize_evaluation(data),
        partidas_nivel_3=int((data["nivel"] >= 3).sum()))
    l2, _ = levels.level2_summary(result["final_states"], result["entries"], result["exposure"])
    entries = {key: np.asarray(value) for key, value in result["entries"].items()}
    l3 = dict(per_game=[dict(game=i, entered=bool(entries["step"][i, 1] >= 0),
        entry_step=int(entries["step"][i, 1]) if entries["step"][i, 1] >= 0 else None,
        entry_lives=int(entries["lives"][i, 1]) if entries["step"][i, 1] >= 0 else None)
        for i in range(config["EVAL_EPISODES"])])
    diag = dict(level2=l2, level3=l3, evaluation_seed=config["EVAL_SEED"],
        normal_start_level=1, normal_start_lives=3, greedy=True, raw_parameter_callback=True)
    checkpoint = Path(path).parent.parent / "checkpoints" / f"checkpoint_{updates:06d}.msgpack"
    if checkpoint.exists() and config.get("POPART_ENABLED"):
        payload = read_checkpoint(checkpoint, config, updates)
        state = payload["runner"]["0"]
        diag["normalization"] = {name: float(state[name]) if name != "popart_updates" else int(state[name])
            for name in ("popart_mu", "popart_nu", "popart_sigma", "popart_updates")}
        diag["checkpoint_sha256"] = digest(checkpoint)
    document = dict(progreso=progress, partidas={k: v.tolist() for k, v in data.items()}, popart_diagnostic=diag)
    validate_evaluation(document, config, updates)
    write_json(Path(path), document)
    return progress


def completed_seed(output, plan, seed):
    folder = Path(output) / "seeds" / f"seed{seed}"
    cfg = seed_config(plan, seed)
    receipt = read_json(folder / "complete.json")
    if (read_json(folder / "config.json") != cfg or receipt["actual_interactions"] != STEPS
            or receipt["updates"] != UPDATES or receipt["optimizer_steps"] != UPDATES * 16
            or receipt["fresh_initialization"] is not True
            or receipt["plan_sha256"] != digest(Path(output) / "plan.json")
            or receipt["model_sha256"] != digest(folder / "params.msgpack")):
        raise ValueError("Completed seed identity or budget changed.")
    for prefix, names in (("checkpoints", receipt["checkpoint_sha256"]), ("evaluations", receipt["evaluation_sha256"])):
        expected = {f"{'checkpoint' if prefix == 'checkpoints' else 'eval'}_{u:06d}.{'msgpack' if prefix == 'checkpoints' else 'json'}"
                    for u in range(INTERVAL, UPDATES + 1, INTERVAL)}
        if set(names) != expected:
            raise ValueError("Completed seed does not contain exactly20 checkpoint/evaluation identities.")
        for name, sha in names.items():
            if digest(folder / prefix / name) != sha:
                raise ValueError("A completed checkpoint/evaluation changed.")
    return receipt


def train(runtime_dir, experiment_dir, seed, resume=False):
    runtime, output = local_path(runtime_dir), local_path(experiment_dir)
    with exclusive_lock(runtime / "experiment.lock"):
        plan = load_plan(runtime, output)
        cfg = seed_config(plan, seed)
        folder = output / "seeds" / f"seed{seed}"
        if (folder / "complete.json").exists():
            raise ValueError("This seed is completed; repeating its budget is refused.")
        if any(not (output / "seeds" / f"seed{i}" / "complete.json").exists() for i in range(seed)):
            raise ValueError("Training order must be0 then1 then2.")
        for previous in range(seed):
            completed_seed(output, plan, previous)
        if folder.exists() and not resume:
            raise ValueError("Existing run requires explicit --resume; no automatic retry.")
        if resume and not (folder / "config.json").exists():
            raise ValueError("--resume requires an existing full-state run.")
        write_json(output / "status.json", dict(phase="training", current_seed=seed, utc=now()), replace=True)
        _, runner = prepare_private_modules()
        try:
            if resume:
                saved = sorted((folder / "checkpoints").glob("checkpoint_*.msgpack"))
                for index, cp in enumerate(saved, 1):
                    read_checkpoint(cp, cfg, index * INTERVAL)
            runner.run_experiment(folder, cfg, resume=resume, updates_per_checkpoint=INTERVAL)
            checkpoints, evaluations = {}, {}
            for updates in range(INTERVAL, UPDATES + 1, INTERVAL):
                cp = folder / "checkpoints" / f"checkpoint_{updates:06d}.msgpack"
                read_checkpoint(cp, cfg, updates)
                checkpoints[cp.name] = digest(cp)
                ev = folder / "evaluations" / f"eval_{updates:06d}.json"
                validate_evaluation(read_json(ev), cfg, updates)
                evaluations[ev.name] = digest(ev)
            from .popart_core import raw_params_from_checkpoint
            from flax import serialization
            raw, stats = raw_params_from_checkpoint(cp)
            if serialization.to_bytes(raw) != (folder / "params.msgpack").read_bytes():
                raise ValueError("Final inference head is not the committed raw-head conversion.")
            receipt = dict(seed=seed, actual_interactions=STEPS, updates=UPDATES, optimizer_steps=UPDATES * 16,
                checkpoint_count=20, evaluation_count=20, fresh_initialization=True,
                model_sha256=digest(folder / "params.msgpack"), checkpoint_sha256=checkpoints,
                evaluation_sha256=evaluations, final_evaluation_sha256=evaluations[ev.name],
                normalization=stats, raw_conversion_checkpoint_sha256=checkpoints[cp.name],
                raw_conversion_adapter_sha256=ADAPTER_SHA, plan_sha256=digest(output / "plan.json"))
            write_json(folder / "complete.json", receipt)
            write_json(output / "status.json", dict(phase="trained", current_seed=None, last_seed=seed, utc=now()), replace=True)
        except BaseException as exc:
            write_json(output / "status.json", dict(phase="training_failed", current_seed=seed,
                error=f"{type(exc).__name__}: {exc}", utc=now()), replace=True)
            raise
    return receipt


def model_identities(output, plan):
    result = {}
    for seed in range(3):
        completed_seed(output, plan, seed)
        for arm, folder in (("control", Path(plan["controls"][str(seed)])),
                            ("popart", Path(output) / "seeds" / f"seed{seed}")):
            result[f"{arm}_seed{seed}"] = dict(arm=arm, seed=seed, folder=str(folder),
                model_sha256=digest(folder / "params.msgpack"), config_sha256=digest(folder / "config.json"),
                development_evaluation_sha256=digest(folder / "evaluations/eval_019520.json"))
    return result


def holdout_guard(runtime, output, plan):
    if not (Path(runtime) / "supervisor.json").exists():
        raise ValueError("Heldout requires a supervising process and all workers exited.")
    supervisor = read_json(Path(runtime) / "supervisor.json")
    if (supervisor.get("phase") != "holdout" or supervisor.get("worker_alive") is not False
            or supervisor.get("training_returncodes") != {str(i): 0 for i in range(3)}):
        raise ValueError("Heldout requires all training workers exited with code0 and no live worker.")
    identities = model_identities(output, plan)
    receipt = Path(output) / "training_complete.json"
    if not receipt.exists() or read_json(receipt).get("models") != identities:
        raise ValueError("All three complete training budgets must be exported before heldout.")
    return identities


def holdout(runtime_dir, experiment_dir):
    runtime, output = local_path(runtime_dir), local_path(experiment_dir)
    with exclusive_lock(runtime / "experiment.lock"):
        plan = load_plan(runtime, output)
        identities = holdout_guard(runtime, output, plan)
        folder = output / "holdout"
        if (folder / "complete.json").exists():
            receipt = read_json(folder / "complete.json")
            if (receipt["models"] != identities or receipt["plan_sha256"] != digest(output / "plan.json")
                    or receipt.get("seed") != HOLDOUT or receipt.get("episodes") != 64
                    or receipt.get("started_sha256") != digest(folder / "started.json")
                    or set(receipt["evaluation_sha256"]) != {name + ".json" for name in identities}):
                raise ValueError("Completed heldout identities changed.")
            for name, sha in receipt["evaluation_sha256"].items():
                if digest(folder / name) != sha:
                    raise ValueError("A heldout result changed.")
            return receipt
        folder.mkdir(exist_ok=True)
        # An interrupted test is not permission to generate any test outcomes twice.
        write_json(folder / "started.json", dict(models=identities, seed=HOLDOUT,
            episodes=64, max_steps=10000, plan_sha256=digest(output / "plan.json"), utc=now()))
        from ppo.frozen_policy_diagnostic import load_params
        hashes = {}
        for name, identity in identities.items():
            cfg = dict(read_json(Path(identity["folder"]) / "config.json"), EVAL_SEED=HOLDOUT)
            path = folder / f"{name}.json"
            save_evaluation(path, load_params(Path(identity["folder"])), cfg, UPDATES, 0.)
            hashes[path.name] = digest(path)
        receipt = dict(passed=True, seed=HOLDOUT, episodes=64, models=identities,
            plan_sha256=digest(output / "plan.json"), started_sha256=digest(folder / "started.json"),
            evaluation_sha256=hashes, utc=now())
        write_json(folder / "complete.json", receipt)
        return receipt


def aggregate(rows):
    """Equal-weight training models; games are never treated as training replicas."""
    keys = ("level2_rate", "level3_rate", "puntaje_medio")
    return {key: dict(mean=statistics.mean(r[key] for r in rows) if rows else None,
        sample_sd=statistics.stdev(r[key] for r in rows) if len(rows) >= 2 else None,
        training_models=len(rows)) for key in keys}


def export(runtime_dir, experiment_dir):
    """CPU-only derived reports. Incomplete arms stay None, never zero."""
    runtime, output = local_path(runtime_dir), local_path(experiment_dir)
    with exclusive_lock(runtime / "experiment.lock"):
        plan = load_plan(runtime, output)
        reports = output / "reports"
        reports.mkdir(exist_ok=True)
        curves, finals, available, games = [], [], [], []
        for seed in range(3):
            cfg = seed_config(plan, seed)
            new = output / "seeds" / f"seed{seed}"
            complete = (new / "complete.json").exists()
            if complete:
                completed_seed(output, plan, seed)
                available.append(seed)
            for arm, folder in (("control", Path(plan["controls"][str(seed)])), ("popart", new)):
                for updates in range(INTERVAL, UPDATES + 1, INTERVAL):
                    path = folder / "evaluations" / f"eval_{updates:06d}.json"
                    if not path.exists():
                        continue
                    doc = read_json(path)
                    row = validate_evaluation(doc, cfg, updates)
                    curves.append(dict(arm=arm, training_seed=seed, updates=updates,
                        environment_steps=updates * 1024, level2_rate=row["level2_rate"],
                        level3_rate=row["level3_rate"], raw_score_mean=row["puntaje_medio"],
                        cuts=sum(sum(doc["partidas"][k]) for k in RAW_FIELDS[-3:]),
                        level2_entry_lives=entry_histogram(doc, 2), level3_entry_lives=entry_histogram(doc, 3)))
                    for game in range(64):
                        games.append(dict(arm=arm, training_seed=seed, updates=updates, game=game,
                            **{k: values[game] for k, values in doc["partidas"].items()}))
                    if updates == UPDATES and (arm == "control" or complete):
                        finals.append(dict(arm=arm, training_seed=seed, **row,
                            entry_lives_level2=entry_histogram(doc, 2), entry_lives_level3=entry_histogram(doc, 3)))
            if complete:
                from ppo.batch_experiment import diagnostic_rows
                rows = diagnostic_rows(new, cfg)
                for row in rows:
                    row.update(normalized_value_loss=row["perdida_valor"],
                        weighted_value_loss=.5 * row["perdida_valor"], weighted_entropy=-.01 * row["entropia"],
                        total_normalized_loss=row["perdida_actor"] + .5 * row["perdida_valor"] - .01 * row["entropia"])
                csv_write(reports / f"training_seed{seed}.csv", rows)
                control_diagnostics = reports / f"control_training_seed{seed}.csv"
                if not control_diagnostics.exists():
                    control_cfg = read_json(Path(plan["controls"][str(seed)]) / "config.json")
                    old_rows = diagnostic_rows(Path(plan["controls"][str(seed)]), control_cfg)
                    for row in old_rows:
                        row.update(raw_value_loss=row["perdida_valor"], weighted_value_loss=.5 * row["perdida_valor"],
                            weighted_entropy=-.01 * row["entropia"], total_raw_loss=row["perdida_actor"]
                            + .5 * row["perdida_valor"] - .01 * row["entropia"])
                    csv_write(control_diagnostics, old_rows)
        csv_write(reports / "development_curves.csv", curves)
        csv_write(reports / "development_games.csv", games)
        dev = dict(split="development", evaluation_seed=1000, episodes_per_model=64,
            completed_training_seeds=available, partial=len(available) != 3, per_model=finals,
            matched_aggregate={arm: aggregate([r for r in finals if r["arm"] == arm and r["training_seed"] in available])
                               for arm in ("control", "popart")},
            pending={str(i): None for i in range(3) if i not in available}, replication_unit="training_seed",
            interpretation="Descriptive paired3-model comparison; no formal superiority or noninferiority test.")
        if len(available) == 3:
            control = dev["matched_aggregate"]["control"]
            new = dev["matched_aggregate"]["popart"]
            dev["descriptive_direction"] = dict(primary_L3_increased=new["level3_rate"]["mean"] > control["level3_rate"]["mean"],
                macro_L2_not_lower=new["level2_rate"]["mean"] >= control["level2_rate"]["mean"])
        write_json(reports / "development.json", dev, replace=True)
        if len(available) == 3:
            identities = model_identities(output, plan)
            training = dict(passed=True, all_three_seeds_fresh=True, models=identities,
                actual_interactions_per_model=STEPS, updates_per_model=UPDATES, checkpoints_per_model=20,
                plan_sha256=digest(output / "plan.json"))
            path = output / "training_complete.json"
            if path.exists() and read_json(path) != training:
                raise ValueError("Training completion identities changed.")
            if not path.exists():
                write_json(path, training)
        if (output / "holdout/complete.json").exists():
            held = read_json(output / "holdout/complete.json")
            if held["models"] != model_identities(output, plan):
                raise ValueError("Heldout model identities changed before export.")
            rows, held_games = [], []
            for name, sha in held["evaluation_sha256"].items():
                path = output / "holdout" / name
                if digest(path) != sha:
                    raise ValueError("Heldout result changed.")
                identity = held["models"][path.stem]
                doc = read_json(path)
                rows.append(dict(arm=identity["arm"], training_seed=identity["seed"],
                    **validate_evaluation(doc, seed_config(plan, identity["seed"]), UPDATES),
                    entry_lives_level2=entry_histogram(doc, 2), entry_lives_level3=entry_histogram(doc, 3)))
                held_games.extend(dict(arm=identity["arm"], training_seed=identity["seed"], game=i,
                    **{k: values[i] for k, values in doc["partidas"].items()}) for i in range(64))
            csv_write(reports / "heldout_games.csv", held_games)
            aggregate_rows = {arm: aggregate([r for r in rows if r["arm"] == arm]) for arm in ("control", "popart")}
            paired = {key: [next(r[key] for r in rows if r["arm"] == "popart" and r["training_seed"] == seed)
                           - next(r[key] for r in rows if r["arm"] == "control" and r["training_seed"] == seed)
                           for seed in range(3)] for key in ("level3_rate", "level2_rate", "puntaje_medio")}
            write_json(reports / "heldout.json", dict(split="heldout", evaluation_seed=HOLDOUT,
                episodes_per_model=64, per_model=rows, replication_unit="training_seed",
                aggregate=aggregate_rows, paired_popart_minus_control={key: dict(values=value,
                    mean=statistics.mean(value), sample_sd=statistics.stdev(value)) for key, value in paired.items()},
                descriptive_direction=dict(primary_L3_increased=statistics.mean(paired["level3_rate"]) > 0,
                    macro_L2_not_lower=statistics.mean(paired["level2_rate"]) >= 0),
                interpretation="Descriptive3-training-seed evidence; no formal superiority/noninferiority claim."), replace=True)
            complete = dict(passed=True, all_three_seeds_fresh=True, training_seeds=[0, 1, 2],
                actual_interactions_per_model=STEPS, updates_per_model=UPDATES, checkpoints_per_model=20,
                models=held["models"], heldout_seed=HOLDOUT, heldout_complete_sha256=digest(output / "holdout/complete.json"),
                training_complete_sha256=digest(output / "training_complete.json"), plan_sha256=digest(output / "plan.json"))
            if not (output / "complete.json").exists():
                write_json(output / "complete.json", complete)
            elif read_json(output / "complete.json") != complete:
                raise ValueError("Completion receipt changed.")
        write_json(output / "status.json", dict(phase="completed" if (output / "complete.json").exists()
            else "development_complete" if len(available) == 3 else "partial", completed_seeds=available, utc=now()), replace=True)
    return dev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("prepare", "train", "export", "holdout"), required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), help="Required only for train, ordered0,1,2.")
    parser.add_argument("--resume", action="store_true", help="Explicit full-state train recovery only; never retries heldout.")
    args = parser.parse_args()
    if (args.phase == "train") != (args.seed is not None) or (args.resume and args.phase != "train"):
        parser.error("--seed is train-only and required there; --resume is train-only.")
    try:
        if args.phase == "train":
            train(args.runtime_dir, args.experiment_dir, args.seed, args.resume)
        else:
            globals()[args.phase](args.runtime_dir, args.experiment_dir)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted; preserve full checkpoints and use explicit train --resume only.\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
