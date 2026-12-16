"""Búsqueda PPO acotada: python -m ppo.search_ppo --search-dir RUTA [--resume].

Cada ensayo se ejecuta en un proceso nuevo. El plan y las fuentes son inmutables;
status.json es un informe derivado. El criterio observado no garantiza generalización.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import jax
import numpy as np
from flax import serialization

from . import checkpointed_ppo as checkpointed
from . import ppo_pacman as ppo


GRID = ((0.999, 0.01), (0.99, 0.01), (0.99, 0.05), (0.999, 0.05))
SEARCH_CONFIG = dict(ppo.CONFIG_BASE, TOTAL_TIMESTEPS=10_000_000,
                     REWARD_SCALE=0.1, DEATH_PENALTY=0.0, GHOST_REWARD_SCALE=1.0,
                     SEED=0, EVAL_SEED=1000)
UPDATES_PER_CHECKPOINT = 122
HOLDOUT_SEED = 2000
REQUIRED_COMPLETIONS = 52


@contextmanager
def exclusive_lock(path):
    """El SO libera el bloqueo al salir, incluso si un proceso es terminado."""
    with path.open("a+b") as file:
        if sys.platform == "win32":
            import msvcrt
            file.write(b"0")
            file.flush()
            file.seek(0)
            acquire = lambda: msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(file, fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as exc:
            raise ValueError(f"Ya hay un proceso activo para {path.name}; no se duplicará el trabajo.") from exc
        try:
            yield
        finally:
            file.seek(0)
            release()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_plan():
    trials = []
    for index, (gamma, entropy) in enumerate(GRID):
        config, _, _ = checkpointed.prepare_runner(
            dict(SEARCH_CONFIG, GAMMA=gamma, ENT_COEF=entropy), UPDATES_PER_CHECKPOINT)
        trials.append({"id": f"screen_{index + 1:02d}", "config": config})
    sources = dict(trials[0]["config"]["SOURCE_SHA256"])
    sources["agentes/ppo/search_ppo.py"] = digest(Path(__file__))
    return {"version": 1, "screening": trials, "source_sha256": sources,
            "holdout_seed": HOLDOUT_SEED, "confirmation_seeds": [1, 2],
            "required_completions": REQUIRED_COMPLETIONS,
            "selection": ["partidas_nivel_2", "tablero_completado_pct", "puntaje_medio"],
            "selection_checkpoint": "final", "max_training_runs": 6,
            "criterion": "Criterio operativo observado (preliminar), no garantía de generalización."}


def load_plan(search_dir):
    plan = read_json(search_dir / "plan.json")
    if plan != build_plan():
        raise ValueError("El plan, la configuración o el código cambiaron; no se puede reanudar.")
    for name, expected in plan["source_sha256"].items():
        if digest(search_dir / "sources" / name) != expected:
            raise ValueError("Una copia de las fuentes no coincide con el plan.")
    return plan


def trial_for(plan, trial_id, selected=None):
    for trial in plan["screening"]:
        if trial["id"] == trial_id:
            return trial
    if selected is not None:
        for seed in plan["confirmation_seeds"]:
            if trial_id == f"confirm_seed{seed}":
                return {"id": trial_id, "config": dict(selected["config"], SEED=seed)}
    raise ValueError("El ensayo no pertenece al plan declarado.")


def evaluation_path(trial_dir, config):
    return trial_dir / "evaluations" / f"eval_{config['NUM_UPDATES']:06d}.json"


def validate_summary(summary, config):
    if (summary["actualizaciones"] != config["NUM_UPDATES"]
            or summary["partidas_evaluadas"] != config["EVAL_EPISODES"]
            or summary["pasos_entorno"] != config["ACTUAL_TIMESTEPS"]):
        raise ValueError("Los resultados no corresponden al presupuesto o denominador del ensayo.")


def completed_trial(search_dir, trial):
    folder = search_dir / "trials" / trial["id"]
    receipt = folder / "complete.json"
    if not receipt.exists():
        return None
    result = read_json(receipt)
    if (read_json(folder / "config.json") != trial["config"]
            or digest(folder / "params.msgpack") != result["model_sha256"]
            or digest(evaluation_path(folder, trial["config"])) != result["evaluation_sha256"]):
        raise ValueError("Un ensayo completado no coincide con su configuración o sus resultados.")
    if read_json(evaluation_path(folder, trial["config"]))["progreso"] != result["tuning"]:
        raise ValueError("El resumen del ensayo no coincide con su evaluación final.")
    validate_summary(result["tuning"], trial["config"])
    return result


def select_trial(plan, results):
    # max conserva el orden declarado si todos los indicadores empatan.
    return max(plan["screening"], key=lambda t: tuple(
        results[t["id"]]["tuning"][key] for key in plan["selection"]))


def read_holdout(search_dir, trial, result, plan):
    path = search_dir / "trials" / trial["id"] / "holdout.json"
    if not path.exists():
        return None
    data = read_json(path)
    if data["eval_seed"] != plan["holdout_seed"] or data["model_sha256"] != result["model_sha256"]:
        raise ValueError("El holdout no corresponde al modelo o a la semilla declarados.")
    validate_summary(data["progreso"], trial["config"])
    return data["progreso"]


def launch_worker(search_dir, trial_id, phase):
    # El proceso padre nunca inicializa JAX: no retiene modelos ni buffers de GPU.
    command = "import sys; from ppo.search_ppo import run_worker; run_worker(*sys.argv[1:])"
    subprocess.run([sys.executable, "-c", command, str(search_dir), trial_id, phase],
                   cwd=ppo.RAIZ, check=True)


def run_worker(search_dir, trial_id, phase):
    search_dir = Path(search_dir).resolve()
    if trial_id not in {"screen_01", "screen_02", "screen_03", "screen_04", "confirm_seed1", "confirm_seed2"}:
        raise ValueError("El ensayo no pertenece al plan declarado.")
    with exclusive_lock(search_dir / f".{trial_id}.lock"):
        _run_worker(search_dir, trial_id, phase)


def _run_worker(search_dir, trial_id, phase):
    plan = load_plan(search_dir)
    selected_id = read_json(search_dir / "status.json").get("selected_trial")
    selected = trial_for(plan, selected_id) if selected_id else None
    trial = trial_for(plan, trial_id, selected)
    if trial_id.startswith("confirm_"):
        selected_result = completed_trial(search_dir, selected)
        selected_holdout = read_holdout(search_dir, selected, selected_result, plan) if selected_result else None
        if (selected_result is None or selected_result["tuning"]["partidas_nivel_2"] < plan["required_completions"]
                or selected_holdout is None or selected_holdout["partidas_nivel_2"] < plan["required_completions"]):
            raise ValueError("Las confirmaciones requieren que el modelo seleccionado pase tuning y holdout.")
    folder, config = search_dir / "trials" / trial_id, trial["config"]
    if phase == "train":
        if completed_trial(search_dir, trial) is not None:
            return
        checkpointed.run_experiment(folder, config, resume=folder.exists(),
                                    updates_per_checkpoint=config["UPDATES_PER_CHECKPOINT"])
        evaluation = evaluation_path(folder, config)
        summary = read_json(evaluation)["progreso"]
        validate_summary(summary, config)
        checkpointed.atomic_write(folder / "complete.json", checkpointed.json_bytes({
            "model_sha256": digest(folder / "params.msgpack"),
            "evaluation_sha256": digest(evaluation), "tuning": summary}))
    elif phase == "holdout":
        result = completed_trial(search_dir, trial)
        if result is None:
            raise ValueError("No se puede evaluar un modelo incompleto.")
        if (trial_id.startswith("screen_") and (selected_id != trial_id
                or result["tuning"]["partidas_nivel_2"] < plan["required_completions"])):
            raise ValueError("El holdout se reserva para el modelo seleccionado que supere tuning.")
        if read_holdout(search_dir, trial, result, plan) is not None:
            return
        state = ppo.env.reset(jax.random.PRNGKey(0))
        template = ppo.ActorCritic(ppo.NUM_ACCIONES).init(
            jax.random.PRNGKey(0), ppo.env.observe(state), ppo.env.legal_actions(state))
        params = serialization.from_bytes(template, (folder / "params.msgpack").read_bytes())
        data = ppo.evaluar_detallado(params, jax.random.PRNGKey(plan["holdout_seed"]),
                                    config["EVAL_EPISODES"], greedy=True, max_pasos=config["EVAL_MAX_PASOS"])
        data = {key: np.asarray(value) for key, value in data.items()}
        summary = dict(result["tuning"], **checkpointed.summarize_evaluation(data))
        checkpointed.atomic_write(folder / "holdout.json", checkpointed.json_bytes({
            "eval_seed": plan["holdout_seed"], "model_sha256": result["model_sha256"],
            "progreso": summary, "partidas": {k: v.tolist() for k, v in data.items()}}))
    else:
        raise ValueError("Fase de ensayo no válida.")


def run_search(search_dir, *, resume=False):
    search_dir = Path(search_dir).resolve()
    if not resume:
        search_dir.mkdir(parents=True, exist_ok=False)
    with exclusive_lock(search_dir / ".search.lock"):
        return _run_search(search_dir, resume=resume)


def _run_search(search_dir, *, resume):
    if resume:
        plan = load_plan(search_dir)
    else:
        plan = build_plan()
        (search_dir / "trials").mkdir()
        for name, expected in plan["source_sha256"].items():
            target = search_dir / "sources" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            data = (Path(ppo.RAIZ) / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("Las fuentes cambiaron mientras se creaba el plan.")
            checkpointed.atomic_write(target, data)
        checkpointed.atomic_write(search_dir / "plan.json", checkpointed.json_bytes(plan))

    results = {}
    status = {"phase": "screening", "criterion": plan["criterion"], "required_completions": plan["required_completions"],
              "selected_trial": None, "trials": {}, "observed_operational_criterion_met": False, "reason": None}

    def save_status():
        checkpointed.atomic_write(search_dir / "status.json", checkpointed.json_bytes(status), replace=True)

    def train(trial):
        trial_id = trial["id"]
        result = completed_trial(search_dir, trial)
        if result is None:
            status["trials"][trial_id] = {"state": "training", "seed": trial["config"]["SEED"],
                                          "progress": f"trials/{trial_id}/progress.csv"}
            save_status()
            launch_worker(search_dir, trial_id, "train")
            result = completed_trial(search_dir, trial)
            if result is None:
                raise ValueError("El proceso terminó sin completar el ensayo.")
        status["trials"][trial_id] = dict(result, state="completed", seed=trial["config"]["SEED"])
        status["trials"][trial_id].update(gamma=trial["config"]["GAMMA"], entropy=trial["config"]["ENT_COEF"])
        results[trial_id] = result
        save_status()
        return result

    def holdout(trial, result):
        summary = read_holdout(search_dir, trial, result, plan)
        if summary is None:
            launch_worker(search_dir, trial["id"], "holdout")
            summary = read_holdout(search_dir, trial, result, plan)
            if summary is None:
                raise ValueError("El proceso terminó sin guardar el holdout.")
        status["trials"][trial["id"]]["holdout"] = summary
        save_status()
        return summary

    try:
        for trial in plan["screening"]:
            train(trial)
        selected = select_trial(plan, results)
        status["selected_trial"] = selected["id"]
        if results[selected["id"]]["tuning"]["partidas_nivel_2"] < plan["required_completions"]:
            status["phase"] = "criterion_not_met"
            status["reason"] = "selected_tuning_below_threshold_holdout_untouched"
            save_status()
            return status
        status["phase"] = "selected_holdout"
        save_status()
        if holdout(selected, results[selected["id"]])["partidas_nivel_2"] < plan["required_completions"]:
            status["phase"] = "criterion_not_met"
            status["reason"] = "selected_holdout_below_threshold"
            save_status()
            return status
        status["phase"] = "confirmation"
        save_status()
        confirmations = []
        for seed in plan["confirmation_seeds"]:
            trial = trial_for(plan, f"confirm_seed{seed}", selected)
            confirmations.append(holdout(trial, train(trial))["partidas_nivel_2"] >= plan["required_completions"])
        status["observed_operational_criterion_met"] = all(confirmations)
        status["phase"] = "completed" if all(confirmations) else "criterion_not_met"
        status["reason"] = "all_three_holdouts_passed" if all(confirmations) else "confirmation_holdout_below_threshold"
        save_status()
        return status
    except BaseException:
        status["phase"] = "interrupted"
        save_status()
        raise


def main():
    parser = argparse.ArgumentParser(description="Búsqueda PPO declarada de cuatro ensayos y hasta dos confirmaciones.")
    parser.add_argument("--search-dir", required=True, type=Path, help="Ruta nueva para el plan y los resultados.")
    parser.add_argument("--resume", action="store_true", help="Reanuda el mismo plan sin repetir ensayos completos.")
    args = parser.parse_args()
    try:
        status = run_search(args.search_dir, resume=args.resume)
        print(f"Estado: {status['phase']}; modelo seleccionado: {status['selected_trial']}.", flush=True)
    except KeyboardInterrupt:
        parser.exit(130, "Búsqueda interrumpida. Repite el comando con --resume.\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
