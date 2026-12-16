"""One fixed training-start curriculum pilot, evaluated only from normal level1 resets.

python -m ppo.curriculum_experiment --experiment-dir NEW_DIRECTORY [--resume]
"""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

from .replicate_ppo import atomic_write, digest, exclusive_lock, read_json, write_json


ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "resultados/ppo/episodic_life_seed1_20261111_beff2529/run"
CONTROL_LEVEL2 = ROOT / "resultados/ppo/level_progress_diagnostic_20261112_45829d0d/seed1/greedy/level2.json"
INTERVAL = 976
ACTUAL_STEPS = 9_994_240
RESET_TAG = 0x43555252
STAGES = ("level1", "level2", "level3plus")
COUNT_KEYS = tuple(f"train_{kind}_{stage}" for kind in ("steps", "deaths", "clears") for stage in STAGES) + (
    "train_starts_level1", "train_starts_level2", "train_natural_entries_level2_lives1",
    "train_natural_entries_level2_lives2", "train_natural_entries_level2_lives3")
NOTE = ("One factor: true training-game starts independently choose level1 or level2 with probability0.5 each. "
        "Observed counts and occupancy need not be50/50. A level2 start never counts as clearing level1. "
        "Nonfinal life loss keeps the board. Reward, episodic-life targets, optimizer and normal level1 evaluation are unchanged. "
        "One fresh seed1 pilot, not evidence of general reliability; no automatic extra budgets or seeds.")


def curriculum_reset(reset, key, probability):
    if not 0. <= probability <= 1.:
        raise ValueError("The level2 start probability must be between0 and1.")
    state = reset(key)
    if probability == 0.:
        return state
    import jax
    import jax.numpy as jnp
    level2 = jax.random.bernoulli(jax.random.fold_in(key, RESET_TAG), probability)
    return state.replace(level=jnp.where(level2, jnp.int32(2), jnp.int32(1)))


def isolated_modules(probability=.5):
    from . import episodic_life_experiment as episodic
    from . import ppo_pacman as base
    core, runner = episodic.isolated_modules(enabled=True)
    if not 0. <= probability <= 1.:
        raise ValueError("The level2 start probability must be between0 and1.")
    if probability == 0.:
        return core, runner
    original_reset = core.env.reset
    core.env = SimpleNamespace(**dict(vars(core.env), reset=lambda key: curriculum_reset(original_reset,key,probability)))
    original_collect, original_aggregate = core.collect_step_metrics, core.aggregate_episode_metrics

    def collect(states, info):
        import jax.numpy as jnp
        records = original_collect(states,info)
        pre_level = states.level - info.level_cleared.astype(jnp.int32)
        for stage,mask in zip(STAGES,(pre_level==1,pre_level==2,pre_level>=3)):
            records[f"train_steps_{stage}"] = mask.sum()
            records[f"train_deaths_{stage}"] = (mask & info.died).sum()
            records[f"train_clears_{stage}"] = (mask & info.level_cleared).sum()
        for level in (1,2):
            records[f"train_starts_level{level}"] = ((states.step==1) & (pre_level==level)).sum()
        natural = info.level_cleared & (pre_level==1)
        for lives in (1,2,3):
            records[f"train_natural_entries_level2_lives{lives}"] = (natural & (states.lives==lives)).sum()
        return records

    def aggregate(records):
        metrics = original_aggregate(records)
        metrics.update({name:records[name].sum() for name in COUNT_KEYS})
        return metrics

    core.collect_step_metrics, core.aggregate_episode_metrics = collect, aggregate
    # The private rollout uses curriculum resets; evaluation must never close over that proxy.
    core.evaluar_detallado = base.evaluar_detallado
    runner.save_evaluation = save_normal_evaluation
    return core,runner


def save_normal_evaluation(path, params, config, updates, seconds):
    import jax
    import numpy as np
    from . import level_progress_diagnostic as diagnostic
    result = jax.device_get(diagnostic.evaluate_levels(params,seed=config["EVAL_SEED"],episodes=config["EVAL_EPISODES"],
        max_steps=config["EVAL_MAX_PASOS"],greedy=True))
    metrics = {name:np.asarray(value) for name,value in result["metrics"].items()}
    level2,_ = diagnostic.level2_summary(result["final_states"],result["entries"],result["exposure"])
    entries = np.asarray(result["entries"]["step"])[:,0] >= 0
    arrival_lives = np.asarray(result["entries"]["lives"])[:,0]
    row = dict(actualizaciones=updates,pasos_entorno=updates*config["NUM_ENVS"]*config["NUM_STEPS"],
        segundos_entrenamiento_acum=seconds,**diagnostic.frozen.checkpointed.summarize_evaluation(metrics),
        level3_games=int((metrics["nivel"]>=3).sum()),level2_entries_with_2plus_lives=int((entries & (arrival_lives>=2)).sum()),
        conditional_level2_coverage_percent=level2["conditional_coverage_mean"])
    write_json(path,dict(progreso=row,partidas={k:v.tolist() for k,v in metrics.items()},
        curriculum_diagnostic=dict(evaluation_start_level=1,level2=level2,
            note="Normal original reset and RNG, never curriculum evaluation; no scalar histories retained at checkpoints.")))
    return row


def build_plan(control_dir=CONTROL):
    from . import episodic_life_experiment as episodic
    control_dir = Path(control_dir).resolve()
    config = read_json(control_dir / "config.json")
    from .replicate_episodic_life import PROTOCOL
    if any(config.get(name)!=value for name,value in PROTOCOL.items()):
        raise ValueError("Control is not the approved episodic-life seed1 protocol.")
    pilot_plan = read_json(control_dir.parent / "plan.json")
    if pilot_plan["config"] != config or config["ADAPTER_SHA256"] != digest(ROOT / "agentes/ppo/episodic_life_experiment.py"):
        raise ValueError("The preserved episodic-life adapter or configuration changed.")
    for name,expected in pilot_plan["source_sha256"].items():
        if digest(ROOT/name)!=expected:
            raise ValueError(f"A pinned control source changed: {name}")
    final = control_dir / "evaluations" / f"eval_{config['NUM_UPDATES']:06d}.json"
    receipt = read_json(control_dir.parent / "complete.json")
    if receipt["model_sha256"] != digest(control_dir/"params.msgpack") or receipt["final_evaluation_sha256"] != digest(final):
        raise ValueError("Control completion receipt changed.")
    level2 = read_json(CONTROL_LEVEL2)
    if level2["entered_games"] != read_json(final)["progreso"]["partidas_nivel_2"]:
        raise ValueError("The preserved baseline entry diagnostic does not match the control.")
    sources = {name:digest(ROOT/name) for name in episodic.SOURCE_FILES + (
        "agentes/ppo/replicate_episodic_life.py","agentes/ppo/frozen_policy_diagnostic.py","agentes/ppo/level_progress_diagnostic.py","agentes/ppo/curriculum_experiment.py")}
    adapted = dict(config,CURRICULUM_LEVEL2_PROBABILITY=.5,CURRICULUM_ADAPTER_SHA256=sources["agentes/ppo/curriculum_experiment.py"])
    paths = (control_dir/"config.json",control_dir/"params.msgpack",final,control_dir.parent/"complete.json",
             control_dir.parent/"plan.json",CONTROL_LEVEL2)
    return dict(version=1,control_dir=str(control_dir),config=adapted,updates_per_checkpoint=INTERVAL,
        source_sha256=sources,input_sha256={str(p.resolve()):digest(p) for p in paths},explanation=NOTE,
        baseline_final_level2_entries_with_2plus_lives=sum(group["entered_games"] for group in level2["by_entry_lives"] if group["entry_lives"]>=2),
        baseline_intermediate_entry_lives="unknown_not_logged",baseline_entry_diagnostic=str(CONTROL_LEVEL2))


def verify_plan(experiment_dir,plan):
    if build_plan(plan["control_dir"]) != plan:
        raise ValueError("Control, protocol or source changed; resume is refused.")
    for name,expected in plan["source_sha256"].items():
        if digest(experiment_dir/"sources"/name)!=expected:
            raise ValueError(f"An immutable source copy changed: {name}")


def export_reports(experiment_dir,plan):
    from . import batch_experiment as batch
    import matplotlib.pyplot as plt
    run = experiment_dir/"run"
    rows = batch.diagnostic_rows(run,plan["config"])
    observed = {name:0 for name in COUNT_KEYS}
    for row in rows:
        if sum(row[f"train_steps_{stage}"] for stage in STAGES) != plan["config"]["NUM_ENVS"]*plan["config"]["NUM_STEPS"]:
            raise ValueError("Actual training exposure does not sum to the rollout interaction count.")
        if sum(row[f"train_deaths_{stage}"] for stage in STAGES) != row["muertes"]:
            raise ValueError("Per-level deaths do not sum to actual life losses.")
        if sum(row[f"train_natural_entries_level2_lives{lives}"] for lives in (1,2,3)) != row["train_clears_level1"]:
            raise ValueError("Natural level2 entries do not match actual level1 clears.")
        for name in COUNT_KEYS:
            observed[name] += int(row[name])
    if rows:
        batch.save_csv(experiment_dir/"diagnostics.csv",rows)
        batch.draw_diagnostics(rows,experiment_dir/"diagnostics.png")
    write_json(experiment_dir/"observed_training_counts.json",dict(counts=observed,
        actual_interactions=sum(observed[f"train_steps_{stage}"] for stage in STAGES),note=NOTE),replace=True)
    control = {r["pasos_entorno"]:r for r in batch.evaluation_rows(Path(plan["control_dir"]))}
    comparison = []
    for row in batch.evaluation_rows(run):
        old = control[row["pasos_entorno"]]
        comparison.append(dict(environment_steps=row["pasos_entorno"],
            control_level2_games=old["partidas_nivel_2"],curriculum_level2_games=row["partidas_nivel_2"],
            control_score_mean=old["puntaje_medio"],curriculum_score_mean=row["puntaje_medio"],
            curriculum_level3_games=row["level3_games"],
            curriculum_level2_entries_with_2plus_lives=row["level2_entries_with_2plus_lives"],
            control_level2_entries_with_2plus_lives=plan["baseline_final_level2_entries_with_2plus_lives"] if row["actualizaciones"]==plan["config"]["NUM_UPDATES"] else None,
            curriculum_conditional_level2_coverage_percent=row["conditional_level2_coverage_percent"]))
    if comparison:
        batch.save_csv(experiment_dir/"comparison.csv",comparison)
        fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for ax,key,title in zip(axes,("level2_games","score_mean"),("Partidas que alcanzan nivel 2 (de64)","Puntaje bruto medio")):
            for method,label in (("control","Control: inicios nivel 1"),("curriculum","Curriculum: mezcla de inicios")):
                ax.plot([r["environment_steps"]/1e6 for r in comparison],[r[f"{method}_{key}"] for r in comparison],"-o",label=label)
            ax.set(title=title,xlabel="Pasos de entrenamiento (millones)")
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        fig.suptitle("Evaluación normal desde nivel 1; una semilla, solo cambia la distribución inicial de entrenamiento")
        fig.savefig(experiment_dir/"comparison.png",dpi=140)
        plt.close(fig)
        write_json(experiment_dir/"comparison.json",dict(partial=len(comparison)!=10,latest=comparison[-1],explanation=NOTE),replace=True)
    return observed


def run_experiment(experiment_dir,*,resume=False,control_dir=CONTROL):
    experiment_dir = Path(experiment_dir).resolve()
    if not resume:
        experiment_dir.mkdir(parents=True,exist_ok=False)
    with exclusive_lock(experiment_dir/"process.lock"):
        if resume:
            plan = read_json(experiment_dir/"plan.json")
            if Path(plan["control_dir"]) != Path(control_dir).resolve():
                raise ValueError("The control path changed.")
            verify_plan(experiment_dir,plan)
        else:
            plan = build_plan(control_dir)
            for name,expected in plan["source_sha256"].items():
                if digest(ROOT/name)!=expected:
                    raise ValueError("Sources changed while creating the plan.")
                target = experiment_dir/"sources"/name
                target.parent.mkdir(parents=True,exist_ok=True)
                atomic_write(target,(ROOT/name).read_bytes())
            write_json(experiment_dir/"plan.json",plan)
        status = dict(phase="training",training_seed=1,last_summary=None,explanation=NOTE)
        write_json(experiment_dir/"status.json",status,replace=True)
        failure = None
        try:
            _,runner = isolated_modules(plan["config"]["CURRICULUM_LEVEL2_PROBABILITY"])
            run = experiment_dir/"run"
            runner.run_experiment(run,plan["config"],resume=run.exists(),updates_per_checkpoint=INTERVAL)
            verify_plan(experiment_dir,plan)
            final = run/"evaluations"/f"eval_{plan['config']['NUM_UPDATES']:06d}.json"
            receipt = dict(model_sha256=digest(run/"params.msgpack"),final_evaluation_sha256=digest(final),
                actual_interactions=ACTUAL_STEPS,training_seed=1,explanation=NOTE)
            complete = experiment_dir/"complete.json"
            if complete.exists():
                if read_json(complete)!=receipt:
                    raise ValueError("The immutable completion receipt changed.")
            else:
                write_json(complete,receipt)
            status.update(phase="completed",last_summary=read_json(final)["progreso"])
            write_json(experiment_dir/"status.json",status,replace=True)
        except BaseException as exc:
            failure = exc
            paths = sorted((experiment_dir/"run/evaluations").glob("eval_*.json"))
            status.update(phase="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",error=f"{type(exc).__name__}: {exc}",
                          last_summary=read_json(paths[-1])["progreso"] if paths else None)
            write_json(experiment_dir/"status.json",status,replace=True)
            raise
        finally:
            try:
                status["observed_training_counts"] = export_reports(experiment_dir,plan)
                verify_plan(experiment_dir,plan)
                write_json(experiment_dir/"status.json",status,replace=True)
            except Exception as exc:
                if failure is None:
                    status.update(phase="failed",error=f"{type(exc).__name__}: {exc}")
                    write_json(experiment_dir/"status.json",status,replace=True)
                    raise
                print(f"REPORT_WARNING: {exc}",file=sys.stderr,flush=True)
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    try:
        run_experiment(args.experiment_dir,resume=args.resume)
    except KeyboardInterrupt:
        parser.exit(130,"Interrupted; repeat the same command with --resume.\n")
    except (OSError,ValueError) as exc:
        parser.exit(2,f"Error: {exc}\n")


if __name__=="__main__":
    main()
