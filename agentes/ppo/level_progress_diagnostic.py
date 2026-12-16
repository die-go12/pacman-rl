"""Frozen per-level exposure and life-return calibration, never training.

python -m ppo.level_progress_diagnostic --output NEW_DIRECTORY
"""
import argparse
import csv
from functools import partial
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import frozen_policy_diagnostic as frozen
from . import ppo_pacman as ppo


ROOT = Path(__file__).resolve().parents[2]
MODELS = {0: ROOT / "resultados/ppo/replicas_episodic_life_20261111_ec00d781/seeds/seed0",
          1: ROOT / "resultados/ppo/episodic_life_seed1_20261111_beff2529/run",
          2: ROOT / "resultados/ppo/replicas_episodic_life_20261111_ec00d781/seeds/seed2"}
PROTOCOL = dict(eval_seed=1000, episodes=64, max_steps=10_000, gamma=.99, reward_scale=.1,
                life_terminal=True, modes=["greedy", "stochastic"])
EXPOSURE_FIELDS = ("exposure_steps", "life_deaths", "pellets_eaten", "power_pills_eaten",
                   "frightened_steps", "ghosts_eaten", "deaths_while_frightened")


@partial(jax.jit, static_argnames=("episodes", "max_steps", "greedy"))
def _evaluate(params, seed, episodes, max_steps, greedy):
    rng, reset_key = jax.random.split(jax.random.PRNGKey(seed))
    states = jax.vmap(ppo.env.reset)(jax.random.split(reset_key, episodes))
    history = {name: jnp.zeros((max_steps, episodes), dtype) for name, dtype in (
        ("raw_reward", jnp.float32), ("value", jnp.float32), ("level", jnp.uint8),
        ("died", jnp.bool_), ("valid", jnp.bool_), ("cut", jnp.bool_))}
    slots = max_steps // ppo.env.TOTAL_PELLETS + 3
    exposure = {name: jnp.zeros((slots, episodes), jnp.int32) for name in EXPOSURE_FIELDS}
    entries = dict(step=jnp.full((episodes, 2), -1, jnp.int32), lives=jnp.full((episodes, 2), -1, jnp.int32))
    entry_states = (states, states)
    death_states = jax.tree.map(lambda x: jnp.broadcast_to(x[:, None], (episodes, 3) + x.shape[1:]), states)
    records = {name: jnp.full((episodes, 3), -1, jnp.int32) for name in (
        "step", "level", "action", "lives_before", "lives_after", "pellets_before", "pellets_after",
        "power_pills_before", "power_pills_after", "frightened_before", "frightened_after")}
    records.update({name: jnp.full((episodes, 3), jnp.nan, jnp.float32)
                    for name in ("raw_reward", "chosen_probability", "entropy", "value")})
    records.update({name: jnp.full((episodes, 3, 2), -1, jnp.int32) for name in ("pre_position", "target_position")})

    def select(state, key):
        pi, value = frozen.NETWORK.apply(params, ppo.env.observe(state), ppo.env.legal_actions(state))
        action = (jnp.argmax(pi.logits) if greedy else pi.sample(seed=key)).astype(jnp.int32)
        return action, pi.probs[action], pi.entropy(), value

    def tick(carry):
        time, states, rng, history, exposure, entries, entry_states, records, death_states = carry
        valid = ~states.terminated
        rng, action_key = jax.random.split(rng)
        action, probability, entropy, value = jax.vmap(select)(states, jax.random.split(action_key, episodes))
        flat = states.pacman[:, 0] * ppo.env.W + states.pacman[:, 1]
        target = jnp.take_along_axis(jnp.asarray(ppo.env.maze.NEIGHBOR_FLAT)[flat], action[:, None], axis=1)[:, 0]
        target = jnp.where(target >= 0, target, flat)
        tile = jnp.take_along_axis(states.pellets.reshape(episodes, -1), target[:, None], axis=1)[:, 0]
        following, info = jax.vmap(ppo.env.step)(states, action)
        power = valid & (tile == 2) & (info.pellets_eaten > 0)
        frightened = valid & ((states.frightened_timer > 0) | power)
        sample = dict(raw_reward=info.reward, value=jnp.where(valid, value, 0.),
                      level=jnp.where(valid, states.level, 0).astype(jnp.uint8),
                      died=info.died & valid, valid=valid, cut=info.truncated & valid)
        history = {name: old.at[time].set(sample[name]) for name, old in history.items()}
        counts = dict(exposure_steps=valid, life_deaths=info.died, pellets_eaten=info.pellets_eaten,
                      power_pills_eaten=power, frightened_steps=frightened, ghosts_eaten=info.ghosts_eaten,
                      deaths_while_frightened=info.died & frightened)
        index = (jnp.minimum(states.level, slots - 1), jnp.arange(episodes))
        exposure = {name: old.at[index].add(counts[name].astype(jnp.int32)) for name, old in exposure.items()}
        snapshots = []
        for column, level in enumerate((2, 3)):
            entered = valid & info.level_cleared & (following.level == level) & (entries["step"][:, column] < 0)
            entries = {name: old.at[:, column].set(jnp.where(entered,
                following.step if name == "step" else following.lives, old[:, column])) for name, old in entries.items()}
            snapshots.append(jax.tree.map(lambda new, old: jnp.where(
                entered.reshape((episodes,) + (1,) * (new.ndim - 1)), new, old), following, entry_states[column]))

        def save_deaths(data):
            records, death_states = data
            event = dict(step=following.step, level=states.level, action=action,
                lives_before=states.lives, lives_after=following.lives, pellets_before=states.pellets_left,
                pellets_after=following.pellets_left, pre_position=states.pacman,
                target_position=jnp.stack((target // ppo.env.W, target % ppo.env.W), axis=-1),
                power_pills_before=jnp.sum(states.pellets == 2, axis=(-2, -1)),
                power_pills_after=jnp.sum(following.pellets == 2, axis=(-2, -1)),
                frightened_before=states.frightened_timer, frightened_after=following.frightened_timer,
                raw_reward=info.reward, chosen_probability=probability, entropy=entropy, value=value)
            mask = info.died[:, None] & (jnp.arange(3)[None, :] == (3 - states.lives)[:, None])
            records = {name: jnp.where(mask.reshape(mask.shape + (1,) * (old.ndim - 2)),
                event[name][:, None].astype(old.dtype), old) for name, old in records.items()}
            death_states = jax.tree.map(lambda new, old: jnp.where(
                mask.reshape(mask.shape + (1,) * (old.ndim - 2)), new[:, None], old), states, death_states)
            return records, death_states

        records, death_states = jax.lax.cond(jnp.any(info.died), save_deaths, lambda data: data, (records, death_states))
        return time + 1, following, rng, history, exposure, entries, tuple(snapshots), records, death_states

    result = jax.lax.while_loop(lambda c: (c[0] < max_steps) & jnp.any(~c[1].terminated), tick,
        (jnp.int32(0), states, rng, history, exposure, entries, entry_states, records, death_states))
    time, final, _, history, exposure, entries, entry_states, records, death_states = result
    return dict(metrics=frozen.final_metrics(final), final_states=final, history=history, exposure=exposure,
                entries=entries, entry_states=entry_states, death_records=records, death_prestates=death_states, ticks=time)


def evaluate_levels(params, seed=1000, episodes=64, max_steps=10_000, greedy=True):
    if not 1 <= max_steps <= 10_000 or episodes <= 0:
        raise ValueError("Use positive episodes and a cap between1 and10000.")
    return _evaluate(params, seed, episodes, max_steps, greedy)


def life_mc_returns(history, gamma=.99, reward_scale=.1):
    """Complete-life Monte Carlo returns only; censor cuts/caps, not level transitions."""
    valid, died, cut = (np.asarray(history[name], bool) for name in ("valid", "died", "cut"))
    reward = np.asarray(history["raw_reward"])
    returns = np.full(reward.shape, np.nan, np.float32)
    included = np.zeros(reward.shape, bool)
    value, complete = np.zeros(reward.shape[1], np.float64), np.zeros(reward.shape[1], bool)
    for time in range(len(reward) - 1, -1, -1):
        terminal = valid[time] & died[time]
        censored = valid[time] & cut[time] & ~terminal
        complete = np.where(valid[time], np.where(terminal, True, np.where(censored, False, complete)), False)
        value = np.where(terminal, reward_scale * reward[time],
                         np.where(valid[time], reward_scale * reward[time] + gamma * value, 0.))
        included[time] = valid[time] & complete
        returns[time] = np.where(included[time], value, np.nan)
    return returns, included


def calibration_rows(history, returns, included, greedy):
    valid, levels, values = (np.asarray(history[name]) for name in ("valid", "level", "value"))
    rows = []
    for level in range(1, max(3, int(levels.max())) + 1):
        selected = included & valid & (levels == level)
        predicted, target = values[selected].astype(float), returns[selected].astype(float)
        row = dict(level=level, included_samples=int(selected.sum()),
            censored_samples=int((valid & ~included & (levels == level)).sum()),
            behavior_label="behavior_mismatch_greedy" if greedy else "on_policy_stochastic", value_is_not_q=True,
            sample_unit="correlated_state_visits_not_independent_training_runs")
        row.update({key: None for key in ("value_mean", "mc_return_mean", "bias", "mae", "rmse", "explained_variance")})
        if len(target):
            error, variance = predicted - target, np.var(target)
            row.update(value_mean=float(predicted.mean()), mc_return_mean=float(target.mean()), bias=float(error.mean()),
                mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                explained_variance=float(1 - np.var(error) / variance) if variance > 0 else None)
        rows.append(row)
    return rows


def level2_summary(final, entries, exposure):
    entered = np.asarray(entries["step"])[:, 0] >= 0
    levels, remaining = np.asarray(final.level), np.asarray(final.pellets_left)
    completed, still = entered & (levels >= 3), entered & (levels == 2)
    coverage = np.where(completed, 100., 100 * (ppo.env.TOTAL_PELLETS - remaining) / ppo.env.TOTAL_PELLETS)
    heatmap = np.sum((np.asarray(final.pellets) > 0) & still[:, None, None], axis=0)
    rows = [dict(game=i, entered=bool(entered[i]), entry_step=int(entries["step"][i,0]) if entered[i] else None,
        entry_lives=int(entries["lives"][i,0]) if entered[i] else None, completed_level2=bool(completed[i]),
        coverage_percent=float(coverage[i]) if entered[i] else None,
        remaining_pellets=int(0 if completed[i] else remaining[i]) if entered[i] else None,
        level2_steps=int(np.asarray(exposure["exposure_steps"])[2,i])) for i in range(len(entered))]
    strata = []
    for lives in (1,2,3):
        group = [row for row in rows if row["entered"] and row["entry_lives"] == lives]
        strata.append(dict(entry_lives=lives, entered_games=len(group), completed_level2_games=sum(r["completed_level2"] for r in group),
            completion_rate=sum(r["completed_level2"] for r in group)/len(group) if group else None,
            coverage_mean=float(np.mean([r["coverage_percent"] for r in group])) if group else None,
            remaining_pellets_mean=float(np.mean([r["remaining_pellets"] for r in group])) if group else None,
            level2_steps_mean=float(np.mean([r["level2_steps"] for r in group])) if group else None))
    return dict(entered_games=int(entered.sum()), completed_level2_games=int(completed.sum()), still_level2_games=int(still.sum()),
        conditional_coverage_mean=float(coverage[entered].mean()) if entered.any() else None,
        heatmap_games=int(still.sum()), per_game=rows, by_entry_lives=strata,
        caveat="Arrival-life strata are descriptive, not causal; level3 grids never enter the level2 heatmap."), heatmap


def exposure_rows(exposure):
    occupied = np.flatnonzero(np.asarray(exposure["exposure_steps"]).sum(axis=1))
    last = max(3, int(occupied[-1]) if len(occupied) else 0)
    return [dict(level=level, games_exposed=int((np.asarray(exposure["exposure_steps"])[level] > 0).sum())
                 if level < len(exposure["exposure_steps"]) else 0,
                 **{name:int(np.asarray(value)[level].sum()) if level < len(value) else 0 for name,value in exposure.items()})
            for level in range(1,last+1)]


def input_manifest():
    manifest = frozen.input_manifest(MODELS)
    manifest["protocol"] = PROTOCOL
    manifest["source_sha256"].update({name:frozen.digest(ROOT / name) for name in
        ("agentes/ppo/episodic_life_experiment.py", "agentes/ppo/level_progress_diagnostic.py")})
    for seed, folder in MODELS.items():
        config = json.loads((folder / "config.json").read_text())
        objective = dict(GAMMA=.99, REWARD_SCALE=.1, DEATH_PENALTY=0., GHOST_REWARD_SCALE=1.)
        if any(config.get(name) != value for name,value in objective.items()):
            raise ValueError("Critic calibration objective changed; on-policy labels would be invalid.")
        if not config.get("EPISODIC_LIFE_TARGETS") or config["ADAPTER_SHA256"] != frozen.digest(ROOT / "agentes/ppo/episodic_life_experiment.py"):
            raise ValueError("The model does not use the pinned life-terminal objective.")
        receipt_path = folder / "complete.json"
        if not receipt_path.exists():
            receipt_path = folder.parent / "complete.json"
        receipt = json.loads(receipt_path.read_text())
        model = manifest["models"][str(seed)]
        if receipt["model_sha256"] != frozen.digest(folder / "params.msgpack") or receipt["final_evaluation_sha256"] != frozen.digest(model["cache"]):
            raise ValueError("A frozen model completion receipt changed.")
        manifest["input_sha256"][str(receipt_path.resolve())] = frozen.digest(receipt_path)
    return manifest


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def save_mode(folder, seed, mode, result, verification):
    folder.mkdir(parents=True, exist_ok=False)
    result = jax.device_get(result)
    final, history = result["final_states"], result["history"]
    metrics = {k:np.asarray(v) for k,v in result["metrics"].items()}
    summary = frozen.checkpointed.summarize_evaluation(metrics)
    frozen.write_json(folder / "evaluation.json", dict(training_seed=seed,mode=mode,eval_seed=1000,
        progreso=summary,partidas={k:v.tolist() for k,v in metrics.items()},greedy_verification=verification))
    returns, included = life_mc_returns(history)
    calibration = calibration_rows(history, returns, included, mode == "greedy")
    level2, heatmap = level2_summary(final,result["entries"],result["exposure"])
    write_csv(folder / "calibration.csv", calibration)
    frozen.write_json(folder / "calibration.json", calibration)
    frozen.write_json(folder / "level2.json", level2)
    write_csv(folder / "level2_by_entry_lives.csv", level2["by_entry_lives"])
    write_csv(folder / "per_level.csv", exposure_rows(result["exposure"]))
    write_csv(folder / "games.csv", [dict(game=i,**{k:v[i].item() for k,v in metrics.items()}) for i in range(len(final.level))])
    write_csv(folder / "entries.csv", [dict(game=game,level=level,entry_step=int(result["entries"]["step"][game,column]),
        lives=int(result["entries"]["lives"][game,column])) for game in range(len(final.level)) for column,level in enumerate((2,3))
        if result["entries"]["step"][game,column] >= 0])
    records, deaths = result["death_records"], []
    for game,life in zip(*np.where(np.asarray(records["step"]) >= 0)):
        row = dict(game=int(game),life_index=int(life+1))
        for name,values in records.items():
            value = np.asarray(values)[game,life]
            row[name] = value.tolist() if value.ndim else value.item()
        deaths.append(row)
    write_csv(folder / "deaths.csv", deaths)
    flat_states = jax.tree.map(lambda x:x.reshape((-1,)+x.shape[2:]),result["death_prestates"])
    valid_deaths = np.asarray(records["step"]).reshape(-1) >= 0
    outcomes = jax.device_get(frozen.fatal_counterfactuals(flat_states,valid_deaths))
    alternatives = []
    for index in np.flatnonzero(valid_deaths):
        game,life = divmod(int(index),3)
        chosen = int(records["action"][game,life])
        if not outcomes["legal"][index,chosen] or not outcomes["died"][index,chosen]:
            raise ValueError("One-step alternatives do not reproduce the observed death.")
        for action in range(4):
            alternatives.append(dict(game=game,life_index=life+1,level=int(records["level"][game,life]),
                action=action,chosen=action==chosen,legal=bool(outcomes["legal"][index,action]),
                died_this_step=bool(outcomes["died"][index,action])))
    write_csv(folder / "counterfactuals.csv", alternatives)
    arrays = {f"history_{k}":np.asarray(v) for k,v in history.items()}
    arrays.update(mc_return=returns,mc_included=included,level2_remaining_heatmap=heatmap)
    for prefix,states in (("final",final),("death_before",result["death_prestates"]),
                          ("entry2",result["entry_states"][0]),("entry3",result["entry_states"][1])):
        arrays.update({f"{prefix}_{name}":np.asarray(getattr(states,name)) for name in states.__dataclass_fields__})
    arrays.update({f"death_{k}":np.asarray(v) for k,v in records.items()})
    arrays.update({f"exposure_{k}":np.asarray(v) for k,v in result["exposure"].items()})
    arrays.update(entry_steps=np.asarray(result["entries"]["step"]),entry_lives=np.asarray(result["entries"]["lives"]))
    np.savez_compressed(folder / "compact.npz",**arrays)
    frozen.write_json(folder / "metadata.json",dict(scalar_history_bytes=sum(np.asarray(v).nbytes for v in history.values()),
        mc_buffer_bytes=returns.nbytes+included.nbytes,compact_arrays_bytes=sum(v.nbytes for v in arrays.values()),
        valid_state_visits=int(np.asarray(history["valid"]).sum()),mc_included_samples=int(included.sum()),
        mc_censored_samples=int((np.asarray(history["valid"]) & ~included).sum()),
        critic_target="V(s): stochastic policy life return, gamma0.99, raw reward times0.1; death terminal, level clear not terminal.",
        calibration_behavior="behavior_mismatch_greedy" if mode=="greedy" else "on_policy_stochastic",
        censoring="Whole unfinished life segments excluded at environment cuts or external cap; never assumed zero.",
        historical_training_exposure="unknown_not_logged_cannot_reconstruct_from_sparse_checkpoints",
        exposure_scope="Frozen evaluation visits only, not fractions of the10M training interactions.",
        frightened_steps_definition="Valid transitions with a positive pre-action timer or a power pellet consumed; not proof all ghosts were frightened.",
        value_is_not_q="Current V(s) does not rank actions; counterfactuals concern one transition only.",
        counterfactual_scope=frozen.COUNTERFACTUAL_NOTE))
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(6,6),layout="constrained")
    image = ax.imshow(heatmap,cmap="magma",vmin=0,vmax=max(level2["heatmap_games"],1))
    label = "voraz" if mode=="greedy" else "estocástica"
    ax.set_title(f"Semilla {seed}, política {label}: nivel 2\nSolo {level2['heatmap_games']} partidas que entraron y no lo completaron")
    ax.set_axis_off()
    fig.colorbar(image,ax=ax,label="Partidas con un punto sin recoger")
    fig.savefig(folder / "level2_remaining.png",dpi=140)
    plt.close(fig)
    return dict(training_seed=seed,mode=mode,**summary,entered_level2=level2["entered_games"],
        completed_level2=level2["completed_level2_games"],conditional_level2_coverage=level2["conditional_coverage_mean"])


def run_diagnostic(output):
    output = Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    manifest = input_manifest()
    frozen.write_json(output / "manifest.json",manifest)
    status = dict(phase="running",current_seed=None,mode=None,completed_evaluations=[])
    rows,verification = [],{}
    try:
        for seed,model in manifest["models"].items():
            params = frozen.load_params(model["folder"])
            for mode in PROTOCOL["modes"]:
                status.update(current_seed=int(seed),mode=mode)
                frozen.write_json(output / "status.json",status,replace=True)
                result = jax.block_until_ready(evaluate_levels(params,greedy=mode=="greedy"))
                checked = None
                if mode=="greedy":
                    checked = verification[seed] = frozen.verify_greedy(result["metrics"],json.loads(Path(model["cache"]).read_text()))
                rows.append(save_mode(output / f"seed{seed}" / mode,int(seed),mode,result,checked))
                status["completed_evaluations"].append(f"seed{seed}/{mode}")
                print(f"Frozen seed{seed}/{mode}: enteredL2={rows[-1]['entered_level2']},completedL2={rows[-1]['completed_level2']}",flush=True)
                del result
            del params
        frozen.verify_inputs(manifest)
        frozen.write_json(output / "verification.json",verification)
        write_csv(output / "summary.csv",rows)
        import matplotlib.pyplot as plt
        fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for ax,key,title in zip(axes,("entered_level2","conditional_level2_coverage"),
                ("Partidas que entran al nivel 2 (de64)","Cobertura de nivel 2, solo entre quienes entraron (%)")):
            for mode,offset,label in (("greedy",-.18,"Voraz"),("stochastic",.18,"Estocástica")):
                selected = [r for r in rows if r["mode"]==mode]
                ax.bar(np.arange(3)+offset,[np.nan if r[key] is None else r[key] for r in selected],width=.36,label=label)
            ax.set(title=title,xlabel="Semilla de entrenamiento",xticks=[0,1,2])
            ax.grid(axis="y",alpha=.2)
        axes[0].legend()
        fig.suptitle("Políticas congeladas: exposición de evaluación, no ocupación histórica del entrenamiento")
        fig.savefig(output / "comparison.png",dpi=140)
        plt.close(fig)
        status.update(phase="completed",current_seed=None,mode=None)
        frozen.write_json(output / "status.json",status,replace=True)
        return rows
    except BaseException as exc:
        status.update(phase="failed",error=f"{type(exc).__name__}: {exc}")
        frozen.write_json(output / "status.json",status,replace=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    try:
        run_diagnostic(args.output)
    except (OSError,ValueError) as exc:
        parser.exit(2,f"Error: {exc}\n")


if __name__=="__main__":
    main()
