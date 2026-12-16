"""Frozen conditional action branches, never training: --output NEW_DIRECTORY."""
import argparse
import csv
from functools import partial
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import level_progress_diagnostic as progress
from . import frozen_policy_diagnostic as frozen
from . import ppo_pacman as ppo


ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "resultados/ppo/level_progress_diagnostic_20261112_45829d0d"
MODELS = progress.MODELS
PROTOCOL = dict(regimes=["observed_first","resampled_first"],replicas_per_legal_action_per_regime=32,
    horizon_including_forced_first_step=1000,gamma=.99,reward_scale=.1,future_seed=3000,
    continuation_policy="stochastic",terminal="first_life_loss",level_clear_terminal=False)
CAUTION = ("Six states selected from recorded deaths, not a representative benchmark. observed_first conditions on the "
    "hidden RNG of a known fatal event and is forensic hindsight only. resampled_first varies that hidden first RNG "
    "and is the primary exploratory robustness check, still conditioned on selected failure states. Estimates are "
    "conditional Q_pi, not Q_star or globally optimal actions; V(s) cannot be calibrated from these six states. "
    "Do not pool regimes, infer causality automatically, or treat a restricted observed return as a completed life return.")


def select_failure(rows,level):
    candidates = [r for r in rows if int(r["level"])==level and int(r["lives_before"])==1]
    if not candidates:
        raise ValueError(f"No last-life failure for level{level}.")
    narrow = [r for r in candidates if int(r["pellets_before"])<=10] if level==1 else candidates
    fallback = level==1 and not narrow
    pool = candidates if fallback else narrow
    ordered = sorted(pool,key=lambda r:(int(r["pellets_before"]),int(r["game"]),int(r["life_index"])))
    return ordered[(len(ordered)-1)//2],len(ordered),fallback


def load_state(case):
    with np.load(case["state_npz"],allow_pickle=False) as arrays:
        fields = {name:jnp.asarray(arrays[f"death_before_{name}"][case["game"],case["life_index"]-1])
                  for name in ppo.env.EnvState.__dataclass_fields__}
    return ppo.env.EnvState(**fields)


def load_case(case):
    return frozen.load_params(case["model_dir"]),load_state(case)


def paired_keys(case_index,replicas=32):
    key = jax.random.fold_in(jax.random.PRNGKey(PROTOCOL["future_seed"]),case_index)
    return (jax.random.split(jax.random.fold_in(key,0),replicas),
            jax.random.split(jax.random.fold_in(key,1),replicas),jax.random.fold_in(key,2))


def choose_video_alternative(probabilities,legal,died,chosen):
    eligible = [a for a in range(4) if legal[a] and not died[a] and a!=chosen]
    fallback = not eligible
    if fallback:
        eligible = [a for a in range(4) if legal[a] and a!=chosen]
    if not eligible:
        raise ValueError("No legal alternative exists for the declared video rule.")
    return max(eligible,key=lambda a:(float(probabilities[a]),-a)),fallback


def verify_first_event(state,action,row):
    following,info = ppo.env.step(state,jnp.int32(action))
    if not bool(info.died) or not bool(ppo.env.legal_actions(state)[action]):
        raise ValueError("The recorded chosen action does not reproduce its legal fatal event.")
    expected = dict(raw_reward=float(info.reward),lives_before=int(state.lives),lives_after=int(following.lives),
                    pellets_before=int(state.pellets_left),pellets_after=int(following.pellets_left),step=int(following.step))
    if any(float(row[name])!=value for name,value in expected.items()):
        raise ValueError("Recorded fatal reward/lives/pellets/timing changed.")
    if (np.asarray(state.pacman).tolist()!=json.loads(row["pre_position"])
            or np.asarray(following.pacman).tolist()!=json.loads(row["target_position"])):
        raise ValueError("Recorded fatal positions changed.")
    return dict(verified=True,**expected,pre_position=np.asarray(state.pacman).tolist(),post_position=np.asarray(following.pacman).tolist())


def build_selection():
    cases = []
    for seed in (0,1,2):
        folder = PRIOR/f"seed{seed}/greedy"
        with (folder/"deaths.csv").open(newline="",encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        params = frozen.load_params(MODELS[seed])
        for level in (1,2):
            row,count,fallback = select_failure(rows,level)
            case = dict(case_id=f"seed{seed}_level{level}",case_index=len(cases),training_seed=seed,selected_level=level,
                game=int(row["game"]),life_index=int(row["life_index"]),pellets_before=int(row["pellets_before"]),
                model_dir=str(MODELS[seed]),state_npz=str(folder/"compact.npz"),chosen_action=int(row["action"]),
                candidates=count,level1_threshold_fallback=fallback,selection_rule="lower_median_of_sorted_pellets_game_life_no_future_outcomes")
            state = load_state(case)
            case.update(state_global_step=int(state.step),state_score=int(state.score))
            pi,value = frozen.NETWORK.apply(params,ppo.env.observe(state),ppo.env.legal_actions(state))
            legal = np.asarray(ppo.env.legal_actions(state))
            first_states,infos = jax.vmap(ppo.env.step,in_axes=(None,0))(state,jnp.arange(4,dtype=jnp.int32))
            if int(jnp.argmax(pi.logits))!=case["chosen_action"] or int(state.level)!=level or int(state.lives)!=1:
                raise ValueError("The selected snapshot does not match its frozen model/level/life.")
            alt,alt_fallback = choose_video_alternative(np.asarray(pi.probs),legal,np.asarray(infos.died),case["chosen_action"])
            case.update(legal_mask=legal.tolist(),policy_probabilities=np.asarray(pi.probs).tolist(),state_value=float(value),
                value_is_not_q=True,observed_first_verification=verify_first_event(state,case["chosen_action"],row),
                observed_first_one_step_died=np.asarray(infos.died).tolist(),video_alternative_action=alt,
                observed_first_outcomes=[dict(action=a,legal=bool(legal[a]),died=bool(infos.died[a]),
                    raw_reward=float(infos.reward[a]),lives_after=int(first_states.lives[a]),
                    post_position=np.asarray(first_states.pacman[a]).tolist(),level_after=int(first_states.level[a])) for a in range(4)],
                video_alternative_fallback=alt_fallback,video_alternative_rule="highest_policy_probability_legal_one_step_non_dying_else_highest_other_legal")
            cases.append(case)
        del params
    return dict(protocol=PROTOCOL,cases=cases,video_case_id="seed1_level1",caution=CAUTION)


@partial(jax.jit,static_argnames=("replicas","horizon","regime","record"))
def _run(params,state,action,case_index,replicas,horizon,regime,record):
    first_keys,future_keys,policy_rng = paired_keys(case_index,replicas)
    initial = jax.tree.map(lambda x:jnp.broadcast_to(x,(replicas,)+x.shape),state)
    if regime=="resampled_first":
        initial = initial.replace(key=first_keys)
    first,info = jax.vmap(ppo.env.step)(initial,jnp.full(replicas,action,jnp.int32))
    lost,cut = info.died,info.truncated
    active = ~(lost|info.terminated)
    first = first.replace(key=jnp.where(active[:,None],future_keys,first.key))
    outcome = dict(observed_steps=jnp.ones(replicas,jnp.int32),raw_score_gain=info.reward,
        restricted_life_return=info.reward*.1,life_completed=lost,environment_cut=cut,
        cleared_selected_level=first.level>state.level,max_level=first.level)
    trace = {}
    if record:
        states = jax.tree.map(lambda x:jnp.broadcast_to(x[0],(horizon+1,)+x.shape[1:]).at[0].set(x[0]),initial)
        states = jax.tree.map(lambda old,x:old.at[1].set(x[0]),states,first)
        first_prestate = jax.tree.map(lambda x:x[0],initial)
        pi,value = frozen.NETWORK.apply(params,ppo.env.observe(first_prestate),ppo.env.legal_actions(first_prestate))
        trace = dict(states=states,actions=jnp.full(horizon,-1,jnp.int32).at[0].set(action),
            probabilities=jnp.zeros((horizon,4),jnp.float32).at[0].set(pi.probs),
            values=jnp.zeros(horizon,jnp.float32).at[0].set(value))

    def select(s,key):
        pi,value = frozen.NETWORK.apply(params,ppo.env.observe(s),ppo.env.legal_actions(s))
        return pi.sample(seed=key).astype(jnp.int32),pi.probs,value

    def tick(carry):
        number,states,active,rng,discount,outcome,trace = carry
        rng,draw = jax.random.split(rng)
        actions,probabilities,values = jax.vmap(select)(states,jax.random.split(draw,replicas))
        candidate,info = jax.vmap(ppo.env.step)(states,actions)
        following = jax.tree.map(lambda new,old:jnp.where(active.reshape((replicas,)+(1,)*(new.ndim-1)),new,old),candidate,states)
        died = active & info.died
        ended = active & info.terminated
        next_outcome = dict(observed_steps=outcome["observed_steps"]+active.astype(jnp.int32),
            raw_score_gain=outcome["raw_score_gain"]+jnp.where(active,info.reward,0.),
            restricted_life_return=outcome["restricted_life_return"]+discount*jnp.where(active,info.reward*.1,0.),
            life_completed=outcome["life_completed"]|died,environment_cut=outcome["environment_cut"]|(active&info.truncated),
            cleared_selected_level=outcome["cleared_selected_level"]|(active&(following.level>state.level)),
            max_level=jnp.maximum(outcome["max_level"],following.level))
        if record:
            trace = dict(states=jax.tree.map(lambda old,new:old.at[number+1].set(new[0]),trace["states"],following),
                actions=trace["actions"].at[number].set(actions[0]),
                probabilities=trace["probabilities"].at[number].set(probabilities[0]),values=trace["values"].at[number].set(values[0]))
        return number+1,following,active&~(died|ended),rng,discount*.99,next_outcome,trace

    result = jax.lax.while_loop(lambda c:(c[0]<horizon)&jnp.any(c[2]),tick,
        (jnp.int32(1),first,active,policy_rng,jnp.float32(.99),outcome,trace))
    _,final,active,_,_,outcome,trace = result
    outcome.update(horizon_censored=active,censored=~outcome["life_completed"])
    if record:
        trace["length"] = outcome["observed_steps"][0]
    return dict(outcomes=outcome,final_states=final,trace=trace)


def validate_request(state,action,replicas,horizon,regime):
    if type(action) is not int or not 0<=action<4 or not bool(ppo.env.legal_actions(state)[action]):
        raise ValueError("Illegal actions are masked and never ranked or simulated.")
    if not 1<=replicas<=32 or not 1<=horizon<=1000 or regime not in PROTOCOL["regimes"] or bool(state.terminated):
        raise ValueError("Invalid branch protocol or terminal prestate.")


def run_branch(params,state,action,case_index,regime="observed_first",replicas=32,horizon=1000):
    validate_request(state,action,replicas,horizon,regime)
    return _run(params,state,action,case_index,replicas,horizon,regime,False)


def replay_branch(params,state,action,case_index,regime="observed_first",replicas=32,horizon=1000):
    """Same full microbatch/RNG, recording only replica0; trace indices are relative, never global EnvState.step."""
    validate_request(state,action,replicas,horizon,regime)
    return _run(params,state,action,case_index,replicas,horizon,regime,True)


def summarize(outcomes):
    values = {k:np.asarray(v) for k,v in outcomes.items()}
    complete = values["life_completed"]
    reward = values["restricted_life_return"]
    return dict(replicas=len(complete),completed_lives=int(complete.sum()),censored_lives=int((~complete).sum()),
        primary_mean_full_life_return=float(reward.mean()) if complete.all() else None,
        complete_only_mean_life_return=float(reward[complete].mean()) if complete.any() else None,
        complete_only_scope="conditional_on_life_completion_within_limit",
        restricted_mean_observed_return=float(reward.mean()),restricted_mean_raw_score_gain=float(values["raw_score_gain"].mean()),
        mean_observed_steps=float(values["observed_steps"].mean()),environment_cuts=int(values["environment_cut"].sum()),
        horizon_censored=int(values["horizon_censored"].sum()),cleared_selected_level=int(values["cleared_selected_level"].sum()),
        maximum_level=int(values["max_level"].max()))


def paired_comparison(chosen,alternative):
    selected = np.asarray(chosen["life_completed"]) & np.asarray(alternative["life_completed"])
    difference = np.asarray(alternative["restricted_life_return"])[selected]-np.asarray(chosen["restricted_life_return"])[selected]
    count,total = int(selected.sum()),len(selected)
    return dict(fully_completed_pairs=count,total_pairs=total,conditional_on_pair_completion=count<total,
        mean_alternative_minus_chosen=float(difference.mean()) if count else None,
        paired_monte_carlo_se=float(difference.std(ddof=1)/np.sqrt(count)) if count>1 else None,
        scope="Selected state/regime, only fully completed paired lives; not a global causal or optimal-action claim.")


def input_manifest():
    manifest = progress.input_manifest()
    prior = json.loads((PRIOR/"manifest.json").read_text())
    for seed,folder in MODELS.items():
        if Path(prior["models"][str(seed)]["folder"]).resolve()!=folder.resolve():
            raise ValueError("Prior failure data belongs to a different frozen model.")
        model = str((folder/"params.msgpack").resolve())
        if prior["input_sha256"][model]!=frozen.digest(model):
            raise ValueError("Prior model hash changed.")
        for name in ("compact.npz","deaths.csv"):
            path = PRIOR/f"seed{seed}/greedy"/name
            manifest["input_sha256"][str(path)] = frozen.digest(path)
    manifest["input_sha256"][str(PRIOR/"manifest.json")] = frozen.digest(PRIOR/"manifest.json")
    manifest["source_sha256"]["agentes/ppo/action_branch_diagnostic.py"] = frozen.digest(Path(__file__))
    manifest.update(protocol=PROTOCOL,caution=CAUTION)
    return manifest


def save_trace(path,result,case,action,regime):
    trace = result["trace"]
    length = int(trace["length"])
    arrays = {f"states_{name}":np.asarray(getattr(trace["states"],name))[:length+1]
              for name in trace["states"].__dataclass_fields__}
    arrays.update(length=np.int32(length),actions=np.asarray(trace["actions"])[:length],
        probabilities=np.asarray(trace["probabilities"])[:length],values=np.asarray(trace["values"])[:length])
    arrays.update({f"outcome_{key}":np.asarray(value)[0] for key,value in result["outcomes"].items()})
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream,**arrays)
    frozen.write_json(path.with_suffix(".json"),dict(case_id=case["case_id"],action=action,regime=regime,replica=0,
        relative_steps=length,original_global_step=case["state_global_step"],caution=CAUTION))


def run_diagnostic(output):
    output = Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    manifest = input_manifest()
    frozen.write_json(output/"manifest.json",manifest)
    selection = build_selection()
    frozen.write_json(output/"selection.json",selection)
    status = dict(phase="running",completed_branches=0,case_id=None,regime=None,action=None)
    raw,summary,comparisons = [],[],[]
    try:
        for case in selection["cases"]:
            params,state = load_case(case)
            for regime in PROTOCOL["regimes"]:
                outcomes = {}
                for action,legal in enumerate(case["legal_mask"]):
                    if not legal:
                        continue
                    status.update(case_id=case["case_id"],regime=regime,action=action)
                    frozen.write_json(output/"status.json",status,replace=True)
                    capture = case["case_id"]==selection["video_case_id"] and regime=="observed_first" and action in (
                        case["chosen_action"],case["video_alternative_action"])
                    execute = replay_branch if capture else run_branch
                    result = jax.device_get(execute(params,state,action,case["case_index"],regime))
                    if capture:
                        save_trace(output/"video_traces"/f"{case['case_id']}_action{action}_{regime}_rep0.npz",result,case,action,regime)
                    outcomes[action] = result["outcomes"]
                    label = dict(case_id=case["case_id"],training_seed=case["training_seed"],selected_level=case["selected_level"],
                                 regime=regime,action=action,chosen=action==case["chosen_action"],legal=True,
                                 original_global_step=case["state_global_step"])
                    summary.append(dict(**label,policy_probability=case["policy_probabilities"][action],**summarize(outcomes[action])))
                    for replica in range(PROTOCOL["replicas_per_legal_action_per_regime"]):
                        raw.append(dict(**label,replica=replica,**{k:np.asarray(v)[replica].item() for k,v in outcomes[action].items()}))
                    status["completed_branches"] += 1
                    print(f"{case['case_id']}/{regime}/action{action}: {summary[-1]['completed_lives']}/32 complete lives",flush=True)
                chosen = outcomes[case["chosen_action"]]
                for action,alternative in outcomes.items():
                    if action!=case["chosen_action"]:
                        comparisons.append(dict(case_id=case["case_id"],regime=regime,chosen_action=case["chosen_action"],
                            alternative_action=action,**paired_comparison(chosen,alternative)))
            del params,state
        frozen.verify_inputs(manifest)
        progress.write_csv(output/"raw_rollouts.csv",raw)
        progress.write_csv(output/"summary.csv",summary)
        frozen.write_json(output/"comparisons.json",dict(protocol=PROTOCOL,caution=CAUTION,comparisons=comparisons))
        import matplotlib.pyplot as plt
        fig,axes = plt.subplots(6,2,figsize=(12,18),layout="constrained")
        for row,case in enumerate(selection["cases"]):
            for column,regime in enumerate(PROTOCOL["regimes"]):
                records = [s for s in summary if s["case_id"]==case["case_id"] and s["regime"]==regime]
                ax = axes[row,column]
                ax.bar([s["action"] for s in records],[np.nan if s["primary_mean_full_life_return"] is None else s["primary_mean_full_life_return"] for s in records],label="Media de vida completa (solo sin censura)")
                ax.scatter([s["action"] for s in records],[s["restricted_mean_observed_return"] for s in records],color="#d47919",label="Retorno observado restringido")
                ax.set(title=f"{case['case_id']}: {'primer evento observado (hindsight)' if column==0 else 'primer azar remuestreado'}",xlabel="Acción legal",ylabel="Retorno descontado",xticks=[0,1,2,3])
                ax.grid(axis="y",alpha=.2)
        axes[0,0].legend(fontsize=7)
        fig.suptitle("Estados de fallo seleccionados: análisis local exploratorio, no acciones globalmente óptimas")
        fig.savefig(output/"comparisons.png",dpi=130)
        plt.close(fig)
        status.update(phase="completed",case_id=None,regime=None,action=None,rollouts=len(raw))
        frozen.write_json(output/"status.json",status,replace=True)
        return summary
    except BaseException as exc:
        status.update(phase="failed",error=f"{type(exc).__name__}: {exc}")
        frozen.write_json(output/"status.json",status,replace=True)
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
