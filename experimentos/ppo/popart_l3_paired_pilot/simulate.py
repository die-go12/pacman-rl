"""Fixed paired continuations from archived L3 deaths; no training or reserved test."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
from pathlib import Path

from experiments.popart20m_5704d8cb import experiment as shared
from experiments.popart_l3_diagnostic_42a57331 import diagnostic as archive_helper
from ppo.replicate_ppo import atomic_write, digest, read_json, write_json

ROOT = Path(__file__).resolve().parents[3]
SOURCE = "experimentos/ppo/popart_l3_paired_pilot"
ARCHIVE = ROOT / "resultados/ppo/popart_l3_diagnostic_42a57331_20261116-021924"
OFFSETS = (0, 5, 15)
STRATA = ("immediate_alt", "no_immediate_alt")
REPLICAS, LIMIT, MC_SEED = 32, 1000, 20261125
DEATH, CUT, TERMINAL, HORIZON = 1, 2, 3, 4
STOP_NAMES = {DEATH: "death", CUT: "cut", TERMINAL: "terminal", HORIZON: "horizon"}
CSV_FIELDS = ("seed", "game", "life", "stratum", "offset", "replica", "arm", "reached_l4",
              "steps", "discounted_return", "stop")
DEPENDENCIES = ("agentes/ppo/ppo_pacman.py", "agentes/ppo/frozen_policy_diagnostic.py", "pacman_az/env.py", "pacman_az/maze.py",
                "agentes/ppo/replicate_ppo.py", "experimentos/ppo/popart_l3_diagnostic_42a57331/diagnostic.py",
                "experimentos/ppo/popart20m_5704d8cb/experiment.py")


def alternative_action(legal, probabilities, original):
    import numpy as np
    legal, probabilities = np.asarray(legal, bool), np.asarray(probabilities, float)
    if (legal.shape != (4,) or probabilities.shape != (4,) or not np.isfinite(probabilities).all()
            or not 0 <= original < 4 or not legal[original]):
        raise ValueError("Invalid archived policy or original legal action.")
    choices = [a for a in range(4) if legal[a] and a != original]
    if not choices:
        raise ValueError("At least two legal actions are required.")
    return min(choices, key=lambda a: (-float(probabilities[a]), a))


def exclusion_reason(data, row):
    import numpy as np
    game, slot = row["game"], row["life_index"] - 1
    if not data["mask"][game, slot]:
        return "missing_death_slot"
    expected_lives = 3 - slot
    for offset in OFFSETS:
        index = 31 - offset
        if not data["valid"][game, slot, index]:
            return "invalid_window"
        if data["event_level"][game, slot, index] != 3:
            return "different_level"
        if data["event_lives"][game, slot, index] != expected_lives:
            return "different_life"
        legal = data["event_legal"][game, slot, index]
        if np.count_nonzero(legal) < 2:
            return "fewer_than_two_legal"
        action = int(data["event_action"][game, slot, index])
        probabilities = data["event_probabilities"][game, slot, index]
        if action != int(np.argmax(probabilities)):
            return "original_action_not_greedy"
        try:
            alternative_action(legal, probabilities, action)
        except ValueError:
            return "invalid_policy"
    return None


def select_cases(rows, arrays_by_seed, per_stratum=3):
    """Rank only archived failure data; never inspect continuation outcomes."""
    cases, pools = [], []
    for seed in range(3):
        for stratum in STRATA:
            pool = [r for r in rows if r["training_seed"] == seed and r["level"] == 3
                and ("immediate_alt" if r["has_legal_nonfatal_immediate_alternative"] else "no_immediate_alt") == stratum]
            eligible, excluded = [], Counter()
            for row in pool:
                reason = exclusion_reason(arrays_by_seed[seed], row)
                if reason:
                    excluded[reason] += 1
                else:
                    rank = hashlib.sha256(f"ppo-l3-paired-pilot/v1/{seed}/{row['game']}/{row['life_index']}".encode()).hexdigest()
                    eligible.append((rank, row))
            games, selected = set(), []
            for rank, row in sorted(eligible, key=lambda x: (x[0], x[1]["game"], x[1]["life_index"])):
                if row["game"] in games or len(selected) == per_stratum:
                    continue
                games.add(row["game"])
                data, slot = arrays_by_seed[seed], row["life_index"] - 1
                entries = []
                for offset in OFFSETS:
                    index = 31 - offset
                    legal = data["event_legal"][row["game"], slot, index]
                    probability = data["event_probabilities"][row["game"], slot, index]
                    original = int(data["event_action"][row["game"], slot, index])
                    entries.append(dict(offset=offset, window_index=index, original_action=original,
                        alternative_action=alternative_action(legal, probability, original),
                        legal=legal.tolist(), probabilities=probability.tolist(),
                        step=int(data["event_step"][row["game"], slot, index]),
                        lives=int(data["event_lives"][row["game"], slot, index]), level=3))
                selected.append(dict(seed=seed, game=row["game"], life=row["life_index"], stratum=stratum,
                    id=f"seed{seed}_game{row['game']}_life{row['life_index']}_{stratum}", rank_sha256=rank, offsets=entries))
            cases.extend(selected)
            pools.append(dict(seed=seed, stratum=stratum, total_deaths=len(pool), eligible_deaths=len(eligible),
                eligible_games=len({row["game"] for _, row in eligible}), selected=len(selected),
                shortfall=per_stratum - len(selected), exclusion_counts=dict(excluded)))
    return cases, pools


def fresh_keys(case, offset, replicas=REPLICAS):
    import jax
    namespace = f"ppo-l3-paired-pilot/v1/{case['seed']}/{case['game']}/{case['life']}/{case['stratum']}/{offset}"
    tag = int(hashlib.sha256(namespace.encode()).hexdigest()[:8], 16)
    return jax.random.split(jax.random.fold_in(jax.random.PRNGKey(MC_SEED), tag), replicas)


def paired_states(state, keys):
    import jax
    import jax.numpy as jnp
    count = len(keys)
    result = jax.tree.map(lambda x: jnp.broadcast_to(x, (2 * count,) + jnp.shape(x)), state)
    return result.replace(key=jnp.concatenate((keys, keys), axis=0))


def reduce_transition(time, active, reached, steps, returns, stop, level, died, cut, terminal, reward):
    import jax.numpy as jnp
    reached = reached | (active & ~died & (level >= 4))
    steps = steps + active.astype(jnp.int32)
    returns = returns + jnp.where(active, jnp.power(.99, time) * .1 * reward, 0.)
    code = jnp.where(died, DEATH, jnp.where(cut, CUT, jnp.where(terminal, TERMINAL, 0)))
    stop = jnp.where(active & (code != 0), code, stop)
    return active & (code == 0), reached, steps, returns, stop


@lru_cache(maxsize=8)
def _runner(horizon, replicas):
    import jax
    import jax.numpy as jnp
    from ppo import frozen_policy_diagnostic as frozen
    from pacman_az import env
    @jax.jit
    def run(params, state, original, alternative, keys):
        states = paired_states(state, keys)
        forced = jnp.repeat(jnp.stack((original, alternative)), replicas)
        size = 2 * replicas
        def tick(carry):
            time, states, active, reached, steps, returns, stop = carry
            def greedy(unused):
                def one(s):
                    pi, _ = frozen.NETWORK.apply(params, env.observe(s), env.legal_actions(s))
                    return jnp.argmax(pi.logits).astype(jnp.int32)
                return jax.vmap(one)(states)
            actions = jax.lax.cond(time == 0, lambda _: forced, greedy, None)
            following, info = jax.vmap(env.step)(states, actions)
            next_active, reached, steps, returns, stop = reduce_transition(time, active, reached, steps, returns, stop,
                following.level, info.died, info.truncated, info.terminated, info.reward)
            # Nonfinal deaths also end this probe; never advance into the next life.
            states = jax.tree.map(lambda old, new: jnp.where(
                active.reshape((size,) + (1,) * (old.ndim - 1)), new, old), states, following)
            return time + 1, states, next_active, reached, steps, returns, stop
        initial = (jnp.int32(0), states, jnp.ones(size, bool), jnp.zeros(size, bool),
                   jnp.zeros(size, jnp.int32), jnp.zeros(size), jnp.zeros(size, jnp.int32))
        _, _, active, reached, steps, returns, stop = jax.lax.while_loop(
            lambda c: (c[0] < horizon) & jnp.any(c[2]), tick, initial)
        return dict(reached_l4=reached, steps=steps, discounted_return=returns,
                    stop=jnp.where(active, HORIZON, stop))
    return run


def run_pairs(params, state, original, alternative, keys, horizon=LIMIT):
    import jax
    import jax.numpy as jnp
    if not 1 <= horizon <= LIMIT or not 1 <= len(keys) <= REPLICAS:
        raise ValueError("The probe is bounded by32pairs and1000steps.")
    return jax.block_until_ready(_runner(horizon, len(keys))(params, state,
        jnp.int32(original), jnp.int32(alternative), keys))


def verify_original_steps(states, actions, expected, rewards, died):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from pacman_az import env
    following, info = jax.block_until_ready(jax.jit(jax.vmap(env.step))(states, jnp.asarray(actions, jnp.int32)))
    for name in states.__dataclass_fields__:
        if not np.array_equal(np.asarray(getattr(following, name)), np.asarray(getattr(expected, name))):
            raise ValueError(f"Historical transition mismatch: {name}")
    if not np.array_equal(np.asarray(info.reward), rewards) or not np.array_equal(np.asarray(info.died), died):
        raise ValueError("Historical transition reward/death mismatch.")


def state_at(data, case, index):
    import jax.numpy as jnp
    from pacman_az import env
    return env.EnvState(**{name: jnp.asarray(data["window_state_" + name][case["game"], case["life"] - 1, index])
                           for name in env.EnvState.__dataclass_fields__})


def verify_history(params, data, cases):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from pacman_az import env
    from ppo.frozen_policy_diagnostic import NETWORK
    before, after, actions, rewards, died, probabilities = [], [], [], [], [], []
    for case in cases:
        game, slot = case["game"], case["life"] - 1
        for index in range(16, 32):
            before.append(state_at(data, case, index))
            after.append(state_at(data, case, index + 1) if index < 31 else env.EnvState(**{
                name: jnp.asarray(data["post_state_" + name][game, slot]) for name in env.EnvState.__dataclass_fields__}))
            actions.append(int(data["event_action"][game, slot, index]))
            rewards.append(float(data["event_raw_reward"][game, slot, index]))
            died.append(bool(data["event_died"][game, slot, index]))
            probabilities.append(data["event_probabilities"][game, slot, index])
    states = jax.tree.map(lambda *x: jnp.stack(x), *before)
    expected = jax.tree.map(lambda *x: jnp.stack(x), *after)
    verify_original_steps(states, actions, expected, rewards, died)
    def one(s):
        pi, _ = NETWORK.apply(params, env.observe(s), env.legal_actions(s))
        return jnp.argmax(pi.logits), pi.probs
    greedy, current = jax.block_until_ready(jax.jit(jax.vmap(one))(states))
    if not np.array_equal(np.asarray(greedy), actions):
        raise ValueError("Archived actions are not reproduced by the original frozen greedy PPO.")
    if not np.allclose(np.asarray(current), probabilities, rtol=1e-5, atol=1e-6):
        raise ValueError("Archived policy probabilities disagree with the frozen model.")
    return dict(passed=True, cases=len(cases), historical_transitions=len(actions),
        fatal_transitions=len(cases), all_state_fields_exact=True, original_greedy_actions_exact=True,
        max_probability_absolute_error=float(np.max(np.abs(np.asarray(current) - np.asarray(probabilities)))))


def load_inputs():
    import numpy as np
    archived, receipt = read_json(ARCHIVE / "manifest.json"), read_json(ARCHIVE / "collect_complete.json")
    if not receipt.get("passed") or not receipt.get("all_chosen_deaths_reproduced"):
        raise ValueError("The archived development collection is not verified.")
    inputs = {str(ARCHIVE / name): digest(ARCHIVE / name) for name in ("manifest.json", "collect_complete.json", "deaths.csv")}
    if inputs[str(ARCHIVE / "deaths.csv")] != receipt["deaths_sha256"]:
        raise ValueError("Archived death table changed.")
    data, models = {}, {}
    for seed in range(3):
        for name in (f"seed{seed}/compact.npz", f"seed{seed}/alternatives.npz"):
            path = ARCHIVE / name
            if digest(path) != receipt["raw_sha256"][name]:
                raise ValueError(f"Archived compact data changed: {name}")
            inputs[str(path)] = digest(path)
        with np.load(ARCHIVE / f"seed{seed}/compact.npz", allow_pickle=False) as source:
            data[seed] = {k: source[k] for k in source.files}
        models[str(seed)] = str(shared.local_path(archived["models"][str(seed)]))
        for name in ("params.msgpack", "config.json"):
            path = Path(models[str(seed)]) / name
            found = [sha for key, sha in archived["input_sha256"].items() if shared.local_path(key).resolve() == path.resolve()]
            if len(found) != 1 or digest(path) != found[0]:
                raise ValueError(f"A frozen model/config no longer matches its archived SHA: {path}")
            inputs[str(path)] = digest(path)
    for name in ("agentes/ppo/ppo_pacman.py", "agentes/ppo/frozen_policy_diagnostic.py", "pacman_az/env.py", "pacman_az/maze.py"):
        if digest(ROOT / name) != archived["source_sha256"][name]:
            raise ValueError(f"A preserved simulation dependency changed: {name}")
    sources = {name: digest(ROOT / name) for name in DEPENDENCIES}
    sources.update({str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / SOURCE).iterdir()) if p.suffix in (".py", ".md")})
    return data, archive_helper.read_deaths(ARCHIVE), models, inputs, sources


def verify_pins(inputs, sources):
    for name, sha in inputs.items():
        if digest(shared.local_path(name)) != sha:
            raise ValueError(f"A frozen input changed: {name}")
    for name, sha in sources.items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"A frozen source changed: {name}")


def run(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = dict(phase="selecting", completed_case_offsets=0)
    write_json(output / "status.json", status)
    try:
        data, deaths, models, inputs, sources = load_inputs()
        cases, pools = select_cases(deaths, data)
        protocol = dict(offsets=list(OFFSETS), cases_per_seed_stratum=3, paired_replicas=REPLICAS,
            horizon=LIMIT, includes_forced_first_move=True, gamma=.99, training_reward_scale=.1,
            monte_carlo_seed=MC_SEED, first_rng="Fresh paired environment key from first move; not archived fatal RNG.",
            continuation_policy="Original frozen greedy PPO, not stochastic sampling.",
            stop="First life loss, cut, terminal or horizon. ReachingL4 does not stop the life continuation.",
            primary="ReachL4 before losing this life; death after an earlierL4 entry retains success.",
            return_semantics="Restricted observed discounted training return; no bootstrap/extrapolation at cuts/horizon.",
            sampling="Death-selected development states; strata are not population prevalence; seed is training replication unit.")
        selection = dict(cases=cases, pools=pools, protocol=protocol, models=models,
            input_sha256=inputs, source_sha256=sources, chosen_before_continuation_outcomes=True)
        write_json(output / "selection.json", selection)
        for name in sources:
            target = output / "sources" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(target, (ROOT / name).read_bytes())
        provenance = output / "provenance"
        provenance.mkdir()
        for name in ("manifest.json", "collect_complete.json", "deaths.csv"):
            atomic_write(provenance / name, (ARCHIVE / name).read_bytes())
        for seed, folder in models.items():
            atomic_write(provenance / f"config_seed{seed}.json", (Path(folder) / "config.json").read_bytes())
        if not cases:
            raise ValueError("No eligible states; recorded pool shortfalls, but no outcomes will be invented.")
        import numpy as np
        from ppo.frozen_policy_diagnostic import load_params
        rows, verification = 0, {}
        with (output / "outcomes.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            for seed in range(3):
                selected = [c for c in cases if c["seed"] == seed]
                if not selected:
                    continue
                params = load_params(Path(models[str(seed)]))
                verification[str(seed)] = verify_history(params, data[seed], selected)
                for case in selected:
                    for entry in case["offsets"]:
                        status.update(phase="simulating", current_case=case["id"], offset=entry["offset"])
                        write_json(output / "status.json", status, replace=True)
                        result = run_pairs(params, state_at(data[seed], case, entry["window_index"]),
                            entry["original_action"], entry["alternative_action"], fresh_keys(case, entry["offset"]))
                        if not all(np.isfinite(np.asarray(x)).all() for x in result.values()):
                            raise ValueError("Non-finite paired continuation outcome.")
                        for arm_index, arm in enumerate(("original", "alternative")):
                            for replica in range(REPLICAS):
                                index = arm_index * REPLICAS + replica
                                writer.writerow(dict(seed=seed, game=case["game"], life=case["life"], stratum=case["stratum"],
                                    offset=entry["offset"], replica=replica, arm=arm,
                                    reached_l4=int(result["reached_l4"][index]), steps=int(result["steps"][index]),
                                    discounted_return=float(result["discounted_return"][index]), stop=STOP_NAMES[int(result["stop"][index])]))
                                rows += 1
                        stream.flush()
                        status["completed_case_offsets"] += 1
                        print(f"Paired case {case['id']} offset{entry['offset']}:32pairs complete", flush=True)
                del params
        verify_pins(inputs, sources)
        expected = len(cases) * len(OFFSETS) * REPLICAS * 2
        if rows != expected:
            raise ValueError("Paired continuation denominator changed.")
        write_json(output / "collection.json", dict(passed=True, selection_sha256=digest(output / "selection.json"),
            outcomes_sha256=digest(output / "outcomes.csv"), rows=rows, expected_rows=expected,
            paired_replicas=REPLICAS, horizon=LIMIT, historical_verification=verification,
            input_sha256=inputs, source_sha256=sources))
        status.update(phase="collected", rows=rows)
        write_json(output / "status.json", status, replace=True)
    except BaseException as exc:
        status.update(phase="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(output / "status.json", status, replace=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh pilot directory; no overwrite or automatic retry.")
    args = parser.parse_args()
    try:
        run(args.output)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
