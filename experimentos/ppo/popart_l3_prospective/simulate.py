"""Prospectively select L3 decisions from fresh games, then run frozen paired arms.

No historical death states, training, tuning, reserved outcomes or automatic retry.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
from pathlib import Path
import time

from experiments.popart20m_5704d8cb import experiment as shared
from experiments.popart_l3_paired_pilot import simulate as paired
from ppo.replicate_ppo import atomic_write, digest, read_json, write_json

ROOT = Path(__file__).resolve().parents[3]
SOURCE = "experimentos/ppo/popart_l3_prospective"
REFERENCE = ROOT / "resultados/ppo/popart_l3_paired_20261125-004906"
RESET_ROOT, BRANCH_ROOT, EPISODES, PREFIX_CAP = 824307159, 461903277, 64, 10000
KNOWN_RESET_ROOTS = (1000, 314159, 271828, 1618033, 1732050)
CAPTURED, GAMEOVER, CUT, PASSED_L3, CAP = 1, 2, 3, 4, 5
REASONS = {CAPTURED: "captured", GAMEOVER: "gameover", CUT: "cut", PASSED_L3: "passed_l3", CAP: "cap"}
CSV_FIELDS = ("seed", "game", "replica", "arm", "reached_l4", "steps", "discounted_return", "stop")
DEPENDENCIES = ("agentes/ppo/ppo_pacman.py", "agentes/ppo/frozen_policy_diagnostic.py", "pacman_az/env.py", "pacman_az/maze.py",
    "agentes/ppo/replicate_ppo.py", "experimentos/ppo/popart20m_5704d8cb/experiment.py",
    "experimentos/ppo/popart_l3_paired_pilot/simulate.py", "experimentos/ppo/popart_l3_diagnostic_42a57331/diagnostic.py")


def target_for_game(game):
    return 1 + int.from_bytes(hashlib.sha256(f"prospective-l3-v1/{RESET_ROOT}/{game}".encode()).digest()[:4], "big") % 128


def branch_keys(seed, game):
    import jax
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(BRANCH_ROOT), seed), game)
    return jax.random.split(key, 32)


def prepare_protocol(previous_cases):
    """Declare actual keys and validate known-key overlap, without policy rollouts."""
    import numpy as np
    from ppo.frozen_policy_diagnostic import evaluation_keys
    reset = np.asarray(evaluation_keys(RESET_ROOT, EPISODES), dtype="<u4")
    prior = [np.asarray(evaluation_keys(seed, EPISODES), dtype="<u4") for seed in KNOWN_RESET_ROOTS]
    for case in previous_cases:
        # Only old case IDs define a key-footprint audit; no old states/outcomes are read.
        prior.extend(np.asarray(paired.fresh_keys(case, entry["offset"]), dtype="<u4") for entry in case["offsets"])
    known = {tuple(row) for bank in prior for row in bank}
    reset_set = {tuple(row) for row in reset}
    branches = np.concatenate([np.asarray(branch_keys(seed, game), dtype="<u4") for seed in range(3) for game in range(EPISODES)])
    branch_set = {tuple(row) for row in branches}
    if (len(reset_set) != EPISODES or len(branch_set) != 3 * EPISODES * 32
            or reset_set & known or branch_set & known or reset_set & branch_set):
        raise ValueError("A prospective reset/branch key is duplicated or overlaps a known prior bank.")
    return dict(reset_root=RESET_ROOT, branching_root=BRANCH_ROOT, episodes=EPISODES, model_seeds=[0, 1, 2],
        prefix_cap=PREFIX_CAP, target_limit=128, targets=[target_for_game(g) for g in range(EPISODES)],
        target_formula=f"1+big_endian_uint32(sha256(UTF8('prospective-l3-v1/{RESET_ROOT}/'+str(game)))[:4])%128",
        reset_keys=reset.tolist(), reset_keys_sha256=hashlib.sha256(reset.tobytes()).hexdigest(),
        branch_keys_sha256=hashlib.sha256(branches.tobytes()).hexdigest(),
        branching_derivation="split(fold_in(fold_in(PRNGKey(branching_root),seed),game),32)",
        overlap_guard=dict(passed=True, known_reset_roots=list(KNOWN_RESET_ROOTS),
            known_prior_unique_keys=len(known), planned_branch_unique_keys=len(branch_set),
            note="Known recorded PPO reset banks and prior paired keys only; not proof of unknown external non-use."),
        paired_replicas=32, horizon=1000, gamma=.99, training_reward_scale=.1,
        baseline_policy="Original frozen greedy PPO; normal L1/3-life resets; no replacement games.",
        selection="Capture the predetermined eligible L3 pre-action ordinal; count across lives; never inspect its future step.",
        stop_baseline="captured/gameover/cut/passed_l3/cap", continuation="Original paired.run_pairs, greedy after one forced move.",
        censoring="Cuts/horizon are restricted observed returns/survival; no bootstrap or extrapolation.",
        interpretation="First128eligible-choice sample among qualifying games, not all L3 states; replicas are not trainings.")


def capture_decision(counts, targets, active, levels, terminated, legal):
    import jax.numpy as jnp
    eligible = active & ~terminated & (levels == 3) & (jnp.sum(legal, axis=1) >= 2)
    counts = counts + eligible.astype(jnp.int32)
    return counts, eligible & (counts == targets)


def end_reasons(terminated, truncated, levels):
    import jax.numpy as jnp
    return jnp.where(truncated, CUT, jnp.where(terminated, GAMEOVER, jnp.where(levels > 3, PASSED_L3, 0)))


@lru_cache(maxsize=8)
def _prefix_runner(episodes, cap):
    import jax
    import jax.numpy as jnp
    from pacman_az import env
    from ppo.frozen_policy_diagnostic import NETWORK
    @jax.jit
    def run(params, initial, targets):
        entered = initial.level >= 3
        entry_step = jnp.where(entered, initial.step, -1)
        entry_lives = jnp.where(entered, initial.lives, -1)
        reason = end_reasons(initial.terminated, initial.truncated, initial.level)
        def tick(carry):
            time, states, counts, reason, snapshots, probabilities, original, entered, entry_step, entry_lives = carry
            active = reason == 0
            legal = jax.vmap(env.legal_actions)(states)
            def select(s, mask):
                pi, _ = NETWORK.apply(params, env.observe(s), mask)
                return jnp.argmax(pi.logits).astype(jnp.int32), pi.probs
            actions, probs = jax.vmap(select)(states, legal)
            counts, capture = capture_decision(counts, targets, active, states.level, states.terminated, legal)
            snapshots = jax.tree.map(lambda old, cur: jnp.where(
                capture.reshape((episodes,) + (1,) * (cur.ndim - 1)), cur, old), snapshots, states)
            probabilities = jnp.where(capture[:, None], probs, probabilities)
            original = jnp.where(capture, actions, original)
            reason = jnp.where(capture, CAPTURED, reason)
            advance = active & ~capture
            # Mark stopped rows frozen for native vectorized step, then retain ORIGINAL
            # states. No outcome of a captured action enters selection or metadata.
            step_input = states.replace(terminated=states.terminated | ~advance)
            following, info = jax.vmap(env.step)(step_input, actions)
            following = jax.tree.map(lambda old, new: jnp.where(
                advance.reshape((episodes,) + (1,) * (old.ndim - 1)), new, old), states, following)
            first_entry = advance & ~entered & (following.level >= 3)
            entry_step = jnp.where(first_entry, following.step, entry_step)
            entry_lives = jnp.where(first_entry, following.lives, entry_lives)
            entered = entered | first_entry
            ending = end_reasons(info.terminated, info.truncated, following.level)
            reason = jnp.where(advance & (ending != 0), ending, reason)
            return time + 1, following, counts, reason, snapshots, probabilities, original, entered, entry_step, entry_lives
        carry = (jnp.int32(0), initial, jnp.zeros(episodes, jnp.int32), reason, initial,
                 jnp.zeros((episodes, 4)), jnp.zeros(episodes, jnp.int32), entered, entry_step, entry_lives)
        _, final, counts, reason, snapshots, probabilities, original, entered, entry_step, entry_lives = jax.lax.while_loop(
            lambda c: (c[0] < cap) & jnp.any(c[3] == 0), tick, carry)
        reason = jnp.where(reason == 0, CAP, reason)
        return dict(snapshots=snapshots, selected=reason == CAPTURED, reason=reason, counts=counts,
            probabilities=probabilities, original_action=original, entered_l3=entered,
            entry_step=entry_step, entry_lives=entry_lives, steps=final.step)
    return run


def collect_prefix(params, reset_keys, targets, cap=PREFIX_CAP, initial_states=None):
    import jax
    import jax.numpy as jnp
    from pacman_az import env
    if not 1 <= cap <= PREFIX_CAP or len(reset_keys) != len(targets):
        raise ValueError("Invalid bounded prefix or target denominator.")
    if initial_states is None:
        initial_states = jax.jit(jax.vmap(env.reset))(reset_keys)
    return jax.block_until_ready(_prefix_runner(len(targets), cap)(params, initial_states, jnp.asarray(targets, jnp.int32)))


def load_pins():
    reference = read_json(REFERENCE / "selection.json")
    receipt = read_json(REFERENCE / "collection.json")
    if not receipt.get("passed") or digest(REFERENCE / "selection.json") != receipt["selection_sha256"]:
        raise ValueError("The frozen reference selection/receipt changed.")
    inputs = {str(REFERENCE / name): digest(REFERENCE / name) for name in ("selection.json", "collection.json")}
    models = reference["models"]
    for seed in range(3):
        for name in ("params.msgpack", "config.json"):
            path = shared.local_path(models[str(seed)]) / name
            matches = [sha for key, sha in reference["input_sha256"].items()
                       if shared.local_path(key).resolve() == path.resolve()]
            if len(matches) != 1 or digest(path) != matches[0]:
                raise ValueError(f"The original frozen parameter/config identity changed: {path}")
            inputs[str(path)] = digest(path)
    for name in ("agentes/ppo/ppo_pacman.py", "agentes/ppo/frozen_policy_diagnostic.py", "pacman_az/env.py", "pacman_az/maze.py",
                 "experimentos/ppo/popart_l3_paired_pilot/simulate.py"):
        if digest(ROOT / name) != reference["source_sha256"][name]:
            raise ValueError(f"The original simulation source changed: {name}")
    sources = {name: digest(ROOT / name) for name in DEPENDENCIES}
    sources.update({str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / SOURCE).iterdir()) if p.suffix in (".py", ".md")})
    return reference, models, inputs, sources


def freeze_selection(output, protocol_sha):
    output = Path(output)
    if digest(output / "protocol.json") != protocol_sha:
        raise ValueError("The predeclared protocol changed during prospective collection.")
    frozen = dict(passed=True, before_branch_outcomes=True, protocol_sha256=protocol_sha,
        selection_sha256=digest(output / "selection.json"), states_sha256=digest(output / "states.npz"))
    write_json(output / "selection_frozen.json", frozen)
    return frozen


def verify_frozen(output, frozen):
    for name in ("protocol", "selection", "states"):
        suffix = ".npz" if name == "states" else ".json"
        if digest(Path(output) / (name + suffix)) != frozen[name + "_sha256"]:
            raise ValueError(f"Frozen prebranch {name} changed.")


def run(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    status = dict(phase="declaring", current_seed=None, completed_cases=0)
    write_json(output / "status.json", status)
    try:
        reference, models, inputs, sources = load_pins()
        protocol = prepare_protocol(reference["cases"])
        protocol.update(models=models, input_sha256=inputs, source_sha256=sources, declared_before_rollout=True)
        write_json(output / "protocol.json", protocol)
        protocol_sha = digest(output / "protocol.json")
        for name in sources:
            target = output / "sources" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(target, (ROOT / name).read_bytes())
        import jax
        import jax.numpy as jnp
        import numpy as np
        from ppo.frozen_policy_diagnostic import load_params
        from pacman_az import env
        keys = jnp.asarray(protocol["reset_keys"], jnp.uint32)
        cases, games, saved = [], [], []
        template = None
        for seed in range(3):
            status.update(phase="collecting", current_seed=seed, elapsed_seconds=time.perf_counter() - start)
            write_json(output / "status.json", status, replace=True)
            print(f"Baseline seed{seed}:64new shared-bank games, prospective targets fixed; collecting.", flush=True)
            params = load_params(shared.local_path(models[str(seed)]))
            result = collect_prefix(params, keys, protocol["targets"])
            snapshots = jax.device_get(result["snapshots"])
            template = jax.tree.map(lambda x: np.asarray(x)[0], snapshots)
            for game in range(EPISODES):
                selected = bool(result["selected"][game])
                entry_step = int(result["entry_step"][game])
                games.append(dict(seed=seed, game=game, target=protocol["targets"][game], selected=selected,
                    entered_l3=bool(result["entered_l3"][game]), reason=REASONS[int(result["reason"][game])],
                    eligible_count=int(result["counts"][game]), steps=int(result["steps"][game]),
                    l3_entry_step=entry_step if entry_step >= 0 else None,
                    l3_entry_lives=int(result["entry_lives"][game]) if entry_step >= 0 else None))
                if selected:
                    state = jax.tree.map(lambda x: np.asarray(x)[game], snapshots)
                    legal = np.asarray(env.legal_actions(jax.tree.map(jnp.asarray, state)))
                    probability = np.asarray(result["probabilities"][game])
                    action = int(result["original_action"][game])
                    count = int(result["counts"][game])
                    if int(state.level) != 3 or count != protocol["targets"][game] or bool(state.terminated):
                        raise ValueError("A captured state does not match its prospective ordinal.")
                    cases.append(dict(seed=seed, game=game, lives=int(state.lives), step=int(state.step), level=3,
                        target=protocol["targets"][game], eligible_count=count, state_row=len(saved),
                        original_action=action, alternative_action=paired.alternative_action(legal, probability, action),
                        legal=legal.tolist(), probabilities=probability.tolist()))
                    saved.append(state)
            print(f"Baseline seed{seed}: selected={int(np.asarray(result['selected']).sum())}/64; elapsed={time.perf_counter()-start:.1f}s", flush=True)
            del params, result, snapshots
        selection = dict(cases=cases, games=games, protocol_sha256=protocol_sha,
            chosen_before_branch_outcomes=True, input_sha256=inputs, source_sha256=sources)
        write_json(output / "selection.json", selection)
        arrays = {"state_" + name: np.stack([np.asarray(getattr(s, name)) for s in saved]) if saved
                  else np.empty((0,) + np.asarray(getattr(template, name)).shape, np.asarray(getattr(template, name)).dtype)
                  for name in template.__dataclass_fields__}
        arrays.update(seed=np.array([c["seed"] for c in cases], np.int32), game=np.array([c["game"] for c in cases], np.int32),
                      state_row=np.arange(len(cases), dtype=np.int32))
        np.savez_compressed(output / "states.npz", **arrays)
        # ALL models' cases, actions and original states are now frozen before any branch.
        frozen = freeze_selection(output, protocol_sha)
        paired.verify_pins(inputs, sources)
        rows = 0
        with (output / "outcomes.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            for seed in range(3):
                selected = [c for c in cases if c["seed"] == seed]
                if not selected:
                    continue
                params = load_params(shared.local_path(models[str(seed)]))
                for case in selected:
                    row = case["state_row"]
                    state = env.EnvState(**{name: jnp.asarray(arrays["state_" + name][row]) for name in template.__dataclass_fields__})
                    status.update(phase="branching", current_seed=seed, current_game=case["game"], elapsed_seconds=time.perf_counter()-start)
                    write_json(output / "status.json", status, replace=True)
                    result = paired.run_pairs(params, state, case["original_action"], case["alternative_action"],
                                              branch_keys(seed, case["game"]))
                    if not all(np.isfinite(np.asarray(value)).all() for value in result.values()):
                        raise ValueError("Non-finite paired outcome.")
                    for arm_index, arm in enumerate(("original", "alternative")):
                        for replica in range(32):
                            index = arm_index * 32 + replica
                            writer.writerow(dict(seed=seed, game=case["game"], replica=replica, arm=arm,
                                reached_l4=int(result["reached_l4"][index]), steps=int(result["steps"][index]),
                                discounted_return=float(result["discounted_return"][index]), stop=paired.STOP_NAMES[int(result["stop"][index])]))
                            rows += 1
                    stream.flush()
                    status["completed_cases"] += 1
                    print(f"Paired seed{seed}/game{case['game']}:32pairs; {status['completed_cases']}/{len(cases)}cases, elapsed={time.perf_counter()-start:.1f}s", flush=True)
                del params
        paired.verify_pins(inputs, sources)
        verify_frozen(output, frozen)
        if rows != len(cases) * 64:
            raise ValueError("The fixed paired denominator changed.")
        write_json(output / "collection.json", dict(passed=True, protocol_sha256=frozen["protocol_sha256"],
            selection_sha256=frozen["selection_sha256"], states_sha256=frozen["states_sha256"],
            selection_frozen_sha256=digest(output / "selection_frozen.json"),
            outcomes_sha256=digest(output / "outcomes.csv"), rows=rows, expected_rows=len(cases)*64,
            paired_replicas=32, horizon=1000, model_games=192, selected_cases=len(cases),
            elapsed_seconds=time.perf_counter()-start, input_sha256=inputs, source_sha256=sources,
            verification=dict(prospective_capture_before_step=True, shared_reset_bank=True, no_future_conditioning=True,
                no_historical_states_loaded=True, no_training=True)))
        status.update(phase="collected", elapsed_seconds=time.perf_counter()-start)
        write_json(output / "status.json", status, replace=True)
    except BaseException as exc:
        status.update(phase="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter()-start)
        write_json(output / "status.json", status, replace=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New prospective pilot directory; no overwrite/retry.")
    args = parser.parse_args()
    try:
        run(args.output)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
