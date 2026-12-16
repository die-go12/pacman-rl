"""Freeze a static native-maze ghost-distance rule before opening paired outcomes.

Python/NumPy only. No model inference, environment steps or outcome/summary reads.
"""
import argparse
from collections import deque
import csv
from functools import lru_cache
from pathlib import Path
import zipfile

import numpy as np
from pacman_az import maze
from experiments.popart_l3_paired_pilot.simulate import alternative_action
from ppo.replicate_ppo import atomic_write, digest, read_json, write_json

ROOT = Path(__file__).resolve().parents[3]
SOURCE = "experimentos/ppo/popart_l3_ghost_rule"
NORMAL = 1  # Verified against the original environment source hash before extraction.
SOURCES = (f"{SOURCE}/features.py", f"{SOURCE}/test_features.py", "pacman_az/env.py", "pacman_az/maze.py",
    "pacman_az/__init__.py", "agentes/ppo/replicate_ppo.py", "experimentos/ppo/popart_l3_paired_pilot/simulate.py")


def matrix_rule(distances, neighbors, here, ghosts, statuses, original, alternative, xp=np):
    """Backend-neutral canonical predicate; JAX callers may pass xp=jax.numpy.

    Inputs are flat tile indices. distances[from,to] is int16 with -1 unreachable;
    neighbors[tile,action] is the native table with -1 illegal. No physics is run.
    """
    distances, neighbors = xp.asarray(distances), xp.asarray(neighbors)
    ghosts, statuses = xp.asarray(ghosts), xp.asarray(statuses)
    adjacent = neighbors[here]
    tiles = xp.concatenate((xp.reshape(xp.asarray(here), (1,)), xp.maximum(adjacent, 0)))
    if ghosts.shape[0] == 0:
        minimum = xp.full((5,), -1, dtype=xp.int32)
        reachable = xp.asarray(0, xp.int32)
    else:
        raw = distances[tiles[:, None], ghosts[None, :]]
        valid = (statuses[None, :] == NORMAL) & (raw >= 0)
        minimum = xp.min(xp.where(valid, raw, 32767), axis=1).astype(xp.int32)
        minimum = xp.where(minimum == 32767, -1, minimum)
        reachable = xp.sum(valid[0].astype(xp.int32))
    actions = xp.where(adjacent >= 0, minimum[1:], -1)
    current, first, other = minimum[0], actions[original], actions[alternative]
    trigger = (current >= 0) & (first >= 0) & (other >= 0) & (first < current) & (current < other)
    return dict(trigger=trigger, d_current=current, d_original=first, d_alternative=other,
        d_actions=actions, normal_ghosts=xp.sum((statuses == NORMAL).astype(xp.int32)),
        reachable_normal_ghosts=reachable)


class GraphDistances:
    """Exact directed shortest paths on passable native tiles, precomputed once."""
    def __init__(self, neighbors, width, blocked=None):
        table = np.asarray(neighbors, np.int32).copy()
        if table.ndim != 2 or table.shape[1] != 4 or not 0 < len(table) < 32767 or len(table) % width:
            raise ValueError("Invalid bounded tile/action graph.")
        if np.any((table < -1) | (table >= len(table))):
            raise ValueError("Neighbor indices must be native flat tiles or -1.")
        blocked = np.zeros(len(table), bool) if blocked is None else np.asarray(blocked, bool).reshape(-1).copy()
        if blocked.shape != (len(table),):
            raise ValueError("Blocked-tile mask does not match the graph.")
        table[blocked] = -1
        table[(table >= 0) & blocked[np.maximum(table, 0)]] = -1
        distances = np.full((len(table), len(table)), -1, np.int16)
        for start in np.flatnonzero(~blocked):
            distances[start, start] = 0
            queue = deque([int(start)])
            while queue:
                current = queue.popleft()
                for following in table[current]:
                    if following >= 0 and distances[start, following] < 0:
                        distances[start, following] = distances[start, current] + 1
                        queue.append(int(following))
        self.width, self.height = int(width), len(table) // int(width)
        self.neighbors, self.distances, self.blocked = table, distances, blocked
        for value in (table, distances, blocked):
            value.flags.writeable = False

    def features(self, pacman, ghosts, statuses, original, alternative, legal=None):
        pacman, ghosts, statuses = np.asarray(pacman), np.asarray(ghosts), np.asarray(statuses)
        ghosts = ghosts.reshape((-1, 2))
        if (pacman.shape != (2,) or statuses.shape != (len(ghosts),)
                or pacman.dtype.kind not in "iu" or (ghosts.size and ghosts.dtype.kind not in "iu")
                or np.any(~np.isin(statuses, (0, 1, 2)))):
            raise ValueError("Invalid native positions or ghost-status codes.")
        positions = np.concatenate((pacman[None], ghosts), axis=0)
        if (np.any(positions < 0) or np.any(positions[:, 0] >= self.height)
                or np.any(positions[:, 1] >= self.width)):
            raise ValueError("A state position is outside the native maze.")
        flat = positions[:, 0] * self.width + positions[:, 1]
        here, ghost_flat = int(flat[0]), flat[1:].astype(np.int32)
        if self.blocked[here]:
            raise ValueError("Pac-Man cannot stand on a wall or door.")
        actual_legal = self.neighbors[here] >= 0
        if legal is not None and not np.array_equal(np.asarray(legal, bool), actual_legal):
            raise ValueError("Saved legal actions disagree with the native maze.")
        if (not 0 <= original < 4 or not 0 <= alternative < 4 or original == alternative
                or not actual_legal[original] or not actual_legal[alternative]):
            raise ValueError("The two predeclared actions must be different and legal.")
        result = matrix_rule(self.distances, self.neighbors, here, ghost_flat, statuses, original, alternative)
        distance = lambda value: int(value) if int(value) >= 0 else None
        return dict(trigger=int(result["trigger"]), d_current=distance(result["d_current"]),
            d_original=distance(result["d_original"]), d_alternative=distance(result["d_alternative"]),
            **{f"d_action{a}": distance(result["d_actions"][a]) for a in range(4)},
            normal_ghosts=int(result["normal_ghosts"]), reachable_normal_ghosts=int(result["reachable_normal_ghosts"]))


@lru_cache(maxsize=1)
def native_graph():
    return GraphDistances(maze.NEIGHBOR_FLAT, maze.W, maze.BLOCKED)


def state_features(state, original_action, alternative_action, legal=None):
    """Canonical live-state helper; caller applies the experimental L3-only scope.

    Accepts an EnvState or a mapping with pacman/ghosts/ghost_state. It does not
    mutate state, simulate movement, read pellets, or impose a distance cutoff.
    """
    get = (lambda name: state[name]) if isinstance(state, dict) else (lambda name: getattr(state, name))
    return native_graph().features(get("pacman"), get("ghosts"), get("ghost_state"),
                                   original_action, alternative_action, legal)


def load_bank(bank):
    """Verify only pre-action inputs and their receipts; never open outcomes.csv."""
    bank = Path(bank).resolve()
    protocol, selection, receipt = (read_json(bank / name) for name in ("protocol.json", "selection.json", "collection.json"))
    if receipt.get("passed") is not True:
        raise ValueError("The prospective collection is not attested as complete.")
    inputs = {str(bank / name): digest(bank / name) for name in
              ("protocol.json", "selection.json", "states.npz", "collection.json", "selection_frozen.json")}
    for name, key in (("protocol.json", "protocol_sha256"), ("selection.json", "selection_sha256"),
                      ("states.npz", "states_sha256"), ("selection_frozen.json", "selection_frozen_sha256")):
        if receipt.get(key) != inputs[str(bank / name)]:
            raise ValueError(f"Attested bank hash mismatch: {name}")
    frozen = read_json(bank / "selection_frozen.json")
    if (frozen.get("passed") is not True or frozen.get("before_branch_outcomes") is not True
            or any(frozen.get(key) != receipt[key] for key in ("protocol_sha256", "selection_sha256", "states_sha256"))
            or selection.get("protocol_sha256") != receipt["protocol_sha256"]):
        raise ValueError("The original state/action selection was not frozen consistently.")
    for name in ("pacman_az/env.py", "pacman_az/maze.py"):
        values = [document.get("source_sha256", {}).get(name) for document in (protocol, selection, receipt)]
        if not values[0] or any(value != values[0] for value in values) or digest(ROOT / name) != values[0]:
            raise ValueError(f"Original environment/maze identity changed: {name}")
        inputs[str(ROOT / name)] = values[0]
    cases = selection["cases"]
    if receipt.get("selected_cases") != len(cases) or len({(c["seed"], c["game"]) for c in cases}) != len(cases):
        raise ValueError("Case count or unique model/game alignment changed.")
    with zipfile.ZipFile(bank / "states.npz") as archive:
        if archive.testzip() is not None:
            raise ValueError("State archive CRC failed.")
    with np.load(bank / "states.npz", allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    n = len(cases)
    if (any(value.shape[0] != n for key, value in arrays.items() if key.startswith("state_"))
            or arrays["state_pacman"].shape != (n, 2) or arrays["state_ghosts"].shape != (n, 4, 2)
            or arrays["state_ghost_state"].shape != (n, 4)):
        raise ValueError("State-array shape does not match selected rows.")
    for row, case in enumerate(cases):
        if (case["state_row"] != row or arrays["state_row"][row] != row or arrays["seed"][row] != case["seed"]
                or arrays["game"][row] != case["game"] or arrays["state_step"][row] != case["step"]
                or arrays["state_lives"][row] != case["lives"] or arrays["state_level"][row] != 3 or case["level"] != 3):
            raise ValueError("Selected seed/game/state_row/resources disagree with saved state.")
        legal, probability = np.asarray(case["legal"], bool), np.asarray(case["probabilities"], float)
        original, alternative = case["original_action"], case["alternative_action"]
        if (probability.shape != (4,) or not np.isfinite(probability).all() or np.any(probability < 0)
                or not np.isclose(probability.sum(), 1, atol=1e-5) or original != int(np.argmax(probability))
                or alternative_action(legal, probability, original) != alternative):
            raise ValueError("The saved original/runner-up policy changed.")
        native_graph().features(arrays["state_pacman"][row], arrays["state_ghosts"][row],
            arrays["state_ghost_state"][row], original, alternative, legal)
    return cases, arrays, inputs, receipt


def run(bank, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cases, arrays, inputs, original_receipt = load_bank(bank)
    sources = {name: digest(ROOT / name) for name in SOURCES}
    protocol = dict(before_outcomes=True, source_case_count=len(cases), bank=str(Path(bank).resolve()),
        blinding="This feature stage never opens paired outcomes/summary; existing outcome files remain sealed until analysis.",
        rule=dict(predicate="d_original < d_current < d_alternative", distance="native_pacman_graph_shortest_path",
            normal_status=NORMAL, require_all_three_finite=True, distance_cutoff=None,
            power_pellet_filter=False, ghost_motion_simulated=False),
        advancement_gate=dict(overall_triggered_mean_l4_delta_strictly_positive=True, min_positive_seeds=2,
            min_triggered_cases_per_seed=5, seed_mean_l4_delta_strictly_positive=True, pilot_only=True),
        distance_semantics="Absolute minimum finite path length independently at each tile; unreachable/illegal CSV distances are empty.",
        caveat="Static NORMAL-ghost geometry, not proven lethal risk, global safety, or a tuned/deployed policy.",
        source_sha256=sources, input_sha256=inputs)
    write_json(output / "protocol.json", protocol)
    protocol_sha = digest(output / "protocol.json")
    for name in sources:
        target = output / "sources" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(target, (ROOT / name).read_bytes())
    rows = []
    for row, case in enumerate(cases):
        features = state_features(dict(pacman=arrays["state_pacman"][row], ghosts=arrays["state_ghosts"][row],
            ghost_state=arrays["state_ghost_state"][row]), case["original_action"], case["alternative_action"], case["legal"])
        rows.append(dict(seed=case["seed"], game=case["game"], trigger=features.pop("trigger"),
            d_current=features.pop("d_current"), d_original=features.pop("d_original"), d_alternative=features.pop("d_alternative"),
            state_row=row, original_action=case["original_action"], alternative_action=case["alternative_action"], **features))
    fields = ("seed", "game", "trigger", "d_current", "d_original", "d_alternative", "state_row", "original_action", "alternative_action",
              "d_action0", "d_action1", "d_action2", "d_action3", "normal_ghosts", "reachable_normal_ghosts")
    with (output / "features.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, sha in {**inputs, **{str(ROOT / k): v for k, v in sources.items()}}.items():
        if digest(Path(name)) != sha:
            raise ValueError(f"A frozen pre-action input/source changed: {name}")
    if digest(output / "protocol.json") != protocol_sha:
        raise ValueError("The predeclared feature protocol changed.")
    write_json(output / "features_receipt.json", dict(passed=True, before_outcomes=True, rows=len(rows),
        features_sha256=digest(output / "features.csv"), protocol_sha256=protocol_sha,
        selection_sha256=original_receipt["selection_sha256"], states_sha256=original_receipt["states_sha256"],
        collection_sha256=inputs[str(Path(bank).resolve() / "collection.json")],
        source_sha256=sources, input_sha256=inputs))
    print(f"Frozen pre-action features:{len(rows)}cases; outcomes were not opened.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True, help="Attested prospective state bank; outcomes remain sealed.")
    parser.add_argument("--output", type=Path, required=True, help="Fresh feature directory; never overwrite earlier artifacts.")
    args = parser.parse_args()
    try:
        run(args.bank, args.output)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
