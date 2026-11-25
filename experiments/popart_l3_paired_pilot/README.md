# Frozen PPO: paired L3 continuation report

This experiment compares two predeclared first actions from recorded L3 death
states, then continues the same frozen greedy PPO. It does not train or change
the environment, reward, checkpoint selection, or full-game benchmark.

## Run the report

After the simulator completes successfully, run from `pacman-rl`:

```bash
MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 \
  /home/diego/venvs/rl-ppo/bin/python \
  -m experiments.popart_l3_paired_pilot.report \
  --output /absolute/path/to/completed-pilot \
  --archive /absolute/path/to/fresh-report.zip
```

The CPU-only report verifies `collection.json` (`passed: true` and the exact
selection/outcome hashes), cohort identities, offsets 0/5/15, 32 complete pairs
per state, stop reasons, bounded steps and finite restricted returns. Declared
local input/source hashes are checked without loading or executing model code.
No JAX, inference, new footage or remote access is required.
If the selection declares gamma, training reward scale, paired replica count,
horizon or offsets, they must match the fixed protocol. Completed input bytes
must remain unchanged throughout rendering and packaging.

## Input contract

- `selection.json`: `cases` with `seed`, `game`, 1-based `life`, `stratum` and
  three `offsets`. Each offset records `offset`, `original_action`,
  `alternative_action`, `legal`, `probabilities`, `step`, `lives`, `level`.
- `outcomes.csv`, exact columns:
  `seed,game,life,stratum,offset,replica,arm,reached_l4,steps,discounted_return,stop`.
- `arm`: `original` or `alternative`; `stratum`: `immediate_alt` or
  `no_immediate_alt`; `stop`: `death`, `cut`, `terminal`, or `horizon`.
- `collection.json`: `passed`, `selection_sha256`, `outcomes_sha256`. When
  supplied, row counts, paired replica count and horizon must also agree.

The alternative is the highest-probability other legal action, breaking ties
by lower action index. Both arms use paired fresh environment randomness.
They stop at first life loss, cut, terminal or 1000 transitions, **not** at L4.
Thus `reached_l4=1` and `stop=death` may coexist: L4 was reached before that death.
Steps include the forced move and final death transition.

## Outputs and interpretation

`presentation/` contains Spanish scientific figures, `report.md`, `summary.json`
and an external archive receipt. Summary levels include case/offset, case,
model/stratum and stratum. Every selected death case has equal weight; explicit
cross-offset summaries average within each case first. Strata remain separate,
including empty strata and selection shortfalls.

The primary outcome is reaching L4 before losing the current life. Secondary
outcomes are observed capped steps and restricted discounted training return
(gamma .99, scale .1). Horizon survival is right-censored; cuts/terminals are
reported separately, with no extrapolation. More observed steps without more
L4 is not proof of eventual death or eventual completion.

The selected death cases and 32 continuations are not independent training
replications or a population sample. This report does not estimate population
prevalence, global policy optimality or general causal effects. An existing
original L3 video remains separate and unchanged; simulated tables are never
presented as original gameplay footage.

The exclusive ZIP includes raw selection/outcomes/collection, report, figures
and local experiment sources. Every payload has a SHA256 entry and is verified
by CRC and SHA256. Model weights are excluded. Existing presentation directories
and ZIP files are refused, not overwritten.

## CPU tests

```bash
MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 \
  /home/diego/venvs/rl-ppo/bin/python \
  -m unittest experiments.popart_l3_paired_pilot.test_report -v
```

Tests retain their tiny `/tmp/ppo-l3-report-*` scratch directories and print the
exact paths for parent-owned cleanup.
