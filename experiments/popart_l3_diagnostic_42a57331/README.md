# Diagnose frozen PopArt life losses from level3

This development-only audit replays the three fixed final20M PopArt policies,
records every lost life and its preceding32 decisions, verifies their original
raw64 results, and checks legal **one-step** alternatives. It does not train,
change rewards or evaluate the consumed reserved test key1732050.

## Run in two separate processes

From the canonical `pacman-rl` root, use the existing WSL Python environment.
The parent owns actual GPU execution; the worker only runs small CPU fixtures.

```sh
# GPU collection:192 development games total, never reserved policy outcomes.
env JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
 PYTHONDONTWRITEBYTECODE=1 /home/diego/venvs/rl-ppo/bin/python \
 -m experiments.popart_l3_diagnostic_42a57331.diagnostic \
 --phase collect --output resultados/ppo/popart_l3_diagnostic_42a57331_20261116-021924

# Wait until that process exits successfully; then CPU reporting/render/package.
env JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy MPLBACKEND=Agg \
 /home/diego/venvs/rl-ppo/bin/python \
 -m experiments.popart_l3_diagnostic_42a57331.diagnostic --phase report \
 --output resultados/ppo/popart_l3_diagnostic_42a57331_20261116-021924 \
 --archive ../presentacion/PPO_diagnostico_nivel3_20261116-021924_42a57331.zip
```

Runtime provenance comes from the fixed
`C:/Temp/pacman-rl-l3-diagnostic-20261116-021924-42a57331` folder. Model files are
the three raw-head `popart20m_20261115_5704d8cb/seeds/seedN/params.msgpack` finals.
Each uses development key1000,64 normal L1/3-life starts, greedy actions and the
original10000-step cap. Original reset/action RNG splitting is unchanged.

Existing output directories or archives are never overwritten. A failed
collection/report preserves partial files and refuses automatic retry. If only
packaging remains after a complete report, use the public recovery phase:

```sh
python -m experiments.popart_l3_diagnostic_42a57331.diagnostic \
 --phase package --output EXISTING_NEW_STUDY --archive NEW.zip
```

Imports/help/report do not import JAX or initialize GPU. No custom supervisor,
process cleanup or concurrency lock is added. Parent sequencing is required.

## Bounded collection and interpretation

The collector retains current states, a32-slot ring for64 games, at most three
32-decision windows per game, and one postdeath state per lost life. The fatal
prestate is the last valid window element. Finite zero padding is distinguished
by `mask` and `valid`; missing or duplicated death slots are errors, never0events.
The history size never grows with elapsed evaluation steps.
Windows can cross earlier levels or lives; each frame retains its actual resources.
The ring is not cleared when an earlier life is lost.

`memory_estimate()` uses the actual `EnvState` shapes/dtypes plus scalar context
and entry buffers before compiling the evaluator:9,235,008bytes (~8.81MiB) for
the current64-game/32-decision protocol. A256MiB logical-history cap
is enforced. This is **not total GPU memory**: model/CNN/XLA/compiler allocations
and temporary copies are excluded. Host serialization also holds a bounded copy.

Each decision stores all environment state fields, legal actions, four policy
probabilities, entropy, raw-head V(s), action, raw reward, death/valid flags,
level/lives/pellets, frightened timer and power-pellet count. V(s) estimates the
discounted training return from environment reward×0.1. Restoring original PopArt
head units does **not** make it raw game score or a probability of dying. It is
**not Q(s,a)**; its magnitude does not establish policy overconfidence or
actor/critic gradient balance. Policy probabilities and raw rewards are separate
recorded quantities. Ghost state/timers are stored facts;
no ghost-mode cause or distance metric is invented.

Before alternatives, all ten raw arrays must exactly match `eval_019520.json` for
all64 games/model. After all three collections, one example per seed is committed
to `selection.json`: first L3+ death ordered by `(game,life_index)`. This selection
does not inspect reward rankings or alternative outcomes.

For every recorded death, the chosen greedy action is replayed from the exact
saved prestate/environment key. Every poststate field, reward and death must
match before checking the four legal immediate alternatives. Illegal actions
are not ranked. A legal alternative that survives one step is not globally safe
or optimal. Selecting fatal states and fixing their hidden RNG is retrospective
conditioning, not an unbiased actor-error estimate. Likewise, no legal one-step
survivor does not prove earlier decisions could not avoid the situation.

Reaching L3 completes L2, **not L3**; completing L3 means reaching L4. Entry lives
are recorded at the exact transition. Counts include all life losses, not only
final gameovers. Zero deaths leaves an undefined avoidability fraction, not0.

## Saved artifacts

| Path | Meaning |
|---|---|
| `manifest.json`, `sources/`, `provenance/` | Frozen model/config/dev-cache/source/protocol identities and copies |
| `memory_budget.json` | Actual dtype/shape arithmetic and logical buffer components |
| `seedN/raw_evaluation.json` | Original ten raw arrays and strict64-game verification |
| `seedN/compact.npz` | `window_state_*[64,3,32,...]`, `post_state_*[64,3,...]`, `event_*`, `mask`, `valid`, first-entry step/lives |
| `selection.json` | Three examples committed before immediate alternatives |
| `deaths.csv`, `alternatives.csv` | Every death and four-action legality/death outcomes |
| `collect_complete.json` | Raw/source hashes, all chosen-step reproduction and memory proof |
| `summary.json`, `per_level.csv`, `level_entries.csv` | Per-model/level losses, immediate alternatives and resources |
| `death_heatmaps.npz`, `death_targets_seedN.png` | Actual fatal destination cells, not postdeath reset spawns |
| `example_seedN.npz` | Compact selected original windows, no extra policy replay |
| `l3_death_windows.mp4`, `qa_frame_*.png` |36s/720p/30fps video and at least three QA frames |
| `report.txt`, `report_complete.json`, `archive_complete.json` | Caveats, completed report, archive CRC/every-payload SHA |

The video has three fixed12s segments. It slows the original valid decisions and
holds the actual postdeath frame; it does not display fictional postdeath policy
probabilities. Exact snapshots are held without actor interpolation across deaths.
Cases with fewer than32 preceding actions retain explicit padding
and show only valid decisions. Examples are not representative failure samples.
Full history NPZs and weights stay local, outside the compact ZIP; their hashes
remain in the archive. The ZIP includes raw metrics, cases, tables, plots, video,
selected compact windows and provenance. `__main__` follows the packager so actual
CLI packaging is exercised by a regression test.

## Focused verification

```sh
env JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore \
 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy MPLBACKEND=Agg \
 /home/diego/venvs/rl-ppo/bin/python -m unittest discover \
 -s experiments/popart_l3_diagnostic_42a57331 -p 'test*.py' -v
```

Tests use tiny deterministic CPU inputs and scratch outside the worktree. No
production192-game or reserved evaluation runs in tests. Existing helpers/commands
are unchanged, so historical-command differential testing is N/A. The parent
checks actual raw64 identities and original-input preservation in production.

Risk: none — isolated inference/report code; no shared API or process control changes.
