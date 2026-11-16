# Run the fixed PopArt comparison

This isolated pipeline trains three fresh PopArt policies at exactly the original
20M-control budget, evaluates all six fixed final models, and builds presentation
evidence. Existing sources, controls, models and archives remain untouched.
Training and real reserved evaluation are **pending** until parent validation and
an explicitly launched supervisor. Importing a module or requesting help starts nothing.

## Launch after validation

Run from the canonical `pacman-rl` root with the existing WSL Python environment:

```sh
python -m experiments.popart20m_5704d8cb.supervise \
  --runtime-dir /mnt/c/Temp/pacman-rl-popart20m-20261115-192324-5704d8cb \
  --experiment-dir resultados/ppo/popart20m_20261115_5704d8cb \
  --archive ../presentacion/PPO_PopArt_20M_20261115_5704d8cb.zip
```

Startup requires a fresh output and ZIP plus immutable root protocol/preservation
hashes. The parent writes two validation reports **after source freeze**:

| Report | Required fields |
|---|---|
| `runtime/validation_cpu.json` | `passed:true`, `returncode:0`, `source_sha256` |
| `runtime/gpu_preflight.json` | `passed:true`, same `source_sha256`, `normal_raw64_exact:true`, `preflight_weights_reused:false`, `heldout_policy_outcomes_evaluated:false`, `actual_shape:[8,128]`, `actual_steps_per_seed:19988480`, `training_seeds:[0,1,2]` |

Both source maps must equal `experiment.source_hashes()` exactly: all ten package
files, including the immutable T1 adapter/tests/README and this documentation.
Report filenames and JSON keys are interfaces, not proof manufactured by this pipeline.

## Fixed protocol

Each new seed0/1/2 starts from scratch: 19,988,480 interactions, 19,520 updates,
312,320 optimizer steps, 20 full checkpoints every976 updates. All original28
config values, including linear20M LR, raw reward×0.1, no death penalty, no
curriculum, episodic-life targets and8×128 rollouts are unchanged. Only six fixed
`POPART_*` metadata/config values are added; see the immutable T1 README for math.

Development uses64 normal L1/3-life greedy games, key1000, cap10000. All six
predeclared final models use the new reserved key1732050 exactly once, only after
the three training workers exit0. Previous keys314159/271828/1618033 are consumed.
Raw games retain all ten original arrays; `popart_diagnostic.level2/level3.per_game`
records first-entry step/lives. Old intermediate L3 entry lives are unknown, not0.

Primary is full-game L3 rate. L2 is a descriptive guard, not formal noninferiority.
Replication is three training seeds, not192 independent training replications.
Development and test are separate reports and never select checkpoints or videos.

## Public phases and recovery

```sh
python -m experiments.popart20m_5704d8cb.experiment \
  --runtime-dir R --experiment-dir E --phase prepare
python -m experiments.popart20m_5704d8cb.experiment \
  --runtime-dir R --experiment-dir E --phase train --seed 0
# Explicit recovery of this same incomplete seed only:
python -m experiments.popart20m_5704d8cb.experiment \
  --runtime-dir R --experiment-dir E --phase train --seed 0 --resume
python -m experiments.popart20m_5704d8cb.experiment \
  --runtime-dir R --experiment-dir E --phase export
```

Seed order is0→1→2; completed budgets cannot repeat. Resume restores normalized
head, PopArt statistics, Adam, env and RNG from the latest committed full block.
Inference `params.msgpack` is an original-unit raw head, never a resume source.
The public callback is `save_evaluation(path, raw_params, config, updates, seconds)`:
the private T1 runner already converts the head; **never convert twice**. The
callback also accepts disposable parent-preflight paths and tiny valid configs.

`--phase holdout` requires supervisor phase`holdout`, `worker_alive:false` and
`training_returncodes:{"0":0,"1":0,"2":0}` plus all complete model receipts.
Its exclusive `holdout/started.json` pins all models before outcomes. An interrupted
test preserves partial files and refuses reevaluation; no automatic retry is safe.
A fully completed test may be verified without generating outcomes again.

The stdlib-only supervisor waits for every child before starting another:
CPU prepare → CUDA train0 → CPU export → train1/export → train2/export → CUDA
holdout → CPU export → evidence parent → CUDA replay child EXIT → CPU render
child EXIT → archive/CRC/SHA checks. It terminates/waits only Popen objects it owns;
it never searches or kills other jobs. Technical failure stops, never tunes/retries.
After all training exits, evidence failure is `evidence_warning`, not a retraining
request. Runtime status is `supervisor.json`; no heartbeat runs during ZIP snapshot.

Evidence recovery is public, guarded and never reruns training:

```sh
python -m experiments.popart20m_5704d8cb.evidence \
  --runtime-dir R --experiment-dir E --archive NEW.zip --phase all
# If replays already completed, use only the unfinished stage:
python -m experiments.popart20m_5704d8cb.evidence \
  --runtime-dir R --experiment-dir E --phase render
python -m experiments.popart20m_5704d8cb.evidence \
  --runtime-dir R --experiment-dir E --archive NEW.zip --phase package
```

Keep supervisor status at`finalizing`, all training codes0, heldout code0, no live
training worker before recovery; inspect failures rather than forging completion.
`package` refuses archive overwrite and requires completed evidence. A partially
written/untrusted ZIP is retained for inspection, never silently replaced.

## Saved evidence and units

| Path | Meaning |
|---|---|
| `plan.json`, `sources/`, `provenance/` | Immutable configs/source/input/protocol hashes and copies |
| `seeds/seedN/checkpoints/` |20 normalized full-state checkpoints including statistics |
| `seeds/seedN/complete.json` |20 checkpoint/eval identities, raw model SHA, conversion provenance |
| `reports/training_seedN.csv` | Per-update losses, EV/KL/clip, statistics, combined grad norm |
| `reports/development*`, `reports/heldout.json` | Separate all-game results and equal-weight model means/sample SD |
| `holdout/started.json`, `complete.json` | Exclusive all-six identity pin and final reserved-test receipt |
| `evidence/replays/` | Six exact raw64 checks and fixed game0 compact traces |
| `evidence/*.png`, `loss_functions.txt`, `*.mp4` | Curves, raw/MM200 losses and fixed36s/720p/30fps comparison |
| `archive_complete.json` | Every payload SHA/CRC check; weights/checkpoints excluded from ZIP |

`perdida_valor` is NORMALIZED clipped half-MSE, not the control's raw critic loss.
`raw_equivalent_value_loss` is separate; total is actor +0.5 normalized value
−0.01 entropy. Smaller loss does not establish a better policy. EV can be undefined
and remains NA. The measured gradient norm is combined; no separate actor/critic
gradient ratio is claimed. Adam moments are unchanged under head compensation,
without claiming optimizer coordinate invariance.

The video is fixed before test: game0/key1000, all six final20M policies,12s per
training seed. Replay verifies every field of all64 games and stores only one game
history per model. Rendering imports no JAX and full-decodes all1080 output frames.
All2675 protected old files are SHA-verified before packaging. ZIP records every
included payload SHA and CRC; local model/checkpoint files remain available.

## Checks and rollback boundary

```sh
env JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore \
 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy MPLBACKEND=Agg \
 /home/diego/venvs/rl-ppo/bin/python -m unittest discover \
 -s experiments/popart20m_5704d8cb -p 'test*.py' -v
```

Fixtures never train long or evaluate reserved policies. Existing commands share
no modified source, so historical-command differential checking is N/A; disabled
core equivalence and new public CLI packaging/import/help are directly tested.
Rollback is limited to stopping this owned new supervisor, then separately removing
only this feature's new artifacts if authorized. Never alter old controls/results.

Risk: item4 (new process locks, owned-child cleanup and GPU/CPU ordering).
