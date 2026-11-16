# Output-preserving PopArt for the frozen PPO recipe

This adapter changes only value-output normalization inside private copies of the
preserved episodic-life PPO. It does not modify the original trainer, environment,
reward, policy architecture, action RNG, actor clipping, optimizer or LR schedule.
Training orchestration and production execution belong to the parent experiment.

## Quick path

```python
import json
from pathlib import Path
from experiments.popart20m_5704d8cb import popart_core

config = json.loads(Path(
    "resultados/ppo/budget20m_linear_20261114_99d5ab74/seeds/seed0/config.json"
).read_text())
config.update(
    POPART_ENABLED=True, POPART_BETA=.001,
    POPART_STD_MIN=1e-4, POPART_STD_MAX=1e6,
    POPART_ADAM_MOMENTS="unchanged",
    POPART_ADAPTER_SHA256=popart_core.adapter_sha256(),
)
core, runner = popart_core.isolated_modules()
config, initialize, advance = runner.prepare_runner(config, 976)
```

Use the native `initialize/advance` three-tuple interface or the returned private
checkpoint runner. Do not use the inherited `core.make_train` convenience helper:
its legacy result discards the complete training state and cannot retain PopArt
statistics. This module does not launch training on import.

## Units and invariants

| Surface | Contract |
|---|---|
| Network `Dense_3` | Normalized scalar value head; actor/trunk unchanged by compensation |
| Rollout, truncation and final bootstrap | Original scaled-reward return units, not raw game-score points |
| GAE and actor advantages | Existing native computation, using original-unit values |
| Statistics | Batch-mean EMA once per rollout, after raw GAE and before all PPO epochs |
| Initialization | `mu=0`, `nu=1`, `sigma=1`, update count0 |
| Critic loss | Normalized clipped half-MSE; old rollout values normalized under **new** statistics |
| Value clipping | `CLIP_EPS/sigma`, preserving the original raw0.2 window |
| Actor clipping | Native `CLIP_EPS`, unchanged |
| Disabled mode | Direct original episodic-life factory before instrumentation |

For raw targets `G`, the update uses `mu += beta*(mean(G)-mu)` and
`nu += beta*(mean(G**2)-nu)`, then
`sigma = sqrt(clip(nu-mu**2, std_min**2, std_max**2))`. Statistics are stopped-gradient.
Only the final head is compensated:
`W_new = old_sigma/new_sigma * W` and
`b_new = (old_sigma*b + old_mu-new_mu)/new_sigma`.

These equations follow the normalization and preservation operations in
[DeepMind RLAX PopArt](https://raw.githubusercontent.com/google-deepmind/rlax/master/rlax/_src/pop_art.py).
RLAX's batched update sums sample contributions; this adapter explicitly averages
the rollout so beta0.001 means one update per1024 samples, not1024 such updates.
There is no RLAX dependency installation.

## Checkpoints versus inference

Full checkpoints contain normalized `params`, unchanged Adam state, environment
states, RNG and four scalar TrainState fields:
`popart_mu`, `popart_nu`, `popart_sigma`, `popart_updates`.
Serialized keys are `runner["0"][field]`. Resume validates statistics, their bounds,
PopArt count against completed PPO updates, and the native optimizer count
`updates*UPDATE_EPOCHS*NUM_MINIBATCHES` (16 per update for production).

The returned private checkpoint runner converts the head at both evaluation
call sites and at final `params.msgpack` serialization. Callbacks therefore
receive original-format **raw-head** parameters. Resume only from a full
checkpoint, never from the converted inference file.

```python
raw_parameters = popart_core.to_raw_params(train_state)
raw_parameters, metadata = popart_core.raw_params_from_checkpoint(checkpoint_path)
```

The second helper reads one checkpoint on the host and returns raw parameters
plus normalization metadata; it does not restore an optimizer or run inference.
Conversion is `W_raw=sigma*W`, `b_raw=sigma*b+mu`. Do not convert an inference export
again. Original frozen-policy evaluators can load the final raw `params.msgpack`.

## Diagnostics and limitations

`perdida_valor` now denotes the **normalized** value loss. The adapter also logs
`raw_equivalent_value_loss`, `normalized_value_clip_epsilon`, all four PopArt
fields, `total_grad_norm` and `global_clip_factor`. Raw equivalent loss is the
normalized loss times `sigma**2`. Explained variance remains the native
pre-update statistic in original units. The gradient norm reuses the already
computed combined gradient; no separate actor/critic backward passes are added.

Adam moments and counters are deliberately unchanged during compensation. Output
preservation is not optimizer-coordinate invariance. Normalization changes the
critic gradient scale relative to the actor, including shared features/global
gradient clipping. Do not rank raw loss magnitudes across different objectives.
Float32 raw-value preservation uses roundoff tolerance; GPU bitwise determinism
is not promised. Source seams are checked by exact anchor counts and fail closed
if the preserved implementation drifts. No shared source is patched.

## CPU verification

```powershell
wsl.exe -d Ubuntu-24.04 --cd '/mnt/c/Users/Juan Diego/Desktop/UDEC_CURSOS/APRENDIZAJE POR REFUERZO/PROYECTO/pacman-rl' --exec env JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OPENBLAS_NUM_THREADS=1 /home/diego/venvs/rl-ppo/bin/python -m unittest discover -s experiments/popart20m_5704d8cb -p test_popart_core.py -v
```

The eight tests cover compensation, EMA, units/clipping, all raw bootstrap paths,
life/terminal/truncation handling, unchanged Adam during compensation, disabled
CPU equivalence, resumability/rejection and original-format inference. Scratch is
created outside the repository, printed as `RETAINED_SCRATCH=...`, and retained for
parent cleanup. Existing commands and shared files are unchanged, so the old-CLI
differential check is not applicable. Parent GPU preflight/raw64 validation and
long training are separate pending checks, not claims made by these CPU tests.
