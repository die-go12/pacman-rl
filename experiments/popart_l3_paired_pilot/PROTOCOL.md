# Frozen L3 paired continuation pilot

The simulation changes only one forced first action, then both arms follow the
same original frozen greedy PPO. It does not retrain, tune parameters, change
rewards/physics, run a new full-game benchmark or use reserved-test outcomes.

## Fixed cohort before outcomes

Use archived key1000 development histories of final PopArt seeds0/1/2. Within each
seed and immediate-alternative stratum, rank L3 deaths by SHA256 of
`ppo-l3-paired-pilot/v1/{seed}/{game}/{life}`. Select at most three distinct games
per stratum; do not replace shortfalls based on continuation results. All offsets
0,5,15 must be valid, in the same life/L3, with at least two legal choices.
The original action must be the archived greedy action. Choose the alternative
with highest archived probability among other legal actions; ties use lower index.
Strata describe archived one-step outcomes and are not population prevalence.

`selection.json` is written before any continuation outcome. It includes cases,
pool sizes/exclusions/shortfalls, actions, four probabilities/legal masks, protocol
and input/source hashes. Each case has1-based `life`, plus `seed/game/stratum`.
Offsets carry `offset`0/5/15 and archive indices31/26/16. The original16-transition
suffix, including the fatal step, is reproduced from archived RNG against every
state field, reward/death and the original frozen greedy model before simulation.

## Paired simulation

Each case/offset has32 pairs. MC seed20261125 is folded with the first32bits of
SHA256 of `ppo-l3-paired-pilot/v1/{seed}/{game}/{life}/{stratum}/{offset}`.
Each replica's new environment key is shared by the two arms **before the forced
first step**, rather than conditioning on the observed fatal first RNG. Every
other state field, including global step and since-pellet counter, is preserved.
Later environment RNG evolves natively. No policy sampling or MCTS is introduced.

Stop at the first lost life, environment cut/terminal, or1000 executed actions,
including forced and final fatal/cut actions. Nonfinal deaths stop the probe even
though the full game would continue. ReachingL4 does **not** stop the continuation:
`reached_l4=1` remains valid if death occurs later inL4 or beyond. A death occurring
before any livingL4 entry is failure. This separates reaching the next level from
merely postponing death. Restricted discounted return uses training reward
`0.1*raw_reward`, gamma0.99; cut/horizon returns are not full-life estimates and
receive no bootstrap or extrapolation.

The CSV contract is fixed:
`seed,game,life,stratum,offset,replica,arm,reached_l4,steps,discounted_return,stop`.
Arms are `original|alternative`; stops are `death|cut|terminal|horizon`.
The unit of training replication remains seed, not32MC replicas or selected cases.
Fresh first RNG removes that hindsight conditioning, not the broader bias from
selecting physical states because an archived death occurred. No global optimum,
causal population claim or new policy improvement is established by this pilot.

## Execution and recovery

```sh
python -m experiments.popart_l3_paired_pilot.simulate --output NEW_DIRECTORY
```

Parent owns actual GPU production execution and subsequent CPU reporting. Import
and help do not initialize JAX. Existing output is refused before reading inputs.
Failure preserves selection and partial outcomes, never retries or deletes files.
Only current64 branch states and scalar outcomes are retained; no dense branch
observation/state histories. Original models/histories are SHA-verified before and
after; immutable source/config/provenance copies accompany the new pilot output.

CPU checks use the existing WSL environment:
```sh
env JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore \
 /home/diego/venvs/rl-ppo/bin/python -m unittest discover \
 -s experiments/popart_l3_paired_pilot -p test_simulate.py -v
```

Risk: none — new bounded simulation only, no shared behavior or process control.
