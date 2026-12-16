"""Gumbel AlphaZero search with the real environment as the model (mctx)."""

from __future__ import annotations

from typing import Any, Callable

import flax.struct
import jax
import jax.numpy as jnp
import mctx

from agentes.gumbel.config import Config
from agentes.gumbel.network import ValueSupport

MASKED_LOGIT = -1e9

# apply_fn(params, obs [B, *OBS_SHAPE]) -> (policy_logits [B, A], value_logits [B, S])
ApplyFn = Callable[[Any, jax.Array], tuple[jax.Array, jax.Array]]


@flax.struct.dataclass
class SearchOutput:
    action: jax.Array          # int32 [B]
    action_weights: jax.Array  # f32 [B, A]  (policy target)
    root_value: jax.Array      # f32 [B]     (improved-policy value, scaled reward units)
    prior: jax.Array           # f32 [B, A]  (masked softmax of the network prior)
    legal: jax.Array           # bool [B, A]


def mask_logits(logits: jax.Array, legal: jax.Array) -> jax.Array:
    return jnp.where(legal, logits.astype(jnp.float32), MASKED_LOGIT)


def improved_policy_value(out: mctx.PolicyOutput) -> jax.Array:
    """Root value of the improved (Gumbel) policy: sum_a pi'(a) Q(a) over the visited actions.

    The tree's own root value (summary().value) is a visit-count average, and Gumbel sequential
    halving forces those visits regardless of Q (a 2-move corridor is always split 8/8 with
    16 simulations), so it averages "forward" with "reverse into a ghost". That biases the
    TD(lambda) bootstrap targets pessimistically next to danger. Q values are in the same scaled
    reward units (reward + discount * child value). Falls back to the tree value in the
    degenerate case where the visited actions carry (numerically) no policy weight.
    """
    summary = out.search_tree.summary()
    w = jnp.where(summary.visit_counts > 0, out.action_weights, 0.0)
    w_sum = jnp.sum(w, axis=-1)
    value = jnp.sum(w * summary.qvalues, axis=-1) / jnp.maximum(w_sum, 1e-6)
    return jnp.where(w_sum > 1e-6, value, summary.value)


def train_reward(info: Any, cfg: Config) -> jax.Array:
    """reward_train = score_delta * reward_scale - death_penalty * died."""
    return (info.reward.astype(jnp.float32) * cfg.reward_scale
            - cfg.death_penalty * info.died.astype(jnp.float32))


def value_ends(info: Any, cfg: Config) -> jax.Array:
    """True where nothing after this transition counts for the value: game over or, with
    episodic_life, any death. The safety cuts (step limit, steps without eating) are not
    endings: the game is cut, not lost, so the value keeps bootstrapping through them (and the
    agent sees neither counter)."""
    over = info.terminated & ~info.truncated
    if cfg.episodic_life:
        over = over | info.died
    return over


def train_discount(info: Any, cfg: Config) -> jax.Array:
    return cfg.gamma * (1.0 - value_ends(info, cfg).astype(jnp.float32))


def evaluate(env: Any, apply_fn: ApplyFn, support: ValueSupport, params: Any, states: Any):
    """Network evaluation of a batch of env states -> (masked prior logits, value, legal)."""
    obs = jax.vmap(env.observe)(states)
    legal = jax.vmap(env.legal_actions)(states)
    policy_logits, value_logits = apply_fn(params, obs)
    return mask_logits(policy_logits, legal), support.decode(value_logits), legal


def make_recurrent_fn(env: Any, apply_fn: ApplyFn, support: ValueSupport, cfg: Config):
    """mctx RecurrentFn whose dynamics are the true (vmapped) env.step."""

    def recurrent_fn(params, rng_key, action, states):
        del rng_key  # env transitions are deterministic given the state's own key
        next_states, info = jax.vmap(env.step)(states, action.astype(jnp.int32))
        prior_logits, value, _ = evaluate(env, apply_fn, support, params, next_states)
        ends = value_ends(info, cfg)
        # Past a cut the tree keeps stepping the frozen state (reward 0, same state). No discount
        # there: every ply below it is worth exactly the cut state's value, instead of shrinking
        # by gamma per ply, which would let the search sense the cut the network cannot see.
        discount = jnp.where(states.terminated & ~ends, 1.0, train_discount(info, cfg))
        out = mctx.RecurrentFnOutput(
            reward=train_reward(info, cfg),
            discount=discount,
            prior_logits=prior_logits,
            value=jnp.where(ends, 0.0, value),
        )
        return out, next_states

    return recurrent_fn


def make_policy_fn(env: Any, apply_fn: ApplyFn, support: ValueSupport, cfg: Config):
    """Returns policy(params, key, states[B]) -> (mctx.PolicyOutput, masked prior logits, legal)."""
    recurrent_fn = make_recurrent_fn(env, apply_fn, support, cfg)

    def policy(params, key, states):
        prior_logits, value, legal = evaluate(env, apply_fn, support, params, states)
        root = mctx.RootFnOutput(prior_logits=prior_logits, value=value, embedding=states)
        out = mctx.gumbel_muzero_policy(
            params=params,
            rng_key=key,
            root=root,
            recurrent_fn=recurrent_fn,
            num_simulations=cfg.num_simulations,
            invalid_actions=~legal,
            qtransform=mctx.qtransform_completed_by_mix_value,
            max_num_considered_actions=cfg.max_considered,
            gumbel_scale=cfg.gumbel_scale,
        )
        return out, prior_logits, legal

    return policy


def make_search_fn(env: Any, apply_fn: ApplyFn, support: ValueSupport, cfg: Config):
    """Returns search(params, key, states[B]) -> SearchOutput (not jitted; jit the caller)."""
    policy = make_policy_fn(env, apply_fn, support, cfg)

    def search(params, key, states) -> SearchOutput:
        out, prior_logits, legal = policy(params, key, states)
        return SearchOutput(
            action=out.action.astype(jnp.int32),
            action_weights=out.action_weights.astype(jnp.float32),
            root_value=improved_policy_value(out).astype(jnp.float32),
            prior=jax.nn.softmax(prior_logits, axis=-1),
            legal=legal,
        )

    return search
