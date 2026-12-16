"""Batched self-play segments (lax.scan over T steps, B envs, auto-reset) + TD(lambda) targets."""

from __future__ import annotations

from typing import Any

import flax.struct
import jax
import jax.numpy as jnp

from agentes.gumbel.config import Config
from agentes.gumbel.network import ValueSupport
from agentes.gumbel.replay import ReplayItem, flatten_time_batch
from agentes.gumbel.search import ApplyFn, evaluate, make_search_fn, train_discount, train_reward, value_ends


@flax.struct.dataclass
class ActorState:
    env_state: Any        # EnvState [B]
    ep_score: jax.Array   # f32 [B] running game score of the current episode
    ep_length: jax.Array  # i32 [B]
    ep_level: jax.Array   # i32 [B] level reached (1 + level clears)
    ep_ghosts: jax.Array  # i32 [B]


@flax.struct.dataclass
class EpisodeStats:
    """Aggregates over episodes that finished during one segment."""

    count: jax.Array
    score_sum: jax.Array
    score_max: jax.Array   # -inf when no episode finished
    length_sum: jax.Array
    level_sum: jax.Array
    ghosts_sum: jax.Array

    @classmethod
    def zeros(cls) -> "EpisodeStats":
        z = jnp.float32(0.0)
        return cls(count=jnp.int32(0), score_sum=z, score_max=jnp.float32(-jnp.inf),
                   length_sum=z, level_sum=z, ghosts_sum=z)


@flax.struct.dataclass
class Transition:
    state: Any               # EnvState before the action
    legal: jax.Array         # bool [A]
    policy: jax.Array        # f32 [A] MCTS action_weights
    reward: jax.Array        # f32 reward_train
    discount: jax.Array      # f32 gamma, 0 where the game ended for the value (search.value_ends)
    root_value: jax.Array    # f32 root value of the improved search policy
    cut: jax.Array           # bool: a safety cut (step limit, steps without eating) ended the
                             # game here, not a loss (see td_lambda_returns)


@flax.struct.dataclass
class SegmentOutput:
    items: ReplayItem        # [T*B] ready for the replay buffer
    stats: EpisodeStats
    frames: dict             # export frames, every leaf [G, T, ...]
    root_value_mean: jax.Array


def _tree_where(mask: jax.Array, on_true: Any, on_false: Any) -> Any:
    def pick(a, b):
        m = mask.reshape(mask.shape + (1,) * (a.ndim - mask.ndim))
        return jnp.where(m, a, b)

    return jax.tree_util.tree_map(pick, on_true, on_false)


def init_actor(env: Any, key: jax.Array, num_envs: int) -> ActorState:
    states = jax.vmap(env.reset)(jax.random.split(key, num_envs))
    return ActorState(
        env_state=states,
        ep_score=jnp.zeros((num_envs,), jnp.float32),
        ep_length=jnp.zeros((num_envs,), jnp.int32),
        ep_level=jnp.ones((num_envs,), jnp.int32),
        ep_ghosts=jnp.zeros((num_envs,), jnp.int32),
    )


def td_lambda_returns(rewards: jax.Array, discounts: jax.Array, values: jax.Array,
                      bootstrap: jax.Array, lam: float, cut: jax.Array | None = None) -> jax.Array:
    """TD(lambda) returns over [T, B].

    values[t] estimates V(s_t) (improved-policy root values); bootstrap estimates V(s_T).
    G_t = r_t + d_t * ((1 - lam) * V(s_{t+1}) + lam * G_{t+1}),  G_T = V(s_T).
    d_t = 0 at terminal transitions, so nothing leaks across episode boundaries.
    cut[t] marks a game cut at t by a safety cut (MAX_STEPS, or STALL_STEPS without eating):
    what would have followed is unknown and s_{t+1} already belongs to the next game, so
    G_t = V(s_t), the search's own estimate.
    """
    next_values = jnp.concatenate([values[1:], bootstrap[None]], axis=0)
    if cut is None:
        cut = jnp.zeros(rewards.shape, jnp.bool_)

    def body(acc, x):
        r, d, v, v_next, c = x
        g = jnp.where(c, v, r + d * ((1.0 - lam) * v_next + lam * acc))
        return g, g

    _, returns = jax.lax.scan(body, bootstrap, (rewards, discounts, values, next_values, cut),
                              reverse=True)
    return returns


def make_selfplay_fn(env: Any, apply_fn: ApplyFn, support: ValueSupport, cfg: Config):
    """Returns selfplay(params, actor, key) -> (actor, SegmentOutput). Jit the result."""
    search = make_search_fn(env, apply_fn, support, cfg)
    num_envs, num_export = cfg.num_envs, cfg.export_games

    def body(carry, key, params):
        actor, stats = carry
        k_search, k_reset = jax.random.split(key)
        states = actor.env_state
        out = search(params, k_search, states)
        next_states, info = jax.vmap(env.step)(states, out.action)
        done = info.terminated.astype(jnp.bool_)

        score = actor.ep_score + info.reward.astype(jnp.float32)
        length = actor.ep_length + 1
        level = actor.ep_level + info.level_cleared.astype(jnp.int32)
        ghosts = actor.ep_ghosts + info.ghosts_eaten.astype(jnp.int32)
        donef = done.astype(jnp.float32)
        stats = EpisodeStats(
            count=stats.count + jnp.sum(done, dtype=jnp.int32),
            score_sum=stats.score_sum + jnp.sum(score * donef),
            score_max=jnp.maximum(stats.score_max, jnp.max(jnp.where(done, score, -jnp.inf))),
            length_sum=stats.length_sum + jnp.sum(length * donef),
            level_sum=stats.level_sum + jnp.sum(level * donef),
            ghosts_sum=stats.ghosts_sum + jnp.sum(ghosts * donef),
        )

        fresh = jax.vmap(env.reset)(jax.random.split(k_reset, num_envs))
        actor = ActorState(
            env_state=_tree_where(done, fresh, next_states),
            ep_score=jnp.where(done, 0.0, score),
            ep_length=jnp.where(done, 0, length),
            ep_level=jnp.where(done, 1, level),
            ep_ghosts=jnp.where(done, 0, ghosts),
        )

        transition = Transition(
            state=states, legal=out.legal, policy=out.action_weights,
            reward=train_reward(info, cfg), discount=train_discount(info, cfg),
            root_value=out.root_value, cut=info.truncated & ~value_ends(info, cfg),
        )
        head = lambda x: x[:num_export]  # noqa: E731
        frame = dict(jax.vmap(env.render_fields)(jax.tree_util.tree_map(head, states)))
        frame.update(
            action=head(out.action), policy=head(out.action_weights), prior=head(out.prior),
            value=head(out.root_value), reward=head(info.reward.astype(jnp.float32)),
            done=head(done), legal=head(out.legal), truncated=head(info.truncated.astype(jnp.bool_)),
            # Envs without a steps-without-eating cut (no info.stalled) never stall.
            stalled=head(getattr(info, "stalled", jnp.zeros_like(info.truncated)).astype(jnp.bool_)),
        )
        return (actor, stats), (transition, frame)

    def selfplay(params, actor: ActorState, key: jax.Array):
        keys = jax.random.split(key, cfg.unroll)
        (actor, stats), (traj, frames) = jax.lax.scan(
            lambda c, k: body(c, k, params), (actor, EpisodeStats.zeros()), keys)
        _, bootstrap, _ = evaluate(env, apply_fn, support, params, actor.env_state)
        targets = td_lambda_returns(traj.reward, traj.discount, traj.root_value,
                                    bootstrap, cfg.td_lambda, traj.cut)
        items = flatten_time_batch(ReplayItem(
            state=traj.state, legal=traj.legal, policy=traj.policy, value=targets))
        frames = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), frames)
        return actor, SegmentOutput(items=items, stats=stats, frames=frames,
                                    root_value_mean=jnp.mean(traj.root_value))

    return selfplay
