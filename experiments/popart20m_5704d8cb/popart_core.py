"""Isolated, output-preserving PopArt adapter for the preserved episodic-life PPO.

Only private loaded functions are transformed. Native environment, reward, GAE,
optimizer and actor math are reused. Full checkpoints remain normalized training
states; evaluation callbacks and final params.msgpack receive raw-head parameters.
"""
import hashlib
import inspect
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.core import FrozenDict, freeze, unfreeze
from flax.training.train_state import TrainState

from ppo import episodic_life_experiment as episodic


class PopArtTrainState(TrainState):
    popart_mu: jax.Array
    popart_nu: jax.Array
    popart_sigma: jax.Array
    popart_updates: jax.Array


def adapter_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _settings(beta, std_min, std_max):
    if not all(math.isfinite(x) for x in (beta, std_min, std_max)):
        raise ValueError('PopArt settings must be finite.')
    if not 0 < beta <= 1 or not 0 < std_min <= std_max:
        raise ValueError('Require0<beta<=1 and0<std_min<=std_max.')


def _config(config, beta, std_min, std_max):
    expected = dict(POPART_ENABLED=True, POPART_BETA=beta, POPART_STD_MIN=std_min,
        POPART_STD_MAX=std_max, POPART_ADAM_MOMENTS='unchanged', POPART_ADAPTER_SHA256=adapter_sha256())
    if any(config.get(name) != value for name, value in expected.items()):
        raise ValueError('PopArt configuration must match the enabled, pinned adapter settings.')


def _head_copy(params):
    copied = unfreeze(params)
    try:
        head = copied['params']['Dense_3']
        if head['kernel'].ndim != 2 or head['kernel'].shape[-1] != 1 or head['bias'].shape != (1,):
            raise ValueError('Dense_3 must be a scalar linear value head.')
    except (KeyError, TypeError) as exc:
        raise ValueError('Missing original Dense_3 value head.') from exc
    return copied, head


def _same_container(params, copied):
    return freeze(copied) if isinstance(params, FrozenDict) else copied


def raw_value(normalized, state):
    """Original scaled-reward return units, not unscaled environment score."""
    return state.popart_sigma * normalized + state.popart_mu


def update_popart(state, raw_targets, beta=.001, std_min=1e-4, std_max=1e6):
    """One batch-mean EMA and final-head compensation; never touch Adam or its step."""
    targets = jax.lax.stop_gradient(jnp.asarray(raw_targets, jnp.float32))
    mu = state.popart_mu + beta * (targets.mean() - state.popart_mu)
    nu = state.popart_nu + beta * (jnp.square(targets).mean() - state.popart_nu)
    sigma = jnp.sqrt(jnp.clip(nu - jnp.square(mu), std_min**2, std_max**2))
    mu, nu, sigma = jax.tree.map(jax.lax.stop_gradient, (mu, nu, sigma))
    params, head = _head_copy(state.params)
    head['kernel'] = head['kernel'] * (state.popart_sigma / sigma)
    head['bias'] = (state.popart_sigma * head['bias'] + state.popart_mu - mu) / sigma
    return state.replace(params=_same_container(state.params, params), popart_mu=mu, popart_nu=nu,
        popart_sigma=sigma, popart_updates=state.popart_updates + jnp.int32(1))


def normalized_value_loss(predicted, old_raw, targets_raw, mu, sigma, raw_clip_epsilon):
    """Native clipped half-MSE, with old rollout values expressed under NEW statistics."""
    old = (old_raw - mu) / sigma
    targets = (targets_raw - mu) / sigma
    epsilon = raw_clip_epsilon / sigma
    clipped = old + jnp.clip(predicted - old, -epsilon, epsilon)
    return .5 * jnp.maximum(jnp.square(predicted - targets), jnp.square(clipped - targets)).mean()


def to_raw_params(train_state):
    """Convert only the value head for inference; do not resume training from this export."""
    if not hasattr(train_state, 'popart_mu'):
        return train_state.params
    params, head = _head_copy(train_state.params)
    head['kernel'] = train_state.popart_sigma * head['kernel']
    head['bias'] = train_state.popart_sigma * head['bias'] + train_state.popart_mu
    return _same_container(train_state.params, params)


def _validate_stats(values, config, updates):
    names = ('popart_mu', 'popart_nu', 'popart_sigma', 'popart_updates')
    try:
        arrays = {name: np.asarray(values[name]) for name in names}
    except KeyError as exc:
        raise ValueError('Checkpoint lacks normalized PopArt training statistics.') from exc
    if any(value.shape != () or not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError('PopArt statistics must be finite scalars.')
    count = arrays['popart_updates']
    if count.dtype.kind not in 'iu' or int(count) != updates or updates < 0:
        raise ValueError('PopArt counter must equal the completed PPO updates.')
    lower, upper = (float(np.float32(config[name])) for name in ('POPART_STD_MIN', 'POPART_STD_MAX'))
    if not lower <= float(arrays['popart_sigma']) <= upper or float(arrays['popart_nu']) < 0:
        raise ValueError('PopArt scale/second moment is outside its finite positive contract.')
    return {name: int(value) if name == 'popart_updates' else float(value) for name, value in arrays.items()}


def raw_params_from_checkpoint(path):
    """Read one full checkpoint on host and return compatible raw params plus statistics."""
    payload = serialization.msgpack_restore(Path(path).read_bytes())
    config, updates = payload['config'], payload['updates']
    _settings(config['POPART_BETA'], config['POPART_STD_MIN'], config['POPART_STD_MAX'])
    _config(config, config['POPART_BETA'], config['POPART_STD_MIN'], config['POPART_STD_MAX'])
    state = payload['runner']['0']
    metadata = _validate_stats(state, config, updates)
    if int(state['step']) != updates * config['UPDATE_EPOCHS'] * config['NUM_MINIBATCHES']:
        raise ValueError('Optimizer counter does not match the completed training budget.')
    params, head = _head_copy(state['params'])
    sigma, mu = np.float32(metadata['popart_sigma']), np.float32(metadata['popart_mu'])
    head['kernel'] = sigma * np.asarray(head['kernel'])
    head['bias'] = sigma * np.asarray(head['bias']) + mu
    metadata.update(updates=updates, optimizer_step=int(state['step']), parameter_format='raw_value_head',
                    checkpoint_format='normalized_head_with_popart_stats', adam_moments='unchanged')
    return _same_container(state['params'], params), metadata


def _replace(source, before, after, count=1):
    actual = source.count(before)
    if actual != count:
        raise ValueError(f'Native source seam drift: expected{count} anchors, found{actual}: {before[:80]}')
    return source.replace(before, after)


def isolated_modules(enabled=True, beta=.001, std_min=1e-4, std_max=1e6):
    """Reuse native math with checked in-memory seams, never edit shared modules/files."""
    if not enabled:
        return episodic.isolated_modules(True)
    _settings(beta, std_min, std_max)
    core, runner = episodic.isolated_modules(True)
    namespace = dict(PopArtTrainState=PopArtTrainState, raw_value=raw_value,
        normalized_value_loss=normalized_value_loss,
        _popart_update=lambda state, targets: update_popart(state, targets, beta, std_min, std_max))
    core.__dict__.update(namespace)
    source = inspect.getsource(core.make_runner)
    source = _replace(source, 'train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)',
        'train_state = PopArtTrainState.create(apply_fn=network.apply, params=params, tx=tx, '
        'popart_mu=jnp.float32(0), popart_nu=jnp.float32(1), popart_sigma=jnp.float32(1), popart_updates=jnp.int32(0))')
    source = _replace(source,
        'pi, value = network.apply(train_state.params, obs_v(estados), mascara_v(estados))',
        'pi, value = network.apply(train_state.params, obs_v(estados), mascara_v(estados))\n'
        '                value = raw_value(value, train_state)')
    source = _replace(source,
        'lambda: network.apply(train_state.params, obs_v(siguientes), mascara_v(siguientes))[1]',
        'lambda: raw_value(network.apply(train_state.params, obs_v(siguientes), mascara_v(siguientes))[1], train_state)')
    source = _replace(source,
        '_, last_val = network.apply(train_state.params, obs_v(estados), mascara_v(estados))',
        '_, last_val = network.apply(train_state.params, obs_v(estados), mascara_v(estados))\n'
        '            last_val = raw_value(last_val, train_state)')
    source = _replace(source, 'variance_explained = explained_variance(targets, traj_batch.value)',
        'variance_explained = explained_variance(targets, traj_batch.value)\n'
        '            train_state = _popart_update(train_state, targets)')
    source = _replace(source,
        'value_clipped = traj_batch.value + (value - traj_batch.value).clip(-config["CLIP_EPS"], config["CLIP_EPS"])\n'
        '                        value_loss = 0.5 * jnp.maximum(jnp.square(value - targets), jnp.square(value_clipped - targets)).mean()',
        'value_loss = normalized_value_loss(value, traj_batch.value, targets, train_state.popart_mu, '
        'train_state.popart_sigma, config["CLIP_EPS"])')
    source = _replace(source,
        'return train_state.apply_gradients(grads=grads), (total, *aux)',
        'grad_norm = optax.global_norm(grads)\n'
        '                    clip_factor = jnp.minimum(1., config["MAX_GRAD_NORM"] / jnp.maximum(grad_norm, 1e-12))\n'
        '                    return train_state.apply_gradients(grads=grads), (total, *aux, grad_norm, clip_factor)')
    source = _replace(source, '"explained_variance": variance_explained,',
        '"explained_variance": variance_explained,\n'
        '                "popart_mu": train_state.popart_mu, "popart_nu": train_state.popart_nu,\n'
        '                "popart_sigma": train_state.popart_sigma, "popart_updates": train_state.popart_updates,\n'
        '                "raw_equivalent_value_loss": losses[1].mean() * jnp.square(train_state.popart_sigma),\n'
        '                "normalized_value_clip_epsilon": config["CLIP_EPS"] / train_state.popart_sigma,\n'
        '                "total_grad_norm": losses[6].mean(), "global_clip_factor": losses[7].mean(),')
    exec(compile(source, str(Path(__file__)) + ':native_make_runner', 'exec'), core.__dict__)
    native_make_runner = core.make_runner
    def make_runner(config):
        _config(config, beta, std_min, std_max)
        return native_make_runner(config)
    core.make_runner = make_runner
    core.to_raw_params = to_raw_params
    source = inspect.getsource(runner.run_experiment)
    source = _replace(source, 'runner[0].params, config, updates, seconds',
                      'ppo.to_raw_params(runner[0]), config, updates, seconds', count=2)
    source = _replace(source, 'serialization.to_bytes(jax.device_get(runner[0].params))',
                      'serialization.to_bytes(jax.device_get(ppo.to_raw_params(runner[0])))')
    exec(compile(source, str(Path(__file__)) + ':native_checkpoint_runner', 'exec'), runner.__dict__)
    native_load = runner.load_checkpoint
    def load_checkpoint(path, template, config, updates):
        _config(config, beta, std_min, std_max)
        try:
            restored, seconds = native_load(path, template, config, updates)
        except (KeyError, AttributeError) as exc:
            raise ValueError('Checkpoint is incompatible with normalized PopArt training state.') from exc
        _validate_stats({name: getattr(restored[0], name) for name in
            ('popart_mu', 'popart_nu', 'popart_sigma', 'popart_updates')}, config, updates)
        return restored, seconds
    runner.load_checkpoint = load_checkpoint
    return core, runner
