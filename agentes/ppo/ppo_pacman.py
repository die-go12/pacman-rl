"""ppo para el entorno propio de pacman (pacman_az), todo en jax y en la gpu.

adaptado de la implementacion de ppo de purejaxrl (lu et al., 2022,
https://github.com/luchris429/purejaxrl). los cambios principales son el reinicio
automatico de partidas, una red convolucional para la observacion de 31x28x35
y la mascara de acciones validas.

uso (desde la raiz del repo)
    python agentes/ppo/ppo_pacman.py --total-steps 20000000 --seeds 0 1 2 --ent-coef 0.05
--death-penalty X resta X de la recompensa escalada por cada vida perdida
durante el entrenamiento, sin alterar el puntaje del juego.
los resultados quedan en resultados/ppo/<fecha>_ent<coef>_seed<n>/
"""
import argparse
import csv
import json
import os
import sys
import tempfile
import time
from datetime import datetime
from typing import Any, NamedTuple

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import optax
from flax import serialization
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, RAIZ)
from pacman_az import env  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NUM_ACCIONES = 4

# hiperparametros por defecto, los mismos de purejaxrl salvo los marcados
CONFIG_BASE = {
    "TOTAL_TIMESTEPS": 5_000_000,
    "NUM_ENVS": 64,          # partidas en paralelo
    "NUM_STEPS": 128,        # pasos por partida antes de cada actualizacion
    "UPDATE_EPOCHS": 4,
    "NUM_MINIBATCHES": 4,
    "LR": 2.5e-4,
    "ANNEAL_LR": True,
    "GAMMA": 0.99,
    "GAE_LAMBDA": 0.95,
    "CLIP_EPS": 0.2,
    "ENT_COEF": 0.05,        # cambiado: con 0.01 convergia antes de tiempo en jumanji
    "VF_COEF": 0.5,
    "MAX_GRAD_NORM": 0.5,
    "REWARD_SCALE": 0.1,     # agregado: un punto vale 1 en vez de 10 para entrenar
    "DEATH_PENALTY": 0.0,
    "GHOST_REWARD_SCALE": 1.0,
    "EVAL_EPISODES": 64,
    "EVAL_MAX_PASOS": 10_000,
}


class ActorCritic(nn.Module):
    """red compartida convolucional con dos cabezas: politica (actor) y valor (critico)."""
    num_acciones: int

    @nn.compact
    def __call__(self, x, mascara):
        x = nn.relu(nn.Conv(32, (3, 3), kernel_init=orthogonal(np.sqrt(2)))(x))
        x = nn.relu(nn.Conv(32, (3, 3), strides=(2, 2), kernel_init=orthogonal(np.sqrt(2)))(x))
        x = x.reshape((*x.shape[:-3], -1))
        x = nn.relu(nn.Dense(256, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x))

        logits = nn.Dense(self.num_acciones, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(x)
        # acciones invalidas (chocar con una pared): probabilidad practicamente cero
        logits = jnp.where(mascara, logits, -1e9)
        pi = distrax.Categorical(logits=logits)

        v = nn.relu(nn.Dense(256, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x))
        valor = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v)
        return pi, jnp.squeeze(valor, axis=-1)


class Transition(NamedTuple):
    done: jnp.ndarray
    truncated: jnp.ndarray
    cut_value: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    estado: Any   # se guarda el estado y no la observacion: 31x28x35 floats por paso no caben en 4 gb


obs_v = jax.vmap(env.observe)
mascara_v = jax.vmap(env.legal_actions)


def reset_auto(estados, info, rng):
    """las partidas que terminaron vuelven a empezar, las demas siguen igual."""
    nuevos = jax.vmap(env.reset)(jax.random.split(rng, info.terminated.shape[0]))
    return jax.tree.map(
        lambda n, v: jnp.where(info.terminated.reshape((-1,) + (1,) * (v.ndim - 1)), n, v), nuevos, estados)


def compute_gae(transitions, last_value, gamma, gae_lambda):
    """Separa el fin real, el corte de seguridad y el limite del rollout.

    Los cortes conservan el valor del estado anterior al reinicio, pero nunca
    propagan ventajas de la partida nueva hacia la anterior.
    """
    def step(carry, transition):
        gae, next_value = carry
        reward, value, done, truncated, cut_value = transition
        terminal = done & ~truncated
        bootstrap = jnp.where(truncated, cut_value, next_value)
        delta = reward + gamma * jnp.where(terminal, 0.0, bootstrap) - value
        gae = delta + gamma * gae_lambda * jnp.where(done, 0.0, gae)
        return (gae, value), gae

    _, advantages = jax.lax.scan(
        step, (jnp.zeros_like(last_value), last_value),
        (transitions.reward, transitions.value, transitions.done,
         transitions.truncated, transitions.cut_value), reverse=True, unroll=16)
    return advantages, advantages + transitions.value


def policy_diagnostics(logratio, ratio, clip_eps):
    """Return logging-only approximate KL and clipping frequency."""
    approx_kl = ((ratio - 1.0) - logratio).mean()
    clip_fraction = (jnp.abs(ratio - 1.0) > clip_eps).mean()
    return approx_kl, clip_fraction


def explained_variance(targets, old_values):
    """Evaluate old rollout values; constant targets have undefined variance explained."""
    target_variance = jnp.var(targets)
    return jnp.where(target_variance > 0.0,
                     1.0 - jnp.var(targets - old_values) / target_variance, jnp.nan)


def collect_step_metrics(states, info):
    """Reduce los datos del paso sin almacenar observaciones ni historiales densos."""
    done = info.terminated
    ended_sum = lambda x: jnp.where(done, x, 0).sum()
    return {
        "episodios": done.sum(),
        "puntaje_suma": ended_sum(states.score),
        "nivel_suma": ended_sum(states.level),
        "puntos_restantes_suma": ended_sum(states.pellets_left),
        "vidas_restantes_suma": ended_sum(states.lives),
        "pasos_partida_suma": ended_sum(states.step),
        "muertes": info.died.sum(),
        "partidas_perdidas": (done & ~info.truncated).sum(),
        "cortes_sin_comer": (info.truncated & info.stalled).sum(),
        "cortes_limite_pasos": (info.truncated & ~info.stalled).sum(),
        "niveles_superados": info.level_cleared.sum(),
        "nivel_maximo": states.level.max(),
    }


def aggregate_episode_metrics(records):
    """Agrupa un rollout; los promedios usan solo partidas que finalizaron."""
    count = records["episodios"].sum()
    metric = {key: records[key].sum() for key in (
        "episodios", "muertes", "partidas_perdidas", "cortes_sin_comer",
        "cortes_limite_pasos", "niveles_superados")}
    for key, source in (("retorno", "puntaje_suma"), ("nivel", "nivel_suma"),
                        ("puntos_restantes", "puntos_restantes_suma"),
                        ("vidas_restantes", "vidas_restantes_suma"),
                        ("pasos_partida", "pasos_partida_suma")):
        metric[key] = jnp.where(count > 0, records[source].sum() / jnp.maximum(count, 1), jnp.nan)
    metric["nivel_maximo"] = records["nivel_maximo"].max()
    return metric


def parse_death_penalty(value):
    message = "La penalización por muerte debe ser finita, no negativa y representable en float32."
    try:
        penalty = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise argparse.ArgumentTypeError(message) from exc
    if not 0.0 <= penalty <= float(np.finfo(np.float32).max):
        raise argparse.ArgumentTypeError(message)
    return penalty


def parse_ghost_reward_scale(value):
    message = "El multiplicador de recompensa de fantasmas debe estar entre 0 y 1."
    try:
        scale = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise argparse.ArgumentTypeError(message) from exc
    if not 0.0 <= scale <= 1.0:
        raise argparse.ArgumentTypeError(message)
    return scale


def training_reward(info, reward_scale, death_penalty, ghost_reward_scale=1.0):
    """Ajusta los fantasmas y las muertes solo para el entrenamiento."""
    reward = info.reward
    if ghost_reward_scale != 1.0:
        # El entorno suma un punto de 0/10/50 y fantasmas en múltiplos de GHOST_POINTS.
        # El resto conserva el punto normal o de poder, incluso si hubo una muerte.
        pellet_reward = jnp.remainder(reward, env.GHOST_POINTS)
        ghost_reward = reward - pellet_reward
        reward = jnp.where(info.ghosts_eaten > 0, pellet_reward + ghost_reward_scale * ghost_reward, reward)
    scaled_reward = reward * reward_scale
    if death_penalty == 0.0:
        return scaled_reward
    return scaled_reward - death_penalty * info.died


def make_runner(config):
    """Inicializa y avanza PPO sin reiniciar el optimizador entre bloques."""
    death_penalty = config["DEATH_PENALTY"] = parse_death_penalty(config.get("DEATH_PENALTY", 0.0))
    ghost_scale = config["GHOST_REWARD_SCALE"] = parse_ghost_reward_scale(config.get("GHOST_REWARD_SCALE", 1.0))
    config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    config["MINIBATCH_SIZE"] = config["NUM_ENVS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    network = ActorCritic(NUM_ACCIONES)
    step_v = jax.vmap(env.step)

    def linear_schedule(count):
        frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
        return config["LR"] * frac

    def initialize(rng):
        rng, _rng, _rng_env = jax.random.split(rng, 3)
        e0 = env.reset(_rng_env)
        params = network.init(_rng, env.observe(e0), env.legal_actions(e0))
        lr = linear_schedule if config["ANNEAL_LR"] else config["LR"]
        tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(lr, eps=1e-5))
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)

        rng, _rng = jax.random.split(rng)
        estados = jax.vmap(env.reset)(jax.random.split(_rng, config["NUM_ENVS"]))
        rng, _rng = jax.random.split(rng)
        return train_state, estados, _rng

    def advance(runner_state, num_updates):
        def _update_step(runner_state, unused):
            def _env_step(runner_state, unused):
                train_state, estados, rng = runner_state
                rng, _rng, _rng_reset = jax.random.split(rng, 3)
                pi, value = network.apply(train_state.params, obs_v(estados), mascara_v(estados))
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)

                siguientes, info = step_v(estados, action)
                # El valor del corte se calcula ANTES del reinicio. En pasos normales
                # se reutiliza el valor del siguiente paso, sin otra pasada por la red.
                cut_value = jax.lax.cond(
                    jnp.any(info.truncated),
                    lambda: network.apply(train_state.params, obs_v(siguientes), mascara_v(siguientes))[1],
                    lambda: jnp.zeros_like(value))
                registro = collect_step_metrics(siguientes, info)
                reward = training_reward(info, config["REWARD_SCALE"], death_penalty, ghost_scale)
                transition = Transition(info.terminated, info.truncated, cut_value, action, value,
                                        reward, log_prob, estados)
                siguientes = reset_auto(siguientes, info, _rng_reset)
                return (train_state, siguientes, rng), (transition, registro)

            runner_state, (traj_batch, registro) = jax.lax.scan(_env_step, runner_state, None, config["NUM_STEPS"])

            # El ultimo valor solo corresponde a transiciones sin reinicio.
            train_state, estados, rng = runner_state
            _, last_val = network.apply(train_state.params, obs_v(estados), mascara_v(estados))
            advantages, targets = compute_gae(traj_batch, last_val, config["GAMMA"], config["GAE_LAMBDA"])
            variance_explained = explained_variance(targets, traj_batch.value)

            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    traj_batch, gae, targets = batch_info
                    obs, mascara = obs_v(traj_batch.estado), mascara_v(traj_batch.estado)

                    def _loss_fn(params):
                        pi, value = network.apply(params, obs, mascara)
                        log_prob = pi.log_prob(traj_batch.action)

                        # perdida del critico, tambien recortada como en purejaxrl
                        value_clipped = traj_batch.value + (value - traj_batch.value).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_loss = 0.5 * jnp.maximum(jnp.square(value - targets), jnp.square(value_clipped - targets)).mean()

                        # perdida del actor: el objetivo recortado (clipped) de ppo
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae_n = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor = -jnp.minimum(ratio * gae_n,
                                                  jnp.clip(ratio, 1 - config["CLIP_EPS"], 1 + config["CLIP_EPS"]) * gae_n).mean()
                        entropy = pi.entropy().mean()
                        total = loss_actor + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
                        approx_kl, clip_fraction = policy_diagnostics(
                            log_prob - traj_batch.log_prob, ratio, config["CLIP_EPS"])
                        return total, (value_loss, loss_actor, entropy, approx_kl, clip_fraction)

                    (total, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.params)
                    return train_state.apply_gradients(grads=grads), (total, *aux)

                train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                batch_size = config["MINIBATCH_SIZE"] * config["NUM_MINIBATCHES"]
                permutation = jax.random.permutation(_rng, batch_size)
                batch = jax.tree_util.tree_map(lambda x: x.reshape((batch_size,) + x.shape[2:]),
                                               (traj_batch, advantages, targets))
                batch = jax.tree_util.tree_map(lambda x: jnp.take(x, permutation, axis=0), batch)
                minibatches = jax.tree_util.tree_map(
                    lambda x: x.reshape([config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])), batch)
                train_state, losses = jax.lax.scan(_update_minbatch, train_state, minibatches)
                return (train_state, traj_batch, advantages, targets, rng), losses

            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, losses = jax.lax.scan(_update_epoch, update_state, None, config["UPDATE_EPOCHS"])
            train_state, rng = update_state[0], update_state[-1]

            metric = aggregate_episode_metrics(registro)
            metric.update({
                "perdida_valor": losses[1].mean(),
                "perdida_actor": losses[2].mean(),
                "entropia": losses[3].mean(),
                "approx_kl": losses[4].mean(),
                "clip_fraction": losses[5].mean(),
                "explained_variance": variance_explained,
            })
            return (train_state, estados, rng), metric

        return jax.lax.scan(_update_step, runner_state, None, num_updates)

    return initialize, advance


def make_train(config):
    initialize, advance = make_runner(config)

    def train(rng):
        runner_state, metrics = advance(initialize(rng), config["NUM_UPDATES"])
        return {"params": runner_state[0].params, "metrics": metrics}

    return train


def politica(params, greedy=True):
    """politica(estado, key) -> accion, la firma que usan visor.py y la evaluacion comun."""
    network = ActorCritic(NUM_ACCIONES)

    def elegir(estado, key):
        pi, _ = network.apply(params, env.observe(estado), env.legal_actions(estado))
        return (jnp.argmax(pi.logits) if greedy else pi.sample(seed=key)).astype(jnp.int32)

    return elegir


def evaluar_detallado(params, rng, episodios, greedy=True, max_pasos=10_000):
    """Evalua sin entrenar y distingue derrotas, cortes del entorno y limite de evaluacion."""
    elegir = jax.vmap(politica(params, greedy))

    @jax.jit
    def run(rng):
        rng, _rng = jax.random.split(rng)
        estados = jax.vmap(env.reset)(jax.random.split(_rng, episodios))

        def paso(carry, unused):
            estados, rng = carry
            rng, _rng = jax.random.split(rng)
            estados, _ = jax.vmap(env.step)(estados, elegir(estados, jax.random.split(_rng, episodios)))
            return (estados, rng), None

        (estados, _), _ = jax.lax.scan(paso, (estados, rng), None, max_pasos)
        stalled = estados.truncated & (estados.since_pellet >= env.STALL_STEPS)
        return {
            "puntaje": estados.score,
            "nivel": estados.level,
            "terminada": estados.terminated & ~estados.truncated,
            "corte_sin_comer": stalled,
            "corte_limite_entorno": estados.truncated & ~stalled,
            "corte_limite_evaluacion": ~estados.terminated,
            "puntos_restantes": estados.pellets_left,
            "vidas_restantes": estados.lives,
            "muertes": env.START_LIVES - estados.lives,
            "pasos": estados.step,
        }

    return run(rng)


def evaluar(params, rng, episodios, greedy=True, max_pasos=10_000):
    """Interfaz compatible: puntaje, nivel y derrota real; un corte no es partida completa."""
    data = evaluar_detallado(params, rng, episodios, greedy, max_pasos)
    return data["puntaje"], data["nivel"], data["terminada"]


def guardar_resultados(config, out, seed, segundos):
    death_penalty = parse_death_penalty(config.get("DEATH_PENALTY", 0.0))
    config = dict(config, DEATH_PENALTY=death_penalty)
    nombre = datetime.now().strftime("%Y-%m-%d_%H%M%S") + f"_ent{config['ENT_COEF']}_seed{seed}"
    if death_penalty > 0.0:
        nombre += f"_death{death_penalty:g}"
    base = os.path.join(RAIZ, "resultados", "ppo")
    os.makedirs(base, exist_ok=True)
    carpeta = tempfile.mkdtemp(prefix=nombre + "_", dir=base)

    m = jax.tree_util.tree_map(np.asarray, out["metrics"])
    pasos = (np.arange(len(m["retorno"])) + 1) * config["NUM_ENVS"] * config["NUM_STEPS"]
    np.savez(os.path.join(carpeta, "metricas.npz"), pasos=pasos, **m)
    with open(os.path.join(carpeta, "params.msgpack"), "wb") as f:
        f.write(serialization.to_bytes(out["params"]))
    # formato comun para comparar algoritmos: una fila por actualizacion con partidas terminadas
    diagnostic_columns = ["muertes", "partidas_perdidas", "cortes_sin_comer", "cortes_limite_pasos",
                          "niveles_superados", "nivel_maximo", "puntos_restantes", "vidas_restantes", "pasos_partida"]
    with open(os.path.join(carpeta, "metricas.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["algoritmo", "semilla", "pasos_entorno", "puntaje", "partidas"] + diagnostic_columns)
        for i, (p, r, n) in enumerate(zip(pasos, m["retorno"], m["episodios"])):
            if n > 0:
                w.writerow(["ppo", seed, int(p), round(float(r), 1), int(n)]
                           + [m[key][i].item() for key in diagnostic_columns])

    actual_steps = int(pasos[-1]) if len(pasos) else 0
    resumen = {"seed": seed, "segundos_entrenamiento": round(segundos, 1),
               "pasos_entrenamiento_reales": actual_steps,
               "pasos_por_segundo": round(actual_steps / segundos)}
    ended = int(m["episodios"].sum())
    diagnostico = {key: int(m[key].sum()) for key in (
        "episodios", "muertes", "partidas_perdidas", "cortes_sin_comer", "cortes_limite_pasos", "niveles_superados")}
    diagnostico["nivel_maximo"] = int(m["nivel_maximo"].max())
    for key in ("puntos_restantes", "vidas_restantes", "pasos_partida"):
        diagnostico[key + "_medios"] = float(np.nansum(m[key] * m["episodios"]) / ended) if ended else None
    resumen["diagnostico_entrenamiento"] = diagnostico
    evaluation_rows = []
    for greedy in (True, False):
        data = jax.tree_util.tree_map(np.asarray, evaluar_detallado(
            out["params"], jax.random.PRNGKey(1000 + seed), config["EVAL_EPISODES"], greedy, config["EVAL_MAX_PASOS"]))
        puntaje, nivel, ok = data["puntaje"], data["nivel"], data["terminada"]
        clave = "eval_greedy" if greedy else "eval_estocastica"
        resumen[clave] = {"puntaje_medio": float(puntaje.mean()), "puntaje_std": float(puntaje.std()),
                          "puntaje_max": float(puntaje.max()), "nivel_medio": float(nivel.mean()),
                          "nivel_maximo": int(nivel.max()), "partidas_nivel_2": int((nivel >= 2).sum()),
                          "partidas_terminadas": int(ok.sum())}
        for key in ("corte_sin_comer", "corte_limite_entorno", "corte_limite_evaluacion"):
            resumen[clave][key] = int(data[key].sum())
        for key in ("puntos_restantes", "vidas_restantes", "muertes", "pasos"):
            resumen[clave][key + "_medios"] = float(data[key].mean())
        for i in range(len(puntaje)):
            evaluation_rows.append({"modo": clave, "partida": i,
                                    **{key: value[i].item() for key, value in data.items()}})

    with open(os.path.join(carpeta, "evaluacion.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(evaluation_rows[0]))
        writer.writeheader()
        writer.writerows(evaluation_rows)

    with open(os.path.join(carpeta, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(carpeta, "resumen.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2)

    # curva de aprendizaje: puntaje medio de las partidas que terminaron en cada actualizacion
    ret = m["retorno"]
    validos = ~np.isnan(ret)
    ventana = 20
    suave = np.convolve(ret[validos], np.ones(ventana) / ventana, mode="valid") if validos.sum() > ventana else ret[validos]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(pasos[validos], ret[validos], alpha=0.3, label="por actualizacion")
    ax[0].plot(pasos[validos][len(pasos[validos]) - len(suave):], suave, label=f"media movil ({ventana})")
    ax[0].set_xlabel("pasos de entorno")
    ax[0].set_ylabel("puntaje por partida")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[1].plot(pasos, m["entropia"])
    ax[1].set_xlabel("pasos de entorno")
    ax[1].set_ylabel("entropia de la politica")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta, "curva_aprendizaje.png"), dpi=150)
    plt.close(fig)
    return carpeta, resumen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ppo en el entorno propio de pacman")
    parser.add_argument("--total-steps", type=int, default=CONFIG_BASE["TOTAL_TIMESTEPS"])
    parser.add_argument("--num-envs", type=int, default=CONFIG_BASE["NUM_ENVS"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--ent-coef", type=float, default=CONFIG_BASE["ENT_COEF"],
                        help="peso de la entropia en la perdida, mas alto = mas exploracion")
    parser.add_argument("--death-penalty", type=parse_death_penalty, default=CONFIG_BASE["DEATH_PENALTY"],
                        help="penalización por vida perdida, en unidades de recompensa escalada (por defecto: 0)")
    parser.add_argument("--video", action="store_true", help="graba una partida greedy al terminar (visor.py)")
    args = parser.parse_args()

    print("dispositivo:", jax.devices()[0])
    for seed in args.seeds:
        config = dict(CONFIG_BASE, TOTAL_TIMESTEPS=args.total_steps, NUM_ENVS=args.num_envs,
                      ENT_COEF=args.ent_coef, DEATH_PENALTY=args.death_penalty)
        train_jit = jax.jit(make_train(config))
        t0 = time.time()
        out = train_jit(jax.random.PRNGKey(seed))
        jax.block_until_ready(out["metrics"]["retorno"])
        segundos = time.time() - t0  # incluye la compilacion
        carpeta, resumen = guardar_resultados(config, out, seed, segundos)
        print(f"seed {seed}: {segundos:.0f} s | greedy {resumen['eval_greedy']['puntaje_medio']:.0f} "
              f"| estocastica {resumen['eval_estocastica']['puntaje_medio']:.0f} | {carpeta}")
        if args.video:
            from visor import grabar_partida
            grabar_partida(politica(out["params"]), os.path.join(carpeta, "partida.mp4"), seed=seed)
