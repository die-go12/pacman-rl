import jax
import optax
import pickle
from time import perf_counter

from pathlib import Path
from flax import serialization
from statistics import median, stdev
from pacman_az import env
from dqn.dqn_network import QNetwork
from dqn.dqn_policy import select_action
from dqn.replay_buffer import ReplayBuffer
from dqn.dqn_training import train_step, sync_target_network


# Configuración inicial para comprobar el entrenamiento.
TOTAL_STEPS = 10000
BUFFER_CAPACITY = 5000
BATCH_SIZE = 32
GAMMA = 0.99
LEARNING_RATE = 1e-4
UPDATE_EVERY = 4
TARGET_SYNC_EVERY = 250

# Configuración de exploración epsilon-greedy.
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 100_000

# Guardar un checkpoint cada n movimientos.
CHECKPOINT_EVERY = 10000

# Carpeta compartida para modelos y checkpoints.
model_dir = Path(__file__).resolve().parent / "models" / "prueba_gpu_10000_buffer5000"
model_dir.mkdir(parents=True, exist_ok=True)


# Inicializar el entorno y las claves aleatorias.
key = jax.random.PRNGKey(0)
state = env.reset(jax.random.PRNGKey(1))

# Crear la red Q e inicializar sus parámetros.
network = QNetwork()
obs = env.observe(state)[None, ...]

online = network.init(jax.random.PRNGKey(2), obs)
target = sync_target_network(online)

# Configurar el optimizador Adam y la memoria.
optimizer = optax.adam(LEARNING_RATE)
optimizer_state = optimizer.init(online)
buffer = ReplayBuffer(BUFFER_CAPACITY)

# Compilar las operaciones principales para acelerar ejecuciones posteriores.
environment_step = jax.jit(env.step)
predict = jax.jit(network.apply)
select_action = jax.jit(select_action)
observe = jax.jit(env.observe)
legal_actions = jax.jit(env.legal_actions)

def update(params, target_params, opt_state, batch):
    """Ejecuta una actualización DQN utilizando un mini-batch."""
    return train_step(
        params, target_params, opt_state,
        optimizer, network, batch, GAMMA
    )

update = jax.jit(update)

# Contadores para registrar el avance de la prueba.
updates = 0
total_reward = 0.0
last_loss = None

# Métricas de rendimiento por episodio.
episode_reward = 0.0
episode_steps = 0
completed_episodes = 0

# Recuperar un entrenamiento anterior, si existe.
start_step = 1
checkpoint_path = model_dir / "checkpoint.pkl"

if checkpoint_path.exists():

    # Cargar únicamente checkpoints generados por este proyecto.
    with open(checkpoint_path, "rb") as archivo:
        checkpoint = pickle.load(archivo)

    saved_step = int(checkpoint["step"])

    if saved_step >= TOTAL_STEPS:
        raise ValueError(
            f"El checkpoint ya llegó al paso {saved_step}. "
            "Para iniciar otro entrenamiento, renombra o mueve el checkpoint."
        )

    # Restaurar las redes y el optimizador.
    online = checkpoint["online"]
    target = checkpoint["target"]
    optimizer_state = checkpoint["optimizer_state"]

    # Restaurar el entorno y la memoria de experiencias.
    buffer = checkpoint["buffer"]
    state = checkpoint["state"]
    key = checkpoint["key"]

    # Recuperar los contadores y métricas.
    updates = checkpoint["updates"]
    total_reward = checkpoint["total_reward"]
    episode_reward = checkpoint["episode_reward"]
    episode_steps = checkpoint["episode_steps"]
    completed_episodes = checkpoint["completed_episodes"]
    last_loss = checkpoint["last_loss"]

    # Continuar desde el siguiente movimiento.
    start_step = saved_step + 1

    print(f"Entrenamiento recuperado desde el paso {saved_step}.")

# Iniciar medición del tiempo de entrenamiento.
inicio = perf_counter()

for step_count in range(start_step, TOTAL_STEPS + 1):

    # Reducir epsilon linealmente para favorecer la explotación.
    epsilon = max(
        EPSILON_END,
        EPSILON_START
        - (EPSILON_START - EPSILON_END)
        * (step_count - 1) / EPSILON_DECAY_STEPS
    )

    # Obtener la observación y las acciones legales.
    obs = observe(state)
    legal = legal_actions(state)

    # Calcular los valores Q y seleccionar una acción.
    q_values = predict(online, obs[None, ...])[0]
    key, action = select_action(key, q_values, legal, epsilon)

    # Ejecutar el movimiento en Pac-Man.
    next_state, info = environment_step(state, action)

    # Almacenar la experiencia real en el Replay Buffer.
    buffer.add(
        obs,
        int(action),
        float(info.reward),
        observe(next_state),
        bool(info.terminated & ~info.truncated),
        legal_actions(next_state)
    )

    total_reward += float(info.reward)

    # Acumular el rendimiento de la partida actual.
    episode_reward += float(info.reward)
    episode_steps += 1

    # Entrenar cuando exista un batch suficiente.
    if step_count % UPDATE_EVERY == 0 and len(buffer.memory) >= BATCH_SIZE:

        batch = buffer.sample_batch(BATCH_SIZE)

        online, optimizer_state, loss = update(
            online, target, optimizer_state, batch
        )

        last_loss = loss
        updates += 1

        # Sincronizar Target cada cierto número de actualizaciones.
        if updates % TARGET_SYNC_EVERY == 0:
            target = sync_target_network(online)

    # Avanzar al siguiente estado o reiniciar si terminó la partida.
    state = next_state

    if bool(info.terminated):

        # Registrar los resultados de la partida finalizada.
        completed_episodes += 1

        # Reiniciar el entorno y los contadores del episodio.
        key, reset_key = jax.random.split(key)
        state = env.reset(reset_key)

        episode_reward = 0.0
        episode_steps = 0


    # Guardar periódicamente el estado del entrenamiento.
    if step_count % CHECKPOINT_EVERY == 0:

        checkpoint = {
            "step": step_count,
            "online": online,
            "target": target,
            "optimizer_state": optimizer_state,
            "buffer": buffer,
            "state": state,
            "key": key,
            "updates": updates,
            "total_reward": total_reward,
            "episode_reward": episode_reward,
            "episode_steps": episode_steps,
            "completed_episodes": completed_episodes,
            "last_loss": None if last_loss is None else float(last_loss),
        }

        # Escribir primero en un archivo temporal para
        # evitar reemplazar un checkpoint válido por uno incompleto.
        temporal = model_dir / "checkpoint.tmp"
        destino = model_dir / "checkpoint.pkl"

        with open(temporal, "wb") as archivo:
            pickle.dump(checkpoint, archivo, protocol=pickle.HIGHEST_PROTOCOL)

        temporal.replace(destino)

        print(f"Checkpoint guardado: paso {step_count}/{TOTAL_STEPS}")

# Esperar a que terminen los cálculos pendientes en GPU.
jax.tree_util.tree_leaves(online)[0].block_until_ready()

duracion = perf_counter() - inicio

print(f"\nTiempo de entrenamiento: {duracion:.2f} segundos")
print(f"Velocidad: {TOTAL_STEPS / duracion:.2f} pasos/segundo")

# Resumen del entrenamiento.
print("\n========== ENTRENAMIENTO DQN ==========")
print(f"Movimientos: {TOTAL_STEPS}")
print(f"Episodios completados: {completed_episodes}")
print(f"Actualizaciones: {updates}")
print(f"Recompensa acumulada: {total_reward:.0f}")

if last_loss is not None:
    print(f"Última pérdida Huber: {float(last_loss):.3f}")

print(f"Epsilon final: {epsilon:.3f}")

# Informar si quedó una partida sin finalizar.
if episode_steps > 0:
    print(f"Episodio incompleto: {episode_steps} pasos, "
          f"{episode_reward:.0f} puntos")


def evaluate_agent(epsilon, seed):
    """Evalúa una partida sin entrenar ni modificar los parámetros."""

    # Crear una partida independiente del entrenamiento.
    eval_state = env.reset(jax.random.PRNGKey(seed))
    eval_key = jax.random.PRNGKey(seed + 1000)

    # Ejecutar hasta que termine la partida.
    while not bool(eval_state.terminated):

        # Consultar los valores Q de la red entrenada.
        obs = observe(eval_state)
        q_values = predict(online, obs[None, ...])[0]

        # Seleccionar una acción según el epsilon de evaluación.
        eval_key, action = select_action(
            eval_key,
            q_values,
            env.legal_actions(eval_state),
            epsilon
        )

        eval_state, _ = environment_step(eval_state, action)

    return int(eval_state.score), int(eval_state.step)


# Evaluar ambas políticas con 20 semillas compartidas.
seeds = list(range(100, 103))

dqn_scores = []
random_scores = []

for seed in seeds:

    # Evaluar sin entrenar ni modificar los parámetros.
    dqn_score, _ = evaluate_agent(0.0, seed)
    random_score, _ = evaluate_agent(1.0, seed)

    dqn_scores.append(dqn_score)
    random_scores.append(random_score)


# Resumen estadístico de ambas políticas.
print("\n========== EVALUACIÓN ==========")
print(f"Partidas por política: {len(seeds)}")

print(f"{'Métrica':<20}{'DQN':>10}{'Aleatorio':>12}")

print(f"{'Promedio':<20}"
      f"{sum(dqn_scores)/len(dqn_scores):>10.2f}"
      f"{sum(random_scores)/len(random_scores):>12.2f}")

print(f"{'Mediana':<20}"
      f"{median(dqn_scores):>10.2f}"
      f"{median(random_scores):>12.2f}")

print(f"{'Desv. estándar':<20}"
      f"{stdev(dqn_scores):>10.2f}"
      f"{stdev(random_scores):>12.2f}")

# Guardar los parámetros de la red entrenada.
model_path = model_dir / "dqn_model.msgpack"

with open(model_path, "wb") as archivo:
    archivo.write(serialization.to_bytes(online))

print(f"\nModelo guardado en: {model_path}")
