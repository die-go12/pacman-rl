# pacman-rl

Comparación de algoritmos de aprendizaje por refuerzo en Pac-Man: DQN, PPO y Gumbel AlphaZero.
Proyecto semestral de Aprendizaje por Refuerzo (UdeC, 2026-2).

## Integrantes y responsabilidades

| Integrante | Parte |
|---|---|
| Luis Riquelme | Entorno Pac-Man en JAX y Gumbel AlphaZero |
| Franco Vidal | DQN |
| Juan Diego López | PPO |
| Todos | Evaluación común, comparación de resultados y presentación final |

## Entorno común

Los tres algoritmos entrenan y se evalúan en el mismo entorno: un Pac-Man propio escrito en JAX (`pacman_az/`).
Usar el mismo entorno para todos hace que la comparación sea justa; cualquier cambio en él lo acordamos en el grupo.

Características:

- Laberinto clásico con 244 puntos, 4 píldoras de poder y 4 fantasmas, como en el arcade.
- 3 vidas y niveles que se vuelven más difíciles a medida que se avanza.
- Recompensas: comer un punto da 10, una píldora de poder 50 y cada fantasma comido mientras está azul, desde 200.
- 4 acciones (arriba, izquierda, abajo y derecha) y una observación de 31×28 con 35 capas.
- Corre en GPU y permite jugar muchas partidas en paralelo con `jax.vmap`.

### ¿Por qué un entorno propio y no el Pac-Man de Jumanji?

Al principio probamos PPO en `PacMan-v1` de [Jumanji](https://github.com/instadeepai/jumanji), una librería de entornos en JAX.
Al final optamos por el entorno propio porque es más fiel al juego original: tiene vidas, niveles y el
comportamiento de los fantasmas del arcade, lo que hace el problema más desafiante para comparar los algoritmos.

| | Entorno propio (`pacman_az`) | Jumanji `PacMan-v1` |
|---|---|---|
| Puntos | 244, como el arcade | 316 |
| Vidas | 3 | 1 (morir termina la partida) |
| Niveles | Sí, con dificultad creciente | No |
| Duración máxima | 100 000 pasos (o 1000 sin comer) | 1000 pasos |
| Acciones | 4 | 5 (incluye quedarse quieto) |
| Observación | Imagen de 31×28 con 35 capas | Posiciones y grilla, hay que armar la imagen |

Como las reglas son distintas, los puntajes de un entorno no se pueden comparar con los del otro.

Uso básico:

```python
import jax
from pacman_az import env

estado = env.reset(jax.random.PRNGKey(0))
obs = env.observe(estado)              # (31, 28, 35)
validas = env.legal_actions(estado)    # (4,) bool
estado, info = env.step(estado, 0)     # info.reward, info.died, info.terminated, info.truncated, ...
```

## Ver una partida

`visor.py` graba una partida en MP4 con el dibujo del laberinto y los fantasmas (`dashboard/`, hecho con pygame).
Sirve para cualquiera de los tres algoritmos: basta con pasarle una función que reciba el estado y devuelva la acción.

```bash
python visor.py --segundos 30 --salida partida.mp4   # partida con acciones al azar
```

```python
from visor import grabar_partida
grabar_partida(mi_politica, "ppo.mp4")   # mi_politica(estado, key) -> acción
```

## Instalación

```bash
pip install -r requirements.txt
```

Para usar la GPU, JAX necesita la versión con CUDA (`pip install "jax[cuda12]"`), disponible en Linux, WSL2 o Google Colab.

## Entrenar y evaluar DQN

Desde la raíz del repositorio, este comando reproduce una corrida del baseline
de DQN en CUDA con la recompensa original y 10 millones de transiciones.

```bash
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -m dqn.train_dqn --seed 1
```

La comparación principal entre agentes usa la recompensa original
(`info.reward`). Para los experimentos que cambian la recompensa de aprendizaje
de DQN, usa `--reward-mode pellets`. El puntaje del entorno se conserva en ambos
modos. Usa `--replay-device cpu` si prefieres guardar el buffer en RAM.

Con la configuración predeterminada, cada bloque recolecta 4 movimientos en
cada uno de los 16 entornos. El presupuesto cuenta las 64 transiciones del bloque.
Un presupuesto que no sea múltiplo de 64 termina en el siguiente bloque completo.
Las corridas guardan la configuración, las métricas y hasta cinco checkpoints en
`runs/dqn/<fecha-hora>/`.

Para evaluar 100 partidas sin exploración, reemplaza la carpeta del ejemplo por
la ruta que el entrenador muestra en `Resultados`.

```bash
corrida=runs/dqn/AAAAmmdd-HHMMSS-ffffff
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -m dqn.evaluate_dqn \
  --checkpoint "$corrida/checkpoint_010000000.msgpack" --episodes 100 --seed 123
```

La evaluación guarda un JSON junto al checkpoint con el puntaje, los pasos y los
niveles completados de cada partida. Llegar al nivel 9 equivale a completar al
menos ocho niveles. Para guardar el estado completo al final de una corrida,
incluido el replay, añade `--save-resume`. Puedes continuar con
`--resume-from <ruta-a-resume.npz>` y un `--total-steps` acumulado mayor,
manteniendo la configuración de entrenamiento.

El [registro de experimentos de DQN](experimentos/dqn/README.md) reúne la
configuración del baseline, sus variantes y los resultados de evaluación.
