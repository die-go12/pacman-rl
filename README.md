# Pac-Man: comparación de DQN, PPO con PopArt y Gumbel AlphaZero

Universidad de Concepción · Aprendizaje por Refuerzo · Proyecto semestral 2026-2

Con 19.988.480 transiciones reales por entrenamiento, Gumbel completó más niveles por partida. PPO presentó la menor variación entre entrenamientos. La búsqueda de Gumbel añade simulaciones: no se igualó el costo de decidir.

| Método | Niveles completados | Puntaje original | Máximo nivel alcanzado |
|---|---:|---:|---:|
| DQN | 0,59 ± 0,84 | 5.659,7 ± 2.056,57 | 5 |
| PPO con PopArt | 2,62 ± 0,14 | 11.781,4 ± 78,76 | 6 |
| Gumbel AlphaZero | 7,42 ± 0,77 | 59.829,8 ± 4.552,16 | 22 |

Media ± desviación muestral de tres modelos por método, 100 partidas por modelo. [Ver resultados y curvas](resultados/comparacion_final/graficos) · [Qué se comparó](docs/metodologia.md) · [Qué observan las redes](docs/arquitectura.md) · [Pruebas adicionales](docs/experimentacion.md)

![Promedios de puntaje y niveles completados para cada método](resultados/comparacion_final/graficos/01_resultados.png)

## Reproducir los resultados sin entrenar

Desde la raíz, con un entorno virtual activo (Python 3.12, Linux o WSL). No se requieren GPU, pesos ni carpetas externas para regenerar el análisis.

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s experimentos/comparacion_final
python -B -m experimentos.comparacion_final.informe figuras_nuevas
```

El último comando lee las 900 partidas y 68.076 registros de entrenamiento. Escribe siete imágenes y un JSON en un directorio nuevo. Si ya existe, elegir otro. [Detalles de reproducción](experimentos/comparacion_final/README.md).

## Reproducir las pruebas adicionales

Para comprobar los resultados de DQN, PPO y Gumbel de la diapositiva 17, ejecutar desde la raíz:

```bash
python -B -m experimentos.comparacion_final.adicionales
```

No requiere pesos, GPU ni paquetes externos. Los [tres contrastes](docs/experimentacion.md) se calculan aparte de la clasificación oficial. El cambio de recompensa de DQN y el uso de la búsqueda en Gumbel se evalúan por separado. Las rutas del código de la presentación parten de esta carpeta.

## Dónde encontrar el código

| Componente | Implementación | Ejecución y configuración |
|---|---|---|
| Entorno y reglas | [pacman_az/env.py](pacman_az/env.py) | [Protocolo](experimentos/PROTOCOLO_COMPARACION.md) |
| DQN | [Red, memoria y entrenamiento](agentes/dqn) | [Control de Franco](experimentos/dqn/README.md) |
| PPO | [Actor, crítico y GAE](agentes/ppo/ppo_pacman.py) | [Entrenamiento con PopArt](experimentos/ppo/ppo_comparacion/README.md) |
| Gumbel | [Búsqueda y entrenamiento](agentes/gumbel) | [Ejecutor](experimentos/gumbel/gumbel_comparacion/README.md) |
| Evaluación | [Evaluador común](evaluacion/evaluador_comun.py) | [Uso](evaluacion/README.md) |

La implementación está en `agentes/` y `experimentos/`. Los paquetes `dqn/`, `ppo/` y `experiments/` solo mantienen las rutas de importación históricas. El ZIP de Canvas no incluye pesos ni videos. El repositorio conserva las corridas originales de DQN en `experimentos/dqn/`. Para jugar con políticas entrenadas hacen falta sus pesos; para analizar los CSV no.

## Integrantes y responsabilidades

| Integrante | Parte |
|---|---|
| Luis Riquelme | Entorno Pac-Man en JAX y Gumbel AlphaZero |
| Franco Vidal | DQN |
| Juan Diego López | PPO |
| Todos | Evaluación común, comparación de resultados y presentación final |

## Entorno común

Los tres algoritmos entrenan y se evalúan en el mismo entorno: un Pac-Man propio escrito en JAX (`pacman_az/`).
Se usaron las mismas reglas, observación y condiciones de inicio. Gumbel también consulta la dinámica del simulador durante la búsqueda.

Características:

- Laberinto clásico con 244 pastillas (incluidas 4 de poder) y 4 fantasmas, como en el arcade.
- 3 vidas y niveles que se vuelven más difíciles a medida que se avanza.
- Recompensas: comer un punto da 10, una píldora de poder 50 y cada fantasma comido mientras está azul, desde 200.
- 4 acciones (arriba, izquierda, abajo y derecha) y una observación de 31×28 con 35 capas.
- Usamos `jax.vmap` para vectorizar el avance de entornos y `jax.jit` para compilar los cálculos. PPO utiliza 8 entornos en paralelo, DQN 16 y Gumbel 256.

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

## Entrenar y evaluar la referencia histórica de DQN

Para usar la GPU, JAX necesita la versión con CUDA (`pip install "jax[cuda12]"`), disponible en Linux, WSL2 o Google Colab.

Desde la raíz del repositorio, este comando reproduce una corrida del baseline
de DQN en CUDA con la recompensa original y 10 millones de transiciones.

```bash
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -m dqn.train_dqn --seed 1
```

Este ejemplo usa la recompensa original del juego, no la configuración final del equipo.
La comparación oficial usa `--reward-mode comparison` y 19.988.480 transiciones.
Para la variante de pastillas se usó `--reward-mode comparison-pellets --reward-scale 0.1`.
El modo histórico `--reward-mode pellets` no aplica esa misma escala. Para guardar el
búfer en RAM en lugar de la GPU, usar `--replay-device cpu`.

Con la configuración predeterminada, cada bloque recolecta 4 movimientos en
cada uno de los 16 entornos. El presupuesto cuenta las 64 transiciones del bloque.
Un presupuesto que no sea múltiplo de 64 termina en el siguiente bloque completo.
Las corridas guardan la configuración, las métricas y hasta cinco checkpoints en
`runs/dqn/<fecha-hora>/`.

Para evaluar 100 partidas de desarrollo sin exploración, reemplaza la carpeta del ejemplo por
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
