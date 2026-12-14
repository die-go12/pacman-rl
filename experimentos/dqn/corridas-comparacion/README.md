# Comparación y diagnósticos de DQN

| Corridas | Recompensa | Decaimiento de épsilon | Transiciones por semilla | Evaluación |
|---|---|---:|---:|---|
| `comparacion-final-*` | Común | 1.000.000 | 19.988.480 | Banco final del grupo y diagnóstico con semilla 123 |
| `diagnostico-20m-decay4m-*` | Común | 4.000.000 | 19.988.480 | Desarrollo con semilla 123 |
| `diagnostico-pellets-*` | Pellets con escala `0.1` | 1.000.000 | 4.997.120 | Banco de desarrollo con el evaluador común |

Cada configuración usa las semillas 0, 1 y 2. Los hiperparámetros están en `config.json` y los tiempos y curvas de pérdida en `training_metrics.csv` y `metrics.jsonl`. Las corridas se realizaron en una NVIDIA GeForce RTX 3050 Laptop GPU de 4 GiB.

El [evaluador común](https://github.com/die-go12/pacman-rl/tree/82797dc/evaluacion) corresponde al commit `82797dc`. Los videos duran 120 segundos y usan la semilla de partida 151. Se grabaron aparte de las evaluaciones.
