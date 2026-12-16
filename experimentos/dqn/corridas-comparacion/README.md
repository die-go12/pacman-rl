# Comparación y diagnósticos de DQN

Solo la primera fila corresponde a la [comparación oficial](../../../resultados/comparacion_final/dqn). Las otras cuatro son pruebas adicionales de DQN. Cada fila reúne tres entrenamientos, con semillas 0, 1 y 2.

| Carpetas | Recompensa | Memoria (transiciones) | Decaimiento de épsilon | Transiciones por semilla | Evaluación |
|---|---|---:|---:|---:|---|
| `comparacion-final-20m-*` | Común | 20.000 | 1.000.000 | 19.988.480 | Banco final y diagnóstico de desarrollo (123) |
| `diagnostico-20m-decay4m-*` | Común | 20.000 | 4.000.000 | 19.988.480 | Desarrollo (123) |
| `diagnostico-20m-replay40k-*` | Común | 40.000 | 1.000.000 | 19.988.480 | Banco final |
| `diagnostico-pellets-5m-*` | Pastillas | 20.000 | 1.000.000 | 4.997.120 | Desarrollo (123), evaluador común |
| `diagnostico-pellets-20m-*` | Pastillas | 20.000 | 1.000.000 | 19.988.480 | Banco final |

Las dos variantes de pastillas usan la escala `0.1` y cambian tanto el valor de las pastillas como el de los fantasmas. Ver la [fórmula y los resultados por semilla](../README.md#ensayos-de-franco).

El banco final contiene 100 partidas por entrenamiento: 34, 33 y 33 con las semillas 100, 200 y 300. Las partidas de desarrollo no se suman a las finales. La implementación está en el [evaluador común](../../../evaluacion/evaluador_comun.py).

Cada carpeta contiene la configuración en `config.json` y las métricas de entrenamiento en `training_metrics.csv` y `metrics.jsonl`. El equipo de entrenamiento tenía una GPU NVIDIA GeForce RTX 3050 Laptop de 4 GiB.

Los videos de demostración se grabaron aparte. El nombre del archivo indica la semilla inicial (124 o 151).
