# PPO con PopArt para la comparación común

Ejecutar desde la raíz de `pacman-rl` con las dependencias de PPO. El comando
`plan` muestra la configuración, los hitos y la carpeta de destino **sin entrenar
ni escribir resultados**.

```bash
python -m experiments.ppo_comparacion.entrenar plan --seed 0 --pilot
python -m experiments.ppo_comparacion.entrenar plan --seed 0
```

Esta variante reutiliza el entrenador PopArt y no carga pesos del control
anterior. La única diferencia de entrenamiento respecto al control de 20M es
`DEATH_PENALTY=10.0`: el entrenador calcula `0.1 * puntos - 10 * muerte`.
Se mantienen el descuento 0,99, la entropía 0,01, la tasa inicial 0,00025 con
decaimiento lineal y los objetivos por vida. Un truncamiento sin muerte utiliza
el valor anterior al reinicio. La penalización no altera el puntaje del juego.

## Piloto de validación

```bash
python -m experiments.ppo_comparacion.entrenar train --seed 0 --pilot
python -m evaluacion --ppo resultados/ppo/comparacion_popart_v1/piloto/seed0 --salida resultados/prueba_ppo_comun --lote 1
```

El piloto tiene 100 actualizaciones de 8 × 128 transiciones. Guarda cada 25
actualizaciones y aplica el calendario de aprendizaje a su propio presupuesto
de 102.400 transiciones. Solo valida la ejecución: **no se continúa para llegar
a 20M**. El segundo comando usa tres partidas de desarrollo y requiere una
carpeta de salida nueva. No usa las 100 partidas reservadas.

## Corridas definitivas

Sin `--pilot`, ejecutar `train` una vez por semilla (0, 1 y 2), desde cero:

```bash
python -m experiments.ppo_comparacion.entrenar train --seed 0
```

Cada corrida escribe en `resultados/ppo/comparacion_popart_v1/final/seedN/`.
Se conservan 20 checkpoints completos, uno cada 976 actualizaciones. Cada quinto
checkpoint corresponde a un hito del [protocolo](../../experimentos/PROTOCOLO_COMPARACION.md):

| Transiciones acumuladas | Archivo en `checkpoints/` |
|---:|---|
| 4.997.120 | `checkpoint_004880.msgpack` |
| 9.994.240 | `checkpoint_009760.msgpack` |
| 14.991.360 | `checkpoint_014640.msgpack` |
| 19.988.480 | `checkpoint_019520.msgpack` |

Para recuperar una interrupción, sustituir `train` por `resume` y mantener
la semilla y el modo originales. No cambiar de carpeta ni mezclar checkpoints.
`train` no reutiliza una carpeta existente. Conservar la carpeta completa:
`params.msgpack` contiene los pesos de inferencia, no el estado del optimizador.

## Qué revisar

- `config.json`: semilla, recompensa, presupuesto y huellas del código.
- `progress.csv` y `evaluations/`: diagnósticos internos del entrenador con
  semilla 1000. **No son resultados del evaluador común**.
- `training_metrics.csv`: al terminar se reconstruye una fila por actualización
  desde los checkpoints, incluidas las anteriores a una reanudación.
  Graficar `perdida_actor`, `perdida_valor` y `entropia` contra `pasos_entorno`.
  El tiempo acumulado solo se registra en la última fila de cada bloque.
- Para la comparación principal, evaluar exclusivamente el modelo final con
  el [evaluador común](../../evaluacion/README.md). El entrenamiento no activa
  automáticamente la evaluación reservada.
