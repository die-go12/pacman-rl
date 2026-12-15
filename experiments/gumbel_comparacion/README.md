# Gumbel AlphaZero: preparación local

Usar WSL Ubuntu-24.04 desde la raíz de pacman-rl. El ejecutor lee la copia de Luis en
`../gumbel_luis/fuente/pacman_az` y rechaza entornos o laberintos distintos. No importa sus pesos históricos.
El intérprete de Gumbel tiene mctx 0.0.71 instalado en su propio entorno. El archivo
`rl_base.pth` reutiliza las bibliotecas CUDA/JAX de rl-ppo sin instalarlas otra vez.
No cambiar ni eliminar esa base. Los verificadores que cuentan solo paquetes del entorno
local pueden omitir las dependencias compartidas.

## Solo verificación

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false CUDA_CACHE_DISABLE=1
py=/home/diego/venvs/rl-gumbel/bin/python
runner=experiments/gumbel_comparacion/run.py
"$py" -I -B "$runner" check
"$py" -B -m unittest experiments.gumbel_comparacion.test_run
```

Sin argumentos también se usa `check`: importa los módulos y traza formas abstractas,
sin partidas, optimización ni archivos de resultados. No mide memoria máxima ni velocidad.

## Ejecuciones independientes (requieren autorización)

Desde la misma terminal, usar `"$py" -I -B "$runner"` con un único modo:

- `pilot`: semilla 0, 20 iteraciones (327.680 pasos). Medir tiempos sin compilación inicial
  mediante `iter_seconds` y observar RAM, VRAM y espacio antes de decidir si continuar.
- `dev`: tres partidas con el piloto; `dev --seed 0` usa el modelo definitivo de esa semilla.
- `train --seed 0`: entrenamiento nuevo, no continuación del piloto. Repetir con 1 y 2.
  Genera un checkpoint cada 61 iteraciones y archiva los de 305, 610, 915 y 1220.
- `final --seed 0`: solo tras validar desarrollo. Repetir una vez por modelo (0, 1 y 2).
  Evaluador común, pesos congelados, MCTS 16 sin ruido, 100 partidas (100/200/300:
  34/33/33), puntaje real. No usar estas partidas para elegir pesos.

Los resultados se separan en `resultados/gumbel/comparacion_v1/{piloto,seed0,seed1,seed2}`.
El entrenador conserva su subcarpeta con configuración, métricas y pesos. El ejecutor
añade `training_metrics.csv` (incluye pérdidas), `complete.json` y, al evaluar,
`desarrollo/` o `evaluacion_final/`. No reutiliza carpetas de entrenamiento ni reanuda
automáticamente: el entrenador de Luis no guarda el replay completo en los checkpoints.
