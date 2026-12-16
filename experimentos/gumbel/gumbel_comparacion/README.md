# Gumbel AlphaZero: entrenamiento y evaluación

Para consultar las métricas ya registradas, seguir el [análisis en CPU](../../../README.md#reproducir-los-resultados-sin-entrenar).
No se necesitan pesos ni GPU para esa consulta.

Para entrenar o volver a jugar, trabajar desde la raíz del repositorio con el entorno de Python activado.
El código de planificación está en [agentes/gumbel](../../../agentes/gumbel) y usa el mismo simulador que DQN y PPO.

## Solo verificación

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false CUDA_CACHE_DISABLE=1
py=python
runner=experimentos/gumbel/gumbel_comparacion/run.py
"$py" -I -B "$runner" check
"$py" -B -m unittest experiments.gumbel_comparacion.test_run
```

Sin argumentos también se usa `check`: importa los módulos y traza formas abstractas,
sin partidas, optimización ni archivos de resultados. No mide memoria máxima ni velocidad.

## Entrenamiento y evaluación con GPU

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
automáticamente: los checkpoints no incluyen el búfer de experiencias completo.

## Evaluar sin búsqueda

Los resultados entregados se consultan sin GPU con `python -B -m experimentos.comparacion_final.adicionales`. Se emparejan los [registros sin búsqueda](../../../resultados/adicionales/gumbel/sin_busqueda) con el [control oficial](../../../resultados/comparacion_final/gumbel) por semilla, episodio y clave de inicio. La huella SHA-256 del modelo debe coincidir. Las rutas y las huellas de programas en los archivos históricos describen la ejecución original, antes de la reorganización.

Para repetir las partidas se necesitan las corridas locales en `resultados/gumbel/comparacion_v1/seed{0,1,2}`, con sus pesos, `complete.json`, evaluación final y el control de desarrollo de la semilla 0. No se distribuyen los pesos. Primero ejecutar `python -m experimentos.gumbel.gumbel_comparacion.directa piloto`. Si se valida, repetir sustituyendo `piloto` por 0, 1 y 2. La salida se crea en `resultados/gumbel/comparacion_v1/ablacion/` sin sobrescribir la referencia. El adaptador usa el máximo de los logits legales de la red, sin simular jugadas.
