# DQN de la comparación

Implementación: [agentes/dqn](../../agentes/dqn). Configuraciones y registros:
[resultados de las semillas 0, 1 y 2](../../resultados/comparacion_final/dqn).
Se tomó la implementación que acompañaba las ejecuciones en la revisión
`6efbed710e6e82c3eefe522452876df38d5a8d68` de die-go12/pacman-rl.
`origen_oficial.json` conserva las referencias originales; no es un inventario de este ZIP.
La ruta de salida se ajustó al nuevo árbol; los parámetros de las corridas no cambiaron.

Para consultar las opciones sin entrenar: `python -m dqn.train_dqn --help`.
El control usó modo `comparison`, memoria de 20.000, exploración de 1 a 0,01
en un millón de transiciones y los cuatro hitos del protocolo. No se usaron
los ensayos de memoria de 40.000 ni las variantes de recompensa para el ranking.

## Ensayos de Franco

Los [datos adicionales](../../resultados/adicionales/dqn) proceden de [a34f615](https://github.com/die-go12/pacman-rl/commit/a34f615534a91ed2a7c767d9c76ddd084eaa5eaa). El [inventario](../../resultados/adicionales/dqn/origen.json) registra los identificadores de los archivos originales en Git. Los dos módulos de DQN se integraron en `agentes/dqn`, manteniendo la ruta de salida local y el valor anterior por defecto.

El modo `comparison` mantiene la regla común: 0,1 × incremento del puntaje − 10 por muerte. El modo `comparison-pellets` usa 30 por pastilla, 25 por fantasma y −100 por muerte antes de escalar. Franco usó `--reward-scale 0.1`: **+3, +2,5 y −10**. Sin esa opción el modo alternativo usa 1/30. La recompensa cambia el entrenamiento, no el puntaje registrado por el evaluador.

Para reproducir el **entrenamiento** alternativo de la semilla 0 con GPU (no es necesario para leer los resultados):

```bash
python -m dqn.train_dqn --seed 0 --reward-mode comparison-pellets --reward-scale 0.1 --total-steps 19988480 --num-envs 16 --buffer-capacity 20000 --epsilon-decay-steps 1000000 --replay-device gpu
```

Para las otras dos corridas cambiar `--seed` a 1 y 2. Cada carpeta conserva su configuración. Los pesos no forman parte del ZIP.

| Evaluación de DQN | Llegadas al nivel 2 por semilla | Dónde comprobarlas |
|---|---|---|
| Control oficial, 20 M | 0 / 88 / 21 | [Banco 100, 200, 300](../../resultados/comparacion_final/dqn) |
| Recompensa alternativa, 20 M | 95 / 94 / 95 | [Mismo banco final](../../resultados/adicionales/dqn/pastillas20m) |
| Control de desarrollo de Franco, 20 M | 0 / 80 / 13 | [Evaluador original, semilla 123](../../resultados/adicionales/dqn/comun_original) |
| Control de desarrollo por hitos, 20 M | 0 / 77 / 24 | [Evaluador común, semilla 123](../../resultados/adicionales/dqn/comun_dev/resumen_hitos.csv) |
| Desarrollo por hitos, 5 M | 0 / 14 / 0 → 65 / 78 / 70 | [Control](../../resultados/adicionales/dqn/comun_dev) y [variante](../../resultados/adicionales/dqn/pastillas5m) |

Cada cifra cuenta partidas sobre 100. Las 93 llegadas de la diapositiva de respaldo corresponden al evaluador original. Compartir el número 123 no garantiza inicios idénticos entre evaluadores. No se mezclan esos registros con los finales. También se conservan el [decaimiento de exploración en 4 M](../../resultados/adicionales/dqn/decay4m) y los [ensayos originales](../../resultados/adicionales/dqn/origen/resultados.json).
