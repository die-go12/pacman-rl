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
