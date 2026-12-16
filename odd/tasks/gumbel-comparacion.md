# Preparación local de Gumbel AlphaZero
Rama exp/gumbel-comparacion desde 13fd80f. Una unidad local de unas 340 líneas, ask-on-risk, sin publicación.
Pruebas: unittest y comprobaciones abstractas en WSL, sin entrenar ni jugar. Riesgo 5: dependencia aislada.

## Specs
S1. «ok, deja todo listo para correr»: preparar mctx desde PyPI público sin credenciales, la fuente local de Luis y una ejecución separada de PPO y DQN. Piloto de 20 iteraciones independiente y entrenamiento desde cero por semilla 0/1/2, con cuatro hitos hasta 19.988.480 pasos.
S2. «deja todo listo para correr»: conectar la política con MCTS de 16 simulaciones sin ruido al evaluador común. Separar desarrollo del banco final de 100 partidas por modelo; no sustituir los pesos de 20M por el modelo de 619M.
S3. «antes de correr me confirmas que tienes todo listo»: comprobar dependencias, configuración y compatibilidad sin lanzar el piloto, el entrenamiento ni partidas. Esperar confirmación expresa del usuario.

## Tasks
- [x] T1 (S1, S3; inline, entorno local) Aislar la dependencia sin duplicar CUDA ni escribir en el entorno de PPO.
- [x] T2 (S1–S3; inline, RED → GREEN 7/7) Ejecutor y adaptador de la misma configuración. Verificación independiente por riesgo 5 completada.

## Log
L1. ok, deja todo listo para correr , antes de correr me confirmas que tienes todo listo
L2. 2026-12-15. Fuente en ../gumbel_luis/fuente, entorno y laberinto idénticos al repositorio. JAX detecta GPU; falta mctx. Una unidad de comportamiento, sin escritores independientes. No se cambia código compartido. RDD desactivado globalmente.
L3. T1: antes faltaba mctx. Ahora rl-gumbel importa mctx 0.0.71 desde su propia instalación y ve CUDA. rl-ppo sigue sin mctx. uv pip check solo enumeró el paquete propio y marcó ausentes las tres dependencias compartidas mediante .pth. El intérprete comprobó sus rutas y requisitos: chex 0.1.92 y jax/jaxlib 0.12.0.1.
L4. T2: RED por falta del módulo; GREEN 7/7 con python -B -m unittest experiments.gumbel_comparacion.test_run. check y el modo sin argumentos validaron CUDA, las formas abstractas y las pérdidas. Ayuda verificada. Exportación simulada en /dev/shm: el primer conjunto ficticio carecía de columnas; con el esquema completo pasaron los cuatro hitos por semilla, el piloto ficticio y la protección contra sobrescritura. No se llamó al entrenador ni al evaluador reales.
L5. Sin cambios a comandos preexistentes. La reversión se limita al ejecutor nuevo, esta bitácora y el entorno WSL específico. El usuario reserva toda ejecución real para después de confirmar.
L6. S1–S3 verificados por gumbel_verify con check y ayuda en copia aislada. Su directorio temporal expiró antes de las comprobaciones adicionales de argumentos y versiones; el responsable las comprobó por separado. El entorno ve la RTX 3050 Ti y produce dimensiones abstractas int32[5]. No se creó la carpeta de resultados. Queda fuera de alcance medir tiempo o uso máximo antes de autorizar el piloto.
L7. Unidad local T1–T2: feat(gumbel): prepare isolated training and common evaluation entry point. Riesgo 5, RDD desactivado. Sin cambios en PPO, DQN ni la fuente de Luis.
