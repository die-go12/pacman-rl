# PPO + PopArt: bonificación por nivel

Desde la raíz de pacman-rl, en el entorno GPU de PPO:
- python -m experiments.ppo_bono20.run check valida la restauración sin entrenar.
- python -m experiments.ppo_bono20.run start crea resultados/ppo/bono20_10m_v1 una sola vez.
- python -m experiments.ppo_bono20.run resume retoma solo esa rama tras una interrupción. No ejecutar dos procesos simultáneos.

Se comparan, por semilla 0/1/2, dos políticas a 9.994.240 pasos. Control: 0,1 × puntos − 10 × muerte.
La variante suma 20 por tablero completado después de la escala. Comparte las primeras 2.998.272
transiciones sin victorias, incluido el estado del optimizador, del entorno y de PopArt.
La tasa de aprendizaje conserva su horizonte de 19.988.480 pasos. Solo la rama nueva
guarda checkpoints adicionales (5M y 10M); el control se lee, no se copia ni se continúa.

El corte es fijo, no se eligen modelos según sus resultados. Evaluación común greedy al cierre:
100 partidas por modelo (semillas 100/200/300: 34/33/33), 600 en total. Usar el puntaje original
y los tableros completos por partida, media y desviación muestral entre entrenamientos.
Interpretación exploratoria: el banco es el mismo de la comparación, no una nueva prueba independiente.
El control es histórico. Restaurar el estado es exacto, pero las actualizaciones siguientes en GPU
no siempre son idénticas bit a bit. Una diferencia aislada no prueba que el bono sea su causa.
Los clips de 15 segundos usan la semilla 4242 y no puntúan. El archivo complete.json solo se
escribe tras validar las partidas y volver a comprobar los archivos originales.
