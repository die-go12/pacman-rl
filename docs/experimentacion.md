# Experimentos adicionales

Los registros de esta sección no sustituyen los nueve modelos del [análisis oficial](../experimentos/comparacion_final/README.md). Los resultados de seguimiento, los históricos y el examen común corresponden a preguntas diferentes.

## PPO

Las instrucciones de los ensayos históricos describen las carpetas temporales y los controles de validación usados durante el entrenamiento. Para consultar los resultados de PopArt ya registrados, ejecutar `python -B -m experimentos.comparacion_final.adicionales` desde la raíz. No se necesitan los archivos temporales de aquellas corridas.

- [Tamaño de bloque](../resultados/adicionales/ppo_lote.csv): al pasar de 64 × 128 a 8 × 128 hubo ocho veces más bloques de actualización para el mismo presupuesto. En una semilla pasamos de 0/64 a 15/64 llegadas al segundo nivel; las tres semillas del lote pequeño dieron 15, 0 y 0. No demuestra que 8 sea óptimo.
- [Retorno por vida](../resultados/adicionales/ppo_vida.csv): 15/192 → 93/192 llegadas al segundo nivel a unos 10 M de pasos.
- [PopArt](../resultados/adicionales/ppo_popart.json): en el banco reservado 1732050, las llegadas al tercero pasaron de 13/192 a 145/192. Este contraste histórico no usó penalización de muerte.
- [Bono de 20 por tablero](../resultados/adicionales/ppo_bono20.json): 1,15 → 0,82 niveles por partida a unos 10 M. Las corridas ya diferían antes del primer bono; no se puede atribuir toda la caída al incentivo.

La tasa inicial 0,00025, 8 × 128, cuatro épocas, cuatro minilotes y entropía 0,01 coinciden con [CleanRL para Atari](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari.py#L45-L68). El recorte de nuestro PPO fue 0,2, frente al 0,1 de esa referencia. No fue una réplica exacta.

## Reproducir los contrastes de la diapositiva 17

Desde la raíz del proyecto, ejecutar `python -B -m experimentos.comparacion_final.adicionales`.
Solo usa la biblioteca estándar. Lee los CSV por semilla y el registro de PopArt, y muestra un JSON sin modificar los archivos.

| Pregunta | Control | Variante | Evidencia |
|---|---:|---:|---|
| DQN: niveles completos por partida | 0,59 | 1,90 | [Recompensa alternativa](../resultados/adicionales/dqn/pastillas20m), 300 inicios por condición |
| PPO: llegadas al nivel 3 | 13/192 (6,8 %) | 145/192 (75,5 %) | [Banco reservado de PopArt](../resultados/adicionales/ppo_popart.json) |
| Gumbel: niveles completos por partida | 0,68 sin búsqueda | 7,42 con búsqueda | [300 pares](../resultados/adicionales/gumbel/pares.csv), mismos pesos e inicios |

Los valores se comparan dentro de cada fila. DQN y Gumbel reutilizan el banco final con fines de diagnóstico. No son nuevos resultados independientes ni cambian la clasificación oficial.

## DQN

Con la nueva recompensa, las llegadas al nivel 2 pasaron de 109 a 284 sobre 300. Las medias por semilla pasaron de 0,00 / 1,55 / 0,21 a 1,65 / 2,10 / 1,96 niveles. La desviación muestral bajó de 0,84 a 0,23 en estas tres corridas. Cambiaron también los puntos por fantasma: no se aisló el efecto de las pastillas. [Configuración, bancos y fuentes](../experimentos/dqn/README.md).

El ensayo con [memoria de 40.000](../resultados/adicionales/dqn/memoria40k) tuvo 0/300 llegadas al segundo nivel, frente a 109/300 con 20.000 en el banco final. No implica que una memoria mayor perjudique a DQN en general.

## Gumbel

Con los mismos tres modelos, la búsqueda añadió 6,74 niveles por partida en promedio. Se entrenó con búsqueda en ambos casos. El contraste mide el efecto de usarla **al decidir**, no el de entrenar sin ella. [Evaluación directa](../experimentos/gumbel/gumbel_comparacion/directa.py) y [resumen del experimento](../resultados/adicionales/gumbel/consolidado.json).

En el [histórico de Luis](../resultados/adicionales/gumbel_historico.csv), el nivel medio subió de 4,62 a 6,97 entre 65,52 y 68,796 millones de transiciones. Coincidió con la ampliación del límite de pasos y otros cambios. No corresponde a la evaluación de 20 M.
