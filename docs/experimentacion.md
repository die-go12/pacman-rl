# Experimentos adicionales

Los registros de esta sección no sustituyen los nueve modelos del [análisis oficial](../experimentos/comparacion_final/README.md). Los resultados de seguimiento, los históricos y el examen común corresponden a preguntas diferentes.

## PPO

- [Tamaño de bloque](../resultados/adicionales/ppo_lote.csv): al pasar de 64 × 128 a 8 × 128 hubo ocho veces más bloques de actualización para el mismo presupuesto. En una semilla pasamos de 0/64 a 15/64 llegadas al segundo nivel; las tres semillas del lote pequeño dieron 15, 0 y 0. No demuestra que 8 sea óptimo.
- [Retorno por vida](../resultados/adicionales/ppo_vida.csv): 15/192 → 93/192 llegadas al segundo nivel a unos 10 M de pasos.
- [PopArt](../resultados/adicionales/ppo_popart.json): en el banco reservado 1732050, las llegadas al tercero pasaron de 13/192 a 145/192. Este contraste histórico no usó penalización de muerte.
- [Bono de 20 por tablero](../resultados/adicionales/ppo_bono20.json): 1,15 → 0,82 niveles por partida a unos 10 M. Las corridas ya diferían antes del primer bono; no se puede atribuir toda la caída al incentivo.

La tasa inicial 0,00025, 8 × 128, cuatro épocas, cuatro minilotes y entropía 0,01 coinciden con [CleanRL para Atari](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari.py#L45-L68). El recorte de nuestro PPO fue 0,2, frente al 0,1 de esa referencia. No fue una réplica exacta.

## DQN y Gumbel

El ensayo de Franco con memoria de 40.000 tuvo 0/300 llegadas al segundo nivel, frente a 109/300 con 20.000. Fuente de la prueba adicional: revisión `ff872471b13242d69f8c002f7fbf1588c478f254` de die-go12/pacman-rl, no incluida entre los CSV oficiales. Se reutilizó el banco común. No implica que una memoria mayor perjudique a DQN en general.

En el [histórico de Luis](../resultados/adicionales/gumbel_historico.csv), el nivel medio subió de 4,62 a 6,97 entre 65,52 y 68,796 millones de transiciones. Coincidió con la ampliación del límite de pasos y otros cambios. No corresponde a la evaluación de 20 M.
