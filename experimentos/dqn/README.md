# Experimentos de DQN en Pac-Man

Resultados de entrenamiento desde cero con DQN en el entorno JAX compartido. El objetivo es completar el nivel 8 y llegar al 9. **Ninguna partida de estas evaluaciones alcanzó el nivel 9.**

## Protocolo

- Cada checkpoint se evaluó en 100 partidas sin exploración, con semilla base 123, inicio habitual y los límites del entorno. Las tablas indican la semilla de entrenamiento.
- Las llegadas son acumulativas. Llegar al nivel N requiere completar al menos N−1 niveles.
- El modo original entrena con info.reward. El modo experimental pellets asigna +30 por pellet o píldora de poder, +25 por fantasma y −100 por vida perdida. El puntaje de evaluación es el del juego en ambos modos.
- El presupuesto cuenta cada transición de todos los entornos paralelos. Los tiempos de entrenamiento se redondean al segundo. El signo ≈ señala tiempos interpolados entre dos filas del registro.
- Cada evaluación enlazada incluye los 100 resultados por partida. Su carpeta guarda también el config.json original. Las configuraciones históricas anteriores al replay en GPU omiten el campo replay_device y usaron el buffer en CPU.

## Recompensa de entrenamiento a 20 millones

Ambas corridas usaron la semilla 3, el replay en CPU con 20.000 entradas, batch 32 y decaimiento de épsilon de 300.000 transiciones.

| Recompensa | Completaron nivel 1 | Llegaron al 3 | Llegaron al 4 | Llegaron al 5 | Puntaje medio | Tiempo de entrenamiento | Evaluación |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Original | 0/100 | 0/100 | 0/100 | 0/100 | 6.209,4 | 2 h 27 min 24 s | [JSON](corridas/20261120-151751-578361/eval_checkpoint_020000000_seed123.json) |
| pellets | 87/100 | 30/100 | 3/100 | 0/100 | 6.242,2 | 2 h 46 min 41 s | [JSON](corridas/20261121-133017-001031/eval_checkpoint_020000000_seed123.json) |

Los puntajes medios fueron parecidos, pero el avance por niveles fue distinto. La primera corrida es una referencia histórica de DQN con la recompensa original. La comparación principal con PPO y Gumbel AlphaZero requiere esa recompensa y un protocolo común para los tres agentes.

## Decaimiento de épsilon a 10 millones

Las cuatro corridas usaron pellets, batch 32, 20.000 entradas en el replay en GPU y tasa de aprendizaje de 0,0001. Dentro de cada semilla, el decaimiento fue el único cambio registrado en la configuración.

| Semilla | Decaimiento | Completaron nivel 1 | Llegaron al 3 | Llegaron al 4 | Llegaron al 5 | Puntaje medio | Tiempo de entrenamiento | Evaluación |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 300.000 | 24/100 | 0/100 | 0/100 | 0/100 | 2.809,6 | 1 h 17 min 35 s | [JSON](corridas/20261123-153626-946916/eval_checkpoint_010000000_seed123.json) |
| 1 | 1.000.000 | 90/100 | 13/100 | 1/100 | 0/100 | 5.787,9 | 1 h 3 min 41 s | [JSON](corridas/20261123-101104-093608/eval_checkpoint_010000000_seed123.json) |
| 0 | 300.000 | 29/100 | 0/100 | 0/100 | 0/100 | 3.635,9 | 1 h 8 min 37 s | [JSON](corridas/20261123-170657-872518/eval_checkpoint_010000000_seed123.json) |
| 0 | 1.000.000 | 68/100 | 12/100 | 1/100 | 0/100 | 4.849,1 | 1 h 6 min 33 s | [JSON](corridas/20261123-181543-312600/eval_checkpoint_010000000_seed123.json) |

El decaimiento de 1 millón mejoró la tasa de completar el nivel 1 y la llegada al nivel 3 en ambas semillas.

## Configuración experimental a 20 millones y referencia a 30 millones

Las tres corridas usaron pellets, batch 32, 20.000 entradas en el replay en GPU y tasa de aprendizaje de 0,0001.

| Transiciones | Semilla | Decaimiento | Completaron nivel 1 | Llegaron al 3 | Llegaron al 4 | Llegaron al 5 | Puntaje medio | Tiempo de entrenamiento | Evaluación |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 20.000.000 | 1 | 1.000.000 | 96/100 | 52/100 | 9/100 | 0/100 | 7.615,8 | 2 h 15 min 2 s | [JSON](corridas/20261124-100321-376283/eval_checkpoint_020000000_seed123.json) |
| 20.000.000 | 0 | 1.000.000 | 98/100 | 41/100 | 6/100 | 1/100 | 6.949,7 | 2 h 11 min 13 s | [JSON](corridas/20261124-122347-600621/eval_checkpoint_020000000_seed123.json) |
| 30.000.000 | 1 | 300.000 | 98/100 | 63/100 | 20/100 | 1/100 | 8.527,7 | 3 h 35 min 32 s | [JSON](corridas/20261122-234143-546752/eval_checkpoint_030000000_seed123.json) |

La referencia de 30 millones llegó al nivel 4 en más partidas. También usó un decaimiento diferente al de las corridas de 20 millones.

## Capacidad del replay y tamaño de batch a 20 millones

El control de cada semilla es la corrida de 20 millones de la tabla anterior. En las pruebas con batch 64 se usó la revisión posterior a la limpieza del código de DQN. Se conserva el identificador de cada corrida para localizar los datos locales.

| Cambio | Semilla | Completaron nivel 1 | Llegaron al 3 | Llegaron al 4 | Llegaron al 5 | Puntaje medio | Tiempo de entrenamiento | Corrida |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Buffer de 30.000 | 1 | 84/100 | 49/100 | 8/100 | 1/100 | 6.895,0 | 2 h 11 min 27 s | 20261124-145333-471219 |
| Buffer de 30.000 | 0 | 90/100 | 39/100 | 6/100 | 0/100 | 6.595,6 | 2 h 12 min 19 s | 20261124-171058-806293 |
| Batch 64 | 1 | 88/100 | 23/100 | 2/100 | 0/100 | 5.863,3 | 2 h 12 min 36 s | 20261124-233926-542910 |
| Batch 64 | 0 | 89/100 | 33/100 | 2/100 | 0/100 | 5.934,1 | 2 h 11 min 8 s | 20261125-015857-717987 |

Mantuvimos **buffer de 20.000 y batch 32**. Ambos ajustes redujeron las llegadas al nivel 3 en las dos semillas. El buffer de 30.000 dio resultados mixtos en los niveles 4 y 5.

## Retornos de tres pasos a 5 millones

Con la semilla 3, pellets y replay en GPU, pasar de un paso a tres redujo la tasa de completar el nivel 1 de **29/100 a 11/100** y la llegada al nivel 3 de **2/100 a 0/100**. El puntaje medio bajó de **3.760,8 a 2.990,1** y el tiempo subió de **31 min 39 s a 1 h 29 min 2 s**. Estos valores proceden del registro de la comparación original. La carpeta de la variante de tres pasos fue retirada.

## Corrida exploratoria de 50 millones

Semilla 1, pellets, buffer en GPU de 20.000, batch 32 y decaimiento de 5 millones. Todos los puntos corresponden a la corrida 20261124-004813-023082.

| Transiciones | Completaron nivel 1 | Llegaron al 3 | Llegaron al 4 | Llegaron al 5 | Puntaje medio | Tiempo de entrenamiento |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30.000.000 | 73/100 | 12/100 | 0/100 | 0/100 | 5.070,2 | ≈ 4 h 0 min 5 s |
| 40.000.000 | 84/100 | 34/100 | 3/100 | 1/100 | 6.254,2 | ≈ 5 h 2 min 18 s |
| 50.000.000 | 85/100 | 28/100 | 2/100 | 0/100 | 6.032,6 | 6 h 4 min 21 s |

El checkpoint de 40 millones llegó más lejos en esta corrida. A 50 millones bajaron las llegadas a los niveles 3 y 4.
