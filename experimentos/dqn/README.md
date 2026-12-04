# Experimentos de DQN en Pac-Man

Comparamos un baseline de DQN clásico, cinco variantes a 10 millones de transiciones y una extensión del baseline a 20 millones. En las 2.100 partidas de evaluación, ninguna configuración completó el primer nivel. El puntaje sí cambió entre configuraciones y aumentó al duplicar el presupuesto.

## Baseline y protocolo

- Entrenamos desde cero con las semillas 1, 0 y 3 por configuración. Usamos el entorno JAX compartido y su recompensa original con escala 1,0.
- El baseline usa retorno de un paso, replay uniforme en GPU de 20.000 transiciones, minibatch de 32, Adam con tasa `1e-4`, pérdida MSE, sin recorte global de gradiente y descuento `0.99`.
- Recolectamos con 16 entornos paralelos y 4 pasos por entorno. Tras 80.000 transiciones de calentamiento hacemos 16 actualizaciones por bloque de 64 transiciones y sincronizamos la red objetivo cada 250 actualizaciones. Épsilon baja de 1,0 a 0,01 durante el primer millón de transiciones, contado desde el inicio.
- Evaluamos el checkpoint final de cada entrenamiento en 100 partidas sin exploración, con semilla base de evaluación 123. Medimos el promedio de niveles completados por partida y la distribución del avance. Completar el nivel 1 y llegar al nivel 9 son hitos de esa distribución. Registramos también el puntaje, los puntos del tablero comidos, los fantasmas comidos y el tiempo de cómputo.
- Adoptamos como referencia el DQN de Atari en JAX de CleanRL. Adaptamos la recolección paralela y la capacidad del replay al simulador y a la GPU local. Conservamos la recompensa del entorno en sus unidades originales. [DQN de Atari en CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn_atari_jax.py)

## Resultados

Cada fila resume tres entrenamientos y 300 partidas de evaluación. Los tiempos son promedios por entrenamiento. Los puntos del tablero comidos incluyen las píldoras de poder.

| Configuración | Transiciones | Niveles por partida | Completaron el nivel 1 | Puntaje medio | Puntos del tablero comidos | Puntos tras agotar las píldoras | Fantasmas comidos | Tiempo de entrenamiento |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 10.000.000 | 0 | 0/300 | 4.070,8 | 206,8 | 50,4 | 5,28 | 41 min 34 s |
| Decaimiento de épsilon de 250.000 | 10.000.000 | 0 | 0/300 | 4.997,0 | 186,4 | 33,2 | 7,63 | 40 min 56 s |
| Decaimiento de épsilon de 4 millones | 10.000.000 | 0 | 0/300 | 4.320,2 | 208,2 | 43,6 | 5,59 | 42 min 9 s |
| Descuento `0.995` | 10.000.000 | 0 | 0/300 | 4.560,5 | 196,9 | 47,1 | 6,10 | 43 min 29 s |
| Huber con umbral `50` | 10.000.000 | 0 | 0/300 | 4.270,4 | 208,5 | 43,4 | 5,62 | 40 min 26 s |
| Tasa de aprendizaje `6.25e-5` | 10.000.000 | 0 | 0/300 | 4.087,1 | 201,4 | 38,6 | 5,52 | 46 min 48 s |
| Baseline extendido | 20.000.000 | 0 | 0/300 | 5.510,7 | 201,1 | 47,4 | 7,55 | 1 h 25 min 51 s |

El [registro por corrida y partida](resultados.json) contiene las configuraciones efectivas y los datos usados para calcular la tabla. El campo `columnas_partidas` indica el orden de los valores de cada partida.

## Motivación de las variantes

- **Exploración.** Comparamos el millón de transiciones de CleanRL con las 250.000 de Dopamine JAX. También probamos 4 millones para medir un cambio proporcional en la dirección opuesta, con el mismo épsilon final y el decaimiento contado desde el inicio. [Configuración de Dopamine JAX](https://github.com/google/dopamine/blob/master/dopamine/jax/agents/dqn/configs/dqn.gin)
- **Descuento.** Con `0.995` una recompensa a 200 pasos conserva cerca del 37 % de su peso, frente al 13 % con `0.99`. Usamos 200 pasos como aproximación a la duración observada de la fase sin píldoras, cuyas medianas por semilla estuvieron entre 151 y 190 pasos.
- **Pérdida.** En un diagnóstico con 98.304 transiciones de los checkpoints de MSE, el 1 % de los errores TD absolutos más grandes concentró cerca del 47 % de la pérdida cuadrática. Elegimos el umbral 50 porque estaba cerca del percentil 90 del error absoluto. Usamos el doble de la pérdida Huber estándar para igualar la pendiente de MSE para errores pequeños. [Mnih et al., métodos de entrenamiento](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf)
- **Tasa de aprendizaje.** Probamos la tasa de Adam de Dopamine JAX y mantuvimos iguales los demás parámetros del optimizador. [Configuración de Dopamine JAX](https://github.com/google/dopamine/blob/master/dopamine/jax/agents/dqn/configs/dqn.gin)
- **Presupuesto.** Duplicamos las transiciones desde cero con las mismas semillas y el mismo calendario de exploración para medir si más entrenamiento mejoraba el avance.

## Conclusiones

Las cinco variantes a 10 millones recogieron menos puntos después de agotar las píldoras que el baseline, en promedio. El decaimiento de 250.000 dio el puntaje medio más alto a ese presupuesto y aumentó los fantasmas comidos de 5,28 a 7,63 por partida. A 20 millones, el puntaje medio del baseline subió un 35,4 % y se comieron más fantasmas. El avance por niveles se mantuvo en cero en ambas comparaciones.

Conservamos el baseline con recompensa original como referencia de DQN. El presupuesto y las condiciones de la evaluación final con PPO y Gumbel AlphaZero quedan sujetos al protocolo común del equipo.
