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

## Experimentos históricos con la recompensa original

Estas pruebas de Franco son anteriores a la comparación oficial. Usaron otras semillas de entrenamiento y una recompensa distinta. Por eso sus resultados no contradicen los del control final.

Comparamos un baseline de DQN clásico, cinco variantes a 10 millones de transiciones y una extensión del baseline a 20 millones. En las 2.100 partidas de evaluación, ninguna configuración completó el primer nivel. El puntaje sí cambió entre configuraciones y aumentó al duplicar el presupuesto.

### Baseline y protocolo

- Entrenamos desde cero con las semillas 1, 0 y 3 por configuración. Usamos el entorno JAX compartido y su recompensa original con escala 1,0.
- El baseline usa retorno de un paso, replay uniforme en GPU de 20.000 transiciones, minibatch de 32, Adam con tasa `1e-4`, pérdida MSE, sin recorte global de gradiente y descuento `0.99`.
- Recolectamos con 16 entornos paralelos y 4 pasos por entorno. Tras 80.000 transiciones de calentamiento hacemos 16 actualizaciones por bloque de 64 transiciones y sincronizamos la red objetivo cada 250 actualizaciones. Épsilon baja de 1,0 a 0,01 durante el primer millón de transiciones, contado desde el inicio.
- Evaluamos el checkpoint final de cada entrenamiento en 100 partidas sin exploración, con semilla base de evaluación 123. Medimos el promedio de niveles completados por partida y la distribución del avance. Completar el nivel 1 y llegar al nivel 9 son hitos de esa distribución. Registramos también el puntaje, los puntos del tablero comidos, los fantasmas comidos y el tiempo de cómputo.
- Adoptamos como referencia el DQN de Atari en JAX de CleanRL. Adaptamos la recolección paralela y la capacidad del replay al simulador y a la GPU local. Conservamos la recompensa del entorno en sus unidades originales. [DQN de Atari en CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn_atari_jax.py)

### Resultados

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

El [registro por corrida y partida](../../resultados/adicionales/dqn/origen/resultados.json) contiene las configuraciones efectivas y los datos usados para calcular la tabla. El campo `columnas_partidas` indica el orden de los valores de cada partida.

### Motivación de las variantes

- **Exploración.** Comparamos el millón de transiciones de CleanRL con las 250.000 de Dopamine JAX. También probamos 4 millones para medir un cambio proporcional en la dirección opuesta, con el mismo épsilon final y el decaimiento contado desde el inicio. [Configuración de Dopamine JAX](https://github.com/google/dopamine/blob/master/dopamine/jax/agents/dqn/configs/dqn.gin)
- **Descuento.** Con `0.995` una recompensa a 200 pasos conserva cerca del 37 % de su peso, frente al 13 % con `0.99`. Usamos 200 pasos como aproximación a la duración observada de la fase sin píldoras, cuyas medianas por semilla estuvieron entre 151 y 190 pasos.
- **Pérdida.** En un diagnóstico con 98.304 transiciones de los checkpoints de MSE, el 1 % de los errores TD absolutos más grandes concentró cerca del 47 % de la pérdida cuadrática. Elegimos el umbral 50 porque estaba cerca del percentil 90 del error absoluto. Usamos el doble de la pérdida Huber estándar para igualar la pendiente de MSE para errores pequeños. [Mnih et al., métodos de entrenamiento](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf)
- **Tasa de aprendizaje.** Probamos la tasa de Adam de Dopamine JAX y mantuvimos iguales los demás parámetros del optimizador. [Configuración de Dopamine JAX](https://github.com/google/dopamine/blob/master/dopamine/jax/agents/dqn/configs/dqn.gin)
- **Presupuesto.** Duplicamos las transiciones desde cero con las mismas semillas y el mismo calendario de exploración para medir si más entrenamiento mejoraba el avance.

### Conclusiones

Las cinco variantes a 10 millones recogieron menos puntos después de agotar las píldoras que el baseline, en promedio. El decaimiento de 250.000 dio el puntaje medio más alto a ese presupuesto y aumentó los fantasmas comidos de 5,28 a 7,63 por partida. A 20 millones, el puntaje medio del baseline subió un 35,4 % y se comieron más fantasmas. El avance por niveles se mantuvo en cero en ambas comparaciones.
