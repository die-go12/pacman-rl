# Protocolo experimental de comparación de algoritmos de aprendizaje por refuerzo en Pac-Man

## 1. Objetivo

Comparar el rendimiento de tres algoritmos de aprendizaje por refuerzo en un entorno común de Pac-Man, considerando su capacidad para maximizar el puntaje, completar niveles y mantener un aprendizaje estable.

Se busca determinar si las diferencias de rendimiento observadas durante la experimentación preliminar se mantienen al utilizar condiciones comunes de entrenamiento y evaluación.

## 2. Algoritmos

| Algoritmo | Enfoque | Responsable |
|---|---|---|
| DQN | Aprendizaje basado en valores | Franco |
| PPO con PopArt | Actor-crítico basado en políticas | Juan Diego |
| Gumbel AlphaZero | Aprendizaje con planificación mediante MCTS | Luis |

## 3. Diseño experimental

La experimentación se divide en dos etapas:

### 3.1. Comparación bajo condiciones comunes

Los tres algoritmos serán entrenados desde cero utilizando el mismo entorno, función de recompensa, presupuesto de interacciones y protocolo de evaluación.

El objetivo es comparar su rendimiento bajo condiciones controladas.

### 3.2. Experimentación individual

Se analizarán las modificaciones y configuraciones exploradas durante el desarrollo de cada algoritmo, incluyendo:

- Modificaciones de la función de recompensa.
- Ajustes de hiperparámetros.
- Normalización del valor.
- Estrategias de exploración.
- Incremento del presupuesto de entrenamiento.

Estos resultados se presentarán separadamente de la comparación principal.

## 4. Configuración común del entorno

| Parámetro | Valor |
|---|---|
| Entorno | Pac-Man implementado en JAX |
| Nivel inicial | 1 |
| Vidas iniciales | 3 |
| Acciones | Arriba, abajo, izquierda y derecha |
| Límite de pasos por partida | 100.000 |
| Límite de pasos sin consumir pastillas | 1.000 |
| Finalización natural | Pérdida de todas las vidas |

Todos los algoritmos utilizarán la misma versión del entorno y las mismas reglas del juego.

## 5. Configuración común de entrenamiento

| Parámetro | Valor |
|---|---|
| Presupuesto nominal | 20.000.000 de transiciones |
| Semillas de entrenamiento | 0, 1 y 2 |
| Factor de descuento (`gamma`) | 0.99 |
| Escala de recompensa (`reward_scale`) | 0.1 |
| Penalización por muerte | −10 |
| Episodic life | Activado |
| Bonificación por completar nivel | 0 |
| Inicialización | Desde cero |
| Entrenamientos por algoritmo | 3 |

### 5.1. Definición de una transición

Una transición corresponde a una interacción efectiva del agente con el entorno:

- Estado actual.
- Acción seleccionada.
- Recompensa obtenida.
- Estado siguiente.
- Información de finalización.

Las actualizaciones de la red neuronal, las muestras reutilizadas del replay buffer y las simulaciones internas de MCTS no se contabilizarán como transiciones reales de entrenamiento.

El costo computacional de estas operaciones se registrará separadamente.

### 5.2. Semillas de entrenamiento

Cada algoritmo será entrenado independientemente utilizando las mismas tres semillas.

| Ejecución | DQN | PPO | Gumbel AlphaZero |
|---|---:|---:|---:|
| 1 | 0 | 0 | 0 |
| 2 | 1 | 1 | 1 |
| 3 | 2 | 2 | 2 |

El objetivo es analizar la variabilidad del aprendizaje y reducir la dependencia de una única inicialización aleatoria.

## 6. Función de recompensa

Se utilizará como referencia la configuración de recompensas de Gumbel AlphaZero, debido a los resultados obtenidos durante la experimentación preliminar.

| Evento | Puntaje original | Recompensa de entrenamiento |
|---|---:|---:|
| Pastilla normal | 10 | +1 |
| Pastilla grande | 50 | +5 |
| Primer fantasma | 200 | +20 |
| Segundo fantasma | 400 | +40 |
| Tercer fantasma | 800 | +80 |
| Cuarto fantasma | 1.600 | +160 |
| Pérdida de una vida | 0 | −10 |
| Bonificación adicional por nivel | 0 | 0 |

La recompensa de entrenamiento se calculará mediante:

$$
r_t = 0.1 \cdot \Delta \mathrm{Score}_t - 10 \cdot \mathbb{1}_{\mathrm{death}}
$$

Donde:

- $\Delta \mathrm{Score}_t$ corresponde al incremento del puntaje original del juego.
- $\mathbb{1}_{\mathrm{death}}$ toma el valor 1 cuando el agente pierde una vida y 0 en caso contrario.

La penalización se aplicará después del escalado.

Ejemplo de implementación:

```python
training_reward = info.reward * 0.1 - 10.0 * info.died
```

La recompensa utilizada para el aprendizaje no modificará el puntaje original del entorno, que se utilizará como métrica de evaluación.

### 6.1. Pérdida de vida y truncamiento

El entorno indica el fin de la partida con `terminated = game_over | truncated`.
Esta señal no basta para calcular el objetivo de valor. Con *episodic life* se utilizará:

```python
terminal_valor = (info.terminated & ~info.truncated) | info.died
```

- **Pérdida de vida:** se aplica la penalización y se corta el valor futuro, incluso si coincide con un límite. Si quedan vidas y no se alcanzó un límite, la partida continúa.
- **Truncamiento sin muerte:** se termina la partida sin penalización por muerte. Se conserva el valor futuro (*bootstrap*) del estado que devolvió el último paso, **antes de reiniciar**. Por ejemplo, en DQN el objetivo de un paso incluye `r + gamma * max Q_objetivo(siguiente, a)`, con el máximo sobre las acciones válidas.

Los retornos y las ventajas no incorporarán recompensas de la partida siguiente.
En evaluación se contará la partida completa, no cada vida como una partida distinta.

## 7. Hiperparámetros específicos

Cada algoritmo conservará los hiperparámetros propios de su implementación, previamente definidos y documentados.

| Algoritmo | Parámetros específicos |
|---|---|
| DQN | Replay buffer, batch size, epsilon decay, target network, learning rate. |
| PPO | Learning rate, clipping, GAE, entropía, minibatches, épocas y PopArt. |
| Gumbel AlphaZero | Simulaciones MCTS, replay buffer, TD(λ), learning rate y actualizaciones por iteración. |

Gumbel AlphaZero utilizará 16 simulaciones MCTS por decisión.

Las configuraciones específicas deberán permanecer constantes entre las tres semillas de cada algoritmo.

## 8. Checkpoints

Se guardará un modelo por semilla en cada hito. La tabla indica las transiciones
reales acumuladas y el número de bloques completos para las configuraciones de
referencia: DQN (16 × 4), PPO con PopArt (8 × 128) y Gumbel AlphaZero (256 × 64).

| Hito nominal | Transiciones efectivas | Bloques DQN (64) | Bloques PPO (1.024) | Bloques Gumbel (16.384) |
|---|---:|---:|---:|---:|
| 5M | 4.997.120 | 78.080 | 4.880 | 305 |
| 10M | 9.994.240 | 156.160 | 9.760 | 610 |
| 15M | 14.991.360 | 234.240 | 14.640 | 915 |
| 20M | 19.988.480 | 312.320 | 19.520 | 1.220 |

Si cambia el tamaño de bloque (entornos paralelos × pasos por entorno), se verificará
que cada hito sea múltiplo del nuevo bloque. Por ejemplo, con 64 × 128 en PPO, el primer
hito corresponde a 610 bloques de 8.192 transiciones.

**Alcanzar un hito no garantiza que se guarde.** Se programará una copia independiente
en cada conteo exacto y se verificará el contador almacenado. Un guardado periódico
cada 200.000 transiciones, por ejemplo, no coincide con estos hitos. No se sustituirá
un hito por el checkpoint más cercano.

El checkpoint final será utilizado para la comparación principal, independientemente de que algún checkpoint intermedio presente mejores resultados.

También se deberán conservar los archivos necesarios para recuperar entrenamientos interrumpidos.

## 9. Protocolo de evaluación

| Parámetro | Valor |
|---|---|
| Semillas base de evaluación | 100, 200 y 300 |
| Partidas por modelo entrenado | 100 |
| Partidas por algoritmo | 300 |
| Total de partidas finales | 900 |
| Exploración adicional | Desactivada |
| Actualización de parámetros | Desactivada |
| Puntaje utilizado | Puntaje original del juego |

### 9.1. Distribución de partidas

| Semilla base | Partidas generadas |
|---|---:|
| 100 | 34 |
| 200 | 33 |
| 300 | 33 |
| **Total** | **100** |

Se generará un conjunto común de 100 condiciones iniciales que será compartido por todos los modelos.

Estas condiciones no serán utilizadas para seleccionar hiperparámetros ni checkpoints.

Las evaluaciones intermedias utilizarán un conjunto independiente de partidas.

### 9.2. Política de evaluación

| Algoritmo | Selección de acciones |
|---|---|
| DQN | Greedy, epsilon = 0 |
| PPO | Acción de mayor probabilidad |
| Gumbel AlphaZero | MCTS con 16 simulaciones y ruido Gumbel desactivado |

### 9.3. Evaluador común

Los tres integrantes utilizarán la misma versión del evaluador común.
Cada integrante cargará su checkpoint y proporcionará un adaptador que reciba el estado
del entorno y una clave aleatoria, y devuelva una acción según la sección 9.2.
Los parámetros permanecerán congelados.

El evaluador generará las condiciones iniciales antes de dividirlas en lotes, ejecutará
partidas completas y registrará las métricas de juego de la sección 10. La pérdida de
una vida no termina la evaluación. Se distinguirá el fin por pérdida de todas las vidas
de los dos límites de seguridad. El puntaje será el del juego, sin escala ni penalización.

El video se grabará por separado con una partida de desarrollo. No se usará para calcular
las métricas ni para seleccionar el checkpoint.

### 9.4. Formato de resultados

Cada integrante conservará los siguientes archivos por modelo y semilla de entrenamiento:

| Archivo | Responsable | Contenido |
|---|---|---|
| `config.json` | Entrenador | Hiperparámetros, semilla, presupuesto efectivo y configuración del modelo. |
| `training_metrics.csv` | Entrenador | Pasos reales, tiempo y métricas de entrenamiento, incluidas las pérdidas propias del método. |
| `evaluation.csv` | Evaluador | Una fila por partida, con identificador, clave inicial, puntaje, niveles, vidas y motivo de término. |
| `summary.json` | Evaluador | Métricas agregadas del modelo, versión del evaluador e identificador del banco de partidas. |
| `gameplay.mp4` | Evaluador, con grabación activada | Clip representativo de desarrollo. |

Si el entrenador registra las métricas en JSONL, se conservará el original y se exportará
una copia en CSV. El evaluador no reconstruye pérdidas de entrenamiento a partir de los pesos.

### 9.5. Ejecución distribuida

Cada integrante podrá entrenar y evaluar en su propio equipo usando el mismo entorno y
evaluador. El tamaño de lote podrá ajustarse a la memoria disponible, sin cambiar las
partidas. Antes de consolidar los resultados se comprobará que coincidan las claves
iniciales, las versiones y las condiciones de evaluación de los nueve modelos.

Se agruparán las tres réplicas de cada algoritmo según la sección 12. Se documentará el
hardware de cada equipo y el costo adicional de búsqueda de Gumbel. Los tiempos obtenidos
en equipos diferentes no permitirán atribuir diferencias de velocidad solo al algoritmo.

## 10. Métricas de comparación

### 10.1. Métricas principales

| Métrica | Descripción |
|---|---|
| Puntaje promedio | Puntaje original obtenido por partida. |
| Niveles completados promedio | Cantidad de tableros completados por partida. |

### 10.2. Métricas secundarias

| Métrica | Descripción |
|---|---|
| Desviación estándar | Variabilidad del rendimiento entre entrenamientos. |
| Nivel máximo | Mayor nivel alcanzado. |
| Tasa de llegada por nivel | Porcentaje de partidas que alcanzan cada nivel. |
| Vidas restantes | Vidas disponibles al ingresar a cada nivel. |
| Muertes por 1.000 pasos | Frecuencia de pérdida de vidas. |
| Pastillas consumidas | Consumo promedio por partida. |
| Fantasmas capturados | Capturas promedio por partida. |
| Duración de partida | Cantidad promedio de pasos. |
| Tiempo de entrenamiento | Tiempo requerido para completar el presupuesto. |
| Truncamientos | Partidas finalizadas por límites de seguridad. |

## 11. Funciones de pérdida

Cada integrante deberá registrar y presentar la evolución de las funciones de pérdida correspondientes a su algoritmo.

| Algoritmo | Señales de entrenamiento |
|---|---|
| DQN | Pérdida TD, error TD y valores Q. |
| PPO | Pérdida del actor, pérdida del crítico y entropía. |
| Gumbel AlphaZero | Pérdida de política y pérdida de valor. |

Las pérdidas se analizarán individualmente para identificar estabilidad, convergencia y posibles problemas de aprendizaje.

No se compararán directamente sus magnitudes entre algoritmos, debido a que representan objetivos matemáticos diferentes.

## 12. Análisis estadístico

Para cada algoritmo y cada métrica principal:

1. Calcular el promedio de las 100 partidas de cada modelo.
2. Mostrar los tres promedios individuales, identificados por semilla de entrenamiento (0, 1 y 2).
3. Reportar la media de esos tres promedios ± su desviación estándar muestral (divisor `n − 1`), con el mismo peso para cada semilla.

La unidad experimental es el entrenamiento, no la partida. Las 300 partidas por
algoritmo corresponden a **tres entrenamientos independientes**. Con `n = 3` se
describirán tendencias y variabilidad, sin afirmar diferencias estadísticamente significativas.

## 13. Archivos que deberá proporcionar cada integrante

- Código fuente de la implementación.
- Configuración completa de hiperparámetros.
- Checkpoints de entrenamiento.
- Registros de métricas y funciones de pérdida.
- Resultados individuales en `evaluation.csv` y resumen en `summary.json`.
- Gráficas de evolución del aprendizaje.
- Videos representativos del comportamiento del agente.
- Especificaciones del hardware utilizado.
- Tiempo total de entrenamiento.

## 14. Validación previa al entrenamiento

Antes de iniciar las ejecuciones definitivas, cada integrante deberá verificar:

- [ ] El agente utiliza el entorno común.
- [ ] La escala de recompensa se aplica una sola vez.
- [ ] La pérdida de una vida aplica una penalización de −10.
- [ ] Perder una vida corta el valor futuro sin reiniciar la partida si quedan vidas y no se alcanza un límite.
- [ ] Un truncamiento sin muerte conserva el valor del último estado anterior al reinicio y no aplica la penalización.
- [ ] Los cuatro hitos de la sección 8 son múltiplos del bloque de transiciones reales utilizado.
- [ ] Se ha probado el guardado por contador exacto, la conservación de los cuatro hitos y la recuperación del entrenamiento.
- [ ] Las métricas de entrenamiento se registran correctamente.
- [ ] La evaluación utiliza las condiciones iniciales comunes.
- [ ] Cada adaptador completa la prueba de desarrollo y exporta las mismas columnas.
- [ ] Con la política de prueba, los tres equipos obtienen las mismas claves iniciales y resultados por partida.

## 15. Consideraciones y limitaciones

La igualdad del presupuesto de interacciones no implica igualdad del costo computacional.

Gumbel AlphaZero dispone de un mecanismo de planificación que utiliza el simulador del entorno, mientras que DQN y PPO seleccionan acciones directamente mediante sus redes neuronales.

Por este motivo, se analizarán separadamente el rendimiento, la eficiencia en el uso de interacciones y el costo computacional.

Solo se compararán tiempos de entrenamiento con el mismo hardware, presupuesto efectivo
y condiciones de medición (software, precisión y tratamiento del tiempo de compilación).
Si se utilizan equipos distintos, se informará el tiempo de cada ejecución junto con
su hardware como referencia, sin clasificar los algoritmos por velocidad.

Los experimentos históricos realizados con diferentes presupuestos o configuraciones de recompensa serán utilizados como evidencia complementaria y no como parte de la comparación controlada principal.
