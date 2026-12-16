# Protocolo y lectura de resultados

La pregunta es qué sistema completa más niveles con el mismo número de interacciones reales. El [protocolo del equipo](../experimentos/PROTOCOLO_COMPARACION.md) fija las condiciones; el [evaluador](../evaluacion/evaluador_comun.py) construye las partidas y agrega resultados.

1. Entrenar cada sistema desde cero con las semillas 0, 1 y 2. El último hito, 19.988.480 transiciones por modelo, es múltiplo de los bloques DQN (16 × 4), PPO (8 × 128) y Gumbel (256 × 64).
2. Aplicar descuento 0,99 y recompensa de entrenamiento de 0,1 × puntos ganados − 10 por muerte. DQN registra el término negativo; PPO y Gumbel registran la magnitud que restan. Una muerte cierra el objetivo de esa vida, no una partida que conserva vidas. Un truncamiento sin muerte conserva el valor futuro al estimar el retorno.
3. Evaluar el último modelo de cada corrida con los mismos 100 inicios: semillas 100, 200 y 300 con 34/33/33 partidas. DQN y PPO eligen la mejor acción legal sin muestrear. Gumbel conserva 16 simulaciones y desactiva el ruido.
4. Calcular primero la media de cada modelo y luego la media y la desviación muestral de las tres medias. Las 900 partidas provienen de nueve entrenamientos. Se conserva una partida truncada por inactividad por método.

## Lectura de la comparación

| Método | Niveles por partida: semillas 0 / 1 / 2 | Llegadas a N2 | Llegadas a N6 |
|---|---|---:|---:|
| DQN | 0,00 / 1,55 / 0,21 | 109/300 | 0/300 |
| PPO con PopArt | 2,64 / 2,47 / 2,74 | 291/300 | 8/300 |
| Gumbel | 6,76 / 7,23 / 8,26 | 300/300 | 240/300 |

Llegar a N6 equivale a completar cinco tableros. La diferencia entre PPO y Gumbel se amplía al sostener el avance. PPO mostró la menor dispersión absoluta entre las medias observadas. Tres semillas no justifican una afirmación de significancia estadística.

Gumbel tiene acceso al simulador durante la decisión: el presupuesto no iguala las simulaciones ni el cómputo. Los tiempos proceden de equipos diferentes y no determinan un ganador en eficiencia. Las pérdidas de DQN (error TD cuadrático), PPO (objetivo recortado, valor y entropía) y Gumbel (dos entropías cruzadas) tampoco están en una unidad común.
