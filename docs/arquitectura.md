# Qué recibe cada agente

En cada paso, [observe y OBS_CHANNELS](../pacman_az/env.py) producen un tensor de 31 filas × 28 columnas × 35 canales en float32, entre 0 y 1. No es una captura de pantalla. La máscara de cuatro acciones legales se obtiene aparte con `legal_actions`.

## 14 mapas: dónde están las cosas

| Índice desde 0 | Información en cada casilla |
|---|---|
| 0, 1 | Pared; puerta de la casa de los fantasmas. |
| 2, 3 | Pastilla normal pendiente; píldora de poder pendiente. |
| 4 | Posición de Pac-Man. |
| 5, 6, 7, 8 | Posición de Blinky, Pinky, Inky y Clyde, respectivamente, cuando están fuera de la casa. |
| 9 | Fantasmas asustados. |
| 10, 11, 12, 13 | Dirección de los fantasmas activos: arriba, izquierda, abajo, derecha. |

Si coinciden varios fantasmas, los canales 9–13 usan proporciones ponderadas con pesos 1, ½, ¼ y ⅛ en el orden de sus identidades. Con Blinky normal y Pinky asustado en la misma casilla, el canal 9 vale ⅓; si solo Blinky está asustado de esos dos, vale ⅔.

## 21 planos constantes: qué ocurre en la partida

Cada valor se repite en las 31 × 28 casillas. Por ejemplo, con dos vidas el canal 18 vale ⅔ en todas ellas, mientras que el canal 4 vale 1 solo donde está Pac-Man.

| Índice | Valor |
|---|---|
| 14, 15 | Tiempo de vulnerabilidad restante / 40; indicador de parpadeo cuando quedan de 1 a 9 pasos. |
| 16, 17 | Modo persecución (1) o dispersión (0); progreso del calendario de modos, saturado en 620 pasos. |
| 18, 19 | Vidas / 3; nivel normalizado como `(min(nivel, 8) - 1) / 7`. |
| 20 | Reservado en cero por compatibilidad. No se observan los contadores de truncamiento. |
| 21 | Pastillas pendientes / 244, incluyendo las de poder. |
| 22, 23, 24, 25 | Dirección de Pac-Man: arriba, izquierda, abajo, derecha, en indicadores separados. |
| 26, 27, 28, 29 | Tiempo hasta salir de la casa / 70, por fantasma en el orden 5–8. Cero si ya está activo. |
| 30, 31, 32, 33 | Acumulador de movimiento / 20, por fantasma en el mismo orden. Indica la fase del próximo avance. |
| 34 | Capturas consecutivas en el período de poder, con tope de cuatro, divididas por cuatro. |

## Cómo lo procesa cada red

- **DQN:** el [recolector](../agentes/dqn/collector.py) separa los 14 mapas y lee una sola copia de los 21 valores. La [red Q](../agentes/dqn/dqn_network.py) combina dos ramas y predice cuatro valores de acción.
- **PPO:** el [actor-crítico](../agentes/ppo/ppo_pacman.py) procesa el tensor completo con convoluciones compartidas. El actor produce cuatro preferencias y el crítico un valor. [PopArt](../experimentos/ppo/popart20m_5704d8cb/popart_core.py) normaliza los objetivos del crítico y compensa la capa de salida.
- **Gumbel:** la [red](../agentes/gumbel/network.py) recibe el tensor completo. Su entrada `s2d` reordena bloques de 2 × 2 de los 14 mapas y proyecta los 21 valores una vez por muestra. La [búsqueda](../agentes/gumbel/search.py) utiliza además el estado interno y `env.step` para explorar continuaciones. La observación compartida no implica el mismo acceso a la dinámica.
