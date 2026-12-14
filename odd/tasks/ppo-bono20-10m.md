# PPO + PopArt: bono de 20 por tablero completado
Rama exp/ppo-bono20-10m desde 82797dc. Entrega local ask-on-risk, una unidad de ~365 líneas, sin publicación.
Pruebas: unittest en WSL rl-ppo, control de restauración y ejecución GPU. Riesgo: sin modificación de interfaces o datos existentes.

## Specs
S1. «ok hazlo» en respuesta a la propuesta de añadir +20 solo al entrenamiento desde 2.998.272 hasta 9.994.240 pasos en las semillas 0/1/2. Conservar optimizador, RNG, estados, PopArt y calendario original de 20M.
S2. «de tal manera que sea aparte y no sobreescriba o reemplace lo que ya tenemos»: directorio nuevo y verificación de huellas. No reentrenar ni modificar el control.
S3. «y que siga el metodo de evaluacion ya definido»: cierre fijo de 10M frente a 10M; pesos congelados, greedy, puntaje real, 100 partidas por modelo con claves idénticas 100/200/300 (34/33/33). No seleccionar modelos con esas partidas. Video de desarrollo separado, métricas y gráficas.

## Tasks
- [x] T1 (S1–S3, inline, RED → GREEN 3/3) Una variante inseparable de su control pareado: runner privado, pruebas, documentación y verificación de arranque.
- [ ] T2 (S1–S3, inline, pendiente) Ejecución secuencial local, comprobación de las salidas y reporte. Sin cambios de código previstos.

## Log
L1. ok hazlo , de tal manera que sea aparte y no sobreescriba o reemplace lo que ya tenemos , y que siga el metodo de evaluacion ya definido
L2. 2026-12-14. No hubo tableros completados en el prefijo de ninguna semilla. Comparar niveles completados por partida y puntaje bruto; registrar además llegadas al nivel 3, vidas y truncamientos. Mantener margen en disco; conservar los hitos 5M y 10M. RDD desactivado globalmente.
L3. 2026-12-14. T1: antes del bono falló la recompensa de cierre; después pasaron 3/3 pruebas y las tres restauraciones exactas. Prueba temporal de guardado, lectura, dos gráficas y un clip correcta. Sin cambios a comandos anteriores. RDD desactivado; riesgo: ninguno.
L4. 2026-12-14. Suite común y entrenador previo: 9/10 en GPU. La igualdad binaria tras reanudar el piloto de 32 pasos falló en GPU y pasó en CPU. En la repetición difirieron 39/1.921.701 parámetros (máximo absoluto 7,46 × 10⁻⁹ o menos). No se asume determinismo bit a bit ni se altera la prueba.
