# PPO + PopArt: bono de 20 por tablero completado
Rama exp/ppo-bono20-10m desde 82797dc. Entrega local ask-on-risk, una unidad de ~365 líneas, sin publicación.
Pruebas: unittest en WSL rl-ppo, control de restauración y ejecución GPU. Riesgo: sin modificación de interfaces o datos existentes.

## Specs
S1. «ok hazlo» en respuesta a la propuesta de añadir +20 solo al entrenamiento desde 2.998.272 hasta 9.994.240 pasos en las semillas 0/1/2. Conservar optimizador, RNG, estados, PopArt y calendario original de 20M.
S2. «de tal manera que sea aparte y no sobreescriba o reemplace lo que ya tenemos»: directorio nuevo y verificación de huellas. No reentrenar ni modificar el control.
S3. «y que siga el metodo de evaluacion ya definido»: cierre fijo de 10M frente a 10M; pesos congelados, greedy, puntaje real, 100 partidas por modelo con claves idénticas 100/200/300 (34/33/33). No seleccionar modelos con esas partidas. Video de desarrollo separado, métricas y gráficas.

## Tasks
- [x] T1 (S1–S3, inline, 243e960, RED → GREEN 3/3) Una variante inseparable de su control pareado: runner privado, pruebas, documentación y verificación de arranque.
- [x] T2 (S1–S3, inline, ejecutado con 243e960) Ejecución secuencial local, verificación de 600 partidas, archivos y resultados. Sin cambios de código.

## Log
L1. ok hazlo , de tal manera que sea aparte y no sobreescriba o reemplace lo que ya tenemos , y que siga el metodo de evaluacion ya definido
L2. 2026-12-14. No hubo tableros completados en el prefijo de ninguna semilla. Comparar niveles completados por partida y puntaje bruto; registrar además llegadas al nivel 3, vidas y truncamientos. Mantener margen en disco; conservar los hitos 5M y 10M. RDD desactivado globalmente.
L3. 2026-12-14. T1: antes del bono falló la recompensa de cierre; después pasaron 3/3 pruebas y las tres restauraciones exactas. Prueba temporal de guardado, lectura, dos gráficas y un clip correcta. Sin cambios a comandos anteriores. RDD desactivado; riesgo: ninguno.
L4. 2026-12-14. Suite común y entrenador previo: 9/10 en GPU. La igualdad binaria tras reanudar el piloto de 32 pasos falló en GPU y pasó en CPU. En la repetición difirieron 39/1.921.701 parámetros (máximo absoluto 7,46 × 10⁻⁹ o menos). No se asume determinismo bit a bit ni se altera la prueba.
L5. 2026-12-14 18:18:58 Lima. T1: 243e960 (390 líneas nuevas; RDD desactivado). T2: inició en GPU, semilla 0 restaurada. Salida resultados/ppo/bono20_10m_v1, registro resultados/ppo/bono20_log_20261214_181858/ejecucion.log. Concuerdan las huellas del checkpoint de origen, del ejecutor y del banco. Pendientes los hitos, las 600 partidas, las gráficas, los clips y la verificación final de las fuentes.
L6. 2026-12-14 19:34:16 Lima. T2 completada: 6 checkpoints nuevos, 6 CSV de 100 inicios idénticos sin truncamientos, 2 gráficas, 6 clips y 144/144 huellas originales intactas. A 9.994.240 pasos, control frente a +20: puntaje 6.658,93 ± 253,36 frente a 5.292,50 ± 1.020,76; niveles por partida 1,147 ± 0,025 frente a 0,817 ± 0,318 (media ± desviación muestral de tres semillas). Por semilla: 1,12/1,17/1,15 frente a 0,45/0,99/1,01.
L7. Llegadas a nivel 2: 261 frente a 209 (1/2/3 vidas: 92/156/13 frente a 85/116/8); a nivel 3: 81 frente a 34, sobre 300 por condición. Sin mejora observada con +20. Comparación exploratoria: la semilla 0 ya difería antes de recibir el primer bono. El estudio de 20M permanece separado.
