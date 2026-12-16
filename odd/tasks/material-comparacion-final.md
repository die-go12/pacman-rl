# Material para la comparación final de Pac-Man
Rama exp/material-comparacion-final desde 3a22b4a. Entrega local ask-on-risk, 331 líneas de análisis más esta bitácora; archivos de datos y medios fuera del repositorio.
Pruebas: unittest, contraste con los registros de las partidas, revisión visual y ffprobe. Sin entrenar, publicar ni repetir la prueba oficial.

## Specs
- S1. «haz lo que queda pendiente»: «Tabla comparativa con medias y desviaciones estándar», «Gráficas de puntaje y niveles completados» y «Análisis de estabilidad entre semillas». Comprobar las nueve medias según el protocolo, sin confundir los máximos con los niveles completados.
- S2. «Análisis de supervivencia y conservación de vidas», «Análisis del costo computacional» y «Gráficas de evolución de las funciones de pérdida». Usar solo las mediciones disponibles, por método.
- S3. «Videos comparativos de los agentes» y «Consolidar el código de los tres algoritmos». Usar partidas de desarrollo y archivos identificados. No sustituir DQN por una versión antigua. «si»: descarga de DQN autorizada según L8.

## Tasks
- T1 [S1] Verificado, inline, unidad analítica sin escritores paralelos. RED: módulo ausente. GREEN: 4 pruebas. Commit eb87a43.
- T2 [S2] Verificado, inline, entrega local a partir de eb87a43: nueve registros y siete figuras. Evidencia L9.
- T3 [S3] Verificado, inline: paquetes y videos actualizados, conservando la entrega previa. Evidencia L10 y L11.

## Log
- L1. haz lo que queda pendiente
- L2. 2026-12-15. Se dispone de seis CSV de evaluación locales y del resumen verificado por semilla de DQN (6efbed7, replay 20k, decay 1M). El histórico 2796d00 no sustituye los archivos de Franco. Se requiere autorización específica para transferir esos archivos desde GitHub. No hay cambios en archivos compartidos. RDD: desactivado globalmente.
- L3. T1: 9/9 pares de medias y seis desviaciones contrastados; imágenes 01–03 inspeccionadas. Se comprobaron las claves y los resúmenes contra 600 filas locales; se usaron resultados verificados de DQN para las otras 300. Sin cambios a la evaluación.
- L4. T2: gráficas 04–06 y tabla de Comparacion.html; verificadas 19.520 filas por réplica PPO y 1.220 por réplica Gumbel. Medias de vidas condicionales a las llegadas. Tiempos por separado; no se conoce el tiempo DQN con esta evidencia.
- L5. T3: en ../presentacion/Comparacion_20M_20261215 se generaron Comparacion.html, Material_exposicion.zip y Codigo_datos_PPO_Gumbel.zip. Tras detener un render propio sin progreso en GPU, se grabó Gumbel en CPU con la misma política. Seis clips del visor y uno comparativo: 450 cuadros cada uno (15 s), semilla del visor 4242. Sin entrenamientos ni evaluaciones oficiales nuevas.
- L6. Pruebas: unittest discover -s experiments/comparacion_final (4 correctas); unittest discover -s tests -p test_evaluador_comun.py desde el paquete extraído (7 correctas). El JSON regenerado coincide byte por byte. Revisión de imágenes, enlaces HTML, huellas y archivos ZIP satisfactoria. No hay comando anterior que comparar. Risk: none. RDD: disabled/unmanaged.
- L7. Pendiente autorización de descarga en modo de lectura para die-go12/pacman-rl mediante la sesión de GitHub CLI. Conservar el código local y los artefactos. No reemplazar la muestra oficial por las pruebas de optimización.
- L8. 2026-12-15. «si» a descargar mediante la sesión actual de GitHub CLI código, registros, pesos y videos oficiales de DQN de die-go12/pacman-rl. GET solamente, sin publicar. Se selecciona 6efbed7 por ser la entrega de los controles oficiales de Franco. Los archivos descargados y la entrega ampliada van en carpetas locales nuevas, sin sustituir la entrega anterior.
- L9. Las 33 entradas oficiales de DQN coinciden en 6efbed7 y main. Se comprobó el identificador Git de los 48 archivos y la guía de corridas. Claves 100/200/300 idénticas en 900 filas; 68.076 registros de entrenamiento. Se validaron los tiempos por equipo y las vidas solo entre llegadas. Las siete filas iniciales de cada DQN sin pérdida son calentamiento.
- L10. En ../presentacion/Comparacion_20M_Tres_agentes se consolidaron la entrega y las fuentes. Los tres comparativos Full HD usan el mismo inicio de desarrollo 151. Los doce MP4 tienen 450 cuadros y 15 segundos. Sin alterar los originales de Franco ni jugar el banco oficial.
- L11. En la copia de entrega, RED por ausencia de entradas DQN en el resumen anterior, GREEN con 5 pruebas y 7 del evaluador. El comando de generación usa la misma interfaz. No cambian los resultados primarios ni las figuras 01–05; las ampliaciones cubren DQN. Codigo_Canvas.zip (SHA-256 556b9c150098eb…) regeneró las siete imágenes y el JSON byte a byte en un directorio aislado. Codigo_y_pesos.zip (a21eedb6c4dbbf…) incluye 18 archivos de pesos. Material_exposicion.zip (670d72ee9ba63a…) incluye el HTML y los recursos. No se subió contenido ni se modificaron entrenadores. RDD desactivado; Risk: none.
