# Reproducir el análisis de los nueve modelos

Desde la raíz con las dependencias de Python instaladas:

```bash
python -B -m unittest discover -s experimentos/comparacion_final
python -B -m experimentos.comparacion_final.informe figuras_nuevas
```

El segundo comando requiere un directorio de salida **nuevo**. Produce siete PNG y
`metricas.json` desde los registros, sin pesos, entrenamiento ni partidas nuevas.
El informe contrasta los inicios, el orden 34/33/33, las semillas, los resúmenes
y la cadencia de los registros. Los siete primeros registros DQN aún no tienen pérdida.

Los originales están en [resultados/comparacion_final](../../resultados/comparacion_final):
una carpeta por método y semilla, con `config.json`, `training_metrics.csv`,
`evaluation.csv` y `summary.json`. Gumbel conserva además `complete.json`.
Los identificadores de origen y los hashes de entrenamiento documentan las
corridas originales, no las rutas del código reorganizado. Las curvas aquí
se agrupan en 122 intervalos de 163.840 transiciones, no son la media móvil del PPT.
