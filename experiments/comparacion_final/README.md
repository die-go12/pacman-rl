# Evaluación final de Pac-Man: figuras para la exposición

> **Entrega de los tres métodos.** Para regenerar las siete gráficas desde las 900 partidas,
> usar la copia consolidada de `Codigo_Canvas.zip` en `../presentacion/Comparacion_20M_Tres_agentes/`
> (distribuida aparte, no versionada). Descomprimir y ejecutar los comandos desde su carpeta
> `pacman-rl`. Este directorio del repositorio conserva la versión anterior de seis figuras,
> que solo dispone del resumen de DQN y reproduce el análisis previo sin descargar datos.

Desde la raíz de `pacman-rl`, con el entorno de PPO (Python 3.12, JAX y Matplotlib):

```bash
MPLBACKEND=Agg JAX_PLATFORMS=cpu python -B -m experiments.comparacion_final.informe ../figuras_nuevas
python -B -m unittest discover -s experiments/comparacion_final
```

El directorio de salida debe ser nuevo. Se generan seis PNG de 1920 × 1080 y `metricas.json`.
No se cargan pesos, no se entrena y no se juegan episodios. El HTML y los videos del paquete
de exposición son materiales independientes, no salidas de este comando.

- PPO: `resultados/final/ppo/seed{0,1,2}` y `resultados/ppo/comparacion_popart_v1/final/seed{0,1,2}`.
- Gumbel: `resultados/gumbel/comparacion_v1/seed{0,1,2}`, con el subdirectorio `evaluacion_final`.
- DQN: `dqn_20k.json` conserva el resumen de la inspección de las tres corridas oficiales en
  `experimentos/dqn/corridas-comparacion` (revisión 6efbed7, también verificadas en ff87247).
  No contiene las partidas originales ni series de pérdida. No sustituir por las corridas
  de diagnóstico con 40.000 transiciones de memoria.

Las medias principales usan tres entrenamientos independientes, con desviación muestral.
Una llegada al nivel N implica haber completado N−1 tableros. Las vidas se promedian solo
sobre las llegadas. La cuenta de llegadas de DQN al nivel 5 se deduce de la suma de niveles
completados porque no hay partidas que alcancen el 6. La serie de pérdidas usa 122 bloques
de 163.840 transiciones cada uno; el JSON conserva las medias de los diez primeros y diez
últimos bloques por señal y semilla. Las anotaciones describen estas corridas concretas.
