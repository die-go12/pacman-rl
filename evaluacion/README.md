# Evaluador común de Pac-Man

Usar desde la raíz del repositorio con las dependencias de `requirements.txt`.
El evaluador no entrena, no cambia el entorno y no necesita el replay buffer.

## Probar sin gastar las partidas finales

```bash
python -m evaluacion --salida resultados/prueba_comun
```

Esta prueba juega tres partidas de desarrollo con una política aleatoria legal.
Antes de comparar modelos, revisar que coincidan las claves y los resultados de
esta prueba en los tres equipos. Cada ejecución requiere una carpeta nueva.
Para usar menos memoria, añadir `--lote 1`. Con `--video`, el visor graba un clip
independiente de 15 segundos con semilla 4242, sin guardar imágenes de las 100 partidas.

En la copia que contiene el código y las dependencias de PPO se puede probar
`--ppo RUTA_DEL_MODELO`. La carpeta debe contener `config.json` con `SEED` y
`params.msgpack`. No se utiliza este comando para puntuar un modelo en el examen final.

## Conectar una política

Cada equipo carga sus propios pesos una sola vez. El adaptador debe ser una función
JAX compatible con `jit` y `vmap` que reciba `(estado, clave)` de **una** partida y
devuelva una acción entera escalar. Usar `env.legal_actions(estado)` para enmascarar
acciones bloqueadas. DQN usa la mayor Q legal, PPO la mayor probabilidad y Gumbel
16 simulaciones sin ruido de exploración. No reiniciar el entorno en el adaptador.

```python
from evaluacion import evaluar

def evaluar_modelo(politica, algoritmo, semilla, final=False):
    conjunto = "final" if final else "desarrollo"
    return evaluar(
        politica, algoritmo=algoritmo, semilla_entrenamiento=semilla,
        salida=f"resultados/{conjunto}/{algoritmo}/seed{semilla}",
        final=final, lote=5, video=False,
    )
```

Usar `dqn`, `ppo` o `gumbel` y la semilla **real** del entrenamiento (0, 1 o 2).
Activar `final=True` solo para el modelo definitivo. No seleccionar pesos con estas partidas.
Las semillas 100, 200 y 300 generan 34, 33 y 33 partidas, respectivamente.

## Leer y consolidar resultados

- `evaluation.csv` identifica cada partida por semilla base e índice desde cero.
  `vidas_al_entrar` es un objeto JSON por nivel alcanzado a partir del segundo.
  `fin` distingue `fin_vidas`, `sin_comer` y `limite_pasos`.
- `summary.json` registra las medias, porcentajes, truncamientos y la huella
  `banco` de las claves iniciales. Comparar la huella entre los nueve modelos.
  Las vidas por nivel se promedian solo entre las partidas que llegaron a él.
- El entrenador conserva la configuración y las curvas de pérdida por separado.

```python
import json
from pathlib import Path
from evaluacion import consolidar

carpeta = Path("resultados/final/dqn")
resumenes = [json.loads((carpeta / f"seed{i}/summary.json").read_text(encoding="utf-8"))
             for i in range(3)]
print(consolidar(resumenes))
```

La desviación es muestral entre las tres medias de entrenamiento, no entre 300 partidas.
Ver el [protocolo completo](../experimentos/PROTOCOLO_COMPARACION.md).
