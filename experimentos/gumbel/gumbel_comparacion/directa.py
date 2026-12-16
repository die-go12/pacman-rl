"""Evaluación adicional de la política sin árbol. No entrena ni reescribe el control."""
import argparse
import csv
import json
from pathlib import Path
import time
from unittest.mock import patch

import jax.numpy as jnp

from experimentos.gumbel.gumbel_comparacion import run

BASE = run.ROOT
OUT = run.OUT / "ablacion"


def policy(api, cfg, params):
    c = api.train.build_components(run.eval_config(cfg), api.env)

    def act(state, key):
        del key
        batch = api.jax.tree.map(lambda x: x[None], state)
        # Mismos logits enmascarados que en la raíz de la búsqueda oficial.
        logits, _, legal = api.search.evaluate(api.env, c.net.apply, c.support, params, batch)
        action = jnp.argmax(logits[0]).astype(jnp.int32)
        valid = legal[0, action] & jnp.all(~legal[0] | jnp.isfinite(logits[0]))
        # El evaluador común aborta si observa cualquier acción fuera de rango.
        return jnp.where(valid, action, jnp.int32(-1))

    return act


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def keys(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return [(x['semilla_evaluacion'], x['episodio'], x['clave_inicio'])
                for x in csv.DictReader(stream)]


def evaluate(seed, final):
    start = time.monotonic()
    mode = f'sin_busqueda/seed{seed}' if final else 'piloto'
    target = OUT / mode
    if target.exists():
        raise FileExistsError(target)
    if final and not (OUT / 'piloto/verificacion.json').is_file():
        raise FileNotFoundError('Ejecute el modo piloto antes de evaluar los modelos finales.')
    if final and load(OUT / 'piloto/verificacion.json')['script_sha256'] != run.digest(Path(__file__)):
        raise ValueError('El piloto no corresponde al programa actual')
    official, _, _ = run.plan(seed)
    prior = official / ('evaluacion_final' if final else 'desarrollo')
    if not (official / 'complete.json').is_file() or not (prior / 'summary.json').is_file():
        raise FileNotFoundError(f'Se requieren los pesos de la corrida y la evaluación de control en {prior}')
    record = load(official / 'complete.json')
    control = load(prior / 'summary.json')
    api = run.runtime()
    if control['jax'] != api.jax.__version__ or record['config']['num_simulations'] != 16:
        raise ValueError('Cambió la referencia de la comparación')
    sources = [Path(__file__), Path(run.__file__), Path(api.env.__file__),
               Path(api.common.__file__), Path(api.search.__file__), BASE / 'agentes/gumbel/network.py',
               official / 'complete.json', official / record['checkpoint'],
               prior / 'evaluation.csv', prior / 'summary.json']
    pins = {str(p.relative_to(BASE)): run.digest(p) for p in sources}
    print(f'INICIO {mode} | semilla {seed} | {api.jax.devices()[0].device_kind} | lote 5', flush=True)
    # Se conserva el cargador oficial, incluidas todas las comprobaciones de pesos.
    with patch.object(run, 'policy', policy):
        direct = run.load_policy(api, seed)
    rows = api.common._filas
    total = 100 if final else 3

    def progress(*args):
        for i, item in enumerate(rows(*args), 1):
            if i % 10 == 0 or i == total:
                print(f'{mode}: {i}/{total} ({time.monotonic()-start:.1f} s)', flush=True)
            yield item

    with patch.object(api.common, '_filas', progress):
        result = api.common.evaluar(direct, algoritmo='gumbel', semilla_entrenamiento=seed,
                                    salida=target, final=final, lote=5, video=False)
    observed = keys(target / 'evaluation.csv')
    if not (len(observed) == len(set(observed)) == result['partidas'] == total
            and observed == keys(prior / 'evaluation.csv')
            and result['banco'] == control['banco']
            and result['version'] == control['version']
            and result['semilla_entrenamiento'] == control['semilla_entrenamiento'] == seed):
        raise ValueError('La evaluación no coincide con los inicios del control')
    if any(run.digest(BASE / name) != digest for name, digest in pins.items()):
        raise ValueError('Cambió un archivo de referencia')
    elapsed = time.monotonic() - start
    stamp = dict(seed=seed, bank=result['banco'], matched=len(observed),
                 training_simulations=16, evaluation_simulations=0, real_steps=record['steps'],
                 action='argmax(masked_prior_logits)', checkpoint_sha256=record['sha256'],
                 script_sha256=run.digest(Path(__file__)), inputs=pins, elapsed_seconds=elapsed,
                 csv_sha256=run.digest(target / 'evaluation.csv'),
                 summary_sha256=run.digest(target / 'summary.json'))
    with (target / 'verificacion.json').open('x', encoding='utf-8') as stream:
        json.dump(stamp, stream, indent=2)
    print(f"VERIFICADO {mode} | {total}/{total} | niveles {result['niveles_completados_promedio']:.2f}"
          f" | puntaje {result['puntaje_promedio']:.1f} | truncamientos {result['truncamientos']}"
          f" | {elapsed:.1f} s", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modo', choices=['piloto', '0', '1', '2'],
                        help='piloto de tres partidas o semilla del modelo para 100 partidas emparejadas')
    args = parser.parse_args()
    evaluate(0 if args.modo == 'piloto' else int(args.modo), args.modo != 'piloto')
