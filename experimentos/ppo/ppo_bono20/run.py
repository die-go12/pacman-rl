"""Bono de nivel para PPO: rama privada 3M → 10M, sin alterar el estudio de 20M."""
import argparse
import csv
import gc
import hashlib
import io
import json
from pathlib import Path
import shutil
import time

from flax import serialization
import jax
import numpy as np

from evaluacion import evaluador_comun as common
from experiments.popart20m_5704d8cb import popart_core
from experiments.ppo_comparacion import entrenar
from ppo import ppo_pacman as ppo
from ppo.checkpointed_ppo import atomic_write, json_bytes


ROOT = Path(ppo.RAIZ)
SOURCE = entrenar.OUTPUT_ROOT / "final"
OUT = ROOT / "resultados/ppo/bono20_10m_v1"
BLOCK, PREFIX, MID, STOP = 976, 2928, 4880, 9760
BANK = "6ff3525481b4a138952226c4ae16effaadf07cca1dbc6ad1245dd0a93bf87267"
ARMS = ("control", "bono20")


def modules():
    core, runner = popart_core.isolated_modules()
    original = core.training_reward

    def with_bonus(info, *args):
        return original(info, *args) + 20.0 * info.level_cleared

    core.training_reward = with_bonus
    return core, runner


def reserve(mib=0):
    free = shutil.disk_usage(ROOT).free // 2**20
    if free < 512 + mib:
        raise OSError(f"Espacio insuficiente: {free} MiB. Reservar {512 + mib} MiB.")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest():
    files = [Path(__file__), Path(common.__file__), Path(entrenar.__file__)]
    for folder in (SOURCE, ROOT / "resultados/final/ppo"):
        files.extend(x for x in folder.rglob("*") if x.is_file())
    return dict(inputs={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
                seed=[0, 1, 2], reward_bonus=20, start=PREFIX*1024, stop=STOP*1024,
                schedule=19_988_480, bank=BANK, gpu=jax.devices()[0].device_kind,
                jax=jax.__version__, primary=["niveles_completados", "puntaje"])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def store(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"El archivo previo difiere: {path}")
    else:
        atomic_write(path, data)


def table(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def checkpoint(folder, n):
    return folder / "checkpoints" / f"checkpoint_{n:06d}.msgpack"


def verify_bank(summary, seed):
    expected = dict(algoritmo="ppo", semilla_entrenamiento=seed, conjunto="final",
                    partidas=100, version=1, banco=BANK)
    if any(summary.get(k) != v for k, v in expected.items()):
        raise ValueError("Evaluación incompatible con el banco común.")


def prepare(seed):
    src = SOURCE / f"seed{seed}"
    _, runner = modules()
    base = entrenar._plan(runner, seed, False)["config"]
    if base != read(src / "config.json") or base["NUM_UPDATES"] != 19_520:
        raise ValueError("La receta o las fuentes originales cambiaron.")
    with (src / "training_metrics.csv").open(encoding="utf-8") as f:
        history = list(csv.DictReader(f))[:STOP]
    if ([int(r["actualizaciones"]) for r in history] != list(range(1, STOP + 1))
            or any(float(r["niveles_superados"]) != 0 for r in history[:PREFIX])):
        raise ValueError("No se puede compartir el prefijo sin niveles completados.")
    _, init, advance = runner.prepare_runner(base, BLOCK)
    template = jax.jit(init)(jax.random.PRNGKey(seed))
    path = checkpoint(src, PREFIX)
    state, seconds = runner.load_checkpoint(path, template, base, PREFIX)
    saved = serialization.msgpack_restore(path.read_bytes())["runner"]
    restored = serialization.to_state_dict(jax.device_get(state))
    jax.tree.map(np.testing.assert_array_equal, restored, saved)
    runner.load_checkpoint(checkpoint(src, STOP), template, base, STOP)
    config = dict(base, LEVEL_BONUS=20, BONUS_AFTER_UPDATE=PREFIX, STOP_UPDATE=STOP,
                  ACTUAL_TIMESTEPS=STOP*1024, PARENT_SHA256=digest(path),
                  BONUS_CODE_SHA256=digest(Path(__file__)))
    print(f"RESTORED seed={seed} step={int(state[0].step)} prefix={PREFIX*1024}", flush=True)
    return runner, state, seconds, config, jax.jit(lambda s: advance(s, BLOCK)), history


def train(seed):
    runner, state, seconds, cfg, advance, control = prepare(seed)
    folder = OUT / "bono20" / f"seed{seed}"
    (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
    store(folder / "config.json", json_bytes(cfg))
    rows = control[:PREFIX]
    for start, end in ((PREFIX, MID), (MID, STOP)):
        path = checkpoint(folder, end)
        reserve(32)
        if not path.exists():
            blocks = []
            for u in range(start + BLOCK, end + 1, BLOCK):
                reserve(32)
                t = time.perf_counter()
                state, block = jax.block_until_ready(advance(state))
                seconds += time.perf_counter() - t
                block = jax.device_get(block)
                for key in ("perdida_actor", "perdida_valor", "entropia", "popart_sigma"):
                    if not np.isfinite(block[key]).all():
                        raise FloatingPointError(key)
                blocks.append(block)
                print(f"TRAIN seed={seed} steps={u*1024} cleared={block['niveles_superados'].sum()} "
                      f"seconds={seconds:.1f}", flush=True)
            metrics = jax.tree.map(lambda *a: np.concatenate(a), *blocks)
            reserve(28)
            runner.save_checkpoint(path, state, cfg, end, seconds, metrics)
        state, seconds = runner.load_checkpoint(path, state, cfg, end)
        metrics = serialization.msgpack_restore(path.read_bytes())["metrics"]
        for i, u in enumerate(range(start+1, end+1)):
            rows.append(dict(actualizaciones=u, pasos_entorno=u*1024,
                             segundos_entrenamiento_acum=seconds if u == end else "",
                             **{k: arr[i].item() for k, arr in metrics.items()}))
        print(f"VERIFIED seed={seed} checkpoint={end}", flush=True)
    store(folder / "training_metrics.csv", table(rows))
    folder = OUT / "control" / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    store(folder / "training_metrics.csv", table(control))
    store(folder / "config.json", json_bytes(dict(read(SOURCE / f"seed{seed}/config.json"),
          LEVEL_BONUS=0, STOP_UPDATE=STOP, ACTUAL_TIMESTEPS=STOP*1024)))


def frozen(arm, seed):
    folder = SOURCE if arm == "control" else OUT / "bono20"
    path = checkpoint(folder / f"seed{seed}", STOP)
    params, meta = popart_core.raw_params_from_checkpoint(path)
    if meta["updates"] != STOP:
        raise ValueError("Checkpoint fuera del presupuesto.")
    return ppo.politica(params, greedy=True)


def evaluate(arm, seed):
    path = OUT / arm / f"seed{seed}" / "evaluacion"
    if not path.exists():
        reserve(5)
        common.evaluar(frozen(arm, seed), algoritmo="ppo", semilla_entrenamiento=seed,
                       salida=path, final=True, lote=5, video=False)
    summary = read(path / "summary.json")
    verify_bank(summary, seed)
    with (path / "evaluation.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    starts = list(common._banco(common.FINAL))
    if len(rows) != 100:
        raise ValueError("Faltan partidas.")
    for r, (s, i, key, _) in zip(rows, starts, strict=True):
        if (int(r["semilla_evaluacion"]), int(r["episodio"]), r["clave_inicio"]) != (
                s, i, f"{key[0]}:{key[1]}"):
            raise ValueError("Condiciones iniciales distintas.")
        for k in ("puntaje", "pasos", "nivel", "niveles_completados", "muertes", "pastillas", "fantasmas"):
            r[k] = int(r[k])
        r["vidas_al_entrar"] = json.loads(r["vidas_al_entrar"])
    if any(summary[k] != value for k, value in common._resumen(rows).items()):
        raise ValueError("Los resultados no coinciden con el resumen.")
    print(f"EVAL {arm} seed={seed} score={summary['puntaje_promedio']}", flush=True)
    return summary


def report():
    from .evidence import render
    results, lines = {}, []
    for arm in ARMS:
        series = [evaluate(arm, s) for s in range(3)]
        results[arm] = common.consolidar(series)
        for r in series:
            lines.append(dict(variante=arm, semilla=r["semilla_entrenamiento"],
                              puntaje=r["puntaje_promedio"], niveles=r["niveles_completados_promedio"],
                              maximo=r["nivel_maximo"], truncamientos=r["truncamientos"],
                              **{f"L{n}": r["por_nivel"].get(str(n), {}).get("llegadas", 0)
                                 for n in range(2, 8)}))
    store(OUT / "resumen.csv", table(lines))
    store(OUT / "consolidado.json", json_bytes(results))
    render(OUT, lines, frozen, reserve, store)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "start", "resume"),
                        help="Verificar sin escribir, iniciar en carpeta nueva o retomar el mismo experimento.")
    mode = parser.parse_args(argv).mode
    if mode == "start" and OUT.exists():
        raise FileExistsError(OUT)
    if jax.default_backend() != "gpu" or common.FINAL != ((100, 34), (200, 33), (300, 33)):
        raise RuntimeError("Se requiere GPU y el protocolo acordado.")
    reserve(170 if mode == "start" else 0)
    if mode == "check":
        for seed in range(3):
            prepare(seed)
            jax.clear_caches()
        print("PREFLIGHT OK", flush=True)
        return
    baseline = manifest()
    if mode == "start":
        OUT.mkdir()
        atomic_write(OUT / "manifest.json", json_bytes(baseline))
    elif read(OUT / "manifest.json") != baseline:
        raise ValueError("No coinciden las huellas de origen.")
    for seed in range(3):
        train(seed)
        jax.clear_caches()
        gc.collect()
    if manifest() != baseline:
        raise ValueError("El control cambió antes de evaluar.")
    report()
    if manifest() != baseline:
        raise ValueError("Cambió el origen durante la ejecución.")
    store(OUT / "complete.json", json_bytes(dict(partidas=600, originales_intactos=True)))
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
