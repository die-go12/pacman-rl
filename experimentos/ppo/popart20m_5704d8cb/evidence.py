"""Fixed development replay, CPU evidence and exclusive verified archive.

The all phase launches separate replay (CUDA) and render (CPU) children in order.
Only replay imports JAX. Package is a public recovery phase, not another evaluation.
"""
import argparse
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import zipfile

from . import experiment as exp
from .experiment import atomic_write, digest, read_json, write_json

VIDEO = dict(width=1280, height=720, fps=30, seconds=36)
ARM_LABEL = "PPO PopArt"
LOSS_NOTES = """PopArt loss units and interpretation
Actor: negative mean min(ratio*A, clip(ratio, .8,1.2)*A); minibatch-normalized A.
Critic: normalized clipped half-MSE. The old raw rollout value and raw target
are converted using the NEW rollout mean/sigma. Normalized clip width=.2/sigma.
Total=actor+.5*normalized_value_loss-.01*entropy. Negative actor/total is valid.
raw_equivalent_value_loss=normalized_value_loss*sigma^2 is a separate diagnostic.
Do not compare normalized critic loss to the control's raw critic loss as the same
objective, and do not rank policy quality by smaller loss. Sigma changes the units.
Grey=one-update means; color=moving mean200. Undefined explained variance stays NA.
Gradient norm is the combined native gradient before clipping, not separate actor
or critic gradients; global_clip_factor=min(1,.5/max(norm,1e-12)) as implemented.
Adam moments remain unchanged at output compensation: no coordinate invariance claim.
"""


def verify_protected(runtime):
    inventory = read_json(Path(runtime) / "protected_files.json")
    rows = inventory if isinstance(inventory, list) else [dict(path=k, sha256=v) for k, v in inventory.items()]
    total = 0
    for row in rows:
        path = exp.local_path(row["path"])
        if digest(path) != row["sha256"] or ("bytes" in row and path.stat().st_size != row["bytes"]):
            raise ValueError(f"A protected old file changed: {path}")
        total += path.stat().st_size
    return dict(passed=True, files=len(rows), bytes=total, manifest_sha256=digest(Path(runtime) / "protected_files.json"))


def final_guard(runtime, output):
    supervisor = read_json(Path(runtime) / "supervisor.json")
    if (supervisor.get("phase") != "finalizing" or supervisor.get("worker_alive") is not False
            or supervisor.get("training_returncodes") != {str(i): 0 for i in range(3)}
            or supervisor.get("heldout_returncode") != 0):
        raise ValueError("Evidence requires all training/test workers exited successfully.")
    plan = exp.load_plan(runtime, output)
    complete = read_json(Path(output) / "complete.json")
    identities = exp.model_identities(output, plan)
    if (not complete.get("passed") or complete.get("models") != identities
            or complete.get("plan_sha256") != digest(Path(output) / "plan.json")
            or complete.get("heldout_seed") != exp.HOLDOUT
            or complete.get("heldout_complete_sha256") != digest(Path(output) / "holdout/complete.json")):
        raise ValueError("Final model/test completion identities changed.")
    heldout = read_json(Path(output) / "holdout/complete.json")
    if (heldout.get("models") != identities or heldout.get("seed") != exp.HOLDOUT
            or set(heldout["evaluation_sha256"]) != {name + ".json" for name in identities}):
        raise ValueError("The fixed six-model heldout receipt changed.")
    for name, sha in heldout["evaluation_sha256"].items():
        if digest(Path(output) / "holdout" / name) != sha:
            raise ValueError("A heldout raw evaluation changed.")
    return plan, identities


def replay(runtime, output):
    """One64-env exact replay per final, retaining only fixed game0 history."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from ppo import frozen_policy_diagnostic as frozen
    from ppo.ppo_pacman import env
    plan, models = final_guard(runtime, output)
    folder = Path(output) / "evidence/replays"
    folder.mkdir(parents=True, exist_ok=True)
    if (Path(output) / "evidence/replay_complete.json").exists():
        raise ValueError("Fixed development replays already completed; use render/package recovery.")
    write_json(Path(output) / "evidence/replay_started.json", dict(models=models,
        plan_sha256=digest(Path(output) / "plan.json"), utc=exp.now()))

    @jax.jit
    def capture(params):
        rng, reset_key = jax.random.split(jax.random.PRNGKey(1000))
        states = jax.vmap(env.reset)(jax.random.split(reset_key, 64))
        buffers = jax.tree.map(lambda x: jnp.zeros((10001,) + x.shape[1:], x.dtype).at[0].set(x[0]), states)
        scalar = dict(action=jnp.zeros(10000, jnp.int32), probability=jnp.zeros((10000, 4)),
            value=jnp.zeros(10000), raw_reward=jnp.zeros(10000), died=jnp.zeros(10000, bool),
            truncated=jnp.zeros(10000, bool))
        entries = jnp.full((64, 2), -1, jnp.int32)
        def tick(carry):
            time, states, rng, buffers, scalar, entries = carry
            rng, action_key = jax.random.split(rng)
            def select(state, key):
                pi, value = frozen.NETWORK.apply(params, env.observe(state), env.legal_actions(state))
                return jnp.argmax(pi.logits).astype(jnp.int32), pi.probs, value
            action, probability, value = jax.vmap(select)(states, jax.random.split(action_key, 64))
            following, info = jax.vmap(env.step)(states, action)
            for column, level in enumerate((2, 3)):
                first = (states.level < level) & (following.level >= level) & (entries[:, column] < 0)
                entries = entries.at[:, column].set(jnp.where(first, following.lives, entries[:, column]))
            buffers = jax.tree.map(lambda old, new: old.at[time + 1].set(new[0]), buffers, following)
            event = dict(action=action[0], probability=probability[0], value=value[0], raw_reward=info.reward[0],
                         died=info.died[0], truncated=following.truncated[0])
            scalar = {k: old.at[time].set(jnp.where(~states.terminated[0], event[k], jnp.zeros_like(event[k])))
                      for k, old in scalar.items()}
            return time + 1, following, rng, buffers, scalar, entries
        _, final, _, buffers, scalar, entries = jax.lax.while_loop(
            lambda c: (c[0] < 10000) & jnp.any(~c[1].terminated), tick,
            (jnp.int32(0), states, rng, buffers, scalar, entries))
        return frozen.final_metrics(final), buffers, scalar, entries

    hashes = {}
    for name, model in models.items():
        cache = Path(model["folder"]) / "evaluations/eval_019520.json"
        metrics, states, scalar, entries = jax.block_until_ready(capture(frozen.load_params(Path(model["folder"]))))
        check = frozen.verify_greedy(metrics, read_json(cache))
        length = int(np.asarray(metrics["pasos"])[0])
        arrays = {"states_" + field: np.asarray(getattr(states, field))[:length + 1]
                  for field in states.__dataclass_fields__}
        arrays.update({key: np.asarray(value)[:length] for key, value in scalar.items()})
        arrays["length"] = np.asarray(length)
        path = folder / f"{name}_game0.npz"
        if path.exists():
            raise ValueError("Partial replay data already exists; no blind replay retry.")
        np.savez_compressed(path, **arrays)
        verification = dict(passed=True, all_raw_fields_exact=True, verified_games=64,
            raw_fields=list(exp.RAW_FIELDS), original_verification=check, evaluation_seed=1000,
            game_index=0, model_sha256=model["model_sha256"], evaluation_sha256=digest(cache),
            trace_sha256=digest(path), level_entry_lives=np.asarray(entries).tolist(),
            game0={k: np.asarray(value)[0].item() for k, value in metrics.items()})
        receipt = folder / f"{name}_verification.json"
        write_json(receipt, verification)
        hashes[str(path.relative_to(output))] = digest(path)
        hashes[str(receipt.relative_to(output))] = digest(receipt)
        print(f"Verified development replay: {name},64games, fixed game0 length={length}", flush=True)
    write_json(Path(output) / "evidence/replay_complete.json", dict(passed=True, models=models,
        payload_sha256=hashes, plan_sha256=digest(Path(output) / "plan.json")))


def checked_replays(output):
    receipt = read_json(Path(output) / "evidence/replay_complete.json")
    if not receipt.get("passed"):
        raise ValueError("Development replays are not verified.")
    for name, sha in receipt["payload_sha256"].items():
        if digest(Path(output) / name) != sha:
            raise ValueError("A verified development replay changed.")
    return receipt


def load_frames(output, name):
    import numpy as np
    from pacman_az import maze
    folder = Path(output) / "evidence/replays"
    check = read_json(folder / f"{name}_verification.json")
    with np.load(folder / f"{name}_game0.npz", allow_pickle=False) as data:
        length = int(data["length"])
        fields = ("pellets", "pacman", "pacman_dir", "ghosts", "ghost_dir", "ghost_state",
                  "frightened_timer", "score", "lives", "level", "step")
        frames = {key: data["states_" + key][None] for key in fields}
        for key, source in (("action", "action"), ("policy", "probability"), ("prior", "probability"),
                            ("value", "value"), ("reward", "raw_reward"), ("done", "died"), ("truncated", "truncated")):
            value = data[source]
            frames[key] = np.concatenate((value, np.zeros((1,) + value.shape[1:], value.dtype)))[None]
        position = frames["pacman"][0]
        legal = maze.NEIGHBOR_FLAT[position[:, 0] * maze.W + position[:, 1]] >= 0
        legal[-1] = False
        frames["legal"] = legal[None]
        if (int(frames["score"][0, -1]) != check["game0"]["puntaje"]
                or length != check["game0"]["pasos"] or int(frames["lives"][0, 0]) != 3
                or int(frames["level"][0, 0]) != 1):
            raise ValueError("Fixed game0 trace is not the verified normal-start outcome.")
    return frames, check


def moving_mean(values, window=200):
    import numpy as np
    values = np.asarray(values, float)
    result = np.full(len(values), np.nan)
    if len(values) >= window:
        good = np.isfinite(values)
        count = np.convolve(good.astype(float), np.ones(window), "valid")
        total = np.convolve(np.where(good, values, 0), np.ones(window), "valid")
        result[window - 1:] = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    return result


def plot_reports(output):
    """Separate splits, matched curves, raw/MM200 diagnostics and arrival lives."""
    import csv
    import numpy as np
    import matplotlib.pyplot as plt
    folder = Path(output) / "evidence"
    reports = Path(output) / "reports"
    with (reports / "development_curves.csv").open() as stream:
        curves = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    for ax, key, title in zip(axes, ("level3_rate", "level2_rate", "raw_score_mean"),
            ("Llegan a L3: primario", "Llegan a L2: guardia descriptiva", "Puntaje bruto medio")):
        for seed, color in enumerate(("#2878a9", "#008675", "#aa6f35")):
            for arm, style in (("control", "--"), ("popart", "-")):
                rows = [r for r in curves if r["arm"] == arm and int(r["training_seed"]) == seed]
                ax.plot([int(r["environment_steps"]) / 1e6 for r in rows], [float(r[key]) for r in rows],
                        style, color=color, label=f"S{seed} {arm}")
        ax.set(title=title, xlabel="Interacciones (millones)")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("DESARROLLO key1000 · 20M y LR lineal idénticos · normal L1 / 3 vidas")
    fig.savefig(folder / "development_curves.png", dpi=145)
    plt.close(fig)
    for split in ("development", "heldout"):
        report = read_json(reports / f"{split}.json")
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
        for ax, key, title in zip(axes, ("level3_rate", "level2_rate", "puntaje_medio"),
                                  ("L3 / 64", "L2 / 64", "Puntaje bruto")):
            for arm, offset, color in (("control", -.16, "#627ba4"), ("popart", .16, "#008675")):
                rows = sorted([r for r in report["per_model"] if r["arm"] == arm], key=lambda r: r["training_seed"])
                ax.bar(np.arange(len(rows)) + offset, [r[key] for r in rows], width=.3, color=color, label=arm)
            ax.set(title=title, xlabel="Semilla de entrenamiento", xticks=[0, 1, 2])
            ax.grid(axis="y", alpha=.2)
        axes[0].legend()
        fig.suptitle(f"{'TEST FINAL' if split == 'heldout' else 'DESARROLLO'} key{report['evaluation_seed']} · n=3 modelos, no192 entrenamientos")
        fig.savefig(folder / f"{split}_finals.png", dpi=145)
        plt.close(fig)
        # Supplement only new development reports; legacy entry caches remain immutable.
        entry_rows = []
        for row in report["per_model"]:
            for level in (2, 3):
                hist = row[f"entry_lives_level{level}"]
                if split == "development":
                    check = read_json(folder / "replays" / f"{row['arm']}_seed{row['training_seed']}_verification.json")
                    values = [v[level - 2] for v in check["level_entry_lives"]]
                    hist = {str(lives): values.count(lives) for lives in (0, 1, 2, 3)}
                entry_rows.append(dict(arm=row["arm"], training_seed=row["training_seed"], level=level,
                    entry_lives_histogram=hist, source="verified_fixed_development_replay" if split == "development" else "heldout_raw_evaluation"))
        write_json(folder / f"{split}_entry_lives.json", dict(split=split, rows=entry_rows), replace=True)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
        for ax, level in zip(axes, (2, 3)):
            positions, labels = [], []
            bottom = np.zeros(6)
            ordered = sorted([r for r in entry_rows if r["level"] == level], key=lambda r: (r["training_seed"], r["arm"]))
            for lives, color in zip((0, 1, 2, 3), ("#aaaaaa", "#b45353", "#b89228", "#008675")):
                heights = np.array([r["entry_lives_histogram"][str(lives)] for r in ordered])
                ax.bar(np.arange(6), heights, bottom=bottom, color=color, label=f"{lives} vidas")
                bottom += heights
            ax.set(title=f"Primera entrada a L{level}: vidas exactas", ylim=(0, 64), xticks=range(6),
                xticklabels=[f"S{r['training_seed']}\n{r['arm']}" for r in ordered], ylabel="Partidas (de64)")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"{split.upper()} · sin entradas no equivale a0vidas · mismo inicio L1/3vidas")
        fig.savefig(folder / f"{split}_entry_lives.png", dpi=145)
        plt.close(fig)
        aggregates = report.get("aggregate", report.get("matched_aggregate"))
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
        for ax, key in zip(axes, ("level3_rate", "level2_rate", "puntaje_medio")):
            values = [aggregates[a][key]["mean"] for a in ("control", "popart")]
            error = [aggregates[a][key]["sample_sd"] for a in ("control", "popart")]
            ax.bar((0, 1), values, yerr=error, color=("#627ba4", "#008675"), capsize=6)
            ax.set(title=key, xticks=(0, 1), xticklabels=("control", "PopArt"))
        fig.suptitle(f"{split.upper()} · media ± DE muestral ENTRE3 modelos; no intervalo de confianza")
        fig.savefig(folder / f"{split}_model_mean_sd.png", dpi=145)
        plt.close(fig)
    keys = ("perdida_actor", "normalized_value_loss", "raw_equivalent_value_loss", "weighted_entropy",
            "total_normalized_loss", "explained_variance", "approx_kl", "clip_fraction", "popart_mu",
            "popart_sigma", "popart_updates", "normalized_value_clip_epsilon", "total_grad_norm", "global_clip_factor")
    for seed in range(3):
        with (reports / f"training_seed{seed}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        fig, axes = plt.subplots(7, 2, figsize=(14, 21), layout="constrained")
        x = np.array([int(r["environment_steps"]) for r in rows]) / 1e6
        for ax, key in zip(axes.flat, keys):
            y = np.array([float(r[key]) if r[key] != "" else np.nan for r in rows])
            ax.plot(x, y, color="#aaaaaa", lw=.4, alpha=.6, label="Raw: media por actualización")
            ax.plot(x, moving_mean(y), color="#008675", lw=1, label="Media móvil200")
            ax.set(title=key, xlabel="Interacciones (millones)")
            ax.grid(alpha=.18)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"PopArt S{seed}: pérdida de valor NORMALIZADA; equivalente bruto separado\nNorma combinada, no razón actor/crítico; pérdidas no son desempeño")
        fig.savefig(folder / f"training_seed{seed}.png", dpi=120)
        plt.close(fig)
        with (reports / f"control_training_seed{seed}.csv").open() as stream:
            old = list(csv.DictReader(stream))
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
        for ax, key in zip(axes.flat, ("perdida_actor", "raw_value_loss", "weighted_entropy", "total_raw_loss")):
            y = [float(r[key]) for r in old]
            ax.plot(x, y, color="#aaaaaa", lw=.4, alpha=.6)
            ax.plot(x, moving_mean(y), color="#627ba4", lw=1)
            ax.set(title=key, xlabel="Interacciones (millones)")
            ax.grid(alpha=.18)
        fig.suptitle(f"Control S{seed}: valor en unidades ORIGINALES · gris raw / MM200azul\nNo comparar su MSE con el MSE normalizado como objetivo idéntico")
        fig.savefig(folder / f"control_training_seed{seed}.png", dpi=130)
        plt.close(fig)
    atomic_write(folder / "loss_functions.txt", LOSS_NOTES.encode(), replace=True)
    atomic_write(folder / "interpretation.txt", (
        "Comparación exploratoria de tres semillas pareadas: misma receta20M, sólo PopArt.\n"
        "Primario: fracción que llega aL3. L2 es guardia descriptiva, no no-inferioridad formal.\n"
        "Se reportan TODAS las semillas, media y DE entre modelos, no192 entrenamientos.\n"
        "Desarrollo1000 y test1732050 separados; no seleccionar modelos ni videos con test.\n"
        "Vidas de entrada intermedias del control que no se guardaron son desconocidas, no0.\n"
        "Los seis replays finales agregan sólo un suplemento nuevo de desarrollo, sin modificar cachés.\n"
        "Pérdidas normalizadas y brutas tienen unidades distintas; menor loss no prueba mejor política.\n"
        "Norma combinada medida; no se deduce razón de gradientes actor/crítico.\n"
        "Adam conserva sus momentos durante compensación; no se afirma invariancia del optimizador.\n"
        "Video fijo36s/720p/30fps, game0/dev1000,12s por semilla; todos64campos brutos exactos.\n"
        "Pesos y checkpoints se conservan locales, fuera del ZIP compacto.\n").encode(), replace=True)


def decode_video(path):
    """Decode every RGB frame, not merely the container header."""
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(reader)
        count = 0
        for frame in reader:
            if len(frame) != VIDEO["width"] * VIDEO["height"] * 3:
                raise ValueError("Decoded video frame has invalid dimensions.")
            count += 1
        if (count != VIDEO["fps"] * VIDEO["seconds"] or tuple(metadata["size"]) != (1280, 720)
                or abs(metadata["fps"] - 30) > .01):
            raise ValueError("Full video decode disagrees with the fixed36s/720p/30fps protocol.")
        return dict(passed=True, frames=count, dimensions=[1280, 720], fps=30, seconds=36)
    finally:
        reader.close()


def render_video(output):
    import numpy as np
    import pygame
    import imageio_ffmpeg
    from dashboard.charts import BG, INK, INK2, YELLOW, FontBook
    from dashboard.data import Cursor, Frame, Segment, load_maze
    from dashboard.game_view import GameView
    class BoardView(GameView):
        @staticmethod
        def chrome(scale, mini):
            return dict(pad=0, top=0, bottom=0, meter=0, meter_gap=0)
        def _draw_hud(self, *args):
            pass
    pygame.display.init()
    pygame.font.init()
    pygame.display.set_mode((1, 1))
    fonts, canvas = FontBook(), pygame.Surface((1280, 720))
    segments, checks = {}, {}
    for seed in range(3):
        for arm in ("control", "popart"):
            name = f"{arm}_seed{seed}"
            frames, checks[name] = load_frames(output, name)
            segments[name] = Segment.from_arrays(frames, name)
    views = []
    for x in (32, 656):
        view = BoardView(fonts, 1., 0, mini=True)
        view.set_maze(load_maze())
        view.set_rect(pygame.Rect(x, 148, 392, 434))
        views.append(view)
    def text(value, x, y, size=21, color=INK, width=None):
        canvas.blit(fonts.fit(value, size, color, width or (1280 - x - 24), "regular"), (x, y))
    folder = Path(output) / "evidence"
    movie = folder / "popart_vs_control_20m.mp4"
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-n", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "1280x720", "-r", "30", "-i", "-", "-an", "-c:v", "libx264", "-crf", "22",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            try:
                for i in range(1080):
                    t, seed = i / 30, min(i // 360, 2)
                    local = t - seed * 12
                    duration = max(segments[f"{a}_seed{seed}"].T - 1 for a in ("control", "popart"))
                    canvas.fill(BG)
                    text(f"PPO · semilla {seed}: control frente a PopArt · finales20M", 28, 18, 32)
                    text("Factor único: normalización del valor · mismo presupuesto y LR lineal", 28, 64, 23, INK2)
                    for view, arm, x, label in zip(views, ("control", "popart"), (32, 656), ("Control original", "PPO PopArt")):
                        name = f"{arm}_seed{seed}"
                        seg = segments[name]
                        p = min(local * duration / 10, seg.T - 1)
                        index = int(p)
                        frame = lambda k: Frame(seg, k) if 0 <= k < seg.T else None
                        text(label, x, 108, 25, YELLOW, 590)
                        view.draw(canvas, Cursor(frame(index - 1), frame(index), frame(index + 1), frame(index + 2), p - index), t, {})
                        for dy, line in enumerate((f"Paso {index}", f"Puntaje {int(seg.score[0,index])}",
                                f"Nivel {int(seg.level[0,index])}", f"Vidas {int(seg.lives[0,index])}",
                                f"Bolitas {np.count_nonzero(seg.pellets[0,index])}")):
                            text(line, x + 408, 158 + dy * 38, 21, width=175)
                    text("Partida fija0 · DESARROLLO key1000 · greedy · 64 resultados exactos por modelo", 28, 612, 22, INK2)
                    text("Todas las partidas empiezan normalmente en L1 con3 vidas; entorno y puntaje originales.", 28, 651, 21, INK2)
                    text("12s por semilla · no se eligen videos ni checkpoints con el test1732050 · 3 modelos, no192 entrenamientos", 28, 689, 18, INK2)
                    if i in (0, 330, 690, 1050):
                        pygame.image.save(canvas, str(folder / f"video_frame_{i:04d}.png"))
                    process.stdin.write(pygame.image.tobytes(canvas, "RGB"))
            finally:
                process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("FFmpeg encoding failed.")
    finally:
        pygame.quit()
    return decode_video(movie)


def render(runtime, output):
    final_guard(runtime, output)
    checked_replays(output)
    folder = Path(output) / "evidence"
    if (folder / "render_complete.json").exists():
        raise ValueError("Rendering already completed; use package recovery.")
    write_json(folder / "render_started.json", dict(replay_complete_sha256=digest(folder / "replay_complete.json"), utc=exp.now()))
    plot_reports(output)
    video = render_video(output)
    files = {str(p.relative_to(output)): digest(p) for p in folder.rglob("*") if p.is_file()
             and p.suffix in (".png", ".txt", ".mp4")}
    write_json(folder / "render_complete.json", dict(passed=True, video=video, payload_sha256=files,
        replay_complete_sha256=digest(folder / "replay_complete.json")))


def verify_archive(archive):
    """Independent CRC and every-payload SHA verification, streamed from the ZIP."""
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None:
            raise ValueError("Archive CRC verification failed.")
        manifest = json.loads(stream.read("ARCHIVE_MANIFEST.json"))
        names = stream.namelist()
        if len(names) != len(set(names)) or set(names) != set(manifest["payload_sha256"]) | {"ARCHIVE_MANIFEST.json"}:
            raise ValueError("Archive payload inventory changed.")
        for name, sha in manifest["payload_sha256"].items():
            actual = hashlib.sha256()
            with stream.open(name) as source:
                for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                    actual.update(block)
            if actual.hexdigest() != sha:
                raise ValueError(f"Archive payload SHA failed: {name}")
    return dict(passed=True, archive_sha256=digest(Path(archive)), payload_sha256=manifest["payload_sha256"])


def package(runtime, output, archive):
    """No policy work: recover packaging only from completed, verified evidence."""
    runtime, output, archive = Path(runtime), Path(output), Path(archive)
    final_guard(runtime, output)
    replay_receipt = checked_replays(output)
    render_receipt = read_json(output / "evidence/render_complete.json")
    if (not render_receipt.get("passed")
            or render_receipt.get("replay_complete_sha256") != digest(output / "evidence/replay_complete.json")
            or render_receipt.get("video", {}).get("passed") is not True):
        raise ValueError("Rendering is not complete.")
    for name, sha in render_receipt["payload_sha256"].items():
        if digest(output / name) != sha:
            raise ValueError("A verified rendered payload changed.")
    preservation = verify_protected(runtime)
    write_json(output / "evidence/preservation.json", preservation, replace=True)
    for name in ("validation_cpu.json", "gpu_preflight.json"):
        if (runtime / name).exists():
            path = output / "provenance" / name
            if not path.exists():
                atomic_write(path, (runtime / name).read_bytes())
    # No volatile supervisor status/log/heartbeat enters the archive snapshot.
    allowed = {".json", ".csv", ".png", ".npz", ".txt", ".py", ".md", ".mp4"}
    files = {str(p.relative_to(output)): p for p in output.rglob("*") if p.is_file()
        and p.suffix in allowed and p.name != "status.json" and "checkpoints" not in p.parts
        and p.name not in ("archive_complete.json",)}
    hashes = {name: digest(path) for name, path in files.items()}
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as stream:
        for name, path in sorted(files.items()):
            stream.write(path, name)
        stream.writestr("ARCHIVE_MANIFEST.json", json.dumps(dict(payload_sha256=hashes,
            models_excluded=True, checkpoints_preserved_locally=True, source_sha256=exp.source_hashes()), indent=2))
    verified = verify_archive(archive)
    # Also detect a source/report mutation while the snapshot was being encoded.
    if any(digest(files[name]) != sha for name, sha in hashes.items()):
        raise ValueError("A payload changed while packaging; preserve the untrusted ZIP for inspection.")
    write_json(output / "archive_complete.json", dict(**verified, archive=str(archive),
        preservation=preservation, replay_complete_sha256=digest(output / "evidence/replay_complete.json"),
        render_complete_sha256=digest(output / "evidence/render_complete.json")))
    return verified


def all_phases(runtime, output, archive):
    """The standard-library parent releases every GPU child before CPU rendering."""
    from .supervise import cleanup_owned
    base = [sys.executable, "-m", exp.PACKAGE + ".evidence", "--runtime-dir", str(runtime),
            "--experiment-dir", str(output), "--archive", str(archive)]
    child = None
    try:
        for phase, platform in (("replay", "cuda"), ("render", "cpu")):
            env = dict(os.environ, JAX_PLATFORMS=platform, XLA_PYTHON_CLIENT_PREALLOCATE="false",
                       SDL_VIDEODRIVER="dummy", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
            child = subprocess.Popen(base + ["--phase", phase], env=env)
            if child.wait() != 0:
                raise RuntimeError(f"Evidence {phase} child failed; no training is retried.")
            child = None
        return package(runtime, output, archive)
    finally:
        cleanup_owned(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Required for all/package; exclusive new ZIP.")
    parser.add_argument("--phase", choices=("replay", "render", "package", "all"), required=True)
    args = parser.parse_args()
    def terminate(signum, frame):
        raise KeyboardInterrupt("Evidence terminated; cleaning up owned replay/render child.")
    signal.signal(signal.SIGTERM, terminate)
    if args.phase in ("all", "package") and args.archive is None:
        parser.error("--archive is required for all/package.")
    try:
        if args.phase in ("all", "package"):
            (all_phases if args.phase == "all" else package)(args.runtime_dir, args.experiment_dir, args.archive)
        else:
            globals()[args.phase](args.runtime_dir, args.experiment_dir)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


# Keep this after package(): actual CLI packaging is a regression-tested interface.
if __name__ == "__main__":
    main()
