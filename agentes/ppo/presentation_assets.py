"""Reproduce saved PPO results and create presentation evidence without training.

Run from the repository root with the existing JAX/pygame environment:
    python -m ppo.presentation_assets
Outputs go to a new, Git-ignored resultados/ppo/presentacion_* directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from pacman_az import env, export, maze
from ppo import ppo_pacman as ppo

ROOT = Path(__file__).resolve().parents[2]
RUNS = {
    "piloto": "2026-11-08_202824_ent0.05_seed0",
    "original": "2026-11-08_203826_ent0.05_seed0",
    "actual": "2026-11-10_151847_ent0.05_seed0_nuzr4b0n",
}
DIRECTIONS = ("arriba", "izquierda", "abajo", "derecha")
NETWORK = ppo.ActorCritic(4)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluation_keys(seed=0, episodes=64):
    _, key = jax.random.split(jax.random.PRNGKey(1000 + seed))
    return jax.random.split(key, episodes)


def load_params(folder):
    state = env.reset(jax.random.PRNGKey(0))
    template = NETWORK.init(jax.random.PRNGKey(0), env.observe(state), env.legal_actions(state))
    return serialization.from_bytes(template, (folder / "params.msgpack").read_bytes())


@partial(jax.jit, static_argnames=("max_steps",))
def replay(params, keys, max_steps=1000):
    """Store compact states, never dense observation histories; no optimizer exists here."""
    def tick(states, _):
        pi, value = NETWORK.apply(params, ppo.obs_v(states), ppo.mascara_v(states))
        action = jnp.argmax(pi.logits, axis=-1).astype(jnp.int32)
        following, info = jax.vmap(env.step)(states, action)
        return following, (states, action, pi.probs, value, info)

    return jax.lax.scan(tick, jax.vmap(env.reset)(keys), None, max_steps)


def validate_replay(final, summary, evaluation_rows=None):
    if not np.all(final.terminated):
        raise ValueError("Incomplete replay: increase --max-steps; no result will be labeled complete.")
    actual = (final.score.mean(), final.score.std(), final.score.max(), final.level.mean())
    expected = [summary["eval_greedy"][k] for k in
                ("puntaje_medio", "puntaje_std", "puntaje_max", "nivel_medio")]
    if not np.allclose(actual, expected, rtol=0, atol=1e-6):
        raise ValueError(f"Replay differs from saved greedy evaluation: {actual} != {expected}")
    if evaluation_rows is not None:
        for field, values in (("puntaje", final.score), ("pasos", final.step)):
            if not np.array_equal(values, [int(r[field]) for r in evaluation_rows]):
                raise ValueError(f"Per-game replay differs from saved {field}.")


@jax.jit
def alternative_outcomes(states):
    def one(state):
        _, info = jax.vmap(env.step, in_axes=(None, 0))(state, jnp.arange(4, dtype=jnp.int32))
        return env.legal_actions(state), info.died, info.reward

    return jax.vmap(one)(states)


def safe_actions(legal, died):
    return np.asarray(legal) & ~np.asarray(died)


def policy_for_frame(segment, index):
    """The appended final state has no action and therefore no actor probabilities."""
    return None if index == segment.T - 1 else segment.policy[0, index]


def diagnose(final, trace):
    states, actions, probabilities, values, info = trace
    times, games = np.where(info.died)
    death_states = jax.tree.map(lambda x: jnp.asarray(x[times, games]), states)
    legal, died, rewards = jax.device_get(alternative_outcomes(death_states))
    chosen = actions[times, games]
    if not np.all(died[np.arange(len(times)), chosen]):
        raise ValueError("Counterfactual selected actions do not reproduce observed deaths.")
    if not np.array_equal(rewards[np.arange(len(times)), chosen], info.reward[times, games]):
        raise ValueError("Counterfactual selected rewards do not reproduce observed rewards.")
    safe = safe_actions(legal, died)
    positions = states.pacman[times, games]
    targets = maze.NEXT_TILE[positions[:, 0], positions[:, 1], chosen]
    power = states.pellets[times, games, targets[:, 0], targets[:, 1]] == 2
    direct = (np.all(states.ghosts[times, games] == targets[:, None, :], axis=-1)
              & (states.ghost_state[times, games] == env.GHOST_NORMAL)).any(axis=1) & ~power
    events = []
    for i, (t, g) in enumerate(zip(times, games)):
        events.append({
            "partida": int(g), "paso": int(t + 1), "vidas_antes": int(states.lives[t, g]),
            "puntos_restantes_antes": int(states.pellets_left[t, g]),
            "fila": int(positions[i, 0]), "columna": int(positions[i, 1]),
            "accion": DIRECTIONS[int(chosen[i])], "valor_critico": float(values[t, g]),
            "recompensa": float(info.reward[t, g]), "entra_en_fantasma": bool(direct[i]),
            "alternativas_sobreviven_un_paso": ";".join(DIRECTIONS[a] for a in range(4) if safe[i, a]),
            **{f"prob_{name}": float(probabilities[t, g, a]) for a, name in enumerate(DIRECTIONS)},
        })
    summary = {
        "partidas": len(final.score), "muertes": len(events),
        "muertes_con_alternativa_legal_que_sobrevive_un_paso": int(safe.any(axis=1).sum()),
        "entra_en_fantasma_normal": int(direct.sum()),
        "fantasma_entra_en_casilla_de_pacman": int((~direct).sum()),
        "muertes_con_recompensa_positiva": int((info.reward[times, games] > 0).sum()),
        "probabilidad_media_de_accion_fatal": float(probabilities[times, games, chosen].mean()),
        "fraccion_media_tablero_recogida": float(1 - final.pellets_left.mean() / maze.TOTAL_PELLETS),
        "puntos_restantes_medios": float(final.pellets_left.mean()),
        "puntos_restantes_minimos": int(final.pellets_left.min()),
        "puntos_restantes_maximos": int(final.pellets_left.max()),
        "limite_inferencia": "Sobrevivir un paso no garantiza evitar una muerte posterior ni superar el nivel.",
        "causa_aprendizaje": "No establecida; la auditoría del crítico y ventajas aún no se ha realizado.",
    }
    return events, summary


def game_frames(final, trace, game=0):
    states, action, probability, value, info = trace
    count = int(final.step[game])
    frames = {name: np.concatenate([np.asarray(getattr(states, name)[:count, game]),
                                   np.asarray(getattr(final, name)[game])[None]])[None]
              for name in env.RENDER_FIELDS}
    for name, array in (("action", action), ("policy", probability), ("prior", probability),
                        ("value", value), ("reward", info.reward), ("done", info.terminated),
                        ("truncated", info.truncated), ("stalled", info.stalled)):
        selected = array[:count, game]
        frames[name] = np.concatenate([selected, np.zeros_like(selected[:1])])[None]
    frames["legal"] = np.concatenate([np.asarray(jax.vmap(env.legal_actions)(
        jax.tree.map(lambda x: jnp.asarray(x[:count, game]), states))), np.zeros((1, 4), bool)])[None]
    return frames


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def new_output(path=None):
    if path is not None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        return path
    base = ROOT / "resultados" / "ppo"
    return Path(tempfile.mkdtemp(prefix=datetime.now().strftime("presentacion_%Y%m%d_%H%M%S_"), dir=base))


def make_learning_curve(folder, output):
    import matplotlib.pyplot as plt

    with np.load(folder / "metricas.npz") as metrics:
        x, y, n = metrics["pasos"], metrics["retorno"], metrics["episodios"]
    valid = np.isfinite(y) & (n > 0)
    window = min(20, int(valid.sum()))
    smooth = np.convolve(y[valid] * n[valid], np.ones(window), "valid")
    smooth /= np.convolve(n[valid], np.ones(window), "valid")
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    ax.plot(x[valid] / 1e6, y[valid], color="#a5adb8", alpha=.6, linewidth=.8,
            label="Media de partidas terminadas por actualización")
    ax.plot(x[valid][window - 1:] / 1e6, smooth, color="#2677ba", linewidth=2,
            label=f"Media móvil ponderada por partidas ({window} actualizaciones)")
    ax.set(xlabel="Pasos de entorno (millones)", ylabel="Puntaje por partida",
           title="PPO actual: aprendizaje durante el entrenamiento")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.supxlabel("Entrenamiento, NO evaluación independiente · Una semilla", fontsize=10)
    fig.savefig(output / "curva_entrenamiento.png", dpi=160)
    plt.close(fig)


def render_videos(frames, means, death, output):
    import imageio_ffmpeg
    import pygame
    from dashboard.charts import BG, INK, INK2, MUTED, YELLOW, FontBook
    from dashboard.data import Cursor, Frame, Segment, load_maze
    from dashboard.game_view import GameView

    class BoardView(GameView):
        @staticmethod
        def chrome(scale, mini):
            return dict(pad=0, top=0, bottom=0, meter=0, meter_gap=0)

        def _draw_hud(self, *args):
            pass  # PPO labels below replace the AlphaZero-specific HUD.

    pygame.display.init()
    pygame.font.init()
    pygame.display.set_mode((1, 1))
    fonts, canvas = FontBook(), pygame.Surface((1280, 720))
    segments = {k: Segment.from_arrays(export.build_segment(v, iteration=0, env_steps=0), k)
                for k, v in frames.items()}
    views = {}
    for key, x in (("piloto", 32), ("actual", 656)):
        view = BoardView(fonts, 1.0, 0, mini=True)
        view.set_maze(load_maze())
        view.set_rect(pygame.Rect(x, 146, 392, 434))
        views[key] = view

    def text(value, x, y, size=22, color=INK, bold=False):
        canvas.blit(fonts.text(str(value), size, color, "bold" if bold else "regular"), (x, y))

    def cursor(key, position):
        segment = segments[key]
        position = min(max(0., position), segment.T - 1)
        index = int(position)
        frame = lambda i: Frame(segment, i) if 0 <= i < segment.T else None
        return Cursor(frame(index - 1), frame(index), frame(index + 1), frame(index + 2), position - index)

    def probabilities(key, index, x, y, width=592):
        segment = segments[key]
        policy = policy_for_frame(segment, index)
        if policy is None:
            text("Partida terminada: no se toma otra decisión.", x, y, 17, INK2)
            return
        text("Red: probabilidades; greedy elige la mayor", x, y, 17, INK2)
        for a, name in enumerate(DIRECTIONS):
            bx, bw = x + a * width // 4, width // 4 - 12
            p = float(policy[a])
            chosen = int(segment.action[0, index]) == a and bool(segment.legal[0, index, a])
            color = YELLOW if chosen else MUTED
            text(f"{name.capitalize()} {p:.1%}", bx, y + 25, 17, color)
            pygame.draw.rect(canvas, (37, 43, 60), (bx, y + 52, bw, 7))
            if p > 0:
                pygame.draw.rect(canvas, color, (bx, y + 52, max(1, round(bw * p)), 7))

    def video(path, seconds, draw, snapshots):
        process = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "30", "-i", "-",
            "-an", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path)], stdin=subprocess.PIPE)
        try:
            for frame in range(round(seconds * 30)):
                canvas.fill(BG)
                draw(frame / 30)
                if frame in snapshots:
                    pygame.image.save(canvas, str(output / snapshots[frame]))
                process.stdin.write(pygame.image.tobytes(canvas, "RGB"))
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"FFmpeg failed: {path}")

    def evolution(now):
        text("PPO: evolución de la política", 32, 20, 35, bold=True)
        text("Entrenamientos independientes · semilla 0 · misma partida · política greedy", 32, 67, 22, INK2)
        for key, x, label in (("piloto", 32, "Piloto: ~500 mil pasos"), ("actual", 656, "Actual: ~5 millones de pasos")):
            text(label, x, 108, 26, YELLOW, True)
            cur = cursor(key, now * 15)
            segment, index = cur.cur.seg, cur.cur.t
            views[key].draw(canvas, cur, now, {})
            sx = x + 408
            for offset, line in enumerate((f"Paso {int(segment.step[0, index])}",
                    f"Puntaje {int(segment.score[0, index])}", f"Vidas {int(segment.lives[0, index])}/3",
                    f"Nivel {int(segment.level[0, index])}",
                    f"Tablero {1 - np.count_nonzero(segment.pellets[0, index]) / maze.TOTAL_PELLETS:.1%}")):
                text(line, sx, 164 + offset * 34, 20)
            text("Media evaluación", sx, 367, 18, MUTED)
            text(f"{means[key]:.0f} puntos", sx, 395, 23, bold=True)
            text("64 partidas", sx, 429, 18, MUTED)
            if index == segment.T - 1:
                text("Partida", sx, 499, 22, YELLOW, True)
                text("terminada", sx, 531, 22, YELLOW, True)
            probabilities(key, index, x, 591)
        text("Comparación descriptiva: no son checkpoints continuos ni prueba del efecto de una corrección.", 32, 678, 18, INK2)

    duration = max(30., max(segments[k].T - 1 for k in ("piloto", "actual")) / 15 + 3)
    video(output / "evolucion_ppo.mp4", duration, evolution,
          {0: "evolucion_inicio.png", 15 * 30: "evolucion_mitad.png", round(duration * 30) - 1: "evolucion_final.png"})

    decision_view = BoardView(fonts, 1.0, 0, mini=True)
    decision_view.set_maze(load_maze())
    decision_view.set_rect(pygame.Rect(32, 144, 448, 496))
    critical = int(death["paso"]) - 1
    critical_position = segments["actual"].pacman[0, critical]

    def decision(now):
        text("Una decisión que termina en choque", 32, 20, 35, bold=True)
        text("PPO actual · partida 0 de la evaluación · reproducción real, sin reentrenamiento", 32, 69, 22, INK2)
        if now < 4:
            position = max(0, critical - 18) + 18 * now / 4
        elif now < 8:
            position = critical
        else:
            position = min(critical + 1, critical + (now - 8))
        cur = cursor("actual", position)
        decision_view.draw(canvas, cur, now, {})
        index = cur.cur.t
        text(f"Paso observado: {int(cur.cur.seg.step[0, index])}", 520, 139, 24, YELLOW, True)
        text(f"Decisión fatal: paso {death['paso']}", 520, 179, 23, bold=True)
        text(f"Elige {death['accion'].upper()}: {death['prob_arriba']:.1%}", 520, 221, 25, YELLOW, True)
        text("Hay un fantasma normal justo arriba.", 520, 260, 22)
        text("ABAJO evita morir en ese paso.", 520, 299, 22)
        text("No garantiza sobrevivir después.", 520, 334, 21, INK2)
        probabilities("actual", index, 520, 402, 712)
        if 4 <= now < 8:
            r, c = critical_position
            center = decision_view.maze_rect
            crop = pygame.Rect(center.left + (int(c) - 3) * 16, center.top + (int(r) - 3) * 16, 112, 112)
            crop.clamp_ip(decision_view.maze_rect)
            zoom = pygame.transform.scale(canvas.subsurface(crop), (168, 168))
            canvas.blit(zoom, (1064, 169))
        text("Pausa = estado anterior al choque; barras = probabilidades reales de la red.", 32, 657, 19, INK2)
        text("Alternativa: comprobación del simulador a un paso; no es una jugada ejecutada por PPO.", 32, 688, 18, INK2)

    video(output / "decision_ppo.mp4", 12, decision, {5 * 30: "decision_pausa.png", 10 * 30: "decision_despues.png"})
    pygame.quit()
    return {"evolucion_ppo.mp4": duration, "decision_ppo.mp4": 12}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New output directory; existing paths are refused.")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--data-only", action="store_true", help="Skip videos, retain reproducible diagnostics.")
    args = parser.parse_args()
    output = new_output(args.output)
    comparison, sources, frames, means = [], {}, {}, {}
    events = diagnostic = None
    keys = evaluation_keys()
    for label, name in RUNS.items():
        folder = ROOT / "resultados" / "ppo" / name
        protected = {p.name: digest(p) for p in folder.iterdir() if p.is_file()}
        summary = json.loads((folder / "resumen.json").read_text(encoding="utf-8"))
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        final, trace = jax.device_get(replay(load_params(folder), keys, args.max_steps))
        saved_rows = None
        if (folder / "evaluacion.csv").exists():
            with (folder / "evaluacion.csv").open(encoding="utf-8", newline="") as stream:
                saved_rows = [r for r in csv.DictReader(stream) if r["modo"] == "eval_greedy"]
        validate_replay(final, summary, saved_rows)
        sources[label] = {"folder": str(folder.relative_to(ROOT)), "sha256": protected,
                          "validation": "All aggregate greedy metrics matched; per-game scores and lengths also matched when CSV exists.",
                          "training_source_sha256": config.get("SOURCE_SHA256"),
                          "provenance_note": "Unknown historical trainer identity when training_source_sha256 is null; today's source is only the replayer."}
        means[label] = float(final.score.mean())
        comparison.append({"corrida": label, "semilla": summary["seed"],
            "pasos_reales": config["NUM_UPDATES"] * config["NUM_ENVS"] * config["NUM_STEPS"],
            "puntaje_greedy_medio": means[label], "puntaje_greedy_std": float(final.score.std()),
            "partidas_nivel_2": int((final.level >= 2).sum()), "partidas": len(final.score),
            "puntaje_partida_0": int(final.score[0]), "pasos_partida_0": int(final.step[0])})
        if label in ("piloto", "actual"):
            frames[label] = game_frames(final, trace)
        if label == "actual":
            events, diagnostic = diagnose(final, trace)
        if protected != {p.name: digest(p) for p in folder.iterdir() if p.is_file()}:
            raise RuntimeError("An existing result changed during replay.")
        print(f"REPLAY_VERIFIED {label}: mean={means[label]:.5f}, game0={final.score[0]}", flush=True)
        del final, trace
    write_csv(output / "comparacion.csv", comparison)
    write_csv(output / "muertes_evaluacion.csv", events)
    (output / "diagnostico.json").write_text(json.dumps(diagnostic, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(output / "trazas_video.npz", **{f"{label}__{key}": value for label, arrays in frames.items() for key, value in arrays.items()})
    make_learning_curve(ROOT / sources["actual"]["folder"], output)
    death = [r for r in events if r["partida"] == 0][-1]
    if death["accion"] != "arriba" or "abajo" not in death["alternativas_sobreviven_un_paso"]:
        raise ValueError("The selected checkpoint no longer matches the annotated example; do not create misleading video.")
    videos = {} if args.data_only else render_videos(frames, means, death, output)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "training_performed": False,
        "evaluation": {"seed": 1000, "episodes": 64, "game_for_video": 0, "policy": "greedy", "reset_key_game0": np.asarray(keys[0]).tolist()},
        "sources": sources, "replayer_source_sha256": digest(__file__),
        "environment_source_sha256": digest(ROOT / "pacman_az" / "env.py"),
        "videos_seconds": videos, "independent_runs": True,
        "caveats": ["Una semilla; clips ilustrativos, no prueba estadística ni causal.",
                    "500k y 5M son entrenamientos independientes, no checkpoints continuos.",
                    "La curva muestra retornos de entrenamiento, no evaluación independiente.",
                    "La alternativa segura sólo se comprobó a un paso; no se muestra como una acción ejecutada.",
                    "Modelos y resultados son locales e ignorados por Git, no un respaldo remoto."],
        "files_sha256": {p.name: digest(p) for p in output.iterdir() if p.is_file()}}
    (output / "README.md").write_text(
        "# Evidencia PPO para la exposición\n\n"
        "Los videos reproducen modelos guardados; no se realizó entrenamiento.\n\n"
        "## Mostrar primero\n\n"
        "- `evolucion_ppo.mp4`: piloto500k y actual5M, misma partida y velocidad.\n"
        "- `decision_ppo.mp4`: último choque de la partida0, pausa y probabilidades reales.\n"
        "- `curva_entrenamiento.png`: progreso de puntajes durante el entrenamiento actual.\n\n"
        "## Datos y límites\n\n"
        "`comparacion.csv` conserva medias, desviaciones y presupuestos de las tres corridas. "
        "`muertes_evaluacion.csv` registra cada pérdida de vida; `diagnostico.json` resume los hallazgos. "
        "`trazas_video.npz` conserva estados compactos de los clips y `manifest.json` las fuentes y hashes.\n\n"
        "Los entrenamientos son independientes y de una sola semilla. No presentar los clips como "
        "checkpoints continuos ni la diferencia de puntaje como efecto demostrado de la corrección. "
        "Las alternativas sólo se verificaron a un paso. La causa de aprendizaje no está establecida; "
        "la auditoría del crítico y ventajas aún no se realizó.\n\n"
        "## Reproducir\n\n"
        "Desde la raíz: `python -m ppo.presentation_assets`. Requiere el entorno existente con "
        "JAX, Flax, pygame, Matplotlib e imageio-ffmpeg. Cada ejecución crea una carpeta nueva.\n\n"
        "## Respaldo\n\n"
        "Esta carpeta y los checkpoints son locales y están ignorados por Git. Copiarlos aparte "
        "a Drive u otro respaldo; no se subieron a la nube ni al repositorio remoto.\n", encoding="utf-8")
    manifest["files_sha256"] = {p.name: digest(p) for p in output.iterdir() if p.is_file()}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PRESENTATION_ASSETS_COMPLETE " + json.dumps({"output": str(output), "videos_seconds": videos,
          "diagnostic": diagnostic}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
