"""graba una partida del entorno en mp4, con cualquier politica.

uso
    python visor.py                      # partida con acciones al azar
    python visor.py --segundos 60 --salida partida.mp4

desde codigo
    from visor import grabar_partida
    grabar_partida(politica, "ppo.mp4")  # politica(estado, key) -> accion (int32)
"""
import argparse
import os
import subprocess

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # pygame sin ventana
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import jax
import jax.numpy as jnp
import numpy as np

from pacman_az import env, export


def politica_azar(estado, key):
    validas = env.legal_actions(estado)
    return jax.random.categorical(key, jnp.where(validas, 0.0, -1e9)).astype(jnp.int32)


def jugar(politica, key, pasos):
    """juega una partida y devuelve los cuadros [1, T, ...] que necesita el visor."""
    @jax.jit
    def correr(key):
        k0, k1 = jax.random.split(key)

        def paso(estado, k):
            validas = env.legal_actions(estado)
            a = politica(estado, k)
            nuevo, info = env.step(estado, a)
            cuadro = dict(env.render_fields(estado))
            # el visor tambien muestra politica y valor, pensados para alphazero;
            # para los demas algoritmos se dejan neutros
            uniforme = validas / validas.sum()
            cuadro.update(action=a, policy=uniforme, prior=uniforme, value=jnp.float32(0),
                          reward=info.reward.astype(jnp.float32), done=info.terminated, legal=validas,
                          truncated=info.truncated, stalled=info.stalled)
            return nuevo, cuadro

        return jax.lax.scan(paso, env.reset(k0), jax.random.split(k1, pasos))

    _, cuadros = correr(key)
    return {k: np.asarray(v)[None] for k, v in cuadros.items()}


def grabar_partida(politica, salida, seed=0, segundos=30, pasos_por_s=15, fps=30, baldosa=16):
    import imageio_ffmpeg
    import pygame
    from dashboard.charts import FontBook
    from dashboard.data import Playback, Segment, classify_transition, load_maze
    from dashboard.game_view import GameView

    cuadros = jugar(politica, jax.random.PRNGKey(seed), segundos * pasos_por_s + 8)
    segmento = Segment.from_arrays(export.build_segment(cuadros, iteration=0, env_steps=0), "video")

    pygame.display.init()
    pygame.font.init()
    pygame.display.set_mode((1, 1))
    laberinto = load_maze()
    marco = GameView.chrome(1.0, True)
    ancho = baldosa * laberinto.W + 2 * marco["pad"]
    alto = baldosa * laberinto.H + 2 * marco["pad"] + marco["top"]
    ancho += ancho % 2  # libx264 pide dimensiones pares
    alto += alto % 2
    vista = GameView(FontBook(), 1.0, 0, mini=True)
    vista.set_maze(laberinto)
    vista.set_rect(pygame.Rect(0, 0, ancho, alto))
    reproduccion = Playback(default_rate=pasos_por_s, min_rate=pasos_por_s, max_rate=pasos_por_s, max_dt=1.0)
    reproduccion.push(segmento, 0.0)
    lienzo = pygame.Surface((ancho, alto))

    ffmpeg = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{ancho}x{alto}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "26",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(salida)], stdin=subprocess.PIPE)
    for i in range(segundos * fps):
        ahora = i / fps
        for transicion in reproduccion.update(ahora, None):
            evento = classify_transition(transicion, 0)
            if evento.any:
                vista.on_transition(transicion, evento, ahora, 0.0)
        lienzo.fill((0, 0, 0))
        vista.draw(lienzo, reproduccion.cursor(), ahora, {})
        ffmpeg.stdin.write(pygame.image.tobytes(lienzo, "RGB"))
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise RuntimeError("ffmpeg fallo")
    return int(cuadros["score"][0, -1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--salida", default="partida.mp4")
    p.add_argument("--segundos", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    puntaje = grabar_partida(politica_azar, args.salida, args.seed, args.segundos)
    print(f"{args.salida}: puntaje {puntaje}")
