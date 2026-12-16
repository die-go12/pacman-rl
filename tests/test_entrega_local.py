"""Comprobaciones locales de la entrega, sin entrenamiento ni partidas."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


RAIZ = Path(__file__).resolve().parents[1]


class Integracion(unittest.TestCase):
    def test_agentes_locales_y_entradas_anteriores(self):
        for anterior, actual in (
            ("ppo.ppo_pacman", "agentes.ppo.ppo_pacman"),
            ("dqn.train_dqn", "agentes.dqn.train_dqn"),
            ("experiments.ppo_comparacion.entrenar", "experimentos.ppo.ppo_comparacion.entrenar"),
            ("experiments.gumbel_comparacion.run", "experimentos.gumbel.gumbel_comparacion.run"),
            ("experiments.comparacion_final.informe", "experimentos.comparacion_final.informe"),
        ):
            with self.subTest(actual=actual):
                ruta = RAIZ.joinpath(*actual.split(".")).with_suffix(".py")
                self.assertTrue(ruta.is_file(), ruta)
                for nombre in (anterior, actual):
                    self.assertEqual(Path(importlib.util.find_spec(nombre).origin).resolve(), ruta)

    def test_mismo_entorno_para_planificacion_y_evaluacion(self):
        from agentes.gumbel import train
        from agentes.gumbel.config import Config
        from evaluacion import evaluador_comun
        from experiments.gumbel_comparacion import run
        from pacman_az import env, export

        self.assertIs(train.export, export)
        self.assertIs(evaluador_comun.env, env)
        self.assertEqual(train.DEFAULT_ENV_MODULE, env.__name__)
        self.assertEqual(run.ROOT, RAIZ)
        cfg = run.config(SimpleNamespace(Config=Config), 0)
        self.assertEqual(run.eval_config(cfg).num_simulations, 16)
        self.assertEqual(run.eval_config(cfg).gumbel_scale, 0.0)
