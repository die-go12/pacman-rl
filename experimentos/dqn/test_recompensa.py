"""Probar los dos caminos de replay sin crear una corrida ni requerir una GPU."""
import unittest
from unittest.mock import Mock, patch

import jax.numpy as jnp
import numpy as np

from dqn import collector, train_dqn


class EscalaDQN(unittest.TestCase):
    def test_recompensas_del_replay(self):
        datos = {k: jnp.zeros((1, 3), dtype=bool) for k in (
            "obs_spatial", "obs_global", "actions", "next_obs_spatial", "next_obs_global",
            "next_legal", "terminated", "truncated", "level_cleared", "episode_score")}
        datos.update(rewards=jnp.array([[10., 200., 0.]]), pellets_eaten=jnp.array([[1, 0, 0]]),
                     ghosts_eaten=jnp.array([[0, 1, 0]]), died=jnp.array([[False, False, True]]))
        for modo, opciones, esperado in [
            ("original", {}, [10, 200, 0]), ("pellets", {}, [30, 25, -100]),
            ("comparison", {}, [1, 20, -10]),
            ("comparison-pellets", {}, [1, 25/30, -100/30]),
            ("comparison-pellets", {"escala_pellets": .1}, [3, 2.5, -10]),
        ]:
            with self.subTest(modo=modo, opciones=opciones):
                buf = Mock()
                collector.almacenar_bloque(buf, datos, modo, **opciones)
                np.testing.assert_allclose(buf.add_batch.call_args.kwargs["rewards"], esperado, rtol=1e-6)
                collector.almacenar_bloque_gpu(buf, datos, modo, **opciones)
                np.testing.assert_allclose(buf.add_batch.call_args.args[0].rewards, esperado, rtol=1e-6)

    def test_escala_alternativa_solo_en_diagnostico(self):
        def opciones(modo, escala):
            train_dqn.entrenar(19_988_480, 80_000, 0, num_envs=16, reward_mode=modo,
                               reward_scale=escala, replay_device="cpu")

        with patch.object(train_dqn, "create_train_state", side_effect=StopIteration):
            with self.assertRaisesRegex(ValueError, "escala"):
                opciones("comparison", 1 / 30)
            for modo, escala in [("comparison", .1), ("comparison-pellets", None),
                                  ("comparison-pellets", .1)]:
                with self.assertRaises(StopIteration):
                    opciones(modo, escala)
