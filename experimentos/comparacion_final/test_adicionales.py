"""Las pruebas complementarias no sustituyen la clasificación oficial."""
import unittest

from experimentos.comparacion_final import adicionales


class Evidencia(unittest.TestCase):
    def test_ppo_banco_reservado(self):
        p = adicionales.resumen()["ppo"]
        self.assertEqual(p["control"]["llegadas_n3"], [8, 2, 3])
        self.assertEqual(p["popart"]["llegadas_n3"], [44, 51, 50])
        self.assertEqual([p[k]["partidas"] for k in ("control", "popart")], [192, 192])

    def test_recompensa_y_memoria_dqn(self):
        d = adicionales.resumen()["dqn"]
        self.assertEqual(d["comun"]["por_semilla"], [0.0, 1.55, 0.21])
        self.assertEqual(d["pastillas"]["por_semilla"], [1.65, 2.10, 1.96])
        self.assertEqual(d["pastillas"]["llegadas_n2"], [95, 94, 95])
        self.assertEqual(d["memoria40k"]["llegadas_n2"], [0, 0, 0])
        self.assertEqual(d["desarrollo_5m"]["comun"], [0, 14, 0])
        self.assertEqual(d["desarrollo_5m"]["pastillas"], [65, 78, 70])

    def test_planificacion_mismos_modelos(self):
        g = adicionales.resumen()["gumbel"]
        self.assertEqual(g["sin_busqueda"]["por_semilla"], [0.63, 0.68, 0.72])
        self.assertEqual(g["con_busqueda"]["por_semilla"], [6.76, 7.23, 8.26])
        self.assertAlmostEqual(g["diferencia_media"], 6.74)
        self.assertEqual(g["pares"], 300)
