"""Comprobaciones de los cálculos sin cargar pesos ni lanzar partidas."""
import unittest

from experiments.comparacion_final import informe


class Resumen(unittest.TestCase):
    def test_dispersion_entre_tres_entrenamientos(self):
        datos = informe.estadisticas([1., 2., 3.])
        self.assertEqual(datos, {"media": 2., "desviacion": 1.})

    def test_llegadas_no_imputan_vidas_a_partidas_que_no_llegaron(self):
        filas = [{"vidas_al_entrar": {"2": 3, "3": 1}},
                 {"vidas_al_entrar": {"2": 1}}, {"vidas_al_entrar": {}}]
        self.assertEqual(informe.vidas(filas, 2),
                         {"n": 2, "media": 2., "conteos": [1, 0, 1]})
        self.assertIsNone(informe.vidas(filas, 4)["media"])

    def test_no_acepta_diagnostico_dqn(self):
        with self.assertRaises(ValueError):
            informe.validar_dqn([{"size": 40000}] * 3)

    def test_perdidas_por_bloques_y_calendario(self):
        serie = [{"pasos": i * 2, "perdida": i} for i in range(1, 7)]
        self.assertEqual(informe.bloques(serie, "pasos", "perdida", 2),
                         [(6, 2.), (12, 5.)])


if __name__ == "__main__":
    unittest.main()
