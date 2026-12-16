"""Prueba de integración con los nueve modelos empaquetados. No ejecuta políticas."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Entrega(unittest.TestCase):
    def test_material_de_los_tres_agentes(self):
        with tempfile.TemporaryDirectory() as base:
            carpeta = Path(base) / "graficas"
            proc = subprocess.run([sys.executable, "-B", "-m", "experiments.comparacion_final.informe", str(carpeta)],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(proc.stdout)
            datos = json.loads((carpeta / "metricas.json").read_text(encoding="utf-8"))
            self.assertEqual(list(datos), ["dqn", "ppo", "gumbel"])
            self.assertIn("entradas", datos["dqn"])
            self.assertEqual(datos["dqn"]["entradas"]["2"]["conteos"], [29, 46, 34])
            self.assertEqual(datos["dqn"]["llegadas"], [109, 46, 17, 4, 0])
            for k in datos:
                self.assertEqual(len(datos[k]["entrenamiento"]), 3)
                self.assertEqual(datos[k]["cortes"], 1)
                self.assertEqual(datos[k]["banco"], datos["ppo"]["banco"])
            self.assertEqual(datos["ppo"]["llegadas"][-1], 8)
            self.assertEqual(datos["gumbel"]["llegadas"][-1], 240)
            self.assertAlmostEqual(datos["dqn"]["entrenamiento"][0]["loss"][0], 3.6812, places=4)
            self.assertTrue((carpeta / "07_dqn.png").exists())
            self.assertEqual(len(list(carpeta.glob("*.png"))), 7)

    def test_configuraciones_oficiales_por_semilla(self):
        raiz = Path(__file__).resolve().parents[2] / "resultados/comparacion_final"
        for metodo in ("ppo", "dqn", "gumbel"):
            for semilla in range(3):
                with self.subTest(metodo=metodo, semilla=semilla):
                    ruta = raiz / metodo / f"seed{semilla}" / "config.json"
                    raw = json.loads(ruta.read_text(encoding="utf-8"))
                    cfg = {k.lower(): v for k, v in raw.items()}
                    self.assertEqual(cfg["seed"], semilla)
                    self.assertEqual((cfg["gamma"], cfg["reward_scale"]), (.99, .1))
                    self.assertEqual(cfg["death_penalty"], -10 if metodo == "dqn" else 10)
                    self.assertTrue(cfg.get("episodic_life_targets", cfg.get("episodic_life")))
                    if metodo == "ppo":
                        self.assertTrue(cfg["popart_enabled"])
                        self.assertEqual((cfg["num_envs"], cfg["num_steps"]), (8, 128))
                    elif metodo == "gumbel":
                        self.assertEqual(cfg["num_simulations"], 16)
                    else:
                        self.assertEqual(cfg["buffer_capacity"], 20_000)
