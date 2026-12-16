import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import jax.numpy as jnp

from evaluacion import consolidar, evaluar
from pacman_az import env


class Estado(NamedTuple):
    step: object
    score: object
    level: object
    lives: object
    terminated: object
    truncated: object


class Eventos(NamedTuple):
    died: object
    level_cleared: object
    pellets_eaten: object
    ghosts_eaten: object
    stalled: object


def inicio(key):
    return Estado(0, 0, 1, 3, False, False)


def avanzar(estado, accion):
    # Pierde una vida, pasa dos tableros y termina por corte o por la última vida.
    t = estado.step + 1
    muerte = (t == 1) | (t >= 4)
    avance = (t == 2) | (t == 3)
    corte = (accion != 0) & (t == 3)
    vidas = estado.lives - muerte
    siguiente = Estado(t, estado.score + 10, estado.level + avance, vidas,
                       (vidas == 0) | corte, corte)
    return siguiente, Eventos(muerte, avance, jnp.int32(1), jnp.int32(t == 2), corte & (accion == 1))


class EvaluadorComunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raiz = Path(temp.name)
        # Las pruebas de distribución usan un simulador mínimo, nunca modelos ni partidas finales.
        for nombre, funcion in [('reset', inicio), ('step', avanzar)]:
            cambio = patch.object(env, nombre, funcion)
            cambio.start()
            self.addCleanup(cambio.stop)

    def ejecutar(self, nombre, accion=0, semilla=0, **opciones):
        return evaluar(lambda estado, clave: jnp.int32(accion), algoritmo="ppo",
                       semilla_entrenamiento=semilla, salida=self.raiz / nombre, **opciones)

    def filas(self, nombre):
        with (self.raiz / nombre / "evaluation.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_banco_comun_por_modelo_independiente_del_lote(self):
        self.ejecutar("a", final=True, lote=10)
        self.ejecutar("b", final=True, lote=7, semilla=1)
        self.ejecutar("dev")
        a, b = self.filas("a"), self.filas("b")
        self.assertEqual([r["semilla_evaluacion"] for r in a], ["100"]*34 + ["200"]*33 + ["300"]*33)
        self.assertEqual([r["clave_inicio"] for r in a], [r["clave_inicio"] for r in b])
        claves = {r["clave_inicio"] for r in a}
        self.assertEqual(len(claves), 100)
        self.assertTrue(claves.isdisjoint(r["clave_inicio"] for r in self.filas("dev")))

    def test_puntaje_real_vidas_y_metricas_se_guardan(self):
        resumen = self.ejecutar("partida")
        self.assertEqual(resumen, json.loads((self.raiz / "partida/summary.json").read_text(encoding="utf-8")))
        fila = self.filas("partida")[0]
        self.assertEqual((fila["puntaje"], fila["pasos"], fila["muertes"]), ("50", "5", "3"))
        self.assertEqual((fila["pastillas"], fila["fantasmas"]), ("5", "1"))
        self.assertEqual(json.loads(fila["vidas_al_entrar"]), {"2": 2, "3": 2})
        self.assertEqual(resumen["niveles_completados_promedio"], 2)
        self.assertEqual(resumen["muertes_por_1000_pasos"], 600)
        self.assertEqual(resumen["por_nivel"]["3"]["porcentaje_llegadas"], 100)
        self.assertEqual(resumen["truncamientos"], 0)

    def test_cortes_no_cuentan_como_muertes(self):
        for accion, fin in [(1, "sin_comer"), (2, "limite_pasos")]:
            resultado = self.ejecutar(fin, accion)
            self.assertEqual(resultado["truncamientos"], resultado["partidas"])
            self.assertEqual(self.filas(fin)[0]["fin"], fin)
            self.assertEqual(self.filas(fin)[0]["muertes"], "1")

    def test_consolidacion_usa_replicas_y_rechaza_bancos_distintos(self):
        resultados = [self.ejecutar(str(i), accion=i, semilla=i, final=True, lote=10) for i in range(3)]
        grupo = consolidar(resultados)
        self.assertAlmostEqual(grupo["puntaje"]["media"], 110/3)
        self.assertAlmostEqual(grupo["puntaje"]["desviacion"], 20/(3**0.5))
        with self.assertRaises(ValueError):
            consolidar([resultados[0]] * 3)
        with self.assertRaises(ValueError):
            consolidar([*resultados[:2], dict(resultados[2], banco="otro")])

    def test_no_sobrescribe_y_video_es_opcional(self):
        with patch("visor.grabar_partida") as grabar:
            self.ejecutar("prueba")
            grabar.assert_not_called()
            with self.assertRaises(FileExistsError):
                self.ejecutar("prueba", video=True)
            self.ejecutar("clip", video=True)
            self.assertEqual(grabar.call_count, 1)
            self.assertEqual(Path(grabar.call_args.args[1]), self.raiz / "clip/gameplay.mp4")

    def test_accion_invalida_no_publica_resultados(self):
        with self.assertRaisesRegex(ValueError, "acción"):
            self.ejecutar("invalido", accion=4)
        self.assertFalse((self.raiz / "invalido").exists())


class PruebaLocalTests(unittest.TestCase):
    def test_demo_solo_ejecuta_desarrollo_con_entorno_real(self):
        from evaluacion.__main__ import main
        with tempfile.TemporaryDirectory() as temp:
            salida = Path(temp) / "demo"
            texto = io.StringIO()
            with redirect_stdout(texto):
                main(["--salida", str(salida)])
            resumen = json.loads((salida / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(json.loads(texto.getvalue()), resumen)
            self.assertEqual((resumen["conjunto"], resumen["partidas"]), ("desarrollo", 3))
            with (salida / "evaluation.csv").open(encoding="utf-8", newline="") as f:
                filas = list(csv.DictReader(f))
            self.assertEqual(len(filas), 3)
            for fila in filas:
                self.assertEqual(int(fila["muertes"]) + int(fila["vidas_restantes"]), env.START_LIVES)
                self.assertEqual(int(fila["nivel"]), 1 + int(fila["niveles_completados"]))
                self.assertGreater(int(fila["pasos"]), 0)
                self.assertLessEqual(int(fila["pasos"]), env.MAX_STEPS)
