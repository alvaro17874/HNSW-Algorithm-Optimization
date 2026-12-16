"""Ejecutar: python -m unittest discover -s "TFG Teleco" -p test_nnsa.py"""

import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
import NNSA_interactivo as nnsa


class TestNNSA(unittest.TestCase):
    def comprobar(self, q, k):
        busqueda = nnsa.NNSA(q, k)
        radio = busqueda.radio
        pasos = 0
        while not busqueda.terminado:
            busqueda.paso()
            self.assertLessEqual(busqueda.radio, radio)
            radio = busqueda.radio
            pasos += 1
            self.assertLessEqual(pasos, 2 * len(nnsa.X))
        distancias = np.linalg.norm(nnsa.X - q, axis=1)
        esperados = np.lexsort((np.arange(len(nnsa.X)), distancias))[:k]
        self.assertEqual([i for _, i in busqueda.mejores], esperados.tolist())
        self.assertEqual(busqueda.calculos, len(busqueda.visitados))
        self.assertLessEqual(busqueda.calculos, len(nnsa.X))

    def test_contra_fuerza_bruta(self):
        consultas = np.random.default_rng(123).uniform(-10, 20, (30, 2))
        for q in [*consultas, nnsa.X[0]]:
            for k in (1, 3, 10, len(nnsa.X)):
                with self.subTest(q=q, k=k):
                    self.comprobar(q, k)

    def test_empates_y_duplicados(self):
        puntos = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.],
                           [1., 0.], [0., 0.]])
        with patch.object(nnsa, "X", puntos):
            with patch.object(nnsa, "raiz", nnsa.construir(range(len(puntos)), hoja=1)):
                for k in range(1, len(puntos) + 1):
                    self.comprobar(np.zeros(2), k)

    def test_entradas_invalidas(self):
        for k in (0, -1, len(nnsa.X) + 1, 1.5, True):
            with self.assertRaises(ValueError):
                nnsa.NNSA([5, 5], k)
        for q in ([1], [[1, 2]], [np.nan, 0], [0, np.inf]):
            with self.assertRaises(ValueError):
                nnsa.NNSA(q, 3)

    def test_reinicio_reproducible(self):
        a = nnsa.NNSA([5, 5], 3)
        b = nnsa.NNSA([5, 5], 3)
        self.assertEqual(a.mejores, b.mejores)
        self.assertEqual(a.visitados, b.visitados)


if __name__ == "__main__":
    unittest.main()
