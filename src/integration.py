"""
Module d'intégration numérique.
Implémente les méthodes de Newton-Cotes et l'intégration adaptative.
"""

import numpy as np


class NewtonCotes:
    """
    Méthodes d'intégration numérique classiques (Newton-Cotes).
    Toutes les méthodes sont statiques pour être utilisées comme des fonctions outils.
    """

    @staticmethod
    def rectangle(f, a, b, n=100):
        """Méthode du rectangle à gauche."""
        x = np.linspace(a, b, n, endpoint=False)
        h = (b - a) / n
        return h * np.sum(f(x))

    @staticmethod
    def trapezoidal(f, a, b, n=100):
        """Méthode des trapèzes composée."""
        x = np.linspace(a, b, n + 1)
        y = f(x)
        h = (b - a) / n
        # Formule : h/2 * (f(a) + 2*sum(f(x_i)) + f(b))
        return (h / 2) * (y[0] + 2 * np.sum(y[1:-1]) + y[-1])

    @staticmethod
    def simpson(f, a, b, n=100):
        """Méthode de Simpson 1/3 composée (n doit être pair)."""
        if n % 2 != 0:
            n += 1  # On force n à être pair pour Simpson

        x = np.linspace(a, b, n + 1)
        y = f(x)
        h = (b - a) / n

        # Somme des termes d'indices impairs (poids 4) et pairs (poids 2)
        s = y[0] + y[-1]
        s += 4 * np.sum(y[1:-1:2])
        s += 2 * np.sum(y[2:-2:2])
        return (h / 3) * s

    @staticmethod
    def simpson_38(f, a, b, n=300):
        """
        Méthode de Simpson 3/8 composée.
        Requiert que n soit un multiple de 3.
        """
        if n % 3 != 0:
            n = (n // 3 + 1) * 3  # Force n à être un multiple de 3

        x = np.linspace(a, b, n + 1)
        y = f(x)
        h = (b - a) / n

        # Formule : 3h/8 * [f(x0) + 3f(x1) + 3f(x2) + 2f(x3) + ... + f(xn)]
        s = y[0] + y[-1]
        for i in range(1, n):
            if i % 3 == 0:
                s += 2 * y[i]
            else:
                s += 3 * y[i]

        return (3 * h / 8) * s


class AdaptiveIntegration:
    """
    Implémentation de l'intégration adaptative basée sur la méthode de Simpson.
    """

    def __init__(self, tol=1e-6, max_depth=20):
        self.tol = tol
        self.max_depth = max_depth

    def _simpson_rule(self, f, a, b):
        """Calcul de Simpson simple sur un intervalle [a, b]."""
        c = (a + b) / 2
        h = abs(b - a) / 6
        return h * (f(a) + 4 * f(c) + f(b))

    def adaptive_simpson(self, f, a, b, tol=None, depth=0):
        """Approximation récursive de l'intégrale avec contrôle de l'erreur."""
        if tol is None:
            tol = self.tol

        c = (a + b) / 2
        # Calcul de Simpson sur tout l'intervalle
        whole = self._simpson_rule(f, a, b)
        # Calcul de Simpson sur les deux moitiés séparément
        left = self._simpson_rule(f, a, c)
        right = self._simpson_rule(f, c, b)

        # Estimation de l'erreur (méthode de Richardson)
        error = abs(left + right - whole)

        # Si l'erreur est acceptable ou si on a atteint la profondeur max
        if depth >= self.max_depth or error <= 15 * tol:
            return left + right + (left + right - whole) / 15

        # Sinon on subdivise encore
        return self.adaptive_simpson(
            f, a, c, tol / 2, depth + 1
        ) + self.adaptive_simpson(f, c, b, tol / 2, depth + 1)


class GaussQuadrature:
    """
    BONUS : Méthodes de Quadrature de Gauss-Legendre.
    Très précises car elles choisissent les points d'évaluation de manière optimale.
    """

    @staticmethod
    def gauss_legendre_2(f, a, b):
        """Quadrature à 2 points (exacte pour les polynômes jusqu'au degré 3)."""
        # Points et poids sur l'intervalle [-1, 1]
        nodes = np.array([-1 / np.sqrt(3), 1 / np.sqrt(3)])
        weights = np.array([1.0, 1.0])

        # Changement de variable vers [a, b]
        mid = (a + b) / 2
        diff = (b - a) / 2
        x_mapped = mid + diff * nodes

        return diff * np.sum(weights * f(x_mapped))

    @staticmethod
    def gauss_legendre_3(f, a, b):
        """Quadrature à 3 points (exacte pour les polynômes jusqu'au degré 5)."""
        nodes = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
        weights = np.array([5 / 9, 8 / 9, 5 / 9])

        mid = (a + b) / 2
        diff = (b - a) / 2
        x_mapped = mid + diff * nodes

        return diff * np.sum(weights * f(x_mapped))
