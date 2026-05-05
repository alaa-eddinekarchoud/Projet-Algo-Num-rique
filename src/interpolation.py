"""
Module d'interpolation polynomiale.
Implémente les méthodes de Lagrange et de Newton (différences divisées).
"""

import numpy as np


class PolynomialInterpolation:
    """
    Interpolation polynomiale par les méthodes de Lagrange et de Newton.

    Paramètres
    ----------
    x_points : array-like
        Points d'abscisse (doivent être distincts).
    y_points : array-like
        Valeurs correspondantes.
    """

    def __init__(self, x_points, y_points):
        x = np.array(x_points, dtype=float)
        y = np.array(y_points, dtype=float)

        if x.shape != y.shape:
            raise ValueError("x_points et y_points doivent avoir la même longueur.")
        if len(np.unique(x)) != len(x):
            raise ValueError("Les points x doivent être distincts.")

        self.x = x
        self.y = y
        self.n = len(x)
        self._newton_coeffs = None  # calculés à la demande

    # ------------------------------------------------------------------
    # Méthode de Lagrange
    # ------------------------------------------------------------------

    def lagrange(self, x_eval):
        """
        Évalue le polynôme interpolateur de Lagrange en x_eval.

        La formule est :
            P(x) = sum_{i=0}^{n-1} y_i * L_i(x)
        où
            L_i(x) = prod_{j != i} (x - x_j) / (x_i - x_j)

        Paramètres
        ----------
        x_eval : float ou array-like
            Point(s) où évaluer le polynôme.

        Retourne
        --------
        float ou ndarray : valeur(s) interpolée(s).
        """

        ##convertir x_eval en array pour gérer les évaluations vectorielles
        x_eval = np.asarray(x_eval, dtype=float)
        scalar = x_eval.ndim == 0
        x_eval = np.atleast_1d(x_eval)
        ##

        result = np.zeros_like(x_eval)
        for i in range(self.n):
            Li = np.ones_like(x_eval)
            for j in range(self.n):
                if j != i:
                    Li *= (x_eval - self.x[j]) / (self.x[i] - self.x[j])
            result += self.y[i] * Li

        return result[0] if scalar else result

    # ------------------------------------------------------------------
    # Méthode de Newton (différences divisées)
    # ------------------------------------------------------------------

    def newton_coefficients(self):
        """
        Calcule les coefficients de Newton par la méthode des différences divisées.

        La table des différences divisées est construite de façon itérative :
            f[x_i]           = y_i
            f[x_i, x_{i+1}] = (f[x_{i+1}] - f[x_i]) / (x_{i+1} - x_i)
            ...

        Retourne
        --------
        ndarray : coefficients c[0], c[1], ..., c[n-1]  (diagonale de la table).
        """
        n = self.n
        # Copie de la première colonne (valeurs y)
        table = self.y.copy()
        coeffs = [table[0]]

        for j in range(1, n):
            table_new = np.zeros(n - j)
            for i in range(n - j):
                table_new[i] = (table[i + 1] - table[i]) / (self.x[i + j] - self.x[i])
            coeffs.append(table_new[0])
            table = table_new

        self._newton_coeffs = np.array(coeffs)
        return self._newton_coeffs

    def newton_eval(self, x_eval):
        if self._newton_coeffs is None:
            self.newton_coefficients()

        x_eval = np.asarray(x_eval, dtype=float)
        scalar = x_eval.ndim == 0
        x_eval = np.atleast_1d(x_eval)

        c = self._newton_coeffs
        result = np.zeros_like(x_eval)

        for i in range(self.n):
            # Calculer le produit (x-x0)(x-x1)...(x-x_{i-1})
            produit = np.ones_like(x_eval)
            for j in range(i):
                produit = produit * (x_eval - self.x[j])

            # Ajouter c_i * produit au résultat
            result += c[i] * produit

        return result[0] if scalar else result

    # ------------------------------------------------------------------
    # Interface unifiée
    # ------------------------------------------------------------------

    def evaluate(self, x_eval, method="newton"):
        """
        Interface unifiée pour évaluer l'interpolation.

        Paramètres
        ----------
        x_eval  : float ou array-like
        method  : 'newton' (défaut) ou 'lagrange'

        Retourne
        --------
        float ou ndarray
        """
        if method == "newton":
            return self.newton_eval(x_eval)
        elif method == "lagrange":
            return self.lagrange(x_eval)
        else:
            raise ValueError(
                f"Méthode inconnue : '{method}'. Choisir 'newton' ou 'lagrange'."
            )
