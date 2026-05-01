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


class LinearSpline:
    """
    Interpolation par spline linéaire (segments de droites).
    """

    def __init__(self, x_points, y_points):
        self.x = np.array(x_points, dtype=float)
        self.y = np.array(y_points, dtype=float)

        if len(self.x) != len(self.y):
            raise ValueError("x_points et y_points doivent avoir la même longueur.")

        # On s'assure que les points sont triés par abscisse
        idx = np.argsort(self.x)
        self.x = self.x[idx]
        self.y = self.y[idx]

    def _find_interval(self, x):
        """Trouve l'indice i tel que x_i <= x < x_{i+1} par recherche dichotomique."""
        if x < self.x[0] or x > self.x[-1]:
            return None
        # np.searchsorted est très efficace pour cela
        return np.searchsorted(self.x, x, side="right") - 1

    def evaluate(self, x_eval):
        """Évalue la spline linéaire en x_eval (supporte les tableaux NumPy)."""
        x_eval = np.asarray(x_eval, dtype=float)
        scalar = x_eval.ndim == 0
        x_eval = np.atleast_1d(x_eval)

        results = np.zeros_like(x_eval)
        for idx, val in enumerate(x_eval):
            i = self._find_interval(val)

            if i is None:
                # Gestion simple des bords
                results[idx] = self.y[0] if val < self.x[0] else self.y[-1]
                continue

            if i >= len(self.x) - 1:  # Cas particulier au bord droit exact
                results[idx] = self.y[-1]
                continue

            # Formule d'interpolation linéaire :
            # y = y_i + (y_{i+1} - y_i) / (x_{i+1} - x_i) * (x - x_i)
            pente = (self.y[i + 1] - self.y[i]) / (self.x[i + 1] - self.x[i])
            results[idx] = self.y[i] + pente * (val - self.x[i])

        return results[0] if scalar else results


class CubicSpline:
    """
    Interpolation par spline cubique naturelle.
    Condition : S''(x_0) = S''(x_n) = 0
    """

    def __init__(self, x_points, y_points):
        self.x = np.array(x_points, dtype=float)
        self.y = np.array(y_points, dtype=float)
        self.n = len(self.x) - 1

        if self.n < 2:
            raise ValueError("Il faut au moins 3 points pour une spline cubique.")

        # Tri des points
        idx = np.argsort(self.x)
        self.x, self.y = self.x[idx], self.y[idx]

        # Calcul des coefficients
        self.a, self.b, self.c, self.d = self._compute_coefficients()

    def _find_interval(self, x_val):
        """Trouve l'indice i tel que x_i <= x_val < x_{i+1}."""
        if x_val < self.x[0] or x_val > self.x[-1]:
            return None
        idx = np.searchsorted(self.x, x_val, side="right") - 1
        return min(idx, self.n - 1)

    def _solve_tridiagonal(self, lower, diag, upper, b):
        """Algorithme de Thomas pour résoudre un système tridiagonal Ax = b."""
        n = len(b)
        c_prime = np.zeros(n)
        d_prime = np.zeros(n)
        x = np.zeros(n)

        c_prime[0] = upper[0] / diag[0]
        d_prime[0] = b[0] / diag[0]

        for i in range(1, n):
            m = diag[i] - lower[i - 1] * c_prime[i - 1]
            if i < n - 1:
                c_prime[i] = upper[i] / m
            d_prime[i] = (b[i] - lower[i - 1] * d_prime[i - 1]) / m

        x[-1] = d_prime[-1]
        for i in range(n - 2, -1, -1):
            x[i] = d_prime[i] - c_prime[i] * x[i + 1]
        return x

    def _compute_coefficients(self):
        """Calcule les coefficients a, b, c, d de la spline."""
        h = np.diff(self.x)
        a = self.y[:-1]  # a_i = y_i

        diag = np.ones(self.n + 1)
        lower = np.zeros(self.n)
        upper = np.zeros(self.n)
        rhs = np.zeros(self.n + 1)

        for i in range(1, self.n):
            lower[i - 1] = h[i - 1]
            diag[i] = 2 * (h[i - 1] + h[i])
            upper[i] = h[i]
            rhs[i] = 3 * (
                (self.y[i + 1] - self.y[i]) / h[i]
                - (self.y[i] - self.y[i - 1]) / h[i - 1]
            )

        c = self._solve_tridiagonal(lower, diag, upper, rhs)

        b = np.zeros(self.n)
        d = np.zeros(self.n)
        for i in range(self.n):
            b[i] = (self.y[i + 1] - self.y[i]) / h[i] - h[i] * (c[i + 1] + 2 * c[i]) / 3
            d[i] = (c[i + 1] - c[i]) / (3 * h[i])

        return a, b, c[:-1], d

    def evaluate(self, x_eval):
        """Évalue la spline (S_i(x) = a + b*dx + c*dx^2 + d*dx^3)."""
        x_eval = np.atleast_1d(x_eval)
        res = np.zeros_like(x_eval)
        for idx, val in enumerate(x_eval):
            i = self._find_interval(val)
            if i is None:
                res[idx] = self.y[0] if val < self.x[0] else self.y[-1]
                continue
            dx = val - self.x[i]
            res[idx] = (
                self.a[i] + self.b[i] * dx + self.c[i] * dx**2 + self.d[i] * dx**3
            )
        return res if len(res) > 1 else res[0]

    def derivative(self, x_eval, order=1):
        """Calcule la dérivée d'ordre 1 ou 2."""
        if order not in [1, 2]:
            raise ValueError("Seules les dérivées d'ordre 1 et 2 sont supportées.")

        x_eval = np.atleast_1d(x_eval)
        res = np.zeros_like(x_eval)
        for idx, val in enumerate(x_eval):
            i = self._find_interval(val)
            if i is None:
                continue

            dx = val - self.x[i]
            if order == 1:
                # S'_i(x) = b + 2*c*dx + 3*d*dx^2
                res[idx] = self.b[i] + 2 * self.c[i] * dx + 3 * self.d[i] * dx**2
            else:
                # S''_i(x) = 2*c + 6*d*dx
                res[idx] = 2 * self.c[i] + 6 * self.d[i] * dx
        return res if len(res) > 1 else res[0]
        x_eval = np.atleast_1d(x_eval)
        res = np.zeros_like(x_eval)
        for idx, val in enumerate(x_eval):
            # Utilisation de la logique de recherche d'intervalle
            i = np.searchsorted(self.x, val, side="right") - 1
            i = max(0, min(i, self.n - 1))
            dx = val - self.x[i]
            res[idx] = (
                self.a[i] + self.b[i] * dx + self.c[i] * dx**2 + self.d[i] * dx**3
            )
        return res if len(res) > 1 else res[0]
