"""
Module d'application des méthodes d'interpolation aux problèmes physiques.
"""

import numpy as np
from src.interpolation import PolynomialInterpolation, LinearSpline, CubicSpline
from src.integration import NewtonCotes, AdaptiveIntegration


# ══════════════════════════════════════════════════════
#  PROBLÈME 1 — Refroidissement d'un composant
# ══════════════════════════════════════════════════════
class CoolingProblem:
    """
    Classe gérant le problème de refroidissement d'un composant électronique.
    Utilise l'interpolation pour estimer la température et l'intégration pour la perte de chaleur.
    """

    def __init__(self, t_data, T_data, T_ambient=20.0, h_coeff=50.0):
        """
        Initialise le problème avec les données mesurées.

        Args:
            t_data: Liste des instants (s)
            T_data: Liste des températures mesurées (°C)
            T_ambient: Température ambiante (°C)
            h_coeff: Coefficient de transfert thermique (W/°C)
        """
        self.instants = np.array(t_data, dtype=float)
        self.temperatures = np.array(T_data, dtype=float)
        self.T_ambiante = T_ambient
        self.coeff_h = h_coeff

        # Initialisation des différents modèles d'interpolation
        self.interp_poly = PolynomialInterpolation(self.instants, self.temperatures)
        self.interp_linear = LinearSpline(self.instants, self.temperatures)
        self.interp_cubic = CubicSpline(self.instants, self.temperatures)
        self.interp_poly.newton_coefficients()

    def temperature(self, t_eval, method="newton"):
        """Estime la température à l'instant t_eval selon la méthode choisie."""
        if method in ["newton", "lagrange"]:
            return self.interp_poly.evaluate(t_eval, method=method)
        elif method == "linear":
            return self.interp_linear.evaluate(t_eval)
        elif method == "cubic":
            return self.interp_cubic.evaluate(t_eval)
        else:
            raise ValueError(f"Méthode {method} inconnue.")

    def heat_loss_rate(self, t_eval, method="cubic"):
        """Calcule le flux de chaleur instantané : Q'(t) = h * (T(t) - Tamb)."""
        T_t = self.temperature(t_eval, method=method)
        return self.coeff_h * (T_t - self.T_ambiante)

    def total_heat_loss(self, method="adaptive", n=100):
        """Calcule l'énergie totale dissipée (J) par intégration du flux."""
        func = lambda t: self.heat_loss_rate(t, method="cubic")
        a, b = self.instants[0], self.instants[-1]
        if method == "adaptive":
            return AdaptiveIntegration(tol=1e-4).adaptive_simpson(func, a, b)
        return NewtonCotes.simpson(func, a, b, n=n)

    # --- NOUVEAU : MODÈLE EXPONENTIEL (Section 3.4 & 4.3) ---

    def exponential_model(self, t_eval, k):
        """Modèle physique : T(t) = (T0 - Tamb) * exp(-kt) + Tamb"""
        T0 = self.temperatures[0]
        return (T0 - self.T_ambiante) * np.exp(-k * t_eval) + self.T_ambiante

    def model_error(self, k):
        """Calcule l'erreur L1 entre le modèle et l'interpolation."""
        func = lambda t: abs(
            self.temperature(t, method="cubic") - self.exponential_model(t, k)
        )
        # On intègre l'erreur sur toute la durée
        return AdaptiveIntegration(tol=1e-4).adaptive_simpson(
            func, self.instants[0], self.instants[-1]
        )

    def estimate_k(self, k_min=0.01, k_max=0.5, tol=1e-4):
        """Recherche du k optimal par balayage (ou méthode plus précise)."""
        k_values = np.linspace(k_min, k_max, 100)
        errors = [self.model_error(k) for k in k_values]
        return k_values[np.argmin(errors)]

    def print_questions(self):
        print("=" * 55)
        print("  RÉSULTATS : PROBLÈME 1 (REFROIDISSEMENT)")
        print("=" * 55)
        for t_q in [2.5, 7.3]:
            print(
                f"\n  T(t = {t_q} s) → Newton: {self.temperature(t_q, 'newton'):.4f} | Spline: {self.temperature(t_q, 'cubic'):.4f}"
            )


# ══════════════════════════════════════════════════════
#  PROBLÈME 2 — Écoulement dans un canal
# ══════════════════════════════════════════════════════
class FlowProblem:
    """
    Classe modélisant l'écoulement d'un fluide dans un canal de largeur variable.
    """

    def __init__(self, x_data, v_data, width_func=None):
        """
        Initialise le problème d'écoulement.

        Args:
            x_data: Positions le long du canal (m)
            v_data: Vitesses mesurées (m/s)
            width_func: Fonction décrivant la largeur w(x). Par défaut 0.5 + 0.1*x.
        """
        self.positions = np.array(x_data, dtype=float)
        self.vitesses = np.array(v_data, dtype=float)
        self.largeur = width_func if width_func else (lambda x: 0.5 + 0.1 * x)

        self.interp_poly = PolynomialInterpolation(self.positions, self.vitesses)
        self.interp_cubic = CubicSpline(self.positions, self.vitesses)
        self.interp_poly.newton_coefficients()

    def velocity(self, x_eval, method="cubic"):
        """Calcule la vitesse v(x) à la position x_eval."""
        if method in ["newton", "lagrange"]:
            return self.interp_poly.evaluate(x_eval, method=method)
        return self.interp_cubic.evaluate(x_eval)

    def local_flow_rate(self, x_eval, method="cubic"):
        """Calcule le débit local q(x) = v(x) * w(x)."""
        return self.velocity(x_eval, method=method) * self.largeur(x_eval)

    def total_flow_rate(self, method="adaptive", n=100):
        """Calcule le débit volumique total par intégration de q(x)dx."""
        func = lambda x: self.local_flow_rate(x, method="cubic")
        a, b = self.positions[0], self.positions[-1]
        if method == "adaptive":
            return AdaptiveIntegration(tol=1e-5).adaptive_simpson(func, a, b)
        return NewtonCotes.simpson(func, a, b, n=n)

    def acceleration(self, x_eval):
        """a(x) = v(x) * dv/dx"""
        v = self.velocity(x_eval, method="cubic")
        dv_dx = self.interp_cubic.derivative(x_eval, order=1)
        return v * dv_dx

    def work(self, mass=2.0):
        """Calcul du travail : W = intégrale de m * a(x) dx"""
        func = lambda x: mass * self.acceleration(x)
        a, b = self.positions[0], self.positions[-1]
        return AdaptiveIntegration(tol=1e-4).adaptive_simpson(func, a, b)

    def print_questions(self):
        print("\n" + "=" * 55)
        print("  RÉSULTATS : PROBLÈME 2 (ÉCOULEMENT)")
        print("=" * 55)
        for x_q in [1.2, 3.7, 5.3]:
            print(
                f"  x = {x_q}m → v: {self.velocity(x_q):.4f} | a: {self.acceleration(x_q):.4f}"
            )
