"""
Programme principal — Projet d'Analyse Numérique
Interpolation et Intégration Numérique
"""

import numpy as np
import os
import sys

# Ajout du chemin src pour les imports
sys.path.insert(0, os.path.dirname(__file__))

from src.interpolation import PolynomialInterpolation
from src.problems import CoolingProblem, FlowProblem
from src.integration import NewtonCotes, AdaptiveIntegration
from src.visualizer import Visualizer

# ── Dossier de sortie des figures ──────────────────────
OUTPUT_DIR = "results/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════
#  DONNÉES EXPÉRIMENTALES (Annexe B)
# ══════════════════════════════════════════════════════

# Problème 1 — Refroidissement
t_data = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
T_data = np.array([90, 85, 72, 63, 58, 52, 48, 45, 43, 41, 40], dtype=float)

# Problème 2 — Écoulement
x_data = np.array([0, 0.5, 1.2, 1.8, 2.5, 3.1, 3.7, 4.2, 4.8, 5.3, 6.0])
v_data = np.array([0, 2.1, 3.8, 5.2, 6.4, 7.0, 7.3, 7.2, 6.8, 5.9, 4.5])

viz = Visualizer()

# ══════════════════════════════════════════════════════
#  PARTIE 1 — PHÉNOMÈNE DE RUNGE (Section 2.1 & 6.1)
# ══════════════════════════════════════════════════════


def runge(x):
    return 1.0 / (1.0 + 25.0 * x**2)


def chebyshev_nodes(n, a=-1, b=1):
    k = np.arange(1, n + 1)
    x_unit = np.cos((2 * k - 1) / (2 * n) * np.pi)
    return (a + b) / 2 + (b - a) / 2 * x_unit


print("\n" + "═" * 60)
print("  1. ÉTUDE DU PHÉNOMÈNE DE RUNGE")
print("═" * 60)

x_fin_runge = np.linspace(-1, 1, 500)
y_exacte = runge(x_fin_runge)
interpolations_runge = {}

for n in [5, 10, 15]:
    # Équidistants (oscille)
    x_eq = np.linspace(-1, 1, n)
    pi_eq = PolynomialInterpolation(x_eq, runge(x_eq))
    interpolations_runge[f"Équidistant n={n}"] = pi_eq.evaluate(x_fin_runge)

    # Tchebychev (stable)
    x_ch = chebyshev_nodes(n)
    pi_ch = PolynomialInterpolation(x_ch, runge(x_ch))
    interpolations_runge[f"Tchebychev n={n}"] = pi_ch.evaluate(x_fin_runge)

viz.plot_runge_phenomenon(
    x_fin_runge,
    y_exacte,
    interpolations_runge,
    chemin_sauvegarde=f"{OUTPUT_DIR}/runge.png",
)

# ══════════════════════════════════════════════════════
#  PARTIE 2 — PROBLÈME DE REFROIDISSEMENT (Section 3.4)
# ══════════════════════════════════════════════════════

print("\n" + "═" * 60)
print("  2. ANALYSE DU REFROIDISSEMENT")
print("═" * 60)

cooling = CoolingProblem(t_data, T_data)
cooling.print_questions()

# Calcul de l'intégrale (Chaleur dissipée)
q_total = cooling.total_heat_loss(method="adaptive")
print(f"\n  Quantité de chaleur dissipée (Q) : {q_total:.2f} Joules")

# Préparation graphique
t_fin = np.linspace(0, 10, 300)
T_dict = {
    "Newton": cooling.temperature(t_fin, method="newton"),
    "Spline Cubique": cooling.temperature(t_fin, method="cubic"),
}
# Note : Pour que plot_cooling_analysis fonctionne, assure-toi que
# ta classe Visualizer accepte maintenant un dictionnaire T_dict ou
# adapte l'appel selon ta version finale.
viz.plot_cooling_analysis(
    t_data,
    T_data,
    t_fin,
    T_dict["Newton"],
    T_dict["Spline Cubique"],
    chemin_sauvegarde=f"{OUTPUT_DIR}/refroidissement.png",
)

# ══════════════════════════════════════════════════════
#  PARTIE 3 — PROBLÈME D'ÉCOULEMENT (Section 3.4)
# ══════════════════════════════════════════════════════

print("\n" + "═" * 60)
print("  3. ANALYSE DE L'ÉCOULEMENT")
print("═" * 60)

flow = FlowProblem(x_data, v_data)
flow.print_questions()

# Calcul du débit volumique
debit = flow.total_flow_rate(method="adaptive")
print(f"\n  Débit volumique total (D) : {debit:.4f} m³/s")

# Graphique écoulement
x_plot = np.linspace(0, 6, 300)
v_c = flow.velocity(x_plot, method="cubic")
viz.plot_flow_analysis(
    x_data,
    v_data,
    x_plot,
    v_c,
    flow.largeur,
    chemin_sauvegarde=f"{OUTPUT_DIR}/ecoulement.png",
)

# ══════════════════════════════════════════════════════
#  PARTIE 4 — ANALYSE DE CONVERGENCE (Section 4.2)
# ══════════════════════════════════════════════════════

print("\n" + "═" * 60)
print("  4. ÉTUDE DE CONVERGENCE (f(x) = exp(x))")
print("═" * 60)

f_test = lambda x: np.exp(x)
val_exacte = np.exp(1) - np.exp(0)  # e - 1
n_values = [2, 4, 8, 16, 32, 64, 128]

print(f"{'n':>5} | {'Erreur Trapèze':>18} | {'Erreur Simpson':>18}")
print("-" * 50)

errors_trap = []
errors_simp = []

for n in n_values:
    err_trap = abs(val_exacte - NewtonCotes.trapezoidal(f_test, 0, 1, n=n))
    err_simp = abs(val_exacte - NewtonCotes.simpson(f_test, 0, 1, n=n))
    errors_trap.append(err_trap)
    errors_simp.append(err_simp)
    print(f"{n:5} | {err_trap:18.2e} | {err_simp:18.2e}")

viz.plot_convergence(
    n_values,
    [errors_trap, errors_simp],
    ["Trapèze", "Simpson"],
    "Convergence de l'intégration numérique (f(x)=exp(x))",
    chemin_sauvegarde=f"{OUTPUT_DIR}/convergence_errors.png",
)

print(f"\n  ✔ Figures sauvegardées dans '{OUTPUT_DIR}'")
print(f"  ✔ Analyse terminée.\n")
