"""
Module de visualisation des résultats d'interpolation et d'intégration.
Respecte les spécifications de la section 3.5 du projet.
"""

import numpy as np
import matplotlib

matplotlib.use(
    "Agg"
)  # Utilisation d'un backend non-interactif pour la sauvegarde de fichiers
import matplotlib.pyplot as plt


class Visualizer:
    def __init__(self, style="seaborn-v0_8-darkgrid", figsize=(10, 6)):
        """Initialise le style et la taille des graphiques."""
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use("ggplot")
        self.taille_figure = figsize

    def plot_interpolation_comparison(
        self, x_data, y_data, interpolators, x_fine, title, chemin_sauvegarde=None
    ):
        """Affiche une comparaison entre plusieurs méthodes d'interpolation."""
        fig, ax = plt.subplots(figsize=self.taille_figure)

        # Tracé des données expérimentales
        ax.scatter(
            x_data,
            y_data,
            color="black",
            zorder=5,
            label="Données expérimentales",
            s=60,
        )

        # Tracé de chaque interpolateur fourni dans le dictionnaire
        for name, y_fine in interpolators.items():
            ax.plot(x_fine, y_fine, label=name, linewidth=2)

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("x", fontsize=12)
        ax.set_ylabel("y", fontsize=12)
        ax.legend()
        ax.grid(True)
        fig.tight_layout()

        if chemin_sauvegarde:
            fig.savefig(chemin_sauvegarde, dpi=150)
        plt.close(fig)

    def plot_runge_phenomenon(
        self, x_fine, y_true, interpolations, chemin_sauvegarde=None
    ):
        """Affiche le phénomène de Runge et l'effet des points de Tchebychev."""
        fig, ax = plt.subplots(figsize=self.taille_figure)

        ax.plot(x_fine, y_true, "k-", linewidth=2.5, label="f(x) exacte", zorder=5)

        for label, y_interp in interpolations.items():
            ax.plot(x_fine, y_interp, linestyle="--", linewidth=1.5, label=label)

        ax.set_ylim(-0.5, 1.5)  # Limite pour mieux voir les oscillations
        ax.set_title("Étude du Phénomène de Runge", fontsize=14, fontweight="bold")
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.legend(fontsize=9, ncol=2)
        ax.grid(True)
        fig.tight_layout()

        if chemin_sauvegarde:
            fig.savefig(chemin_sauvegarde, dpi=150)
        plt.close(fig)

    def plot_convergence(
        self, n_values, errors, methods, title, chemin_sauvegarde=None
    ):
        """Trace l'erreur d'intégration en échelle log-log."""
        fig, ax = plt.subplots(figsize=self.taille_figure)

        for i, method_name in enumerate(methods):
            ax.loglog(n_values, errors[i], "o-", label=method_name, linewidth=2)

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Nombre d'intervalles (n)", fontsize=12)
        ax.set_ylabel("Erreur absolue", fontsize=12)
        ax.legend()
        ax.grid(True, which="both", ls="-")
        fig.tight_layout()

        if chemin_sauvegarde:
            fig.savefig(chemin_sauvegarde, dpi=150)
        plt.close(fig)

    def plot_cooling_analysis(
        self,
        t_data,
        T_data,
        t_fine,
        T_interp,
        k_opt=None,
        T_model=None,
        chemin_sauvegarde=None,
    ):
        """Analyse graphique du refroidissement : mesures, interpolation et modèle physique."""
        fig, ax = plt.subplots(figsize=self.taille_figure)

        ax.scatter(
            t_data, T_data, color="black", label="Mesures expérimentales", zorder=5
        )
        ax.plot(t_fine, T_interp, label="Interpolation (Spline/Newton)", linewidth=2)

        if T_model is not None:
            label_model = f"Modèle Exp (k={k_opt:.4f})" if k_opt else "Modèle Exp"
            ax.plot(t_fine, T_model, "--", label=label_model, color="red", linewidth=2)

        ax.set_title(
            "Refroidissement d'un composant électronique",
            fontsize=14,
            fontweight="bold",
        )
        ax.set_xlabel("Temps t (s)")
        ax.set_ylabel("Température T (°C)")
        ax.legend()
        ax.grid(True)
        fig.tight_layout()

        if chemin_sauvegarde:
            fig.savefig(chemin_sauvegarde, dpi=150)
        plt.close(fig)

    def plot_flow_analysis(
        self, x_data, v_data, x_fine, v_interp, w_function, chemin_sauvegarde=None
    ):
        """Analyse de l'écoulement avec profil de vitesse et débit local (aire sous la courbe)."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # 1. Profil de vitesse
        ax1.scatter(x_data, v_data, color="black", label="Mesures", zorder=5)
        ax1.plot(x_fine, v_interp, label="Vitesse v(x)", color="steelblue", linewidth=2)
        ax1.set_title("Profil de vitesse v(x)", fontsize=13, fontweight="bold")
        ax1.set_xlabel("Position x (m)")
        ax1.set_ylabel("Vitesse v (m/s)")
        ax1.legend()
        ax1.grid(True)

        # 2. Débit local q(x) = v(x) * w(x)
        w_fine = w_function(x_fine)
        q_fine = v_interp * w_fine
        ax2.plot(
            x_fine, q_fine, color="darkorange", linewidth=2, label="Débit local q(x)"
        )
        ax2.fill_between(
            x_fine, q_fine, color="orange", alpha=0.2, label="Débit total (Intégrale)"
        )
        ax2.set_title("Débit local q(x) = v(x) · w(x)", fontsize=13, fontweight="bold")
        ax2.set_xlabel("Position x (m)")
        ax2.set_ylabel("Débit local (m²/s)")
        ax2.legend()
        ax2.grid(True)

        fig.tight_layout()
        if chemin_sauvegarde:
            fig.savefig(chemin_sauvegarde, dpi=150)
        plt.close(fig)
