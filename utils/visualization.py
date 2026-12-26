from __future__ import annotations

from pathlib import Path
from typing import Sequence
import matplotlib.pyplot as plt
import numpy as np

from core.result import OptimizationResult
from problems.system_id import SystemIdentificationProblem, simulate_second_order_step
from problems.tsp import TSPProblem
from utils.statistics import MultiSeedReport


def _finalize_figure(
    fig: plt.Figure,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    fig.tight_layout()
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_multi_seed_convergence(
    reports: Sequence[MultiSeedReport],
    title: str = "Multi-Seed Convergence Analysis",
    ylabel: str = "Objective Function J(X)",
    log_scale: bool = False,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot mean best-fitness curves with +/- 1 std shaded bands across seeds."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = ["#1B365D", "#D97706", "#0D9488", "#7C3AED", "#DC2626", "#2563EB"]
    styles = ["-", "--", "-.", ":", "-", "--"]

    for idx, rep in enumerate(reports):
        mat = rep.convergence_matrix()
        gens = np.arange(mat.shape[1])
        mean_curve = np.mean(mat, axis=0)
        std_curve = np.std(mat, axis=0)

        color = colors[idx % len(colors)]
        style = styles[idx % len(styles)]
        ax.plot(
            gens,
            mean_curve,
            linestyle=style,
            linewidth=2.0,
            color=color,
            label=f"{rep.label} (mean, n={len(rep.results)})",
        )
        lower = mean_curve - std_curve
        upper = mean_curve + std_curve
        if log_scale:
            lower = np.maximum(lower, 1e-12)
        ax.fill_between(gens, lower, upper, color=color, alpha=0.18, label=f"{rep.label} (±1 std)")

    if log_scale:
        ax.set_yscale("log")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Generation")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, frameon=True)
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_fitness_boxplots(
    reports: Sequence[MultiSeedReport],
    title: str = "Final Fitness Distribution Across Seeds",
    ylabel: str = "Final Best Fitness",
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot comparative boxplots of final best fitness across multiple configurations."""
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    data = [rep.final_fitnesses for rep in reports]
    labels = [rep.label for rep in reports]

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showmeans=True)
    palette = ["#93C5FD", "#FCD34D", "#6EE7B7", "#C4B5FD", "#FCA5A5", "#A5B4FC"]
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(palette[i % len(palette)])
        patch.set_edgecolor("#1B365D")

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    if len(labels) > 4:
        plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_adaptive_dynamics(
    result: OptimizationResult,
    title: str = "Adaptive GA (AGA) Dynamics",
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot normalized population diversity alongside adaptive Pc and Pm curves."""
    gens = np.asarray([s.generation for s in result.history])
    div = result.diversity_history
    max_div = float(np.max(div)) if np.max(div) > 0 else 1.0
    norm_div = div / max_div
    pcs = np.asarray([s.crossover_prob for s in result.history])
    pms = np.asarray([s.mutation_prob for s in result.history])

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(gens, norm_div, color="#1B365D", linewidth=2.0, label="Population Diversity (Norm. Std)")
    ax.plot(gens, pms, color="#DC2626", linestyle="--", linewidth=2.0, label="Adaptive Pm")
    ax.plot(gens, pcs, color="#0D9488", linestyle="-.", linewidth=1.8, label="Adaptive Pc")

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Normalized Value / Probability")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=9)
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_tsp_tour(
    problem: TSPProblem,
    tour: np.ndarray,
    title: str = "Optimized TSP Tour",
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot city coordinates and the closed tour path."""
    if problem.coordinates is None:
        raise ValueError("TSPProblem.coordinates is required to plot a tour.")
    coords = problem.coordinates
    closed = np.append(tour, tour[0])

    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    ax.plot(coords[closed, 0], coords[closed, 1], "-o", color="#1B365D", linewidth=1.8, markersize=6)
    for city_idx, (x, y) in enumerate(coords):
        ax.annotate(str(city_idx), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle=":", alpha=0.5)
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_system_id_fit(
    problem: SystemIdentificationProblem,
    ga_params: np.ndarray,
    scipy_params: np.ndarray | None = None,
    title: str = "Second-Order System Identification",
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Compare measured noisy step response against GA and SciPy identified models."""
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.scatter(problem.t, problem.y_measured, s=12, color="#94A3B8", alpha=0.65, label="Measured (noisy)")

    y_ga = simulate_second_order_step(problem.t, *ga_params.tolist())
    ax.plot(problem.t, y_ga, color="#1B365D", linewidth=2.2, label="GA Estimate")

    if scipy_params is not None:
        y_sp = simulate_second_order_step(problem.t, *scipy_params.tolist())
        ax.plot(problem.t, y_sp, color="#D97706", linestyle="--", linewidth=1.8, label="SciPy Baseline")

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Step Response y(t)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=9)
    return _finalize_figure(fig, save_path=save_path, show=show)