from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np

from core.engine import GeneticAlgorithm
from core.result import OptimizationResult


@dataclass
class MultiSeedReport:
    """Aggregated experimental statistics across multiple independent random seeds."""

    label: str
    results: list[OptimizationResult]
    minimize: bool

    @property
    def final_fitnesses(self) -> np.ndarray:
        return np.asarray([r.best_fitness for r in self.results], dtype=np.float64)

    @property
    def best_fitness(self) -> float:
        vals = self.final_fitnesses
        return float(np.min(vals) if self.minimize else np.max(vals))

    @property
    def mean_fitness(self) -> float:
        return float(np.mean(self.final_fitnesses))

    @property
    def median_fitness(self) -> float:
        return float(np.median(self.final_fitnesses))

    @property
    def std_fitness(self) -> float:
        return float(np.std(self.final_fitnesses))

    @property
    def mean_generations(self) -> float:
        return float(np.mean([r.generations_run for r in self.results]))

    @property
    def mean_evaluations(self) -> float:
        return float(np.mean([r.total_evaluations for r in self.results]))

    @property
    def mean_time(self) -> float:
        return float(np.mean([r.execution_time for r in self.results]))

    def convergence_matrix(self) -> np.ndarray:
        """Return (num_seeds, max_len) matrix of best-fitness curves (forward-filled if early-stopped)."""
        max_len = max(len(r.best_history) for r in self.results)
        mat = np.empty((len(self.results), max_len), dtype=np.float64)
        for i, res in enumerate(self.results):
            curve = res.best_history
            mat[i, : len(curve)] = curve
            if len(curve) < max_len:
                mat[i, len(curve) :] = curve[-1]
        return mat

    def summary_dict(self) -> dict[str, float | str | int]:
        return {
            "config": self.label,
            "seeds": len(self.results),
            "best": self.best_fitness,
            "mean": self.mean_fitness,
            "median": self.median_fitness,
            "std": self.std_fitness,
            "mean_gens": self.mean_generations,
            "mean_evals": self.mean_evaluations,
            "mean_time_s": self.mean_time,
        }


def run_multi_seed_experiment(
    label: str,
    ga_factory: Callable[[int], GeneticAlgorithm],
    seeds: Sequence[int] | int = 15,
) -> MultiSeedReport:
    """Run ga_factory(seed).run() across independent seeds and aggregate metrics.

    Pass a factory function `lambda seed: GeneticAlgorithm(..., random_seed=seed)`
    so each seed gets a completely fresh engine and operator state.
    """
    seed_list = list(range(seeds)) if isinstance(seeds, int) else list(seeds)
    if not seed_list:
        raise ValueError("seeds must be non-empty.")

    results: list[OptimizationResult] = []
    for seed in seed_list:
        engine = ga_factory(seed)
        results.append(engine.run())

    return MultiSeedReport(label=label, results=results, minimize=results[0].minimize)


def format_summary_table(reports: Sequence[MultiSeedReport]) -> str:
    """Format a clean text table comparing multiple MultiSeedReport objects."""
    header = (
        f"{'Configuration':<26} | {'Best':>10} | {'Mean':>10} | {'Std':>10} | "
        f"{'Avg Gens':>8} | {'Avg Evals':>9} | {'Time (s)':>8}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for rep in reports:
        lines.append(
            f"{rep.label:<26} | {rep.best_fitness:>10.5g} | {rep.mean_fitness:>10.5g} | "
            f"{rep.std_fitness:>10.5g} | {rep.mean_generations:>8.1f} | "
            f"{rep.mean_evaluations:>9.1f} | {rep.mean_time:>8.3f}"
        )
    return "\n".join(lines)