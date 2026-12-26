from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from core.individual import Individual
from core.population import Population


def _fitness_to_probabilities(population: Population) -> np.ndarray:
    """Convert raw objective values into valid non-negative selection probabilities."""
    values = population.fitness_values()
    n = len(values)

    if population.minimize:
        # Invert so lower objective values receive higher selection weight
        weights = np.max(values) - values
    else:
        min_val = np.min(values)
        # Shift only if negative values exist; otherwise preserve raw f_i / sum(f_j)
        weights = values - min_val if min_val < 0.0 else values.copy()

    total = float(np.sum(weights))
    if total <= 0.0 or not np.isfinite(total):
        return np.full(n, 1.0 / n, dtype=np.float64)
    return weights / total


class SelectionOperator(ABC):
    """Abstract interface for parent selection mechanisms."""

    @abstractmethod
    def select(
        self,
        population: Population,
        n: int,
        rng: np.random.Generator,
    ) -> list[Individual]:
        """Select and return n parent individuals from the population."""


class RouletteWheelSelection(SelectionOperator):
    """Fitness-proportionate selection via n independent wheel spins."""

    def select(
        self,
        population: Population,
        n: int,
        rng: np.random.Generator,
    ) -> list[Individual]:
        probs = _fitness_to_probabilities(population)
        indices = rng.choice(len(population), size=n, replace=True, p=probs)
        return [population[int(idx)] for idx in indices]


class StochasticUniversalSampling(SelectionOperator):
    """Low-variance fitness-proportionate selection using n evenly spaced pointers."""

    def select(
        self,
        population: Population,
        n: int,
        rng: np.random.Generator,
    ) -> list[Individual]:
        if n <= 0:
            return []
        probs = _fitness_to_probabilities(population)
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0  # guard against floating-point drift

        step = 1.0 / n
        start = rng.uniform(0.0, step)
        pointers = start + step * np.arange(n, dtype=np.float64)
        indices = np.searchsorted(cdf, pointers, side="right")
        indices = np.clip(indices, 0, len(population) - 1)
        return [population[int(idx)] for idx in indices]


class RankSelection(SelectionOperator):
    """Linear rank-based selection preventing super-individual takeover."""

    def __init__(self, selection_pressure: float = 1.5):
        if not (1.0 <= selection_pressure <= 2.0):
            raise ValueError("selection_pressure must be in [1.0, 2.0].")
        self.selection_pressure = selection_pressure

    def select(
        self,
        population: Population,
        n: int,
        rng: np.random.Generator,
    ) -> list[Individual]:
        pop_size = len(population)
        if pop_size == 1:
            return [population[0]] * n

        # Sort from worst (rank 1) to best (rank N)
        ordered = list(reversed(population.sorted_individuals()))
        ranks = np.arange(1, pop_size + 1, dtype=np.float64)
        s = self.selection_pressure
        probs = (2.0 - s) / pop_size + (2.0 * (ranks - 1.0) * (s - 1.0)) / (
            pop_size * (pop_size - 1.0)
        )
        probs /= np.sum(probs)

        indices = rng.choice(pop_size, size=n, replace=True, p=probs)
        return [ordered[int(idx)] for idx in indices]


class TournamentSelection(SelectionOperator):
    """Randomly samples k candidates and picks the fittest; tunable selection pressure."""

    def __init__(self, tournament_size: int = 3):
        if tournament_size < 1:
            raise ValueError("tournament_size must be >= 1.")
        self.tournament_size = tournament_size

    def select(
        self,
        population: Population,
        n: int,
        rng: np.random.Generator,
    ) -> list[Individual]:
        pop_size = len(population)
        k = min(self.tournament_size, pop_size)
        selected: list[Individual] = []

        for _ in range(n):
            contestant_idx = rng.choice(pop_size, size=k, replace=False)
            contestants = [population[int(idx)] for idx in contestant_idx]
            winner = (
                min(contestants, key=lambda ind: ind.fitness)  # type: ignore[arg-type, return-value]
                if population.minimize
                else max(contestants, key=lambda ind: ind.fitness)  # type: ignore[arg-type, return-value]
            )
            selected.append(winner)

        return selected