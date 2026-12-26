from __future__ import annotations

from typing import Iterator
import numpy as np
from .individual import Individual


class Population:
    """Manages a collection of Individuals and computes generation statistics."""

    def __init__(self, individuals: list[Individual], minimize: bool = True):
        if not individuals:
            raise ValueError("Population cannot be empty.")
        self.individuals: list[Individual] = list(individuals)
        self.minimize: bool = minimize

    def __len__(self) -> int:
        return len(self.individuals)

    def __iter__(self) -> Iterator[Individual]:
        return iter(self.individuals)

    def __getitem__(self, index: int) -> Individual:
        return self.individuals[index]

    def fitness_values(self) -> np.ndarray:
        """Return a 1D NumPy array of all individuals' fitness values."""
        values: list[float] = []
        for ind in self.individuals:
            if ind.fitness is None:
                raise RuntimeError("All individuals must be evaluated before reading population stats.")
            values.append(ind.fitness)
        return np.asarray(values, dtype=np.float64)

    def best(self) -> Individual:
        self.fitness_values()  # ensure all evaluated
        key = lambda ind: ind.fitness  # type: ignore[return-value]
        return min(self.individuals, key=key) if self.minimize else max(self.individuals, key=key)

    def worst(self) -> Individual:
        self.fitness_values()
        key = lambda ind: ind.fitness  # type: ignore[return-value]
        return max(self.individuals, key=key) if self.minimize else min(self.individuals, key=key)

    def sorted_individuals(self) -> list[Individual]:
        """Return individuals sorted from best to worst."""
        self.fitness_values()
        return sorted(
            self.individuals,
            key=lambda ind: ind.fitness,  # type: ignore[arg-type, return-value]
            reverse=not self.minimize,
        )

    def mean_fitness(self) -> float:
        return float(np.mean(self.fitness_values()))

    def median_fitness(self) -> float:
        return float(np.median(self.fitness_values()))

    def std_fitness(self) -> float:
        return float(np.std(self.fitness_values()))

    def diversity(self) -> float:
        """Representation-agnostic diversity metric (fitness standard deviation)."""
        return self.std_fitness()

    def increment_ages(self) -> None:
        for ind in self.individuals:
            ind.increment_age()