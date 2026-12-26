from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from .individual import Individual


@dataclass
class GenerationStats:
    """Summary metrics recorded at the end of a single generation."""

    generation: int
    best_fitness: float
    mean_fitness: float
    median_fitness: float
    std_fitness: float
    diversity: float
    evaluations: int
    crossover_prob: float
    mutation_prob: float


@dataclass
class OptimizationResult:
    """Complete output returned by GeneticAlgorithm.run()."""

    best_individual: Individual
    best_fitness: float
    generations_run: int
    total_evaluations: int
    execution_time: float
    minimize: bool
    seed: int | None
    history: list[GenerationStats] = field(default_factory=list)

    @property
    def best_genes(self) -> np.ndarray:
        return self.best_individual.chromosome.genes.copy()

    @property
    def best_history(self) -> np.ndarray:
        return np.asarray([s.best_fitness for s in self.history], dtype=np.float64)

    @property
    def mean_history(self) -> np.ndarray:
        return np.asarray([s.mean_fitness for s in self.history], dtype=np.float64)

    @property
    def median_history(self) -> np.ndarray:
        return np.asarray([s.median_fitness for s in self.history], dtype=np.float64)

    @property
    def std_history(self) -> np.ndarray:
        return np.asarray([s.std_fitness for s in self.history], dtype=np.float64)

    @property
    def diversity_history(self) -> np.ndarray:
        return np.asarray([s.diversity for s in self.history], dtype=np.float64)

    def __repr__(self) -> str:
        return (
            f"OptimizationResult(best_fitness={self.best_fitness:.6g}, "
            f"generations={self.generations_run}, "
            f"evaluations={self.total_evaluations}, "
            f"time={self.execution_time:.3f}s)"
        )