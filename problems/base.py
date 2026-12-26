from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from chromosomes.base import Chromosome


class Problem(ABC):
    """Abstract base class defining an optimization problem."""

    minimize: bool = True

    @abstractmethod
    def create_random_chromosome(self, rng: np.random.Generator) -> Chromosome:
        """Factory method returning a valid random chromosome."""

    @abstractmethod
    def evaluate(self, chromosome: Chromosome) -> float:
        """Compute the scalar objective value for the given chromosome."""

    def is_feasible(self, chromosome: Chromosome) -> bool:
        """Return True if domain constraints are satisfied (override for constrained problems)."""
        return chromosome.is_valid()

    def penalty(self, chromosome: Chromosome) -> float:
        """Return a non-negative constraint penalty (0.0 for unconstrained problems)."""
        return 0.0

    def evaluate_with_penalty(self, chromosome: Chromosome) -> float:
        """Evaluate objective plus/minus any constraint penalty according to optimization direction."""
        raw = float(self.evaluate(chromosome))
        pen = float(self.penalty(chromosome))
        if pen < 0.0:
            raise ValueError("Penalty must be non-negative.")
        return raw + pen if self.minimize else raw - pen