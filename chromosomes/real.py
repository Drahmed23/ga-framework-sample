from __future__ import annotations

from typing import Sequence
import numpy as np
from .base import Chromosome


class RealChromosome(Chromosome):
    """Chromosome encoding continuous variables within box bounds [L_i, U_i]."""

    def __init__(
        self,
        genes: np.ndarray | Sequence[float],
        lower_bounds: float | Sequence[float] | np.ndarray,
        upper_bounds: float | Sequence[float] | np.ndarray,
        auto_repair: bool = False,
    ):
        arr = np.asarray(genes, dtype=np.float64)
        super().__init__(arr)

        self.lower_bounds = np.broadcast_to(
            np.asarray(lower_bounds, dtype=np.float64), self.genes.shape
        ).copy()
        self.upper_bounds = np.broadcast_to(
            np.asarray(upper_bounds, dtype=np.float64), self.genes.shape
        ).copy()

        if np.any(self.lower_bounds > self.upper_bounds):
            raise ValueError("All lower_bounds must be <= upper_bounds.")

        if auto_repair:
            self.repair()
        elif not self.is_valid():
            raise ValueError("RealChromosome genes lie outside [lower_bounds, upper_bounds].")

    def copy(self) -> RealChromosome:
        clone = RealChromosome(
            self.genes.copy(),
            self.lower_bounds.copy(),
            self.upper_bounds.copy(),
        )
        clone.fitness = self.fitness
        return clone

    def is_valid(self) -> bool:
        return bool(
            np.all(np.isfinite(self.genes))
            and np.all(self.genes >= self.lower_bounds)
            and np.all(self.genes <= self.upper_bounds)
        )

    def repair(self) -> None:
        clipped = np.clip(self.genes, self.lower_bounds, self.upper_bounds)
        if not np.array_equal(clipped, self.genes):
            self.genes = clipped
            self.invalidate_fitness()