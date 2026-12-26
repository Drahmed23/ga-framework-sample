from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class Chromosome(ABC):
    """Abstract base class representing one candidate solution."""

    def __init__(self, genes: np.ndarray):
        arr = np.asarray(genes)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("Chromosome genes must be a non-empty 1D array.")
        self.genes: np.ndarray = arr
        self.fitness: float | None = None

    def __len__(self) -> int:
        return int(self.genes.size)

    def invalidate_fitness(self) -> None:
        """Mark cached fitness as stale after genes are modified."""
        self.fitness = None

    @abstractmethod
    def copy(self) -> Chromosome:
        """Return an independent deep copy (genes, metadata, and cached fitness)."""

    @abstractmethod
    def is_valid(self) -> bool:
        """Return True if genes satisfy this representation's domain constraints."""

    @abstractmethod
    def repair(self) -> None:
        """Project or fix genes in-place so they satisfy domain constraints."""

    def __repr__(self) -> str:
        fit = f"{self.fitness:.4f}" if self.fitness is not None else "None"
        return f"{self.__class__.__name__}(len={len(self)}, fitness={fit})"