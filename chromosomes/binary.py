from __future__ import annotations

import numpy as np
from .base import Chromosome


class BinaryChromosome(Chromosome):
    """Chromosome encoding a bitstring with values strictly in {0, 1}."""

    def __init__(self, genes: np.ndarray | list[int]):
        arr = np.asarray(genes, dtype=np.int8)
        super().__init__(arr)
        if not self.is_valid():
            raise ValueError("BinaryChromosome genes must contain only 0 and 1.")

    def copy(self) -> BinaryChromosome:
        clone = BinaryChromosome(self.genes.copy())
        clone.fitness = self.fitness
        return clone

    def is_valid(self) -> bool:
        return bool(np.all((self.genes == 0) | (self.genes == 1)))

    def repair(self) -> None:
        repaired = np.where(self.genes > 0, 1, 0).astype(np.int8)
        if not np.array_equal(repaired, self.genes):
            self.genes = repaired
            self.invalidate_fitness()