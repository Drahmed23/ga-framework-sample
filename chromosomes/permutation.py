from __future__ import annotations

from typing import Sequence
import numpy as np
from .base import Chromosome


class PermutationChromosome(Chromosome):
    """Chromosome encoding a valid permutation (bijection) of {0, ..., n - 1}."""

    def __init__(self, genes: np.ndarray | Sequence[int]):
        arr = np.asarray(genes, dtype=np.int64)
        super().__init__(arr)
        if not self.is_valid():
            raise ValueError(
                f"PermutationChromosome must be a bijection of 0..{len(self) - 1} "
                "(no duplicates or missing elements)."
            )

    def copy(self) -> PermutationChromosome:
        clone = PermutationChromosome(self.genes.copy())
        clone.fitness = self.fitness
        return clone

    def is_valid(self) -> bool:
        return bool(np.array_equal(np.sort(self.genes), np.arange(len(self), dtype=np.int64)))

    def repair(self) -> None:
        """Replace duplicates/out-of-range values with missing elements in order."""
        if self.is_valid():
            return
        n = len(self)
        seen: set[int] = set()
        duplicate_positions: list[int] = []
        for idx, val in enumerate(self.genes):
            ival = int(val)
            if 0 <= ival < n and ival not in seen:
                seen.add(ival)
            else:
                duplicate_positions.append(idx)
        missing = [v for v in range(n) if v not in seen]
        repaired = self.genes.copy()
        for idx, val in zip(duplicate_positions, missing):
            repaired[idx] = val
        self.genes = repaired
        self.invalidate_fitness()