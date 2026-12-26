from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from chromosomes import (
    BinaryChromosome,
    Chromosome,
    IntegerChromosome,
    PermutationChromosome,
    RealChromosome,
)


class MutationOperator(ABC):
    """Abstract interface for mutation operators."""

    supported_chromosomes: tuple[type[Chromosome], ...] = ()

    def __init__(self, probability: float = 0.05):
        if not (0.0 <= probability <= 1.0):
            raise ValueError("Mutation probability must be in [0.0, 1.0].")
        self.probability = probability

    def validate_chromosome(self, chromosome: Chromosome) -> None:
        if self.supported_chromosomes and not isinstance(chromosome, self.supported_chromosomes):
            allowed = ", ".join(cls.__name__ for cls in self.supported_chromosomes)
            raise TypeError(
                f"{self.__class__.__name__} does not support {type(chromosome).__name__}. "
                f"Supported types: {allowed}."
            )

    @abstractmethod
    def mutate(self, chromosome: Chromosome, rng: np.random.Generator) -> Chromosome:
        """Return a copy of chromosome, mutating genes according to probability.

        Cached fitness is invalidated ONLY if at least one gene actually changes.
        """


# ---------------------------------------------------------------------------
# Binary Mutation
# ---------------------------------------------------------------------------
class BitFlipMutation(MutationOperator):
    """Flips each bit independently with probability Pm."""

    supported_chromosomes = (BinaryChromosome,)

    def mutate(self, chromosome: Chromosome, rng: np.random.Generator) -> BinaryChromosome:
        self.validate_chromosome(chromosome)
        clone = chromosome.copy()
        assert isinstance(clone, BinaryChromosome)

        mask = rng.random(len(clone)) < self.probability
        if np.any(mask):
            clone.genes[mask] = 1 - clone.genes[mask]
            clone.invalidate_fitness()
        return clone


# ---------------------------------------------------------------------------
# Real-Valued Mutations
# ---------------------------------------------------------------------------
class GaussianMutation(MutationOperator):
    """Adds N(0, sigma) noise per gene with probability Pm and clips to bounds."""

    supported_chromosomes = (RealChromosome,)

    def __init__(self, probability: float = 0.1, sigma: float = 0.1):
        super().__init__(probability)
        if sigma <= 0.0:
            raise ValueError("sigma must be > 0.")
        self.sigma = sigma

    def mutate(self, chromosome: Chromosome, rng: np.random.Generator) -> RealChromosome:
        self.validate_chromosome(chromosome)
        clone = chromosome.copy()
        assert isinstance(clone, RealChromosome)

        mask = rng.random(len(clone)) < self.probability
        if np.any(mask):
            noise = rng.normal(0.0, self.sigma, size=int(np.sum(mask)))
            updated = clone.genes.copy()
            updated[mask] = np.clip(
                updated[mask] + noise,
                clone.lower_bounds[mask],
                clone.upper_bounds[mask],
            )
            if not np.array_equal(updated, clone.genes):
                clone.genes = updated
                clone.invalidate_fitness()
        return clone


class UniformMutation(MutationOperator):
    """Replaces selected real genes with uniform samples in [L_i, U_i]."""

    supported_chromosomes = (RealChromosome,)

    def mutate(self, chromosome: Chromosome, rng: np.random.Generator) -> RealChromosome:
        self.validate_chromosome(chromosome)
        clone = chromosome.copy()
        assert isinstance(clone, RealChromosome)

        mask = rng.random(len(clone)) < self.probability
        if np.any(mask):
            updated = clone.genes.copy()
            updated[mask] = rng.uniform(clone.lower_bounds[mask], clone.upper_bounds[mask])
            if not np.array_equal(updated, clone.genes):
                clone.genes = updated
                clone.invalidate_fitness()
        return clone


class PolynomialMutation(MutationOperator):
    """Deb's bounded polynomial mutation controlled by distribution index eta_m."""

    supported_chromosomes = (RealChromosome,)

    def __init__(self, probability: float = 0.1, eta_m: float = 20.0):
        super().__init__(probability)
        if eta_m < 0.0:
            raise ValueError("eta_m must be >= 0.")
        self.eta_m = eta_m

    def mutate(self, chromosome: Chromosome, rng: np.random.Generator) -> RealChromosome:
        self.validate_chromosome(chromosome)
        clone = chromosome.copy()
        assert isinstance(clone, RealChromosome)

        mask = rng.random(len(clone)) < self.probability
        if not np.any(mask):
            return clone

        updated = clone.genes.copy()
        indices = np.where(mask)[0]
        exp_inv = 1.0 / (self.eta_m + 1.0)

        for idx in indices:
            low = float(clone.lower_bounds[idx])
            high = float(clone.upper_bounds[idx])
            span = high - low
            if span <= 0.0:
                continue

            x = float(updated[idx])
            delta1 = (x - low) / span
            delta2 = (high - x) / span
            u = float(rng.random())

            if u < 0.5:
                val = 2.0 * u + (1.0 - 2.0 * u) * ((1.0 - delta1) ** (self.eta_m + 1.0))
                delta_q = (val ** exp_inv) - 1.0
            else:
                val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * ((1.0 - delta2) ** (self.eta_m + 1.0))
                delta_q = 1.0 - (val ** exp_inv)

            updated[idx] = np.clip(x + delta_q * span, low, high)

        if not np.array_equal(updated, clone.genes):
            clone.genes = updated
            clone.invalidate_fitness()
        return clone


# ---------------------------------------------------------------------------
# Integer Mutation
# ---------------------------------------------------------------------------
class RandomResettingMutation(MutationOperator):
    """Resets selected integer genes to a random integer within [L_i, U_i]."""

    supported_chromosomes = (IntegerChromosome,)

    def mutate(self, chromosome: Chromosome, rng: np.random.Generator) -> IntegerChromosome:
        self.validate_chromosome(chromosome)
        clone = chromosome.copy()
        assert isinstance(clone, IntegerChromosome)

        mask = rng.random(len(clone)) < self.probability
        if not np.any(mask):
            return clone

        updated = clone.genes.copy()
        for idx in np.where(mask)[0]:
            low = int(clone.lower_bounds[idx])
            high = int(clone.upper_bounds[idx])
            if high > low:
                updated[idx] = int(rng.integers(low, high + 1))

        if not np.array_equal(updated, clone.genes):
            clone.genes = updated
            clone.invalidate_fitness()
        return clone


# ---------------------------------------------------------------------------
# Permutation Mutations (Bijection-Preserving)
# ---------------------------------------------------------------------------
class SwapMutation(MutationOperator):
    """With probability Pm, swaps two randomly chosen positions in a permutation."""

    supported_chromosomes = (PermutationChromosome,)

    def mutate(self, chromosome: Chromosome, rng: np.random.Generator) -> PermutationChromosome:
        self.validate_chromosome(chromosome)
        clone = chromosome.copy()
        assert isinstance(clone, PermutationChromosome)

        n = len(clone)
        if n >= 2 and rng.random() < self.probability:
            i, j = rng.choice(n, size=2, replace=False)
            clone.genes[i], clone.genes[j] = clone.genes[j], clone.genes[i]
            clone.invalidate_fitness()
        return clone


class InsertionMutation(MutationOperator):
    """With probability Pm, removes one element and inserts it at another position."""

    supported_chromosomes = (PermutationChromosome,)

    def mutate(self, chromosome: Chromosome, rng: np.random.Generator) -> PermutationChromosome:
        self.validate_chromosome(chromosome)
        clone = chromosome.copy()
        assert isinstance(clone, PermutationChromosome)

        n = len(clone)
        if n >= 2 and rng.random() < self.probability:
            i, j = rng.choice(n, size=2, replace=False)
            val = clone.genes[i]
            reduced = np.delete(clone.genes, i)
            clone.genes = np.insert(reduced, j, val)
            clone.invalidate_fitness()
        return clone