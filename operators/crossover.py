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


def _spawn_discrete_child(template: Chromosome, genes: np.ndarray) -> Chromosome:
    """Create a fresh Binary or Integer child preserving metadata with fitness=None."""
    if isinstance(template, BinaryChromosome):
        return BinaryChromosome(genes)
    if isinstance(template, IntegerChromosome):
        return IntegerChromosome(
            genes,
            lower_bounds=template.lower_bounds.copy(),
            upper_bounds=template.upper_bounds.copy(),
        )
    raise TypeError(f"Unsupported discrete chromosome type: {type(template).__name__}")


class CrossoverOperator(ABC):
    """Abstract interface for recombination operators."""

    supported_chromosomes: tuple[type[Chromosome], ...] = ()

    def __init__(self, probability: float = 0.85):
        if not (0.0 <= probability <= 1.0):
            raise ValueError("Crossover probability must be in [0.0, 1.0].")
        self.probability = probability

    def validate_parents(self, parent1: Chromosome, parent2: Chromosome) -> None:
        if type(parent1) is not type(parent2):
            raise TypeError("Both parents must have the same Chromosome type.")
        if self.supported_chromosomes and not isinstance(parent1, self.supported_chromosomes):
            allowed = ", ".join(cls.__name__ for cls in self.supported_chromosomes)
            raise TypeError(
                f"{self.__class__.__name__} does not support {type(parent1).__name__}. "
                f"Supported types: {allowed}."
            )
        if len(parent1) != len(parent2):
            raise ValueError("Parents must have the same chromosome length.")

    @abstractmethod
    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> tuple[Chromosome, Chromosome]:
        """Recombine two parents into two brand-new children without modifying parents."""


# ---------------------------------------------------------------------------
# Binary & Integer Crossover Operators
# ---------------------------------------------------------------------------
class OnePointCrossover(CrossoverOperator):
    """Exchanges tails after a single random cut point."""

    supported_chromosomes = (BinaryChromosome, IntegerChromosome)

    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> tuple[Chromosome, Chromosome]:
        self.validate_parents(parent1, parent2)
        n = len(parent1)
        if n < 2:
            c1, c2 = parent1.copy(), parent2.copy()
            c1.invalidate_fitness()
            c2.invalidate_fitness()
            return c1, c2

        cut = int(rng.integers(1, n))
        g1 = np.concatenate([parent1.genes[:cut], parent2.genes[cut:]])
        g2 = np.concatenate([parent2.genes[:cut], parent1.genes[cut:]])
        return _spawn_discrete_child(parent1, g1), _spawn_discrete_child(parent2, g2)


class TwoPointCrossover(CrossoverOperator):
    """Exchanges the middle segment between two random cut points."""

    supported_chromosomes = (BinaryChromosome, IntegerChromosome)

    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> tuple[Chromosome, Chromosome]:
        self.validate_parents(parent1, parent2)
        n = len(parent1)
        if n < 3:
            return OnePointCrossover(self.probability).crossover(parent1, parent2, rng)

        c1, c2 = sorted(rng.choice(np.arange(1, n), size=2, replace=False).tolist())
        g1 = np.concatenate([parent1.genes[:c1], parent2.genes[c1:c2], parent1.genes[c2:]])
        g2 = np.concatenate([parent2.genes[:c1], parent1.genes[c1:c2], parent2.genes[c2:]])
        return _spawn_discrete_child(parent1, g1), _spawn_discrete_child(parent2, g2)


class UniformCrossover(CrossoverOperator):
    """Swaps each gene independently with probability swap_prob (default 0.5)."""

    supported_chromosomes = (BinaryChromosome, IntegerChromosome)

    def __init__(self, probability: float = 0.85, swap_prob: float = 0.5):
        super().__init__(probability)
        if not (0.0 <= swap_prob <= 1.0):
            raise ValueError("swap_prob must be in [0.0, 1.0].")
        self.swap_prob = swap_prob

    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> tuple[Chromosome, Chromosome]:
        self.validate_parents(parent1, parent2)
        mask = rng.random(len(parent1)) < self.swap_prob
        g1 = np.where(mask, parent2.genes, parent1.genes)
        g2 = np.where(mask, parent1.genes, parent2.genes)
        return _spawn_discrete_child(parent1, g1), _spawn_discrete_child(parent2, g2)


# ---------------------------------------------------------------------------
# Real-Valued Crossover Operators
# ---------------------------------------------------------------------------
class ArithmeticCrossover(CrossoverOperator):
    """Convex linear combination of real-valued parents."""

    supported_chromosomes = (RealChromosome,)

    def __init__(self, probability: float = 0.85, alpha: float | None = None):
        super().__init__(probability)
        if alpha is not None and not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must be in [0.0, 1.0] or None for random.")
        self.alpha = alpha

    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> tuple[RealChromosome, RealChromosome]:
        self.validate_parents(parent1, parent2)
        assert isinstance(parent1, RealChromosome) and isinstance(parent2, RealChromosome)

        alpha = float(rng.uniform(0.0, 1.0)) if self.alpha is None else self.alpha
        g1 = alpha * parent1.genes + (1.0 - alpha) * parent2.genes
        g2 = (1.0 - alpha) * parent1.genes + alpha * parent2.genes
        return (
            RealChromosome(g1, parent1.lower_bounds, parent1.upper_bounds, auto_repair=True),
            RealChromosome(g2, parent2.lower_bounds, parent2.upper_bounds, auto_repair=True),
        )


class BLXAlphaCrossover(CrossoverOperator):
    """Blend Crossover (BLX-alpha) sampling uniformly in [min - alpha*d, max + alpha*d]."""

    supported_chromosomes = (RealChromosome,)

    def __init__(self, probability: float = 0.85, alpha: float = 0.5):
        super().__init__(probability)
        if alpha < 0.0:
            raise ValueError("alpha must be >= 0.0.")
        self.alpha = alpha

    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> tuple[RealChromosome, RealChromosome]:
        self.validate_parents(parent1, parent2)
        assert isinstance(parent1, RealChromosome) and isinstance(parent2, RealChromosome)

        c_min = np.minimum(parent1.genes, parent2.genes)
        c_max = np.maximum(parent1.genes, parent2.genes)
        diff = c_max - c_min

        low = c_min - self.alpha * diff
        high = c_max + self.alpha * diff

        g1 = rng.uniform(low, high)
        g2 = rng.uniform(low, high)
        return (
            RealChromosome(g1, parent1.lower_bounds, parent1.upper_bounds, auto_repair=True),
            RealChromosome(g2, parent2.lower_bounds, parent2.upper_bounds, auto_repair=True),
        )


class SBXCrossover(CrossoverOperator):
    """Simulated Binary Crossover (Deb & Agrawal) controlled by distribution index eta_c."""

    supported_chromosomes = (RealChromosome,)

    def __init__(self, probability: float = 0.9, eta_c: float = 15.0):
        super().__init__(probability)
        if eta_c < 0.0:
            raise ValueError("eta_c must be >= 0.0.")
        self.eta_c = eta_c

    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> tuple[RealChromosome, RealChromosome]:
        self.validate_parents(parent1, parent2)
        assert isinstance(parent1, RealChromosome) and isinstance(parent2, RealChromosome)

        n = len(parent1)
        g1 = parent1.genes.copy()
        g2 = parent2.genes.copy()

        # Apply SBX gene-wise with probability 0.5 (standard Deb formulation)
        active = (rng.random(n) <= 0.5) & (np.abs(parent1.genes - parent2.genes) > 1e-14)
        if np.any(active):
            u = rng.random(int(np.sum(active)))
            exponent = 1.0 / (self.eta_c + 1.0)
            beta = np.where(
                u <= 0.5,
                (2.0 * u) ** exponent,
                (1.0 / (2.0 * (1.0 - u))) ** exponent,
            )
            p1_a = parent1.genes[active]
            p2_a = parent2.genes[active]
            c1 = 0.5 * ((1.0 + beta) * p1_a + (1.0 - beta) * p2_a)
            c2 = 0.5 * ((1.0 - beta) * p1_a + (1.0 + beta) * p2_a)

            # Randomly swap child assignments per gene to remove directional bias
            swap = rng.random(c1.shape) < 0.5
            g1[active] = np.where(swap, c2, c1)
            g2[active] = np.where(swap, c1, c2)

        return (
            RealChromosome(g1, parent1.lower_bounds, parent1.upper_bounds, auto_repair=True),
            RealChromosome(g2, parent2.lower_bounds, parent2.upper_bounds, auto_repair=True),
        )


# ---------------------------------------------------------------------------
# Permutation Crossover Operators (Bijection-Preserving)
# ---------------------------------------------------------------------------
def _ox_child(p1: np.ndarray, p2: np.ndarray, c1: int, c2: int) -> np.ndarray:
    n = len(p1)
    child = np.full(n, -1, dtype=np.int64)
    child[c1:c2] = p1[c1:c2]
    in_slice = set(p1[c1:c2].tolist())

    # Scan parent2 circularly starting after the second cut
    ordered_p2 = np.concatenate([p2[c2:], p2[:c2]])
    remaining = [int(v) for v in ordered_p2 if int(v) not in in_slice]

    empty_slots = list(range(0, c1)) + list(range(c2, n))
    for idx, val in zip(empty_slots, remaining):
        child[idx] = val
    return child


class OrderCrossover(CrossoverOperator):
    """Order Crossover (OX) preserving relative ordering and permutation bijection."""

    supported_chromosomes = (PermutationChromosome,)

    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> tuple[PermutationChromosome, PermutationChromosome]:
        self.validate_parents(parent1, parent2)
        n = len(parent1)
        if n < 3:
            c1, c2 = parent1.copy(), parent2.copy()
            c1.invalidate_fitness()
            c2.invalidate_fitness()
            return c1, c2  # type: ignore[return-value]

        c1, c2 = sorted(rng.choice(np.arange(n + 1), size=2, replace=False).tolist())
        if c2 - c1 == n:
            c2 -= 1

        g1 = _ox_child(parent1.genes, parent2.genes, c1, c2)
        g2 = _ox_child(parent2.genes, parent1.genes, c1, c2)
        return PermutationChromosome(g1), PermutationChromosome(g2)


def _pmx_child(p1: np.ndarray, p2: np.ndarray, c1: int, c2: int) -> np.ndarray:
    n = len(p1)
    child = np.full(n, -1, dtype=np.int64)
    child[c1:c2] = p1[c1:c2]
    in_slice = set(p1[c1:c2].tolist())
    p2_pos = {int(val): idx for idx, val in enumerate(p2)}

    for idx in range(c1, c2):
        val = int(p2[idx])
        if val in in_slice:
            continue
        pos = idx
        while c1 <= pos < c2:
            mapped_val = int(p1[pos])
            pos = p2_pos[mapped_val]
        child[pos] = val

    for idx in range(n):
        if child[idx] == -1:
            child[idx] = p2[idx]
    return child


class PartiallyMappedCrossover(CrossoverOperator):
    """Partially Mapped Crossover (PMX) preserving positional mappings and bijection."""

    supported_chromosomes = (PermutationChromosome,)

    def crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        rng: np.random.Generator,
    ) -> tuple[PermutationChromosome, PermutationChromosome]:
        self.validate_parents(parent1, parent2)
        n = len(parent1)
        if n < 3:
            c1, c2 = parent1.copy(), parent2.copy()
            c1.invalidate_fitness()
            c2.invalidate_fitness()
            return c1, c2  # type: ignore[return-value]

        c1, c2 = sorted(rng.choice(np.arange(n + 1), size=2, replace=False).tolist())
        if c2 - c1 == n:
            c2 -= 1

        g1 = _pmx_child(parent1.genes, parent2.genes, c1, c2)
        g2 = _pmx_child(parent2.genes, parent1.genes, c1, c2)
        return PermutationChromosome(g1), PermutationChromosome(g2)